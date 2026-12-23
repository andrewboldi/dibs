import json
import os
import signal
import time
from pathlib import Path

import pytest

from dibs import launcher, paths, procs
from dibs.daemon import Daemon
from dibs.gpu import GpuProcess
from dibs.machine import Config, detect_cpus
from dibs.model import Capacity, Gpu, State
from dibs.paths import get_paths
from dibs.units import GiB

FAKES = Path(__file__).parent / "fakes"
FAKE_GPU = Gpu(0, "GPU-fake-0", "Fake GPU", 8 * GiB)
SLOW_TICK = float(os.environ.get("DIBS_TEST_SLOW_TICK") or 0)  # seconds each daemon tick waits first (#427)


@pytest.fixture(autouse=True)
def _slow_ticks(monkeypatch):
    """With DIBS_TEST_SLOW_TICK set, every daemon tick first waits that long, as on a slow CI runner, where a test's
    real processes get further between ticks. It shows the tests that pass only on a fast machine (#427)."""
    if SLOW_TICK:
        tick = Daemon.tick
        monkeypatch.setattr(Daemon, "tick", lambda self, *a, **k: (time.sleep(SLOW_TICK), tick(self, *a, **k))[1])


@pytest.fixture(autouse=True)
def _never_the_real_runtime_folder(monkeypatch, tmp_path_factory):
    """Without XDG_RUNTIME_DIR, dibs falls back to /run/user/UID, where a real dibs may listen.
    Tests that unset it to stay isolated must land in a folder of their own instead."""
    monkeypatch.setattr(paths, "SYSTEM_RUNTIME_ROOT", tmp_path_factory.getbasetemp() / "no-run-user")


@pytest.fixture(autouse=True)
def _signal_handlers_put_back():
    """cli.main() sets SIGPIPE to its default, and SIGTERM and SIGHUP to raise. A test that ran it in-process left them
    so for the rest of the run, and a later write to a hook that had already exited killed pytest (#408)."""
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGPIPE, signal.SIGTERM, signal.SIGHUP)}
    yield
    for sig, handler in before.items():
        signal.signal(sig, handler)


class FakeBackend:
    """GPUs and GPU processes that tests control."""

    name = "fake"

    def __init__(self, gpus=(FAKE_GPU,), procs=()):
        self.gpus = list(gpus)
        self.procs: list[GpuProcess] = list(procs)
        self.graphics: list[GpuProcess] = []  # processes holding a graphics context (EGL/OpenGL), #173
        self.blind = False  # True: the driver doesn't report processes
        self.util: dict[int, float] | None = {}  # each GPU's use in percent (#180)
        self.proc_util: dict[int, float] | None = None  # each process's, where the driver says (#180)
        self.temps: dict[int, float] | None = None  # each GPU's temperature (#278)

    def list_gpus(self):
        return list(self.gpus)

    def processes(self):
        return None if self.blind else list(self.procs)

    def graphics_processes(self):
        return None if self.blind else list(self.graphics)

    def utilization(self):
        return None if self.blind else self.util

    def process_utilization(self):
        return None if self.blind else self.proc_util

    def temperatures(self):
        return None if self.blind else self.temps


@pytest.fixture
def dibs_env(tmp_path):
    """Environment for running the real dibs CLI/daemon in isolation, with one fake 8G GPU."""
    gpu_file = tmp_path / "gpus.json"
    gpu_file.write_text(
        json.dumps({"gpus": [{"index": 0, "uuid": "GPU-fake-0", "name": "Fake GPU", "memory_mib": 8192}]})
    )
    env = dict(os.environ)
    env.update(
        DIBS_HOME=str(tmp_path / "home"),
        DIBS_NO_SYSTEMD="1",
        DIBS_GPU_BACKEND="smi",
        DIBS_FAKE_GPU_FILE=str(gpu_file),
        DIBS_MEMINFO=f"{FAKES}/meminfo",  # nothing in use outside dibs, whatever this machine is doing
        DIBS_DRM_ROOT=str(tmp_path / "no-drm"),  # no integrated GPU, whatever this machine has (#276)
        PATH=f"{FAKES}:{os.environ['PATH']}",
    )
    env.pop("CLAUDE_CODE_SESSION_ID", None)
    env.pop("DIBS_SESSION", None)
    return env


def capacity(cpus=None, mem=16 * GiB, gpus=(FAKE_GPU,)):
    return Capacity(cpus=tuple(cpus if cpus is not None else detect_cpus()), mem=mem, gpus=tuple(gpus))


def stop_everything(daemon):
    """Kill whatever jobs a test left running and collect their shims."""
    running = daemon.store.jobs([State.RUNNING])
    deadline = time.time() + 10
    while running and time.time() < deadline:
        for job in running:
            launcher.signal_job(job, signal.SIGKILL)
        running = [j for j in running if not launcher.read_exit(daemon.paths, j.id)]
        time.sleep(0.05)
    launcher.reap()


@pytest.fixture
def make_daemon(tmp_path):
    made = []

    def _make(config=Config(), cap=None, backend=None, clock=time.time, meminfo=lambda: None, slept=procs.slept,
              pressure=lambda: 0.0, cpu_busy=lambda: None, programs=lambda minimum: [], set_mem_limit=None, panes=lambda: {},
              igpu=None, cpu_heat=lambda: None, throttled=lambda: None, suspend=None):
        paths = get_paths({"DIBS_HOME": str(tmp_path / "home"), "HOME": str(tmp_path)})
        d = Daemon(
            paths, config, cap or capacity(), backend or FakeBackend(), use_systemd=False, clock=clock, meminfo=meminfo,
            slept=slept,
            pressure=pressure,
            cpu_busy=cpu_busy,
            programs=programs,  # never this machine's real programs: the guard could stop them (#135)
            set_mem_limit=set_mem_limit,  # never the real systemctl: jobs here have no scopes (#155)
            panes=panes,  # never this machine's real terminals (#158)
            igpu=igpu,  # never this machine's real integrated GPU (#274)
            cpu_heat=cpu_heat, throttled=throttled,  # never this machine's real sensors (#278)
            suspend=suspend,  # never the real logind or CUDA driver (#293)
        )
        made.append(d)
        return d

    yield _make
    for d in made:
        if not d.closed:
            stop_everything(d)
            d.close()
        launcher.sweep_job_tmps(d.paths, keep=())
    # A display watcher's error is only logged, once, so a test can't see it: #213's fix raised one at
    # each new terminal, and every test passed. No test may leave one.
    assert [sorted(d._display_failed) for d in made if d._display_failed] == []


@pytest.fixture
def daemon(make_daemon):
    return make_daemon()


def run_until(daemon, predicate, timeout=10.0):
    deadline = time.time() + timeout * (1 + SLOW_TICK / 0.05)  # as many ticks with slow ticks as without
    while time.time() < deadline:
        daemon.tick()
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out waiting")
