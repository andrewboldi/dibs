import logging
import os
import shlex
import subprocess
import sys
import time

import pytest
from conftest import FAKE_GPU, FakeBackend, capacity, run_until
from test_daemon import job, submit

from dibs import guard, launcher, procs
from dibs.gpu import GpuProcess
from dibs.machine import Config
from dibs.model import Gpu, State
from dibs.render import render_queue, render_show, render_submit
from dibs.units import GiB, MiB

PY = sys.executable
SLEEPER = [PY, "-c", "import time; time.sleep(60)"]


def wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("timed out")


def exec_done(pid, argv0):
    """Popen returns before /proc shows the new program; the guard reads /proc."""
    wait_for(lambda: (procs.cmdline(pid) or [""])[0] == argv0)


@pytest.fixture
def spawned():
    started = []

    def spawn(argv, **kw):
        p = subprocess.Popen(argv, **kw)
        started.append(p)
        exec_done(p.pid, argv[0])
        return p

    yield spawn
    for p in started:
        if p.poll() is None:
            p.kill()
        p.wait()


@pytest.fixture
def world(make_daemon):
    """A daemon with a fake GPU backend; the guard is switched on before anything is spawned."""

    def _world(config=Config(), gpus=(FAKE_GPU,)):
        backend = FakeBackend(gpus=gpus)
        d = make_daemon(config=config, cap=capacity(gpus=gpus), backend=backend)
        time.sleep(0.05)  # processes spawned from here on start after the guard did
        return d, backend

    return _world


def outside(d):
    return {o["pid"]: o["why"] for o in d.snapshot()["guard"]["outside"]}


def test_unmanaged_process_stopped_with_message(world, spawned):
    d, backend = world()
    p = spawned(SLEEPER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    backend.procs = [GpuProcess(p.pid, 0, int(3.1 * GiB))]
    d.tick()
    assert p.wait(timeout=5) == -9
    out = p.stdout.read().decode()
    assert out.count("dibs: stopped") == 1
    assert "--vram 4G" in out and "--cpus N" in out and "--time ESTIMATE" in out
    events = d.store.events(0)
    assert [(e["kind"], e["pid"], e["gpu"]) for e in events] == [("stop", p.pid, 0)]
    assert events[0]["command"] == SLEEPER


def test_parent_shell_survives(world, spawned):
    d, backend = world()
    script = f"'{PY}' -c 'import time; time.sleep(60)'; echo parent-survived"
    shell = spawned(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    child = wait_for(lambda: next(iter(procs.descendants(shell.pid)), None))
    exec_done(child, PY)
    backend.procs = [GpuProcess(child, 0, 1 * GiB)]
    d.tick()
    out, _ = shell.communicate(timeout=10)
    assert "parent-survived" in out and "dibs: stopped" in out


def test_job_process_untouched(world, tmp_path):
    d, backend = world()
    resp = d.submit(
        {
            "argv": SLEEPER,
            "cwd": str(tmp_path),
            "env": dict(os.environ),
            "session": "s",
            "request": {"cpus": 1, "mem": GiB, "vram": 6 * GiB, "gpus": None, "time": 60},
        }
    )
    job = d.store.get_job(resp["job"]["id"])
    pid = wait_for(lambda: next((p for p in launcher.job_pids(job) if (procs.cmdline(p) or [""])[0] == PY), None))
    backend.procs = [GpuProcess(pid, 0, 5 * GiB)]
    d.tick()
    assert procs.alive(pid)
    assert d.store.get_job(job.id).peak_vram == 5 * GiB
    assert d.store.events(0) == [] and outside(d) == {}


def submit_sleeper(d, tmp_path, vram):
    """A running job's sleeper process, as the job and its pid."""
    resp = d.submit(
        {
            "argv": SLEEPER,
            "cwd": str(tmp_path),
            "env": dict(os.environ),
            "session": "s",
            "request": {"cpus": 1, "mem": GiB, "vram": vram, "gpus": None, "time": 60},
        }
    )
    job = d.store.get_job(resp["job"]["id"])
    pid = wait_for(lambda: next((p for p in launcher.job_pids(job) if (procs.cmdline(p) or [""])[0] == PY), None))
    return job, pid


def test_graphics_vram_counts_toward_a_jobs_peak(world, tmp_path):
    """A job that renders through EGL or OpenGL holds VRAM that only the graphics-process list shows
    (#173). It counts toward the job's peak, even when the job has no compute process at all."""
    d, backend = world()
    job, pid = submit_sleeper(d, tmp_path, vram=GiB)
    backend.graphics = [GpuProcess(pid, 0, 543 * MiB)]
    d.tick()
    assert procs.alive(pid)
    assert d.store.get_job(job.id).peak_vram == 543 * MiB


def test_a_process_with_both_kinds_of_context_counts_once(world, tmp_path):
    d, backend = world()
    job, pid = submit_sleeper(d, tmp_path, vram=2 * GiB)
    backend.procs = [GpuProcess(pid, 0, GiB)]
    backend.graphics = [GpuProcess(pid, 0, GiB)]
    d.tick()
    assert d.store.get_job(job.id).peak_vram == GiB


def test_graphics_vram_only_counts_toward_peaks(world, tmp_path):
    """The VRAM watch still holds jobs to their reservations by compute use alone: whether it should
    hold rendering jobs too is a separate choice (#173)."""
    d, backend = world()
    job, pid = submit_sleeper(d, tmp_path, vram=0)
    backend.graphics = [GpuProcess(pid, 0, 300 * MiB)]
    d.tick()
    assert procs.alive(pid)
    after = d.store.get_job(job.id)
    assert after.stop_reason is None and after.peak_vram == 300 * MiB


def test_graphics_process_outside_dibs_left_alone(world, spawned):
    """Desktop programs render on the GPU too: the guard never sees graphics processes."""
    d, backend = world()
    p = spawned(SLEEPER)
    backend.graphics = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid) and d.store.events(0) == [] and outside(d) == {}


def test_allowlisted_left_alone(world, spawned):
    d, backend = world(Config(guard_allow=("sleep",)))
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid) and outside(d) == {p.pid: "allowlisted"}


APP_SLICE = "/user.slice/user-1000.slice/user@1000.service/app.slice/"


@pytest.mark.parametrize(
    "scope,config,left_alone",
    [
        # Issue #92: the guard stopped a screen recorder the user launched from the desktop
        ("app-gnome-com.obsproject.Studio-3016784.scope", Config(), True),
        ("app-org.kde.kdenlive@3f2a1b.service", Config(), True),
        # where agents run: terminals, tmux, and editors with a built-in terminal
        ("tmux-spawn-f3ccf531-0060-48f4-920d-4dd6eefb12fe.scope", Config(), False),
        ("app-org.gnome.Terminal.slice/vte-spawn-1b2c.scope", Config(), False),
        ("app-gnome-org.gnome.Terminal-4410.scope", Config(), False),
        ("app-org.kde.konsole@a1b2.service", Config(), False),
        ("app-gnome-code-insiders-5120.scope", Config(), False),
        ("app-gnome-com.obsproject.Studio-3016784.scope", Config(guard_desktop=False), False),
    ],
)
def test_programs_launched_from_the_desktop_are_left_alone(world, spawned, monkeypatch, scope, config, left_alone):
    d, backend = world(config)
    p = spawned(["sleep", "60"])
    real_cgroup = procs.cgroup
    monkeypatch.setattr(procs, "cgroup", lambda pid: APP_SLICE + scope if pid == p.pid else real_cgroup(pid))
    backend.procs = [GpuProcess(p.pid, 0, 10 * 1024 * 1024)]
    d.tick()
    if left_alone:
        assert procs.alive(p.pid) and outside(d) == {p.pid: "launched from the desktop"}
    else:
        p.wait(timeout=10)
        assert not procs.alive(p.pid)


SNAP_BROWSER = "snap.chromium.chromium-fabc9c4b-f269-46d6-95e4-395cf01b9e00.scope"


@pytest.mark.parametrize(
    "scope,terminal,left_alone",
    [
        # Issue #434: the guard stopped the GPU process of a browser installed as a snap, launched from the desktop
        (SNAP_BROWSER, None, True),
        # snapd gives a snap app a scope of its own wherever it starts: one started from a terminal is still policed
        (SNAP_BROWSER, "itself", False),
        (SNAP_BROWSER, "parent", False),  # detached from its terminal, but under a program that has one
        ("snap.code.code-1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d.scope", None, False),  # an editor's built-in terminal
    ],
)
def test_snap_apps_launched_from_the_desktop_are_left_alone(world, spawned, monkeypatch, scope, terminal, left_alone):
    d, backend = world()
    p = spawned(["sleep", "60"])
    real_cgroup = procs.cgroup
    monkeypatch.setattr(procs, "cgroup", lambda pid: APP_SLICE + scope if pid == p.pid else real_cgroup(pid))
    on_terminal = {"itself": p.pid, "parent": os.getpid()}.get(terminal)  # the test runs under pytest
    monkeypatch.setattr(procs, "tty", lambda pid: 34816 if pid == on_terminal else 0)
    backend.procs = [GpuProcess(p.pid, 0, 10 * 1024 * 1024)]
    d.tick()
    if left_alone:
        assert procs.alive(p.pid) and outside(d) == {p.pid: "launched from the desktop"}
    else:
        p.wait(timeout=10)
        assert not procs.alive(p.pid)


def test_preexisting_left_alone(make_daemon, spawned):
    p = spawned(["sleep", "60"])  # already running when dibs starts
    time.sleep(0.05)
    backend = FakeBackend()
    d = make_daemon(backend=backend)
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid)
    assert outside(d) == {p.pid: "already running when the guard started"}


def test_snapshot_shows_vram_in_use_outside_dibs(make_daemon, spawned):
    # Issue #120: dibs top draws what programs outside dibs use on each GPU.
    p = spawned(["sleep", "60"])
    time.sleep(0.05)
    backend = FakeBackend()
    d = make_daemon(backend=backend)
    assert d.snapshot()["outside"]["vram"] == {}
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert d.snapshot()["outside"]["vram"] == {"0": GiB}


def test_other_user_reported(world):
    d, backend = world()
    backend.procs = [GpuProcess(1, 0, GiB)]  # init belongs to root
    d.tick()
    assert outside(d) == {1: "another user's"} and d.store.events(0) == []


def test_warn_mode_reports_only(world, spawned):
    d, backend = world(Config(guard="warn"))
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid) and outside(d) == {p.pid: "warn mode"}
    assert d.store.events(0) == []


def test_off_mode_stops_nothing(world, spawned):
    d, backend = world(Config(guard="off"))
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid) and d.store.events(0) == []


def test_unmanaged_gpu_is_not_policed(world, spawned):
    d, backend = world()  # dibs manages GPU 0 only
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 1, GiB)]
    d.tick()
    assert procs.alive(p.pid)


def test_process_on_two_gpus_stopped_once(world, spawned):
    gpus = (FAKE_GPU, Gpu(1, "GPU-fake-1", "Fake GPU", 8 * GiB))
    d, backend = world(gpus=gpus)
    p = spawned(SLEEPER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    backend.procs = [GpuProcess(p.pid, 0, GiB), GpuProcess(p.pid, 1, GiB)]
    d.tick()
    p.wait(timeout=5)
    assert p.stdout.read().decode().count("dibs: stopped") == 1
    assert len(d.store.events(0)) == 1


def test_blind_driver_is_harmless(world, spawned):
    d, backend = world()
    backend.blind = True
    d.tick()
    assert outside(d) == {}


def test_guard_since_survives_restart(make_daemon):
    first = make_daemon()
    since = first.guard_since
    first.close()
    time.sleep(0.05)
    second = make_daemon()
    assert second.guard_since == since
    second.close()
    make_daemon(config=Config(guard="off")).close()
    assert make_daemon().guard_since > since  # switched off and on again: a new start


EARLY = ", in its first minute, so it was likely still growing"


@pytest.mark.parametrize(
    "used,ran,reason",
    [
        (7 * GiB, 0, f"stopped: used 7G VRAM on GPU 0, reserved 6G{EARLY}; resubmit with --vram all"),
        # 1 MiB over: rounded to 6G, the figure would hide the overage
        (6 * GiB + MiB, 0, f"stopped: used 6145M VRAM on GPU 0, reserved 6G{EARLY}; resubmit with --vram all"),
        # Issue #80: after its first minute, the peak is a fair guide and 10% on top will do
        (6 * GiB + MiB, 120, "stopped: used 6145M VRAM on GPU 0, reserved 6G; resubmit with --vram 7G"),
    ],
)
def test_vram_overuse_stops_job(world, tmp_path, used, ran, reason):
    d, backend = world()
    _neighbour(d, tmp_path, 2 * GiB)  # holds the rest of the GPU, so going over collides with it (#88)
    resp = d.submit(
        {
            "argv": SLEEPER,
            "cwd": str(tmp_path),
            "env": dict(os.environ),
            "session": "s",
            "request": {"cpus": 1, "mem": GiB, "vram": 6 * GiB, "gpus": None, "time": 60},
            "retry": False,
        }
    )
    job_id = resp["job"]["id"]
    job = d.store.get_job(job_id)
    pid = wait_for(lambda: next((p for p in launcher.job_pids(job) if (procs.cmdline(p) or [""])[0] == PY), None))
    job = d.store.get_job(job_id)
    job.started -= ran  # as if it had been running this long
    d.store.update_job(job)
    backend.procs = [GpuProcess(pid, 0, used)]
    run_until(d, lambda: d.store.get_job(job_id).state == State.FAILED)
    j = d.store.get_job(job_id)
    assert j.reason == reason
    assert j.peak_vram == used


def _gpu_job(d, tmp_path, vram, argv, **extra):
    resp = d.submit(
        {
            "argv": argv,
            "cwd": str(tmp_path),
            "env": dict(os.environ),
            "session": "s",
            "request": {"cpus": 1, "mem": GiB, "vram": vram, "gpus": None, "time": 60},
            **extra,
        }
    )
    assert resp["ok"], resp
    return resp["job"]["id"]


def _neighbour(d, tmp_path, vram, argv=None):
    """Another running job holding vram of the GPU: its own use isn't reported, so it holds its reservation."""
    job_id = _gpu_job(d, tmp_path, vram, argv or [PY, "-c", "import time; time.sleep(60)"])
    run_until(d, lambda: d.store.get_job(job_id).state == State.RUNNING)
    return job_id


def _job_python_pid(d, job_id):
    job = d.store.get_job(job_id)
    return wait_for(lambda: next((p for p in launcher.job_pids(d.store.get_job(job_id)) if (procs.cmdline(p) or [""])[0] == PY), None))


def test_a_job_stopped_for_vram_is_retried_with_the_advised_size(world, tmp_path):
    # Issue #84: dibs runs a job stopped for going over its VRAM reservation again, at the size the
    # stop advises, with the same id and place in line, so its agent needn't work out what happened.
    d, backend = world()
    # The neighbor stays until the stop and then leaves; the first try runs until dibs stops it, and the retry
    # ends at once. Processes that ended by themselves after a second or two could be gone before a slow
    # runner's ticks got to them (#427).
    go, tried = tmp_path / "go", str(tmp_path / "tried")
    _neighbour(d, tmp_path, 2 * GiB, [PY, "-c", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)"])
    job_id = _gpu_job(d, tmp_path, 6 * GiB, [PY, "-c", f"import os, time\nif not os.path.exists({tried!r}):\n"
                                                    f"    open({tried!r}, 'w').close()\n    time.sleep(60)"], retry=True)  # fmt: skip
    tag = d.store.get_job(job_id).tag
    backend.procs = [GpuProcess(_job_python_pid(d, job_id), 0, 6 * GiB + MiB)]
    run_until(d, lambda: d.store.get_job(job_id).attempts)
    backend.procs = []
    go.touch()  # the neighbor leaves, so the retry can have the whole card
    run_until(d, lambda: d.store.get_job(job_id).state == State.DONE)
    j = d.store.get_job(job_id)
    assert (j.request.vram, j.tag) == (8 * GiB, tag)
    assert [a["reason"] for a in j.attempts] == [
        "stopped: used 6145M VRAM on GPU 0, reserved 6G, in its first minute, so it was likely still growing; "
        "retrying with --vram all"
    ]
    assert "dibs: stopped: used 6145M VRAM on GPU 0" in open(j.output).read()


def test_a_job_is_retried_at_most_twice(world, tmp_path):
    d, backend = world()
    _neighbour(d, tmp_path, 2 * GiB)
    job_id = _gpu_job(d, tmp_path, 6 * GiB, [PY, "-c", "import time; time.sleep(30)"], retry=True)
    pid = _job_python_pid(d, job_id)
    j = d.store.get_job(job_id)
    j.attempts = [{"reason": "an earlier try"}, {"reason": "another"}]  # retried twice already
    d.store.update_job(j)
    backend.procs = [GpuProcess(pid, 0, 6 * GiB + MiB)]
    run_until(d, lambda: d.store.get_job(job_id).state == State.FAILED)
    j = d.store.get_job(job_id)
    assert len(j.attempts) == 2 and j.reason.endswith("; resubmit with --vram all")


def test_a_job_may_borrow_vram_nobody_reserved(world, tmp_path):
    # Issue #88: a job that went 0.1G over its VRAM reservation lost 50 minutes of work while 5G sat
    # unreserved. It may use memory nobody reserved, and the planner counts it at what it uses.
    d, backend = world()
    job_id = _gpu_job(d, tmp_path, 3 * GiB, [PY, "-c", "import time; time.sleep(60)"])
    backend.procs = [GpuProcess(_job_python_pid(d, job_id), 0, int(3.6 * GiB))]
    for _ in range(5):
        d.tick()
    assert d.store.get_job(job_id).state == State.RUNNING
    waiting = _gpu_job(d, tmp_path, int(4.6 * GiB), [PY, "-c", "pass"])  # fits beside 3G, not beside 3.6G
    d.tick()
    assert d.store.get_job(waiting).state == State.QUEUED


def test_a_borrower_is_stopped_when_it_reaches_memory_another_job_holds(world, tmp_path):
    d, backend = world()
    _neighbour(d, tmp_path, 2 * GiB)
    job_id = _gpu_job(d, tmp_path, 3 * GiB, [PY, "-c", "import time; time.sleep(60)"], retry=False)
    pid = _job_python_pid(d, job_id)
    backend.procs = [GpuProcess(pid, 0, int(5.9 * GiB))]  # within the 3G nobody holds: fine
    for _ in range(3):
        d.tick()
    assert d.store.get_job(job_id).state == State.RUNNING
    backend.procs = [GpuProcess(pid, 0, int(6.1 * GiB))]  # into the neighbour's 2G
    run_until(d, lambda: d.store.get_job(job_id).state == State.FAILED)
    assert d.store.get_job(job_id).reason.startswith("stopped: used 6.1G VRAM on GPU 0, reserved 3G")


def test_stop_message_text():
    text = guard.stop_message(4121, ["python", "train.py", "--epochs", "3"], 0, int(3.1 * GiB), int(5.2 * GiB))
    assert text == (
        "dibs: stopped `python train.py --epochs 3` (pid 4121): it used 3.1G on GPU 0 outside dibs.\n"
        "dibs: GPUs on this machine are shared through dibs. Run it as a job instead:\n"
        "dibs:   dibs run --cpus N --mem 6G --vram 4G --time ESTIMATE -- python train.py --epochs 3\n"
        "dibs: `dibs agent-help` explains how to choose N and ESTIMATE."
    )


def test_stop_message_without_usage_numbers():
    text = guard.stop_message(7, ["./a.out"], 1, None, None)
    assert "it used GPU 1 outside dibs" in text
    assert "--mem SIZE --vram SIZE" in text


def test_queue_shows_guard_lines(world, spawned):
    d, backend = world()
    p = spawned(SLEEPER)
    backend.procs = [GpuProcess(p.pid, 0, int(3.1 * GiB))]
    d.tick()
    p.wait(timeout=5)
    text = render_queue(d.snapshot(), color=False)
    assert "Stopped outside dibs: pid" in text and "(3.1G on GPU 0)" in text


def _find_by_marker(marker):
    for name in os.listdir("/proc"):
        if name.isdigit() and marker in (procs.cmdline(int(name)) or []) and procs.alive(int(name)):
            return int(name)
    return None


def test_new_gpu_processes_of_work_already_running_are_left_alone(make_daemon, spawned):
    # Like torchrun restarting a worker, or a new kernel under a Jupyter server that was running.
    sleeper = f"'{PY}' -c 'import time; time.sleep(60)'"
    launcher_proc = spawned(["bash", "-c", f"{sleeper} & sleep 1.5; {sleeper} & wait"])
    first = wait_for(lambda: next(iter(procs.descendants(launcher_proc.pid)), None))
    exec_done(first, PY)
    backend = FakeBackend()
    d = make_daemon(backend=backend)  # the guard switches on while `first` runs
    backend.procs = [GpuProcess(first, 0, GiB)]
    d.tick()
    second = wait_for(
        lambda: next(
            (c for c in procs.descendants(launcher_proc.pid) if c != first and (procs.cmdline(c) or [""])[0] == PY),
            None,
        )
    )
    backend.procs = [GpuProcess(first, 0, GiB), GpuProcess(second, 0, GiB)]
    d.tick()
    assert procs.alive(first) and procs.alive(second)
    assert outside(d)[second] == "started by work that was already running when the guard started"
    d.close()
    restarted = make_daemon(backend=backend)  # remembered across a restart
    restarted.tick()
    assert procs.alive(second)


def test_orphans_never_make_their_adopter_exempt(make_daemon):
    # An orphan is adopted by init or the session manager; remembering that parent would exempt
    # everything the user runs.
    def orphan(marker):
        subprocess.run(["bash", "-c", f"('{PY}' -c 'import time, sys; time.sleep(60)' {marker} &)"], check=True)
        pid = wait_for(lambda: _find_by_marker(marker))
        exec_done(pid, PY)
        return pid

    old = orphan("dibs-test-old-orphan")
    backend = FakeBackend()
    d = make_daemon(backend=backend)
    try:
        backend.procs = [GpuProcess(old, 0, GiB)]
        d.tick()
        time.sleep(0.05)  # start times are in 10 ms ticks: keep `new` clearly after the guard started
        new = orphan("dibs-test-new-orphan")
        backend.procs = [GpuProcess(old, 0, GiB), GpuProcess(new, 0, GiB)]
        d.tick()
        assert procs.alive(old)
        wait_for(lambda: not procs.alive(new))
    finally:
        for marker in ("dibs-test-old-orphan", "dibs-test-new-orphan"):
            pid = _find_by_marker(marker)
            if pid:
                os.kill(pid, 9)


def test_another_dibs_instances_job_is_left_alone(world, spawned):
    # Two dibs of one user (issue #3): each saw the other's jobs as GPU processes outside dibs.
    d, backend = world()
    p = spawned(SLEEPER, env={**os.environ, "DIBS_INSTANCE": "0ther1st", "DIBS_JOB_ID": "3"})
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    assert procs.alive(p.pid)
    assert outside(d) == {p.pid: "another dibs's job"}


def test_a_leftover_of_our_own_finished_job_is_still_stopped(world, spawned):
    d, backend = world()
    p = spawned(SLEEPER, env={**os.environ, "DIBS_INSTANCE": d.paths.instance, "DIBS_JOB_ID": "99"})
    backend.procs = [GpuProcess(p.pid, 0, GiB)]
    d.tick()
    wait_for(lambda: not procs.alive(p.pid))


def test_a_process_that_already_exited_is_not_recorded_as_stopped():
    # Issue #60: the guard recorded a stop, with no command and no session, for a GPU process that
    # had exited between being seen on the GPU and being stopped.
    gone = subprocess.Popen([PY, "-c", "pass"])
    gone.wait()
    assert guard.enforce([guard.Verdict(gone.pid, 0, 1 << 30, "stop", None)]) == []


def test_a_live_process_without_a_readable_command_is_recorded_by_its_name(monkeypatch):
    p = subprocess.Popen(SLEEPER)
    try:
        monkeypatch.setattr(procs, "cmdline", lambda pid: None)
        events = guard.enforce([guard.Verdict(p.pid, 0, 1 << 30, "stop", None)])
        assert len(events) == 1 and events[0]["command"][0].startswith("python")
        p.wait(timeout=15)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


# Programs outside dibs that run the machine out of RAM (#135) ----------------------------------

CLEAN_ENV = {k: v for k, v in os.environ.items() if not k.startswith("DIBS_")}  # not a job of any dibs


PANE = "app-org.gnome.Terminal.slice/tmux-spawn-f3ccf531-0060-48f4-920d-4dd6eefb12fe.scope"


@pytest.fixture
def short_world(make_daemon, monkeypatch):
    """A daemon on a 16G machine with a fake clock, fake memory pressure and RAM in use, and a fake
    view of the machine's big programs: the guard must never see this machine's real ones. place()
    puts a process in a scope, by default an agent's terminal pane."""
    scopes = {}
    real_cgroup = procs.cgroup
    monkeypatch.setattr(procs, "cgroup", lambda pid: APP_SLICE + scopes[pid] if pid in scopes else real_cgroup(pid))
    # The test runner itself may run under an agent CLI (an agent running the tests): its ancestors
    # are not part of the world under test.
    runner, pid = {os.getpid()}, os.getpid()
    while (pid := procs.parent(pid) or 0) > 1:
        runner.add(pid)
    real_is_agent = guard._is_agent
    monkeypatch.setattr(guard, "_is_agent", lambda pid: pid not in runner and real_is_agent(pid))

    def place(pid, scope=PANE):
        scopes[pid] = scope

    def _short_world(config=Config()):
        state = {"now": time.time(), "pressure": 0.0, "used": 4 * GiB, "programs": []}
        d = make_daemon(
            config=config,
            clock=lambda: state["now"],
            meminfo=lambda: (16 * GiB, state["used"]),
            pressure=lambda: state["pressure"],
            programs=lambda minimum: list(state["programs"]),
        )
        time.sleep(0.05)  # processes spawned from here on start after the guard did

        def run(seconds, pressure=60.0, used=15 * GiB):
            state.update(pressure=pressure, used=used)
            for _ in range(int(seconds // 6)):
                state["now"] += 6
                d.tick()

        return d, state, run, place

    return _short_world


def test_when_memory_runs_short_the_guard_stops_the_largest_program_outside_dibs(short_world, spawned):
    # Issue #135: a program an agent ran outside dibs grew to 14.1G and ran the machine out of RAM and
    # swap. The kernel killed it after a minute and a half of thrashing, and the agent's pane with it.
    d, state, run, place = short_world()
    small = spawned(SLEEPER, env=CLEAN_ENV)
    big = spawned(SLEEPER, env=CLEAN_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    place(small.pid), place(big.pid)
    state["programs"] = [(small.pid, 2 * GiB), (big.pid, 9 * GiB)]
    run(6)
    assert procs.alive(big.pid)  # not before the shortage has lasted 10 s
    run(12)
    assert big.wait(timeout=5) == -9 and procs.alive(small.pid)  # one per stretch of shortage
    out = big.stdout.read().decode()
    assert "it held 9G of RAM outside dibs while the machine was running out of memory (1G of 16G left)" in out
    assert f"dibs run --cpus N --mem 10G --time ESTIMATE -- {PY} -c" in out
    assert [(e["kind"], e["pid"], e["ram"]) for e in d.store.events(0)] == [("stop", big.pid, 9 * GiB)]
    assert "(9G of RAM while memory ran short)" in render_queue(d.snapshot(), color=False)


def _borrower(d, tmp_path):
    """A running job that started on RAM other jobs reserved: in a shortage, dibs stops it before a
    program outside dibs that holds under a quarter of the RAM (#253)."""
    job_id = submit(d, tmp_path, SLEEPER, mem=2 * GiB)
    run_until(d, lambda: job(d, job_id).state == State.RUNNING)
    j = job(d, job_id)
    j.borrowed_ram = True
    d.store.update_job(j)
    return job_id


def test_a_program_outside_dibs_holding_a_quarter_of_the_ram_is_stopped_before_any_job(short_world, spawned, tmp_path):
    # Issue #308: a program an agent ran outside dibs filled the RAM and the swap in a minute and grew to
    # 21G of 30.6G. Every job had started on RAM other jobs reserved, so dibs stopped four of them first,
    # each freeing a few G that the program took at once; the kernel and systemd-oomd killed the rest.
    d, state, run, place = short_world()
    borrower = _borrower(d, tmp_path)
    big = spawned(SLEEPER, env=CLEAN_ENV)
    place(big.pid)
    state["programs"] = [(big.pid, 5 * GiB)]  # over a quarter of the 16G
    run(18)
    assert big.wait(timeout=5) == -9
    assert job(d, borrower).stop_requested is None


def test_a_program_outside_dibs_under_a_quarter_of_the_ram_waits_behind_the_jobs(short_world, spawned, tmp_path):
    d, state, run, place = short_world()
    borrower = _borrower(d, tmp_path)
    program = spawned(SLEEPER, env=CLEAN_ENV)
    place(program.pid)
    state["programs"] = [(program.pid, 3 * GiB)]  # a tenth of the 16G or more, under a quarter
    run(18)
    assert job(d, borrower).stop_reason == "stopped to give back borrowed RAM: the machine was short of memory"
    assert procs.alive(program.pid)


@pytest.mark.parametrize(
    "held,pressure,used",
    [
        (GiB, 60.0, 15 * GiB),  # less than a tenth of the RAM: not the cause
        (9 * GiB, 60.0, 8 * GiB),  # half the RAM available: one program stalling inside itself (#129)
        (9 * GiB, 5.0, 15 * GiB),  # little available, but nothing waits for memory
    ],
)
def test_a_big_program_is_left_alone_unless_the_machine_is_short(short_world, spawned, held, pressure, used):
    d, state, run, place = short_world()
    p = spawned(SLEEPER, env=CLEAN_ENV)
    place(p.pid)
    state["programs"] = [(p.pid, held)]
    run(30, pressure=pressure, used=used)
    assert procs.alive(p.pid) and d.store.events(0) == []


def test_the_agent_itself_and_desktop_programs_are_never_stopped_for_ram(short_world, spawned, tmp_path):
    d, state, run, place = short_world()
    (tmp_path / "claude").write_text("import time\ntime.sleep(60)\n")  # an agent CLI run by its interpreter
    agent = spawned([PY, str(tmp_path / "claude")], env=CLEAN_ENV)
    browser = spawned(["sleep", "61"], env=CLEAN_ENV)
    script = spawned(SLEEPER, env=CLEAN_ENV)
    place(agent.pid), place(script.pid), place(browser.pid, "app-gnome-org.mozilla.firefox-7731.scope")
    state["programs"] = [(agent.pid, 12 * GiB), (browser.pid, 10 * GiB), (script.pid, 3 * GiB)]
    run(18)
    assert script.wait(timeout=5) == -9
    assert procs.alive(agent.pid) and procs.alive(browser.pid)


def test_a_job_is_never_stopped_for_ram_by_the_guard(short_world, tmp_path):
    # A job holds the RAM it reserved, and its own limit stops it if it goes over.
    d, state, run, place = short_world()
    resp = d.submit(
        {
            "argv": SLEEPER,
            "cwd": str(tmp_path),
            "env": CLEAN_ENV,
            "session": "s",
            "request": {"cpus": 1, "mem": GiB, "vram": 0, "gpus": None, "time": 60},
        }
    )
    job = d.store.get_job(resp["job"]["id"])
    pid = wait_for(lambda: next((p for p in launcher.job_pids(job) if (procs.cmdline(p) or [""])[0] == PY), None))
    state["programs"] = [(pid, 9 * GiB)]
    run(18)
    assert procs.alive(pid) and d.store.events(0) == []


def test_in_warn_mode_a_big_program_is_only_logged(short_world, spawned):
    d, state, run, place = short_world(Config(guard="warn"))
    p = spawned(SLEEPER, env=CLEAN_ENV)
    place(p.pid)
    state["programs"] = [(p.pid, 9 * GiB)]
    run(18)
    assert procs.alive(p.pid) and d.store.events(0) == []


@pytest.mark.parametrize(
    "scope,stopped",
    [
        # where agents work: tmux and VTE terminal panes
        (PANE, True),
        ("app-org.gnome.Terminal.slice/vte-spawn-1b2c3d4e.scope", True),
        # the rest of the desktop, which runs in scopes and services of its own, however new or big
        ("snap.chromium.chromium-776a4be7-f856-402c-827c-556237ea8bf6.scope", False),
        ("org.gnome.Shell@wayland.service", False),
        ("tracker-miner-fs-3.service", False),
        ("app-gnome-code-insiders-5120.scope", False),  # an editor itself, not a program an agent started
    ],
)
def test_only_programs_where_agents_run_are_stopped_for_ram(short_world, spawned, scope, stopped):
    d, state, run, place = short_world()
    p = spawned(SLEEPER, env=CLEAN_ENV)
    place(p.pid, scope)
    state["programs"] = [(p.pid, 9 * GiB)]
    run(18)
    if stopped:
        assert p.wait(timeout=5) == -9
    else:
        assert procs.alive(p.pid) and d.store.events(0) == []


def test_a_program_an_agent_started_in_an_editors_terminal_is_stopped_for_ram(short_world, spawned, tmp_path):
    d, state, run, place = short_world()
    (tmp_path / "claude").write_text(
        f"import subprocess, time\nsubprocess.Popen([{PY!r}, '-c', 'import time; time.sleep(60)'])\ntime.sleep(60)\n"
    )
    agent = spawned([PY, str(tmp_path / "claude")], env=CLEAN_ENV)
    child = wait_for(lambda: next(iter(procs.descendants(agent.pid)), None))
    exec_done(child, PY)
    editor = "app-gnome-code-insiders-5120.scope"
    place(agent.pid, editor), place(child, editor)
    state["programs"] = [(child, 9 * GiB)]
    run(18)
    wait_for(lambda: not procs.alive(child))
    assert procs.alive(agent.pid)


def test_the_agent_is_told_of_a_ram_stop_at_its_next_dibs_command(short_world, spawned):
    # The note in a stopped program's output can be lost: that night's loop piped the program's output
    # through grep. The agent's session gets it again, once, from its next dibs command.
    d, state, run, place = short_world()
    p = spawned(SLEEPER, env={**CLEAN_ENV, "CLAUDE_CODE_SESSION_ID": "agent-1"})
    place(p.pid)
    state["programs"] = [(p.pid, 9 * GiB)]
    run(18)
    p.wait(timeout=5)
    told = d.notices("agent-1", state["now"])["notices"]
    assert len(told) == 1 and "it held 9G of RAM outside dibs" in told[0]["message"]
    assert d.notices("agent-1", state["now"])["notices"] == []  # once
    assert d.notices("someone-else", state["now"])["notices"] == []


def test_the_agent_is_told_of_a_gpu_stop_at_its_next_dibs_command(world, spawned):
    d, backend = world()
    p = spawned(SLEEPER, env={**CLEAN_ENV, "CLAUDE_CODE_SESSION_ID": "agent-2"})
    backend.procs = [GpuProcess(p.pid, 0, int(3.1 * GiB))]
    d.tick()
    p.wait(timeout=5)
    told = d.notices("agent-2", time.time())["notices"]
    assert len(told) == 1 and "it used 3.1G on GPU 0 outside dibs" in told[0]["message"]


def test_a_program_an_agent_runs_under_is_never_stopped_for_ram(short_world, spawned, tmp_path):
    # Issue #141: stopping a program kills everything it started. The tmux server sits in a terminal
    # tab's scope and starts every pane, so stopping it would kill every agent on the machine.
    d, state, run, place = short_world()
    (tmp_path / "claude").write_text("import time\ntime.sleep(60)\n")
    server = spawned(
        [PY, "-c", f"import subprocess, time; subprocess.Popen([{PY!r}, {str(tmp_path / 'claude')!r}]); time.sleep(60)"],
        env=CLEAN_ENV,
    )
    agent = wait_for(lambda: next(iter(procs.descendants(server.pid)), None))
    wait_for(lambda: (procs.cmdline(agent) or ["", ""])[1:2] == [str(tmp_path / "claude")])
    script = spawned(SLEEPER, env=CLEAN_ENV)
    place(server.pid), place(agent), place(script.pid)
    state["programs"] = [(server.pid, 9 * GiB), (script.pid, 3 * GiB)]
    run(18)
    assert script.wait(timeout=5) == -9
    assert procs.alive(server.pid) and procs.alive(agent)
    procs.stop_with_message([agent], None)


def test_ram_stop_message_says_why_and_how_to_keep_it_from_happening_again():
    text = guard.ram_stop_message(4121, ["python", "prepare.py", "--shards", "8"], int(14.1 * GiB),
                                  int(0.8 * GiB), int(30.6 * GiB))  # fmt: skip
    assert text == (
        "dibs: stopped `python prepare.py --shards 8` (pid 4121): it held 14.1G of RAM outside dibs while "
        "the machine was running out of memory (819M of 30.6G left).\n"
        "dibs: Programs outside dibs get no RAM set aside, so left running it would have stalled every program "
        "here until the kernel killed it, or something else.\n"
        "dibs: So it doesn't happen again, run it as a job: a job gets the RAM it reserves.\n"
        "dibs:   dibs run --cpus N --mem 16G --time ESTIMATE -- python prepare.py --shards 8\n"
        "dibs: Run every step that may need more than a few GB of RAM through dibs, not only GPU work. "
        "`dibs agent-help` explains how to choose N, --mem and ESTIMATE."
    )



# Telling an agent about CPU-heavy work in its terminal (#158) ---------------------------------


def test_an_agent_is_told_when_a_program_in_its_terminal_keeps_many_cores_busy(make_daemon, spawned, tmp_path, monkeypatch):
    # A program run in an agent's terminal kept 13-15 cores busy outside dibs, and nothing told the agent.
    state = {"now": time.time(), "usec": 0}
    pane = "/app.slice/app-org.gnome.Terminal.slice/tmux-spawn-f3cc.scope"
    d = make_daemon(clock=lambda: state["now"], panes=lambda: {pane: state["usec"]})
    busy = spawned(SLEEPER, env={**CLEAN_ENV, "CLAUDE_CODE_SESSION_ID": "agent-9"})
    scope = tmp_path / "cgroup" / pane.lstrip("/")
    scope.mkdir(parents=True)
    (scope / "cgroup.procs").write_text(f"{busy.pid}\n")
    monkeypatch.setattr(procs, "CGROUP_ROOT", str(tmp_path / "cgroup"))
    cores = len(d.capacity.cpus)
    monkeypatch.setattr(procs, "cpu_rate", lambda pid: cores / 2 if pid == busy.pid else 0.0)  # the program's own use

    def busy_for(seconds):
        for _ in range(seconds // 15):  # half the machine's cores busy
            state["now"] += 15
            state["usec"] += int(15 * 1e6 * cores / 2)
            d.tick()

    busy_for(60)
    assert d.notices("agent-9", state["now"])["notices"] == []  # not on a minute's burst
    busy_for(90)
    told = d.notices("agent-9", state["now"])["notices"]
    assert len(told) == 1, told
    assert f"has kept about {cores // 2} cores busy" in told[0]["message"]
    assert f"dibs run --cpus {cores // 2} --mem SIZE --time ESTIMATE -- {PY}" in told[0]["message"]
    assert procs.alive(busy.pid)  # nothing is stopped
    busy_for(150)
    assert d.notices("agent-9", state["now"])["notices"] == []  # once an hour at most


def test_a_terminal_busy_on_a_core_or_two_is_left_alone(make_daemon):
    state = {"now": time.time(), "usec": 0}
    d = make_daemon(clock=lambda: state["now"], panes=lambda: {"/app.slice/tmux-spawn-a.scope": state["usec"]})
    for _ in range(12):
        state["now"] += 15
        state["usec"] += int(15 * 1e6 * 2)  # two cores
        d.tick()
    assert [e for e in d.store.events(0) if e["kind"] == "heavy"] == []


# Naming the program the agent ran (#170) --------------------------------------------------------


def _script(tmp_path, name, helpers):
    """A script that starts `helpers` helper processes (helper.py), then sleeps."""
    (tmp_path / "helper.py").write_text("import time\ntime.sleep(60)\n")
    path = tmp_path / name
    path.write_text(
        "import subprocess, sys, time\n"
        f"for _ in range({helpers}):\n    subprocess.Popen([sys.executable, {str(tmp_path / 'helper.py')!r}])\n"
        "time.sleep(60)\n"
    )
    return path


def _agent(tmp_path, spawned, commands, shell=True):
    """An agent CLI (named claude) that runs each command through a shell, as agents run commands, or
    starts it itself when `shell` is False, as it starts a tool server."""
    lines = ["import subprocess, time"]
    for argv in commands:
        lines.append(f"subprocess.Popen({['sh', '-c', shlex.join(argv) + ' ; true'] if shell else argv!r})")
    (tmp_path / "claude").write_text("\n".join([*lines, "time.sleep(60)", ""]))
    return spawned([PY, str(tmp_path / "claude")], env={**CLEAN_ENV, "CLAUDE_CODE_SESSION_ID": "agent-9"})


def _running(root, path, count=1):
    """The pids under `root` running the Python script at `path`, once `count` of them do."""
    found = [p for p in procs.descendants(root) if (procs.cmdline(p) or [])[1:2] == [str(path)]]
    return sorted(found, key=lambda p: procs.cmdline(p)) if len(found) == count else None


@pytest.fixture
def watched_pane(make_daemon, tmp_path, monkeypatch):
    """A daemon watching one terminal pane: the processes in it are the ones placed there, and each one's
    CPU rate is what `rates` says (none otherwise)."""
    state = {"now": time.time(), "usec": 0}
    pane = "/app.slice/app-org.gnome.Terminal.slice/tmux-spawn-f3cc.scope"
    d = make_daemon(clock=lambda: state["now"], panes=lambda: {pane: state["usec"]})
    scope = tmp_path / "cgroup" / pane.lstrip("/")
    scope.mkdir(parents=True)
    monkeypatch.setattr(procs, "CGROUP_ROOT", str(tmp_path / "cgroup"))
    rates = {}
    monkeypatch.setattr(procs, "cpu_rate", lambda pid: rates.get(pid, 0.0))

    def place(*pids):
        (scope / "cgroup.procs").write_text("".join(f"{p}\n" for p in pids))

    def busy_for(seconds, cores):
        for _ in range(int(seconds // 15)):
            state["now"] += 15
            state["usec"] += int(15 * 1e6 * cores)
            d.tick()

    return d, rates, place, busy_for, lambda: d.notices("agent-9", state["now"])["notices"]


def test_the_notice_names_the_script_the_agent_ran_not_a_helper_it_started(watched_pane, spawned, tmp_path):
    # The first notice named a browser's GPU helper, started by a script the agent ran, and told the
    # agent to queue the helper: a command it never ran (#170).
    d, rates, place, busy_for, told = watched_pane
    script = _script(tmp_path, "render.py", helpers=1)
    agent = _agent(tmp_path, spawned, [[PY, str(script)]])
    [render] = wait_for(lambda: _running(agent.pid, script))
    [helper] = wait_for(lambda: _running(render, tmp_path / "helper.py"))
    place(agent.pid, procs.parent(render), render, helper)
    cores = len(d.capacity.cpus) // 2
    rates[helper] = cores
    busy_for(150, cores)
    [notice] = told()
    command = shlex.join([PY, str(script)])
    assert f"`{command}` (pid {render}) has kept about {cores} cores busy" in notice["message"]
    assert f"dibs run --cpus {cores} --mem SIZE --time ESTIMATE -- {command}\n" in notice["message"]
    assert "helper.py" not in notice["message"]


def test_the_program_named_is_the_one_whose_processes_together_keep_the_most_cores_busy(watched_pane, spawned, tmp_path):
    # A sweep running four workers at 2 cores each keeps more cores busy than one helper at 3.
    d, rates, place, busy_for, told = watched_pane
    sweep, shot = _script(tmp_path, "sweep.py", helpers=4), _script(tmp_path, "shot.py", helpers=1)
    agent = _agent(tmp_path, spawned, [[PY, str(sweep)], [PY, str(shot)]])
    [s], [t] = wait_for(lambda: _running(agent.pid, sweep)), wait_for(lambda: _running(agent.pid, shot))
    workers = wait_for(lambda: _running(s, tmp_path / "helper.py", count=4))
    [helper] = wait_for(lambda: _running(t, tmp_path / "helper.py"))
    place(agent.pid, procs.parent(s), procs.parent(t), s, t, *workers, helper)
    rates.update({**{w: 2.0 for w in workers}, helper: 3.0})
    busy_for(150, 11)
    [notice] = told()
    assert notice["message"].startswith(f"dibs: `{shlex.join([PY, str(sweep)])}` (pid {s})")


def test_each_program_in_a_terminal_gets_a_notice_and_a_rerun_of_one_within_the_hour_none(watched_pane, spawned, tmp_path):
    # A session's subagents share its terminal: a notice about one program held back the notice about
    # the next one, another program entirely, for an hour (#170).
    d, rates, place, busy_for, told = watched_pane
    first, second = _script(tmp_path, "first.py", helpers=0), _script(tmp_path, "second.py", helpers=0)
    agent = _agent(tmp_path, spawned, [[PY, str(first), "--seed", "1"], [PY, str(first), "--seed", "2"], [PY, str(second)]])
    seed1, seed2 = wait_for(lambda: _running(agent.pid, first, count=2))
    [other] = wait_for(lambda: _running(agent.pid, second))
    place(agent.pid, *{procs.parent(p) for p in (seed1, seed2, other)}, seed1, seed2, other)
    cores = len(d.capacity.cpus) // 2
    rates[seed1] = cores
    busy_for(150, cores)
    assert [n["message"].split("`")[1] for n in told()] == [shlex.join([PY, str(first), "--seed", "1"])]
    rates.clear()
    rates[seed2] = cores  # the same script again, with other arguments
    busy_for(300, cores)
    assert told() == []
    rates.clear()
    rates[other] = cores
    busy_for(150, cores)
    assert [n["message"].split("`")[1] for n in told()] == [shlex.join([PY, str(second)])]


def test_a_program_that_runs_after_the_heavy_one_ended_is_not_named(watched_pane, spawned, tmp_path):
    # Once a heavy program ended, the terminal's two-minute average stayed high, and each check named
    # whatever ran next with it: a shell waiting on a dibs job, a login shell, a branch checkout, each
    # said to have kept 4-9 cores busy (4 of the first 8 notices, #213).
    d, rates, place, busy_for, told = watched_pane
    heavy, quick = _script(tmp_path, "heavy.py", helpers=0), _script(tmp_path, "quick.py", helpers=0)
    agent = _agent(tmp_path, spawned, [[PY, str(heavy)], [PY, str(quick)]])
    [h], [q] = wait_for(lambda: _running(agent.pid, heavy)), wait_for(lambda: _running(agent.pid, quick))
    place(agent.pid, procs.parent(h), procs.parent(q), h, q)
    cores = len(d.capacity.cpus) // 2
    rates[h] = cores
    busy_for(150, cores)
    assert [n["message"].split("`")[1] for n in told()] == [shlex.join([PY, str(heavy)])]
    place(agent.pid, procs.parent(q), q)  # the heavy one has ended; the other runs on a core
    rates.clear()
    rates[q] = 1.0
    busy_for(150, 1)
    assert told() == [] and len([e for e in d.store.events(0) if e["kind"] == "heavy"]) == 1


def test_the_notice_gives_the_cores_the_program_itself_keeps_busy(watched_pane, spawned, tmp_path):
    # A program kept about 10 cores busy from its start. Told under a minute in, its notice gave the
    # terminal's two-minute average, which counts the time before it started: about 5 cores, and
    # `--cpus 5`, half of what it used, "for 2 minutes" (#217).
    d, rates, place, busy_for, told = watched_pane
    script = _script(tmp_path, "sweep.py", helpers=0)
    agent = _agent(tmp_path, spawned, [[PY, str(script)]])
    [s] = wait_for(lambda: _running(agent.pid, script))
    place(agent.pid, procs.parent(s), s)
    cores = len(d.capacity.cpus)
    busy_for(60, 0)
    rates[s] = cores  # it starts, on every core
    busy_for(75, cores)
    [notice] = told()
    assert f"has kept about {cores} cores busy for a minute outside dibs" in notice["message"]
    assert f"dibs run --cpus {cores} --mem SIZE" in notice["message"]


def test_a_terminal_busy_with_many_small_programs_names_none(watched_pane, spawned, tmp_path):
    # A terminal shared by many subagents averaged just over the threshold from many short-lived
    # processes, none using even half a core. The notice named one of them, a dibs status command, as
    # having kept about 4 cores busy for 2 minutes (#219).
    d, rates, place, busy_for, told = watched_pane
    scripts = [_script(tmp_path, f"poll{i}.py", helpers=0) for i in range(3)]
    agent = _agent(tmp_path, spawned, [[PY, str(s)] for s in scripts])
    pids = [wait_for(lambda s=s: _running(agent.pid, s))[0] for s in scripts]
    place(agent.pid, *{procs.parent(p) for p in pids}, *pids)
    rates.update({p: 1.0 for p in pids})
    busy_for(150, len(d.capacity.cpus) // 2)
    assert told() == [] and [e for e in d.store.events(0) if e["kind"] == "heavy"] == []


def test_the_cores_given_are_never_more_than_the_terminal_used(watched_pane, spawned, tmp_path):
    # A process read within milliseconds of its start can show many cores from one tick of CPU time:
    # the notice's figure, and its --cpus, can't be more than the whole terminal used (#219).
    d, rates, place, busy_for, told = watched_pane
    script = _script(tmp_path, "sweep.py", helpers=0)
    agent = _agent(tmp_path, spawned, [[PY, str(script)]])
    [s] = wait_for(lambda: _running(agent.pid, script))
    place(agent.pid, procs.parent(s), s)
    cores = len(d.capacity.cpus) // 2
    rates[s] = 10 * len(d.capacity.cpus)
    busy_for(150, cores)
    [notice] = told()
    assert f"has kept about {cores} cores busy" in notice["message"]
    assert f"dibs run --cpus {cores} --mem SIZE" in notice["message"]


def test_terminals_seen_for_the_first_time_are_watched_without_an_error(make_daemon, caplog):
    # A terminal's first sample has none before it. The check that the last interval was busy (#213)
    # read one anyway: the watch failed at each new terminal and skipped the others that pass.
    state = {"now": time.time()}
    panes = {"/app.slice/tmux-spawn-a.scope": 0, "/app.slice/tmux-spawn-b.scope": 0}
    d = make_daemon(clock=lambda: state["now"], panes=lambda: dict(panes))
    caplog.set_level(logging.INFO, logger="dibs")
    for _ in range(3):
        state["now"] += 15
        d.tick()
    assert [r.getMessage() for r in caplog.records if "failed" in r.getMessage()] == []


def test_a_tool_server_the_agent_cli_started_itself_gets_no_notice(watched_pane, spawned, tmp_path):
    # An agent CLI starts its tool servers itself, with no shell in between: it never ran them as
    # commands, and can't queue them.
    d, rates, place, busy_for, told = watched_pane
    server = _script(tmp_path, "server.py", helpers=1)
    agent = _agent(tmp_path, spawned, [[PY, str(server)]], shell=False)
    [srv] = wait_for(lambda: _running(agent.pid, server))
    [helper] = wait_for(lambda: _running(srv, tmp_path / "helper.py"))
    place(agent.pid, srv, helper)
    cores = len(d.capacity.cpus) // 2
    rates[helper] = cores
    busy_for(150, cores)
    assert told() == [] and [e for e in d.store.events(0) if e["kind"] == "heavy"] == []


# Runs that reserved VRAM and never used the GPU (#139) -----------------------------------------


@pytest.mark.parametrize("blind", [False, True])
def test_a_job_that_reserved_vram_and_never_used_the_gpu_records_a_peak_of_zero(make_daemon, tmp_path, blind):
    # 13 of 17 finished jobs that reserved VRAM in an hour never touched the GPU, and nothing told their
    # agents. A peak of 0 says so, but only where dibs could see the GPU's processes at all.
    backend = FakeBackend()
    backend.blind = blind
    d = make_daemon(backend=backend)
    resp = d.submit({"argv": [PY, "-c", "pass"], "cwd": str(tmp_path), "env": CLEAN_ENV, "session": "s",
                     "request": {"cpus": 1, "mem": GiB, "vram": GiB, "gpus": None, "time": 60}})  # fmt: skip
    job_id = resp["job"]["id"]
    run_until(d, lambda: d.store.get_job(job_id).state == State.DONE)
    assert d.store.get_job(job_id).peak_vram == (None if blind else 0)


# Folders the guard leaves alone (#390) ----------------------------------------------------------


@pytest.fixture
def folders(tmp_path):
    """A folder on the guard's allow list, and one that isn't."""
    allowed, other = tmp_path / "allowed", tmp_path / "other"
    (allowed / "deep").mkdir(parents=True)
    other.mkdir()
    return allowed, other


def _allowing(folder, **kw):
    return Config(guard_allow_folders=(os.path.realpath(folder),), **kw)


def _child_running(parent, argv0=PY):
    child = wait_for(lambda: next(iter(procs.descendants(parent)), None))
    exec_done(child, argv0)
    return child


def test_a_gpu_program_in_an_allowed_folder_is_left_alone(world, spawned, folders):
    allowed, other = folders
    d, backend = world(_allowing(allowed))
    inside = spawned(SLEEPER, cwd=allowed / "deep", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elsewhere = spawned(SLEEPER, cwd=other)
    backend.procs = [GpuProcess(inside.pid, 0, GiB), GpuProcess(elsewhere.pid, 0, GiB)]
    d.tick()
    assert elsewhere.wait(timeout=5) == -9
    assert procs.alive(inside.pid) and outside(d)[inside.pid] == "in an allowed folder"
    assert [(e["kind"], e["pid"]) for e in d.store.events(0)] == [("stop", elsewhere.pid)]


def test_what_an_allowed_program_started_is_left_alone_after_it_changed_folder(world, spawned, folders):
    allowed, other = folders
    d, backend = world(_allowing(allowed))
    script = f"(cd {shlex.quote(str(other))} && exec {shlex.join(SLEEPER)}); true"
    shell = spawned(["sh", "-c", script], cwd=allowed)
    child = _child_running(shell.pid)
    backend.procs = [GpuProcess(child, 0, GiB)]
    d.tick()
    assert procs.alive(child) and outside(d) == {child: "in an allowed folder"}
    procs.stop_with_message([shell.pid], None)


def test_the_folder_of_the_terminal_itself_does_not_cover_its_panes(world, spawned, folders):
    # A tmux server or terminal started in an allowed folder starts every pane: its folder isn't theirs.
    allowed, other = folders
    d, backend = world(_allowing(allowed))
    terminal = (
        "import os, sys, time\n"
        "pid, fd = os.forkpty()\n"
        f"if not pid:\n    os.chdir({str(other)!r})\n    os.execv(sys.executable, {SLEEPER!r})\n"
        "time.sleep(60)\n"
    )
    server = spawned([PY, "-c", terminal], cwd=allowed)
    pane = _child_running(server.pid)
    backend.procs = [GpuProcess(pane, 0, GiB)]
    d.tick()
    wait_for(lambda: not procs.alive(pane))


def test_stopping_a_program_spares_what_it_started_in_an_allowed_folder(world, spawned, folders):
    allowed, other = folders
    d, backend = world(_allowing(allowed))
    script = f"(cd {shlex.quote(str(allowed))} && exec {shlex.join(SLEEPER)}) ; true"
    shell = spawned(["sh", "-c", script], cwd=other, start_new_session=True)
    child = _child_running(shell.pid)
    backend.procs = [GpuProcess(shell.pid, 0, GiB)]
    d.tick()
    assert shell.wait(timeout=5) == -9
    assert procs.alive(child) and procs.state(child) != "T"
    os.kill(child, 9)


def test_the_ram_guard_stops_the_largest_program_outside_the_allowed_folders(short_world, spawned, folders):
    allowed, other = folders
    d, state, run, place = short_world(_allowing(allowed))
    inside = spawned(SLEEPER, env=CLEAN_ENV, cwd=allowed)
    elsewhere = spawned(SLEEPER, env=CLEAN_ENV, cwd=other)
    place(inside.pid), place(elsewhere.pid)
    state["programs"] = [(inside.pid, 9 * GiB), (elsewhere.pid, 3 * GiB)]
    run(18)
    assert elsewhere.wait(timeout=5) == -9 and procs.alive(inside.pid)


@pytest.mark.parametrize("mode", ["all", "off"])
def test_no_heavy_work_notice_for_a_program_in_an_allowed_folder(
    make_daemon, spawned, folders, tmp_path, monkeypatch, mode
):
    allowed, other = folders
    state = {"now": time.time(), "usec": 0}
    pane = "/app.slice/tmux-spawn-f3cc.scope"
    d = make_daemon(config=_allowing(allowed, guard=mode), clock=lambda: state["now"],
                    panes=lambda: {pane: state["usec"]})  # fmt: skip
    scope = tmp_path / "cgroup" / pane.lstrip("/")
    scope.mkdir(parents=True)
    monkeypatch.setattr(procs, "CGROUP_ROOT", str(tmp_path / "cgroup"))
    rates = {}
    monkeypatch.setattr(procs, "cpu_rate", lambda pid: rates.get(pid, 0.0))
    cores = len(d.capacity.cpus)

    def busy_for(seconds):
        for _ in range(seconds // 15):
            state["now"] += 15
            state["usec"] += int(15 * 1e6 * cores)
            d.tick()

    inside = spawned(SLEEPER, cwd=allowed, env=CLEAN_ENV)
    (scope / "cgroup.procs").write_text(f"{inside.pid}\n")
    rates[inside.pid] = cores
    busy_for(180)
    assert [e for e in d.store.events(0) if e["kind"] == "heavy"] == []
    elsewhere = spawned(SLEEPER, cwd=other, env=CLEAN_ENV)
    (scope / "cgroup.procs").write_text(f"{inside.pid}\n{elsewhere.pid}\n")
    rates[elsewhere.pid] = cores / 2
    busy_for(60)
    [told] = [e for e in d.store.events(0) if e["kind"] == "heavy"]
    # The allowed program's cores aren't counted as the other's.
    assert told["pid"] == elsewhere.pid and f"about {max(1, round(cores / 2))} cores" in told["message"]


# GPU memory held outside dibs (#384) ------------------------------------------------------------


def _submit_gpu(d, tmp_path, vram, **request):
    """A job asking for this much GPU memory, as its id."""
    return submit(d, tmp_path, SLEEPER, vram=vram, **request)


def test_with_the_guard_off_gpu_memory_outside_dibs_is_shown_and_planned_around(world, spawned, tmp_path):
    d, backend = world(Config(guard="off"))
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, int(3.4 * GiB))]
    d.tick()
    assert outside(d) == {p.pid: "the guard is off"}
    assert d.snapshot()["outside"]["vram"] == {"0": int(3.4 * GiB)}
    assert "Outside dibs, left alone" in render_queue(d.snapshot(), color=False)
    big = _submit_gpu(d, tmp_path, 6 * GiB)
    small = _submit_gpu(d, tmp_path, 3 * GiB)
    d.tick()
    assert job(d, big).state == State.QUEUED and job(d, small).state == State.RUNNING
    assert procs.alive(p.pid) and d.store.events(0) == []


def test_a_job_that_cant_fit_beside_outside_gpu_memory_has_no_predicted_start(world, spawned, tmp_path):
    d, backend = world(Config(guard="off"))
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, int(3.4 * GiB))]
    d.tick()
    big = _submit_gpu(d, tmp_path, 6 * GiB)
    d.tick()
    [view] = [j for j in d.snapshot()["jobs"] if j["id"] == big]
    assert view["predicted_start"] is None
    assert view["waiting_for"] == "needs 6G VRAM (4.6G free, 3.4G in use outside dibs)"
    # It only has to wait, so it isn't told it can't run here.
    said = render_submit(view, time.time())
    assert "queued, with no start time until programs outside dibs free memory: needs 6G VRAM" in said
    listed = render_queue(d.snapshot(), color=False)
    assert "can't run" not in said + listed and "waits: needs 6G VRAM" in listed
    backend.procs = []
    p.kill()


def test_with_the_guard_off_a_job_borrows_only_what_programs_outside_leave(world, spawned, tmp_path):
    d, backend = world(Config(guard="off"))
    p = spawned(["sleep", "60"])
    job_id = _gpu_job(d, tmp_path, 3 * GiB, [PY, "-c", "import time; time.sleep(60)"], retry=False)
    pid = _job_python_pid(d, job_id)
    backend.procs = [GpuProcess(pid, 0, int(4.5 * GiB)), GpuProcess(p.pid, 0, int(3.4 * GiB))]
    for _ in range(3):
        d.tick()
    assert d.store.get_job(job_id).state == State.RUNNING  # 4.6G is left beside the program
    backend.procs = [GpuProcess(pid, 0, int(4.7 * GiB)), GpuProcess(p.pid, 0, int(3.4 * GiB))]
    run_until(d, lambda: d.store.get_job(job_id).state == State.FAILED)
    assert d.store.get_job(job_id).reason.startswith("stopped: used 4.7G VRAM on GPU 0, reserved 3G")


@pytest.mark.parametrize("mode", ["all", "warn"])
def test_gpu_memory_of_a_program_the_guard_leaves_alone_is_planned_around(world, spawned, folders, tmp_path, mode):
    allowed, _ = folders
    d, backend = world(_allowing(allowed, guard=mode))
    p = spawned(SLEEPER, cwd=allowed)
    backend.procs = [GpuProcess(p.pid, 0, int(3.4 * GiB))]
    d.tick()
    big = _submit_gpu(d, tmp_path, 6 * GiB)
    d.tick()
    assert job(d, big).state == State.QUEUED and procs.alive(p.pid)


def test_gpu_memory_of_a_program_the_guard_stops_is_not_planned_around(world, spawned, folders, tmp_path):
    allowed, other = folders
    d, backend = world(_allowing(allowed))
    p = spawned(SLEEPER, cwd=other)
    backend.procs = [GpuProcess(p.pid, 0, int(3.4 * GiB))]
    d.tick()
    big = _submit_gpu(d, tmp_path, 6 * GiB)  # still listed by the driver: stopping it takes a moment
    assert job(d, big).state == State.RUNNING


def test_gpu_memory_outside_dibs_takes_first_from_what_dibs_doesnt_hand_out(make_daemon, spawned, tmp_path):
    backend = FakeBackend()
    d = make_daemon(config=Config(guard="off", vram=6 * GiB), cap=capacity(gpus=[Gpu(0, "GPU-fake-0", "Fake GPU", 6 * GiB)]),
                    backend=backend)  # fmt: skip
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, 2 * GiB)]  # the 2G of the 8G card dibs leaves
    d.tick()
    whole = _submit_gpu(d, tmp_path, 6 * GiB)
    assert job(d, whole).state == State.RUNNING


def test_gpu_memory_a_program_outside_let_go_of_for_a_moment_stays_planned_around(make_daemon, spawned, tmp_path):
    state = {"now": time.time()}
    backend = FakeBackend()
    d = make_daemon(config=Config(guard="off"), backend=backend, clock=lambda: state["now"])
    p = spawned(["sleep", "60"])
    backend.procs = [GpuProcess(p.pid, 0, int(3.4 * GiB))]
    d.tick()
    backend.procs = []
    state["now"] += 5
    d.tick()
    big = _submit_gpu(d, tmp_path, 6 * GiB)
    assert job(d, big).state == State.QUEUED
    state["now"] += 31
    d.tick()
    assert job(d, big).state == State.RUNNING


ALL_OF_GPU = "all of GPU 0 (7.6G, with 410M in use outside dibs)"  # dibs writes under 1G in MiB


def _beside_a_program_dibs_wont_stop(world):
    """An 8G card with another user's program, which the guard leaves alone, holding 0.4G of it."""
    d, backend = world()
    backend.procs = [GpuProcess(1, 0, int(0.4 * GiB))]
    d.tick()
    return d, backend


def _view(d, job_id):
    [view] = [j for j in d.snapshot()["jobs"] if j["id"] == job_id]
    return view


def test_a_job_asking_for_all_the_vram_gets_what_programs_dibs_wont_stop_leave(world, tmp_path):
    # #384: it must not wait forever beside them: they're part of the machine, like the desktop.
    d, _ = _beside_a_program_dibs_wont_stop(world)
    echo = [PY, "-c", "import os, time; print(os.environ['DIBS_VRAM'], flush=True); time.sleep(60)"]
    job_id = submit(d, tmp_path, echo, vram=8 * GiB)
    j = job(d, job_id)
    assert j.state == State.RUNNING and j.vram_beside == int(0.4 * GiB)
    log_file = d.paths.job_dir(job_id) / "output.log"
    wait_for(lambda: log_file.exists() and str(8 * GiB - int(0.4 * GiB)) in log_file.read_text())
    view = _view(d, job_id)
    assert f"It has {ALL_OF_GPU}." in render_submit(view, time.time())
    assert ALL_OF_GPU in render_show(view, time.time())
    assert "7.6G" in render_queue(d.snapshot(), color=False)


def test_a_job_asking_for_all_the_vram_waits_while_another_job_holds_some(world, tmp_path):
    d, _ = _beside_a_program_dibs_wont_stop(world)
    other = submit(d, tmp_path, SLEEPER, vram=GiB)
    job_id = submit(d, tmp_path, SLEEPER, vram=8 * GiB)
    d.tick()
    assert job(d, other).state == State.RUNNING and job(d, job_id).state == State.QUEUED
    view = _view(d, job_id)
    assert view["waiting_for"] == f"needs {ALL_OF_GPU}, of which 6.6G is free"
    assert view["predicted_start"] is not None
    assert ALL_OF_GPU in render_show(view, time.time())
    d.cancel([other])
    run_until(d, lambda: job(d, job_id).state == State.RUNNING)


def test_the_retry_with_all_the_vram_runs_beside_a_program_dibs_wont_stop(world, tmp_path):
    d, backend = _beside_a_program_dibs_wont_stop(world)
    job_id = _gpu_job(d, tmp_path, 6 * GiB, SLEEPER, retry=True)
    pid = _job_python_pid(d, job_id)
    backend.procs.append(GpuProcess(pid, 0, int(7.7 * GiB)))  # past what's left beside the program
    run_until(d, lambda: job(d, job_id).attempts and job(d, job_id).state == State.RUNNING)
    j = job(d, job_id)
    assert j.request.vram == 8 * GiB and j.vram_beside == int(0.4 * GiB)
