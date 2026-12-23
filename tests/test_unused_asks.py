"""Telling a session when what its jobs ask for and don't use keeps others waiting (#361, #413)."""

import pytest
from conftest import FakeBackend, capacity, run_until
from test_advice import _runs
from test_daemon import PY, finished, job, submit

from dibs.gpu import GpuProcess
from dibs.machine import Config
from dibs.model import State
from dibs.units import GiB


class Rig:
    """A daemon with a clock a test moves on, and jobs that run until the test ends them."""

    def __init__(self, make_daemon, tmp_path, **kw):
        self.now = [1_000_000.0]
        self.backend = FakeBackend()
        self.backend.util = {0: 50.0}  # busy: no idle notice
        self.d = make_daemon(backend=self.backend, clock=lambda: self.now[0], slept=lambda: 0.0, **kw)
        self.tmp_path, self.go, self.ids = tmp_path, tmp_path / "go", []

    def submit(self, argv=None, **kw):
        wait = f"import os, time\nwhile not os.path.exists({str(self.go)!r}): time.sleep(0.02)"
        self.ids.append(submit(self.d, self.tmp_path, argv or [PY, "-c", wait], time_=3600, **kw))
        return self.ids[-1]

    def holds(self, job_id, *, vram=None, mem=None):
        """Job `job_id` holds this much from here on."""
        run_until(self.d, lambda: job(self.d, job_id).shim_pid)
        if vram is not None:
            self.backend.procs.append(GpuProcess(job(self.d, job_id).shim_pid, 0, vram))
        if mem is not None:  # no scopes here to read it from
            holder = job(self.d, job_id)
            holder.peak_mem = mem
            self.d.store.update_job(holder)
        self.d.tick()

    def after(self, seconds):
        self.now[0] += seconds
        self.d.tick()

    def told(self, session, part):
        return [n["message"] for n in self.d.notices(session, self.now[0])["notices"] if part in n["message"]]

    def end(self):
        self.go.touch()
        run_until(self.d, lambda: all(finished(self.d, i) for i in self.ids))


def test_a_running_job_holding_far_under_its_gpu_ask_while_another_waits_is_told_once(make_daemon, tmp_path):
    # #361: on 12-08 a job asked for all 8G, held at most 2.5G, and a 1G job waited about an hour behind it.
    rig = Rig(make_daemon, tmp_path)
    holder = rig.submit(vram=8 * GiB, session="s1")
    rig.holds(holder, vram=int(2.5 * GiB))
    waiting = rig.submit(vram=1 * GiB, session="s2")
    rig.after(240)
    assert rig.told("s1", "has held at most") == []  # not before 5 minutes
    rig.after(90)
    assert rig.told("s1", "has held at most") == [
        f"Job {holder} ({job(rig.d, holder).name}) asked for 8G of GPU memory and has held at most 2.5G of it, while "
        f"job {waiting} waits for GPU memory that the rest would cover: --vram 3G would size its next run. A job that "
        "needs the GPU to itself, such as a timing run, can keep its ask."
    ]
    assert rig.told("s2", "has held at most") == []
    rig.after(3600)
    assert rig.told("s1", "has held at most") == []  # once
    rig.end()


def test_a_running_job_holding_far_under_its_ram_ask_while_another_waits_for_ram_is_told_once(make_daemon, tmp_path):
    # #361, comment: on 12-21 a job asked for 7G of RAM and peaked at 1.3G, while a 10G job of the same session
    # waited 12.5 minutes for RAM.
    rig = Rig(make_daemon, tmp_path, config=Config(borrow_ram=False), cap=capacity(mem=16 * GiB))
    holder = rig.submit(mem=7 * GiB, session="s1")
    rig.holds(holder, mem=int(1.3 * GiB))
    waiting = rig.submit(mem=10 * GiB, session="s1")
    rig.after(330)
    assert rig.told("s1", "has held at most") == [
        f"Job {holder} ({job(rig.d, holder).name}) asked for 7G of RAM and has held at most 1.3G of it, while "
        f"job {waiting} waits for RAM that the rest would cover: --mem 1.5G would size its next run. A job that "
        "needs more later in its run can keep its ask."
    ]
    rig.after(3600)
    assert rig.told("s1", "has held at most") == []
    rig.end()


def test_no_notice_when_nothing_waits(make_daemon, tmp_path):
    rig = Rig(make_daemon, tmp_path)
    holder = rig.submit(vram=8 * GiB, mem=7 * GiB, session="s1")
    rig.holds(holder, vram=1 * GiB, mem=1 * GiB)
    rig.after(600)
    assert rig.told("s1", "has held at most") == []
    rig.end()


def test_no_notice_when_the_job_holds_over_half_its_ask(make_daemon, tmp_path):
    rig = Rig(make_daemon, tmp_path, config=Config(borrow_ram=False), cap=capacity(mem=16 * GiB))
    holder = rig.submit(vram=8 * GiB, mem=7 * GiB, session="s1")
    rig.holds(holder, vram=int(4.5 * GiB), mem=4 * GiB)
    rig.submit(vram=1 * GiB, mem=10 * GiB, session="s2")
    rig.after(600)
    assert rig.told("s1", "has held at most") == []
    rig.end()


def test_no_notice_when_what_the_job_leaves_wouldnt_cover_the_waiting_job(make_daemon, tmp_path):
    rig = Rig(make_daemon, tmp_path)
    holder = rig.submit(vram=8 * GiB, session="s1")
    rig.holds(holder, vram=3 * GiB)
    rig.submit(vram=6 * GiB, session="s2")  # 5G would be free
    rig.after(600)
    assert rig.told("s1", "has held at most") == []
    rig.end()


def _sweep(rig, peaks=(1.1, 2.1, 1.0), ask=int(4.5 * GiB)):
    """A script of s1's whose earlier runs finished holding `peaks` (in G) of the `ask` they got: submit(n) submits
    its nth run now."""
    script = rig.tmp_path / "train.py"
    script.write_text(f"import os, time\nwhile not os.path.exists({str(rig.go)!r}): time.sleep(0.02)\n")
    for i, peak in enumerate(peaks):
        _runs(rig.d, rig.tmp_path, script, 1, request={"gpus": 1, "vram": ask}, peak_vram=int(peak * GiB),
              args=[f"old{i}"], start=990_000.0 + i * 1000)  # fmt: skip
    return lambda n, **kw: rig.submit([PY, str(script), str(n)], **{"vram": ask, "session": "s1", **kw})


def test_a_sessions_jobs_waiting_behind_its_own_on_asks_far_above_what_runs_held_are_told_once(make_daemon, tmp_path):
    # #413: on 12-17 four 4.5G jobs of one session ran one at a time on the 8G card, peaking at 1.1, 2.1, 1.0 and 0.3G.
    rig = Rig(make_daemon, tmp_path)
    run = _sweep(rig)
    first, *rest = [run(n) for n in range(4)]
    rig.holds(first, vram=int(0.3 * GiB))
    rig.after(30)
    assert rig.told("s1", "for GPU memory behind") == [
        f"Jobs {rest[0]}-{rest[-1]} wait for GPU memory behind your job {first}: each asks for 4.5G, and the last 3 "
        "runs of train.py held at most 2.1G. Asks of 3G would let two run at once, unless your jobs size their work "
        "from DIBS_VRAM."
    ]
    # 5 minutes on, the running job holds far under its ask, but only its own session's jobs wait: told once.
    rig.after(600)
    assert rig.told("s1", "GPU memory") == []
    rig.end()


def test_the_running_jobs_own_notice_still_names_another_sessions_waiting_job(make_daemon, tmp_path):
    # #413, #361: what the sweep's notice covers isn't said twice; a job of another session isn't covered by it.
    rig = Rig(make_daemon, tmp_path)
    run = _sweep(rig)
    first, second = run(0), run(1)
    other = rig.submit(vram=5 * GiB, session="s2")
    rig.holds(first, vram=int(0.3 * GiB))
    rig.after(330)
    sweep, own = rig.told("s1", "GPU memory")
    assert sweep.startswith(f"Job {second} waits for GPU memory behind your job {first}: it asks for 4.5G, ")
    assert f"while job {other} waits for GPU memory that the rest would cover" in own
    rig.end()


@pytest.mark.parametrize("peaks", [(3.8, 4.2, 4.0), (1.1, 2.1)])
def test_no_sweep_notice_when_the_runs_held_near_their_asks_or_are_too_few(make_daemon, tmp_path, peaks):
    rig = Rig(make_daemon, tmp_path)
    run = _sweep(rig, peaks=peaks)
    first = run(0)
    run(1), run(2)
    rig.holds(first, vram=int(0.3 * GiB))
    rig.after(30)
    assert rig.told("s1", "for GPU memory behind") == []
    rig.end()


def test_no_sweep_notice_when_another_sessions_job_keeps_them_waiting(make_daemon, tmp_path):
    rig = Rig(make_daemon, tmp_path)
    run = _sweep(rig)
    mine = rig.submit(vram=1 * GiB, session="s1")
    rig.submit(vram=6 * GiB, session="s2")
    run(0), run(1)
    rig.holds(mine, vram=int(0.3 * GiB))
    rig.after(30)
    assert rig.told("s1", "for GPU memory behind") == []
    rig.end()


def test_the_sweep_notice_says_when_an_ask_that_low_was_stopped(make_daemon, tmp_path):
    rig = Rig(make_daemon, tmp_path)
    run = _sweep(rig)
    _runs(rig.d, rig.tmp_path, rig.tmp_path / "train.py", 1, request={"gpus": 1, "vram": 4 * GiB}, peak_vram=int(4.2 * GiB),
          state=State.FAILED, reason="stopped: used 4.2G VRAM on GPU 0, reserved 4G", args=["big"], start=980_000.0)  # fmt: skip
    first = run(0)
    run(1)
    rig.holds(first, vram=int(0.3 * GiB))
    rig.after(30)
    (told,) = rig.told("s1", "for GPU memory behind")
    assert told.endswith(f"from DIBS_VRAM. Job {4} was stopped for going over a 4G ask.")
    rig.end()


def test_a_sweep_of_over_asking_jobs_gives_one_unused_notice_an_hour(make_daemon, tmp_path):
    # #361: each job of a long sweep that asks for far more than it holds would otherwise send its own notice.
    rig = Rig(make_daemon, tmp_path)
    script = tmp_path / "sweep.py"
    script.write_text(f"import os, time\nwhile not os.path.exists({str(rig.go)!r}): time.sleep(0.02)\n")
    sweep = [rig.submit([PY, str(script), str(n)], vram=int(2.5 * GiB), session="s1") for n in range(3)]
    for job_id in sweep:
        rig.holds(job_id, vram=GiB // 2)
    rig.submit(vram=2 * GiB, session="s2")
    rig.after(330)
    (first,) = rig.told("s1", "has held at most")
    assert first.startswith(f"Job {sweep[0]} ")
    rig.after(1800)
    assert rig.told("s1", "has held at most") == []
    # An hour on, a job the limit held back is told, as with the overrun notice; each job still only once.
    later = []
    for _ in range(4):
        rig.after(3600)
        later += rig.told("s1", "has held at most")
    assert [m.split(" (")[0] for m in later] == [f"Job {i}" for i in sweep[1:]]
    rig.end()
