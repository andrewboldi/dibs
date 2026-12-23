"""Telling a session when what its jobs ask for and don't use keeps others waiting (#361, #413)."""

from conftest import FakeBackend, capacity, run_until
from test_daemon import PY, finished, job, submit

from dibs.gpu import GpuProcess
from dibs.machine import Config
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
