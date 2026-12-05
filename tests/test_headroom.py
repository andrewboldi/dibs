"""While the machine has RAM free, a job's hard RAM limit sits one growth step above its request, with
the plan still counting the request: a fast jump past the request is caught by dibs's next look, not
killed by the kernel (#249)."""

from conftest import capacity, run_until
from test_daemon import PY, finished, job, submit

from dibs import launcher
from dibs.daemon import _ram_kill_reason
from dibs.machine import Config
from dibs.units import GiB

WAIT = "import os, time\nwhile not os.path.exists({!r}): time.sleep(0.02)"


def _daemon(make_daemon, monkeypatch, *, used, borrow=True, mem=16 * GiB):
    """A machine of `mem` (16G) with `used` of it in use, and the hard limits dibs launches jobs with. borrow
    None: the default, off (#339)."""
    limits = {}
    real = launcher.launch

    def launch(j, paths, **kw):
        limits[j.id] = kw.get("mem_limit")
        return real(j, paths, **kw)

    monkeypatch.setattr(launcher, "launch", launch)
    config = Config() if borrow is None else Config(borrow_ram=borrow)
    d = make_daemon(config=config, cap=capacity(mem=mem), meminfo=lambda: (mem, used))
    return d, limits


def test_a_job_gets_a_step_of_headroom_while_the_machine_has_room(make_daemon, tmp_path, monkeypatch):
    d, limits = _daemon(make_daemon, monkeypatch, used=4 * GiB)
    go = tmp_path / "go"
    a = submit(d, tmp_path, [PY, "-c", WAIT.format(str(go))], mem=2 * GiB)
    assert limits[a] == 3 * GiB and job(d, a).hard_limit == 3 * GiB  # 2G and a 1G step
    assert job(d, a).ram_limit is None  # the plan still counts 2G
    go.touch()
    run_until(d, lambda: finished(d, a))


def test_no_headroom_without_room(make_daemon, tmp_path, monkeypatch):
    for borrow in (True, None):  # 2G available
        d, limits = _daemon(make_daemon, monkeypatch, used=14 * GiB, borrow=borrow)
        a = submit(d, tmp_path, [PY, "-c", "pass"], mem=2 * GiB)
        assert limits[a] is None and job(d, a).hard_limit is None
        run_until(d, lambda: finished(d, a))
        d.close()


def test_by_default_headroom_comes_only_from_ram_nobody_reserved(make_daemon, tmp_path, monkeypatch):
    # #339, choice (b) of #249: with RAM planned by what jobs ask for, a job still launches a step above its
    # request, so a quick jump past it isn't killed, but only into RAM nobody reserved: not into RAM
    # another job reserved and isn't using.
    d, limits = _daemon(make_daemon, monkeypatch, used=4 * GiB, borrow=None)
    go = tmp_path / "go"
    wait = [PY, "-c", WAIT.format(str(go))]
    a = submit(d, tmp_path, wait, mem=2 * GiB)
    assert limits[a] == 3 * GiB  # 10G left that nobody reserved
    b = submit(d, tmp_path, [*wait, "b"], mem=8 * GiB)
    j = job(d, b)
    j.history_mem = GiB  # sized by its earlier runs: not a young job still growing into its 8G
    d.store.update_job(j)
    c = submit(d, tmp_path, [*wait, "c"], mem=GiB)
    assert limits[c] is None  # the free RAM it would jump into is b's, reserved and unused
    go.touch()
    run_until(d, lambda: all(finished(d, i) for i in (a, b, c)))


def test_by_default_headroom_never_reaches_into_headroom_given_before(make_daemon, tmp_path, monkeypatch):
    # Review of #339: a 16G job launched with a 20G limit, and a later 10G one was given 12.5G: 32.5G of
    # limits on 32G, as the RAM nobody reserved left out the first job's unused headroom.
    d, limits = _daemon(make_daemon, monkeypatch, used=GiB // 4, borrow=None, mem=32 * GiB)
    go = tmp_path / "go"
    wait = [PY, "-c", WAIT.format(str(go))]
    a = submit(d, tmp_path, wait, mem=16 * GiB)
    assert limits[a] == 20 * GiB
    j = job(d, a)
    j.history_mem = GiB  # sized by its earlier runs: not a young job still growing into its 16G
    d.store.update_job(j)
    c = submit(d, tmp_path, [*wait, "c"], mem=10 * GiB)
    assert limits[c] is None  # 5.75G nobody reserved, 4G of it a's headroom: no room for a 2.5G step
    go.touch()
    run_until(d, lambda: finished(d, a) and finished(d, c))


def test_headroom_granted_in_one_pass_doesnt_compound(make_daemon, tmp_path, monkeypatch):
    # 6G available: the first 2G job and its 1G step leave 3G; the second's would leave 0.
    d, limits = _daemon(make_daemon, monkeypatch, used=10 * GiB)
    go = tmp_path / "go"
    hold = [PY, "-c", "import time; time.sleep(30)"]
    blocker = submit(d, tmp_path, [PY, "-c", WAIT.format(str(go))], cpus=len(d.capacity.cpus), mem=GiB // 2)
    first = submit(d, tmp_path, hold, mem=2 * GiB)
    second = submit(d, tmp_path, [*hold, "x"], mem=2 * GiB)
    assert limits[blocker] == int(1.5 * GiB)
    go.touch()
    run_until(d, lambda: job(d, first).started and job(d, second).started)
    given = sorted(limits[j] or 0 for j in (first, second))
    assert given == [0, 3 * GiB]
    d.cancel([first, second])
    run_until(d, lambda: finished(d, first) and finished(d, second))


def test_a_job_using_its_headroom_is_recorded_as_grown_even_without_room(make_daemon, tmp_path, monkeypatch):
    raised = []
    monkeypatch.setattr(launcher, "raise_oom_score", lambda j: raised.append(j.id))
    d, limits = _daemon(make_daemon, monkeypatch, used=4 * GiB)
    go = tmp_path / "go"
    a = submit(d, tmp_path, [PY, "-c", WAIT.format(str(go))], mem=2 * GiB)
    d.set_mem_limit = lambda j, limit: False  # and raising the limit fails: the kernel already let it
    d._meminfo = lambda: (16 * GiB, int(15.5 * GiB))  # no room for growth now: not even unreserved RAM
    d._outside_mem = lambda now, running: int(13.5 * GiB)
    d._held = {a: int(2.5 * GiB)}
    d._grow(d.clock())
    grown = job(d, a)
    assert grown.ram_limit == 3 * GiB and grown.grew_borrowed and raised == [a]
    go.touch()
    run_until(d, lambda: finished(d, a))


def test_a_kill_at_the_headroom_limit_names_it():
    from dibs.model import Job, Request, State

    j = Job(id=1, name="x", argv=["x"], cwd="/w", env={}, session="s", session_label="w·s",
            request=Request(cpus=1, mem=2 * GiB, gpus=0, vram=0, time=60.0), submitted=0.0, tag=0.0,
            state=State.RUNNING, output="/dev/null", hard_limit=3 * GiB)  # fmt: skip
    said = "killed: went over its RAM limit of 3G (2G reserved, the rest room dibs gave it while the machine had RAM free)"
    assert _ram_kill_reason(j, {"hit_limit": True}).startswith(said)
    j.ram_limit = 3 * GiB  # its use of the headroom recorded: the same limit, the same words
    assert _ram_kill_reason(j, {"hit_limit": True}).startswith(said)


def test_the_help_says_a_job_has_a_step_of_room_past_its_mem_while_ram_is_free():
    from dibs.instructions import AGENT_HELP

    text = " ".join(AGENT_HELP.split())
    assert "While RAM nobody reserved is free, a job's limit sits a step (a quarter of --mem, at least 1G) above it" in text  # #339
    assert "so a quick jump past --mem stays in RAM" in text  # past the step, it spills into swap (#257)
    assert "a job that jumps into it is the first stopped if the machine runs short" in text  # review of #339


def test_a_young_jobs_unallocated_request_counts_against_headroom_in_later_passes(make_daemon, tmp_path, monkeypatch):
    # Free memory lags a young job: it hasn't allocated its request yet. Job b, started a pass after a,
    # mustn't get headroom out of RAM a is about to use.
    d, limits = _daemon(make_daemon, monkeypatch, used=10 * GiB)  # 6G available
    hold = [PY, "-c", "import time; time.sleep(30)"]
    a = submit(d, tmp_path, hold, mem=2 * GiB)  # 6 - 2 leaves 4: a 1G step fits
    assert limits[a] == 3 * GiB
    b = submit(d, tmp_path, [*hold, "b"], mem=2 * GiB)  # 6 - a's unused 1G step - a's 2G not yet used - 2
    assert limits[b] is None
    d.cancel([b])
    run_until(d, lambda: finished(d, b))
    started = job(d, a)
    started.history_mem = GiB  # with earlier runs to go by, a counts at what it uses, as the plan counts it
    d.store.update_job(started)
    c = submit(d, tmp_path, [*hold, "c"], mem=2 * GiB)
    assert limits[c] == 3 * GiB
    d.cancel([a, b, c])
    run_until(d, lambda: all(finished(d, j) for j in (a, b, c)))
