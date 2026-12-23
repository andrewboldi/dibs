"""A job's session is told, once and from code, when the job runs past its estimate and a little (#336):
agents set their own estimates and get better at them only if they hear. On 12-04, 25 replays asked for
40 minutes and ran 4-7 hours each, and their agent heard nothing."""

import time

import pytest
from conftest import capacity, run_until
from test_daemon import job, submit
from test_line_writes import _syncs
from test_notice_cost import _decoded

from dibs.model import State


def _advice(d):
    return [e for e in d.store.events(0) if e["kind"] == "advice"]


def _script(tmp_path, name="run.sh"):
    path = tmp_path / name
    path.write_text("sleep 30\n")
    return path


def _clocked(make_daemon, slept=None):
    now, slept = [time.time()], slept or [0.0]
    return make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]), slept=lambda: slept[0]), now, slept


def _start(d, tmp_path, script, estimate, session="s1"):
    j = submit(d, tmp_path, ["bash", str(script)], time_=estimate, session=session)
    run_until(d, lambda: job(d, j).state == State.RUNNING)
    return j


def _earlier_run(d, tmp_path, script, minutes, ended, state=State.DONE):
    """A finished run of the same script, waiting behind the running job, then marked finished."""
    j = job(d, submit(d, tmp_path, ["bash", str(script)], time_=600.0, session="s1"))
    j.state, j.started, j.ended, j.exit_code = state, ended - minutes * 60, ended, 0 if state == State.DONE else 1
    d.store.update_job(j)


def _stop(d, j):
    d.cancel([j])
    run_until(d, lambda: job(d, j).state != State.RUNNING)


def test_a_job_past_its_estimate_and_a_little_is_told_once(make_daemon, tmp_path):
    d, now, _ = _clocked(make_daemon)
    j = _start(d, tmp_path, _script(tmp_path), 300.0)
    started = job(d, j).started
    now[0] = started + 359  # 5 minutes and less than a minute more: the planner's "a little longer"
    d._tell_overrun(now[0])
    assert _advice(d) == []
    now[0] = started + 361
    d._tell_overrun(now[0])
    (told,) = _advice(d)
    assert told["job"] == j and told["session"] == "s1"
    assert told["message"].startswith(f"Job {j} (run.sh) has run past its 5m estimate (6m so far)"), told["message"]
    now[0] = started + 3000
    d._tell_overrun(now[0])
    assert len(_advice(d)) == 1  # once a job
    _stop(d, j)


def test_the_message_gives_the_last_runs_times(make_daemon, tmp_path):
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    j = _start(d, tmp_path, script, 300.0)
    _earlier_run(d, tmp_path, script, 22, now[0] - 7200)
    _earlier_run(d, tmp_path, script, 25, now[0] - 3600)
    now[0] = job(d, j).started + 400
    d._tell_overrun(now[0])
    (told,) = _advice(d)
    assert told["message"].endswith(
        "(6m so far). The last 2 runs of run.sh that succeeded took 25m, 22m: estimate closer next time."), told["message"]
    _stop(d, j)


@pytest.mark.parametrize("earlier, said", [
    ((4, 5), "the last 2 runs of run.sh that succeeded took 5m, 4m"),
    ((5,), "the last run of run.sh that succeeded took 5m"),
])  # fmt: skip
def test_a_run_far_past_an_estimate_its_last_runs_kept_to_may_be_stuck(make_daemon, tmp_path, earlier, said):
    # Review of #336: runs that kept to the estimate don't show it was low; this run is the odd one.
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    j = _start(d, tmp_path, script, 300.0)
    for k, minutes in enumerate(earlier):
        _earlier_run(d, tmp_path, script, minutes, now[0] - 3600 + 60 * k)
    now[0] = job(d, j).started + 3600
    d._tell_overrun(now[0])
    (told,) = _advice(d)
    assert told["message"] == (f"Job {j} (run.sh) has run past its 5m estimate (1h so far), though {said}: check "
                               "that it isn't stuck, and estimate closer next time if this run does more."), told["message"]
    _stop(d, j)


def test_a_sweep_of_one_script_past_its_estimates_gives_one_message_an_hour(make_daemon, tmp_path):
    # Thirty jobs of one script past their estimates on one tick: one message, and the rest are left to look
    # at again once the hour is up (#386), at no cost until then.
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    first = _start(d, tmp_path, script, 300.0)
    now[0] = job(d, first).started + 400
    rest = [job(d, submit(d, tmp_path, ["bash", str(script)], time_=300.0, session="s1")) for _ in range(29)]
    for j in rest:  # as if they had started with it
        j.state, j.started, j.sleep_at_start = State.RUNNING, job(d, first).started, 0.0
    d.store.update_jobs(rest)
    d._tell_overrun(now[0])
    assert len(_advice(d)) == 1
    assert [job(d, j.id).overrun_told for j in [job(d, first), *rest]] == [True] + [False] * 29
    assert _syncs(d, lambda: d._tell_overrun(now[0] + 10)) == 0
    assert len(_advice(d)) == 1
    for j in rest:
        j.state, j.ended = State.CANCELLED, now[0]
    d.store.update_jobs(rest)
    _stop(d, first)


def _as_running(d, tmp_path, script, estimate, started):
    """A job of the script the daemon counts as running since `started`, without a process of its own."""
    j = job(d, submit(d, tmp_path, ["bash", str(script)], time_=estimate, session="s1"))
    j.state, j.started, j.sleep_at_start = State.RUNNING, started, 0.0
    d.store.update_job(j)
    return j.id


def _end(d, j, now):
    ended = job(d, j)
    ended.state, ended.ended = State.CANCELLED, now
    d.store.update_job(ended)


def _held_back(make_daemon, tmp_path, n):
    """A notice about one job of a script at t0, and `n` more jobs of it that pass their estimates 47 minutes
    later, inside the hour (#386)."""
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    first = _start(d, tmp_path, script, 300.0)
    t0 = now[0] = job(d, first).started + 361
    d._tell_overrun(t0)
    late = [_as_running(d, tmp_path, script, 600.0, t0 + 47 * 60 - 661) for _ in range(n)]
    now[0] = t0 + 47 * 60
    d._tell_overrun(now[0])
    assert [e["job"] for e in _advice(d)] == [first]
    return d, now, t0, first, late


def test_a_job_the_hourly_limit_held_back_is_told_once_the_hour_is_up(make_daemon, tmp_path):
    # #386: on 12-15, two jobs passed their estimates 47 and 51 minutes after a notice about another job of
    # their script, and were never looked at again, however long they then ran.
    d, now, t0, first, (late,) = _held_back(make_daemon, tmp_path, 1)
    d._tell_overrun(t0 + 3599)
    assert len(_advice(d)) == 1
    now[0] = t0 + 3600
    d._tell_overrun(now[0])
    told = _advice(d)[-1]
    assert [e["job"] for e in _advice(d)] == [first, late]
    assert told["message"].startswith(f"Job {late} (run.sh) has run past its 10m estimate (24m so far)"), told
    d._tell_overrun(t0 + 3 * 3600)
    assert len(_advice(d)) == 2  # each job is told once
    _end(d, late, now[0])
    _stop(d, first)


def test_a_held_back_job_that_ended_before_the_hour_was_up_isnt_told(make_daemon, tmp_path):
    d, now, t0, first, (late,) = _held_back(make_daemon, tmp_path, 1)
    _end(d, late, t0 + 3000)
    now[0] = t0 + 3600
    d._tell_overrun(now[0])
    assert [e["job"] for e in _advice(d)] == [first]
    _stop(d, first)


def test_several_held_back_jobs_of_one_script_still_give_one_message_an_hour(make_daemon, tmp_path):
    d, now, t0, first, late = _held_back(make_daemon, tmp_path, 3)
    for after, told in ((3600, 2), (3660, 2), (7199, 2), (7200, 3), (7260, 3), (10800, 4), (14400, 4)):
        now[0] = t0 + after
        d._tell_overrun(now[0])
        assert len(_advice(d)) == told, after
    assert [e["job"] for e in _advice(d)] == [first, *late]
    for j in late:
        _end(d, j, now[0])
    _stop(d, first)


def test_without_runs_that_finished_well_it_says_why_the_estimate_matters(make_daemon, tmp_path):
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    j = _start(d, tmp_path, script, 300.0)
    _earlier_run(d, tmp_path, script, 22, now[0] - 3600, state=State.FAILED)
    now[0] = job(d, j).started + 400
    d._tell_overrun(now[0])
    (told,) = _advice(d)
    assert told["message"] == (f"Job {j} (run.sh) has run past its 5m estimate (6m so far): estimate closer next "
                               "time, so dibs can plan around it."), told["message"]
    _stop(d, j)


def test_time_asleep_isnt_an_overrun(make_daemon, tmp_path):
    slept = [0.0]
    d, now, slept = _clocked(make_daemon, slept)
    j = _start(d, tmp_path, _script(tmp_path), 300.0)
    slept[0] = 200.0  # the laptop slept 200 s of the 400 s since it started
    now[0] = job(d, j).started + 400
    d._tell_overrun(now[0])
    assert _advice(d) == []
    _stop(d, j)


def test_another_session_isnt_told(make_daemon, tmp_path):
    d, now, _ = _clocked(make_daemon)
    j = _start(d, tmp_path, _script(tmp_path), 300.0)
    now[0] = job(d, j).started + 400
    d._tell_overrun(now[0])
    assert [n for n in d.notices("s2", now[0])["notices"] if n["kind"] == "advice"] == []
    assert [n["kind"] for n in d.notices("s1", now[0])["notices"]] == ["advice"]
    _stop(d, j)


def test_a_tick_with_jobs_past_their_estimates_reads_no_more_once_they_are_told(make_daemon, tmp_path, monkeypatch):
    # Each tick runs this: once a job is told, later ticks read no earlier runs and write nothing (#318, #320).
    d, now, _ = _clocked(make_daemon)
    script = _script(tmp_path)
    j = _start(d, tmp_path, script, 300.0)
    for minutes in (22, 25, 31):
        _earlier_run(d, tmp_path, script, minutes, now[0] - 3600)
    now[0] = job(d, j).started + 400
    told = _decoded(monkeypatch, lambda: d._tell_overrun(now[0]))
    later = _decoded(monkeypatch, lambda: d._tell_overrun(now[0] + 1))
    assert later == 1 < told, (told, later)  # the running job itself, and no earlier runs
    assert _syncs(d, lambda: d._tell_overrun(now[0] + 2)) == 0
    _stop(d, j)
