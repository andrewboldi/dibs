"""How long a session's jobs really ran moves its waiting jobs in line (#385): later by the time they
ran past their estimates, earlier by the time jobs that finished well gave back, at most an hour."""

import pytest

from conftest import capacity
from dibs import render
from dibs.model import Job, Request, State
from dibs.units import GiB
from test_daemon import PY, job, req, submit

T = 1_000_000.0
MIN, HOUR = 60.0, 3600.0


@pytest.fixture
def world(make_daemon, tmp_path):
    """A daemon with a clock and a sleep count to move, its only CPU held by another session's job."""
    now, slept = [T], [0.0]
    d = make_daemon(clock=lambda: now[0], slept=lambda: slept[0], cap=capacity(cpus=[0]))
    submit(d, tmp_path, ["sleep", "30"], session="blocker", time_=100 * HOUR)
    return d, now, slept


def past(d, session, ran, estimate, state=State.DONE, ended=T, asleep=0.0):
    """A job of the session that ran and is over."""
    d.store.add_job(Job(id=0, name="old", argv=["x"], cwd="/w", env={}, session=session, session_label=session,
                        request=Request(cpus=1, mem=GiB, gpus=0, vram=0, time=estimate), submitted=T - 90000,
                        tag=0.0, state=state, output="/dev/null", started=ended - ran - asleep, ended=ended,
                        asleep=asleep))  # fmt: skip


def wait(d, tmp_path, session, estimate, **kw):
    return submit(d, tmp_path, [PY, "-c", "pass"], time_=estimate, session=session, **kw)


def moved(d, job_id):
    """How much later than its own place a waiting job is placed (less than 0: earlier)."""
    return (d.show(job_id)["job"].get("placed") or {}).get("later", 0.0)


def order(d, ids):
    return sorted(ids, key=lambda i: d.show(i)["job"]["position"])


def test_a_session_far_past_its_estimates_no_longer_goes_ahead_of_one_under_them(world, tmp_path):
    d, now, _ = world
    past(d, "b", ran=8 * HOUR, estimate=30 * MIN, state=State.CANCELLED)
    past(d, "a", ran=5 * HOUR, estimate=10 * HOUR)
    mine = wait(d, tmp_path, "a", 90 * MIN)
    now[0] += 10 * MIN
    batch = [wait(d, tmp_path, "b", est) for est in (15 * MIN, 30 * MIN, 15 * MIN)]
    assert order(d, [mine, *batch]) == [mine, *batch]
    assert moved(d, mine) == -HOUR


def test_every_waiting_job_of_the_session_moves_and_other_sessions_dont(world, tmp_path):
    d, _, _ = world
    ids = [wait(d, tmp_path, "s", 10 * MIN) for _ in range(3)]
    other = wait(d, tmp_path, "o", 45 * MIN)
    assert order(d, [*ids, other]) == [*ids, other]
    past(d, "s", ran=50 * MIN, estimate=10 * MIN, state=State.FAILED)
    assert [moved(d, i) for i in ids] == [40 * MIN] * 3
    assert moved(d, other) == 0
    assert order(d, [*ids, other]) == [other, *ids]
    assert job(d, ids[0]).tag == T + 10 * MIN  # its own place is kept: the balance is worked out afresh


def test_credit_is_never_more_than_the_job_ran(world, tmp_path):
    d, _, _ = world
    past(d, "s", ran=1.0, estimate=HOUR)
    past(d, "t", ran=5 * MIN, estimate=HOUR)
    past(d, "u", ran=50 * MIN, estimate=HOUR)
    assert [d._balance(s, T, []).seconds for s in ("s", "t", "u")] == [-1.0, -5 * MIN, -10 * MIN]


@pytest.mark.parametrize("state", [State.FAILED, State.CANCELLED])
def test_a_job_that_didnt_finish_well_earns_no_credit_but_carries_debt(world, state):
    d, _, _ = world
    past(d, "short", ran=20 * MIN, estimate=HOUR, state=state)
    past(d, "long", ran=30 * MIN, estimate=10 * MIN, state=state)
    assert d._balance("short", T, []).seconds == 0
    assert d._balance("long", T, []).seconds == 20 * MIN


def test_a_job_canceled_while_it_waited_counts_nothing(world, tmp_path):
    d, _, _ = world
    d.cancel([wait(d, tmp_path, "s", HOUR)])
    assert d._balance("s", T, []).seconds == 0


def test_time_the_machine_slept_is_not_counted(world, tmp_path):
    d, now, slept = world
    past(d, "s", ran=10 * MIN, estimate=10 * MIN, asleep=5 * HOUR)
    mine = wait(d, tmp_path, "blocker", 10 * MIN)
    now[0] += 101 * HOUR
    slept[0] += 101 * HOUR - 10 * MIN  # the blocker has run 10 minutes of its 100 hours
    assert d._balance("s", T, []).seconds == 0
    assert moved(d, mine) == 0


def test_a_job_that_ended_over_a_day_ago_no_longer_counts(world, tmp_path):
    d, now, _ = world
    past(d, "s", ran=HOUR, estimate=10 * MIN)
    mine = wait(d, tmp_path, "s", 10 * MIN)
    now[0] = T + 86400 - 1
    assert moved(d, mine) == 50 * MIN
    now[0] = T + 86400 + 1
    assert moved(d, mine) == 0


def test_a_running_jobs_debt_grows_as_it_runs(world, tmp_path):
    d, now, _ = world
    mine = wait(d, tmp_path, "blocker", 10 * MIN)
    now[0] = T + 100 * HOUR
    assert moved(d, mine) == 0
    now[0] += 5 * MIN
    assert moved(d, mine) == 5 * MIN
    now[0] += 20 * MIN
    assert moved(d, mine) == 25 * MIN


def test_the_balance_is_at_most_an_hour_each_way(world):
    d, _, _ = world
    past(d, "over", ran=9 * HOUR, estimate=HOUR)
    past(d, "under", ran=4 * HOUR, estimate=9 * HOUR)
    assert d._balance("over", T, []).seconds == HOUR
    assert d._balance("under", T, []).seconds == -HOUR


def test_credit_never_places_a_job_before_it_was_submitted(world, tmp_path):
    d, _, _ = world
    past(d, "s", ran=2 * HOUR, estimate=4 * HOUR)
    due = wait(d, tmp_path, "o", MIN)
    mine = wait(d, tmp_path, "s", 10 * MIN)
    assert moved(d, mine) == -10 * MIN  # to its submit time, no further
    assert order(d, [due, mine]) == [mine, due]


def test_credit_keeps_the_sessions_own_order(world, tmp_path):
    d, now, _ = world
    past(d, "s", ran=2 * HOUR, estimate=4 * HOUR)
    older = wait(d, tmp_path, "s", HOUR)
    now[0] += MIN
    urgent = wait(d, tmp_path, "s", HOUR, priority=10)
    assert order(d, [older, urgent]) == [urgent, older]


def test_a_boost_passes_no_session_that_its_overruns_already_put_behind(world, tmp_path):
    d, now, _ = world
    theirs = wait(d, tmp_path, "o", 5 * MIN)
    mine = wait(d, tmp_path, "s", 30 * MIN)
    assert d._passed_another_session(job(d, mine), now[0])
    past(d, "o", ran=HOUR, estimate=10 * MIN)
    assert job(d, theirs).tag < job(d, mine).tag
    assert not d._passed_another_session(job(d, mine), now[0])


@pytest.mark.parametrize("placed, text", [
    ({"later": 40 * MIN, "over": 40 * MIN, "under": 0.0},
     "40m later: your session's jobs ran 40m past their estimates in the last day"),
    ({"later": -25 * MIN, "over": 0.0, "under": 25 * MIN},
     "25m earlier: your session's jobs finished 25m under their estimates in the last day"),
    ({"later": 40 * MIN, "over": 70 * MIN, "under": 30 * MIN},
     "40m later: in the last day your session's jobs ran 1h10m past their estimates and finished 30m under them"),
    ({"later": HOUR, "over": 8 * HOUR, "under": 0.0},
     "1h later: your session's jobs ran 8h past their estimates in the last day (at most 1h counts)"),
])  # fmt: skip
def test_submit_and_show_say_why_a_job_is_placed_where_it_is(world, tmp_path, placed, text):
    d, now, _ = world
    view = d.show(wait(d, tmp_path, "s", 10 * MIN))["job"]
    view["placed"] = placed
    assert f"\n  Placed {text}." in render.render_submit(view, now[0])
    assert any(line.split(maxsplit=1) == ["placed", text] for line in render.render_show(view, now[0]).splitlines())


def test_the_view_carries_what_moved_the_job(world, tmp_path):
    d, now, _ = world
    past(d, "s", ran=50 * MIN, estimate=10 * MIN)
    resp = d.submit(req(tmp_path, [PY, "-c", "pass"], session="s", time_=10 * MIN))
    assert resp["job"]["placed"] == {"later": 40 * MIN, "over": 40 * MIN, "under": 0.0}
    assert "Placed 40m later" in render.render_submit(resp["job"], now[0])
