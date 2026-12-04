"""What a dibs command and a submit read doesn't grow with the jobs that finished meanwhile (#320). Each
decoded job is about 8 KB of JSON: one session's 27 failures in an hour made each of its commands decode
3,298 finished jobs, and dibs stopped answering."""

import time

from conftest import capacity, run_until
from test_daemon import PY, finished, submit

from dibs import store
from dibs.model import State


def _decoded(monkeypatch, action):
    """How many jobs the store decodes while action runs."""
    count = [0]
    real = store.job_from_dict

    def counting(d):
        count[0] += 1
        return real(d)

    monkeypatch.setattr(store, "job_from_dict", counting)
    try:
        action()
    finally:
        monkeypatch.setattr(store, "job_from_dict", real)
    return count[0]


def _done(d, tmp_path, n, t, session="s2"):
    """n jobs of session that ran a minute and ended at t: submitted behind the blocker, then marked done."""
    for _ in range(n):
        j = d.store.get_job(submit(d, tmp_path, [PY, "-c", "pass"], session=session, time_=60.0))
        j.state, j.started, j.ended, j.exit_code = State.DONE, t - 60, t, 0
        d.store.update_job(j)


def test_a_commands_notices_decode_as_many_jobs_after_many_finished_as_after_a_few(make_daemon, tmp_path, monkeypatch):
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    failing = submit(d, tmp_path, [PY, "-c", "import sys; sys.exit(3)"], session="s1")
    run_until(d, lambda: finished(d, failing))
    submit(d, tmp_path, ["sleep", "30"], session="blocker")  # holds the only CPU: nothing else starts
    _done(d, tmp_path, 3, now[0] + 1)
    few = _decoded(monkeypatch, lambda: d.notices("s1", now[0] + 2))
    _done(d, tmp_path, 40, now[0] + 3)
    many = _decoded(monkeypatch, lambda: d.notices("s1", now[0] + 4))
    assert many == few, (few, many)
    assert any(n["kind"] == "failed" for n in d.notices("s1", now[0] + 5)["notices"])  # still told


def test_a_submit_decodes_as_many_jobs_after_a_busy_day_as_after_a_quiet_one(make_daemon, tmp_path, monkeypatch):
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    submit(d, tmp_path, ["sleep", "30"], session="blocker")
    _done(d, tmp_path, 5, now[0] - 600, session="s1")  # enough of its own for the estimates (#95)
    _done(d, tmp_path, 3, now[0] - 300)
    made = []
    few = _decoded(monkeypatch, lambda: made.append(submit(d, tmp_path, ["sleep", "1"], session="s1")))
    d.cancel(made)  # so both submits see the same line
    _done(d, tmp_path, 40, now[0] - 200)
    many = _decoded(monkeypatch, lambda: made.append(submit(d, tmp_path, ["sleep", "2"], session="s1")))
    assert many == few, (few, many)


def test_a_submit_still_compares_the_sessions_estimates_with_its_run_times(make_daemon, tmp_path):
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    submit(d, tmp_path, ["sleep", "30"], session="blocker")
    _done(d, tmp_path, 5, now[0] - 600, session="s1")  # each ran its 60 s estimate
    _done(d, tmp_path, 4, now[0] - 300)  # another session's
    response = d.submit({"argv": ["sleep", "1"], "cwd": str(tmp_path), "env": {}, "session": "s1", "session_label": "p·s1",
                         "request": {"cpus": 1, "mem": 2**30, "vram": None, "gpus": None, "time": 60.0, "exclusive": False}})  # fmt: skip
    assert response["estimates"] == {"jobs": 5, "median": 1.0}
