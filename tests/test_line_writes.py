"""When a session's line changes, its waiting jobs are saved in one transaction (#318). Each commit waits
for the disk: one session's 176 waiting jobs, saved one commit at a time at each of its submits, kept
dibs from answering any command for over a minute."""

import pytest
from conftest import capacity
from test_daemon import PY, submit
from test_folder_turns import _trees

QUICK = [PY, "-c", "pass"]


def _syncs(d, action):
    """How many commits, each a disk sync, action makes."""
    commits = []
    d.store._db.set_trace_callback(lambda sql: commits.append(sql) if sql == "COMMIT" else None)
    try:
        action()
    finally:
        d.store._db.set_trace_callback(None)
    return len(commits)


def _line(d, folders, n, now, **kw):
    """n waiting jobs of session s1, a second apart, from each folder in turn; their ids."""
    ids = []
    for k in range(n):
        now[0] += 1
        ids.append(submit(d, folders[k % len(folders)], QUICK, time_=600.0, session="s1", **kw))
    return ids


def _blocked(make_daemon, tmp_path, now):
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    submit(d, tmp_path, ["sleep", "30"], session="blocker")  # holds the only CPU: nothing else starts
    return d


def test_a_submit_makes_as_many_disk_syncs_after_a_long_line_as_after_a_short_one(make_daemon, tmp_path):
    # 12-03: one session had 176 jobs waiting in 8 folders and submitted 135 jobs in 10 minutes. Each
    # submit saved every waiting job's place twice, a commit each: about 330 disk syncs, 3 s.
    now = [1000.0]
    d = _blocked(make_daemon, tmp_path, now)
    folders = _trees(tmp_path)
    _line(d, folders, 4, now)
    short = _syncs(d, lambda: _line(d, folders, 1, now))
    _line(d, folders, 35, now)
    long = _syncs(d, lambda: _line(d, folders, 1, now))
    assert long == short, (short, long)


def test_a_priority_submit_makes_as_many_disk_syncs_passing_a_long_line_as_a_short_one(make_daemon, tmp_path):
    # The jobs a priority job goes ahead of each move back by its estimate.
    now = [1000.0]
    d = _blocked(make_daemon, tmp_path, now)
    _line(d, [tmp_path], 4, now)
    short = _syncs(d, lambda: _line(d, [tmp_path], 1, now, priority=9))
    _line(d, [tmp_path], 35, now)
    long = _syncs(d, lambda: _line(d, [tmp_path], 1, now, priority=9))
    assert long == short, (short, long)


@pytest.mark.parametrize("trees", [1, 2])
def test_a_cancel_makes_as_many_disk_syncs_before_a_long_line_as_before_a_short_one(make_daemon, tmp_path, trees):
    # 12-03: the same session cancelled 184 jobs in an hour; each cancel lines its jobs up again.
    now = [1000.0]
    d = _blocked(make_daemon, tmp_path, now)
    folders = _trees(tmp_path)[:trees]
    first = _line(d, folders, 5, now)
    short = _syncs(d, lambda: d.cancel([first[0]]))  # every job behind it moves up
    _line(d, folders, 35, now)
    long = _syncs(d, lambda: d.cancel([first[1]]))
    assert long == short, (short, long)


def test_a_cancel_of_many_waiting_jobs_makes_as_many_disk_syncs_as_a_cancel_of_a_few(make_daemon, tmp_path):
    # #322: the same session cancelled 24, 46, 57 and 62 jobs in single calls, and each job lined its
    # session up again: a 50-job cancel still held dibs for 4.5 s after #318's fix.
    now = [1000.0]
    d = _blocked(make_daemon, tmp_path, now)
    jobs = _line(d, _trees(tmp_path), 60, now)
    few = _syncs(d, lambda: d.cancel(jobs[:4]))
    many = _syncs(d, lambda: d.cancel(jobs[4:44]))
    assert many == few, (few, many)


def test_a_job_named_twice_in_one_cancel_is_cancelled_once(make_daemon, tmp_path):
    now = [1000.0]
    d = _blocked(make_daemon, tmp_path, now)
    (j,) = _line(d, [tmp_path], 1, now)
    assert d.cancel([j, j]) == {"ok": True, "cancelled": [j], "errors": [f"job {j} already cancelled"]}
