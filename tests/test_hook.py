"""dibs hands each Claude Code session its messages through a hook after its tool calls (#333): lines in
dibs's own output reached almost no agent's conversation, since agents pipe that output away."""

import time

from conftest import capacity, run_until
from test_daemon import PY, finished, submit
from test_folder_turns import _trees
from test_notice_cost import _decoded, _done

FAIL = [PY, "-c", "import sys; sys.exit(3)"]


def _failed_job(d, cwd, session="s1"):
    j = submit(d, cwd, FAIL, session=session)
    run_until(d, lambda: finished(d, j))
    return j


def test_a_message_for_a_session_leaves_a_flag_for_its_hook(daemon, tmp_path):
    _failed_job(daemon, tmp_path)
    assert (daemon.paths.mail_dir / "s1").exists() and not (daemon.paths.mail_dir / "s2").exists()


def test_the_hook_takes_every_pending_message_once_and_clears_the_flag(daemon, tmp_path):
    _, b = _trees(tmp_path)
    j = _failed_job(daemon, b)  # from a subagent's worktree (#221): the main agent gets it all the same
    first = daemon.hook("s1", time.time())["notices"]
    assert [(n["kind"], n["job"]) for n in first] == [("failed", j)]
    assert not (daemon.paths.mail_dir / "s1").exists()
    assert daemon.hook("s1", time.time())["notices"] == []  # told once: it's in the conversation


def test_once_its_hook_takes_messages_a_sessions_commands_take_none_but_the_disk_line(daemon, tmp_path):
    daemon.hook("s1", time.time())
    _failed_job(daemon, tmp_path)
    daemon._disk_line = "the disk has 4G free, 5G less than 10 minutes ago, mostly written outside dibs."
    assert [n["kind"] for n in daemon.notices("s1", time.time())["notices"]] == ["disk"]


def test_commands_take_the_messages_a_hook_left_waiting_half_an_hour(make_daemon, tmp_path):
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0])
    d.hook("s1", now[0])
    j = _failed_job(d, tmp_path)
    assert d.notices("s1", now[0])["notices"] == []  # the hook's to give
    now[0] += 1801  # the hook was removed, or its session is idle: commands take them again
    assert [(n["kind"], n["job"]) for n in d.notices("s1", now[0])["notices"]] == [("failed", j)]


def test_a_session_without_a_hook_still_gets_its_messages_at_its_commands(daemon, tmp_path):
    j = _failed_job(daemon, tmp_path)
    assert [n["job"] for n in daemon.notices("s1", time.time())["notices"] if n["kind"] == "failed"] == [j]


def test_the_hook_reads_as_little_after_a_busy_hour_as_after_a_quiet_one(make_daemon, tmp_path, monkeypatch):
    # #320's measure: what one call decodes doesn't grow with the jobs that finished meanwhile.
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    _failed_job(d, tmp_path)
    now[0] = time.time() + 1  # past the failure, which ended on the real clock
    submit(d, tmp_path, ["sleep", "30"], session="blocker")
    d.hook("s1", now[0])  # takes the failure
    _done(d, tmp_path, 3, now[0] + 1)
    few = _decoded(monkeypatch, lambda: d.hook("s1", now[0] + 2))
    _done(d, tmp_path, 40, now[0] + 3)
    many = _decoded(monkeypatch, lambda: d.hook("s1", now[0] + 4))
    assert many == few, (few, many)
