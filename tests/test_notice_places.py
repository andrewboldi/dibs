"""A job's notices go to commands from its own folder or git working tree: a coding agent's subagents
share its session id, and each was told the others' failures and advice (#221)."""

import time

from conftest import run_until
from test_advice import _runs, _script
from test_daemon import PY, _failed, finished, submit

FAIL = [PY, "-c", "import sys; sys.exit(3)"]


def _tree(tmp_path, name):
    """A git working tree of its own, as a subagent's worktree is (a .git file), with a subfolder."""
    root = tmp_path / name
    (root / "sub").mkdir(parents=True)
    (root / ".git").write_text("gitdir: /elsewhere\n")
    return root


def test_a_failed_jobs_notice_goes_to_commands_from_its_own_working_tree(daemon, tmp_path):
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    failing = submit(daemon, mine / "sub", FAIL, session="s1")
    run_until(daemon, lambda: finished(daemon, failing))
    now = time.time()
    assert _failed(daemon.notices("s1", now, cwd=str(sibling))) == []  # a sibling subagent's worktree
    assert [n["job"] for n in _failed(daemon.notices("s1", now, cwd=str(mine)))] == [failing]
    assert [n["job"] for n in _failed(daemon.notices("s1", now, cwd=str(mine / "sub")))] == [failing]
    assert [n["job"] for n in _failed(daemon.notices("s1", now))] == [failing]  # a CLI that sends no folder


def test_a_failure_nobody_in_its_folder_picks_up_goes_to_the_session_after_half_an_hour(make_daemon, tmp_path):
    # The subagent that submitted the job may have ended: its failure isn't lost.
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0])
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    failing = submit(d, mine, FAIL, session="s1")
    run_until(d, lambda: finished(d, failing))
    ended = d.store.get_job(failing).ended
    assert _failed(d.notices("s1", ended + 1700, cwd=str(sibling))) == []
    assert [n["job"] for n in _failed(d.notices("s1", ended + 1900, cwd=str(sibling)))] == [failing]


def test_a_failure_its_own_folder_is_still_at_work_on_doesnt_go_to_siblings(make_daemon, tmp_path):
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0])
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    failing = submit(d, mine, FAIL, session="s1")
    run_until(d, lambda: finished(d, failing))
    ended = d.store.get_job(failing).ended
    assert len(_failed(d.notices("s1", ended + 600, cwd=str(mine)))) == 1
    assert _failed(d.notices("s1", ended + 1900, cwd=str(sibling))) == []


def test_a_failure_told_at_its_folders_next_submit_doesnt_go_to_siblings(make_daemon, tmp_path):
    # A submit is told its session's failures (#176), so it counts as the folder picking one up.
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0])
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    failing = submit(d, mine, FAIL, session="s1")
    run_until(d, lambda: finished(d, failing))
    ended = d.store.get_job(failing).ended
    assert len(_failed(d.notices("s1", ended + 600, cwd=str(mine), at_submit=True))) == 1
    assert _failed(d.notices("s1", ended + 1900, cwd=str(sibling))) == []


def test_advice_its_folder_only_submits_after_goes_to_the_session_after_half_an_hour(make_daemon, tmp_path):
    # Issue #306: dibs submit asks for its notices from the job's folder just after the advice is
    # recorded, and a submit is never told advice (#169). With nothing else run from there, as from a
    # script's fresh checkout or a subagent's worktree after it ends, the advice reached no one.
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0])
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    script = _script(mine)
    _runs(d, mine, script, 5, ran=60.0)  # 5 runs that took a tenth of their estimates
    new = submit(d, mine, [PY, str(script), "9"], session="s1", time_=600.0)
    advised = now[0]

    def advice(cwd, at, at_submit=False):
        notices = d.notices("s1", at, cwd=str(cwd), at_submit=at_submit)["notices"]
        return [n for n in notices if n["kind"] == "advice"]

    assert advice(mine, advised + 1, at_submit=True) == []  # dibs submit's own call, just after the advice
    assert advice(mine, advised + 300, at_submit=True) == []  # a loop's next submit from the same folder
    assert advice(sibling, advised + 1700) == []  # its folder may yet pick it up
    assert len(advice(sibling, advised + 1900)) == 1
    assert advice(sibling, advised + 2000) == [] and advice(mine, advised + 2000) == []  # told once
    run_until(d, lambda: finished(d, new))


def test_request_advice_goes_once_to_its_own_working_tree(make_daemon, tmp_path):
    # Told once, advice went to whichever subagent ran the session's next dibs command (#169, #221).
    d = make_daemon()
    mine, sibling = _tree(tmp_path, "a"), _tree(tmp_path, "b")
    script = _script(mine)
    _runs(d, mine, script, 5, ran=60.0)  # 5 runs that took a tenth of their estimates
    new = submit(d, mine, [PY, str(script), "9"], session="s1", time_=600.0)
    now = time.time()

    def advice(cwd):
        return [n for n in d.notices("s1", now, cwd=cwd)["notices"] if n["kind"] == "advice"]

    assert advice(str(sibling)) == []
    assert len(advice(str(mine / "sub"))) == 1
    assert advice(str(mine)) == []  # told once
    run_until(d, lambda: finished(d, new))
