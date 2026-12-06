"""The user can hold every queued job outside some folders, so one agent's work runs first (#342). On 12-05
an agent merging 40+ branches waited hours for its tests while other agents' jobs took the machine in
turn, and the user asked that only its jobs start: running jobs finish, held ones keep their places."""

import time

from conftest import capacity, run_until
from test_daemon import PY, finished, job, submit

from dibs import cli, render
from dibs.model import State


def _folders(tmp_path):
    mine, theirs, ci = tmp_path / "integ", tmp_path / "other", tmp_path / "localci" / "abc123"
    for folder in (mine, theirs, ci):
        folder.mkdir(parents=True)
    return mine, theirs, ci


def _hold(d, *folders, seconds=3600.0, why="the user gave the machine to the merge agent"):
    resp = d.hold({"action": "hold", "folders": [str(f) for f in folders], "seconds": seconds, "why": why})
    assert resp["ok"], resp
    return resp["hold"]


def test_while_a_hold_lasts_only_queued_jobs_in_its_folders_start(make_daemon, tmp_path):
    mine, theirs, ci = _folders(tmp_path)
    d = make_daemon(cap=capacity(cpus=[0, 1]))
    _hold(d, mine, ci.parent)
    held = submit(d, theirs, [PY, "-c", "pass"], session="s2")
    inside = submit(d, mine, [PY, "-c", "pass"], session="s1")
    in_sub = submit(d, ci, [PY, "-c", "pass"], session="s1")  # a folder inside a held one
    run_until(d, lambda: finished(d, inside) and finished(d, in_sub))
    d.tick()
    assert job(d, held).state == State.QUEUED


def test_a_folder_that_only_starts_like_a_held_one_is_held(make_daemon, tmp_path):
    mine, _, _ = _folders(tmp_path)
    (tmp_path / "integ2").mkdir()
    d = make_daemon(cap=capacity(cpus=[0, 1]))
    _hold(d, mine)
    other = submit(d, tmp_path / "integ2", [PY, "-c", "pass"])
    d.tick()
    assert job(d, other).state == State.QUEUED


def test_a_hold_lets_running_jobs_finish(make_daemon, tmp_path):
    mine, theirs, _ = _folders(tmp_path)
    d = make_daemon(cap=capacity(cpus=[0, 1]))
    running = submit(d, theirs, [PY, "-c", "import time; time.sleep(1.5)"], session="s2")
    run_until(d, lambda: job(d, running).state == State.RUNNING)
    _hold(d, mine)
    d.tick()
    assert job(d, running).state == State.RUNNING
    run_until(d, lambda: finished(d, running))
    assert job(d, running).state == State.DONE


def test_held_jobs_keep_their_places_and_start_when_the_hold_ends(make_daemon, tmp_path):
    mine, theirs, _ = _folders(tmp_path)
    d = make_daemon(cap=capacity(cpus=[0]))
    _hold(d, mine)
    first = submit(d, theirs, [PY, "-c", "pass"], session="s2")
    second = submit(d, theirs, [PY, "-c", "pass"], session="s3")
    tags = (job(d, first).tag, job(d, second).tag)
    d.tick()
    assert job(d, first).state == job(d, second).state == State.QUEUED
    assert d.hold({"action": "end"}) == {"ok": True, "hold": None}
    assert (job(d, first).tag, job(d, second).tag) == tags
    run_until(d, lambda: finished(d, first) and finished(d, second))
    assert job(d, first).started <= job(d, second).started


def test_a_hold_runs_out_at_its_end(make_daemon, tmp_path):
    mine, theirs, _ = _folders(tmp_path)
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    _hold(d, mine, seconds=600.0)
    held = submit(d, theirs, [PY, "-c", "pass"], session="s2")
    d.tick()
    assert job(d, held).state == State.QUEUED
    now[0] += 601.0
    assert d.hold({"action": "show"})["hold"] is None
    run_until(d, lambda: finished(d, held))


def test_dibs_queue_shows_the_hold_and_each_held_job(make_daemon, tmp_path):
    mine, theirs, _ = _folders(tmp_path)
    now = [time.mktime(time.strptime("2026-12-05 18:00", "%Y-%m-%d %H:%M"))]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    _hold(d, mine, seconds=3 * 3600.0, why="Merging 40 branches; the user asked.")
    held = submit(d, theirs, [PY, "-c", "pass"], session="s2")
    snap = d.snapshot()
    view = next(j for j in snap["jobs"] if j["id"] == held)
    assert view["held"] == {"until": now[0] + 3 * 3600.0, "why": "Merging 40 branches; the user asked."}
    assert view["predicted_start"] is None
    text = render.render_queue(snap, color=False)
    assert "held until 21:00" in text, text
    assert text.endswith(f"Holding queued jobs until 21:00: only those in {mine} start. Merging 40 branches; the user asked."), text
    assert "held until 21:00: Merging 40 branches; the user asked." in render.render_submit(view, now[0])
    assert "held until 21:00: Merging 40 branches; the user asked." in render.render_show(view, now[0])


def test_a_hold_needs_folders_a_reason_and_a_length_from_a_minute_to_a_day(make_daemon, tmp_path):
    d = make_daemon()
    ok = {"action": "hold", "folders": [str(tmp_path)], "seconds": 3600.0, "why": "the user asked"}
    for bad in ({"folders": []}, {"folders": ["relative/path"]}, {"folders": None}, {"seconds": 30.0},
                {"seconds": 25 * 3600.0}, {"seconds": True}, {"why": " "}):  # fmt: skip
        resp = d.hold({**ok, **bad})
        assert not resp["ok"], bad
    assert d.hold(ok)["ok"]
    assert d.hold({"action": "show"})["hold"]["folders"] == [str(tmp_path)]


def test_the_hold_command_reads_folders_a_length_and_a_reason():
    args = cli.build_parser().parse_args(["hold", "integ", "/tmp/ci", "--for", "6h", "--why", "the user asked"])
    assert (args.folders, args.duration, args.why, args.end) == (["integ", "/tmp/ci"], 6 * 3600.0, "the user asked", False)
    assert cli.build_parser().parse_args(["hold", "--end"]).end


def test_dibs_top_shows_held_jobs_as_held(make_daemon, tmp_path):
    mine, theirs, _ = _folders(tmp_path)
    now = [time.mktime(time.strptime("2026-12-05 18:00", "%Y-%m-%d %H:%M"))]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0]))
    _hold(d, mine, seconds=3 * 3600.0, why="Merging; the user asked.")
    submit(d, theirs, [PY, "-c", "pass"], session="s2")
    snap = d.snapshot()
    text = render.render_top(snap, width=160, height=40, color=False)
    assert "can't run" not in text, text
    assert "held until 21:00" in text, text


def test_a_hold_named_through_a_symlink_lets_its_jobs_start(make_daemon, tmp_path):
    # Review of #342: a job's folder is the one os.getcwd() gives, with symlinks resolved.
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    d = make_daemon(cap=capacity(cpus=[0]))
    _hold(d, tmp_path / "link")
    inside = submit(d, real, [PY, "-c", "pass"])
    run_until(d, lambda: finished(d, inside))


def test_a_hold_on_a_folder_that_doesnt_exist_is_refused(make_daemon, tmp_path):
    # Review of #342: a mistyped folder would hold every queued job, the agent's own too.
    d = make_daemon()
    resp = d.hold({"action": "hold", "folders": [str(tmp_path / "typo")], "seconds": 3600.0, "why": "the user asked"})
    assert not resp["ok"] and "typo" in resp["error"], resp
    assert not d.hold({"action": "grant", "folders": [str(tmp_path)], "seconds": 3600.0, "why": "x"})["ok"]


def test_the_hold_command_refuses_a_length_or_reason_without_folders(capsys):
    assert cli.cmd_hold(cli.build_parser().parse_args(["hold", "--for", "6h", "--why", "x"]), None, None) == 2
    assert "name the folders" in capsys.readouterr().err
