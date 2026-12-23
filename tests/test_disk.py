"""Every dibs command says when a disk the jobs use runs low, and what used it lately (#211)."""

import json
import os
import time

import pytest
from conftest import run_until
from test_daemon import PY, finished, job, submit

from dibs import snapshot
from dibs.render import render_queue, render_show, render_submit, top_screen
from dibs.model import State
from dibs.units import GiB, MiB

SLEEP = [PY, "-c", "import time; time.sleep(30)"]


def _feed(d, samples):
    """Run the disk watch at each (time, free bytes, {job id: bytes written}) sample, in order."""
    for t, free, written in samples:
        d.disk_free = lambda path, free=free: free
        d._job_written = lambda j, written=written: written.get(j.id)
        d._watch_disk(t)


def _end(d, j):
    """End a job with the disk watch paused, so that it looks only at the test's times, not the clock's."""
    d._watch_disk = lambda now: None
    d.cancel([j])
    run_until(d, lambda: finished(d, j))
    del d._watch_disk


def _disk_lines(d, session, now):
    return [n["message"] for n in d.notices(session, now)["notices"] if n["kind"] == "disk"]


def test_nothing_is_said_while_the_disk_has_room(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP)
    _feed(d, [(1000.0, 60 * GiB, {j: 0}), (1600.0, 50 * GiB, {j: 9 * GiB})])
    assert _disk_lines(d, "s1", 1600.0) == []
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_every_command_of_every_session_is_told_and_the_job_that_wrote_it_named(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1300.0, 7 * GiB, {j: 2 * GiB}), (1600.0, 4 * GiB, {j: int(4.5 * GiB)})])
    line = f"the disk has 4G free, 5G less than 10 minutes ago: job {j} (bench) wrote 4.5G of it."
    assert _disk_lines(d, "s1", 1600.0) == [line]
    assert _disk_lines(d, "s2", 1600.0) == [line]  # whoever runs a dibs command
    assert _disk_lines(d, "s2", 1601.0) == [line]  # at each command, not once
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_a_drop_the_jobs_didnt_write_is_said_to_come_from_outside_dibs(make_daemon, tmp_path):
    # Issue #211's update: copies made outside dibs were 70% of a drop; naming the busiest job would
    # have blamed the wrong writer.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1600.0, 4 * GiB, {j: GiB})])
    assert _disk_lines(d, "s1", 1600.0) == ["the disk has 4G free, 5G less than 10 minutes ago, mostly written outside dibs."]
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_a_job_that_ended_and_freed_what_it_wrote_isnt_named_or_told(make_daemon, tmp_path):
    # #367: a job wrote 2.9G of scratch files in 3 minutes, deleting them as it went, and ended with the
    # disk where it began. When a program outside dibs then took 1G, every command named the job ("wrote
    # 2.9G of it") and its session was told, though none of the drop was its doing.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="scratch")
    _feed(d, [(1000.0, int(5.5 * GiB), {j: 0}), (1030.0, 5 * GiB, {j: GiB}), (1060.0, int(5.5 * GiB), {j: int(1.5 * GiB)}),
              (1090.0, 5 * GiB, {j: int(2.5 * GiB)}), (1120.0, int(5.5 * GiB), {j: 3 * GiB})])  # fmt: skip
    _end(d, j)
    _feed(d, [(1150.0, int(5.5 * GiB), {}), (1600.0, 5 * GiB, {}), (1630.0, int(4.5 * GiB), {})])
    notices = d.notices("s1", 1630.0)["notices"]  # one call: a call marks what it returns as told
    assert [n["message"] for n in notices if n["kind"] == "disk"] == [
        "the disk has 4.5G free, 1G less than 10 minutes ago, mostly written outside dibs."
    ]
    assert [n for n in notices if n["kind"] == "disk_writer"] == []


def test_a_job_that_ended_and_left_what_it_wrote_is_still_named_and_told(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1300.0, 6 * GiB, {j: 3 * GiB})])
    _end(d, j)
    _feed(d, [(1330.0, 6 * GiB, {}), (1600.0, 4 * GiB, {})])
    notices = d.notices("s1", 1600.0)["notices"]
    assert [n["message"] for n in notices if n["kind"] == "disk"] == [
        f"the disk has 4G free, 5G less than 10 minutes ago: job {j} (bench) wrote 3G of it."
    ]
    assert [n["message"] for n in notices if n["kind"] == "disk_writer"] == [
        f"Job {j} (bench) wrote 3G in the last 10 minutes, and the disk has 4G free."
    ]


def test_a_job_that_wrote_more_than_the_disk_lost_isnt_said_to_have_written_the_drop(make_daemon, tmp_path):
    # #367: "wrote 2.9G of it" of a 964M drop. What it wrote beyond the drop, it deleted again.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="churn")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1600.0, 4 * GiB, {j: 8 * GiB})])
    assert _disk_lines(d, "s1", 1600.0) == [
        f"the disk has 4G free, 5G less than 10 minutes ago: job {j} (churn) wrote 8G in that time, more than the disk lost."
    ]
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_waiting_jobs_code_copies_are_counted_as_dibs_own_use(make_daemon, tmp_path):
    # 11-22: seven waiting jobs' --snapshot copies of 755M each took 5G in 12 minutes.
    d = make_daemon()
    blocker = submit(d, tmp_path, SLEEP, cpus=len(d.capacity.cpus))  # the copies' jobs wait behind it
    waiting = []
    for _ in range(2):
        w = submit(d, tmp_path, SLEEP, time_=3600.0, session="s3")
        folder = d.paths.job_dir(w) / "snapshot"
        folder.mkdir(parents=True)
        (folder / snapshot.MANIFEST).write_text(json.dumps({"root": str(tmp_path), "copy": str(folder),
                                                            "files": {"a.pkl": [2 * GiB, 0], "b.py": [GiB // 2, 0]}}))  # fmt: skip
        stored = job(d, w)
        stored.snapshot = str(tmp_path)
        d.store.update_job(stored)
        waiting.append(w)
    t0 = job(d, waiting[0]).submitted - 60
    _feed(d, [(t0, 9 * GiB, {}), (t0 + 600, 4 * GiB, {})])
    assert _disk_lines(d, "s1", t0 + 600) == [
        "the disk has 4G free, 5G less than 10 minutes ago: 2 jobs' code copies (--snapshot) took 5G of it."
    ]
    for j in (blocker, *waiting):
        d.cancel([j])
    run_until(d, lambda: all(finished(d, j) for j in (blocker, *waiting)))


def test_the_writers_session_is_told_once_an_hour(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1600.0, 4 * GiB, {j: int(4.5 * GiB)})])
    told = [n["message"] for n in d.notices("s1", 1600.0)["notices"] if n["kind"] == "disk_writer"]
    assert told == [f"Job {j} (bench) wrote 4.5G in the last 10 minutes, and the disk has 4G free."]
    assert [n for n in d.notices("s2", 1600.0)["notices"] if n["kind"] == "disk_writer"] == []  # not its job
    _feed(d, [(1630.0, int(3.8 * GiB), {j: int(4.7 * GiB)})])
    assert [n for n in d.notices("s1", 1631.0)["notices"] if n["kind"] == "disk_writer"] == []  # once an hour
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_a_drop_over_about_a_minute_is_said_in_words_not_as_1_minutes(make_daemon, tmp_path):
    # #415: a session was told "wrote 922M in the last 1 minutes": a span of 60-89 s rounds to 1.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1070.0, 4 * GiB, {j: 3 * GiB})])
    notices = d.notices("s1", 1070.0)["notices"]
    assert [n["message"] for n in notices if n["kind"] == "disk"] == [
        f"the disk has 4G free, 5G less than a minute ago: job {j} (bench) wrote 3G of it."
    ]
    assert [n["message"] for n in notices if n["kind"] == "disk_writer"] == [
        f"Job {j} (bench) wrote 3G in the last minute, and the disk has 4G free."
    ]
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_a_job_that_began_lately_is_told_what_it_wrote_over_its_own_time(make_daemon, tmp_path):
    # #422: a job told it "wrote 3.3G in the last 30 minutes" had begun under 2 minutes before: it wrote
    # about 30 MiB/s, 15 times what the notice let its session think. The span was the disk's window.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {}), (2680.0, 7 * GiB, {j: 0}), (2800.0, 4 * GiB, {j: 3 * GiB})])
    notices = d.notices("s1", 2800.0)["notices"]
    assert [n["message"] for n in notices if n["kind"] == "disk"] == [
        f"the disk has 4G free, 5G less than 30 minutes ago: job {j} (bench) wrote 3G of it."
    ]
    assert [n["message"] for n in notices if n["kind"] == "disk_writer"] == [
        f"Job {j} (bench) wrote 3G in the last 2 minutes, and the disk has 4G free."
    ]
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_dibs_top_shows_the_disk_line(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1600.0, 4 * GiB, {j: int(4.5 * GiB)})])
    snap = d.snapshot()
    assert snap["disk"].startswith("the disk has 4G free")
    screen, _, _ = top_screen(snap, width=160, height=60, color=False)
    assert "disk: the disk has 4G free" in screen
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_the_job_writing_most_of_the_drop_is_stopped_when_the_disk_is_nearly_full(make_daemon, tmp_path):
    # Issue #224: two jobs once wrote 13.7G in an hour and filled the disk, and agent CLIs crash when it
    # is full. Under 1G free, the job that wrote at least half of the last 10 minutes' drop is stopped.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench", retry=True)
    _feed(d, [(1000.0, 3 * GiB, {j: 0}), (1300.0, 800 * MiB, {j: int(2.2 * GiB)})])
    assert job(d, j).stop_reason == "stopped: it wrote 2.2G in the last 5 minutes, and the disk had 800M free"
    run_until(d, lambda: finished(d, j))
    ended = job(d, j)
    assert ended.state == State.FAILED and ended.reason == ended.stop_reason
    assert ended.attempts == []  # --retry doesn't run it again: it would fill the disk again


def test_a_stop_after_about_a_minute_of_writing_says_the_last_minute(make_daemon, tmp_path):
    d = make_daemon()  # #415
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 3 * GiB, {j: 0}), (1070.0, 800 * MiB, {j: int(2.2 * GiB)})])
    assert job(d, j).stop_reason == "stopped: it wrote 2.2G in the last minute, and the disk had 800M free"
    run_until(d, lambda: finished(d, j))


def test_a_job_stopped_soon_after_it_began_is_said_to_have_written_over_its_own_time(make_daemon, tmp_path):
    d = make_daemon()  # #422: not over the 5 minutes of the disk's samples that the stop looked at
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(1000.0, 3 * GiB, {}), (1240.0, 2 * GiB, {j: 0}), (1300.0, 800 * MiB, {j: int(1.2 * GiB)})])
    assert job(d, j).stop_reason == "stopped: it wrote 1.2G in the last minute, and the disk had 800M free"
    run_until(d, lambda: finished(d, j))


def test_no_job_is_stopped_when_the_disk_fills_from_outside_dibs(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP)
    _feed(d, [(1000.0, 3 * GiB, {j: 0}), (1300.0, 800 * MiB, {j: 300 * MiB})])
    assert job(d, j).stop_reason is None and job(d, j).state == State.RUNNING
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_no_job_is_stopped_while_the_disk_has_a_gigabyte_free(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP)
    _feed(d, [(1000.0, 5 * GiB, {j: 0}), (1300.0, int(1.5 * GiB), {j: int(3.5 * GiB)})])
    assert job(d, j).stop_reason is None  # only the warning
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def _ticks(d, start, end, free_at, written_at):
    """The disk watch at each second from start to end, as the daemon's tick runs it; free_at(t) is the
    disk's free space then, written_at(t) what the job has written. Returns the seconds it read what
    the jobs wrote, that is, the seconds it took a full look."""
    looked = []
    for t in range(start, end + 1):
        d.disk_free = lambda path, t=t: free_at(t)
        d._job_written = lambda j, t=t: (looked.append(t), written_at(t))[1]
        d._watch_disk(float(t))
    return sorted(set(looked))


def test_a_job_filling_the_disk_between_two_looks_is_stopped_before_it_is_full(make_daemon, tmp_path):
    # Issue #315: on 12-03 the look before a stop saw 5.6G free. The job then wrote about 200 MB/s, and
    # the next look, 30 s later, found 396M free: two seconds more and the disk would have been full.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    start = int(5.6 * GiB)
    _feed(d, [(900.0, 7 * GiB, {j: 0}), (960.0, start, {j: 7 * GiB - start})])
    free = lambda t: max(0, start - 200 * MiB * max(0, t - 970))  # writing from 970 on
    looked = _ticks(d, 961, 1000, free, lambda t: 7 * GiB - free(t))
    assert looked[:1] == [990], looked  # no full look while the disk held steady or had room till the next
    stopped = job(d, j)
    assert stopped.stop_requested is not None, looked
    assert free(int(stopped.stop_requested)) >= int(0.75 * GiB), (stopped.stop_requested, stopped.stop_reason)
    run_until(d, lambda: finished(d, j))


def test_a_job_writing_so_fast_the_disk_would_fill_before_the_next_look_is_stopped(make_daemon, tmp_path):
    # At 2G a second, a disk with 3G free is full before the next second's look, gigabyte floor or not.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(900.0, 7 * GiB, {j: 0}), (960.0, 5 * GiB, {j: 2 * GiB})])
    free = lambda t: max(0, 5 * GiB - 2 * GiB * max(0, t - 970))
    _ticks(d, 961, 975, free, lambda t: 7 * GiB - free(t))
    stopped = job(d, j)
    assert stopped.stop_requested == 971.0, (stopped.stop_requested, stopped.stop_reason)
    assert "it wrote 4G" in stopped.stop_reason and stopped.stop_reason.endswith("and the disk fell from 5G to 3G free within a second while it wrote")
    run_until(d, lambda: finished(d, j))


def test_a_job_that_writes_one_big_file_in_a_second_isnt_stopped_while_the_disk_has_room(make_daemon, tmp_path):
    # Issue #362: on 12-08 two jobs were stopped with 4.3G free. Each run of their scripts wrote a file of
    # about 1.5G within a second, from 5.9G free, and wrote nothing more: 3 s at that rate is 4.6G, but
    # the disk wasn't going to fill.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(900.0, int(5.9 * GiB), {j: 0}), (960.0, int(5.9 * GiB), {j: 3 * GiB})])
    free = lambda t: int(5.9 * GiB) if t < 971 else int(4.3 * GiB)
    _ticks(d, 961, 1000, free, lambda t: 3 * GiB if t < 971 else int(4.5 * GiB))
    assert job(d, j).stop_reason is None and job(d, j).state == State.RUNNING
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def test_a_job_that_keeps_writing_that_fast_is_stopped_a_second_later_with_room_to_spare(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(900.0, int(7.5 * GiB), {j: 0}), (960.0, int(5.9 * GiB), {j: int(1.6 * GiB)})])
    free = lambda t: max(0, int(5.9 * GiB) - int(1.6 * GiB) * max(0, t - 970))
    _ticks(d, 961, 975, free, lambda t: int(7.5 * GiB) - free(t))
    stopped = job(d, j)
    assert stopped.stop_requested == 972.0, (stopped.stop_requested, stopped.stop_reason)
    assert stopped.stop_reason.endswith("the disk fell from 4.3G to 2.7G free within a second while it wrote"), stopped.stop_reason
    run_until(d, lambda: finished(d, j))


def test_a_job_writing_a_gigabyte_a_second_for_seconds_on_end_is_stopped_with_two_left(make_daemon, tmp_path):
    # 2 s at its rate is the 2G left, but it has kept it up: within 3 s the disk would be full.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(900.0, 6 * GiB, {j: 0}), (960.0, 5 * GiB, {j: GiB})])
    free = lambda t: max(0, 5 * GiB - GiB * max(0, t - 970))
    _ticks(d, 961, 976, free, lambda t: 6 * GiB - free(t))
    stopped = job(d, j)
    assert stopped.stop_requested == 973.0, (stopped.stop_requested, stopped.stop_reason)
    assert stopped.stop_reason.endswith("the disk fell from 4G to 2G free within 2 seconds while it wrote"), stopped.stop_reason
    run_until(d, lambda: finished(d, j))


def test_what_a_job_wrote_more_than_ten_minutes_ago_doesnt_stop_it(make_daemon, tmp_path):
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP)
    _feed(d, [(1000.0, 9 * GiB, {j: 0}), (1600.0, 3 * GiB, {j: 6 * GiB}),
              (2200.0, 900 * MiB, {j: int(6.1 * GiB)})])  # fmt: skip
    assert job(d, j).stop_reason is None  # the last 10 minutes' drop came from elsewhere
    d.cancel([j])
    run_until(d, lambda: finished(d, j))


def _disk_has(d, free):
    d.disk_free = lambda path: free


def _end_all(d, *ids):
    _disk_has(d, 60 * GiB)  # nothing held: each can be cancelled or run
    for i in ids:
        if not finished(d, i):
            d.cancel([i])
    run_until(d, lambda: all(finished(d, i) for i in ids))


def test_a_session_named_for_filling_a_low_disk_starts_no_new_job_until_it_is_over_the_line(make_daemon, tmp_path):
    # Issue #378: a session was told twice that its solver (job A) was filling a low disk. A test it had
    # submitted (job B) then started, wrote gigabytes, and A, 80 minutes in, stopped itself for lack of disk.
    state = {"now": time.time()}
    d = make_daemon(clock=lambda: state["now"])
    t = state["now"]
    a = submit(d, tmp_path, SLEEP, name="solver")
    _feed(d, [(t - 600, 9 * GiB, {a: 0}), (t - 300, 3 * GiB, {a: 5 * GiB}), (t, int(3.5 * GiB), {a: 6 * GiB})])
    b = submit(d, tmp_path, SLEEP, name="tests")
    other = submit(d, tmp_path, SLEEP, session="s2")
    assert job(d, b).state == State.QUEUED
    assert job(d, other).state == State.RUNNING  # another session's jobs are unaffected
    assert job(d, a).state == State.RUNNING  # and the session's running job goes on

    state["now"] = t + 4 * 60
    why = (f"held: dibs named job {a} (solver) of this session 4 minutes ago as filling the disk, which has 3.5G free. "
           "This session's jobs start again once it has over 5G free")  # fmt: skip
    view = d.show(b)["job"]
    assert f"{why}. It keeps its place." in render_submit(view, state["now"])
    assert why in render_show(view, state["now"])
    assert why in render_queue(d.snapshot(), color=False)

    _disk_has(d, int(4.9 * GiB))
    d.tick()
    assert job(d, b).state == State.QUEUED
    _disk_has(d, int(5.1 * GiB))
    d.schedule()
    assert job(d, b).state == State.RUNNING
    _end_all(d, a, b, other)


def test_a_job_stopped_for_filling_the_disk_holds_its_sessions_new_jobs(make_daemon, tmp_path):
    state = {"now": time.time()}
    d = make_daemon(clock=lambda: state["now"])
    t = state["now"]
    a = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(t - 300, 3 * GiB, {a: 0}), (t, 800 * MiB, {a: int(2.2 * GiB)})])
    assert job(d, a).stop_requested is not None
    run_until(d, lambda: finished(d, a))
    _disk_has(d, 3 * GiB)
    d._disk_report = lambda jobs: (None, None)  # named by the stop alone
    b = submit(d, tmp_path, SLEEP)
    assert job(d, b).state == State.QUEUED
    state["now"] = t + 29 * 60
    d.schedule()
    assert job(d, b).state == State.QUEUED
    d._watch_disk = lambda now: None
    state["now"] = t + 31 * 60  # named over 30 minutes ago: it may start, low as the disk is
    d.schedule()
    assert job(d, b).state == State.RUNNING
    del d._watch_disk
    _end_all(d, b)


def test_only_jobs_in_folders_on_the_low_disk_are_held(make_daemon, tmp_path):
    elsewhere = "/dev"  # a filesystem of its own
    if os.stat(elsewhere).st_dev == os.stat(tmp_path).st_dev:
        pytest.skip("one filesystem only")
    state = {"now": time.time()}
    d = make_daemon(clock=lambda: state["now"])
    t = state["now"]
    a = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(t - 300, 9 * GiB, {a: 0}), (t, 3 * GiB, {a: 5 * GiB})])
    here, there = submit(d, tmp_path, SLEEP), submit(d, elsewhere, SLEEP)
    assert job(d, here).state == State.QUEUED
    assert job(d, there).state == State.RUNNING
    _end_all(d, a, here, there)


def _scratch(d, tmp_path, free_at, end, files):
    """A job whose disk reads free_at(t) each second from 961 to end; each scratch file, 1.4G, is counted
    as written 5 s after it takes its space (files: when each does)."""
    j = submit(d, tmp_path, SLEEP, name="bench")
    start = free_at(900)
    _feed(d, [(900.0, start, {j: 0}), (960.0, start, {j: 0})])
    _ticks(d, 961, end, free_at, lambda t: int(1.4 * GiB) * sum(t >= f + 5 for f in files))
    return j


@pytest.mark.parametrize("room", [3.7, 3.4])
def test_a_scratch_file_written_again_after_the_disk_got_it_back_stops_no_job(make_daemon, tmp_path, room):
    # Issue #388: a test job's runs each wrote a 1.4G scratch file and deleted it, taking free space from
    # 3.7G to 2.3G and back three times in 4 minutes. The third stopped it, with 4 of its 7 runs done.
    d = make_daemon()
    files = (971, 1050, 1130)
    free = lambda t: int((room - (1.4 if any(f <= t < f + 20 for f in files) else 0)) * GiB)
    j = _scratch(d, tmp_path, free, 1200, files)
    assert job(d, j).stop_reason is None and job(d, j).state == State.RUNNING
    _end(d, j)


def test_a_scratch_file_that_lands_over_two_seconds_stops_no_job_either(make_daemon, tmp_path):
    d = make_daemon()
    files = (971, 1050)
    free = lambda t: int((3.4 - sum(0.7 * ((f <= t < f + 20) + (f + 1 <= t < f + 20)) for f in files)) * GiB)
    j = _scratch(d, tmp_path, free, 1100, files)
    assert job(d, j).stop_reason is None and job(d, j).state == State.RUNNING
    _end(d, j)


def test_a_drop_that_size_that_the_disk_never_got_back_stops_the_job_as_it_did(make_daemon, tmp_path):
    # #388's third case: two files reserved at full size within a second, from 3.86G to 2.49G free.
    d = make_daemon()
    j = submit(d, tmp_path, SLEEP, name="bench")
    _feed(d, [(900.0, int(5.4 * GiB), {j: 0}), (960.0, int(3.86 * GiB), {j: int(1.5 * GiB)})])
    free = lambda t: int(3.86 * GiB) if t < 971 else int(2.49 * GiB)
    _ticks(d, 961, 975, free, lambda t: int(1.5 * GiB))
    stopped = job(d, j)
    assert stopped.stop_requested == 971.0
    assert stopped.stop_reason.endswith("and the disk fell from 3.9G to 2.5G free within a second while it wrote"), stopped.stop_reason
    run_until(d, lambda: finished(d, j))


def test_a_repeat_drop_that_keeps_falling_is_stopped_at_the_next_glance(make_daemon, tmp_path):
    d = make_daemon()
    def free(t):  # a scratch file, deleted; then as big a drop, which goes on
        if 971 <= t < 991 or t == 1050:
            return int(2.3 * GiB)
        return int((3.7 if t < 1050 else 1.1) * GiB)

    j = _scratch(d, tmp_path, free, 1060, (971,))
    stopped = job(d, j)
    assert stopped.stop_requested == 1051.0, (stopped.stop_requested, stopped.stop_reason)
    assert stopped.stop_reason.endswith("the disk fell from 3.7G to 1.1G free within 2 seconds while it wrote"), stopped.stop_reason
    run_until(d, lambda: finished(d, j))
