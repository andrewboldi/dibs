"""A job that grew past its RAM request saves itself from a kill, but its agent isn't told it asked for too
little; the next run, on a fuller machine, dies. Its session is told once (#251), as soon as it holds more
than it asked for (#336)."""

import time

from conftest import run_until
from test_daemon import PY, _job_holding, _launcher_finds, finished, job, submit

from dibs.units import GiB, MiB

WAIT = "import os, time\nwhile not os.path.exists({!r}): time.sleep(0.02)"


def _advice(d, **kw):
    return [n["message"] for n in d.notices("s1", time.time(), **kw)["notices"] if n["kind"] == "advice"]


def _running(make_daemon, tmp_path, mem):
    d = make_daemon()
    go = tmp_path / "go"
    j = submit(d, tmp_path, [PY, "-c", WAIT.format(str(go))], mem=mem, session="s1", name="sweep")
    run_until(d, lambda: job(d, j).started)
    return d, j, go


def test_a_job_holding_more_than_its_request_is_told_once_with_the_mem_to_ask(make_daemon, tmp_path):
    # 11-23: two jobs of a sweep asked 2.4G each and grew to hold 7.8G and 4.4G. On 12-04, 41 of one folder's
    # 52 render jobs grew past their requests, most by less than twice, and their agent heard nothing (#336).
    d, j, go = _running(make_daemon, tmp_path, int(2.4 * GiB))
    d._held = {j: int(2.9 * GiB)}
    d._tell_grown(d.clock())
    (told,) = _advice(d, cwd=str(tmp_path))
    assert f"Job {j} (sweep) asked for 2.4G of RAM and holds 2.9G so far" in told
    assert "--mem 3G or more would size its next run" in told  # its peak so far, with no margin (#257)
    d._tell_grown(d.clock())
    assert _advice(d, cwd=str(tmp_path)) == []  # once
    go.touch()
    run_until(d, lambda: finished(d, j))


def test_a_job_just_past_its_request_is_told_what_it_holds_so_far(make_daemon, tmp_path):
    # Review of #336: told at the first sample past its request, as it grows: what it holds is a floor, and
    # rounding mustn't print it as what it asked for.
    d, j, go = _running(make_daemon, tmp_path, 4 * GiB)
    d._held = {j: 4 * GiB + MiB}
    d._tell_grown(d.clock())
    (told,) = _advice(d, cwd=str(tmp_path))
    assert f"asked for 4G of RAM and holds 4097M so far" in told and "--mem 4.5G or more would size" in told, told
    go.touch()
    run_until(d, lambda: finished(d, j))


def test_a_job_spilling_into_swap_past_its_request_is_told_once_with_the_mem_to_ask(make_daemon, tmp_path):
    # #350, 12-07: a job held 11.9G against its 12G request and spilled up to 4.7G more into swap (#257),
    # the window's only memory pressure, and its agent heard nothing: the notice compared only its RAM.
    d, j, go = _running(make_daemon, tmp_path, int(2.4 * GiB))
    d._held, d._swap = {j: int(2.3 * GiB)}, {j: 400 * MiB}
    d._tell_grown(d.clock())
    (told,) = _advice(d, cwd=str(tmp_path))
    assert told == (f"Job {j} (sweep) asked for 2.4G of RAM and holds 2.7G so far, 400M of it spilled into swap: "
                    "--mem 3G or more would size its next run."), told
    d._tell_grown(d.clock())
    assert _advice(d, cwd=str(tmp_path)) == []  # once
    go.touch()
    run_until(d, lambda: finished(d, j))


def test_a_job_whose_pages_went_to_swap_under_its_request_isnt_told(make_daemon, tmp_path):
    # The machine short of memory moves pages of every job to swap; this one still holds less than it asked.
    d, j, go = _running(make_daemon, tmp_path, 2 * GiB)
    d._held, d._swap = {j: int(1.5 * GiB)}, {j: 300 * MiB}
    d._tell_grown(d.clock())
    assert _advice(d, cwd=str(tmp_path)) == []
    go.touch()
    run_until(d, lambda: finished(d, j))


def _scope_says(stat, ram, swap, cached):
    """The job's scope: RAM it holds, its swap, and how much of that swap is also in RAM, as swap cache."""
    stat.write_text(f"anon {ram}\nshmem 0\nswapcached {cached}\n")
    (stat.parent / "memory.swap.current").write_text(f"{swap}\n")


def test_swap_cache_counted_in_both_ram_and_swap_isnt_a_spill(make_daemon, tmp_path, monkeypatch):
    # #354, 12-05: a job held 1.09G of its 1.2G, then 0.84G with 0.44G in swap, then 0.69G with 0.30G. The kernel
    # charges a page in the swap cache to RAM and to swap alike: pages read back keep their swap slots.
    d = make_daemon()
    j, stat, go = _job_holding(d, tmp_path, monkeypatch, int(1.2 * GiB), session="s1")
    _scope_says(stat, ram=int(0.84 * GiB), swap=int(0.44 * GiB), cached=int(0.3 * GiB))
    d.tick()
    assert _advice(d, cwd=str(tmp_path)) == []
    go.touch()
    run_until(d, lambda: finished(d, j))


def test_a_job_at_its_limit_with_swap_past_its_swap_cache_is_told_what_it_spilled(make_daemon, tmp_path, monkeypatch):
    d = make_daemon()
    j, stat, go = _job_holding(d, tmp_path, monkeypatch, 2 * GiB, session="s1")
    _scope_says(stat, ram=2 * GiB, swap=600 * MiB, cached=100 * MiB)
    d.tick()
    (told,) = _advice(d, cwd=str(tmp_path))
    assert "holds 2.5G so far, 500M of it spilled into swap: --mem 2.5G or more would size its next run." in told, told
    go.touch()
    run_until(d, lambda: finished(d, j))


def test_a_job_holding_its_request_isnt_told(make_daemon, tmp_path):
    d, j, go = _running(make_daemon, tmp_path, 2 * GiB)
    d._held = {j: 2 * GiB}
    d._tell_grown(d.clock())
    assert _advice(d, cwd=str(tmp_path)) == []
    go.touch()
    run_until(d, lambda: finished(d, j))


def _told_then_grew(d, tmp_path, monkeypatch, ram, swap):
    """A job that asked for 4G, its session told at 4.3G to ask for 4.5G, that went on to hold `ram` and `swap`."""
    j, stat, go = _job_holding(d, tmp_path, monkeypatch, 4 * GiB, session="s1", name="gate")
    _scope_says(stat, ram=int(4.3 * GiB), swap=0, cached=0)
    d.tick()
    (told,) = _advice(d, cwd=str(tmp_path))
    assert "--mem 4.5G or more would size its next run" in told, told
    _scope_says(stat, ram=ram, swap=swap, cached=0)
    d.tick()
    return j, go


def test_a_job_that_kept_growing_after_its_session_was_told_is_told_what_it_held_by_the_end(make_daemon, tmp_path, monkeypatch):
    # #359, 12-07: a job that asked for 8G was told "--mem 11G or more" at 10.1G and ended holding 18.7G of RAM and
    # swap. Its agent's rerun asked for 11G, was told "--mem 12G or more" at 11.3G, and ended holding 20.2G.
    d = make_daemon()
    j, go = _told_then_grew(d, tmp_path, monkeypatch, ram=6 * GiB, swap=2 * GiB)
    go.touch()
    run_until(d, lambda: finished(d, j))
    (again,) = _advice(d, cwd=str(tmp_path))
    assert again == (f"Job {j} (gate) held up to 8G of RAM and swap before it ended, more than the --mem 4.5G dibs "
                     "suggested while it grew: --mem 8G or more would size its next run."), again


def test_a_job_that_ended_near_the_mem_its_session_was_told_isnt_told_again(make_daemon, tmp_path, monkeypatch):
    # 5G, under a quarter past the 4.5G told: its next run at 4.5G spills a little into swap (#257).
    d = make_daemon()
    j, go = _told_then_grew(d, tmp_path, monkeypatch, ram=5 * GiB, swap=0)
    go.touch()
    run_until(d, lambda: finished(d, j))
    assert _advice(d, cwd=str(tmp_path)) == []


def test_a_job_killed_at_its_limit_after_growing_isnt_told_again(make_daemon, tmp_path, monkeypatch):
    # Its reason says what --mem to ask, and its failure notice carries that.
    d = make_daemon()
    j, go = _told_then_grew(d, tmp_path, monkeypatch, ram=6 * GiB, swap=2 * GiB)
    _launcher_finds(monkeypatch, j, oom_killed=True, hit_limit=True)
    go.touch()
    run_until(d, lambda: finished(d, j))
    assert "; resubmit with --mem" in job(d, j).reason, job(d, j).reason
    assert _advice(d, cwd=str(tmp_path)) == []


def test_a_job_whose_notice_the_hourly_limit_held_back_isnt_told_at_its_end(make_daemon, tmp_path):
    # Its session heard no --mem from it to correct: at most one notice an hour per script (#336).
    d, first, go = _running(make_daemon, tmp_path, 4 * GiB)
    second = submit(d, tmp_path, job(d, first).argv, mem=4 * GiB, session="s1", name="sweep")
    run_until(d, lambda: job(d, second).started)
    d._held = {first: int(4.3 * GiB), second: int(4.3 * GiB)}
    d._tell_grown(d.clock())
    assert len(_advice(d, cwd=str(tmp_path))) == 1
    for i in (first, second):
        j = job(d, i)
        j.peak_mem = 8 * GiB
        d.store.update_job(j)
    go.touch()
    run_until(d, lambda: finished(d, first) and finished(d, second))
    (again,) = _advice(d, cwd=str(tmp_path))
    assert again.startswith(f"Job {first} (sweep) held up to 8G"), again
