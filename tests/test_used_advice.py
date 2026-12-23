"""When a job finishes well, its session is told if it and its script's last runs asked for far more RAM or
CPUs than they used (#336): agents set their own requests, and trim them only if they hear. From 12:53 to
18:51 on 12-03, 20.3G of reserved RAM sat unused on average while jobs waited."""

import time

from conftest import capacity, run_until
from test_daemon import PY, finished, job, submit
from test_notice_cost import _decoded

from dibs.daemon import TRIED_LESS_AGE
from dibs.model import State
from dibs.units import GiB, MiB


def _advice(d):
    return [e for e in d.store.events(0) if e["kind"] == "advice"]


def _blocked(make_daemon, tmp_path):
    """A daemon on 4 CPUs that a blocker holds, so jobs submitted wait to be marked finished."""
    now = [time.time()]
    d = make_daemon(clock=lambda: now[0], cap=capacity(cpus=[0, 1, 2, 3]))
    submit(d, tmp_path, ["sleep", "30"], session="blocker", cpus=4)
    return d, now


def _run(peak=400 * MiB, cores=None, ran=600.0, state=State.DONE, swap=None):
    return {"peak": peak, "cores": cores, "ran": ran, "state": state, "swap": swap}


def _ran(d, tmp_path, runs, *, mem=int(1.5 * GiB), cpus=1, script="run.sh", session="s1"):
    """These runs of one script, oldest first, each ending after the last; the newest, to be told about."""
    path = tmp_path / script
    path.write_text("sleep 1\n")
    for r in runs:
        j = job(d, submit(d, tmp_path, ["bash", str(path)], mem=mem, cpus=cpus, session=session, time_=600.0))
        j.state, j.ended = r["state"], d.clock() - 7200 + 10 * j.id
        j.started, j.exit_code = j.ended - r["ran"], 0 if r["state"] == State.DONE else 1
        j.peak_mem, j.peak_swap = r["peak"], r["swap"]
        j.cpu_seconds = r["cores"] * r["ran"] if r["cores"] is not None else None
        d.store.update_job(j)
    return j


def test_a_job_that_asked_for_far_more_ram_than_its_runs_used_is_told_what_would_do(make_daemon, tmp_path):
    # A 1.5G request that peaked at 0.4G: 1.1G under, and under half.
    d, now = _blocked(make_daemon, tmp_path)
    last = _ran(d, tmp_path, [_run(300 * MiB), _run(350 * MiB), _run(400 * MiB)])
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["session"] == "s1" and told["job"] == last.id
    assert told["message"] == (f"Job {last.id} (run.sh) peaked at 400M of the 1.5G RAM it asked for. The last 3 runs "
                               "of run.sh peaked at 400M at most: --mem 512M would do."), told["message"]


def test_a_request_less_than_1g_over_what_was_used_isnt_told(make_daemon, tmp_path):
    # A 1G request that peaked at 0.2G is under half, but less than 1G under.
    d, now = _blocked(make_daemon, tmp_path)
    d._advise_used(_ran(d, tmp_path, [_run(200 * MiB)] * 3, mem=GiB), now[0])
    assert _advice(d) == []


def test_ram_advice_needs_three_runs_that_finished_well_and_agree(make_daemon, tmp_path):
    d, now = _blocked(make_daemon, tmp_path)
    cases = {
        "too-few.sh": [_run(), _run()],
        "failed.sh": [_run(state=State.FAILED), _run(state=State.FAILED), _run()],
        "one-used-more.sh": [_run(900 * MiB), _run(), _run()],
        "one-unknown.sh": [_run(None), _run(), _run()],
    }
    for script, runs in cases.items():
        d._advise_used(_ran(d, tmp_path, runs, script=script), now[0])
        assert _advice(d) == [], script


def test_what_a_job_held_in_swap_counts_as_what_it_used(make_daemon, tmp_path):
    # Review of #336: pages moved to swap aren't in its RAM peak, and its --mem holds them too (#257).
    d, now = _blocked(make_daemon, tmp_path)
    d._advise_used(_ran(d, tmp_path, [_run(swap=GiB), _run(), _run()], script="swapped.sh"), now[0])
    assert _advice(d) == []
    last = _ran(d, tmp_path, [_run(), _run(), _run(swap=200 * MiB)], mem=2 * GiB)
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"] == (f"Job {last.id} (run.sh) peaked at 600M of the 2G RAM it asked for. The last 3 runs "
                               "of run.sh peaked at 600M at most: --mem 768M would do."), told["message"]


def test_a_run_cancelled_after_a_minute_or_more_holds_back_ram_advice_under_its_peak(make_daemon, tmp_path):
    # #351, the runs seen on 12-07, oldest first: cancelled after 122 s at 4.08G of 3G (its agent was told
    # "--mem 3.5G or more"), done in 15 s at 1.02G, two failed starts, then done at 2.93G and 2.89G of 6G. The
    # agent was then told "--mem 3G would do" too. A run that long shows what the script needs (#280), and
    # 4.08G is over half of 6G; the two failed starts mustn't push it out of reach.
    d, now = _blocked(make_daemon, tmp_path)
    _ran(d, tmp_path, [_run(int(4.08 * GiB), ran=122.0, state=State.CANCELLED), _run(int(1.02 * GiB), ran=15.0),
                       _run(70 * MiB, ran=2.0, state=State.FAILED)], mem=3 * GiB)
    last = _ran(d, tmp_path, [_run(90 * MiB, ran=2.0, state=State.FAILED), _run(int(2.93 * GiB), ran=67.0),
                              _run(int(2.89 * GiB), ran=181.0)], mem=6 * GiB)
    d._advise_used(last, now[0])
    assert _advice(d) == []


def test_a_run_cancelled_within_a_minute_doesnt_hold_back_ram_advice(make_daemon, tmp_path):
    # It peaked at about what its program takes to start (#280), so it says nothing about the script's need.
    d, now = _blocked(make_daemon, tmp_path)
    last = _ran(d, tmp_path, [_run(GiB, ran=20.0, state=State.CANCELLED), _run(), _run(), _run()], mem=2 * GiB)
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"].endswith("The last 3 runs of run.sh peaked at 400M at most: --mem 512M would do."), told


def test_a_try_with_less_ram_that_failed_at_once_holds_back_ram_advice(make_daemon, tmp_path):
    # #420: a script can refuse to start under some --mem, by a check of its own, and still peak far under it. A
    # run that asked for less and failed within its first minute shows that asking for less may not work.
    d, now = _blocked(make_daemon, tmp_path)
    _ran(d, tmp_path, [_run(70 * MiB, ran=0.0, state=State.FAILED)], mem=GiB)
    last = _ran(d, tmp_path, [_run(), _run(), _run()])
    d._advise_used(last, now[0])
    assert _advice(d) == []


def test_a_failed_start_asking_as_much_as_the_job_doesnt_hold_back_ram_advice(make_daemon, tmp_path):
    # It didn't fail for asking for less (#420).
    d, now = _blocked(make_daemon, tmp_path)
    last = _ran(d, tmp_path, [_run(70 * MiB, ran=0.0, state=State.FAILED), _run(), _run(), _run()])
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"].endswith("--mem 512M would do."), told


def test_a_failed_start_over_a_week_ago_doesnt_hold_back_ram_advice(make_daemon, tmp_path):
    # A try with less counts for TRIED_LESS_AGE (#420), not forever: the script may have changed since.
    d, now = _blocked(make_daemon, tmp_path)
    old = _ran(d, tmp_path, [_run(70 * MiB, ran=0.0, state=State.FAILED)], mem=GiB)
    old.started = old.ended = now[0] - TRIED_LESS_AGE - 60
    d.store.update_job(old)
    last = _ran(d, tmp_path, [_run(), _run(), _run()])
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"].endswith("--mem 512M would do."), told


def test_a_job_of_two_cpus_is_told_only_when_one_would_do(make_daemon, tmp_path):
    # Review of #336: a single-threaded program keeps about one of two CPUs busy, and "--cpus 2" is no advice.
    d, now = _blocked(make_daemon, tmp_path)
    d._advise_used(_ran(d, tmp_path, [_run(cores=0.9)] * 3, cpus=2, mem=GiB, script="single.sh"), now[0])
    assert _advice(d) == []
    last = _ran(d, tmp_path, [_run(cores=0.6)] * 3, cpus=2, mem=GiB)
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"].endswith("kept 0.6 at most: --cpus 1 would do."), told["message"]


def test_a_job_that_kept_few_of_its_cpus_busy_is_told_what_would_do(make_daemon, tmp_path):
    d, now = _blocked(make_daemon, tmp_path)
    last = _ran(d, tmp_path, [_run(cores=1.4), _run(cores=1.0), _run(cores=1.2)], cpus=4, mem=GiB)
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"] == (f"Job {last.id} (run.sh) kept 1.2 of the 4 CPUs it asked for busy. The last 3 runs of "
                               "run.sh kept 1.4 at most: --cpus 2 would do."), told["message"]


def test_no_cpu_advice_for_short_runs_one_cpu_a_busy_run_or_no_reading(make_daemon, tmp_path):
    d, now = _blocked(make_daemon, tmp_path)
    cases = {
        "short.sh": ([_run(cores=1.0, ran=100.0), _run(cores=1.0), _run(cores=1.0)], 4),
        "no-reading.sh": ([_run(cores=None), _run(cores=1.0), _run(cores=1.0)], 4),  # a job without a scope
        "one-cpu.sh": ([_run(cores=0.2)] * 3, 1),
        "one-busy.sh": ([_run(cores=2.0), _run(cores=1.0), _run(cores=1.0)], 4),
    }
    for script, (runs, cpus) in cases.items():
        d._advise_used(_ran(d, tmp_path, runs, cpus=cpus, mem=GiB, script=script), now[0])
        assert _advice(d) == [], script


def test_a_sweep_of_one_script_gives_one_message_an_hour(make_daemon, tmp_path):
    d, now = _blocked(make_daemon, tmp_path)
    d._advise_used(_ran(d, tmp_path, [_run()] * 3), now[0])
    d._advise_used(_ran(d, tmp_path, [_run()]), now[0] + 60)
    assert len(_advice(d)) == 1
    now[0] += 3601
    d._advise_used(_ran(d, tmp_path, [_run()]), now[0])
    assert len(_advice(d)) == 2


def test_another_session_isnt_told(make_daemon, tmp_path):
    d, now = _blocked(make_daemon, tmp_path)
    d._advise_used(_ran(d, tmp_path, [_run()] * 3), now[0])
    assert [n for n in d.notices("s2", now[0])["notices"] if n["kind"] == "advice"] == []
    assert [n["kind"] for n in d.notices("s1", now[0])["notices"]] == ["advice"]


def test_the_advice_reads_as_little_after_a_busy_day_as_after_a_quiet_one(make_daemon, tmp_path, monkeypatch):
    # It reads back only until it has the runs it needs, however many there are (#351, #406).
    d, now = _blocked(make_daemon, tmp_path)
    quiet = _ran(d, tmp_path, [_run()] * 15)
    few = _decoded(monkeypatch, lambda: d._advise_used(quiet, now[0]))
    busy = _ran(d, tmp_path, [_run()] * 40)
    many = _decoded(monkeypatch, lambda: d._advise_used(busy, now[0] + 7200))
    assert many == few, (few, many)


def test_a_job_that_finished_well_is_looked_at_and_one_that_failed_isnt(make_daemon, tmp_path, monkeypatch):
    d = make_daemon()
    looked = []
    monkeypatch.setattr(d, "_advise_used", lambda j, now: looked.append(j.id))
    ok = submit(d, tmp_path, ["true"])
    bad = submit(d, tmp_path, [PY, "-c", "import sys; sys.exit(3)"])
    run_until(d, lambda: finished(d, ok) and finished(d, bad))
    assert looked == [ok]


def test_a_burst_of_failed_starts_doesnt_hide_the_runs_that_finished(make_daemon, tmp_path):
    # #406: the runs that finished well were looked for among the script's newest runs of any kind.
    d, now = _blocked(make_daemon, tmp_path)
    _ran(d, tmp_path, [_run(), _run()])
    _ran(d, tmp_path, [_run(70 * MiB, ran=2.0, state=State.FAILED)] * 18)
    last = _ran(d, tmp_path, [_run()])
    d._advise_used(last, now[0])
    (told,) = _advice(d)
    assert told["message"].endswith("The last 3 runs of run.sh peaked at 400M at most: --mem 512M would do."), told
