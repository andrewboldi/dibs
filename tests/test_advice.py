"""Telling an agent, at its other dibs commands, when a request doesn't match how the same script ran
before (#169): told once, at most once an hour per script for each kind."""

import hashlib
import os
import time

import pytest

from conftest import capacity, run_until
from test_daemon import PY, finished, job, submit
from test_daemon import req as req_for

from dibs.model import Job, Request, State
from dibs.render import render_submit
from dibs.units import GiB, MiB


def _runs(d, tmp_path, script, n, *, request=None, ran=480.0, state=State.DONE, start=1_000_000.0, args=None, **fields):
    """n finished runs of `script` here, newest last: each with its own argument, or all with `args`."""
    if script.is_file():  # as submit records it: what a run in another folder is matched on (#389)
        fields.setdefault("script_hash", hashlib.sha256(script.read_bytes()).hexdigest())
    req = {"cpus": 1, "mem": 5 * GiB, "gpus": 0, "vram": 0, "time": 600.0, **(request or {})}
    for i in range(n):
        t = start + i * 1000
        argv = [PY, str(script), *(args if args is not None else [str(i)])]
        d.store.add_job(Job(id=0, name="run", argv=argv, cwd=str(tmp_path), env={},
                            request=Request(**req), session="s1", session_label="w·s1", submitted=t, tag=t + 600,
                            state=state, output="/dev/null", started=t, ended=t + ran, exit_code=0, **fields))  # fmt: skip


def _advice(d, now=None, **kw):
    import time

    return [n["message"] for n in d.notices("s1", now or time.time(), **kw)["notices"] if n["kind"] == "advice"]


def _failed_start(d, folder, script, *, mem, session="s1"):
    """A run of `script` in `folder` that asked for `mem` of RAM and failed on its own a minute ago, at once."""
    t = time.time() - 60
    d.store.add_job(Job(id=0, name="run", argv=[PY, str(script), "5"], cwd=str(folder), env={}, session=session,
                        request=Request(cpus=1, mem=mem, gpus=0, vram=0, time=600.0), session_label=f"w·{session}",
                        submitted=t, tag=t, state=State.FAILED, output="/dev/null", started=t, ended=t + 0.1,
                        exit_code=4, peak_mem=60 * MiB))  # fmt: skip


def _script(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("pass\n")
    return script


def test_a_job_asking_no_more_ram_than_its_last_run_was_killed_at_is_told(make_daemon, tmp_path):
    # An export killed at 8G was resubmitted at 8G, then killed again (#169).
    d = make_daemon()
    script = _script(tmp_path)
    d.store.add_job(Job(id=0, name="run", argv=[PY, str(script)], cwd=str(tmp_path), env={}, session="s1",
                        request=Request(cpus=1, mem=8 * GiB, gpus=0, vram=0, time=600.0), session_label="w·s1",
                        submitted=1e6, tag=1e6, state=State.FAILED, output="/dev/null", started=1e6, ended=1e6 + 360,
                        exit_code=137, peak_mem=8 * GiB,
                        reason="killed: went over its 8G RAM reservation; resubmit with --mem 10G"))  # fmt: skip
    new = submit(d, tmp_path, [PY, str(script)], mem=8 * GiB, session="s1")
    assert _advice(d, at_submit=True) == []  # a loop's submit may be the one told: not there
    (told,) = _advice(d)
    assert f"Job {new} asks for 8G of RAM" in told and "killed at its 8G RAM limit" in told
    assert "--mem 10G" in told and f"dibs submit --replace {new}" in told
    assert _advice(d) == []  # told once
    run_until(d, lambda: finished(d, new))


def test_a_run_of_another_program_through_the_same_wrapper_isnt_told_of_a_kill(make_daemon, tmp_path):
    # #364: a wrapper ran several programs. A run of one was killed at its 3G limit, and dibs told the next
    # job of another program through the same wrapper, asking 3G, that the last run of its command had been.
    d = make_daemon()
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text("true\n")
    run = ["bash", str(wrapper), "abc123"]
    d.store.add_job(Job(id=0, name="run", argv=[*run, "radius.py", "radius.jsonl", "--workers", "6"], cwd=str(tmp_path),
                        env={}, session="s1", request=Request(cpus=6, mem=3 * GiB, gpus=0, vram=0, time=600.0),
                        session_label="w·s1", submitted=1e6, tag=1e6, state=State.FAILED, output="/dev/null",
                        started=1e6, ended=1e6 + 33, exit_code=137, peak_mem=3 * GiB,
                        reason="killed: went over its 3G RAM reservation; resubmit with --mem 6G"))  # fmt: skip
    other = submit(d, tmp_path, [*run, "slots.py", "slots.jsonl"], mem=3 * GiB, session="s1")
    assert _advice(d) == []
    same = submit(d, tmp_path, [*run, "radius.py", "radius.jsonl", "--workers", "5"], mem=3 * GiB, session="s1")
    (told,) = _advice(d)  # the same program with other arguments still is
    assert f"Job {same} asks for 3G of RAM" in told and "killed at its 3G RAM limit" in told
    run_until(d, lambda: finished(d, other) and finished(d, same))


def test_a_job_waiting_for_ram_far_above_what_its_scripts_runs_used_is_told(make_daemon, tmp_path):
    # A game script asked for 5G per run while its runs peaked at about 1G, and its jobs waited for RAM.
    d = make_daemon(cap=capacity(mem=8 * GiB))
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, peak_mem=1 * GiB)
    go = tmp_path / "go"
    holder = submit(d, tmp_path, [PY, "-c", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)"],
                    mem=5 * GiB, session="s0")  # fmt: skip
    waiting = submit(d, tmp_path, [PY, str(script), "9"], mem=5 * GiB, session="s1")
    assert job(d, waiting).state == State.QUEUED
    (told,) = _advice(d)
    assert f"Job {waiting} waits for 5G of RAM" in told and "the last 5 runs of train.py peaked at 1G at most" in told
    assert "--mem 1G would do" in told  # the peak, with no margin (#212, #257)
    go.touch()
    run_until(d, lambda: finished(d, holder) and finished(d, waiting))


def test_no_advice_to_ask_for_less_ram_after_a_try_with_less_failed_at_once(make_daemon, tmp_path):
    # #420: a test sweep's script refuses to start under 6G, by a check of its own, though its runs peak under 2G.
    # On 12-17 dibs told its session "--mem 2G would do" at submit. The session replaced the job with one asking
    # for 2G, which failed at once, and dibs gave the same advice again 73 minutes later.
    d = make_daemon(cap=capacity(mem=8 * GiB))
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, peak_mem=1 * GiB)
    _failed_start(d, tmp_path, script, mem=2 * GiB)
    go = tmp_path / "go"
    holder = submit(d, tmp_path, [PY, "-c", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)"],
                    mem=5 * GiB, session="s0")  # fmt: skip
    resp = d.submit(req_for(tmp_path, [PY, str(script), "9"], mem=5 * GiB, session="s1"))
    waiting = resp["job"]["id"]
    assert job(d, waiting).state == State.QUEUED
    assert resp["job"].get("sizing") is None  # not on submit's first line
    assert _advice(d) == []  # nor at the session's next command
    go.touch()
    run_until(d, lambda: finished(d, holder) and finished(d, waiting))


def test_a_try_with_less_in_the_sessions_other_folders_holds_back_the_sizing_fact(make_daemon, tmp_path):
    # #420: on 12-17 the runs dibs sized the job from were in the session's other folders, and so was its try with
    # less. Another session's try there says nothing about this session's copy of the code.
    d = make_daemon()
    for folder in ("old", "other", "new"):
        (tmp_path / folder).mkdir()
    _runs(d, tmp_path / "old", _script(tmp_path / "old"), 5, peak_mem=1 * GiB, start=time.time() - 86400)
    new = [PY, str(_script(tmp_path / "new")), "9"]
    _failed_start(d, tmp_path / "other", _script(tmp_path / "other"), mem=2 * GiB, session="s2")
    told = d.submit(req_for(tmp_path / "new", new, mem=4 * GiB, session="s1"))
    assert told["job"]["sizing"]["suggest"] == 1 * GiB
    _failed_start(d, tmp_path / "other", _script(tmp_path / "other"), mem=2 * GiB)
    held = d.submit(req_for(tmp_path / "new", new, mem=4 * GiB, session="s1"))
    assert held["job"].get("sizing") is None
    run_until(d, lambda: finished(d, told["job"]["id"]) and finished(d, held["job"]["id"]))


def test_submit_carries_the_sizing_fact_when_earlier_runs_used_far_less(make_daemon, tmp_path):
    # Issue #212: the fact goes on submit's first line, the one line agents keep: 5+ runs, and the peak
    # (with no margin since #257) at most three quarters of the request.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, peak_mem=1 * GiB)
    padded = d.submit(req_for(tmp_path, [PY, str(script), "9"], mem=2 * GiB))
    assert padded["job"]["sizing"] == {"runs": 5, "peak": 1 * GiB, "suggest": 1 * GiB}
    close = d.submit(req_for(tmp_path, [PY, str(script), "9"], mem=int(1.25 * GiB)))  # 1G isn't a quarter less
    assert close["job"].get("sizing") is None
    run_until(d, lambda: finished(d, padded["job"]["id"]) and finished(d, close["job"]["id"]))


def test_four_runs_are_too_few_for_the_sizing_fact(make_daemon, tmp_path):
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 4, peak_mem=1 * GiB)
    new = d.submit(req_for(tmp_path, [PY, str(script), "9"], mem=4 * GiB))
    assert new["job"].get("sizing") is None
    run_until(d, lambda: finished(d, new["job"]["id"]))


def test_runs_of_the_same_script_in_the_sessions_other_folders_count(make_daemon, tmp_path):
    # Issue #229: a batch submitted from a fresh copy of the code is told what the copies before it used.
    d = make_daemon(cap=capacity(mem=8 * GiB))
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    _runs(d, tmp_path / "old", _script(tmp_path / "old"), 5, peak_mem=1 * GiB, start=time.time() - 86400)
    go = tmp_path / "go"
    holder = submit(d, tmp_path, [PY, "-c", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)"],
                    mem=5 * GiB, session="s0")  # fmt: skip
    waiting = submit(d, tmp_path / "new", [PY, str(_script(tmp_path / "new")), "9"], mem=5 * GiB, session="s1")
    (told,) = _advice(d)
    assert f"Job {waiting} waits for 5G of RAM" in told
    # It says where they ran, and which jobs they were, so the agent can tell whether they ran the same code (#389).
    assert "the last 5 runs of train.py in this session's other folders (jobs 5, 4, 3, 2 and 1) peaked at 1G at most" in told
    go.touch()
    run_until(d, lambda: finished(d, holder) and finished(d, waiting))


def test_gpu_memory_far_above_what_the_scripts_runs_held_is_told(make_daemon, tmp_path):
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 1 * GiB}, peak_vram=200 * MiB)  # they finished at 1G (#398)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=5 * GiB, session="s1")
    (told,) = _advice(d)
    assert "The last 5 runs of train.py held at most 200M of GPU memory" in told and "--vram 1G would do" in told
    run_until(d, lambda: finished(d, new))


def test_gpu_memory_unused_by_the_scripts_runs_is_told_to_leave_out(make_daemon, tmp_path):
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 5 * GiB}, peak_vram=0)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=5 * GiB, session="s1")
    (told,) = _advice(d)
    assert "used no GPU memory" in told and "leave --vram out" in told
    run_until(d, lambda: finished(d, new))


@pytest.mark.parametrize("state", [State.DONE, State.FAILED])
def test_no_smaller_gpu_ask_is_suggested_than_a_run_finished_with(make_daemon, tmp_path, state):
    # #398: "--vram 2G would do" went to a script whose runs had all asked for 6G and finished at a 1.5G peak. It
    # sizes its work from DIBS_VRAM, and its next two runs, at 2G, failed. Runs that all failed show no ask that works.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 6 * GiB}, peak_vram=int(1.49 * GiB), state=state)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=6 * GiB, session="s1")
    assert [m for m in _advice(d) if "GPU memory" in m] == []
    run_until(d, lambda: finished(d, new))


def test_a_smaller_gpu_ask_is_suggested_down_to_the_smallest_a_run_finished_with(make_daemon, tmp_path):
    # #398: a job asking for more than its runs finished with is told of a smaller ask, but not one below theirs.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 2 * GiB}, peak_vram=200 * MiB)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=8 * GiB, session="s1")
    (told,) = _advice(d)
    assert told == (f"The last 5 runs of train.py held at most 200M of GPU memory, and job {new} asks for 8G: "
                    "--vram 2G, the smallest ask they finished with, would do.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


def test_gpu_advice_says_when_a_run_at_a_smaller_ask_failed(make_daemon, tmp_path):
    # #398, from #391's runs: five at 6G finished at a 1.5G peak, then two at 2G failed within a minute.
    d = make_daemon()
    script = _script(tmp_path)
    start = time.time() - 86400
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 6 * GiB}, peak_vram=int(1.49 * GiB), start=start)
    _runs(d, tmp_path, script, 2, request={"gpus": 1, "vram": 2 * GiB}, peak_vram=200 * MiB, state=State.FAILED,
          ran=55.0, start=start + 5000)  # fmt: skip
    last = max(j.id for j in d.store.jobs() if j.state == State.FAILED)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=8 * GiB, session="s1")
    (told,) = _advice(d)
    assert told == (f"The last 5 runs of train.py held at most 1.5G of GPU memory, and job {new} asks for 8G: "
                    f"--vram 6G, the smallest ask they finished with, would do. Job {last}, at 2G, failed after 55s.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


def test_gpu_memory_below_what_the_scripts_runs_held_is_told(make_daemon, tmp_path):
    # A rendering script's request was cut to 256M; its runs held up to 759M.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 2, request={"gpus": 1, "vram": 1 * GiB}, peak_vram=759 * MiB)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=256 * MiB, session="s1")
    (told,) = _advice(d)
    assert f"Job {new} asks for 256M of GPU memory" in told and "the last 2 runs of train.py held up to 759M" in told
    assert "--vram 1G would ask for it" in told  # runs of its own script, here: asking for that is the fix
    run_until(d, lambda: finished(d, new))


def test_gpu_memory_below_what_the_one_earlier_run_held_names_one_run(make_daemon, tmp_path):
    # #418: planned from one earlier run, five notices said "the last 1 runs of NAME held up to".
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 1, request={"gpus": 1, "vram": 1 * GiB}, peak_vram=759 * MiB)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=256 * MiB, session="s1")
    (told,) = _advice(d)
    assert told == (f"Job {new} asks for 256M of GPU memory, and the last run of train.py held 759M: dibs plans it "
                    "at that until it shows its own use, and --vram 1G would ask for it.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


def test_advice_to_ask_for_more_gpu_memory_names_no_more_than_the_gpu_has(make_daemon, tmp_path):
    # #401: a job asking for 4.5G of an 8G GPU, whose script's runs held up to 7.3G, was told "--vram 9G would ask
    # for it", an ask dibs refuses at submit. The stop messages say "all" for an ask that reaches the GPU's size.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 6, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.3 * GiB))
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=int(4.5 * GiB), session="s1")
    (told,) = _advice(d)
    assert told == (f"Job {new} asks for 4.5G of GPU memory, and the last 6 runs of train.py held up to 7.3G: dibs "
                    "plans it at that until it shows its own use, and --vram all would ask for it.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


def test_no_advice_says_dibs_plans_a_job_at_its_scripts_other_runs_peak(make_daemon, tmp_path):
    # #405: a job asking for 4.5G was told the last 6 runs of its script "held up to 7.3G: dibs plans it at that", but
    # dibs planned it at 4.5G: its own command's runs had held 0.34G. The 7.3G came from runs with other arguments.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 6, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.3 * GiB))
    _runs(d, tmp_path, script, 2, args=["small"], request={"gpus": 1, "vram": int(4.5 * GiB)},
          peak_vram=int(0.34 * GiB), start=1_100_000.0)  # fmt: skip
    new = submit(d, tmp_path, [PY, str(script), "small"], vram=int(4.5 * GiB), session="s1")
    assert job(d, new).history_vram == int(0.34 * GiB)  # what dibs plans it from: under its ask
    assert [m for m in _advice(d) if "GPU memory" in m] == []
    run_until(d, lambda: finished(d, new))


def test_advice_to_ask_for_more_gpu_memory_cites_the_runs_dibs_plans_from(make_daemon, tmp_path):
    # #405: when the command's own runs held more than it asks, the advice cites those, not the script's others.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 6, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.3 * GiB))
    _runs(d, tmp_path, script, 2, args=["mid"], request={"gpus": 1, "vram": 7 * GiB}, peak_vram=6 * GiB,
          start=1_100_000.0)  # fmt: skip
    new = submit(d, tmp_path, [PY, str(script), "mid"], vram=int(4.5 * GiB), session="s1")
    assert [m for m in _advice(d) if "GPU memory" in m] == [
        f"Job {new} asks for 4.5G of GPU memory, and the last 2 runs of this command held up to 6G: dibs plans it at "
        "that until it shows its own use, and --vram 7G would ask for it."
    ]
    run_until(d, lambda: finished(d, new))


def test_no_advice_to_ask_for_less_gpu_memory_than_the_commands_own_runs_held(make_daemon, tmp_path):
    # #410: after #407 the advice to ask for more came from the runs dibs plans from, the command's own, and the advice
    # to ask for less still from the script's 6 newest, with other arguments: one job could be told both.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 2, args=["big"], request={"gpus": 1, "vram": 7 * GiB}, peak_vram=6 * GiB)
    _runs(d, tmp_path, script, 6, request={"gpus": 1, "vram": GiB}, peak_vram=GiB // 2, start=1_100_000.0)
    new = submit(d, tmp_path, [PY, str(script), "big"], vram=int(4.5 * GiB), session="s1")
    assert [m for m in _advice(d) if "GPU memory" in m] == [
        f"Job {new} asks for 4.5G of GPU memory, and the last 2 runs of this command held up to 6G: dibs plans it at "
        "that until it shows its own use, and --vram 7G would ask for it."
    ]
    run_until(d, lambda: finished(d, new))


def test_no_advice_to_leave_gpu_memory_out_when_the_commands_own_runs_used_it(make_daemon, tmp_path):
    # #410: the script's 6 newest runs, with other arguments, used no GPU memory, and this command's own runs held 6G.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 2, args=["big"], request={"gpus": 1, "vram": 7 * GiB}, peak_vram=6 * GiB)
    _runs(d, tmp_path, script, 6, request={"gpus": 1, "vram": GiB}, peak_vram=0, start=1_100_000.0)
    new = submit(d, tmp_path, [PY, str(script), "big"], vram=int(4.5 * GiB), session="s1")
    assert [m for m in _advice(d) if "GPU memory" in m] == [
        f"Job {new} asks for 4.5G of GPU memory, and the last 2 runs of this command held up to 6G: dibs plans it at "
        "that until it shows its own use, and --vram 7G would ask for it."
    ]
    run_until(d, lambda: finished(d, new))


def test_gpu_advice_from_a_run_in_another_folder_names_it_and_suggests_no_larger_ask(make_daemon, tmp_path):
    # #389: a job asking for 3G was planned at 7.2G from the session's run, 27 hours before in another folder, and
    # told that --vram 8G "would ask for it". It peaked at 2.6G.
    d = make_daemon()
    for folder in ("old", "new"):
        (tmp_path / folder).mkdir()
    _runs(d, tmp_path / "old", _script(tmp_path / "old"), 1, request={"gpus": 1, "vram": 8 * GiB},
          peak_vram=int(7.2 * GiB), title="unit tests", start=time.time() - 27.5 * 3600 - 480)  # fmt: skip
    (old,) = [j.id for j in d.store.jobs()]
    new = submit(d, tmp_path / "new", [PY, str(_script(tmp_path / "new")), "9"], vram=3 * GiB, session="s1")
    (told,) = _advice(d)
    assert told == (f"Job {new} asks for 3G of GPU memory, and job {old} (unit tests), a run of train.py in another "
                    "folder 1d3h ago, held 7.2G: dibs plans it at that until it shows its own use.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


def test_gpu_advice_from_other_folders_names_the_run_that_held_the_most(make_daemon, tmp_path):
    # #389: of the two runs that matched, the newer held 2.6G; the job was planned at 7.2G from the older one. The
    # jobs ran from one folder, with their scripts in folders below it.
    d = make_daemon()
    for folder in ("a", "b", "c"):
        (tmp_path / folder).mkdir()
    now = time.time()
    _runs(d, tmp_path, _script(tmp_path / "a"), 1, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.2 * GiB),
          start=now - 42.5 * 3600 - 480)  # no title: it goes by its name  # fmt: skip
    _runs(d, tmp_path, _script(tmp_path / "b"), 1, request={"gpus": 1, "vram": 6 * GiB}, peak_vram=int(2.6 * GiB),
          title="diagnosis", start=now - 15.5 * 3600 - 480)  # fmt: skip
    (most,) = [j.id for j in d.store.jobs() if j.peak_vram == int(7.2 * GiB)]
    new = submit(d, tmp_path, [PY, str(_script(tmp_path / "c")), "9"], vram=2 * GiB, session="s1")
    (told,) = _advice(d)
    assert told == (f"Job {new} asks for 2G of GPU memory, and job {most} (run), a run of train.py in another "
                    "folder 1d18h ago, held 7.2G: dibs plans it at that until it shows its own use.")  # fmt: skip
    run_until(d, lambda: finished(d, new))


@pytest.mark.parametrize(
    "runs_gpus, runs_peak, job_vram",
    [
        (0, None, 3 * GiB),  # a GPU job over runs that asked for no GPU
        (0, 0, 3 * GiB),
        (1, None, 3 * GiB),  # over GPU runs that never showed a peak, as one canceled in line
        (1, 1 * GiB, None),  # a CPU job over GPU runs
    ],
)
def test_a_job_over_other_folders_runs_that_show_no_gpu_peak_submits(make_daemon, tmp_path, runs_gpus, runs_peak, job_vram):
    # #396: #395 built its note on runs in other folders from the runs with a GPU peak before checking there were
    # any, and with none, a GPU job's submit failed after the job was queued.
    d = make_daemon()
    for folder in ("old", "new"):
        (tmp_path / folder).mkdir()
    _runs(d, tmp_path / "old", _script(tmp_path / "old"), 5, request={"gpus": runs_gpus, "vram": runs_gpus * 2 * GiB},
          peak_vram=runs_peak, start=time.time() - 86400)  # fmt: skip
    new = submit(d, tmp_path / "new", [PY, str(_script(tmp_path / "new")), "9"], vram=job_vram, session="s1")
    assert [m for m in _advice(d) if "GPU memory" in m] == []
    run_until(d, lambda: finished(d, new))


def test_advice_to_ask_for_less_from_other_folders_says_where_its_runs_ran(make_daemon, tmp_path):
    # #389: advice to ask for less came from five runs in other folders, and one of the jobs told then used several
    # times what it said would do.
    d = make_daemon()
    for folder in ("old", "new"):
        (tmp_path / folder).mkdir()
    _runs(d, tmp_path / "old", _script(tmp_path / "old"), 5, request={"gpus": 1, "vram": 1 * GiB}, peak_vram=200 * MiB,
          ran=30.0, start=time.time() - 86400)  # finished at 1G: the GPU advice can suggest that (#398)  # fmt: skip
    assert sorted(j.id for j in d.store.jobs()) == [1, 2, 3, 4, 5]
    new = submit(d, tmp_path / "new", [PY, str(_script(tmp_path / "new")), "9"], vram=5 * GiB, session="s1")
    told = " | ".join(_advice(d))
    where = "in this session's other folders (jobs 5, 4, 3, 2 and 1)"
    assert f"The last 5 runs of train.py {where} held at most 200M of GPU memory" in told
    assert f"The last 5 runs of train.py {where} took 30s, 30s, 30s, 30s, 30s, against 10m estimates" in told
    run_until(d, lambda: finished(d, new))


def test_jobs_canceled_while_they_waited_dont_hide_what_the_scripts_runs_held(make_daemon, tmp_path):
    # #380: a sweep's runs held up to 2G of GPU memory, and its agent canceled the jobs still waiting. Those were
    # the script's newest finished jobs, so dibs planned its next sweep, at 1G, from none of the runs, and
    # didn't say that they had held more.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 3, request={"gpus": 1, "vram": 2 * GiB}, peak_vram=2 * GiB)
    blocker = submit(d, tmp_path, ["sleep", "30"], vram="all", session="s2")
    waiting = [submit(d, tmp_path, [PY, str(script), f"w{i}"], vram=2 * GiB, session="s1") for i in range(6)]
    d.cancel(waiting)
    assert all(job(d, w).started is None for w in waiting)  # canceled while they waited
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=1 * GiB, session="s1")
    assert job(d, new).history_vram == 2 * GiB  # planned at what the runs held
    told = _advice(d)
    assert any(f"Job {new} asks for 1G of GPU memory" in t and "the last 3 runs of train.py held up to 2G" in t
               for t in told)  # fmt: skip
    d.cancel([blocker])
    run_until(d, lambda: finished(d, new))


def test_a_job_replaced_while_it_waited_doesnt_hide_that_the_last_run_was_killed(make_daemon, tmp_path):
    # #380: a job replaced while it waits is canceled without running, and was its command's newest finished
    # job: its replacement, asking for the RAM the run before it was killed at, wasn't told.
    d = make_daemon()
    script = _script(tmp_path)
    blocker = submit(d, tmp_path, ["sleep", "30"], vram="all", session="s2")
    waiting = submit(d, tmp_path, [PY, str(script)], mem=8 * GiB, vram="all", session="s1")
    d.store.add_job(Job(id=0, name="run", argv=[PY, str(script)], cwd=str(tmp_path), env={}, session="s1",
                        request=Request(cpus=1, mem=8 * GiB, gpus=0, vram=0, time=600.0), session_label="w·s1",
                        submitted=1e6, tag=1e6, state=State.FAILED, output="/dev/null", started=1e6, ended=1e6 + 360,
                        exit_code=137, peak_mem=8 * GiB,
                        reason="killed: went over its 8G RAM reservation; resubmit with --mem 10G"))  # fmt: skip
    new = submit(d, tmp_path, [PY, str(script)], mem=8 * GiB, session="s1", replace=waiting)
    told = _advice(d)
    assert any(f"Job {new} asks for 8G of RAM" in t and "killed at its 8G RAM limit" in t for t in told)
    d.cancel([blocker])
    run_until(d, lambda: finished(d, new))


def test_estimates_far_off_either_way_are_told_per_script(make_daemon, tmp_path):
    d = make_daemon()
    short, long = tmp_path / "short.py", tmp_path / "long.py"
    for s in (short, long):
        s.write_text("pass\n")
    _runs(d, tmp_path, short, 5, ran=30.0)  # 5% of their 10-minute estimates
    _runs(d, tmp_path, long, 5, ran=1500.0)  # 2.5 times
    a = submit(d, tmp_path, [PY, str(short), "9"], session="s1", time_=600.0)
    b = submit(d, tmp_path, [PY, str(long), "9"], session="s1", time_=600.0)
    told = " | ".join(_advice(d))
    assert "The last 5 runs of short.py took 30s, 30s, 30s, 30s, 30s, against 10m estimates" in told
    assert "The last 5 runs of long.py took 25m, 25m, 25m, 25m, 25m, over twice their 10m estimates" in told
    run_until(d, lambda: finished(d, a) and finished(d, b))


# #387, the real sequence: (minutes ran, minutes estimated), of five runs that finished well, newest first, and
# of three runs of the same script still running.
DONE_RUNS = ((6.6, 15), (30.6, 30), (2.6, 15), (6.3, 30), (1.6, 15))
LONG_RUNS = ((164, 10), (115, 30), (45, 30))


def _timed_run(d, tmp_path, script, minutes, estimate, *, state=State.DONE, session="s1", ago=600.0):
    """A run of `script` here that ran `minutes` on a `estimate`-minute estimate and ended `ago` seconds ago,
    or, with State.RUNNING, has run that long so far."""
    end = time.time() - (0 if state == State.RUNNING else ago)
    started = end - minutes * 60
    return d.store.add_job(Job(
        id=0, name="run", argv=[PY, str(script), str(minutes)], cwd=str(tmp_path), env={}, session=session,
        request=Request(cpus=1, mem=GiB, gpus=0, vram=0, time=estimate * 60.0), session_label=f"w·{session}",
        submitted=started, tag=started, state=state, output="/dev/null", started=started,
        ended=None if state == State.RUNNING else end, 
        exit_code=0 if state == State.DONE else None))  # fmt: skip


def _timed_submit(d, tmp_path, script):
    """Submit one more run of `script`, then drop the made-up running ones, which have no process."""
    resp = d.submit(req_for(tmp_path, [PY, str(script), "new"], mem=GiB, time_=600.0, session="s1"))
    for j in d.store.jobs([State.RUNNING]):
        if j.id != resp["job"]["id"] and j.output == "/dev/null":
            j.state, j.ended = State.CANCELLED, time.time()
            d.store.update_job(j)
    run_until(d, lambda: finished(d, resp["job"]["id"]))
    return resp


def _estimate_advice(d):
    return [m for m in _advice(d) if "--time" in m]


@pytest.mark.parametrize("state", [State.RUNNING, State.CANCELLED, State.FAILED])
def test_runs_past_their_estimates_hold_back_advice_to_shorten_them(make_daemon, tmp_path, state):
    # #387: at 20:33 on the day, a session was told twice to shorten its estimates while three runs of the script
    # were at 16.4, 3.8 and 1.5 times theirs. Their median with the done runs is 1.02 (the script's) and, on
    # the session's line, 73%.
    d = make_daemon()
    script = _script(tmp_path)
    for i, (minutes, estimate) in enumerate(DONE_RUNS):
        _timed_run(d, tmp_path, script, minutes, estimate, ago=600.0 + i)
    for minutes, estimate in LONG_RUNS:
        _timed_run(d, tmp_path, script, minutes, estimate, state=state, ago=900.0)  # older than the done ones
    resp = _timed_submit(d, tmp_path, script)
    assert _estimate_advice(d) == []
    assert resp["estimates"]["jobs"] == 8 and 0.5 < resp["estimates"]["median"] < 1.25


def test_without_runs_past_their_estimates_the_advice_to_shorten_them_stays(make_daemon, tmp_path):
    d = make_daemon()
    script = _script(tmp_path)
    for i, (minutes, estimate) in enumerate(DONE_RUNS):
        _timed_run(d, tmp_path, script, minutes, estimate, ago=600.0 + i)
    # Runs that ended early in another way, or are still within their estimates, stay out (#387).
    _timed_run(d, tmp_path, script, 9, 30, state=State.CANCELLED, ago=300.0)
    _timed_run(d, tmp_path, script, 9, 30, state=State.RUNNING)
    resp = _timed_submit(d, tmp_path, script)
    assert _estimate_advice(d) == ["The last 5 runs of train.py took 6m, 30m, 2m, 6m, 1m, against 15m-30m estimates: "
                                   "a closer --time gets its jobs started sooner."]  # fmt: skip
    assert resp["estimates"]["jobs"] == 5 and round(resp["estimates"]["median"], 2) == 0.21


def test_runs_past_their_estimates_can_say_to_lengthen_them(make_daemon, tmp_path):
    # The runs that finished well were short, but more of the script's runs went far past their estimates (#387).
    d = make_daemon()
    script = _script(tmp_path)
    for _ in range(5):
        _timed_run(d, tmp_path, script, 1, 10)
    for minutes in (30, 40, 50, 60):
        _timed_run(d, tmp_path, script, minutes, 10, state=State.CANCELLED, ago=900.0)
    _timed_run(d, tmp_path, script, 90, 10, state=State.RUNNING)
    _timed_run(d, tmp_path, script, 80, 10, state=State.RUNNING, session="s2")  # the script's, not the session's
    resp = _timed_submit(d, tmp_path, script)
    assert _estimate_advice(d) == [
        "The last 5 runs of train.py that succeeded took 1m, 1m, 1m, 1m, 1m, and 6 more went past their estimates, "
        "the longest running 1h30m. At least half of all these ran over twice their estimates: a longer --time "
        "keeps predictions right."
    ]
    assert resp["estimates"]["jobs"] == 10 and resp["estimates"]["median"] > 1.25


def test_runs_past_their_estimates_in_the_sessions_other_folders_count_too(make_daemon, tmp_path):
    # A fresh copy of the code is judged by the session's runs in its other folders (#229), running ones too.
    d = make_daemon()
    for folder in ("old", "new"):
        (tmp_path / folder).mkdir()
    old = _script(tmp_path / "old")
    for minutes, estimate in DONE_RUNS:
        _timed_run(d, tmp_path / "old", old, minutes, estimate)
    for minutes, estimate in LONG_RUNS:
        _timed_run(d, tmp_path / "old", old, minutes, estimate, state=State.RUNNING)
    _timed_submit(d, tmp_path / "new", _script(tmp_path / "new"))
    assert _estimate_advice(d) == []


def test_a_loops_identical_submits_give_one_notice_an_hour(make_daemon, tmp_path):
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, ran=30.0)
    ids = [submit(d, tmp_path, [PY, str(script), "9"], session="s1", time_=600.0) for _ in range(3)]
    assert len(_advice(d)) == 1
    run_until(d, lambda: all(finished(d, i) for i in ids))


def test_submit_asks_for_notices_as_a_submit(monkeypatch, tmp_path, capsys):
    import time

    from dibs import cli
    from dibs import client as dc

    monkeypatch.setenv("DIBS_HOME", str(tmp_path / "home"))
    asked = []
    job = {"id": 7, "name": "train", "state": "running", "request": {"cpus": 1, "mem": 1 << 30, "gpus": 0, "vram": 0, "time": 60.0}}

    def call(self, op, **fields):
        asked.append((op, fields.get("at_submit")))
        return {"ok": True, "now": time.time(), "job": job} if op == "submit" else {"ok": True, "notices": []}

    monkeypatch.setattr(dc.Client, "call", call)
    cli.main(["submit", "--cpus", "1", "--mem", "1G", "--time", "1m", "--", "true"])
    assert ("notices", True) in asked


def test_a_job_knows_the_longest_earlier_run_of_its_script_with_its_estimate(make_daemon, tmp_path):
    # Issue #227: what an overrunning job is expected to need, from runs like it: 3 or more of the same
    # script with the same estimate. Runs with another estimate are another kind of job.
    d = make_daemon()
    script = _script(tmp_path)
    recent = time.time() - 86400
    _runs(d, tmp_path, script, 2, ran=900.0, start=recent)
    _runs(d, tmp_path, script, 1, ran=1500.0, start=recent + 3000)
    _runs(d, tmp_path, script, 2, ran=3000.0, request={"time": 1200.0}, start=recent + 6000)
    new = submit(d, tmp_path, [PY, str(script), "9"], time_=600.0)
    assert job(d, new).history_longest == 1500.0
    fewer = submit(d, tmp_path, [PY, str(script), "9"], time_=1200.0)  # only 2 runs with this estimate
    assert job(d, fewer).history_longest is None
    run_until(d, lambda: finished(d, new) and finished(d, fewer))


def _burst(d, tmp_path, script, *, start=1_100_000.0, **fields):
    """18 newer runs of `script` that failed within 2 s or were canceled, none of which showed GPU use (#406)."""
    request = {"gpus": 1, "vram": 2 * GiB}
    _runs(d, tmp_path, script, 9, request=request, peak_vram=0, peak_mem=60 * MiB, ran=2.0, state=State.FAILED,
          start=start, **fields)  # fmt: skip
    _runs(d, tmp_path, script, 9, request=request, peak_vram=None, peak_mem=60 * MiB, ran=1.0, state=State.CANCELLED,
          start=start + 20_000, **fields)  # fmt: skip


@pytest.mark.parametrize("args", [None, ["9"]], ids=["the script's", "the command's"])
def test_a_burst_of_runs_that_failed_at_once_doesnt_erase_what_the_runs_before_held(make_daemon, tmp_path, args):
    # #406: a batch's first 18 jobs failed within 2 s each or were canceled. They were the script's newest finished
    # runs, so its next jobs were planned as if it had never run, though its runs had held 6.04G.
    d = make_daemon()
    script = _script(tmp_path)
    held = int(6.04 * GiB)
    _runs(d, tmp_path, script, 5, args=args, request={"gpus": 1, "vram": 7 * GiB}, peak_vram=held, peak_mem=3 * GiB)
    _burst(d, tmp_path, script, args=args)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=2 * GiB, mem=4 * GiB, time_=600.0, session="s1")
    assert job(d, new).history_vram == held
    assert job(d, new).history_mem == 3 * GiB  # its RAM history reads back the same way
    assert job(d, new).history_longest == 480.0  # and how long runs with its estimate took
    run_until(d, lambda: finished(d, new))


def test_advice_reads_past_a_burst_of_runs_that_failed_at_once(make_daemon, tmp_path):
    # #406: the advice read the script's 6 newest runs, of any kind, and only then kept those it could use.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 2 * GiB}, peak_vram=200 * MiB, ran=30.0)
    _burst(d, tmp_path, script)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=8 * GiB, session="s1")
    told = " | ".join(_advice(d))
    assert "The last 5 runs of train.py held at most 200M of GPU memory" in told
    assert "The last 5 runs of train.py took 30s, 30s, 30s, 30s, 30s, against 10m estimates" in told
    run_until(d, lambda: finished(d, new))


def test_a_run_that_failed_within_a_minute_doesnt_count_toward_gpu_memory(make_daemon, tmp_path):
    # #391: a run at a smaller ask failed within a minute at a 0.2G peak, and the next jobs of the same command were
    # planned from it, though the script's finished runs had held 1.5G.
    d = make_daemon()
    script = _script(tmp_path)
    start = time.time() - 86400
    _runs(d, tmp_path, script, 5, request={"gpus": 1, "vram": 6 * GiB}, peak_vram=int(1.5 * GiB), start=start)
    _runs(d, tmp_path, script, 1, args=["9"], request={"gpus": 1, "vram": 2 * GiB}, peak_vram=int(0.2 * GiB),
          state=State.FAILED, ran=55.0, start=start + 6000)  # fmt: skip
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=8 * GiB, session="s1")
    assert job(d, new).history_vram == int(1.5 * GiB)
    (told,) = _advice(d)
    assert told.startswith(f"The last 5 runs of train.py held at most 1.5G of GPU memory, and job {new} asks for 8G")
    run_until(d, lambda: finished(d, new))


_VRAM_STOP = "stopped: used 2.2G VRAM on GPU 0, reserved 2G, in its first minute, so it was likely still growing"


@pytest.mark.parametrize(
    "run, counts",
    [
        (dict(state=State.DONE, ran=5.0), True),
        (dict(state=State.FAILED, ran=5.0, reason=_VRAM_STOP), True),  # its peak shows what the script needs
        (dict(state=State.FAILED, ran=60.0), True),
        (dict(state=State.CANCELLED, ran=90.0, reason="cancelled"), True),
        (dict(state=State.FAILED, ran=55.0), False),
        (dict(state=State.CANCELLED, ran=55.0, reason="cancelled"), False),
        (dict(state=State.FAILED, ran=55.0, reason="killed: went over its 5G RAM reservation"), False),
        (dict(state=State.FAILED, ran=55.0, reason="stopped to give back borrowed RAM: the machine was short of memory"),
         False),
        (dict(state=State.FAILED, ran=3600.0, asleep=3570.0), False),  # 30 s awake
    ],
)  # fmt: skip
def test_which_runs_count_toward_a_scripts_gpu_memory(make_daemon, tmp_path, run, counts):
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 1, request={"gpus": 1, "vram": 2 * GiB}, peak_vram=2 * GiB, **run)
    new = submit(d, tmp_path, [PY, str(script), "9"], vram=GiB, session="s1")
    assert job(d, new).history_vram == (2 * GiB if counts else None)
    run_until(d, lambda: finished(d, new))


def test_a_run_that_slept_through_its_first_minute_shows_no_ram_need(make_daemon, tmp_path):
    # #391: the minute a failed run takes to show what it needs is time awake, for RAM as for GPU memory.
    d = make_daemon()
    script = _script(tmp_path)
    _runs(d, tmp_path, script, 1, peak_mem=GiB, state=State.FAILED, ran=3600.0, asleep=3570.0)
    new = submit(d, tmp_path, [PY, str(script), "9"], session="s1")
    assert job(d, new).history_mem is None
    run_until(d, lambda: finished(d, new))


def _two_folders(tmp_path, old="pass\n", new="pass\n"):
    """A script of one name in two folders, with this content in each."""
    for folder, text in (("old", old), ("new", new)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "train.py").write_text(text)
    return tmp_path / "old" / "train.py", tmp_path / "new" / "train.py"


@pytest.mark.parametrize("content, held", [("pass\n", int(7.2 * GiB)), ("print('unit tests')\n", None)],
                         ids=["a copy", "another script"])  # fmt: skip
def test_only_a_copy_of_the_script_counts_from_the_sessions_other_folders(make_daemon, tmp_path, content, held):
    # #389: a job asking for 3G was planned at 7.2G from a different script with the same short name, which the
    # session had run in another folder, and waited 9.4 hours. It peaked at 2.6G.
    d = make_daemon()
    old, new = _two_folders(tmp_path, old=content)
    _runs(d, old.parent, old, 5, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.2 * GiB), peak_mem=GiB,
          start=time.time() - 86400)  # fmt: skip
    resp = d.submit(req_for(new.parent, [PY, "train.py"], vram=3 * GiB, mem=4 * GiB, session="s1"))
    j = job(d, resp["job"]["id"])
    assert j.history_vram == held
    assert j.history_mem == (GiB if held else None)
    assert bool(resp["earlier"]) == bool(held) and bool(resp["job"].get("sizing")) == bool(held)
    if not held:
        assert _advice(d) == []
    run_until(d, lambda: finished(d, j.id))


def test_runs_from_before_scripts_were_recorded_count_only_in_their_own_folder(make_daemon, tmp_path):
    # #389: nothing says that a run without its script's content recorded ran this script.
    d = make_daemon()
    old, new = _two_folders(tmp_path)
    _runs(d, old.parent, old, 1, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=2 * GiB, script_hash=None,
          start=time.time() - 86400)  # fmt: skip
    there = submit(d, new.parent, [PY, "train.py"], vram=GiB, session="s1")
    here = submit(d, old.parent, [PY, str(old)], vram=GiB, session="s1")
    assert job(d, there).history_vram is None
    assert job(d, here).history_vram == 2 * GiB
    run_until(d, lambda: finished(d, there) and finished(d, here))


@pytest.mark.parametrize("kind", ["missing", "fifo"])
def test_a_job_whose_script_cant_be_read_matches_no_other_folder(make_daemon, tmp_path, kind):
    # #389: submit reads the script to record what it holds; reading a pipe would hang the daemon.
    d = make_daemon()
    old, new = _two_folders(tmp_path)
    _runs(d, old.parent, old, 1, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=2 * GiB, start=time.time() - 86400)
    new.unlink()
    if kind == "fifo":
        os.mkfifo(new)
    there = submit(d, new.parent, ["true", "train.py"], vram=GiB, session="s1")
    assert job(d, there).script_hash is None and job(d, there).history_vram is None
    run_until(d, lambda: finished(d, there))


def test_the_queue_says_when_the_runs_that_held_that_much_were_in_other_folders(make_daemon, tmp_path):
    # #389: "its earlier runs held that much" didn't say that the run was in another folder.
    d = make_daemon()
    old, new = _two_folders(tmp_path)
    _runs(d, old.parent, old, 1, request={"gpus": 1, "vram": 8 * GiB}, peak_vram=int(7.2 * GiB),
          start=time.time() - 86400)  # fmt: skip
    (source,) = [j.id for j in d.store.jobs()]
    holder = submit(d, tmp_path, ["sleep", "30"], vram=2 * GiB, session="s2")
    waiting = d.submit(req_for(new.parent, [PY, "train.py"], vram=3 * GiB, session="s1"))["job"]
    assert waiting["waiting_for"].endswith(
        f": job {source}, a run of train.py in another folder, held that much, though it asks for 3G"
    ), waiting["waiting_for"]
    d.cancel([holder, waiting["id"]])


def test_submits_first_line_says_when_the_runs_it_cites_were_in_other_folders(make_daemon, tmp_path):
    # #389: "Its last 5 runs peaked at 1G" read as runs of the job's own code.
    d = make_daemon(cap=capacity(mem=8 * GiB))
    old, new = _two_folders(tmp_path)
    _runs(d, old.parent, old, 5, peak_mem=GiB, start=time.time() - 86400)
    holder = submit(d, tmp_path, ["sleep", "30"], mem=5 * GiB, session="s2")
    waiting = d.submit(req_for(new.parent, [PY, "train.py"], mem=5 * GiB, session="s1"))["job"]
    first = render_submit(waiting, time.time()).splitlines()[0]
    assert first.endswith(
        " The last 5 runs of train.py in this session's other folders (jobs 5, 4, 3, 2 and 1) peaked at 1G: "
        f"--mem 1G would start it sooner (--replace {waiting['id']} keeps its place)."
    ), first
    d.cancel([holder, waiting["id"]])


def test_long_runs_of_another_script_in_other_folders_dont_lengthen_estimates(make_daemon, tmp_path):
    # #389: runs past their estimates count toward the estimate advice (#387), but not those of another script
    # that only shares the file's name.
    d = make_daemon()
    old, new = _two_folders(tmp_path)
    (tmp_path / "unrelated").mkdir()
    unrelated = tmp_path / "unrelated" / "train.py"
    unrelated.write_text("print('unit tests')\n")
    start = time.time() - 86400
    _runs(d, old.parent, old, 5, start=start)  # 8m, against 10m estimates
    _runs(d, unrelated.parent, unrelated, 6, state=State.FAILED, ran=3000.0, start=start + 10_000)
    there = submit(d, new.parent, [PY, "train.py"], session="s1")
    assert [m for m in _advice(d) if "estimate" in m] == []
    run_until(d, lambda: finished(d, there))
