"""Which earlier runs count as the same script (#209)."""


from dibs.model import script_of


def test_a_test_runner_module_is_known_by_the_test_file_its_arguments_name():
    # #209: every `python -m pytest ...` here counted as one script, whatever tests it ran.
    assert script_of(["python", "-m", "pytest", "tests/test_heavy.py", "-x"]) == "tests/test_heavy.py"
    assert script_of(["python", "-m", "pytest", "-q", "tests/test_heavy.py::test_big"]) == "tests/test_heavy.py"
    assert script_of(["python", "-m", "unittest", "tests/test_heavy.py"]) == "tests/test_heavy.py"
    assert script_of(["python", "-m", "pytest", "-q"]) == "-m pytest"  # the whole suite
    assert script_of(["python", "-m", "myproj.train", "--config", "a.yaml"]) == "-m myproj.train"
    assert script_of(["pytest", "tests/test_heavy.py"]) == "tests/test_heavy.py"  # as it was


def test_a_script_path_the_shell_would_expand_isnt_a_script():
    # #368: a loop's `tests/$t.py` was taken for a script, so every such loop in a folder counted as one
    # script for sizing advice, whatever tests it ran. A variable, a command's output or a glob in the path
    # names no one script.
    assert script_of(["bash", "-c", "for t in a b; do python tests/$t.py > out_$t.log 2>&1; done"]) is None
    assert script_of(["bash", "-c", "for t in a b; do python ${t}.py > log 2>&1; done"]) is None
    assert script_of(["bash", "-c", "python `ls *.py | head -1`"]) is None
    assert script_of(["bash", "-c", "python bench_?.py"]) is None
    assert script_of(["bash", "-c", "for t in a b; do python tests/$t.py > o.log; done; python report.py"]) == "report.py"
    assert script_of(["bash", "-c", "python -m pytest tests/$t.py"]) == "-m pytest"
    assert script_of(["bash", "-c", "python -m $mod"]) is None
    assert script_of(["bash", "-c", "bash run_$t.sh"]) is None
    assert script_of(["python", "train.py", "--out", "run_$i.py"]) == "train.py"


def test_a_shell_script_given_a_script_to_run_is_known_by_the_script_it_runs():
    # #364: one wrapper ran three programs whose runs peaked at 0.7G, 4.3G and 8.4G, and dibs counted
    # them all as runs of the wrapper.
    assert script_of(["/w/wrapper.sh", "abc123", "slots.py", "out/slots.jsonl", "--workers", "6"]) == "slots.py"
    assert script_of(["bash", "wrapper.sh", "python", "tools/radius.py"]) == "tools/radius.py"
    assert script_of(["bash", "outer.sh", "inner.sh", "go.py"]) == "go.py"
    assert script_of(["bash", "wrapper.sh", "--", "bash", "-c", "cd w && python render.py"]) == "render.py"
    assert script_of(["bash", "-c", "source env.sh && python train.py"]) == "train.py"
    assert script_of(["bash", "wrapper.sh", "python", "-m", "pytest", "tests/test_a.py"]) == "tests/test_a.py"
    assert script_of(["bash", "wrapper.sh", "python", "-m", "myproj.train"]) == "-m myproj.train"
    assert script_of(["bash", "run.sh", "--fast"]) == "run.sh"  # given no script, it's the script
    assert script_of(["python", "train.py", "--hook", "post.sh"]) == "train.py"  # a Python script isn't a wrapper


def test_light_test_runs_dont_advise_a_heavy_one(make_daemon, tmp_path):
    from conftest import capacity, run_until
    from test_advice import _advice
    from test_daemon import PY, finished, job, submit

    from dibs.model import Job, Request, State
    from dibs.units import GiB

    d = make_daemon(cap=capacity(mem=8 * GiB))
    go = tmp_path / "go"
    holder = submit(d, tmp_path, [PY, "-c", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)"],
                    mem=5 * GiB, session="s0")  # fmt: skip
    for i in range(6):  # light tests, each 1.7G at most
        t = 1_000_000.0 + i * 1000
        d.store.add_job(Job(id=0, name="t", argv=[PY, "-m", "pytest", "tests/test_light.py"], cwd=str(tmp_path), env={},
                            request=Request(cpus=1, mem=5 * GiB, gpus=0, vram=0, time=600.0), session="s1",
                            session_label="w·s1", submitted=t, tag=t + 600, state=State.DONE, output="/dev/null",
                            started=t, ended=t + 480, exit_code=0, peak_mem=int(1.7 * GiB)))  # fmt: skip
    heavy = submit(d, tmp_path, [PY, "-m", "pytest", "tests/test_heavy.py"], mem=int(4.9 * GiB), session="s1")
    assert job(d, heavy).state == State.QUEUED  # it waits for RAM, when the advice would come
    assert _advice(d) == []
    go.touch()
    run_until(d, lambda: finished(d, holder) and finished(d, heavy))
