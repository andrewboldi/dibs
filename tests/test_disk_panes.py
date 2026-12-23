"""A terminal whose programs fill a low disk outside dibs gets its agent told (#417)."""

import logging
import os
import time

import pytest
from test_daemon import PY, job, submit
from test_guard import CLEAN_ENV, spawned  # noqa: F401  (the fixture)

from dibs import procs
from dibs.machine import Config
from dibs.model import State
from dibs.units import GiB, MiB

PANE = "/app.slice/app-org.gnome.Terminal.slice/tmux-spawn-f3cc.scope"
RATE = int(1.1 * MiB)  # bytes a second
TAIL = ("Every session shares this disk, and agent CLIs crash when it fills: move off or delete what you don't need.")


@pytest.fixture
def pane(make_daemon, tmp_path, monkeypatch, spawned):  # noqa: F811
    """A daemon watching one terminal pane, in which a program of an agent's runs. free(t) is the disk's
    free space and written(t) what the program has had written, t seconds after the start."""

    def _make(folder=None, config=Config(), free=lambda t: 60 * GiB, written=lambda t: 0):
        start = time.time()
        state = {"now": start}
        folder = folder or tmp_path
        (folder / "record.py").write_text("import time\ntime.sleep(60)\n")
        program = spawned([PY, str(folder / "record.py")], cwd=folder,
                          env={**CLEAN_ENV, "CLAUDE_CODE_SESSION_ID": "agent-9"})  # fmt: skip
        d = make_daemon(config=config, clock=lambda: state["now"], panes=lambda: {PANE: 0})
        scope = tmp_path / "cgroup" / PANE.lstrip("/")
        scope.mkdir(parents=True)
        (scope / "cgroup.procs").write_text(f"{program.pid}\n")
        monkeypatch.setattr(procs, "CGROUP_ROOT", str(tmp_path / "cgroup"))
        monkeypatch.setattr(procs, "written_by", lambda pid: int(written(state["now"] - start)) if pid == program.pid else 0)
        d.disk_free = lambda path: int(free(state["now"] - start))

        def run(seconds, step=15):
            """Tick for this long; the notices the agent's commands then got, with when (seconds in)."""
            told = []
            for _ in range(int(seconds // step)):
                state["now"] += step
                d.tick()
                told += [(state["now"] - start, n["message"]) for n in d.notices("agent-9", state["now"])["notices"]
                         if n["kind"] == "disk_writer"]  # fmt: skip
            return told

        return d, run

    return _make


def test_a_terminal_slowly_filling_a_low_disk_is_told_once_an_hour(pane):
    # 12-18: a program in a terminal recorded video for an hour at about 1.1 MiB/s, and free space fell
    # from about 5G to 1.9G. No session was told.
    d, run = pane(free=lambda t: 5 * GiB - RATE * t, written=lambda t: RATE * t)
    told = run(3600)
    assert [m for _, m in told] == [
        f"a program in your terminal (record.py) wrote 528M in the last 8 minutes, and the disk has 4.5G free. {TAIL}"
    ]
    later = run(900)
    assert len(later) == 1 and later[0][0] - told[0][0] == pytest.approx(3600, abs=15), later
    assert d.store.events(0) and all(e["kind"] != "stop" for e in d.store.events(0))  # nothing is stopped


def test_scratch_files_written_and_deleted_within_seconds_draw_no_notice(pane):
    dips = (100, 385, 670)  # each 4 s long, over one of the pane's samples
    d, run = pane(free=lambda t: 3 * GiB - (int(0.75 * GiB) if any(s <= t < s + 30 for s in dips) else 0),
                  written=lambda t: int(0.75 * GiB) * sum(t >= s for s in dips))  # fmt: skip
    assert run(1200, step=1) == []


def test_a_drop_a_dibs_job_wrote_draws_no_terminal_notice(pane, tmp_path):
    d, run = pane(free=lambda t: 4 * GiB - min(3 * GiB, 10 * MiB * t), written=lambda t: min(600 * MiB, 2 * MiB * t))
    j = submit(d, tmp_path, [PY, "-c", "import time; time.sleep(60)"], session="s1")
    began = d.clock()
    d._job_written = lambda _: int(min(3 * GiB - 600 * MiB, 8 * MiB * (d.clock() - began)))
    assert job(d, j).state == State.RUNNING
    assert run(600) == []


def test_a_terminal_that_wrote_little_of_a_drop_under_half_a_gigabyte_is_left_alone(pane):
    d, run = pane(free=lambda t: 4 * GiB - 2 * MiB * t, written=lambda t: min(500 * MiB, MiB * t))
    assert run(900) == []


def test_nothing_is_said_while_the_disk_has_room(pane):
    d, run = pane(free=lambda t: 9 * GiB - 2 * MiB * t, written=lambda t: 2 * MiB * t)
    assert run(900) == []


def test_a_program_in_an_allowed_folder_draws_no_disk_notice(pane, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    d, run = pane(folder=allowed, config=Config(guard_allow_folders=(os.path.realpath(allowed),)),
                  free=lambda t: 4 * GiB - 2 * MiB * t, written=lambda t: 2 * MiB * t)  # fmt: skip
    assert run(900) == []


def test_the_terminals_counts_are_read_without_an_error(pane, caplog):
    caplog.set_level(logging.INFO, logger="dibs")
    d, run = pane()
    run(60)
    assert [r.getMessage() for r in caplog.records if "failed" in r.getMessage()] == []
