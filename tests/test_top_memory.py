"""dibs top's RAM meter draws what each running job holds now, with what the jobs reserved in its text,
and a swap meter draws each job's swap and the swap used outside dibs (#309). dibs lends RAM jobs
reserved but aren't using (#86, #148), so reservations add up past the machine's RAM: the meter read
32G/30.6G, its bar full, while the jobs held 16G and about 10G was free."""

import pytest
from conftest import run_until
from test_daemon import PY, _job_holding, job, submit
from test_spill import _reading
from test_top import NOW, lines_of, meters, snapshot, view  # noqa: F401 (snapshot is a fixture)

from dibs import procs
from dibs.model import State
from dibs.units import GiB, MiB

TOTAL = int(30.6 * GiB)


def test_top_is_told_what_each_running_job_holds_in_ram_and_swap(make_daemon, tmp_path, monkeypatch):
    d = make_daemon(meminfo=lambda: (16 * GiB, 6 * GiB))
    seen, stat, go = _job_holding(d, tmp_path, monkeypatch, 4 * GiB)
    _reading(stat, ram=GiB, swap=GiB // 2)
    unseen = submit(d, tmp_path, [PY, "-c", "import time; time.sleep(30)"], mem=3 * GiB)  # no scope to read
    run_until(d, lambda: job(d, unseen).state == State.RUNNING)
    d.swapinfo = lambda: (24 * GiB, 9 * GiB)
    d.tick()
    d._escaped[seen] = GiB // 4  # a program it started left its scope (#265): still its RAM
    snap = d.snapshot()
    views = {j["id"]: j for j in snap["jobs"]}
    assert (views[seen]["mem_in_use"], views[seen]["swap_in_use"]) == (GiB + GiB // 4, GiB // 2)
    assert (views[unseen]["mem_in_use"], views[unseen]["swap_in_use"]) == (3 * GiB, 0)  # at its reservation
    assert snap["swap"] == {"total": 24 * GiB, "outside": int(8.5 * GiB)}
    go.touch()


def test_without_swap_top_gets_no_swap_figures(daemon):
    assert daemon.snapshot()["swap"] is None  # a test daemon never reads the real swap
    daemon.swapinfo = lambda: (0, 0)
    assert daemon.snapshot()["swap"] is None


def test_the_machines_swap_is_read_from_meminfo(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    monkeypatch.setenv("DIBS_MEMINFO", str(meminfo))
    meminfo.write_text("MemTotal:       32065048 kB\nSwapTotal:      25165820 kB\nSwapFree:       17327848 kB\n")
    assert procs.swapinfo() == (25165820 * 1024, (25165820 - 17327848) * 1024)
    meminfo.write_text("MemTotal:       32065048 kB\n")
    assert procs.swapinfo() is None


def _machine(snapshot, jobs, *, outside=0, swap=None):
    """The snapshot with these running jobs, each (reserved, held, in swap), on a 30.6G machine."""
    running = [view(10 + i, f"job{i}", State.RUNNING, 1, reserved, 0, 600, started=NOW - 60, cpu_ids=[i],
                    expected_end=NOW + 540, over_estimate=0, mem_in_use=held, swap_in_use=swapped)
               for i, (reserved, held, swapped) in enumerate(jobs)]  # fmt: skip
    return {**snapshot, "capacity": {**snapshot["capacity"], "mem": TOTAL}, "jobs": running,
            "outside": {"cpus": None, "mem": outside, "vram": {}}, "swap": swap}  # fmt: skip


def _cells(line):
    """A meter's cells: the jobs' (█, and ▌ where two meet), outside dibs (▒), free (░), and all."""
    bar = line[line.index("▕") + 1 : line.index("▏")]
    return sum(c in "█▌" for c in bar), bar.count("▒"), bar.count("░"), len(bar)


def test_the_ram_meter_draws_what_jobs_hold_and_says_what_they_reserved(snapshot):
    jobs = [(4 * GiB, 2 * GiB, 0)] * 8  # 32G reserved, 16G held
    line = meters(lines_of(_machine(snapshot, jobs, outside=int(5.6 * GiB))))["mem"]
    assert "16G/30.6G   5.6G used outside, 32G reserved" in line, line
    held, grey, free, width = _cells(line)
    assert held == round(16 * GiB / TOTAL * width), line
    assert held + grey == round((16 * GiB + int(5.6 * GiB)) / TOTAL * width) and free > 0, line


def test_the_swap_meter_draws_each_jobs_swap_and_what_is_used_outside_dibs(snapshot):
    jobs = [(2 * GiB, GiB, 250 * MiB)] * 11  # 11 slivers of swap: 2.7G
    swap = {"total": 24 * GiB, "outside": int(6.3 * GiB)}
    line = meters(lines_of(_machine(snapshot, jobs, swap=swap)))["swap"]
    assert "2.7G/24G   6.3G used outside" in line, line
    held, grey, free, width = _cells(line)
    assert held == round(11 * 250 * MiB / (24 * GiB) * width), line  # to scale: slivers don't swell it
    assert held + grey == round((11 * 250 * MiB + int(6.3 * GiB)) / (24 * GiB) * width), line


def test_no_swap_meter_without_swap(snapshot):
    for swap in (None, {"total": 0, "outside": 0}):
        assert "swap" not in meters(lines_of({**snapshot, "swap": swap}))
    assert "swap" not in meters(lines_of(snapshot))  # an older daemon sends none


@pytest.mark.parametrize("width", [80, 127])
def test_the_meters_keep_one_width_and_the_ram_text_stays_whole(snapshot, width):
    widths = set()
    for jobs, outside in (
        ([(4 * GiB, 2 * GiB, 0)] * 8, int(5.6 * GiB)),
        ([(int(1.5 * GiB), 300 * MiB, 0)], 0),
        ([(12 * GiB, 6 * GiB, GiB)] * 4, 3 * GiB),
    ):
        swap = {"total": 24 * GiB, "outside": GiB}
        bars = meters(lines_of(_machine(snapshot, jobs, outside=outside, swap=swap), width=width))
        widths |= {line.index("▏") - line.index("▕") for line in bars.values()}
        assert bars["mem"].rstrip(" │").endswith("reserved"), (width, bars["mem"])
    assert len(widths) == 1, (width, widths)


def test_jobs_holding_more_than_the_ram_fill_the_bar_and_no_more(snapshot):
    # A job dibs can't see counts at its reservation, and programs that left a job's scope count as its
    # own RAM, so the jobs' figure can pass the total: the bar ends at the meter's edge, nothing free.
    bars = meters(lines_of(_machine(snapshot, [(16 * GiB, 16 * GiB, 0)] * 3, outside=GiB)))
    held, grey, free, width = _cells(bars["mem"])
    assert width == _cells(bars["cpu"])[3] and (held, grey, free) == (width, 0, 0), bars["mem"]


def test_swap_used_outside_dibs_shows_from_a_hundredth_of_the_swap(snapshot):
    jobs = [(2 * GiB, GiB, GiB)]
    tiny = meters(lines_of(_machine(snapshot, jobs, swap={"total": 24 * GiB, "outside": 200 * MiB})))["swap"]
    assert "outside" not in tiny and "▒" not in tiny, tiny
    some = meters(lines_of(_machine(snapshot, jobs, swap={"total": 24 * GiB, "outside": GiB})))["swap"]
    assert "1G used outside" in some and "▒" in some, some


def test_top_is_told_each_running_jobs_swap_limit(make_daemon, tmp_path):
    from dataclasses import replace

    from dibs.daemon import swap_limit
    from test_daemon import finished

    d = make_daemon()
    j = submit(d, tmp_path, [PY, "-c", "import time; time.sleep(30)"], mem=4 * GiB)
    run_until(d, lambda: job(d, j).state == State.RUNNING)
    assert {v["id"]: v for v in d.snapshot()["jobs"]}[j]["swap_limit"] == 2 * GiB  # half its request (#257)
    assert swap_limit(replace(job(d, j), request=replace(job(d, j).request, exclusive=True))) == 0
    d.cancel([j])
    run_until(d, lambda: finished(d, j))
