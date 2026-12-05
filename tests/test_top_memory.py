"""dibs top's RAM meter draws what each running job holds now, then the rest of its reservation in a
shade of its colour (#331), and a swap meter draws each job's swap, the rest of its swap limit, and the
swap used outside dibs (#309). dibs lends RAM jobs reserved but aren't using (#86, #148), so
reservations add up past the machine's RAM: the meter read 32G/30.6G, its bar full, while the jobs held
16G and about 10G was free."""

import pytest
from conftest import run_until
from test_daemon import PY, _job_holding, job, submit
from test_spill import _reading
from test_top import ANSI, NOW, lines_of, meters, snapshot, view  # noqa: F401 (snapshot is a fixture)

from dibs import procs
from dibs.model import State
from dibs.render import _WARN_SGR, render_top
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
    """The snapshot with these running jobs, each (reserved, held, in swap) or (reserved, held, in swap, swap
    limit), on a 30.6G machine. A job without a swap limit is as an older daemon sends it (#331)."""
    running = [view(10 + i, f"job{i}", State.RUNNING, 1, j[0], 0, 600, started=NOW - 60, cpu_ids=[i],
                    expected_end=NOW + 540, over_estimate=0, mem_in_use=j[1], swap_in_use=j[2],
                    **({"swap_limit": j[3]} if len(j) > 3 else {}))
               for i, j in enumerate(jobs)]  # fmt: skip
    return {**snapshot, "capacity": {**snapshot["capacity"], "mem": TOTAL}, "jobs": running,
            "outside": {"cpus": None, "mem": outside, "vram": {}}, "swap": swap}  # fmt: skip


def _cells(line):
    """A meter's cells: what jobs hold (█), the rest of their reservations or swap limits (▓, #331), the
    half-cell gaps where two jobs meet (▌), outside dibs (▒), free (░), and all."""
    bar = line[line.index("▕") + 1 : line.index("▏")]
    return bar.count("█"), bar.count("▓"), bar.count("▌"), bar.count("▒"), bar.count("░"), len(bar)


def _coloured_row(snap, name):
    for line in render_top(snap, width=120, height=40, color=True).splitlines():
        if ANSI.sub("", line).startswith(f"│ {name}"):
            return line


def test_the_ram_meter_draws_each_jobs_reservation_in_its_colour_without_saying_it(snapshot):
    # #331: the user asked on 12-04 to see the reservations in colour on the meters, not as text.
    line = meters(lines_of(_machine(snapshot, [(6 * GiB, 2 * GiB, 0)], outside=int(5.6 * GiB))))["mem"]
    held, rest, gaps, grey, free, width = _cells(line)
    assert held == round(2 * GiB / TOTAL * width) and held + rest == round(6 * GiB / TOTAL * width), line
    assert held + rest + grey == round((6 * GiB + int(5.6 * GiB)) / TOTAL * width) and free > 0, line
    assert "reserved" not in line and "2G/30.6G   5.6G used outside" in line, line


def test_neighbouring_jobs_keep_a_half_cell_gap_after_their_shaded_part(snapshot):
    line = meters(lines_of(_machine(snapshot, [(4 * GiB, 2 * GiB, 0)] * 3)))["mem"]
    held, rest, gaps, grey, free, width = _cells(line)
    assert gaps == 2 and held + rest + gaps == round(12 * GiB / TOTAL * width), line


def test_reservations_past_what_is_left_shrink_to_fit_and_colour_the_edge(snapshot):
    # 12-04: 52.2G was reserved on 30.6G, as dibs lent RAM jobs reserved but weren't using.
    snap = _machine(snapshot, [(4 * GiB, 2 * GiB, 0)] * 8, outside=int(5.6 * GiB))  # 32G reserved, 16G held
    held, rest, gaps, grey, free, width = _cells(meters(lines_of(snap))["mem"])
    assert free == 0 and held + rest + gaps + grey == width
    assert abs(grey - round(5.6 * GiB / TOTAL * width)) <= 1  # outside use stays to scale
    assert f"\x1b[{_WARN_SGR}m▏" in _coloured_row(snap, "mem")
    fits = _machine(snapshot, [(4 * GiB, 2 * GiB, 0)] * 2)
    assert f"\x1b[{_WARN_SGR}m▏" not in _coloured_row(fits, "mem")


def test_the_swap_meter_draws_each_jobs_swap_limit_in_its_colour(snapshot):
    swap = {"total": 24 * GiB, "outside": int(6.3 * GiB)}
    line = meters(lines_of(_machine(snapshot, [(2 * GiB, GiB, 250 * MiB, GiB)] * 3, swap=swap)))["swap"]
    held, rest, gaps, grey, free, width = _cells(line)
    assert held + rest + gaps == round(3 * GiB / (24 * GiB) * width), line
    assert "750M/24G   6.3G used outside" in line, line


def test_no_swap_limit_is_drawn_from_an_older_daemon_or_for_an_exclusive_job(snapshot):
    swap = {"total": 24 * GiB, "outside": 0}
    for jobs in ([(2 * GiB, GiB, 250 * MiB)] * 3, [(2 * GiB, GiB, 250 * MiB, 0)] * 3):
        assert _cells(meters(lines_of(_machine(snapshot, jobs, swap=swap)))["swap"])[1] == 0


def test_the_swap_meter_draws_each_jobs_swap_and_what_is_used_outside_dibs(snapshot):
    jobs = [(2 * GiB, GiB, 250 * MiB)] * 11  # 11 slivers of swap: 2.7G
    swap = {"total": 24 * GiB, "outside": int(6.3 * GiB)}
    line = meters(lines_of(_machine(snapshot, jobs, swap=swap)))["swap"]
    assert "2.7G/24G   6.3G used outside" in line, line
    held, rest, gaps, grey, free, width = _cells(line)
    assert held + gaps == round(11 * 250 * MiB / (24 * GiB) * width), line  # to scale: slivers don't swell it
    assert held + gaps + grey == round((11 * 250 * MiB + int(6.3 * GiB)) / (24 * GiB) * width), line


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
        assert bars["mem"].rstrip(" │").endswith(("used outside", "/30.6G")), (width, bars["mem"])  # whole
    assert len(widths) == 1, (width, widths)


def test_jobs_holding_more_than_the_ram_fill_the_bar_and_no_more(snapshot):
    # A job dibs can't see counts at its reservation, and programs that left a job's scope count as its
    # own RAM, so the jobs' figure can pass the total: the bar ends at the meter's edge, nothing free.
    bars = meters(lines_of(_machine(snapshot, [(16 * GiB, 16 * GiB, 0)] * 3, outside=GiB)))
    held, rest, gaps, grey, free, width = _cells(bars["mem"])
    assert width == _cells(bars["cpu"])[5] and (held + rest + gaps, grey, free) == (width, 0, 0), bars["mem"]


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


def test_swap_limits_adding_up_past_the_swap_shrink_without_a_warning(snapshot):
    # Swap limits are caps, which normally add up past the swap: nothing is lent, so nothing to warn of.
    swap = {"total": 24 * GiB, "outside": int(6.3 * GiB)}
    snap = _machine(snapshot, [(2 * GiB, GiB, 250 * MiB, 2 * GiB)] * 12, swap=swap)  # 24G of limits
    held, rest, gaps, grey, free, width = _cells(meters(lines_of(snap))["swap"])
    assert free == 0 and held + rest + gaps + grey == width
    assert f"\x1b[{_WARN_SGR}m▏" not in _coloured_row(snap, "swap")
