# dibs top reservation colours: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** dibs top's RAM and swap meters draw each running job's reservation (RAM) and swap limit (swap)
in its colour, `█` for what it holds and `▓` for the rest, and the "reserved" text goes.

**Architecture:** The daemon adds each running job's swap limit to its view, from one function the launch
uses too. The renderer's `_bar` draws a shaded part after each job's held part. `_machine` shrinks those
parts to fit what use and outside use leave, and colours the meter's right edge when it had to.

**Tech Stack:** Python 3.11+, standard library only at runtime; pytest.

**Spec:** docs/superpowers/specs/2026-12-04-top-reserved-colours-design.md

## Global Constraints

- Standard library only at runtime.
- Tests use test daemons (`make_daemon`) and never the real dibs. Run the suite as
  `systemd-run --user --scope --quiet --collect -- uv run pytest -q`.
- Glyphs: `█` held, `▓` the rest of a reservation or swap limit (both in the job's colour), `▒` outside
  dibs (`_OUTSIDE_SGR`), `░` free (`"2"`). The shrunk edge is `_WARN_SGR` (`38;5;136`).
- The last cell of every job's whole segment but the last job's becomes `▌` in its colour (#118).
- One bd issue mirrored to GitHub, one branch, one PR that closes it. Commits: a plain sentence and a
  body that says why, ending with the Co-Authored-By and Claude-Session lines.

## Review Focus

1. A job holding more than it reserved (it grew, #155, or dibs can't see it and counts its reservation):
   its `▓` part is 0, never negative, and it shrinks nothing.
2. Reservations far past the RAM (52.2G on 30.6G): the bar is exactly the meter's width, the outside use
   stays to scale, and the edge is in the warning colour.
3. 80-column terminals and totals that print in two characters (8G): the meters keep one width, and the
   text ends whole at "used outside" or the figures.
4. An older daemon's views without `swap_limit`: the swap meter draws use only, with no `KeyError`.
5. Jobs that hold slivers: drawn to scale with no one-cell minimum, as #309 does, for both parts.

---

### Task 1: The daemon sends each running job's swap limit

**Files:**
- Modify: `src/dibs/daemon.py`: a module function beside `SPILL_SHARE`, the launch's `swap_limit=`
  argument in `schedule`, and the running branch of `_view`
- Test: `tests/test_top_memory.py`

**Interfaces:**
- Produces: `swap_limit(job: Job) -> int` in `dibs.daemon`, the bytes a running job may hold in swap:
  `0 if job.request.exclusive else int(job.request.mem * SPILL_SHARE)`. A running job's view gets
  `"swap_limit"` (int bytes).

- [ ] **Step 1: Write the failing test**

```python
def test_top_is_told_each_running_jobs_swap_limit(make_daemon, tmp_path):
    from dibs.daemon import swap_limit

    d = make_daemon()
    j = submit(d, tmp_path, [PY, "-c", "import time; time.sleep(30)"], mem=4 * GiB)
    run_until(d, lambda: job(d, j).state == State.RUNNING)
    assert {v["id"]: v for v in d.snapshot()["jobs"]}[j]["swap_limit"] == 2 * GiB  # half its request (#257)
    assert swap_limit(replace(job(d, j), request=replace(job(d, j).request, exclusive=True))) == 0
    d.cancel([j])
    run_until(d, lambda: job(d, j).state == State.CANCELLED)
```

- [ ] **Step 2: Run it and see it fail**

Run: `systemd-run --user --scope --quiet --collect -- uv run pytest -q tests/test_top_memory.py -k swap_limit`
Expected: FAIL with `ImportError` for `swap_limit`.

- [ ] **Step 3: Add `swap_limit(job)` and use it at the launch and in `_view`**

- [ ] **Step 4: Run it and see it pass**, then the whole of `tests/test_top_memory.py`.

- [ ] **Step 5: Commit** "Send each running job's swap limit to dibs top (#N)".

### Task 2: The meters draw reservations and swap limits in colour

**Files:**
- Modify: `src/dibs/render.py`: `_bar`, `_machine` (the mem and swap rows, the "reserved" note, the
  `room` budget, the right edge)
- Modify: `tests/test_top_memory.py`: the `_machine` and `_cells` helpers, the RAM meter test, the
  width test
- Modify: `docs/how-it-works.md`: the paragraph on dibs top's meters

**Interfaces:**
- Consumes: `"swap_limit"` in running jobs' views (Task 1). It may be missing, from an older daemon.
- Produces:
  - `_fit(held: list[float], rests: list[float], outside: float, total: float) -> tuple[list[float], bool]`:
    the rests shrunk in proportion to fit `total - sum(held) - outside` (0 if that is negative), and
    whether they shrank.
  - `_bar(width, total, shares, outside=0, to_scale=False, rests: list[float] | None = None)`: job i's
    `rests[i]` is drawn as `▓` in its colour, right after its `█`, both counted in the running total
    that places cells to scale.

- [ ] **Step 1: Update the test helpers**

`_machine(snapshot, jobs, *, outside=0, swap=None)` takes each job as `(reserved, held, in_swap)` or
`(reserved, held, in_swap, swap_limit)`, and puts `swap_limit` in the view only when given.
`_cells(line)` returns `(held, rest, gaps, grey, free, width)`: the counts of `█`, `▓`, `▌`, `▒` and `░`,
and the bar's length.

- [ ] **Step 2: Write the failing tests**

```python
def test_the_ram_meter_draws_each_jobs_reservation_in_its_colour_without_saying_it(snapshot):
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
```

`lines_of` strips colour codes, so the edge test uses a helper that renders in colour and finds the row
by its stripped text:

```python
def _coloured_row(snap, name):
    for line in render_top(snap, width=120, height=40, color=True).splitlines():
        if ANSI.sub("", line).startswith(f"│ {name}"):
            return line
```

Replace `test_the_ram_meter_draws_what_jobs_hold_and_says_what_they_reserved` with the
first test above. In `test_the_meters_keep_one_width_and_the_ram_text_stays_whole`, the RAM row now ends
with `used outside` (all three cases have outside use or none: assert it ends with the figures or `used
outside`).

- [ ] **Step 3: Run them and see them fail**

Run: `systemd-run --user --scope --quiet --collect -- uv run pytest -q tests/test_top_memory.py`
Expected: the new tests FAIL. There is no `▓` yet and the text still says "reserved".

- [ ] **Step 4: Implement `_fit` and the `rests` in `_bar`, and use them in `_machine`**

- In `_machine`:
  - a mem row's rests are `max(0, _reserved(j) - held_j)`;
  - a swap row's are `max(0, (j.get("swap_limit") or 0) - swapped_j)`.
- Fit each meter's rests with `_fit`, and draw the right edge in `_WARN_SGR` when they shrank, `_BORDER`
  otherwise.
- Drop the "reserved" note, the `reserved` sum, and the `"   99.9G reserved"` allowance in `room`.
- In `_bar`, the gap goes on each job's last piece (its `▓` piece when it has one), not on every piece.

- [ ] **Step 5: Run them and see them pass**, then `tests/test_top.py` and `tests/test_top_memory.py` whole.

- [ ] **Step 6: Say it in docs/how-it-works.md**

What the four glyphs mean, the swap limit (half the request, none for an exclusive job), and the
warning-coloured edge when reservations don't fit.

- [ ] **Step 7: Commit** "Draw each job's reservation and swap limit in its colour on dibs top's meters (#N)".

### Finish

- Run the whole suite. Open the PR closing #N, with the spec and this plan in it. Merge after the checks
  pass, with `~/dibs-observe/finish_pr.sh`.
- Deploy, checking memory pressure, MemAvailable and `df` first. Look at `dibs top` on the real machine.
