# dibs top draws reservations in colour

2026-12-04. A small change, approved by the user on 2026-12-04. The user's decisions are marked [user].

## Why

On dibs top's RAM and swap meters, the user wants to see how much each running job reserved, drawn in
colour, not as text [user, 2026-12-04: "the reserved amount colored in on the memory and swap (don't
include as text)"]. Today the RAM meter draws what jobs hold (#309) and adds "52.2G reserved" as text.

## Approaches

1. **Two shades of each job's colour (picked):** `█` for what the job holds now, `▓` for the rest of
   its reservation. With `▒` for what's used outside dibs and `░` for free, all four glyphs differ, so
   the meter reads without colour too.
2. **The rest drawn as a dimmed `█`:** cleaner in colour, but without colour it reads as use.
3. **A separate row for reservations:** doubles the rows and splits a job's figures across two lines.

## Design

- **RAM meter, to scale, in this order:**
  - for each running job, `█` for what it holds now, then `▓` for the rest of its reservation (its
    request, or the higher limit it grew to), both in its colour;
  - then `▒` in grey for RAM used outside dibs;
  - then `░` for free.
- **The text** stays "jobs' use/total   N used outside". The "N reserved" note goes, with its room in the
  width budget, which also ends #312's cut "reserved" in narrow terminals.
- **Swap meter, the same:** `█` for a job's swap in use, then `▓` for the rest of its swap limit [user:
  draw the limits]:
  - dibs reserves no swap; the limit is the most a job may hold there: half its RAM request
    (SPILL_SHARE, #257), none for an exclusive job;
  - the daemon sends each running job's limit in its view, from the same function the launch uses;
  - an older daemon sends none, so the meter draws no `▓`.
- **When the reservations don't fit:** dibs lends RAM jobs reserved but aren't using, and 52.2G was
  reserved on 30.6G on 12-04. When use, outside use and the jobs' `▓` parts add up past the total:
  - use and outside use stay to scale;
  - the `▓` parts shrink in proportion to fit what's left;
  - the meter's right edge turns the warning colour.
- **The half-cell gap** between neighbouring jobs (#118) stays at the end of each job's whole segment:
  the last cell of every job but the last becomes `▌` in its colour, whether that cell is `█` or `▓`.
- The CPU, GPU, integrated GPU and temperature rows don't change.
- docs/how-it-works.md says what the meters show.

## Testing

- Cell counts: `█` to scale with what jobs hold, `█`+`▓` with what they reserved, `▒` with outside
  use, `░` free.
- When reservations don't fit: the bar is full, outside use stays to scale, the right edge is in the
  warning colour; it isn't when they fit.
- No "reserved" text, and the meters keep one width at 80 and 127 columns.
- The swap meter draws each job's limit. It draws none for an exclusive job, and none from an older
  daemon's views.
- The daemon's view carries the swap limit the launch set.
