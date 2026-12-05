# Messages to agents, part 3: RAM at face value: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** dibs plans RAM only by what jobs asked for. No job starts or grows on RAM other jobs reserved,
while a job may still grow past its request into RAM nobody reserved.

**Architecture:** `borrow_ram` defaults to false. What it gates is listed below. The tests of borrowing
ask for it explicitly. The docs say why.

**Tech Stack:** Python 3.11+, standard library only at runtime; pytest.

**Spec:** docs/superpowers/specs/2026-12-03-messages-to-agents-design.md (part "RAM at face value")

## What `borrow_ram = false` turns off (read from the code on 12-04)

| Gate | Where | What stops |
|---|---|---|
| `_borrowing()` in `_plan` | `daemon.py`, `_plan` | Starting on RAM other jobs reserved but aren't using (#86, #255), and a young job counting at half (#266) |
| `_borrowing()` in `_grow` (`lend`) | `daemon.py`, `_grow` | Growing into RAM other jobs reserved but aren't using (#149, #182) |
| `_spare()` returns 0 | `daemon.py`, `_spare` | Growing into the margins over other jobs' peaks (#228), **and headroom at launch (#249)** |

Growth into RAM nobody reserved (#155) doesn't depend on it, and stays.

**#249, the user's call, asked in the handoff:** with headroom off, a job launches with its hard limit
at its request. One that jumps past its request faster than dibs's one-second look is killed, where
today it runs on. Two choices:
- **(a)** Accept that. The kill's reason says what `--mem` to ask, and the agent learns.
- **(b)** Keep headroom at launch, but take it only from RAM nobody reserved: cap `_spare`'s figure by
  the unreserved RAM, and drop `_spare`'s `borrow_ram` gate for the launch only.

I'd pick (b), since it's the same kind of room as #155's growth, which the user kept. If (b), it's Task 2.

## Global Constraints

- **Don't deploy this part until part 1's hook is measured to deliver messages** and part 2's messages
  have run a day:
  - on 12-04, 52.2G was reserved on 30.6G, with 12G used outside dibs;
  - with the new default, nothing new starts until reservations fall under what's left, which stalls
    the queue for as long as that takes;
  - the agents must first hear that they ask for too much.
- Tests use test daemons only. One bd issue mirrored to GitHub, one branch, one PR, test-first.

## Review Focus

1. **A machine short of memory:** `_borrowing()` was already false there, so nothing changes.
2. **`borrow_ram = true` in config.toml** keeps today's behaviour exactly: the borrowing tests pass with
   it.
3. **A job that grew past its request (#155) counts at its raised limit**, so nothing starts into the
   RAM it grew into.
4. **`ram_reserve` (#253)** subtracts only the bet on use, so with borrowing off it subtracts nothing.
   The docs must not say otherwise.
5. **dibs top:** the meter's warning edge, from the colours plan, should show rarely once reservations
   stay within the RAM.

---

### Task 1: The default is false, and the tests and docs follow

**Files:**
- Modify: `src/dibs/machine.py`: `borrow_ram: bool = False`, with the comment saying why (the user's
  decision of 2026-12-03)
- Modify: the borrowing tests that relied on the default: add `config=Config(borrow_ram=True)`. Find
  them by running the suite after the change; expect the #86, #149, #182, #228, #249, #255 and #266
  tests.
- Modify: `docs/caveats.md` (around line 71-77), `docs/how-it-works.md` (around lines 101 and 205)
- Test: `tests/test_face_value.py` (new)

- [ ] **Step 1: Write the failing tests**

```python
def test_by_default_no_job_starts_in_ram_a_running_job_reserved_but_isnt_using(make_daemon, tmp_path): ...
def test_by_default_a_job_still_grows_past_its_request_into_ram_nobody_reserved(make_daemon, tmp_path): ...
def test_borrow_ram_true_lets_a_job_start_in_ram_reserved_but_unused_as_before(make_daemon, tmp_path): ...
```

- [ ] **Step 2: Run them and see the first fail.**
- [ ] **Step 3: Set the default.** Run the whole suite, and give each borrowing test that now fails
  `Config(borrow_ram=True)`. Ledger every test changed.
- [ ] **Step 4: Run the whole suite and see it pass.**
- [ ] **Step 5: Update the docs**: the default, why, and what it costs: longer waits until agents trim
  their requests (20.3G reserved and unused, on average, from 12:53 to 18:51 on 12-03).
- [ ] **Step 6: Commit** "Plan RAM by what jobs ask for, not by what they use (#N)".

### Task 2 (only if the user picks (b)): Headroom at launch from RAM nobody reserved

**Files:** Modify `src/dibs/daemon.py`, `schedule`'s launch headroom (#249). Test: `tests/test_headroom.py`.

**Interfaces:** with `borrow_ram` false, a launch's headroom is `min(step, spare, unreserved after this
pass's starts)`. Here `spare` is `_spare`'s figure computed without the `borrow_ram` gate, still 0 above
`MARGIN_PRESSURE`. Growing into margins (#228) stays gated.

- [ ] **Steps 1 to 5:**
  - a test that with the default, a job launches a step above its request while nobody has reserved
    that RAM, and at its request when others have;
  - run it and see it fail, implement, run it and see it pass;
  - commit "Keep headroom at launch from RAM nobody reserved (#N)".

### Finish

- Run the whole suite. Open the PR closing #N. Merge with `~/dibs-observe/finish_pr.sh`.
- **Deploy only past the gate above**, checking memory pressure, MemAvailable and `df` first.
- Watch the queue after the restart. In the next review, report waits and kills at the limit before and
  after.
