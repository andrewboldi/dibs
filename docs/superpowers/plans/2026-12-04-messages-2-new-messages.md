# Messages to agents, part 2: the new messages: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** dibs tells an agent, from code and while it matters, when its job runs past its estimate, asked
for far more RAM or CPUs than it used, or needed more RAM than it asked for. Every agent is told that
`dibs:` lines are messages for it.

**Architecture:**
- Each new message is an `advice` event, which part 1's hook delivers and commands deliver to sessions
  without a hook.
- The overrun check runs each tick over running jobs and writes once per job.
- The over-asking check runs once, when a job finishes well.
- The growth notice keeps its code (#251) with a lower threshold.

**Tech Stack:** Python 3.11+, standard library only at runtime; pytest.

**Spec:** docs/superpowers/specs/2026-12-03-messages-to-agents-design.md (part "New messages")

## Global Constraints

- **Each new message at most once an hour per script per session:** `ADVISE_EVERY` and meta
  `advised:<session>:<kind>:<script or argv>`, as `_advise` does.
- **Never to another session.**
- **A tick or a command may not read or write more as the queue grows:** add a cost test in #318's or
  #320's style for each new per-tick path. Count commits with the trace callback, and decoded jobs with
  `store.job_from_dict`.
- **Events through `_event`** (part 1), so the hook's flag is set.
- **Process:** one bd issue mirrored to GitHub, one branch, one PR, test-first.

## Review Focus

1. A job that slept (laptop suspend): its run time leaves out `asleep`, as the planner does, so a night
   asleep isn't an overrun.
2. Thirty running jobs past their estimates on one tick: each is told once, rate-limited per script, so
   a sweep gives one message. The later ticks read no earlier runs.
3. A job whose earlier runs are missing or failed: the overrun message without the runs' times; no
   over-asking advice without agreeing runs.
4. Small jobs: a 1.5G request that peaked at 0.4G is told (1.1G under, under half). A 1G request that
   peaked at 0.2G isn't (under 1G less).
5. A job without a CPU reading (no scope): no CPU advice.

---

### Task 1: Past its estimate

**Files:**
- Modify: `src/dibs/model.py`: `Job.overrun_told: bool = False`
- Modify: `src/dibs/daemon.py`: `_tell_overrun(now)`, called in `_tick` after `_tell_grown`
- Test: `tests/test_overrun_told.py` (new)

**Interfaces:**
- A running job is told once:
  - when `ran = now - started - self._asleep(job)` exceeds
    `request.time + max(OVERRUN_FRACTION * request.time, OVERRUN_MIN)` (from `dibs.planner`);
  - `overrun_told` is set and saved when the line is reached, even if the hourly limit drops the
    message;
  - the text is `Job {id} ({title or name}) has run past its {estimate} estimate ({ran} so far)`;
  - with earlier runs: `. The last {n} runs of {script name} took {times}: estimate closer next time.`;
    the runs are those finished well, from `earlier_runs_of_script`, else `earlier_runs`, limit
    `ADVISE_RUNS`;
  - without: `: estimate closer next time, so dibs can plan around it.`.
  - Kind `overrun`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_job_past_its_estimate_and_a_little_is_told_once(make_daemon, tmp_path): ...
    # 5-minute estimate: nothing at 359 s of running, told at 361 s (300 + max(30, 60)), not again later
def test_the_message_gives_the_last_runs_times(make_daemon, tmp_path): ...
def test_a_sweep_of_one_script_past_its_estimates_gives_one_message_an_hour(make_daemon, tmp_path): ...
def test_time_asleep_isnt_an_overrun(make_daemon, tmp_path): ...
def test_another_session_isnt_told(make_daemon, tmp_path): ...
def test_a_tick_with_jobs_past_their_estimates_reads_no_more_once_they_are_told(make_daemon, tmp_path, monkeypatch): ...
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and see them pass**, plus `tests/test_daemon.py -k "advice or estimate"`.
- [ ] **Step 5: Commit** "Tell a job's session when it runs past its estimate (#N)".

### Task 2: Asked for far more than it used

**Files:**
- Modify: `src/dibs/daemon.py`: `_advise_used(job, now)`, called at the end of `_finish` for a job that
  ended `DONE`
- Test: `tests/test_used_advice.py` (new)

**Interfaces:**
- **Runs:** the job plus its script's (else its command's) earlier runs that finished well, newest
  first, at most `ADVISE_RUNS`. Advice needs 3 or more.
- **RAM:** advise when every run's `peak_mem` is known, the largest is under `request.mem / 2`, and
  `request.mem - largest >= GiB`. Text: `Job {id} ({name}) peaked at {peak} of the {request} RAM it
  asked for. The last {n} runs of {script name} peaked at {largest} at most: --mem {suggest_mem(largest)}
  would do.` Kind `ram_over`.
- **CPUs:** advise when the job asked for 2 or more and each run ran at least 120 s with a known
  `cpu_seconds`. Cores used are `cpu_seconds / ran`, and every run's must be under `cpus / 2`. Text:
  `Job {id} ({name}) kept {cores:.1f} of the {cpus} CPUs it asked for busy. The last {n} runs of
  {script name} kept {largest:.1f} at most: --cpus {max(1, ceil(largest * 1.25))} would do.` Kind
  `cpu_over`.

- [ ] **Step 1: Write the failing tests** (the edges of Review Focus 4 and 5, the runs agreeing or not,
  once an hour per script, another session not told).
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** "Tell a job's session when it asked for far more RAM or CPUs than it used (#N)".

### Task 3: Needed more than it asked for

**Files:**
- Modify: `src/dibs/daemon.py`: `GROWN_TELL = 1.0`, and `_tell_grown`'s docstring
- Modify: `src/dibs/model.py`: the `grew_told` comment
- Test: the #251 tests (`grep -rn "grew_told\|GROWN_TELL\|twice the RAM" tests`)

**Interfaces:** a job holding more than its request is told once, with the `--mem` that would fit (the
message as today).

- [ ] **Step 1: Change the #251 tests' threshold to "more than its request"**, plus one at exactly its
  request (not told).
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Set `GROWN_TELL = 1.0`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** "Tell a job's session as soon as it holds more RAM than it asked for (#N)".

### Task 4: Agents are told that `dibs:` lines are for them

**Files:**
- Modify: `src/dibs/instructions.py`: the block, and the skill
- Test: `tests/test_agents.py` or `tests/test_instructions.py`, whichever holds the block's tests

**Interfaces:** the block and the skill each say: "Lines starting with `dibs:` are messages to you from
dibs, in a command's output or after a tool call. Read them, and don't filter them out of dibs's output."

- [ ] **Steps 1 to 5:** test for the sentence, run it and see it fail, add it, run it and see it pass,
  then commit "Tell agents that dibs: lines are messages for them (#N)".

### Finish

- Run the whole suite. Open the PR closing #N. Merge with `~/dibs-observe/finish_pr.sh`. Deploy, checking
  memory pressure, MemAvailable and `df` first.
- Run `dibs setup --no-service` again, so the instructions files get the new sentence.
- In the next reviews, check the new messages in daemon.log and the events, and their delivery through
  the hook.
