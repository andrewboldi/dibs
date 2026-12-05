# Messages to agents, part 1: the hook channel: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every dibs message for a Claude Code session lands in that session's main conversation,
through a PostToolUse hook that `dibs setup` installs.

**Architecture:**
- The daemon touches a flag file for a session whenever it records a message for it.
- The hook's shell line checks the flag. Only when the flag is there, and the call isn't a subagent's,
  it runs `dibs hook`.
- `dibs hook` takes the session's messages from the daemon over the socket, with no start or restart,
  and prints them as `additionalContext`.
- Once a session's hook has taken messages, its dibs commands stop taking them.

**Tech Stack:** Python 3.11+, standard library only at runtime; pytest; Claude Code hooks.

**Spec:** docs/superpowers/specs/2026-12-03-messages-to-agents-design.md (part "The channel")

## Global Constraints

- Standard library only at runtime. Tests never touch the real dibs (`DIBS_HOME` temp folders, test
  daemons) and never run `dibs setup` against the real `$HOME`.
- The hook never slows a tool call that has no message: without a flag, the shell line ends at once
  and exits 0.
- `dibs hook` never starts or restarts the daemon, waits at most 2 s, prints nothing on stderr, and
  always exits 0.
- Messages go to the main agent only: nothing on a subagent's call (`agent_id` in the hook input).
- The disk line (#211) stays with commands, not the hook.
- One bd issue mirrored to GitHub, one branch, one PR, test-first. The spec rides with this PR.

## Review Focus

1. A session whose hook stops working (setup undone, Claude Code updated): its messages must not be
   lost. My call: commands take a session's messages again once one has waited HOOK_WAIT (30 min)
   for the hook.
2. A flag written while `dibs hook` is reading: the daemon is single-threaded, so the hook op clears
   the flag and takes the messages in one step. Nothing can land between them.
3. A main-agent call whose input contains the text `"agent_id"`, such as output of dibs's own code: the
   shell line skips it as a subagent's. That only delays the message to the next call.
4. A settings.json the user edits after setup, a settings.json that isn't JSON, and setup run twice.
5. A daemon of another build after an upgrade: `dibs hook` gets `build_mismatch` and says nothing,
   restarting nothing.

---

### Task 1: The daemon flags messages and hands them to the hook

**Files:**
- Modify: `src/dibs/paths.py`: a `mail_dir` property on `Paths`, `state_dir / "mail"`
- Modify: `src/dibs/daemon.py`:
  - `_event`;
  - every `self.store.add_event(` call becomes `self._event(`;
  - `notices` split into `_take` and the command path;
  - a new `hook` method and `"hook"` op in `handle`;
  - flags older than `TOLD_WINDOW` are removed in `_retention`.
- Test: `tests/test_hook.py` (new)

**Interfaces:**
- Produces:
  - `Daemon._event(kind: str, data: dict, now: float) -> None`: records the event. When
    `data.get("session")` is set, it touches `paths.mail_dir / session` and, unless it's already set,
    sets meta `mailed:<session>` to now.
  - `Daemon.hook(session: str, now: float) -> dict`, the `"hook"` op (`{"op": "hook", "session": ...}`).
    It returns `{"ok": True, "notices": [...]}` in the shape `notices` returns, without the disk line.
    It unlinks the flag, deletes `mailed:<session>`, sets `hooked:<session>` to now, takes everything
    pending with no folder filter (place None, advice included), and marks the failed jobs it tells as
    seen (told once).
  - `notices(...)` for a session with `hooked:<session>` set returns only the disk line, after
    `_mark_seen`. The exception is when `mailed:<session>` is older than `HOOK_WAIT = 1800.0`; then it
    takes as before.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_message_for_a_session_leaves_a_flag_for_its_hook(daemon, tmp_path):
    failing = submit(daemon, tmp_path, [PY, "-c", "import sys; sys.exit(3)"], session="s1")
    run_until(daemon, lambda: finished(daemon, failing))
    assert (daemon.paths.mail_dir / "s1").exists() and not (daemon.paths.mail_dir / "s2").exists()

def test_the_hook_takes_every_pending_message_once_and_clears_the_flag(daemon, tmp_path):
    # a failure from another folder (a subagent's worktree, #221) goes to the main agent all the same
    ...
    first = daemon.hook("s1", time.time())["notices"]
    assert [n["kind"] for n in first] == ["failed"] and not (daemon.paths.mail_dir / "s1").exists()
    assert daemon.hook("s1", time.time())["notices"] == []

def test_once_its_hook_takes_messages_a_sessions_commands_take_none_but_the_disk_line(daemon, tmp_path): ...

def test_commands_take_the_messages_a_hook_left_waiting_half_an_hour(make_daemon, tmp_path): ...

def test_a_session_without_a_hook_still_gets_its_messages_at_its_commands(daemon, tmp_path): ...

def test_the_hook_reads_as_little_after_a_busy_hour_as_after_a_quiet_one(make_daemon, tmp_path, monkeypatch):
    # #320's measure: jobs the store decodes for one hook call don't grow with jobs that finished meanwhile
    ...
```

- [ ] **Step 2: Run them and see them fail** (`AttributeError: hook` / no `mail_dir`).
- [ ] **Step 3: Implement** as in Interfaces. Make `_take` the body of today's `notices` with
  `place` and `disk` arguments, so the command path stays exactly as it is for sessions without a hook.
- [ ] **Step 4: Run `tests/test_hook.py` and the notice tests** (`tests/test_daemon.py -k notice`,
  `tests/test_notice_places.py`, `tests/test_notice_cost.py`) and see them pass.
- [ ] **Step 5: Commit** "Flag each session's messages, and hand them to its Claude Code hook (#N)".

### Task 2: `dibs hook`

**Files:**
- Modify: `src/dibs/cli.py`:
  - `_notice_lines(notices: list[dict], failures: bool) -> list[str]`, split out of `_tell` (which then
    prints its lines);
  - the `hook` subcommand and `cmd_hook`.
- Test: `tests/test_hook.py`

**Interfaces:**
- Consumes: the `"hook"` op (Task 1).
- Produces: `dibs hook`. It reads the hook's JSON from stdin, and returns at once on bad JSON or when
  `agent_id` is present. Otherwise it sends `{"op": "hook", "build": build_id(), "session": session_id}`
  with `dc._request(paths.socket, payload, 2.0)`: no `Client`, so no autostart and no restart. If the
  reply has notices, it prints
  `{"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "\n".join(lines)}}`.
  Any exception, or a reply that isn't ok, prints nothing. It always returns 0.

- [ ] **Step 1: Write the failing tests**, running `python -m dibs hook` with `dibs_env` and stdin:

```python
def test_dibs_hook_says_nothing_and_starts_nothing_without_a_daemon(dibs_env): ...  # returncode 0, empty stdout and stderr, no socket afterwards
def test_dibs_hook_gives_the_main_agent_its_messages_as_context(dibs_env, tmp_path): ...
    # out = json.loads(stdout); "dibs: " in out["hookSpecificOutput"]["additionalContext"]
def test_dibs_hook_on_a_subagents_call_says_nothing_and_keeps_the_messages(dibs_env, tmp_path): ...
def test_dibs_hook_against_a_daemon_of_another_build_says_nothing_and_restarts_nothing(dibs_env): ...
```

- [ ] **Step 2: Run them and see them fail** (no `hook` subcommand).
- [ ] **Step 3: Implement.** `hook` stays out of `TELLS`.
- [ ] **Step 4: Run them and see them pass**, plus `tests/test_cli.py`, which `_tell`'s split touches.
- [ ] **Step 5: Commit** "Add dibs hook: a session's messages as context after its tool calls (#N)".

### Task 3: `dibs setup` installs the hook, and `--undo` takes it back

**Files:**
- Modify: `src/dibs/agents.py`:
  - `hook_command(mail_dir: Path, dibs_exe: str) -> str`;
  - `put_hook(text: str, command: str) -> str | None`;
  - `remove_hook(text: str, command: str) -> str`;
  - `_write(..., strip=remove_block)`, so an edited JSON file is stripped with `remove_hook`;
  - in `setup`: the hook for Claude Code;
  - in `undo`: `remove_hook` for the keys in `record["json"]`.
- Test: `tests/test_agents.py`

**Interfaces:**
- `hook_command` gives this line, with `shlex.quote`d paths:
  `f=<mail_dir>/"$CLAUDE_CODE_SESSION_ID"; if [ -e "$f" ]; then i=$(cat); case "$i" in *'"agent_id"'*) ;; *) printf '%s' "$i" | <dibs_exe> hook;; esac; fi`.
  Without a flag it ends at once and exits 0. It reads stdin only when a flag is there, and skips
  subagent calls before starting Python. A cold `dibs` start takes 0.11 to 0.28 s, the shell check
  0.02 s.
- `put_hook` parses the text (empty means `{}`) and returns None for text that isn't a JSON object.
  Otherwise it appends `{"matcher": "*", "hooks": [{"type": "command", "command": command, "timeout": 5}]}`
  to `hooks.PostToolUse` unless an entry with that command is there. It returns `json.dumps(obj,
  indent=2) + "\n"`.
- `remove_hook` removes entries holding that command, and a `PostToolUse` or `hooks` it leaves empty.
- `setup` adds the hook to `home/.claude/settings.json` when Claude Code is detected. It records the
  path in `record["json"]` and the command in `record["hook_command"]`. A file that isn't JSON is left
  alone, with the line "Claude Code: left <path> alone: it isn't valid JSON, so dibs couldn't add its
  hook."

- [ ] **Step 1: Write the failing tests**

```python
def test_setup_adds_the_hook_and_keeps_the_users_own_hooks(home): ...
def test_setup_twice_adds_the_hook_once(home): ...
def test_undo_restores_settings_byte_for_byte_when_untouched(home): ...
def test_undo_after_the_users_own_edits_removes_only_dibs_hook(home): ...
def test_setup_leaves_a_settings_file_that_isnt_json_alone_and_says_so(home): ...
def test_the_hook_line_ends_at_once_with_status_0_without_a_flag_and_skips_subagent_calls(tmp_path): ...
    # run hook_command(tmp_path/"mail", fake_dibs) with sh -c, CLAUDE_CODE_SESSION_ID set; fake_dibs
    # is a script that records it ran: no flag -> 0 and not run; flag + agent_id -> 0 and not run;
    # flag, main agent -> run with the input on stdin
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run `tests/test_agents.py` and see it pass.**
- [ ] **Step 5: Commit** "Install the Claude Code hook in dibs setup, and take it back on undo (#N)".

### Finish: merge, deploy, prove, install for real

1. Run the whole suite. Open the PR closing #N, with the spec and this plan in it. Merge with
   `~/dibs-observe/finish_pr.sh`. Deploy, checking memory pressure, MemAvailable and `df` first.
2. **Prove it in a throwaway project first:**
   - Use a temp `DIBS_HOME` daemon, and the hook from `hook_command` in a scratch project's
     `.claude/settings.json`.
   - Make a failed job for a fixed session id, then run `claude -p ... --session-id <that id>
     --allowedTools Bash` there.
   - The transcript must show a `hook_additional_context` attachment with the `dibs:` line, and the
     second tool call none.
3. **Then the real install, which the user's approval of the design covers, said so in the reply:**
   - back up `~/.claude/settings.json`;
   - run `dibs setup --no-service` (no daemon restart);
   - check it with `jq -e '.hooks.PostToolUse[] | .hooks[] | .command' ~/.claude/settings.json`;
   - confirm with `/hooks` that the hook is there.
4. **Measure:** in the next reviews, grep transcripts for `hook_additional_context` entries holding
   `dibs:` lines, against the messages dibs recorded. That's the delivery rate the RAM default (part 3)
   waits for.
