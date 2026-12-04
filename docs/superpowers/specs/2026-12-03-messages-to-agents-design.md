# dibs messages agents directly, and takes their requests at face value

2026-12-03. Approved by the user on 2026-12-04. The user's decisions are marked [user].

## Why

dibs's messages reach agents only as `dibs:` lines in the output of their dibs commands, and agents
drop them:
- They pipe that output through `tail -1`, `grep -v "^dibs: "` and `/dev/null`.
- They call dibs from scripts that keep only the job number.

In three measured windows between 22:55 on 12-02 and 18:51 on 12-03, dibs recorded 71 messages and
handed out 68 of them, and 8 reached an agent's conversation. Telling one session's agents to keep
the lines didn't change that: none of the 5 it was handed afterwards arrived.

The user wants agents to set their own requests and estimates and get better at them. dibs should
tell them from code when they are off, never second-guess them in scheduling [user]:
- "we shouldn't assume RAM usage beyond what's requested";
- "if a job is running past what it expected or normally does you must message (via code in dibs
  repo) that agent";
- "automatically determine this in the code and have the code send a message to that agent".

## Goals, non-goals, anti-goals

**Goals:**
- Every dibs message for a Claude Code session lands in that session's main conversation.
- Agents hear while it matters that a job:
  - ran past its estimate;
  - asked for far more RAM or CPUs than it used;
  - needed more RAM than it asked for.
- dibs plans RAM only by what jobs asked for.

**Non-goals:**
- New delivery for other agent CLIs. They keep the lines, plus an instruction not to drop them.
- Priority debt (#317).
- GPU-memory planning (#173, #183).

**Anti-goals:**
- A hook that slows every tool call of every session.
- Messages lost in subagents.
- The same advice every few minutes.

## Approaches for the channel (tested 2026-12-03; the user asked to test both and pick one)

1. **A Claude Code hook (picked).** Claude Code runs a command after each tool call, and that command's
   `additionalContext` goes into the conversation. It is documented end to end. Tested with a
   headless session and a subagent:
   - The hook fires for the main agent's and the subagent's calls.
   - Its `session_id` is the session id dibs already stores, and so is `CLAUDE_CODE_SESSION_ID` in its
     environment.
   - The text lands in the context of whichever agent made the call. A subagent's call puts it in the
     subagent's context, which ends with the subagent. So dibs delivers only on the main agent's calls.
2. **The session inbox socket.** It would reach idle sessions and needs no settings change, but:
   - Its message format is not documented. Two probe messages, plain text and JSON, never arrived.
   - dibs's daemon isn't one of the session's own child processes, so a session that skips permission
     prompts would hold each message for the user's approval.
3. **Lines in command output**, as today: agents drop them.

## Design

### The channel

- `dibs setup` adds one PostToolUse hook, for all tools, to `~/.claude/settings.json`.
  - It is a shell test for a flag file, `<dibs state>/mail/$CLAUDE_CODE_SESSION_ID`. When there is no
    flag, as on nearly every call, it ends at once. When there is one, it runs `dibs hook`.
  - Setup merges the hook into the user's existing hooks and records what it added. `dibs setup --undo`
    restores the file byte for byte if nothing else changed it since; otherwise it removes only that
    entry.
  - A settings file that isn't valid JSON is left alone, and setup says so.
- `dibs hook` reads the hook's input.
  - On a subagent's call (`agent_id` present) it says nothing, and the messages wait for the main
    agent's next call.
  - Otherwise it takes the session's pending messages from the daemon and returns them as
    `additionalContext`, one `dibs:` line each.
  - It never starts the daemon, waits at most 2 s, and on any error exits 0 silently.
- The daemon touches a session's flag file when it records a message for that session. It removes the
  file once the hook has taken everything pending.
- Once a session's hook has taken messages, its dibs commands stop taking that session's messages:
  they'd print them into pipes and count them as told. The disk-low line stays with the commands.
- The hook carries every message kind: stops, failures (told once, since it is in the conversation),
  advice, idle GPU, disk writer, and the new kinds below.
- An idle session gets its messages at its next tool call.

### New messages

Each new message goes out at most once an hour per script per session, so a batch gives one.

- **Past its estimate.** A running job that has run its estimate plus a little (10% or a minute,
  whichever is more: the planner's own "a little longer") is told once, for example:
  "Job 10302 (localci-…-s0) has run past its 8m estimate (11m so far). The last 5 runs of run_fast.py
  took 22m, 25m, 21m, 25m, 25m: estimate closer next time."
- **Asked for far more than it used.** When a job ends, its session is told if both hold:
  - its RAM peak was under half its request and at least 1G under it;
  - the last runs of the same script agree.

  For example: "Job 9836 peaked at 0.1G of the 2.9G it asked for. The last 5 runs of rs_tree.sh peaked
  at 1.1G at most: --mem 1.5G would do." The same applies to CPUs, for a job that ran 2 minutes or more
  using under half of the CPUs it asked for.
- **Needed more than it asked for.** A job that grows past its request is told at once, with the --mem
  that would fit. Today it is told only past twice its request (#251).
- **For all agents' instructions:** lines starting with `dibs:` are messages for you; don't filter them
  out.

### RAM at face value [user: yes, yes, no]

- A running job counts at what it asked for, or at the limit it grew to. dibs no longer plans RAM by
  use (#86, #255):
  - No job starts on RAM other jobs reserved but aren't using.
  - A young job no longer counts at half (#266).
  - Growth into other jobs' unused RAM and margins (#182, #228) stops too.
- This is the `borrow_ram` setting. Its default becomes false, and the docs say why.
- A job may still grow past its request into RAM nobody reserved (#155), so its work isn't killed for
  nothing. Its agent is told to ask for more [user: no to stopping growth].
- **Cost:** jobs wait longer until agents trim their requests. From 12:53 to 18:51 on 12-03, 20.3G of
  reserved RAM sat unused on average while jobs waited.
- **Unchanged:** once a job is past its estimate, the planner still guesses its end (#185, #227). It has
  to plan around something, and the agent hears that it underestimated.

## Testing

- **Setup and undo:**
  - existing hooks are kept;
  - a byte-identical restore when untouched;
  - only dibs's entry is removed after the user's own edits;
  - a malformed file is left untouched.
- **`dibs hook`:**
  - without a flag it outputs nothing and starts nothing;
  - on a main-agent call it returns the messages and clears them;
  - on a subagent's call it returns nothing and keeps them;
  - with the daemon down it exits 0 silently.
- **Messages:** each new kind fires at its threshold and not below it, once an hour per script per
  session, and never to another session.
- **RAM:** by default a waiting job doesn't start in RAM a running job reserved but isn't using. Growth
  into unreserved RAM still happens, and `borrow_ram = true` keeps today's behavior.
- **Live, after deploying:** grep the transcripts for `hook_additional_context` entries holding dibs's
  lines. That is the delivery rate.

## Order of work

Each step gets its own bd issue mirrored to GitHub and its own PR, tests first.

1. The hook channel: setup and undo, `dibs hook`, the daemon's flag files, and commands no longer taking
   a hooked session's messages.
2. The new messages and the instructions line.
3. RAM at face value: the default and the docs.
