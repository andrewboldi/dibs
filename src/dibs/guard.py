"""The guard: GPU processes that aren't dibs jobs are stopped, with a note saying how to use dibs.
So is the largest program outside dibs when the machine runs short of memory (#135).

It watches the GPUs and the machine's memory, not the agents, so it works whichever agent CLI
started the process, including ones dibs has never heard of.
"""

import math
import os
import re
import shlex
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from dibs import procs
from dibs.agents import AGENTS, PANE_SCOPES
from dibs.gpu import GpuProcess
from dibs.model import script_of
from dibs.units import format_size, suggest_size

WHY = {
    "allowed": "allowlisted",
    "allowed-folder": "in an allowed folder",
    "desktop": "launched from the desktop",
    "other-user": "another user's",
    "other-dibs": "another dibs's job",
    "preexisting": "already running when the guard started",
    "inherited": "started by work that was already running when the guard started",
    "warn": "warn mode",
    "off": "the guard is off",
}


@dataclass(frozen=True)
class Verdict:
    pid: int
    gpu_index: int
    used: int | None
    kind: str  # job, stop, warn, allowed, allowed-folder, desktop, other-user, other-dibs, preexisting, inherited, off
    job_id: int | None


def _allowed(pid: int, allow: Sequence[str]) -> bool:
    if not allow:
        return False
    names = {procs.exe_name(pid) or ""}
    argv = procs.cmdline(pid)
    if argv:
        names.add(os.path.basename(argv[0]))
    return bool(names & set(allow))


def _working_in(pid: int, folders: Sequence[str]) -> bool:
    """Whether the process's working folder is one of these folders (real paths), or inside one."""
    cwd = procs.cwd(pid) if folders else None
    return cwd is not None and any(cwd == f or cwd.startswith(f.rstrip(os.sep) + os.sep) for f in folders)


def in_allowed_folder(pid: int, folders: Sequence[str]) -> bool:
    """Whether the process, or a program it runs under, works in one of the allowed folders (#390): what
    such a program started stays allowed after changing folder. Only up to its terminal: the tmux server
    or terminal that opened the pane has a folder of its own, which says nothing about the pane's."""
    if not folders:
        return False
    for _ in range(64):
        if _working_in(pid, folders):
            return True
        up = procs.parent(pid) or 0
        terminal = procs.tty(pid)
        if up <= 1 or (terminal and procs.tty(up) != terminal):
            return False  # `pid` is the first process on its terminal: its parent is what opened it
        pid = up
    return False


# Apps that host a shell, where agents run (terminals, editors with a built-in terminal, agent apps):
# their scopes are policed even when they were launched from the desktop.
_SHELL_HOSTS = re.compile(
    r"term|konsole|kitty|alacritty|foot|tilix|ghostty|ptyxis|kgx|console|guake|tilda|yakuake|rxvt|"
    r"wezterm|warp|contour|blackbox|sakura|code|codium|cursor|windsurf|zed|jetbrains|idea|pycharm|"
    r"clion|goland|webstorm|rider|studio\.android|emacs|vim|claude",
    re.IGNORECASE,
)


def _launched_from_desktop(pid: int) -> bool:
    """Whether the process runs in the scope a desktop launcher gives an app (app-gnome-<app>-<n>.scope,
    app-<app>@<n>.service), for an app that doesn't host shells. The cgroup, unlike the parent
    processes, survives nohup and setsid, so an agent's detached process is still its terminal's (#92).
    snapd gives a snap app a scope of its own (snap.<snap>.<app>-<uuid>.scope) wherever it starts: it
    was launched from the desktop when nothing it runs under has a terminal (#434)."""
    leaf = (procs.cgroup(pid) or "").rstrip("/").rsplit("/", 1)[-1]
    if leaf.startswith("snap.") and leaf.endswith(".scope"):
        return not _SHELL_HOSTS.search(leaf) and not _under_a_terminal(pid)
    if not leaf.startswith("app-") or not leaf.endswith((".scope", ".service")):
        return False
    return not _SHELL_HOSTS.search(leaf)


def _under_a_terminal(pid: int) -> bool:
    """Whether the process, or a program it runs under, has a controlling terminal."""
    for _ in range(64):
        if procs.tty(pid):
            return True
        up = procs.parent(pid) or 0
        if up <= 1 or up == pid:
            return False
        pid = up
    return False


def classify(
    gpu_procs: Sequence[GpuProcess],
    *,
    job_of_pid: Mapping[int, int],
    mode: str,
    allow: Sequence[str],
    since: float,
    my_uid: int,
    parents: Collection[tuple[int, int]] = (),
    instance: str = "",
    desktop: bool = True,
    folders: Sequence[str] = (),
) -> list[Verdict]:
    """What to do about each GPU process. `parents` are (pid, start ticks) of programs whose GPU
    processes were already running when the guard started: what they start later is theirs too."""
    verdicts = []
    for p in gpu_procs:
        if p.pid in job_of_pid:
            verdicts.append(Verdict(p.pid, p.gpu_index, p.used, "job", job_of_pid[p.pid]))
            continue
        kind = _judge(p.pid, mode, allow, since, my_uid, parents, instance, desktop, folders)
        if kind is not None:
            verdicts.append(Verdict(p.pid, p.gpu_index, p.used, kind, None))
    return verdicts


def _judge(
    pid: int, mode: str, allow: Sequence[str], since: float, my_uid: int,
    parents: Collection[tuple[int, int]], instance: str, desktop: bool, folders: Sequence[str],
) -> str | None:  # fmt: skip
    """What to do about a process outside dibs: "stop", "warn", or why it's left alone (a WHY key);
    None if it's gone. With the guard off, everything outside dibs is left alone, but still counted (#384)."""
    owner = procs.uid(pid)
    started = procs.start_time(pid)
    if owner is None or started is None:
        return None
    if mode == "off":
        return "off"
    if owner != my_uid:
        return "other-user"
    if _other_dibs_job(pid, instance):
        return "other-dibs"
    if _allowed(pid, allow):
        return "allowed"
    if in_allowed_folder(pid, folders):
        return "allowed-folder"
    if desktop and _launched_from_desktop(pid):
        return "desktop"
    if started < since:
        return "preexisting"
    if parents and _descends_from(pid, parents):
        return "inherited"
    return "stop" if mode == "all" else "warn"


AGENT_COMMANDS = frozenset(command for *_, command in AGENTS)


def _is_agent(pid: int) -> bool:
    """Whether the process is an agent CLI itself (claude, codex, ...), run directly or by an
    interpreter: stopping one is what the RAM guard is there to prevent."""
    argv = procs.cmdline(pid) or []
    names = {procs.exe_name(pid) or ""} | {os.path.basename(arg) for arg in argv[:2]}
    return bool(names & AGENT_COMMANDS)


def _where_agents_run(pid: int) -> bool:
    """Whether the process runs where agents work: in a terminal pane's scope (tmux, VTE), or under
    an agent CLI, as in an editor's built-in terminal. The rest of the desktop (snap apps, the shell,
    user services) runs in scopes of its own, and the RAM guard never stops it."""
    leaf = (procs.cgroup(pid) or "").rstrip("/").rsplit("/", 1)[-1]
    if leaf.startswith(PANE_SCOPES):
        return True
    for _ in range(64):
        pid = procs.parent(pid) or 0
        if pid <= 1:
            return False
        if _is_agent(pid):
            return True
    return False


def ram_hog(
    programs: Sequence[tuple[int, int]],
    *,
    minimum: int,
    in_dibs: Callable[[int], bool],
    mode: str,
    allow: Sequence[str],
    since: float,
    my_uid: int,
    parents: Collection[tuple[int, int]] = (),
    instance: str = "",
    desktop: bool = True,
    folders: Sequence[str] = (),
    left: list[tuple[int, int, str]] | None = None,
) -> tuple[int, int, str] | None:
    """The program to stop while the machine is short of memory, as (pid, RAM it holds, "stop" or
    "warn"): the largest one outside dibs that holds at least `minimum` bytes and runs where agents
    work, leaving alone the agent CLIs themselves, programs an agent runs under (stopping a program
    stops what it started), and what the GPU guard leaves alone. `left` collects (pid, held, why) for
    each large one left alone, for dibs's log (#191)."""
    cmap: dict[int, list[int]] | None = None
    for pid, held in sorted(programs, key=lambda p: -p[1]):
        if held < minimum:
            break
        if mode == "off":
            continue
        why = None
        if in_dibs(pid):
            why = "a dibs job"
        elif _is_agent(pid):
            why = "an agent CLI"
        elif not _where_agents_run(pid):
            why = "not in an agent's terminal"
        else:
            cmap = procs.children_map() if cmap is None else cmap
            if any(_is_agent(child) for child in procs.descendants(pid, cmap)):
                why = "an agent runs under it"  # stopping it would stop the agent: the tmux server, a pane's shell (#141)
        if why is None:
            kind = _judge(pid, mode, allow, since, my_uid, parents, instance, desktop, folders)
            if kind in ("stop", "warn"):
                return pid, held, kind
            why = _LEFT_ALONE.get(kind or "", kind)
        if why and left is not None:
            left.append((pid, held, why))
    return None


_LEFT_ALONE = {
    "other-user": "another user's",
    "other-dibs": "another dibs's job",
    "allowed": "on the guard's allow list",
    "allowed-folder": "in a folder on the guard's allow list",
    "desktop": "launched from the desktop",
    "preexisting": "it was running before the guard started",
    "inherited": "started by a program the guard leaves alone",
}


def _other_dibs_job(pid: int, instance: str) -> bool:
    """Whether the process is a job of another dibs of this user (another DIBS_HOME): every job
    carries its dibs's instance id and its job id in its environment."""
    env = procs.environ(pid) or {}
    theirs = env.get("DIBS_INSTANCE")
    return bool(env.get("DIBS_JOB_ID") and theirs and theirs != instance)


def _descends_from(pid: int, parents: Collection[tuple[int, int]]) -> bool:
    for _ in range(64):
        pid = procs.parent(pid) or 0
        if pid <= 1:
            return False
        if (pid, procs.start_ticks(pid)) in parents:
            return True
    return False


QUOTED_MAX = 300  # characters of a program's command line that a message quotes (#375)
OPERATOR = frozenset("();<>|&")  # what a shell word made only of these is: an operator, not a word


def _words(script: str) -> list[str] | None:
    """A shell script's words and operators, split as a shell would, or None if it can't be read so."""
    lex = shlex.shlex(script, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        return list(lex)
    except ValueError:
        return None


def agent_command(argv: Sequence[str]) -> str | None:
    """The command an agent ran, when `argv` is its CLI's shell wrapper around it: a shell's -c script
    that ends `eval '<command>' < /dev/null && pwd -P >| <file>`, saving the folder the command left the
    shell in, as Claude Code's Bash tool runs every command. A subshell the command forks keeps that
    command line, and a notice once quoted all 3 KB of it, twice (#375). None for anything else."""
    if len(argv) != 3 or argv[1] != "-c" or os.path.basename(argv[0]).lstrip("-") not in SHELLS:
        return None
    words = _words(argv[2]) or []
    if words[-5:-1] != ["&&", "pwd", "-P", ">|"]:
        return None
    rest = words[:-5]
    if rest[-2:] == ["<", "/dev/null"]:
        rest = rest[:-2]
    return rest[-1] if len(rest) >= 2 and rest[-2] == "eval" else None


def _named(argv: Sequence[str]) -> tuple[str, str]:
    """How a message names a program, and what it suggests queueing instead: the command the agent ran
    when the program is its CLI's wrapper around one (#375), cut to QUOTED_MAX characters; and a command
    `dibs run` can take as it is, through the agent's shell when it's more than one, or COMMAND when the
    name had to be cut."""
    if not argv:
        return "this process", "COMMAND"
    command = agent_command(argv)
    if command is None:
        named = queued = shlex.join(argv)
    else:
        words = _words(command)
        one = words is not None and "\n" not in command and not any(w and set(w) <= OPERATOR for w in words)
        named, queued = command, command if one else shlex.join([os.path.basename(argv[0]), "-c", command])
    if len(named) > QUOTED_MAX:
        return named[: QUOTED_MAX - 1] + "…", "COMMAND"
    return named, queued


def stop_message(pid: int, argv: Sequence[str], gpu_index: int, used: int | None, rss: int | None) -> str:
    command, queued = _named(argv)
    usage = f"{format_size(used)} on GPU {gpu_index}" if used else f"GPU {gpu_index}"
    mem = format_size(suggest_size(rss)) if rss else "SIZE"
    vram = format_size(suggest_size(used)) if used else "SIZE"
    return (
        f"dibs: stopped `{command}` (pid {pid}): it used {usage} outside dibs.\n"
        "dibs: GPUs on this machine are shared through dibs. Run it as a job instead:\n"
        f"dibs:   dibs run --cpus N --mem {mem} --vram {vram} --time ESTIMATE -- {queued}\n"
        "dibs: `dibs agent-help` explains how to choose N and ESTIMATE."
    )


def ram_stop_message(pid: int, argv: Sequence[str], held: int, available: int, total: int) -> str:
    """What a program stopped for RAM leaves in its output: why, and how to keep it from happening again."""
    command, queued = _named(argv)
    return (
        f"dibs: stopped `{command}` (pid {pid}): it held {format_size(held)} of RAM outside dibs while the "
        f"machine was running out of memory ({format_size(available)} of {format_size(total)} left).\n"
        "dibs: Programs outside dibs get no RAM set aside, so left running it would have stalled every program "
        "here until the kernel killed it, or something else.\n"
        "dibs: So it doesn't happen again, run it as a job: a job gets the RAM it reserves.\n"
        f"dibs:   dibs run --cpus N --mem {format_size(suggest_size(held))} --time ESTIMATE -- {queued}\n"
        "dibs: Run every step that may need more than a few GB of RAM through dibs, not only GPU work. "
        "`dibs agent-help` explains how to choose N, --mem and ESTIMATE."
    )


def _session_of(pid: int, env: Mapping[str, str]) -> str | None:
    """The session dibs gives the agent that started the process (client.current_session), so the
    agent can be told about a stop at its next dibs command."""
    named = env.get("DIBS_SESSION") or env.get("CLAUDE_CODE_SESSION_ID")
    if named:
        return named
    try:
        return f"t{os.getsid(pid)}"
    except OSError:
        return None


def stop_for_ram(pid: int, held: int, available: int, total: int, folders: Sequence[str] = ()) -> dict | None:
    """Stop a program (and what it started) for holding too much RAM outside dibs, leaving the note in
    its output; the event to record, or None if it was already gone."""
    if not procs.alive(pid):
        return None
    argv = procs.cmdline(pid) or [name for name in [procs.exe_name(pid)] if name]
    env = procs.environ(pid) or {}
    message = ram_stop_message(pid, argv, held, available, total)
    session = _session_of(pid, env)
    procs.stop_with_message([pid], message, keep=lambda child: _working_in(child, folders))
    return {"pid": pid, "command": argv, "ram": held, "session": session, "message": message}


def heavy_message(pid: int, argv: Sequence[str], cores: int, seconds: float) -> str:
    """What an agent is told when a program in its terminal kept many cores busy outside dibs (#158)."""
    command, queued = _named(argv)
    minutes = max(1, round(seconds / 60))
    return (
        f"dibs: `{command}` (pid {pid}) has kept about {cores} cores busy for "
        f"{'a minute' if minutes == 1 else f'{minutes} minutes'} outside dibs, in your terminal.\n"
        "dibs: CPU-heavy work goes through dibs, which gives it cores of its own: outside dibs it competes with "
        "jobs for theirs, and jobs come first. Next time, queue it:\n"
        f"dibs:   dibs run --cpus {cores} --mem SIZE --time ESTIMATE -- {queued}\n"
        "dibs: `dibs agent-help` explains how to size a request."
    )


SHELLS = frozenset({"sh", "bash", "zsh", "dash", "fish", "ksh"})


def _is_shell(pid: int) -> bool:
    argv = procs.cmdline(pid) or [""]
    return bool({procs.exe_name(pid) or "", os.path.basename(argv[0]).lstrip("-")} & SHELLS)


def _program_of(pid: int, pane: Collection[int]) -> int | None:
    """The program an agent ran that a process in its terminal belongs to: walking up from the process,
    the one the agent's command shell started (#170), so a busy browser helper or compiler names the
    script or build that started it. None for what the agent CLI started itself, with no shell in
    between, such as a tool server: the agent never ran it as a command, and can't queue it."""
    path = [pid]
    for _ in range(64):
        up = procs.parent(path[-1])
        if up is None or up not in pane:
            break
        if _is_agent(up):
            if not _is_shell(path[-1]):
                return None
            break
        path.append(up)
    return path[-2] if len(path) > 1 and _is_shell(path[-1]) else path[-1]


def _pane_session(pid: int, pids: Sequence[int]) -> str | None:
    """The agent's session, from a process of the pane that carries it (its tool commands do), else
    the terminal's of `pid`."""
    return next((s for p in [pid, *pids] if (s := (procs.environ(p) or {}).get("DIBS_SESSION")
                 or (procs.environ(p) or {}).get("CLAUDE_CODE_SESSION_ID"))), None) or _session_of(pid, {})  # fmt: skip


def pane_writes(
    cgroup_path: str, before: dict[int, int] | None, folders: Sequence[str] = ()
) -> tuple[dict[int, int], int, dict[str, int]]:
    """What a terminal's programs wrote to disk since the last look (#417): each process's count now, to
    give the next look as `before`; the bytes written (0 at the first look); and how much of them each
    program the agent ran wrote itself. The terminal's total is compared, since a process that ended
    hands its count to the one that waited for it. Programs in an allowed folder are left out."""
    pids = procs.cgroup_procs(cgroup_path)
    counts = {pid: n for pid in pids if (n := procs.written_by(pid)) is not None}
    if before is None:
        return counts, 0, {}
    wrote = max(0, sum(counts.values()) - sum(before.values()))
    pane, programs = set(pids), {}
    for pid, count in counts.items():
        more = count - before.get(pid, 0)
        if more <= 0:
            continue
        if in_allowed_folder(pid, folders):
            wrote = max(0, wrote - more)
            continue
        # A shell's count is mostly what the programs it waited for wrote, not its own.
        if _is_agent(pid) or _is_shell(pid):
            continue
        program = _program_of(pid, pane)
        if program is None:
            continue
        argv = procs.cmdline(program) or [procs.exe_name(program) or ""]
        script = script_of(argv)
        name = os.path.basename(script) if script and not script.startswith("-m ") else script or os.path.basename(argv[0])
        programs[name] = programs.get(name, 0) + more
    return counts, wrote, programs


def disk_notice(cgroup_path: str, program: str | None, wrote: int, lately: str, free: int) -> dict | None:
    """What to tell the agent whose terminal's programs wrote much of what filled a low disk (#417).
    Nothing is stopped. None when the terminal is gone."""
    pids = procs.cgroup_procs(cgroup_path)
    if not pids:
        return None
    named = f" ({program})" if program else ""
    message = (f"a program in your terminal{named} wrote {format_size(wrote)} {lately}, and the disk "
               f"has {format_size(free)} free. Every session shares this disk, and agent CLIs crash when it fills: "
               "move off or delete what you don't need.")  # fmt: skip
    return {"session": _pane_session(pids[0], pids), "message": message}


def heavy_notice(
    cgroup_path: str, cores: float, seconds: float, *, least: float = 0.0, recent: float = math.inf,
    folders: Sequence[str] = (),
) -> dict | None:
    """What to tell the agent whose terminal (a pane's cgroup) kept `cores` busy outside dibs (`recent`
    over its last interval): about the program it ran whose processes together keep the most cores
    busy, if that's at least `least`. Nothing is stopped, and nothing is written into the program's
    output, which may be data. Programs in an allowed folder are passed over (#390). None when there's no
    such program."""
    pids = procs.cgroup_procs(cgroup_path)
    pane, programs, passed = set(pids), {}, False
    for pid in pids:
        rate = None if _is_agent(pid) else procs.cpu_rate(pid)
        if rate is not None and in_allowed_folder(pid, folders):
            rate, passed = None, passed or rate > 0
        program = None if rate is None else _program_of(pid, pane)
        if program is not None:
            programs[program] = programs.get(program, 0.0) + rate
    if not programs:
        return None
    pid = max(programs, key=programs.__getitem__)
    if programs[pid] < least:  # many small programs, none heavy itself: none to name (#219)
        return None
    argv = procs.cmdline(pid) or [name for name in [procs.exe_name(pid)] if name]
    session = _pane_session(pid, pids)
    # The program's own cores and time: the terminal's two-minute average also counts the time before it
    # started, and gave a program told under a minute in half the cores it used (#217). Never more than
    # the whole terminal kept busy (#219).
    # With an allowed folder's programs passed over, the terminal's cores aren't all this program's.
    cores = programs[pid] if passed else min(max(cores, programs[pid]), max(cores, recent))
    started = procs.start_time(pid)
    seconds = seconds if started is None else max(0.0, min(seconds, time.time() - started))
    message = heavy_message(pid, argv, max(1, round(cores)), seconds)
    return {"pid": pid, "command": argv, "cores": cores, "session": session, "message": message}


def enforce(verdicts: Sequence[Verdict], folders: Sequence[str] = ()) -> list[dict]:
    """Stop every process judged "stop" (and what it started, but for what works in an allowed folder), each
    once; returns one event per stop."""
    events, done = [], set()
    for v in verdicts:
        if v.kind != "stop" or v.pid in done:
            continue
        done.add(v.pid)
        if not procs.alive(v.pid):
            continue  # it exited before the guard got to it: nothing was stopped
        argv = procs.cmdline(v.pid) or [name for name in [procs.exe_name(v.pid)] if name]
        env = procs.environ(v.pid) or {}
        message = stop_message(v.pid, argv, v.gpu_index, v.used, procs.rss(v.pid))
        session = _session_of(v.pid, env)
        procs.stop_with_message([v.pid], message, keep=lambda child: _working_in(child, folders))
        events.append(
            {"pid": v.pid, "command": argv, "gpu": v.gpu_index, "used": v.used, "session": session, "message": message}
        )
    return events
