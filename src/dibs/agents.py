"""dibs setup: tell every installed agent CLI about dibs, and keep the daemon (and guard) running.

Each agent's global instructions file gets a short marked block. What setup changed is recorded,
so `dibs setup --undo` restores untouched files byte for byte and only removes the block from
files edited since.
"""

import json
import os
import pwd
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from dibs import launcher
from dibs.instructions import BEGIN, BLOCK, END, SKILL, TMP_IN_RAM

# (name, config folder under $HOME, instructions file in it, binary). Locations checked against
# the installed CLIs on 2026-11-14.
AGENTS = [
    ("Claude Code", ".claude", "CLAUDE.md", "claude"),
    ("Codex", ".codex", "AGENTS.md", "codex"),
    ("opencode", ".config/opencode", "AGENTS.md", "opencode"),
    ("pi", ".pi/agent", "AGENTS.md", "pi"),
    ("Gemini CLI", ".gemini", "GEMINI.md", "gemini"),
]


@dataclass(frozen=True)
class Target:
    agent: str
    path: Path
    detected: bool


def targets(home: Path, path_env: str) -> list[Target]:
    found = []
    for name, folder, filename, binary in AGENTS:
        detected = (home / folder).exists() or shutil.which(binary, path=path_env or os.defpath) is not None
        found.append(Target(name, home / folder / filename, detected))
    return found


def _home_path(home: Path, name: str) -> Path:
    """A path from the config: "~/x" and relative paths are under home."""
    if name == "~" or name.startswith("~/"):
        return home / name[2:]
    return home / name if not os.path.isabs(name) else Path(name)


def session_names(home: Path) -> dict[str, str]:
    """Each agent session's own name, where its CLI records one, for dibs top's panels (#167): Claude
    Code keeps a file per running session in ~/.claude/sessions, with the session id dibs stores with
    each job and the name the user knows the session by. Files that can't be read, or that don't hold
    a session id and a name, are skipped; a session named in two files takes the newer one's name."""
    found: dict[str, tuple[float, str]] = {}
    for path in (home / ".claude" / "sessions").glob("*.json"):
        try:
            data, when = json.loads(path.read_text()), path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        session, name = data.get("sessionId"), data.get("name")
        if isinstance(session, str) and isinstance(name, str) and name.strip():
            if session not in found or when > found[session][0]:
                found[session] = (when, name.strip())
    return {session: name for session, (_, name) in found.items()}


def tmp_in_ram(mounts: Path = Path("/proc/self/mounts")) -> bool:
    """Whether /tmp is a tmpfs, kept in RAM: the last mount on /tmp in the mount table decides, since
    a later mount hides an earlier one. False where there is no mount table to read, as on macOS."""
    try:
        lines = mounts.read_text().splitlines()
    except OSError:
        return False
    fstype = None
    for line in lines:
        fields = line.split()
        if len(fields) >= 3 and fields[1] == "/tmp":
            fstype = fields[2]
    return fstype == "tmpfs"


def _block() -> str:
    """The block for this machine: the dibs instructions, and where /tmp is a tmpfs, one plain line
    saying so (#165)."""
    return BLOCK + (f"\n\n{TMP_IN_RAM}" if tmp_in_ram() else "")


def put_block(text: str, block: str) -> str:
    """Put the dibs block in text: replacing an earlier one in place, else appending it."""
    wrapped = f"{BEGIN}\n{block.rstrip()}\n{END}\n"
    start = text.find(BEGIN)
    if start != -1 and text.find(END, start) != -1:
        end = text.find(END, start) + len(END)
        if text[end : end + 1] == "\n":
            end += 1
        return text[:start] + wrapped + text[end:]
    if not text:
        return wrapped
    return text + ("\n" if text.endswith("\n") else "\n\n") + wrapped


def remove_block(text: str) -> str:
    """Take the dibs block out again, with the blank line put_block added before it."""
    start = text.find(BEGIN)
    if start == -1 or text.find(END, start) == -1:
        return text
    end = text.find(END, start) + len(END)
    if text[end : end + 1] == "\n":
        end += 1
    before, after = text[:start], text[end:]
    if before.endswith("\n\n"):  # the blank line put_block added before the block, text after it or not
        before = before[:-1]
    return before + after


def service_unit(dibs_exe: str) -> str:
    return (
        "[Unit]\n"
        "Description=dibs job scheduler\n"
        "\n"
        "[Service]\n"
        f"ExecStart={dibs_exe} daemon run\n"
        "Restart=always\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


# Terminals that run each pane or tab in a systemd scope of its own: tmux, and VTE (GNOME Terminal and
# other GTK terminals). systemd's default OOMPolicy=stop stops a whole scope when the kernel's OOM killer
# kills one process in it, which takes down the agent working in that pane along with its program (#134).
PANE_SCOPES = ("tmux-spawn-", "vte-spawn-")
KEEP_PANE = (
    "# Written by dibs setup: when the kernel's OOM killer kills a program in a terminal pane, keep the\n"
    "# pane running, and the agent working in it. `dibs setup --undo` removes this file.\n"
    "[Scope]\n"
    "OOMPolicy=continue\n"
)


HOOK_MARK = ": dibs-hook; "  # starts every dibs hook line, whatever dibs it runs: setup replaces it, undo removes it


def hook_command(mail_dir: Path, dibs_exe: str) -> str:
    """The shell line Claude Code runs after each tool call (#333). With no flag for the session, as on nearly
    every call, it ends at once with status 0. With one, it skips a subagent's call before starting Python,
    since a subagent's context ends with it, and otherwise hands the call's details to `dibs hook`. dibs_exe is
    the dibs executable, or the command that runs it ("<python> -m dibs" when dibs isn't on PATH)."""
    run = " ".join(shlex.quote(w) for w in ([dibs_exe] if os.path.exists(dibs_exe) else shlex.split(dibs_exe)))
    return (f'{HOOK_MARK}f={shlex.quote(str(mail_dir))}/"$CLAUDE_CODE_SESSION_ID"; '
            'if [ -n "$CLAUDE_CODE_SESSION_ID" ] && [ -e "$f" ]; then i=$(cat); '
            f"case \"$i\" in *'\"agent_id\"'*) ;; *) printf '%s' \"$i\" | {run} hook;; esac; fi")  # fmt: skip


def _dibs_hook(hook) -> bool:
    return isinstance(hook, dict) and str(hook.get("command") or "").startswith(HOOK_MARK)


def _without_dibs_hooks(entries: list) -> list:
    """PostToolUse entries without dibs's hooks, any version of them, dropping an entry left with none."""
    kept = []
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("hooks"), list):
            entry = {**entry, "hooks": [h for h in entry["hooks"] if not _dibs_hook(h)]}
            if not entry["hooks"]:
                continue
        kept.append(entry)
    return kept


def put_hook(text: str, command: str) -> str | None:
    """Claude Code settings with dibs's PostToolUse hook added, after the user's own; the text as it was when the
    hook is there; None when it isn't a JSON object, which setup leaves alone."""
    try:
        settings = json.loads(text or "{}")
    except ValueError:
        return None
    hooks = settings.get("hooks", {}) if isinstance(settings, dict) else None
    entries = hooks.get("PostToolUse", []) if isinstance(hooks, dict) else None
    if not isinstance(entries, list):
        return None
    ours = [h for e in entries if isinstance(e, dict) for h in e.get("hooks") or [] if _dibs_hook(h)]
    if [h.get("command") for h in ours] == [command]:
        return text
    entries = _without_dibs_hooks(entries)  # an earlier setup's, with another dibs (#333)
    entries.append({"matcher": "*", "hooks": [{"type": "command", "command": command, "timeout": 5}]})
    hooks["PostToolUse"] = entries
    settings["hooks"] = hooks
    return json.dumps(settings, indent=2) + "\n"


def remove_hook(text: str) -> str:
    """Claude Code settings without dibs's hooks, any version of them, keeping everything else, and dropping a
    PostToolUse or hooks left empty; the text as it was if it isn't JSON."""
    try:
        settings = json.loads(text)
    except ValueError:
        return text
    hooks = settings.get("hooks") if isinstance(settings, dict) else None
    if not isinstance(hooks, dict) or not isinstance(hooks.get("PostToolUse"), list):
        return text
    kept = _without_dibs_hooks(hooks["PostToolUse"])
    if kept:
        hooks["PostToolUse"] = kept
    else:
        del hooks["PostToolUse"]
    if not hooks:
        del settings["hooks"]
    return json.dumps(settings, indent=2) + "\n"


def _pane_dropins(home: Path) -> list[Path]:
    return [home / ".config" / "systemd" / "user" / f"{prefix}.scope.d" / "50-dibs.conf" for prefix in PANE_SCOPES]


def _record_path(home: Path) -> Path:
    return home / ".config" / "dibs" / "setup.json"


def _load_record(home: Path) -> dict:
    try:
        return json.loads(_record_path(home).read_text())
    except (OSError, ValueError):
        return {"created": [], "dirs": [], "modified": {}, "written": {}, "service": False, "linger_enabled": False}


def _save_record(home: Path, record: dict) -> None:
    path = _record_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def _write(path: Path, text: str, record: dict, strip: Callable[[str], str] = remove_block) -> None:
    """Write a file setup changes, keeping in the record what undo needs. strip takes dibs's part out of a
    version the user edited since: the instructions block, or the hook in Claude Code's settings (#333)."""
    missing = [p for p in [path.parent, *path.parent.parents] if not p.exists()]
    for folder in reversed(missing):
        folder.mkdir()
        record["dirs"].append(str(folder))
    key = str(path)
    if path.exists():
        current = path.read_text()
        edited = key in record["written"] and current != record["written"][key]
        if edited and key in record["created"]:
            # The user has made this file theirs: from now on undo keeps it, minus the dibs block.
            record["created"].remove(key)
            record["modified"][key] = strip(current)
        elif edited and key in record["modified"]:
            record["modified"][key] = strip(current)
        elif key not in record["modified"] and key not in record["created"]:
            record["modified"][key] = current
    elif key not in record["created"]:
        record["created"].append(key)
    path.write_text(text)
    record["written"][key] = text


def _run(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:  # no systemctl or loginctl here (a container): the same as failing
        return subprocess.CompletedProcess(command, 127, "", f"{command[0]}: not found")


def _install_service(home: Path, dibs_exe: str, record: dict, lines: list[str]) -> None:
    if not launcher.systemd_available():
        lines.append(
            "No systemd user session here, so dibs can't start itself at login: "
            "run `dibs daemon start` from your shell's startup file instead."
        )
        return
    from dibs.client import stop_daemon
    from dibs.paths import get_paths

    stop_daemon(get_paths())  # a daemon started on demand hands over to the service; jobs keep running
    _write(home / ".config" / "systemd" / "user" / "dibs.service", service_unit(dibs_exe), record)
    for dropin in _pane_dropins(home):
        _write(dropin, KEEP_PANE, record)
    _run("systemctl", "--user", "daemon-reload")  # running panes take the drop-ins too
    lines.append(
        "Terminal panes: tmux and GNOME Terminal panes now keep running when the kernel kills a program "
        "in them for lack of memory, so an agent outlives its program (systemd OOMPolicy=continue)."
    )
    enabled = _run("systemctl", "--user", "enable", "--now", "dibs.service")
    if enabled.returncode != 0:
        lines.append(f"Couldn't start the dibs service: {enabled.stderr.strip()}")
        return
    record["service"] = True
    lines.append("Service: dibs now starts at login and restarts if it fails (systemd user unit dibs.service).")
    user = pwd.getpwuid(os.getuid()).pw_name
    linger = _run("loginctl", "show-user", user, "--property=Linger").stdout.strip()
    if linger == "Linger=no" and _run("loginctl", "enable-linger", user).returncode == 0:
        record["linger_enabled"] = True
        lines.append("Lingering: on, so dibs keeps running for agents in tmux after you log out.")


def setup(
    home: Path, *, path_env: str, dry_run: bool, service: bool, dibs_exe: str, agent_files: Sequence[str] = (),
    mail_dir: Path | None = None,
) -> list[str]:
    """agent_files: more instructions files to write into, from the agent_files config setting
    ("~/" is the home folder), for agent CLIs dibs doesn't know. mail_dir: where the daemon flags sessions
    with messages, for Claude Code's hook (#333); none, no hook."""
    record = _load_record(home)
    lines = []
    found = [t for t in targets(home, path_env) if t.detected]
    found += [Target("agent_files", _home_path(home, f), True) for f in agent_files]
    if not found:
        lines.append("No agent CLIs found (Claude Code, Codex, opencode, pi, Gemini CLI).")
    block = _block()
    for target in found:
        old = target.path.read_text() if target.path.exists() else ""
        new = put_block(old, block)
        if new == old:
            lines.append(f"{target.agent}: {target.path} already has the dibs instructions.")
            continue
        verb, done = ("update", "updated") if BEGIN in old else ("add", "added")
        lines.append(f"{target.agent}: {'would ' + verb if dry_run else done} the dibs instructions in {target.path}")
        if not dry_run:
            _write(target.path, new, record)
    if any(t.agent == "Claude Code" for t in found):
        skill = home / ".claude" / "skills" / "dibs" / "SKILL.md"
        if not skill.exists() or skill.read_text() != SKILL:
            lines.append(f"Claude Code: {'would write' if dry_run else 'wrote'} the dibs skill to {skill}")
            if not dry_run:
                _write(skill, SKILL, record)
        if mail_dir is not None:
            _put_claude_hook(home, hook_command(mail_dir, dibs_exe), record, lines, dry_run)
    if dry_run:
        if service:
            lines.append(
                "Would install and start a systemd user service so dibs (and its guard) always runs, and keep "
                "terminal panes running when the kernel kills a program in them for lack of memory."
            )
        return lines
    _save_record(home, record)  # before the service part, which can fail: undo must still work
    if service:
        try:
            _install_service(home, dibs_exe, record, lines)
        finally:
            _save_record(home, record)
    return lines


def _put_claude_hook(home: Path, command: str, record: dict, lines: list[str], dry_run: bool) -> None:
    """Claude Code's hook that hands each session its dibs messages after its tool calls (#333)."""
    settings = home / ".claude" / "settings.json"
    old = settings.read_text() if settings.exists() else ""
    new = put_hook(old, command)
    if new is None:
        lines.append(f"Claude Code: left {settings} alone: it isn't valid JSON, so dibs couldn't add its hook.")
        return
    if new == old:
        lines.append(f"Claude Code: {settings} already has the dibs hook.")
        return
    lines.append(f"Claude Code: {'would add' if dry_run else 'added'} a hook to {settings} that hands each session "
                 "its dibs messages after its tool calls.")  # fmt: skip
    if not dry_run:
        record.setdefault("json", [])
        if str(settings) not in record["json"]:
            record["json"].append(str(settings))
        _write(settings, new, record, strip=remove_hook)


def _strip_for(key: str, record: dict) -> Callable[[str], str]:
    """What takes dibs's part out of a file the user edited since setup: the hook in Claude Code's settings
    (#333), the instructions block anywhere else."""
    return remove_hook if key in record.get("json", []) else remove_block


def undo(home: Path, *, service: bool) -> list[str]:
    """Take back what setup did. With service=False (--no-service), the systemd service, lingering
    and the record of them stay, so a later full undo can still remove them."""
    record = _load_record(home)
    lines = []
    if service and record.get("service"):
        _run("systemctl", "--user", "disable", "--now", "dibs.service")
        lines.append("Service: stopped and disabled dibs.service.")
    if service and record.get("linger_enabled"):
        user = pwd.getpwuid(os.getuid()).pw_name
        _run("loginctl", "disable-linger", user)
        lines.append("Lingering: turned back off.")
    systemd_files = [home / ".config" / "systemd" / "user" / "dibs.service", *_pane_dropins(home)]
    keep = set() if service else {str(path) for path in systemd_files}
    for key, original in record.get("modified", {}).items():
        path = Path(key)
        if key in keep or not path.exists():
            continue
        current = path.read_text()
        path.write_text(original if current == record["written"].get(key) else _strip_for(key, record)(current))
        lines.append(f"Restored {path}")
    for key in record.get("created", []):
        path = Path(key)
        if key in keep or not path.exists():
            continue
        current = path.read_text()
        if current == record["written"].get(key):
            path.unlink()
            lines.append(f"Removed {path}")
        else:
            path.write_text(_strip_for(key, record)(current))
            lines.append(f"Removed what dibs added to {path}, keeping your later edits")
    kept_dirs = [d for d in record.get("dirs", []) if any(k.startswith(d + os.sep) for k in keep)]
    for key in reversed(record.get("dirs", [])):
        if key in kept_dirs:
            continue
        try:
            Path(key).rmdir()
        except OSError:
            pass  # not empty: something else lives there now
    if service:
        _run("systemctl", "--user", "daemon-reload")
    remaining = {
        "created": [k for k in record.get("created", []) if k in keep],
        "dirs": kept_dirs,
        "modified": {k: v for k, v in record.get("modified", {}).items() if k in keep},
        "written": {k: v for k, v in record.get("written", {}).items() if k in keep},
        "service": not service and record.get("service", False),
        "linger_enabled": not service and record.get("linger_enabled", False),
    }
    if remaining["created"] or remaining["modified"] or remaining["service"] or remaining["linger_enabled"]:
        _save_record(home, remaining)
    else:
        _record_path(home).unlink(missing_ok=True)
    if not lines:
        lines.append("Nothing to undo.")
    return lines
