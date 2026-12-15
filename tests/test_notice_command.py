"""What a notice quotes of the program it's about (#375)."""

import shlex

from dibs import guard


def wrapped(command: str, shell: str = "/usr/bin/zsh") -> list[str]:
    """How Claude Code's Bash tool runs every command: a shell's -c script that sets the shell up, evals
    the command, then saves the folder it left the shell in. Made up here, in the real one's shape."""
    setup = (
        "source /home/u/.claude/shell-snapshots/snapshot-zsh-1-ab12.sh 2>/dev/null || true && "
        "\\builtin setopt NO_EXTENDED_GLOB NO_BARE_GLOB_QUAL 2>/dev/null || true && "
        "{ \\builtin unalias -- 'which'; \\builtin unset -f -- 'which'; } >/dev/null 2>&1 || true && "
        "{ 'eval' 'case \":${LD_LIBRARY_PATH:-/}:\" in *::*) LD_LIBRARY_PATH=;; esac' 2>/dev/null || true; } && "
    )
    return [shell, "-c", f"{setup}eval {shlex.quote(command)} < /dev/null && pwd -P >| /tmp/claude-ab12-cwd"]


def suggested(message: str) -> str:
    return next(line for line in message.splitlines() if "dibs run" in line)


def test_a_notice_names_the_command_inside_the_agent_clis_wrapper():
    # #375: a heavy-work notice quoted the whole wrapper, 7,140 characters with the agent's command only
    # at its end, and twice: a subshell the command forked keeps the wrapper's command line.
    command = "for r in a b; do git grep -l \"$K\" $r; done | wc -l > 'hits it found.txt'"
    message = guard.heavy_message(4242, wrapped(command), 6, 120)
    assert message.startswith(f"dibs: `{command}` (pid 4242) has kept about 6 cores busy")
    assert "snapshot" not in message and "setopt" not in message and "pwd -P" not in message
    assert len(message) < 1000


def test_the_suggested_dibs_run_queues_the_agents_command_not_the_wrapper():
    # #375: the suggested `dibs run ... -- <command>` would have queued the wrapper, cwd file and all.
    compound = "cd run && python train.py | tee log.txt"
    assert suggested(guard.heavy_message(4242, wrapped(compound), 6, 120)).endswith(
        "-- zsh -c " + shlex.quote(compound)
    )
    one = "python train.py --name 'big one' --out $OUT"  # the agent's shell expands $OUT, as it did
    assert suggested(guard.heavy_message(4242, wrapped(one), 6, 120)).endswith(f"-- {one}")
    assert suggested(guard.heavy_message(4242, wrapped("make -j8", shell="/bin/bash"), 6, 120)).endswith("-- make -j8")


def test_the_stop_messages_name_the_agents_command_too():
    command = "python render.py --frames 900"
    for message in (
        guard.stop_message(4242, wrapped(command), 0, 2 << 30, 1 << 30),
        guard.ram_stop_message(4242, wrapped(command), 9 << 30, 1 << 30, 32 << 30),
    ):
        assert message.startswith(f"dibs: stopped `{command}` (pid 4242)")
        assert suggested(message).endswith(f"-- {command}")
        assert "snapshot" not in message


def test_a_notice_quotes_a_long_command_only_in_part():
    argv = ["python", "sweep.py", *(f"--point={i}" for i in range(2000))]
    message = guard.heavy_message(4242, argv, 6, 120)
    assert message.startswith("dibs: `python sweep.py --point=0 --point=1")
    assert len(message) < 1200
    assert suggested(message).endswith("-- COMMAND")  # cut short, it couldn't be queued as written


def test_other_programs_are_named_as_before():
    assert guard.heavy_message(4242, ["python", "train.py", "--lr", "3e-4"], 6, 120).startswith(
        "dibs: `python train.py --lr 3e-4` (pid 4242)"
    )
    # A shell script that isn't the agent CLI's wrapper is quoted whole, as it can be queued as it is.
    script = ["bash", "-c", "cd w && make -j8"]
    message = guard.heavy_message(4242, script, 6, 120)
    assert message.startswith("dibs: `bash -c 'cd w && make -j8'` (pid 4242)")
    assert suggested(message).endswith("-- bash -c 'cd w && make -j8'")
    assert guard.agent_command(script) is None
    assert guard.agent_command(["zsh", "-c", "eval 'make' < /dev/null && pwd -P"]) is None  # no folder saved
    assert guard.agent_command(["zsh", "-c", "eval 'unclosed < /dev/null && pwd -P >| /tmp/c"]) is None
