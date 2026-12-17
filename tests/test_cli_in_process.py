"""A test that runs the CLI in-process leaves the signal handlers as it found them (#408)."""

import signal

import pytest

from dibs import cli

SET_BY_CLI = (signal.SIGPIPE, signal.SIGTERM, signal.SIGHUP)
AT_START = {sig: signal.getsignal(sig) for sig in SET_BY_CLI}  # read when collected, before any test runs


def test_the_cli_run_in_process_sets_its_signal_handlers(monkeypatch, tmp_path):
    monkeypatch.setenv("DIBS_HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert signal.getsignal(signal.SIGPIPE) == signal.SIG_DFL  # what the next test needs undone


def test_the_next_test_finds_the_handlers_the_run_started_with():
    # Runs after the test above. With SIGPIPE left at its default, a later test's write to a hook that had already
    # exited killed the whole run (#408).
    assert {sig: signal.getsignal(sig) for sig in SET_BY_CLI} == AT_START
