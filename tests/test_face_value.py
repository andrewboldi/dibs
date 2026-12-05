"""dibs plans RAM by what jobs ask for, not by what they use (#339). The user decided on 12-03: "we shouldn't
assume RAM usage beyond what's requested": agents set their requests, and dibs tells them when they ask for
too much (#336). A job may still grow past its request into RAM nobody reserved (#155)."""

from test_daemon import _borrowing, _growing, job

from dibs.machine import Config
from dibs.model import State
from dibs.units import GiB


def test_by_default_no_job_starts_in_ram_a_running_job_reserved_but_isnt_using(make_daemon, tmp_path, monkeypatch):
    # Job a reserved 12G of 16G and has used 2G for over ten minutes: job b's 8G waits for a's reservation.
    d, a, b, go = _borrowing(make_daemon, tmp_path, monkeypatch, ran=700, config=Config())
    assert job(d, b).state == State.QUEUED and not job(d, b).borrowed_ram
    go.touch()


def test_by_default_a_job_still_grows_past_its_request_into_ram_nobody_reserved(make_daemon, tmp_path, monkeypatch):
    # Its work isn't killed for nothing while the machine has RAM nobody reserved (#155).
    d, a, hold, limits, go = _growing(make_daemon, tmp_path, monkeypatch)
    assert not d.config.borrow_ram
    hold(int(7.2 * GiB))  # within half a step of its 8G
    assert limits == [(a, 10 * GiB)]
    go.touch()


def test_borrow_ram_true_lets_a_job_start_in_ram_reserved_but_unused_as_before(make_daemon, tmp_path, monkeypatch):
    d, a, b, go = _borrowing(make_daemon, tmp_path, monkeypatch, ran=700, config=Config(borrow_ram=True))
    assert job(d, b).state == State.RUNNING and job(d, b).borrowed_ram
    go.touch()
