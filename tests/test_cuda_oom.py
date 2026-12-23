"""A job that crashes on CUDA's out-of-memory error is handled like a GPU memory stop (#382): the card
filled, or the job grew past its ask between two of dibs's samples, before dibs could stop it."""

import sys
from pathlib import Path

import pytest

from conftest import FakeBackend, run_until

from dibs import launcher, procs
from dibs.gpu import GpuProcess
from dibs.model import State
from dibs.units import GiB
from test_daemon import finished, job, submit

PY = sys.executable

TORCH = (
    "Traceback (most recent call last):\n"
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 7.62 GiB "
    "of which 20.00 MiB is free. Including non-PyTorch memory, this process has {held} memory in use. Of the "
    "allocated memory 2.49 GiB is allocated by PyTorch.\n"
)
OLD_TORCH = (
    "RuntimeError: CUDA out of memory. Tried to allocate 20.00 MiB (GPU 0; 7.62 GiB total capacity; 2.48 GiB already "
    "allocated; 20.00 MiB free; 2.60 GiB reserved in total by PyTorch)\n"
)
EARLY = ", in its first minute, so it was likely still growing"


def crash(tmp_path, text, code=1, once=False):
    """A command that prints text and exits with code; once: it succeeds when run again."""
    (tmp_path / "error.txt").write_text(text)
    again = "if os.path.exists('ran'): sys.exit(0)\nopen('ran', 'w').close()\n" if once else ""
    return [PY, "-c", f"import os, sys\n{again}print(open('error.txt').read())\nsys.exit({code})"]


def ran_to_the_end(daemon, tmp_path, text, *, vram, code=1, **extra):
    job_id = submit(daemon, tmp_path, crash(tmp_path, text, code), vram=vram, **extra)
    run_until(daemon, lambda: finished(daemon, job_id))
    return job(daemon, job_id)


def test_a_retry_job_that_held_more_than_it_asked_is_run_again_with_more(daemon, tmp_path):
    # Job 12754: it exited 1 after 25 s holding 2.69 GiB of a 1G ask, and dibs recorded a plain failure.
    argv = crash(tmp_path, TORCH.format(held="2.69 GiB"), once=True)
    job_id = submit(daemon, tmp_path, argv, vram=GiB, retry=True)
    tag = job(daemon, job_id).tag
    run_until(daemon, lambda: finished(daemon, job_id))
    j = job(daemon, job_id)
    assert (j.state, j.request.vram, j.tag) == (State.DONE, 4 * GiB, tag)
    assert [a["reason"] for a in j.attempts] == [
        f"ran out of GPU memory: it held 2.7G, reserved 1G{EARLY}; retrying with --vram 4G"
    ]
    assert round(j.attempts[0]["peak_vram"] / GiB, 2) == 2.69  # what the error said, for later sizing


def test_without_retry_the_reason_says_what_to_resubmit_with(daemon, tmp_path):
    j = ran_to_the_end(daemon, tmp_path, TORCH.format(held="2.69 GiB"), vram=GiB)
    assert (j.state, j.exit_code, j.attempts) == (State.FAILED, 1, [])
    assert j.reason == f"ran out of GPU memory: it held 2.7G, reserved 1G{EARLY}; resubmit with --vram 4G"


@pytest.mark.parametrize(
    "held,vram,flag,said",
    [
        ("3.09 GiB", 4 * GiB, "4G", "It held 3.1G of the 4G it reserved"),  # inside its ask
        ("7.20 GiB", 8 * GiB, "all", "It held 7.2G of the 8G it reserved"),  # the whole card: no larger ask
        ("512.00 MiB", GiB, "1G", "It held 512M of the 1G it reserved"),
    ],
)
def test_a_full_card_keeps_the_ask(daemon, tmp_path, held, vram, flag, said):
    j = ran_to_the_end(daemon, tmp_path, TORCH.format(held=held), vram=vram)
    assert j.reason == f"ran out of GPU memory: the card was full. {said}; resubmit with the same --vram {flag}"


def test_a_retry_job_on_a_full_card_runs_again_keeping_its_ask_within_the_limit(daemon, tmp_path):
    j = ran_to_the_end(daemon, tmp_path, TORCH.format(held="3.09 GiB"), vram=4 * GiB, retry=True)
    why = "ran out of GPU memory: the card was full. It held 3.1G of the 4G it reserved"
    assert [a["reason"] for a in j.attempts] == [f"{why}; retrying"] * 2
    assert (j.state, j.request.vram, j.reason) == (State.FAILED, 4 * GiB, f"{why}; resubmit with the same --vram 4G")


def test_older_pytorch_says_what_was_allocated(daemon, tmp_path):
    j = ran_to_the_end(daemon, tmp_path, OLD_TORCH, vram=int(3.8 * GiB))
    assert "It held 2.5G of the 3.8G it reserved" in j.reason


@pytest.mark.parametrize(
    "error",
    [
        "cupy.cuda.memory.OutOfMemoryError: Out of memory allocating 1,000 bytes (allocated so far: 5 bytes).",
        "cupy_backends.cuda.api.runtime.CUDARuntimeError: cudaErrorMemoryAllocation: out of memory",
        "cupy_backends.cuda.api.driver.CUDADriverError: CUDA_ERROR_OUT_OF_MEMORY: out of memory",
        "jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 8 bytes.",
        "W tensorflow: OOM when allocating tensor with shape[10,10] and type float",
        "torch.cuda.OutOfMemoryError: Allocation on device",
        "RuntimeError: CUDA error: out of memory",
    ],
)
def test_other_frameworks_errors_are_known_and_dibs_peak_says_what_it_held(daemon, tmp_path, error):
    argv = [PY, "-c", f"import sys, time\ntime.sleep(0.5)\nprint({error!r})\nsys.exit(1)"]
    job_id = submit(daemon, tmp_path, argv, vram=4 * GiB)
    j = job(daemon, job_id)
    j.peak_vram = 3 * GiB  # as dibs's samples saw it
    daemon.store.update_job(j)
    run_until(daemon, lambda: finished(daemon, job_id))
    assert job(daemon, job_id).reason == (
        "ran out of GPU memory: the card was full. It held 3G of the 4G it reserved; resubmit with the same --vram 4G"
    )


def test_an_error_without_a_figure_and_a_job_dibs_never_saw_on_the_gpu(daemon, tmp_path):
    j = ran_to_the_end(daemon, tmp_path, "CUDA_ERROR_OUT_OF_MEMORY", vram=4 * GiB)
    assert j.reason == "ran out of GPU memory; dibs didn't see how much it held; resubmit with the same --vram 4G"


@pytest.mark.parametrize(
    "text,vram,code",
    [
        ("ValueError: bad shape", GiB, 1),
        ("Out of memory: Killed process 123 (python) total-vm:1kB", GiB, 1),  # the kernel's, about RAM
        ("    except torch.cuda.OutOfMemoryError:\nValueError: bad shape", GiB, 1),  # source in a traceback
        (TORCH.format(held="2.69 GiB"), GiB, 0),  # it caught the error and finished
        (TORCH.format(held="2.69 GiB"), None, 1),  # it asked for no GPU: no ask to size
    ],
)
def test_other_failures_stay_as_they_were(daemon, tmp_path, text, vram, code):
    j = ran_to_the_end(daemon, tmp_path, text, vram=vram, code=code, retry=True)
    assert (j.state, j.reason, j.attempts) == (State.DONE if code == 0 else State.FAILED, None, [])


def test_only_the_end_of_this_runs_output_is_read(daemon, tmp_path):
    # An -o file is appended to, so it can hold an earlier run's error.
    (tmp_path / "log.txt").write_text(TORCH.format(held="2.69 GiB"))
    j = ran_to_the_end(daemon, tmp_path, "ValueError: bad shape", vram=GiB, output="log.txt")
    assert j.reason is None
    j = ran_to_the_end(daemon, tmp_path, TORCH.format(held="2.69 GiB") + "x\n" * 40000, vram=GiB)
    assert j.reason is None  # more than 64K of output followed it: the job carried on


def test_a_job_dibs_stopped_keeps_dibs_reason(world_job):
    daemon, job_id = world_job
    run_until(daemon, lambda: finished(daemon, job_id))
    assert job(daemon, job_id).reason.startswith("stopped: used 7G VRAM on GPU 0, reserved 6G")


@pytest.fixture
def world_job(make_daemon, tmp_path, monkeypatch):
    """A job dibs stops for its GPU memory, whose output also ends in CUDA's error."""
    backend = FakeBackend()
    daemon = make_daemon(backend=backend)
    submit(daemon, tmp_path, ["sleep", "30"], vram=2 * GiB)  # holds the rest of the card (#88)
    argv = [PY, "-c", "import time; print('CUDA out of memory', flush=True); time.sleep(30)"]
    job_id = submit(daemon, tmp_path, argv, vram=6 * GiB)
    out = Path(job(daemon, job_id).output)
    pid = run_until(daemon, lambda: out.exists() and "CUDA" in out.read_text() and next(
        (p for p in launcher.job_pids(job(daemon, job_id)) if (procs.cmdline(p) or [""])[0] == PY), None))  # fmt: skip
    backend.procs = [GpuProcess(pid, 0, 7 * GiB)]
    return daemon, job_id


def test_a_job_with_several_processes_counts_what_dibs_saw_them_hold_together(daemon, tmp_path):
    # PyTorch's figure is for the one process that failed.
    argv = [PY, "-c", f"import sys, time\ntime.sleep(0.5)\nprint({TORCH.format(held='2.00 GiB')!r})\nsys.exit(1)"]
    job_id = submit(daemon, tmp_path, argv, vram=4 * GiB)
    j = job(daemon, job_id)
    j.peak_vram = 5 * GiB  # as dibs's samples saw it
    daemon.store.update_job(j)
    run_until(daemon, lambda: finished(daemon, job_id))
    assert job(daemon, job_id).reason == f"ran out of GPU memory: it held 5G, reserved 4G{EARLY}; resubmit with --vram 6.5G"
