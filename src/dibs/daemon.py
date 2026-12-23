"""The scheduler: the one process that owns the queue, starts jobs and watches them.

Everything it knows is in the store, written before it acts, so a crash or restart loses nothing
and never touches running jobs: they're adopted again on start (recover).
"""

import asyncio
import contextlib
import faulthandler
import fcntl
import hashlib
import itertools
import json
import logging
import logging.handlers
import math
import os
import re
import shutil
import signal
import socket
import stat
import statistics
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, replace
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from dibs import __version__, build_id, guard, launcher, procs, snapshot
from dibs.agents import PANE_SCOPES
from dibs.gpu import GpuBackend, NvmlBackend, open_backend
from dibs.machine import Config, ConfigError, build_capacity, detect_cpus, detect_mem, load_config, nominal_vram
from dibs.model import (
    SHOWS_AFTER,
    CREDIT_MAX,
    GPU_IDLE_AFTER,
    TERMINAL,
    Capacity,
    Job,
    Request,
    RequestError,
    State,
    DEFAULT_PRIORITY,
    Balance,
    balanced_places,
    compute_tag,
    default_name,
    elsewhere as elsewhere_runs,
    folder_places,
    lined_at,
    next_owed,
    run_balance,
    job_to_dict,
    resolve_request,
    script_name,
    script_of,
    vram_to_ask,
)
from dibs.paths import Paths, ensure_dirs, get_paths
from dibs.planner import OVERRUN_FRACTION, OVERRUN_MIN, Plan, Queued, Running, plan, asks_all_vram
from dibs.store import Store
from dibs import suspend as suspend_mod
from dibs.suspend import Suspend
from dibs.units import GiB, MiB, format_duration, format_size, format_size_against, parse_size, suggest_mem, suggest_size

KILL_AFTER = 10.0  # seconds between asking a job to stop (SIGTERM) and forcing it (SIGKILL)
OWED_FOR = 86400.0  # seconds: what a session owes (or is owed) for its priorities lapses after a day
OUTSIDE_WINDOW = 30.0  # seconds: RAM in use outside dibs counts as its peak over this long (was 120 s, #255)
RECENT_PEAK = 600.0  # seconds: a running job counts at the most it used over this long (#255)
SEEN_FROM_START = 60.0  # seconds: a job dibs first saw within this of its start was watched all along
JOBS_RAM_WINDOW = 10.0  # seconds: RAM dibs jobs hold counts as its peak over this long, when taken off the in-use total
RETENTION_EVERY = 3600.0
MAX_RETRIES = 2  # runs again after a resource failure, at most (#84)
YOUNG = 600.0  # seconds: a job with no earlier runs counts at its whole RAM reservation this long (#86)
SESSION_RUNS_AGE = 7 * 86400.0  # seconds: how far back a session's runs in other folders count (#229)
MARGIN_PRESSURE = 5.0  # % memory pressure (some, avg10) under which a job may grow into other jobs' margins (#228)
OUTPUT_TAIL = 64 * 1024  # bytes at the end of a failed job's output searched for CUDA's out-of-memory error (#382)
CUDA_OOM = re.compile(  # PyTorch, CuPy, CUDA itself, JAX and TensorFlow; not the kernel's, which is about RAM
    r"CUDA out of memory|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation"
    r"|torch(?:\.cuda)?\.OutOfMemoryError: \S|cupy\.cuda\.memory\.OutOfMemoryError: \S"
    r"|RESOURCE_EXHAUSTED: Out of memory|OOM when allocating tensor"
)
CUDA_HELD = re.compile(r"(?:this process has ([\d.]+) ([KMG])iB memory in use|([\d.]+) ([KMG])iB already allocated)")
EARLY_WHY = ", in its first minute, so it was likely still growing"
UNASKED_GPU = 64 * MiB  # bytes a job that asked for no GPU may hold on one: a browser's GPU process (#246)
SWAP_CUSHION = 2 * GiB  # bytes: with less swap free, RAM under the reserve is a shortage at once (#253)
RESERVE_PRESSURE = 10.0  # % memory pressure (some, avg10): with RAM under the reserve, a shortage (#253)
SPILL_SHARE = 0.5  # past its RAM limit, a job may hold this share of its request in swap (#257)
TITLE_MAX = 80  # characters in a job's title (#259)
ESCAPED_TELL = 256 * MiB  # what programs that left a job's scope hold before its session is told (#265)
IGPU_HOLDS = 5.0  # % of the integrated GPU a job keeps busy over a look that counts as holding it (#276)
THRASH_PRESSURE = 40.0  # % of the time all of a job's processes waited on memory (full avg10), at its own limit
THRASH_AFTER = 10.0  # seconds of that before dibs stops the job: systemd-oomd acts on 50% for 20 s (#257)
SPILLED_ENOUGH = 256 * MiB  # swap a job at its limit holds to be stopped first when swap runs short (#257)
DISK_EVERY = 30.0  # seconds between looks at the free space of the disks the jobs use (#211)
DISK_WINDOW = 1800.0  # seconds: how far back a disk's drop, and what the jobs wrote, are measured
DISK_LOW = 5 * GiB  # bytes: under this much free, every dibs command says so
DISK_DROP = GiB // 2  # bytes: a smaller drop than this isn't explained
DISK_TELL_EVERY = 3600.0  # seconds: the session that used the drop is told at most this often
DISK_STOP_FREE = GiB  # bytes: under this much free, the job that wrote most of the drop is stopped (#224)
DISK_STOP_WINDOW = 600.0  # seconds: the drop, and what each job wrote, that a stop looks at
DISK_STOP_AHEAD = 3.0  # seconds: a disk that would be full this soon, at the rate it fell over the last 2 s, stops its writer too (#315)
DISK_STOP_NEXT = 2.0  # seconds: or this soon at the rate of the last second alone, too fast to watch for another (#362)
DISK_HOLD_FOR = 1800.0  # seconds: a session whose job was named for filling a low disk starts no new job on it (#378)
DISK_REPEAT = 1.1  # a fast drop up to this many times one the disk got back in DISK_STOP_WINDOW is a repeat of it (#388)
DISK_PANE_WROTE = GiB // 2  # bytes: a terminal whose programs wrote this much in DISK_STOP_WINDOW of a low disk's drop is told (#417)
DISK_PANE_BACK = 60.0  # seconds: the disk's space must be down all of this long, not given back at once
PRESSURE_LIMIT = 10.0  # percent (PSI some avg10): above it, no job starts on borrowed RAM
EVICT_PRESSURE = procs.SHORT_PRESSURE  # percent: memory pressure this high for EVICT_AFTER stops a borrower (#114)
EVICT_AFTER = 10.0  # seconds
SHORT_OF_RAM = procs.SHORT_OF_RAM  # share of the RAM: with less available, high pressure means the machine is short (#129)
SHORT_KEPT = 120.0  # seconds: when a shortage began is kept across a restart this long (#190)
GROW_SHARE = 0.25  # a job grows past its RAM reservation in steps of a quarter of it, at least 1G (#155)
GROW_RETRY = 60.0  # seconds before dibs tries again to raise a limit it couldn't
HOG_SHARE = 0.1  # share of the RAM: a program outside dibs holding this much is stopped when the machine is short (#135)
HOG_FIRST_SHARE = 0.25  # share of the RAM: a program outside dibs holding this much is stopped before any job (#308)
OUTSIDE_CPU_EVERY = 4.0  # seconds between samples of the CPU busy outside dibs jobs (#120)
OUTSIDE_CPU_WINDOW = 15.0  # seconds the figure dibs top shows is averaged over
LOAD_EVERY = 4.0  # seconds between samples of the machine's busy cores, for dibs top's load row (#122)
HEAT_WINDOW = 600.0  # seconds: dibs top says how much of this long the CPU slowed itself for heat (#278)
LOAD_WINDOW = 600.0  # seconds of them kept
MOMENTUM_SHARE = 0.25  # under momentum, a session's jobs count as this share of their estimates (#94)
MOMENTUM_MAX = 12 * 3600.0  # seconds a grant may last
HOLD_MAX = 24 * 3600.0  # seconds the user's hold on queued jobs may last (#342)
EARLY_STOP = 60.0  # seconds: a job stopped for VRAM sooner than this was likely still growing (#80)
ALIVE_EVERY = 60.0  # seconds: how often the daemon notes it's alive, so a reboot can be dated (#78)
RECENT = 86400.0  # how far back `queue --all` looks
STOPS_SHOWN = 3600.0  # how far back guard stops are shown
PANE_EVERY = 15.0  # seconds between samples of terminals' CPU time (#158)
HEAVY_FOR = 120.0  # a terminal that keeps HEAVY_SHARE of the cores busy this long gets its agent told
HEAVY_SHARE = 1 / 6  # of the machine's cores, at least 2
TELL_EVERY = 3600.0  # seconds: at most this often per terminal
HOOK_WAIT = 1800.0  # seconds: messages a session's Claude Code hook leaves waiting this long go to its commands (#333)
MESSAGES = ("stop", "heavy", "idle_gpu", "disk_writer", "gpu_unasked", "failed", "advice")  # what sessions are told
SCRIPT_MAX = 8 * MiB  # a larger file isn't read at submit: it matches no run in another folder (#389)
VRAM_STOP = "stopped: used "  # how the reason starts for a job stopped for more GPU memory than it asked
_FLAG_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a session id safe as a flag's file name (#333)
TOLD_WINDOW = 86400.0  # how far back a session is told, at its next dibs command, what the guard stopped (#135)
FAILED_FOR = 3600.0  # seconds: a failed job is told at each of its session's dibs commands this long at most (#176)
PLACE_WAIT = 1800.0  # seconds: a job's notice its own folder hasn't picked up then goes to any command of its session (#221)
# A job holding GPU memory with the GPU idle (#180): a hold of at least a tenth of the GPU (1G or more), at
# under IDLE_UTIL percent use, counts once it has gone on IDLE_AFTER; checked every IDLE_EVERY; its session
# is told then, while other jobs wait for GPU memory, and at most once every IDLE_TELL_EVERY (#186).
IDLE_UTIL, IDLE_EVERY, IDLE_TELL_EVERY, IDLE_SHARE = 5.0, 30.0, 3600.0, 0.1
IDLE_AFTER = GPU_IDLE_AFTER
# A running job that has held under UNUSED_SHARE of what it asked for, UNUSED_AFTER into its run, while a job
# waits for what it leaves unused, has its session told (#361); checked every UNUSED_EVERY.
UNUSED_AFTER, UNUSED_SHARE, UNUSED_EVERY = 300.0, 0.5, 30.0
WAKE_LOST_AFTER = 60.0  # seconds idle after a wake before a job computing when the machine slept is taken as lost (#292)
ADVISE_EVERY = 3600.0  # seconds: each kind of advice, at most this often per session and script (#169)
SHORTAGE_LOG_EVERY = 60.0  # seconds: while short of memory, what the relief did, logged this often (#191)
SLOW_PASS = 5.0  # seconds: a pass of the daemon's loop this long is logged (#191)
STUCK_PASS = 20.0  # seconds: a pass still running this long writes every thread's stack to daemon.log (#327)
HOLDERS_EVERY = 10.0  # seconds: what holds RAM outside dibs is read this often (#164)
ADVISE_RUNS = 5  # runs of a script it takes to say how it uses what it asks for (#169)
OVER_ASK_RUNS = 3  # runs that finished well, the job's own too, that must agree it asked for far too much (#336)
OVER_ASK_CPU_RAN = 120.0  # seconds: a shorter run says little about how many CPUs it keeps busy (#336)
OVER_ASK_LOOK = 15  # a script's newest runs read for those that went past their estimates (#387)
LONGEST_RUNS = 3  # earlier runs like a job it takes to expect an overrun as long as the longest (#227)
TRIED_LESS_AGE = 7 * 86400.0  # seconds: how long a try with less RAM that failed at start holds back advice to ask for less (#420)
GROWN_TELL = 1.0  # a job holding more than this many times its RAM request has its session told (#251, #336)
WAIT_RECHECK = 5.0  # a long-polling wait re-checks its jobs at least this often
LOG_MAX = 5 * 1024 * 1024

log = logging.getLogger("dibs")


def _rejected(message: str) -> dict:
    return {"ok": False, "code": "rejected", "error": message}


def _ram_kill_reason(job: Job, result: dict) -> str:
    """Why a job was killed for RAM: at its own limit, or because the whole machine ran out (#86)."""
    if result.get("hit_limit") is False:
        borrowed = ", while it used RAM other jobs had reserved" if job.borrowed_ram else ""
        if job.ram_limit and job.ram_limit > job.request.mem:  # a grown job is the kernel's first pick (#155)
            borrowed += f", after its limit grew past its {format_size(job.request.mem)} reservation"
        return "killed when the machine ran out of RAM" + borrowed
    if job.hard_limit and job.hard_limit > job.request.mem and job.hard_limit >= (job.ram_limit or 0):  # its headroom (#249)
        return (f"killed: went over its RAM limit of {format_size(job.hard_limit)} ({format_size(job.request.mem)} "
                "reserved, the rest room dibs gave it while the machine had RAM free)" + _shared_part(job))  # fmt: skip
    if job.ram_limit and job.ram_limit > job.request.mem:  # it had grown into RAM nobody reserved (#155)
        return (f"killed: went over its RAM limit of {format_size(job.ram_limit)} ({format_size(job.request.mem)} "
                "reserved, the rest grown into RAM nobody reserved)" + _shared_part(job))  # fmt: skip
    return f"killed: went over its {format_size(job.request.mem)} RAM reservation" + _shared_part(job)


def _output_tail(path: str, start: int) -> str:
    """The end of what one run wrote to its output, which begins at `start`; "" if it can't be read."""
    try:
        if not os.path.isfile(path):  # never open a pipe: it would stall dibs
            return ""
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(start if start <= size else 0, size - OUTPUT_TAIL))  # smaller: the job emptied it
            return f.read(OUTPUT_TAIL).decode(errors="replace")
    except OSError:
        return ""


def _held_by_error(text: str) -> int | None:
    """The GPU memory the last out-of-memory error says its process held, where it says (PyTorch)."""
    found = CUDA_HELD.findall(text)
    if not found:
        return None
    new, new_unit, old, old_unit = found[-1]
    return parse_size(f"{new or old}{new_unit or old_unit}")


def _at_own_limit(job: Job, held: int) -> bool:
    """Whether a job holds about as much RAM as its scope allows (its raised limit, or the headroom it
    was launched with), within half a growth step, or an eighth of a small job's limit (#257)."""
    limit = max(_limit(job), job.hard_limit or 0)
    step = max(GiB, int(job.request.mem * GROW_SHARE))
    return held >= limit - min(step // 2, limit // 8)


def _room_for(step: int, spare: int, keep: int) -> bool:
    """Whether the machine has room for one more step beyond what dibs planned: after it, at least
    another step and `keep` still free (#228, #249)."""
    return spare - step >= max(step, keep)


def _inside(path: str, folder: str) -> bool:
    """Whether `path` is `folder` or a folder inside it."""
    path, folder = os.path.normpath(path), os.path.normpath(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _limit(job: Job) -> int:
    """The RAM a running job may hold: its reservation, or the limit it grew to past it (#155)."""
    return max(job.request.mem, job.ram_limit or 0)


def swap_limit(job: Job) -> int:
    """What a job may hold in swap, set at its launch: SPILL_SHARE of its RAM request, none for an exclusive
    job (#257). dibs top draws it on the swap meter."""
    return 0 if job.request.exclusive else int(job.request.mem * SPILL_SHARE)


def _script_hash(cwd: str, argv: list[str]) -> str | None:
    """The sha256 of the content of the script a command runs, to tell a copy of it from another script of the
    same name (#389); None when it runs no script file, or one that can't be read."""
    script = script_of(argv)
    if not script or script.startswith("-m "):
        return None
    path = os.path.join(cwd, script)
    try:
        found = os.stat(path)
        if not stat.S_ISREG(found.st_mode) or found.st_size > SCRIPT_MAX:  # reading a pipe would hang the daemon
            return None
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, ValueError):
        return None


def _awake(job: Job) -> float:
    """How long a finished run ran, the time the machine slept left out; 0 if it never started."""
    if job.started is None or job.ended is None:
        return 0.0
    return job.ended - job.started - (job.asleep or 0.0)


def _shows_vram(job: Job) -> bool:
    """Whether an earlier run's peak GPU memory shows what its command needs (#391): it finished normally, ran
    SHOWS_AFTER or longer, or was stopped for using more than it asked. A run that ended sooner any other way may
    not have reached its working size."""
    return job.state == State.DONE or _awake(job) >= SHOWS_AFTER or (job.reason or "").startswith(VRAM_STOP)


def _held_vram(job: Job) -> bool:
    """Whether an earlier run counts toward the GPU memory its command is planned at."""
    return bool(job.peak_vram) and _shows_vram(job)


def _shows_ram(job: Job) -> bool:
    """Whether an earlier run's peak RAM shows what its command needs (#280): it finished normally, ran
    SHOWS_AFTER or longer, or was killed at its RAM limit. A run that failed at startup or was
    cancelled within seconds peaked at about what its interpreter takes to start."""
    if not job.peak_mem:
        return False
    killed = job.state == State.FAILED and (job.reason or "").startswith("killed: went over its")
    return job.state == State.DONE or _awake(job) >= SHOWS_AFTER or killed


def _job_list(ids: Sequence[int]) -> str:
    """"job 5", "jobs 4 and 5", "jobs 3, 5-7 and 9": the jobs a notice speaks of, runs of numbers as ranges, and
    six of those at most."""
    runs: list[list[int]] = []
    for i in sorted(ids):
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    parts = [p for r in runs for p in ([f"{r[0]}-{r[-1]}"] if len(r) > 2 else map(str, r))]
    if len(parts) > 6:
        parts = parts[:6] + [f"{len(ids) - sum(len(r) for r in runs[:6])} more"]
    listed = f"{', '.join(parts[:-1])} and {parts[-1]}" if len(parts) > 1 else parts[0]
    return f"job{'s' if len(ids) > 1 else ''} {listed}"


def _holding(job: Job, mem: int | None = None, vram: int | None = None, igpu: bool = False) -> Request:
    """A running job's request as the planner should count it: VRAM it borrowed counts as held (#88),
    and so does `vram`, what its command's earlier runs held, while it's young (#183); its RAM counts
    as `mem` when RAM is planned by use (#86); and the integrated GPU, when it's seen keeping that busy
    whether or not it asked (#276)."""
    request = job.request
    if igpu and not request.igpu:
        request = replace(request, igpu=True)
    if job.peak_vram and request.gpus and job.peak_vram > request.vram:
        request = replace(request, vram=job.peak_vram)
    if vram and request.gpus and vram > request.vram:
        request = replace(request, vram=vram)
    if mem is not None and mem != request.mem:
        request = replace(request, mem=mem)
    return request


def _plain(job: Job) -> float:
    """A job's priority-5 place in line (#91)."""
    return job.plain_tag if job.plain_tag is not None else job.tag


def _keeps_place(old: Job, session: str, argv: list[str], cwd: str, new: Request, priority: int) -> bool:
    """Whether a replacement keeps the place in line of the job it replaces (#184): that job was waiting,
    in the same session, and the replacement runs the same command in the same folder and asks for no
    more of anything. Keeping it for more would let a 1-minute placeholder hold a place for a 10-hour job."""
    was = old.request
    return (
        old.state == State.QUEUED and old.session == session and list(old.argv) == argv and old.cwd == cwd
        and new.cpus <= was.cpus and new.mem <= was.mem and new.gpus <= was.gpus and new.vram <= was.vram
        and new.time <= was.time and (was.exclusive or not new.exclusive) and (was.igpu or not new.igpu)
        and priority <= old.priority
    )  # fmt: skip


def _in_the_last(seconds: float) -> str:
    """'in the last minute' or 'in the last N minutes', never '1 minutes' (#415)."""
    minutes = max(1, round(seconds / 60))
    return "in the last minute" if minutes == 1 else f"in the last {minutes} minutes"


def _idle_message(job: Job, now: float, waiting: int, by_ask: bool = False) -> str:
    """What a session is told of its job holding GPU memory with the GPU idle (#186): by number, as the
    failure notice is (#176). `by_ask`: what it holds is too little to count, and its ask keeps the others out."""
    jobs = "1 job waits" if waiting == 1 else f"{waiting} jobs wait"
    if by_ask:
        # dibs sets a job's ask aside until it ends, whatever its processes hold (#412).
        asked = format_size((job.request.vram - job.vram_beside) * len(job.gpu_ids))
        holds = f"{format_size(job.gpu_idle_held)} of it" if job.gpu_idle_held else "none of it"
        return (f"Job {job.id} has {asked} of GPU memory set aside and holds {holds}, with the GPU idle for "
                f"{format_duration(now - (job.gpu_idle_since or now))}, while {jobs} for GPU memory. dibs keeps what a "
                "job asked for set aside until it ends.")  # fmt: skip
    return (f"Job {job.id} has held {format_size(job.gpu_idle_held or 0)} of GPU memory with the GPU idle for "
            f"{format_duration(now - (job.gpu_idle_since or now))}, while {jobs} for GPU memory. A job keeps its "
            "GPU memory until its processes free it or exit.")  # fmt: skip


def _sleep_lost_message(job: Job, since_wake: float) -> str:
    """What a session is told when its job's GPU work most likely didn't survive a suspend (#292)."""
    return (f"Job {job.id}'s GPU work most likely didn't survive the suspend: it was using the GPU when the machine "
            f"went to sleep, and it hasn't since the wake {format_duration(since_wake)} ago, while holding "
            f"{format_size(job.gpu_idle_held or 0)} of GPU memory. GPU work running when this machine suspends "
            "doesn't come back. Check its output: if it has stopped, cancel it and resubmit it, from a checkpoint if "
            "it has one. dibs doesn't stop it.")  # fmt: skip


def _peer_closed(writer: asyncio.StreamWriter) -> bool:
    """Whether the client at the other end has hung up, as dibs hook does after waiting its 2 s while the
    daemon was busy (#333): a peek that finds the end of the stream rather than nothing yet."""
    sock = writer.get_extra_info("socket")
    if sock is None:
        return False
    try:
        with socket.socket(fileno=os.dup(sock.fileno())) as peek:
            return peek.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except OSError:
        return True


def _suspend_for(backend: GpuBackend, use_systemd: bool, paths: Paths) -> Suspend | None:
    """GPU jobs paused across a sleep (#293): only on the real NVIDIA backend, with systemd, `gdbus` and
    `systemd-inhibit`, never in a test."""
    if not (isinstance(backend, NvmlBackend) and use_systemd and shutil.which("gdbus") and shutil.which("systemd-inhibit")):
        return None
    return Suspend(paths.state_dir / "paused.json", _cudapause, read_limit=suspend_mod.read_limit,
                   set_limit=suspend_mod.set_limit)  # fmt: skip


def _cudapause(op: str, seconds: float, pids: list[int]) -> dict[int, str | None]:
    """cudapause's pause or resume, in a process of its own (#293): the daemon never loads the CUDA driver, and a
    call that hangs can't hold it up."""
    try:
        done = subprocess.run([sys.executable, "-m", "dibs.cudapause", op, str(seconds), *map(str, pids)],
                              capture_output=True, text=True, timeout=seconds + 3)  # fmt: skip
        return {int(pid): error for pid, error in json.loads(done.stdout).items()}
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        return {pid: f"cudapause: {e}" for pid in pids}


def _shared_part(job: Job) -> str:
    """For a job killed at its RAM limit: how much of its peak was shared memory, when that was at
    least a quarter of its reservation, and of which kind, since what helps differs. Files a job writes
    to a folder kept in RAM count as its RAM, which agents don't expect (#74), and a TMPDIR on a disk
    moves them out; memory its processes map, such as buffers pinned for GPU transfers, needs more
    --mem (#132). Each kind is named alone only when it was at least three quarters of it."""
    shared = job.peak_shmem
    if shared is None or shared < job.request.mem / 4:
        return ""
    low, high = job.peak_shmem_mapped or (0, shared)
    files = "files in /dev/shm or a RAM-backed /tmp"
    mapped = "shared memory its processes mapped, such as buffers for GPU transfers or between worker processes"
    kind = mapped if low >= shared * 3 / 4 else files if high <= shared / 4 else f"{files}, or {mapped}"
    return f" ({format_size(shared)} of it was {kind})"


def _command_exists(argv0: str, env: dict, cwd: str) -> bool:
    """Whether the job will find its command, looking where it will: relative paths and relative
    PATH entries (bin, .) count from the job's folder, not the daemon's."""
    if "/" in argv0:
        path = argv0 if os.path.isabs(argv0) else os.path.join(cwd, argv0)
        return os.path.isfile(path) and os.access(path, os.X_OK)
    entries = env.get("PATH", os.defpath).split(os.pathsep)
    search = os.pathsep.join(e if os.path.isabs(e) else os.path.join(cwd, e or ".") for e in entries)
    return shutil.which(argv0, path=search) is not None


class Daemon:
    def __init__(
        self,
        paths: Paths,
        config: Config,
        capacity: Capacity,
        backend: GpuBackend,
        *,
        use_systemd: bool,
        clock: Callable[[], float] = time.time,
        meminfo: Callable[[], tuple[int, int] | None] = procs.meminfo,
        slept: Callable[[], float] = procs.slept,
        pressure: Callable[[], float] = procs.memory_pressure,
        cpu_busy: Callable[[], float | None] = procs.cpu_busy_seconds,
        programs: Callable[[int], list[tuple[int, int]]] = lambda minimum: [],
        set_mem_limit: Callable[[Job, int], bool] | None = None,
        panes: Callable[[], dict[str, int]] = lambda: {},
        disk_free: Callable[[str], int | None] = lambda path: None,
        written: Callable[[str], int | None] = lambda cgroup: None,
        swap_free: Callable[[], int | None] = lambda: None,
        swapinfo: Callable[[], tuple[int, int] | None] = lambda: None,
        igpu: tuple[str, tuple[str, ...]] | None = None,
        cpu_heat: Callable[[], tuple[float, float | None] | None] = lambda: None,
        throttled: Callable[[], int | None] = lambda: None,
        suspend: "Suspend | None" = None,
    ):
        self.paths = paths
        self.suspend = suspend  # pauses GPU jobs across a sleep; only the real daemon has one (#293)
        self.config = config
        self.capacity = capacity
        self._meminfo = meminfo
        self._outside: deque[tuple[float, int, int]] = deque()  # (time, RAM in use outside dibs, total)
        self._jobs_held: deque[tuple[float, int]] = deque()  # (time, RAM dibs jobs held)
        self.backend = backend
        self.use_systemd = use_systemd
        self.clock = clock
        self.slept = slept
        self.pressure = pressure
        self._pressured_since: float | None = None  # when memory pressure rose above EVICT_PRESSURE
        self._idle_at = -math.inf  # when idle GPU holds were last checked (#180)
        self._unused_at = -math.inf  # when asks held far under were last looked for (#361)
        self._idle_slept: float | None = None  # the machine's time asleep at that check
        self._woke: tuple[float, float] | None = None  # the last check before a sleep and the first after it (#292)
        self._gpu_busy_at: dict[int, float] = {}  # job id -> the last check that saw it use its GPU
        self._relief_note = ""  # what the memory relief did last, for the log (#191)
        self._holders: tuple[float, list[dict], int | None] = (-math.inf, [], None)  # (when, holders, /tmp files)
        self._shortage_logged = -math.inf
        self._passes: deque[tuple[float, float]] = deque()  # (time, seconds the pass took), the last minute
        self._held: dict[int, int] = {}  # job id -> what it held (anon + shmem) at this tick's sample
        self._recent_held: dict[int, deque[tuple[float, int]]] = {}  # job id -> (time, held), RECENT_PEAK of them
        self._watching: dict[int, float] = {}  # job id -> when this daemon first read its memory
        self._swap: dict[int, int] = {}  # job id -> what it held in swap at this tick's sample (#257)
        self._swap_cached: dict[int, int] = {}  # job id -> how much of that swap is in its RAM too, as swap cache (#354)
        self._at_limit: set[int] = set()  # jobs holding about as much RAM as their scope allows, this tick
        self._limit_hits: dict[int, int] = {}  # job id -> times its memory reached its own limit, at the last look
        self._pressing: dict[int, tuple[float, float]] = {}  # job id -> its own stall (some, full), when it
        # reached its own limit again since the last look: what it waits on is its own sizing (#257)
        self._thrash_since: dict[int, float] = {}  # job id -> since when its full stall has been THRASH_PRESSURE+
        # Scopes beside the jobs' own whose processes descend from a job's shim: a snap app a job started
        # is moved into a scope of its own (#265). cgroup path -> job id, looked for every HOLDERS_EVERY.
        self._escaped_scopes: dict[str, int] = {}
        self._escaped_looked = -math.inf
        self._escaped: dict[int, int] = {}  # job id -> what those scopes hold (RAM and swap), this tick
        self._recent_escaped: dict[int, deque[tuple[float, int]]] = {}  # job id -> (time, held), RECENT_PEAK of them
        self._grow_failed: dict[int, float] = {}  # job id -> when raising its RAM limit last failed
        self.cpu_busy = cpu_busy
        # (pid, RAM held) of the machine's programs holding at least `minimum` bytes, for the guard
        # (#135). Empty unless given: only the real daemon (run) looks at the real ones.
        self.programs = programs
        # Raises a running job's RAM limit (#155): None unless given, so only the real daemon (run), whose
        # jobs have systemd scopes, ever does. Tests pass a stand-in.
        self.set_mem_limit = set_mem_limit
        # The CPU time (µs) of each terminal pane's cgroup, by path (#158): empty unless given, so only
        # the real daemon (run) watches the real terminals.
        self.panes = panes
        self._pane_samples: dict[str, deque[tuple[float, int]]] = {}  # pane cgroup -> (time, CPU µs)
        self._panes_at = -math.inf
        self._pane_counts: dict[str, dict[int, int]] = {}  # pane cgroup -> each process's bytes written (#417)
        # pane cgroup -> (the look before, the look, bytes written between, by program)
        self._pane_writes: dict[str, deque[tuple[float, float, int, dict[str, int]]]] = {}
        self._pane_written_at: dict[str, float] = {}
        self._told_writers: dict[str, float] = {}  # pane cgroup -> when last told of its writes
        self._told_programs: dict[tuple[str, str], float] = {}  # (pane cgroup, program) -> when last told
        self._beside: dict[int, tuple[float, float, float]] = {}  # job -> (time, machine busy, its own CPU)
        # For dibs top (#120): (time, machine busy, jobs' own CPU, the jobs, time asleep) samples, and
        # what programs outside dibs use: cores (None while unknown), RAM, and VRAM per GPU index.
        self._cpu_samples: deque[tuple[float, float, float, frozenset[int], float]] = deque()
        self._outside_cpu: float | None = None
        self._shown_outside_mem = 0
        self._outside_vram: dict[str, int] = {}
        # (time, GPU index -> memory) held by programs outside dibs that it won't stop, for the planner
        # (#384), and each GPU's own size, which may be more than what dibs hands out.
        self._kept_vram: deque[tuple[float, dict[int, int]]] = deque()
        self._gpu_size = {g.index: nominal_vram(g.vram) for g in backend.list_gpus()}
        self._load: deque[tuple[float, float, float]] = deque()  # (time, machine busy core-seconds, time asleep)
        self._display_failed: set[str] = set()  # display-only watchers that raised, logged once each
        self._places: dict[str, str] = {}  # folder -> the git working tree around it, or itself (#221)
        self._place_seen: dict[tuple[str, str], float] = {}  # (session, place) -> its last dibs command
        # Free space of the disks the jobs use, and what the jobs wrote (#211): None and nothing unless
        # given, so only the real daemon (run) reads the real disks.
        self.disk_free = disk_free
        self.written = written
        self.swap_free = swap_free  # None unless given: only the real daemon reads the real swap (#253)
        self.swapinfo = swapinfo  # the swap's (total, in use), for dibs top's swap meter (#309)
        self.igpu = igpu  # the integrated GPU (PCI address, device nodes), if any: only the real daemon's (#274)
        self._igpu_seen: dict[str, tuple[float, dict[str, int]]] = {}  # DRM client -> (when, engine ns) at the last look
        self._igpu_busy: dict[int, float] = {}  # job id -> % of the integrated GPU it kept busy since the last look
        self._igpu_looked = -math.inf
        self.cpu_heat, self.throttled = cpu_heat, throttled  # only the real daemon's read this machine (#278)
        self._heat: dict = {}  # the latest temperatures, for dibs top
        self._throttled: deque[tuple[float, int]] = deque()  # (when, ms slowed for heat since boot), HEAT_WINDOW of them
        self._disk: dict[int, deque[tuple[float, int]]] = {}  # disk (st_dev) -> (time, bytes free)
        self._disk_paths: dict[int, str] = {}  # disk (st_dev) -> a path on it, from the last look (#315)
        self._writes: dict[int, deque[tuple[float, int]]] = {}  # job -> (time, bytes it had written)
        self._disk_waited: dict[int, float] = {}  # disk -> the sample whose repeat drop was left a glance (#388)
        self._disk_at = -math.inf
        self._disk_line: str | None = None  # what every command says while a disk is low
        self._balances: dict[int, Balance] = {}  # each waiting job's session balance at the last plan (#385)
        self._moved: dict[int, float] = {}  # and how much later it put the job, in seconds
        self._copy_sizes: dict[int, int] = {}  # job -> bytes of its --snapshot copy
        ensure_dirs(paths)
        self.store = Store(paths.db)
        # A restart in a shortage resumes its wait, rather than starting it over (#190).
        began = self.store.get_meta("short_since")
        if began is not None and 0 <= clock() - float(began) <= SHORT_KEPT:
            self._pressured_since = float(began)
        self.closed = False
        self.outside: list[dict] = []  # GPU processes outside dibs that the guard left alone
        self._callbacks: list[Callable[[Job], None]] = []
        self._terminated: set[int] = set()  # jobs that have been sent SIGTERM
        self._last_retention = -math.inf
        self._last_alive = -math.inf
        self._sees_processes = backend.processes() is not None
        self._wake: set[asyncio.Event] = set()  # waits to wake when any job finishes
        self._stop: asyncio.Event | None = None
        # The guard leaves alone whatever was already running when it was first switched on.
        if config.guard != "off" and self.store.get_meta("guard_mode") in (None, "off"):
            self.store.set_meta("guard_since", repr(clock()))
            self.store.set_meta("guard_parents", "[]")
        self.store.set_meta("guard_mode", config.guard)
        self.guard_since = float(self.store.get_meta("guard_since") or clock())
        # Programs whose GPU processes were already running when the guard started (see _remember).
        self.guard_parents = {tuple(p) for p in json.loads(self.store.get_meta("guard_parents") or "[]")}
        self._ancestors = set()  # never remembered: adopting an orphan would exempt everything
        pid = os.getpid()
        while (pid := procs.parent(pid) or 0) > 1:
            self._ancestors.add(pid)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self.suspend is not None:
                self.suspend.close()  # no sleep waits on a dibs that stopped (#293)
            self.store.close()

    def on_finished(self, callback: Callable[[Job], None]) -> None:
        """Call callback(job) whenever a job reaches a final state."""
        self._callbacks.append(callback)

    # Requests -----------------------------------------------------------------------------------

    def submit(self, req: dict) -> dict:
        argv, cwd, env = req.get("argv"), req.get("cwd") or "", req.get("env") or {}
        if not argv or not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
            return _rejected("nothing to run: give the command after --")
        if not os.path.isdir(cwd):
            return _rejected(f"working directory {cwd} doesn't exist")
        if not _command_exists(argv[0], env, cwd):
            return _rejected(f"command not found: {argv[0]}")
        output = req.get("output")
        if output:
            output = os.path.join(cwd, output)
            if not os.path.isdir(os.path.dirname(output)):
                return _rejected(f"can't write output to {output}: its folder doesn't exist")
        try:
            request = resolve_request(req.get("request") or {}, self.capacity)
        except RequestError as e:
            return _rejected(str(e))

        priority = req.get("priority")
        priority = DEFAULT_PRIORITY if priority is None else priority
        if isinstance(priority, bool) or not isinstance(priority, int) or not 1 <= priority <= 10:
            return _rejected("priority must be a whole number from 1 to 10")
        title = " ".join(str(req.get("title") or "").split()) or None  # #259
        if title is not None and len(title) > TITLE_MAX:
            return _rejected(f"--title takes at most {TITLE_MAX} characters: what the job does, in plain words")

        staged = None
        if req.get("snapshot") is not None:  # a copy of its code the CLI made (#172)
            staged = Path(str(req["snapshot"])).resolve()
            if staged.parent != (self.paths.state_dir / "snapshots").resolve() or not (staged / snapshot.MANIFEST).exists():
                return _rejected("no such snapshot of the job's code")

        replaced = None
        if req.get("replace") is not None:
            replaced = self.store.get_job(int(req["replace"]))
            if replaced is None:
                return _rejected(f"no job {req['replace']} to replace")

        now = self.clock()
        session = req.get("session") or "unknown"
        keeps = replaced is not None and _keeps_place(replaced, session, list(argv), cwd, request, priority)
        if keeps:
            # The place it keeps is the one the job it replaces took at its priority, whose payback it
            # carries; at a lower one, its session's lining up again would take that place from it (#282).
            priority = replaced.priority
        if replaced is not None:
            # In the same step as the new job, so nothing can start in the gap (#93), and before the
            # backlog is read, so the replacement doesn't line up behind the job it replaces.
            self._cancel_job(replaced, now, in_place=keeps)
        # The session's queued jobs' priority-5 places: lining up behind boosted tags would pass each
        # boost down the line, and the time a job saved would never be paid back. Only those of at
        # least its priority: it goes ahead of the session's own lower-priority jobs (#91).
        own = [j for j in self.store.jobs([State.QUEUED]) if j.session == session]
        backlog = [j.plain_tag if j.plain_tag is not None else j.tag for j in own if j.priority >= priority]
        start = max([now, *backlog])
        passed = [j for j in own if j.priority < priority and (j.plain_tag if j.plain_tag is not None else j.tag) > start]
        momentum = self._momentum(now)
        counted = request.time * (MOMENTUM_SHARE if momentum and momentum["session"] == session else 1.0)
        # A replacement that keeps its place keeps the debts of the job it replaces, so its fresh place is lined
        # up by them too, as relining does: what its session owes, or is owed, waits for its next new job (#287).
        carried = replaced.owed_carried if keeps else self._owed(session, now)
        left = next_owed(counted, priority)
        tag, plain_tag = compute_tag(now, counted, backlog, priority, carried), compute_tag(now, counted, backlog)
        if keeps:
            # The earlier of its old place and a fresh one (#184), and its debts as they were: the job it
            # replaces paid for its place, and passed the session's lower-priority jobs, when it was queued.
            tag, plain_tag = min(tag, replaced.tag), min(plain_tag, _plain(replaced))
            carried, left, passed = replaced.owed_carried, replaced.owed_left, []
            kept = [tag, plain_tag]
        content = _script_hash(cwd, list(argv))
        history_vram, vram_elsewhere = self._history_vram(cwd, list(argv), request, session, content)
        job = Job(
            id=0,
            name=req.get("name") or default_name(argv),
            title=title or (replaced.title if replaced is not None else None),  # a replacement keeps it
            argv=list(argv),
            cwd=cwd,
            env=dict(env),
            request=request,
            session=session,
            session_label=req.get("session_label") or session[:4],
            submitted=now,
            tag=tag,
            priority=priority,
            plain_tag=plain_tag,
            own_time=counted,
            retry=req.get("retry") is True,  # the agent's choice: only it knows the job is safe to repeat (#116)
            owed_carried=carried,
            owed_left=left,
            script_hash=content,
            history_mem=self._history_mem(cwd, list(argv), session, content),
            history_vram=history_vram,
            history_vram_elsewhere=vram_elsewhere,
            history_longest=self._history_longest(cwd, list(argv), request, session, content),
            kept=kept if keeps else None,
            # It lines up where the job it replaced did (#282); one made before #282 kept its place another
            # way, and so does a replacement of it, so nothing moves.
            lined=lined_at(replaced) if keeps and (replaced.kept is None or replaced.lined is not None) else None,
            state=State.QUEUED,
            output=output or "",
        )
        self.store.add_job(job)
        if not keeps:
            self.store.set_meta(f"owed:{session}", json.dumps({"owed": left, "time": now}))
        for j in passed:  # zero-sum within the session: the jobs it went ahead of move back by its estimate
            j.tag += counted
            if j.plain_tag is not None:
                j.plain_tag += counted
        self.store.update_jobs(passed)
        self.paths.job_dir(job.id).mkdir(mode=0o700, parents=True, exist_ok=True)
        if staged is not None:  # it runs this copy of its code, moved into its folder (#172)
            os.rename(staged, self.paths.job_dir(job.id) / "snapshot")
            job.snapshot = json.loads((self.paths.job_dir(job.id) / "snapshot" / snapshot.MANIFEST).read_text())["root"]
            self.store.update_job(job)
        if not job.output:
            job.output = str(self.paths.job_dir(job.id) / "output.log")
            self.store.update_job(job)
        if replaced is not None and replaced.state == State.CANCELLED:
            replaced.reason = f"replaced by job {job.id}"
            self.store.update_job(replaced)
        self._reline(session, folders_only=True)  # its folders take turns at its places (#226): after job's last save
        self.schedule()
        response = self.show(job.id)
        if sizing := self._sizing(job):  # on submit's first line, the one line agents keep (#212)
            response["job"]["sizing"] = sizing
        self._advise(job, response["job"], now)
        if replaced is not None:
            response["replaced"] = replaced.id
            response["kept_place"] = keeps
        # What the same command used before, so the agent can size its next request from it.
        earlier, match = self._earlier(job.cwd, job.argv, session, job.script_hash, lambda j: j.started is not None)
        response["earlier"] = [job_to_dict(j) for j in earlier[:3]]
        response["earlier_match"] = match
        # How the session's recent estimates compared with real run times (#95): feedback only, the
        # estimate is never rescaled.
        ratios = self._estimate_ratios(session, now)
        if len(ratios) >= 5:
            response["estimates"] = {"jobs": len(ratios), "median": statistics.median(ratios)}
        return response

    def _estimate_ratios(self, session: str, now: float) -> list[float]:
        """Run time over estimate, sleep left out, of the session's jobs of the past day that finished well,
        and of those that went past their estimates and ended another way or are still running, at their time
        so far (#387): the long runs that don't finish well would otherwise leave only the short ones."""
        ratios = []
        for state, started, ended, asleep, estimate in self.store.run_times(session, now - 86400):
            if started and ended and estimate and estimate > 0:
                ratio = (ended - started - (asleep or 0.0)) / estimate
                if state == State.DONE or ratio > 1:
                    ratios.append(ratio)
        for job in self.store.jobs([State.RUNNING]):
            if job.session == session and job.started is not None and job.request.time:
                ratio = self._ran(job, now) / job.request.time
                if ratio > 1:
                    ratios.append(ratio)
        return ratios

    def _past_estimates(self, job: Job, any_folder: bool, now: float) -> list[tuple[Job, float]]:
        """Runs like `job` that went past their estimates, each with how long it ran, or has run so far (#387):
        among the OVER_ASK_LOOK newest that ended, however they ended (#351), and those running now. Like it:
        the same script here, or the same command without one, or with `any_folder`, the session's scripts of
        the same file name and content (#229, #389)."""
        script = script_of(job.argv)
        if any_folder:
            name = script_name(job.argv)
            runs = self._in_other_folders(job.session, job.argv, job.script_hash, now, lambda j: True, OVER_ASK_LOOK)
            alike = lambda j: (j.session == job.session and script_of(j.argv) and script_name(j.argv) == name  # noqa: E731
                               and job.script_hash is not None and j.script_hash == job.script_hash)  # fmt: skip
        elif script:
            runs = self.store.earlier_runs_of_script(job.cwd, script, limit=OVER_ASK_LOOK)
            alike = lambda j: j.cwd == job.cwd and script_of(j.argv) == script  # noqa: E731
        else:
            runs = self.store.earlier_runs(job.cwd, job.argv, limit=OVER_ASK_LOOK)
            alike = lambda j: j.cwd == job.cwd and j.argv == job.argv  # noqa: E731
        runs += [j for j in self.store.jobs([State.RUNNING]) if alike(j)]
        timed = [(j, self._ran(j, now)) for j in runs if j.started is not None]
        return [(j, ran) for j, ran in timed if j.request.time and ran > j.request.time]

    def _ran(self, job: Job, now: float) -> float:
        """How long a job that started ran, or has run so far, time asleep left out."""
        return (job.ended or now) - job.started - self._asleep(job)

    def _balance(self, session: str, now: float, running: list[Job]) -> Balance:
        """How the session's running jobs, and those that ended in the past day, ran against their estimates
        (#385). Time asleep doesn't count. Worked out afresh each time, so nothing is carried over."""
        runs = [(ended - started - (asleep or 0.0), estimate, state == State.DONE)
                for state, started, ended, asleep, estimate in self.store.run_times(session, now - OWED_FOR)
                if started and ended]  # fmt: skip
        runs += [(self._ran(j, now), j.request.time, False) for j in running
                 if j.session == session and j.started is not None]  # fmt: skip
        return run_balance(runs)

    def _balanced(
        self, queued: list[Job], running: list[Job], now: float, place: Callable[[Job], float] = lambda j: j.tag
    ) -> tuple[dict[int, float], dict[int, Balance]]:
        """Each waiting job's place in line, moved by its session's balance (#385), and that balance."""
        sessions: dict[str, list[Job]] = {}
        for j in queued:
            sessions.setdefault(j.session, []).append(j)
        places: dict[int, float] = {}
        balances: dict[int, Balance] = {}
        for session, own in sessions.items():
            balance = self._balance(session, now, running)
            places.update(balanced_places(own, balance.seconds, place))
            balances.update((j.id, balance) for j in own)
        return places, balances

    def _add_owed(self, session: str, delta: float, now: float) -> None:
        if delta:
            owed = max(-CREDIT_MAX, self._owed(session, now) + delta)
            self.store.set_meta(f"owed:{session}", json.dumps({"owed": owed, "time": now}))

    def _settle_priority(self, job: Job, now: float) -> None:
        """When a job starts, settle its priority against how long it really waited (#90, #91): debt it
        carried is paid only by waiting, and the rest rolls on to the session's next job; credit for a
        lowered priority counts only as far as it waited; and a boost that passed no other session's
        job costs nothing."""
        if job.owed_settled:
            return
        job.owed_settled = True
        waited = max(0.0, now - job.submitted)
        delta = 0.0
        if job.owed_carried > 0:
            delta += job.owed_carried - min(job.owed_carried, waited)
        if job.owed_left < 0:
            delta += -job.owed_left - min(-job.owed_left, waited)
        if job.owed_left > 0 and not self._passed_another_session(job, now):
            delta -= job.owed_left
        self._add_owed(job.session, delta, now)
        if job.owed_left > 0 and self._passed_a_sibling(job, now):  # its own folder pays it back (#226)
            key = f"owed:{job.session}:{self._place(job.cwd)}"
            owed = json.loads(self.store.get_meta(key) or "{}").get("owed", 0.0) if now - json.loads(
                self.store.get_meta(key) or "{}").get("time", -math.inf) <= OWED_FOR else 0.0  # fmt: skip
            self.store.set_meta(key, json.dumps({"owed": owed + job.owed_left, "time": now}))

    def _passed_a_sibling(self, job: Job, now: float) -> bool:
        """Whether a waiting job of another of the session's folders would, without priorities, have gone
        ahead of this one, which just started (#226)."""
        place = self._place(job.cwd)
        others = [j for j in self.store.jobs([State.QUEUED]) if j.session == job.session and self._place(j.cwd) != place]
        if not others:
            return False
        places = folder_places([*others, job], self._place, self._turn_owed(job.session, now))
        return any(places[j.id][1] < places[job.id][1] for j in others)

    def _passed_another_session(self, job: Job, now: float) -> bool:
        """Whether another session's job is still waiting that, without priorities, would have gone first."""
        others = [j for j in self.store.jobs([State.QUEUED]) if j.session != job.session]
        places, _ = self._balanced([*others, job], self.store.jobs([State.RUNNING]), now, _plain)
        return any((places[j.id], _plain(j)) < (places[job.id], _plain(job)) for j in others)

    def _momentum(self, now: float) -> dict | None:
        """The current momentum grant, if one hasn't run out (#94)."""
        grant = json.loads(self.store.get_meta("momentum") or "null")
        return grant if grant and now < grant["until"] else None

    def momentum(self, req: dict) -> dict:
        """Momentum (#94): for a project working better than expected and held up by another project's
        jobs, after the user's yes. While it lasts, the session's jobs count as a quarter of their
        estimates, with no payback; one project at a time. Actions: show, grant, end."""
        now = self.clock()
        current = self._momentum(now)
        action = req.get("action") or "show"
        if action == "show":
            return {"ok": True, "momentum": current}
        if action == "end":
            self.store.set_meta("momentum", "null")
            if current:
                self._event("momentum", {**current, "ended": now}, now)
            return {"ok": True, "momentum": None}
        session = req.get("session") or "unknown"
        why, seconds = (req.get("why") or "").strip(), req.get("seconds")
        if not why:
            return _rejected("say why in a sentence: what is going better than expected, and that the user agreed")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 60 <= seconds <= MOMENTUM_MAX:
            return _rejected("momentum lasts from a minute to 12 hours")
        if current and current["session"] != session:
            until = time.strftime("%H:%M", time.localtime(current["until"]))
            return _rejected(f"another project already has momentum ({current['label']}, until {until})")
        _, running, queued = self._plan(now)
        mine = [j for j in queued if j.session == session]
        if not mine:
            return _rejected("momentum is for a project held up by others: nothing of yours is waiting")
        if not any(j.session != session for j in running):
            return _rejected("momentum is for a project held up by others: only your own jobs are running")
        grant = {"session": session, "label": req.get("session_label") or session[:4], "granted": now,
                 "until": now + float(seconds), "why": why}  # fmt: skip
        self.store.set_meta("momentum", json.dumps(grant))
        self._event("momentum", grant, now)
        for j in mine:  # its waiting jobs count as a quarter of their estimates from now on
            pull = (1 - MOMENTUM_SHARE) * j.request.time
            j.tag = max(j.submitted, j.tag - pull)
            if j.plain_tag is not None:
                j.plain_tag = max(j.submitted, j.plain_tag - pull)
            j.own_time = max(0.0, (j.own_time if j.own_time is not None else j.request.time) - pull)
            self.store.update_job(j)
        log.info("momentum for %s until %s: %s", grant["label"], time.strftime("%H:%M", time.localtime(grant["until"])), why)
        self.schedule()
        return {"ok": True, "momentum": grant}

    def _hold(self, now: float) -> dict | None:
        """The user's hold on queued jobs, if it hasn't run out (#342)."""
        hold = json.loads(self.store.get_meta("hold") or "null")
        return hold if hold and now < hold["until"] else None

    @staticmethod
    def _on_hold(job: Job, hold: dict | None) -> bool:
        """Whether the hold keeps this queued job waiting: it runs in none of the hold's folders."""
        return hold is not None and not any(_inside(job.cwd, f) for f in hold["folders"])

    def hold(self, req: dict) -> dict:
        """Hold every queued job outside some folders, at the user's request (#342), so one agent's work runs
        first: running jobs finish, and held jobs keep their places and start when the hold ends. Actions:
        show, hold (which replaces the current one), end."""
        now = self.clock()
        current = self._hold(now)
        action = req.get("action") or "show"
        if action == "show":
            return {"ok": True, "hold": current}
        if action == "end":
            self.store.set_meta("hold", "null")
            if current:
                self._event("hold", {**current, "ended": now}, now)
                log.info("hold ended")
            self.schedule()
            return {"ok": True, "hold": None}
        if action != "hold":
            return _rejected(f"unknown hold action {action!r}: show, hold or end")
        folders, why, seconds = req.get("folders"), (req.get("why") or "").strip(), req.get("seconds")
        if not isinstance(folders, list) or not folders or not all(isinstance(f, str) and os.path.isabs(f) for f in folders):
            return _rejected("name the folders whose queued jobs may start, as absolute paths")
        if missing := [f for f in folders if not os.path.isdir(f)]:  # a typo would hold every job, its own too
            return _rejected(f"no folder {missing[0]}")
        if not why:
            return _rejected("say why in a sentence, and that the user asked for it")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 60 <= seconds <= HOLD_MAX:
            return _rejected("a hold lasts from a minute to 24 hours")
        # A job's folder is os.getcwd()'s, symlinks resolved, so the hold's are too.
        hold = {"folders": [os.path.realpath(f) for f in folders], "since": now, "until": now + float(seconds), "why": why}
        self.store.set_meta("hold", json.dumps(hold))
        self._event("hold", hold, now)
        log.info("hold until %s: only queued jobs in %s start: %s",
                 time.strftime("%H:%M", time.localtime(hold["until"])), ", ".join(hold["folders"]), why)  # fmt: skip
        self.schedule()
        return {"ok": True, "hold": hold}

    def _owed(self, session: str, now: float) -> float:
        """What the session's previous job left it (see model.next_owed), if it was within OWED_FOR."""
        entry = json.loads(self.store.get_meta(f"owed:{session}") or "{}")
        return entry.get("owed", 0.0) if now - entry.get("time", -math.inf) <= OWED_FOR else 0.0

    def cancel(self, ids: list[int]) -> dict:
        now = self.clock()
        cancelled, errors, waiting = [], [], {}
        for job_id in ids:
            job = self.store.get_job(job_id)
            if job is None:
                errors.append(f"no job {job_id}")
            elif job.id in waiting:
                errors.append(f"job {job_id} already {State.CANCELLED}")
            elif job.state == State.QUEUED:
                waiting[job.id] = job
                cancelled.append(job_id)
            elif self._cancel_job(job, now):
                cancelled.append(job_id)
            else:
                errors.append(f"job {job_id} already {job.state}")
        self._cancel_waiting(list(waiting.values()), now)
        self.schedule()
        return {"ok": True, "cancelled": cancelled, "errors": errors}

    def _cancel_waiting(self, jobs: list[Job], now: float) -> None:
        """Cancel waiting jobs together (#322): saved in one transaction, and each session lined up once,
        after all of them; one by one, a 62-job cancel held dibs for minutes. The line ends the same: a
        fresh line depends only on the jobs still waiting, and in one folder places only move earlier."""
        for job in jobs:
            job.state, job.ended, job.reason = State.CANCELLED, now, "cancelled"
        self.store.update_jobs(jobs)
        for job in jobs:
            # It never ran: it hands back what it carried and takes back what it left (#90).
            self._add_owed(job.session, job.owed_carried - job.owed_left, now)
            self._notify(job)
        for session in dict.fromkeys(j.session for j in jobs):
            self._reline(session)

    def _reline(self, session: str, folders_only: bool = False) -> None:
        """Line a session's waiting jobs up again by submit()'s rules, in the order they came, behind its
        jobs still waiting only: one that started or was cancelled no longer holds back those after it,
        so a busy session's line can't run hours ahead of the clock (#150). Places only move earlier.
        A session waiting in two or more folders takes the fresh line as its places, which its folders
        then take in turns (#226): the earlier of a job's old and new place would let the session's
        places drift earlier and duplicate, as the turns move them between its jobs. A replacement that kept
        its place lines up where the job it replaced did (#184, #282); one made before #282 keeps the place it
        kept. folders_only: nothing to do for a session in one folder. The jobs whose places changed are
        saved together: a commit each kept dibs from answering while a long line was saved (#318)."""
        own = sorted((j for j in self.store.jobs([State.QUEUED]) if j.session == session), key=lambda j: (lined_at(j), j.id))
        folders = len({self._place(j.cwd) for j in own}) >= 2
        if folders_only and not folders:
            return
        saved = {j.id: (j.tag, j.plain_tag) for j in own}
        lined: list[Job] = []
        new: dict[int, list[float]] = {}  # job id -> [tag, plain tag]
        for j in own:
            counted = j.own_time if j.own_time is not None else j.request.time
            backlog = [new[r.id][1] for r in lined if r.priority >= j.priority]
            start = max([lined_at(j), *backlog])
            for r in lined:  # it goes ahead of the session's lower-priority jobs, which move back by its estimate
                if r.priority < j.priority and new[r.id][1] > start:
                    new[r.id][0] += counted
                    new[r.id][1] += counted
            new[j.id] = [compute_tag(lined_at(j), counted, backlog, j.priority, j.owed_carried),
                         compute_tag(lined_at(j), counted, backlog)]  # fmt: skip
            lined.append(j)
        for j in own:
            tag, plain = new[j.id]
            if not folders:
                tag, plain = min(tag, j.tag), min(plain, j.plain_tag if j.plain_tag is not None else plain)
            elif j.kept is not None and j.lined is None:  # made before #282, lined up at its own submit
                tag, plain = min(tag, j.kept[0]), min(plain, j.kept[1])
            j.tag, j.plain_tag = tag, plain
        self._turns(session, self.clock(), own)
        self.store.update_jobs([j for j in own if (j.tag, j.plain_tag) != saved[j.id]])

    def _turns(self, session: str, now: float, own: list[Job]) -> None:
        """Hand a session's places in line to its waiting jobs, own, in the order its folders take turns
        (#226): a coding agent's subagents share its session id, and one subagent's batch held its
        siblings' jobs back for hours. The places stay the session's, so no other session's job moves;
        and with one folder waiting, the order is the one the places were made in. Sets their places
        only: the caller saves them."""
        if len({self._place(j.cwd) for j in own}) < 2:
            return
        places = folder_places(own, self._place, self._turn_owed(session, now))
        order = sorted(own, key=lambda j: (places[j.id][0], lined_at(j), j.id))
        slots = sorted((j.tag, j.plain_tag if j.plain_tag is not None else j.tag) for j in own)
        for j, (tag, plain) in zip(order, slots):
            j.tag, j.plain_tag = max(tag, lined_at(j)), max(plain, lined_at(j))  # never ahead of its own submit (#282)

    def _turn_owed(self, session: str, now: float) -> dict[str, float]:
        """What each of the session's folders owes for boosts that passed a sibling's job (#226), by folder;
        as a session's debt, it lapses after OWED_FOR."""
        prefix = f"owed:{session}:"
        return {key[len(prefix):]: entry["owed"] for key, value in self.store.meta_items(prefix)
                if now - (entry := json.loads(value)).get("time", -math.inf) <= OWED_FOR}  # fmt: skip

    def _cancel_job(self, job: Job, now: float, in_place: bool = False) -> bool:
        """Cancel one job without scheduling: a queued one ends now, a running one is asked to stop.
        in_place: a replacement takes its place in line and its debts (#184), so nothing else moves.
        False if it had already ended."""
        if job.state == State.QUEUED:
            job.state, job.ended, job.reason = State.CANCELLED, now, "cancelled"
            self.store.update_job(job)
            if not in_place:
                # It never ran: it hands back what it carried and takes back what it left (#90).
                self._add_owed(job.session, job.owed_carried - job.owed_left, now)
            self._notify(job)
            if not in_place:
                self._reline(job.session)
            return True
        if job.state == State.RUNNING:
            if job.cancel_requested is None:
                job.cancel_requested = now
                self.store.update_job(job)
            self._push_stop(job, now)
            return True
        return False

    def show(self, job_id: int) -> dict:
        job = self.store.get_job(job_id)
        if job is None:
            return {"ok": False, "code": "not_found", "error": f"no job {job_id}"}
        now = self.clock()
        current, _, _ = self._plan(now)
        return {"ok": True, "now": now, "job": self._view(job, now, current)}

    def snapshot(self, *, include_finished: bool = False, session: str | None = None) -> dict:
        now = self.clock()
        current, running, queued = self._plan(now)
        position = {p.job_id: p.position for p in current.predictions.values()}
        jobs = sorted(running, key=lambda j: (j.started or 0, j.id))
        jobs += sorted(queued, key=lambda j: position.get(j.id, math.inf))
        if include_finished:
            recent = self.store.finished_since(now - RECENT)
            jobs += sorted(recent, key=lambda j: (j.ended or 0, j.id))
        if session is not None:
            jobs = [j for j in jobs if j.session == session]
        stopped = [e for e in self.store.events(now - STOPS_SHOWN) if e["kind"] == "stop"]
        return {
            "ok": True,
            "now": now,
            "jobs": [self._view(j, now, current) for j in jobs],
            "capacity": self._capacity(),
            "guard": {"mode": self.config.guard, "stopped": stopped, "outside": self.outside},
            "momentum": self._momentum(now),
            "hold": self._hold(now),  # #342
            # What programs outside dibs use, for dibs top (#120); the RAM is what _plan just subtracted.
            "outside": {"cpus": self._outside_cpu, "mem": self._shown_outside_mem, "vram": dict(self._outside_vram)},
            "load": {"every": LOAD_EVERY, "cores": self._load_history()},
            "cpu_cap": procs.cpu_cap(),  # only read, for dibs top (#179)
            "heat": {k: v for k, v in self._heat.items() if k != "at"},  # #278
            # What holds the RAM in use outside dibs, and files in a RAM-backed /tmp (#164).
            "disk": self._disk_line,
            "outside_holders": self._ram_holders(now)[0],
            "swap": self._swap_shown(),
            "tmp_files": self._ram_holders(now)[1],
        }

    def info(self) -> dict:
        return {
            "ok": True,
            "version": __version__,
            "build": build_id(),
            "pid": os.getpid(),
            "capacity": self._capacity(),
            "enforcement": {
                "cpu_pinning": hasattr(os, "sched_setaffinity"),
                "ram_cap": self.use_systemd,
                "vram_watch": self._sees_processes and bool(self.capacity.gpus),
                "guard": self.config.guard,
            },
            "gpu_backend": self.backend.name,
            "paths": {
                "config": str(self.paths.config_file),
                "state": str(self.paths.state_dir),
                "socket": str(self.paths.socket),
            },
        }

    # Serving ------------------------------------------------------------------------------------

    async def serve(self) -> None:
        """Answer requests on the socket and tick every second, until shutdown or SIGTERM/SIGINT."""
        loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except (NotImplementedError, RuntimeError, ValueError):
                pass  # not the main thread (tests)
        self.on_finished(lambda job: [event.set() for event in list(self._wake)])
        ensure_dirs(self.paths)
        if os.path.lexists(self.paths.socket):
            os.unlink(self.paths.socket)  # stale: we hold the lock, so nobody else serves it
        clients: set[asyncio.Task] = set()

        async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            clients.add(asyncio.current_task())
            try:
                while line := await reader.readline():
                    try:
                        request = json.loads(line)
                    except ValueError:
                        response = {"ok": False, "code": "bad_request", "error": "requests are JSON lines"}
                    else:
                        if request.get("op") == "hook" and _peer_closed(writer):
                            break  # its client gave up waiting: taking its messages now would lose them (#333)
                        response = await self.handle(request)
                    writer.write(json.dumps(response).encode() + b"\n")
                    await writer.drain()
            except (ConnectionError, asyncio.CancelledError):
                pass
            finally:
                clients.discard(asyncio.current_task())
                writer.close()

        server = await asyncio.start_unix_server(client, path=str(self.paths.socket), limit=16 * 1024 * 1024)
        os.chmod(self.paths.socket, 0o600)
        ticker = asyncio.create_task(self._tick_forever())
        try:
            await self._stop.wait()
        finally:
            ticker.cancel()
            server.close()
            for task in list(clients):
                task.cancel()
            try:
                await asyncio.wait_for(server.wait_closed(), 2)
            except asyncio.TimeoutError:
                pass
            if os.path.lexists(self.paths.socket):
                os.unlink(self.paths.socket)
            log.info("stopped")

    async def _tick_forever(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:
                log.exception("tick failed")
            await asyncio.sleep(1.0)

    async def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op not in ("ping", "shutdown") and request.get("build") != build_id():
            return {"ok": False, "code": "build_mismatch", "build": build_id()}
        try:
            if op == "ping":
                return {"ok": True, "build": build_id(), "pid": os.getpid()}
            if op == "submit":
                return self.submit(request)
            if op == "queue":
                return self.snapshot(include_finished=bool(request.get("all")), session=request.get("session"))
            if op == "show":
                return self.show(int(request["id"]))
            if op == "cancel":
                return self.cancel([int(i) for i in request["ids"]])
            if op == "wait":
                return await self._wait([int(i) for i in request["ids"]], request.get("timeout"))
            if op == "info":
                return self.info()
            if op == "notices":
                return self.notices(str(request["session"]), self.clock(), request.get("seen") or (),
                                    at_submit=bool(request.get("at_submit")), cwd=request.get("cwd"))  # fmt: skip
            if op == "hook":
                return self.hook(str(request["session"]), self.clock())
            if op == "seen":
                self._mark_seen(str(request["session"]), request.get("ids") or (), self.clock())
                return {"ok": True}
            if op == "momentum":
                return self.momentum(request)
            if op == "hold":
                return self.hold(request)
            if op == "shutdown":
                if self._stop is not None:
                    self._stop.set()
                return {"ok": True}
            return {"ok": False, "code": "bad_request", "error": f"unknown request {op!r}"}
        except (KeyError, TypeError, ValueError) as e:
            return {"ok": False, "code": "bad_request", "error": f"bad {op} request: {e}"}
        except Exception as e:
            log.exception("request %s failed", op)
            return {"ok": False, "code": "error", "error": str(e)}

    async def _wait(self, ids: list[int], timeout: float | None) -> dict:
        for job_id in ids:
            if self.store.get_job(job_id) is None:
                return {"ok": False, "code": "not_found", "error": f"no job {job_id}"}
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            jobs = [self.store.get_job(i) for i in ids]
            done = all(j.state in TERMINAL for j in jobs)
            left = None if deadline is None else deadline - time.monotonic()
            if done or (left is not None and left <= 0):
                views = [self.show(i)["job"] for i in ids]
                return {"ok": True, "jobs": views, "timed_out": not done}
            event = asyncio.Event()
            self._wake.add(event)
            try:
                await asyncio.wait_for(event.wait(), WAIT_RECHECK if left is None else min(left, WAIT_RECHECK))
            except asyncio.TimeoutError:
                pass
            finally:
                self._wake.discard(event)

    # Scheduling ---------------------------------------------------------------------------------

    def _plan(self, now: float) -> tuple[Plan, list[Job], list[Job]]:
        running = self.store.jobs([State.RUNNING])
        queued = self.store.jobs([State.QUEUED])
        hold = self._hold(now)  # held jobs aren't planned: they neither start nor hold back the rest (#342)
        disk_held = self._disk_holds(queued, now)  # nor those of a session filling a low disk (#378)
        borrowing = self._borrowing()
        outside_mem = self._shown_outside_mem = self._outside_mem(now, running)  # dibs top draws it (#120)
        planned = {j.id: self._planned_mem(j, now) for j in running} if borrowing else {}
        # Planning by use bets RAM running jobs reserved but aren't using. A job started on it leaves the
        # machine its reserve (#255); one that fits in RAM nobody reserved starts as before.
        bet = sum(_limit(j) - planned[j.id] for j in running) if borrowing else 0
        capacity = replace(self.capacity, mem=self.capacity.mem - min(self.config.ram_reserve, bet))
        places, self._balances = self._balanced(queued, running, now)
        current = plan(
            capacity,
            # A job's estimate is of its running time, so the time the machine slept moves its start on.
            # A job that borrows VRAM (#88) counts at what it has used, so nothing starts into it.
            # A job that grew past its RAM reservation counts at its raised limit, so nothing starts into
            # RAM it may yet use (#155).
            # Programs a job started that left its scope count on top, its limit not holding them (#265).
            [Running(j.id, _holding(j, (planned[j.id] if borrowing else _limit(j)) + self._escaped_recent(j, now),
                                    self._young_vram(j, now), self._igpu_busy.get(j.id, 0.0) >= IGPU_HOLDS),
                     tuple(j.cpu_ids), tuple(j.gpu_ids), (j.started or now) + self._asleep(j), j.history_longest)
             for j in running],
            # A job that asks for less GPU memory than its command's earlier runs held is planned at what
            # they held: nothing holds a job that renders to its reservation (#173, #183).
            [Queued(j.id, replace(j.request, vram=j.history_vram), places[j.id], j.submitted, asked_vram=j.request.vram, line=j.tag,
                    held_by=(j.history_vram_elsewhere, script_name(j.argv)) if j.history_vram_elsewhere else None)
             if j.history_vram and j.request.gpus and j.history_vram > j.request.vram
             else Queued(j.id, j.request, places[j.id], j.submitted, line=j.tag) for j in queued if not (self._on_hold(j, hold) or j.id in disk_held)],
            now,
            outside_mem=outside_mem,
            outside_top=(lambda h: (h[0]["name"], h[0]["ram"]) if h else None)(self._ram_holders(now)[0]),
            outside_vram=self._planned_outside_vram(),
        )
        self._moved = {j.id: places[j.id] - j.tag for j in queued}
        return current, running, queued

    def _ram_holders(self, now: float) -> tuple[list[dict], int | None]:
        """What holds RAM outside dibs, per app or terminal pane, and what files in a RAM-backed /tmp take,
        read every HOLDERS_EVERY seconds (#164)."""
        if now - self._holders[0] >= HOLDERS_EVERY:
            try:
                escaped = {cg.rsplit("/", 1)[-1] for cg in self._escaped_scopes}  # the jobs' own (#269)
                holders = procs.outside_holders(minimum=max(GiB, self.capacity.mem // 30), skip=escaped)
            except OSError:
                holders = []
            self._holders = (now, holders, procs.tmp_files())
        return self._holders[1], self._holders[2]

    def _history_vram(self, cwd: str, argv: list[str], request: Request, session: str,
                      content: str | None) -> tuple[int | None, int | None]:  # fmt: skip
        """The most GPU memory earlier runs of the same command here (or the same script) held, at most a
        GPU's worth, for a job that asks for a GPU (#183); None for one that doesn't. With it, the run that
        held that much, when it ran in another folder (#389)."""
        if not request.gpus:
            return None, None
        runs, match = self._earlier(cwd, argv, session, content, _held_vram)
        top = max(runs, key=lambda j: j.peak_vram, default=None)
        most = min(top.peak_vram if top else 0, max((g.vram for g in self.capacity.gpus), default=0)) or None
        return most, top.id if most and match == "session" else None

    def _young_vram(self, job: Job, now: float) -> int | None:
        """What a running job's command's earlier runs held on the GPU, for its first ten minutes, while its
        own use may not show yet (#183)."""
        ran = now - (job.started or now) - self._asleep(job)
        return job.history_vram if job.history_vram and ran < YOUNG else None

    def _history_mem(self, cwd: str, argv: list[str], session: str, content: str | None) -> int | None:
        """The peak RAM of earlier runs of the same command here (or the same script) that show what it
        needs (#280), if any."""
        runs, _ = self._earlier(cwd, argv, session, content, _shows_ram)
        return max((j.peak_mem for j in runs), default=None)

    def _history_longest(self, cwd: str, argv: list[str], request: Request, session: str,
                         content: str | None) -> float | None:  # fmt: skip
        """The longest of the earlier runs like this job, by its own running time (sleep left out): the same
        script with the same estimate, when there are LONGEST_RUNS or more (#227); None otherwise."""
        def alike(j: Job) -> bool:
            return j.state == State.DONE and j.started is not None and j.ended is not None and j.request.time == request.time

        runs, _ = self._earlier(cwd, argv, session, content, alike, limit=12)
        took = [j.ended - j.started - (j.asleep or 0.0) for j in runs]
        return max(took) if len(took) >= LONGEST_RUNS else None

    def _sizing(self, job: Job) -> dict | None:
        """When the job's last ADVISE_RUNS or more runs say its RAM request could be a quarter smaller or more:
        {"runs", "peak", "suggest"}, where suggest is their peak plus a quarter (#212). Only runs that show
        what the command needs count (#280). None after a try with less failed at start (#420)."""
        runs, match = self._earlier(job.cwd, job.argv, job.session, job.script_hash, _shows_ram)
        if len(runs) < ADVISE_RUNS:
            return None
        peak = max(j.peak_mem for j in runs)
        suggest = suggest_mem(peak)
        if suggest > job.request.mem * 0.75:
            return None
        if self._tried_less(job):
            return None
        sizing = {"runs": len(runs), "peak": peak, "suggest": suggest}
        if match == "session":  # runs in the session's other folders: its advice says which (#389)
            sizing["elsewhere"] = [j.id for j in runs]
        return sizing

    def _tried_less(self, job: Job) -> bool:
        """Whether a run of the job's command or script that asked for less RAM failed on its own within
        SHOWS_AFTER of starting, in the last TRIED_LESS_AGE (#420). A script may refuse to start under some
        --mem, by a check of its own, whatever its runs peaked at: advice to ask for less would fail it too."""
        return self.store.tried_less(job.cwd, job.argv, job.session, job.request.mem, self.clock() - TRIED_LESS_AGE,
                                     SHOWS_AFTER)  # fmt: skip

    def _earlier(self, cwd: str, argv: list[str], session: str, content: str | None, keep,
                 limit: int = 6) -> tuple[list[Job], str]:  # fmt: skip
        """Earlier runs to size a job from, newest first, and what they match: runs of the same command
        here ("command"), else of the same script here with other arguments ("script"), else the
        session's recent runs, in any folder, of a script of the same file name and the same content
        ("session"), since agents submit from fresh copies of their code (#229, #389). Only runs `keep` accepts count, and the newest `limit`
        of those are taken, however many it refuses in between (#406)."""
        runs = self.store.earlier_runs(cwd, argv, limit=limit, keep=keep)
        if runs:
            return runs, "command"
        script = script_of(argv)
        if script:
            runs = self.store.earlier_runs_of_script(cwd, script, limit=limit, keep=keep)
            if runs:
                return runs, "script"
            runs = self._in_other_folders(session, argv, content, self.clock(), keep, limit)
            if runs:
                return runs, "session"
        return [], "command"

    def _in_other_folders(self, session: str, argv: list[str], content: str | None, now: float, keep,
                          limit: int) -> list[Job]:  # fmt: skip
        """The session's recent runs, in any folder, of a script of this file name whose content was this one's.
        A short name reused for another script doesn't match (#389), nor does a run or a job without a record."""
        if content is None:
            return []
        return self.store.earlier_runs_in_session(session, script_name(argv), now - SESSION_RUNS_AGE, limit=limit,
                                                  keep=lambda j: j.script_hash == content and keep(j))  # fmt: skip

    def _borrowing(self) -> bool:
        """Whether jobs may start on RAM other jobs reserved but aren't using (#86): unless switched off,
        and not while the machine is short of memory."""
        return self.config.borrow_ram and self._machine_pressure() < PRESSURE_LIMIT

    def _machine_pressure(self) -> float:
        """The machine's memory pressure (PSI some avg10), less what a job pressing its own limit explains
        (#257): its processes waiting on its own swap aren't the machine running short, and mustn't stop
        other jobs starting, growing or running."""
        return max(0.0, self.pressure() - max((some for some, _ in self._pressing.values()), default=0.0))

    def _planned_mem(self, job: Job, now: float) -> int:
        """What a running job counts as holding when RAM is planned by use (#86): the most it used over
        the last RECENT_PEAK, with no margin and never past its limit, so the machine fills with what
        jobs really use, keeping only its reserve (#255). Until dibs has watched it that long (after a
        restart), its peak so far. For its first ten minutes, while it may still be growing, a job counts
        at least at half of what its earlier runs held, or of its request when there were none (#266):
        most young jobs never reach that much. It counts whole once it grew past its request, or while
        dibs can't see what it holds; an exclusive job always counts whole."""
        if job.request.exclusive:
            return _limit(job)
        ran = now - (job.started or now) - self._asleep(job)
        samples = self._recent_held.get(job.id) or ()
        if ran < YOUNG and not job.history_mem and (not samples or _limit(job) > job.request.mem):
            return _limit(job)  # it already grew, or dibs can't see it: its whole limit
        recent = max((held for t, held in samples if t >= now - RECENT_PEAK), default=0)
        since = self._watching.get(job.id)
        watched = since is not None and (now - since >= RECENT_PEAK or since - (job.started or since) <= SEEN_FROM_START)
        if not watched:  # dibs (re)started while it ran: what it used before counts too
            recent = max(recent, job.peak_mem or 0)
        if ran < YOUNG:  # still young: half of what earlier runs held, or of its request (#266)
            expected = job.history_mem or job.request.mem
            recent = max(recent, expected // 2 if samples else expected)
        return min(_limit(job), recent) if recent else _limit(job)

    def _outside_mem(self, now: float, running: list[Job]) -> int:
        """RAM in use outside dibs jobs that eats into what dibs hands out, as its peak over the last
        OUTSIDE_WINDOW seconds, so a job doesn't start into RAM a busy program let go of for a moment.
        A job whose memory dibs can't see counts as holding its whole reservation. What the jobs hold
        is taken off as its peak over the last JOBS_RAM_WINDOW seconds: the machine can still count
        memory a job let go of, or a job that just ended, as in use for a moment, and one sample
        taken then would otherwise count it as outside dibs for the whole OUTSIDE_WINDOW (#72)."""
        if not self._outside or now - self._outside[-1][0] >= 1.0:
            info = self._meminfo()
            if info is not None:
                total, used = info
                jobs = 0
                for job in running:
                    held = self._memory_in_use(job)
                    jobs += held[0] if held is not None else job.request.mem
                    jobs += self._escaped.get(job.id, 0)  # programs it started that left its scope (#265)
                self._jobs_held.append((now, jobs))
                while self._jobs_held[0][0] < now - JOBS_RAM_WINDOW:
                    self._jobs_held.popleft()
                jobs = max(held for _, held in self._jobs_held)
                self._outside.append((now, max(0, used - jobs), total))
        while self._outside and self._outside[0][0] < now - OUTSIDE_WINDOW:
            self._outside.popleft()
        if not self._outside:
            return 0
        total = self._outside[-1][2]
        return max(0, max(outside for _, outside, _ in self._outside) - (total - self.capacity.mem))

    def _note_kept_vram(self, now: float, held: dict[int, int]) -> None:
        self._kept_vram.append((now, held))
        while len(self._kept_vram) > 1 and self._kept_vram[0][0] < now - OUTSIDE_WINDOW:
            self._kept_vram.popleft()

    def _planned_outside_vram(self) -> dict[int, int]:
        """GPU memory held outside dibs, by programs it won't stop, that eats into what dibs hands out on
        each GPU (#384): like RAM, its peak over the last OUTSIDE_WINDOW seconds."""
        planned = {}
        for g in self.capacity.gpus:
            peak = max((held.get(g.index, 0) for _, held in self._kept_vram), default=0)
            planned[g.index] = max(0, peak - (self._gpu_size.get(g.index, g.vram) - g.vram))
        return planned

    def _beside_all(self, request: Request, gpu_ids: Sequence[int]) -> int:
        """What a job asking for all the VRAM doesn't get of each of its GPUs, being what programs outside
        dibs keep there (#384); 0 for one asking for a size."""
        if not asks_all_vram(request, self.capacity):
            return 0
        kept = self._planned_outside_vram()
        return max((kept.get(g, 0) for g in gpu_ids), default=0)

    def schedule(self) -> None:
        """Start every queued job the plan says can start now: none while jobs are paused for a sleep, whose
        GPU memory sits in their RAM until the wake (#293)."""
        if self.suspend is not None and self.suspend.paused_jobs():
            return
        now = self.clock()
        current, running, queued = self._plan(now)
        by_id = {j.id: j for j in queued}
        started: set[str] = set()
        # RAM nobody has reserved: a job that needs more starts on RAM other jobs reserved but aren't
        # using, as a borrower (#86), which a job retried after the machine ran out may not do. Any
        # job may borrow (#148): --retry decides whether one dibs has to stop runs again.
        unreserved = self.capacity.mem - self._outside_mem(now, running) - sum(_limit(j) + self._escaped_recent(j, now) for j in running)
        spare, keep = self._spare(running, launch=True)  # for headroom at launch (#249)
        # Headroom out and unused: running jobs', and what this pass gives. With borrowing off, a launch's step
        # comes only from RAM nobody reserved, and none of that is free for it either (#339).
        given = sum(j.hard_limit - _limit(j) for j in running if j.hard_limit and j.hard_limit > _limit(j))
        for start in current.starts:
            job = by_id[start.job_id]
            borrowed = job.request.mem > unreserved
            if borrowed and job.no_borrow:
                continue
            unreserved -= job.request.mem
            # While the machine has RAM free, its hard limit sits a step above its request, which the plan
            # still counts: a fast jump past the request is caught at dibs's next look (#249). With borrowing
            # off, only while nobody has reserved that RAM either (#339). What starts in this pass, and what
            # it's given, comes off the free RAM first, so grants don't compound.
            spare -= job.request.mem
            step = max(GiB, int(job.request.mem * GROW_SHARE))
            room = spare if self.config.borrow_ram else min(spare, unreserved - given)
            job.hard_limit = None
            if not (job.request.exclusive or job.no_borrow or borrowed) and _room_for(step, room, keep):
                job.hard_limit, spare, given = job.request.mem + step, spare - step, given + step
            job.borrowed_ram = borrowed
            job.cpu_ids, job.gpu_ids = list(start.cpu_ids), list(start.gpu_ids)
            job.vram_beside = self._beside_all(job.request, job.gpu_ids)
            job.started, job.state = now, State.RUNNING
            started.add(job.session)  # it left the queue, launched or not
            job.sleep_at_start = self.slept()
            self._settle_priority(job, now)
            self.store.update_job(job)
            try:
                job.shim_pid, job.shim_ticks, job.unit = launcher.launch(
                    job, self.paths, use_systemd=self.use_systemd, vendor=getattr(self.backend, "vendor", "nvidia"),
                    huge_pages=self.config.huge_pages, mem_limit=job.hard_limit,
                    swap_limit=swap_limit(job),  # #257
                )
            except Exception as e:  # anything that stops the launch fails this job, not the daemon
                job.state, job.ended, job.exit_code = State.FAILED, now, 127
                job.reason = f"couldn't start: {e}"
                self.store.update_job(job)
                self._notify(job)
                continue
            self.store.update_job(job)
        for session in started:  # the jobs that lined up behind the ones that started move up (#150)
            self._reline(session)

    def tick(self) -> None:
        """Called about once a second: notice finished jobs, push stops along, start what can start. A slow
        pass is logged: the relief of a memory shortage needs it to keep up (#191). One still running after
        STUCK_PASS writes every thread's stack to daemon.log, so a stall names the call it's stuck in (#327):
        while a pass runs, dibs answers no command."""
        began = time.monotonic()
        stacks = self._arm_stacks()
        try:
            self._tick()
        finally:
            if stacks is not None:
                faulthandler.cancel_dump_traceback_later()
                stacks.close()
            took = time.monotonic() - began
            now = self.clock()
            self._passes.append((now, took))
            while self._passes and self._passes[0][0] < now - SHORTAGE_LOG_EVERY:
                self._passes.popleft()
            if took >= SLOW_PASS:
                log.info("a pass took %.1f s", took)

    def _arm_stacks(self):
        """The log file a stuck pass's stacks go to, with the dump armed; None if it can't be opened. Opened at
        each pass, so the log's rotation can't leave it writing to the old file."""
        try:
            stacks = open(self.paths.daemon_log, "a")
        except OSError:
            return None
        faulthandler.dump_traceback_later(STUCK_PASS, file=stacks)
        return stacks

    def _tick(self) -> None:
        now = self.clock()
        launcher.reap()
        for job in self.store.jobs([State.RUNNING]):
            result = launcher.read_exit(self.paths, job.id)
            if result is None and not (job.shim_pid and procs.alive(job.shim_pid, job.shim_ticks)):
                result = launcher.read_exit(self.paths, job.id)  # it may have just been written
                if result is None:
                    self._lose(job, now, "lost: its launcher exited without reporting" + self._shim_said(job))
                    continue
            if result is not None:
                self._finish(job, result, now)
            else:
                self._push_stop(job, now)
        self._watch_memory()
        self._stop_thrashing(now)
        self._stop_ram_killed(now)
        self._relieve_shortage(now)
        self._watch_beside(now)
        self._watch_gpus(now)
        self.schedule()
        self._grow(now)  # after starting what can start: growth takes only RAM left unreserved
        self._tell_grown(now)
        self._tell_overrun(now)
        self._tell_unused(now)
        for watch in (self._watch_outside_cpu, self._watch_load, self._watch_heat, self._watch_panes, self._watch_disk):  # only shown, after scheduling
            try:
                watch(now)
            except Exception:
                if watch.__name__ not in self._display_failed:
                    self._display_failed.add(watch.__name__)
                    log.exception("%s failed; dibs top won't show it", watch.__name__)
        if now - self._last_retention >= RETENTION_EVERY:
            self._retention(now)
        if now - self._last_alive >= ALIVE_EVERY:
            self._last_alive = now
            self.store.set_meta("alive", json.dumps({"time": now, "slept": self.slept(), "boot": procs.boot_id()}))

    def recover(self) -> None:
        """After a (re)start: finish jobs that ended meanwhile, adopt the ones still running."""
        now = self.clock()
        for session in {j.session for j in self.store.jobs([State.QUEUED])}:
            self._reline(session)  # places an older dibs set, before #150, stay until a job starts
        # The daemon's last note before it stopped; on another boot, the machine restarted since.
        alive = json.loads(self.store.get_meta("alive") or "{}")
        rebooted = bool(alive) and alive.get("boot") != procs.boot_id()
        for job in self.store.jobs([State.RUNNING]):
            result = launcher.read_exit(self.paths, job.id)
            if (result is not None and rebooted and result.get("exit_code") in (143, 137) and not result.get("oom_killed")
                    and job.stop_reason is None and job.cancel_requested is None):  # fmt: skip
                result = None  # the shutdown's signal ended it, and its launcher reported that in time (#400)
            if result is not None:
                self._finish(job, result, now)
            elif job.shim_pid is None and (found := self._find_launcher(job)):
                # dibs died between saving the job as running and recording its launcher.
                job.shim_pid, job.shim_ticks, job.unit = found
                self.store.update_job(job)
            elif not (job.shim_pid and procs.alive(job.shim_pid, job.shim_ticks)) and rebooted:
                # It died with the old boot, after dibs last saw it; the count of time asleep restarted
                # at boot, so what it slept is taken from that note.
                slept = max(0.0, alive["slept"] - job.sleep_at_start) if job.sleep_at_start is not None else 0.0
                ended = max(alive["time"], job.started or alive["time"])
                if job.retry and len(job.attempts) < MAX_RETRIES:
                    job.ended, job.asleep = ended, slept
                    self._retry(job, "lost: the machine restarted while it ran; retrying", job.request)
                else:
                    self._lose(job, ended, "lost: the machine restarted while it ran", asleep=slept)
            elif not (job.shim_pid and procs.alive(job.shim_pid, job.shim_ticks)):
                self._lose(job, now, "lost: its process ended while dibs was not running")
        launcher.sweep_job_tmps(self.paths, keep={j.id for j in self.store.jobs([State.RUNNING])})

    def _find_launcher(self, job: Job) -> tuple[int, int | None, str | None] | None:
        """The live launcher of a job whose pid was never recorded, found by its command line
        (`python -m dibs.shim JOB_DIR`), with its systemd unit if it runs in one."""
        job_dir = str(self.paths.job_dir(job.id))
        unit = launcher.unit_name(self.paths.instance, job.id)
        for name in os.listdir("/proc"):
            if name.isdigit() and (procs.cmdline(int(name)) or [])[-3:] == ["-m", "dibs.shim", job_dir]:
                pid = int(name)
                if procs.alive(pid):
                    in_unit = (procs.cgroup(pid) or "").endswith(f"/{unit}.scope")
                    return pid, procs.start_ticks(pid), unit if in_unit else None
        return None

    # Watching memory and the GPUs ----------------------------------------------------------------

    def _memory_in_use(self, job: Job) -> tuple[int, int, tuple[int, int]] | None:
        """What a running job holds (anon + shmem), the shmem part of it and how much of that part its
        processes had mapped (procs.memory_in_use), read from its own scope; None if dibs can't see it."""
        cg = self._scope_of(job)
        return procs.memory_in_use(cg) if cg else None

    def _scope_of(self, job: Job) -> str | None:
        """The cgroup of a running job's own scope, or None if dibs can't see it."""
        if not (job.unit and job.shim_pid):
            return None
        cg = procs.cgroup(job.shim_pid)
        return cg if cg and cg.endswith(f"/{job.unit}.scope") else None

    def _watch_memory(self) -> None:
        """Keep each running job's peak of memory in use (anon + shmem), read from its own scope.
        memory.peak also counts file cache, so a job that wrote big files looked as if it had filled
        its reservation. Also what it holds in swap, which the plan counts with it, so pages the kernel
        moved there don't look like free RAM, and how much a job at its own limit waits on memory (#257)."""
        self._held, self._swap, self._at_limit, self._pressing = {}, {}, set(), {}  # this tick's samples only
        self._swap_cached = {}
        now = self.clock()
        running = self.store.jobs([State.RUNNING])
        for gone in set(self._recent_held) - {j.id for j in running}:
            del self._recent_held[gone]
            self._watching.pop(gone, None)
        for gone in set(self._thrash_since) - {j.id for j in running}:
            del self._thrash_since[gone]
        for gone in set(self._limit_hits) - {j.id for j in running}:
            del self._limit_hits[gone]
        self._watch_escaped(running, now)
        self._watch_igpu(running, now)
        paused = self.suspend.paused_jobs() if self.suspend is not None else set()
        for job in running:
            if job.id in paused:  # its GPU memory sits in its RAM until the wake: not what it needs (#293)
                continue
            held = self._memory_in_use(job)
            cg = self._scope_of(job)
            swap = (procs.swap_in_use(cg) or 0) if cg else 0
            stall = None
            if held is not None:
                self._held[job.id], self._swap[job.id] = held[0], swap
                self._swap_cached[job.id] = procs.swap_cached(cg) if cg and swap else 0
                self._watching.setdefault(job.id, now)
                samples = self._recent_held.setdefault(job.id, deque())
                samples.append((now, held[0] + swap))
                while samples[0][0] < now - RECENT_PEAK:
                    samples.popleft()
                if _at_own_limit(job, held[0]):
                    self._at_limit.add(job.id)
            hits = procs.limit_hits(cg) if cg else None
            last = self._limit_hits.get(job.id)
            if hits is not None:
                self._limit_hits[job.id] = hits
            # Waiting on memory while its own memory fills its limit and it reaches the limit again and
            # again, spilling into swap and back: its sizing, not the machine running short, which takes
            # pages from every job. A job whose count rises only as its file cache is dropped, its own
            # memory well under its limit, isn't spilling (#261).
            if hits is not None and last is not None and hits > last and job.id in self._at_limit:
                stall = procs.memory_stall(cg)
                if stall is not None:
                    self._pressing[job.id] = stall
            if stall is not None and stall[1] >= THRASH_PRESSURE:
                self._thrash_since.setdefault(job.id, now)
            else:
                self._thrash_since.pop(job.id, None)
            changed = False
            if held is not None and (job.peak_mem is None or held[0] > job.peak_mem):
                job.peak_mem, job.peak_shmem, mapped = held
                job.peak_shmem_mapped = list(mapped)
                changed = True
            if swap > (job.peak_swap or 0):
                job.peak_swap, changed = swap, True
            if changed:
                self.store.update_job(job)

    def _watch_escaped(self, running: list[Job], now: float) -> None:
        """What programs a job started hold after leaving its scope (#265): snapd moves a snap app, such
        as Chromium or its chromedriver, into a scope of its own, where the job's --mem doesn't hold it.
        They count as the job's RAM, not as RAM in use outside dibs, and its session is told once."""
        ids = {j.id for j in running}
        for gone in set(self._recent_escaped) - ids:
            del self._recent_escaped[gone]
        if now - self._escaped_looked >= HOLDERS_EVERY:
            self._escaped_looked = now
            self._escaped_scopes = self._find_escaped(running)
        held: dict[int, int] = {}
        names: dict[int, set[str]] = {}
        for cg, job_id in self._escaped_scopes.items():
            if job_id not in ids or not procs.cgroup_pids(cg):
                continue
            ram = procs.memory_in_use(cg)
            if ram is not None:
                held[job_id] = held.get(job_id, 0) + ram[0] + (procs.swap_in_use(cg) or 0)
                names.setdefault(job_id, set()).add(re.sub(r"-[0-9a-f]+(-[0-9a-f]+)*$", "", cg.rsplit("/", 1)[-1].removesuffix(".scope")))
        self._escaped = held
        for job in running:
            samples = self._recent_escaped.setdefault(job.id, deque())
            samples.append((now, held.get(job.id, 0)))
            while samples[0][0] < now - RECENT_PEAK:
                samples.popleft()
            if held.get(job.id, 0) > (job.peak_escaped or 0):
                job.peak_escaped = held[job.id]
                self.store.update_job(job)
            if held.get(job.id, 0) >= ESCAPED_TELL and not job.escaped_told:
                self._tell_escaped(job, held[job.id], sorted(names[job.id]), now)

    def _watch_igpu(self, running: list[Job], now: float) -> None:
        """How busy each job keeps the integrated GPU (#274), every HOLDERS_EVERY: its busiest engine's
        share of the time since the last look, from its processes' DRM clients (programs it started that
        left its scope count too, #265)."""
        if self.igpu is None or now - self._igpu_looked < HOLDERS_EVERY:
            return
        self._igpu_looked = now
        busy: dict[int, float] = {}
        seen: dict[str, tuple[float, dict[str, int]]] = {}
        for job in running:
            scopes = [cg for cg in [self._scope_of(job)] if cg] + [cg for cg, j in self._escaped_scopes.items() if j == job.id]
            pids = [pid for cg in scopes for pid in procs.cgroup_pids(cg)]
            ran: dict[str, int] = {}
            for client, engines in procs.drm_clients(pids, self.igpu[1]).items():
                seen[client] = (now, engines)
                if client in self._igpu_seen:
                    then, before = self._igpu_seen[client]
                    for engine, ns in engines.items():
                        ran[engine] = ran.get(engine, 0) + max(0, ns - before.get(engine, 0))
                    took = now - then
            if ran and took > 0:
                busy[job.id] = min(100.0, max(ran.values()) / (took * 1e9) * 100)
                if busy[job.id] > (job.peak_igpu or 0.0):
                    job.peak_igpu = busy[job.id]
                    self.store.update_job(job)
                if busy[job.id] >= IGPU_HOLDS and not job.request.igpu and not job.igpu_told:
                    self._tell_igpu(job, busy[job.id], now)
        self._igpu_seen, self._igpu_busy = seen, busy

    def _tell_igpu(self, job: Job, busy: float, now: float) -> None:
        """Tell the session once that its job keeps the integrated GPU busy without asking (#276): it holds
        that GPU in the plan all the same, and --igpu would point its drawing there and keep a second job
        off it. At most once per ADVISE_EVERY for the same script."""
        job.igpu_told = True
        self.store.update_job(job)
        key = f"advised:{job.session}:igpu:{script_of(job.argv) or ' '.join(job.argv)}"
        if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
            return
        self.store.set_meta(key, repr(now))
        message = (f"Job {job.id} ({job.name}) keeps the integrated GPU {round(busy)}% busy without asking for it. "
                   "Submit such jobs with --igpu: dibs then gives that GPU to one job at a time (it also draws the "
                   "screen) and points the job's OpenGL and Vulkan at it.")  # fmt: skip
        self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _find_escaped(self, running: list[Job]) -> dict[str, int]:
        """Scopes beside the running jobs' own whose oldest process descends from a job's shim."""
        shims = {j.shim_pid: j.id for j in running if j.shim_pid}
        units = {j.unit: j.id for j in running if j.unit}
        found = {}
        for parent in {os.path.dirname(cg) for j in running if (cg := self._scope_of(j))}:
            try:
                entries = [e.name for e in os.scandir(f"{procs.CGROUP_ROOT}{parent}") if e.is_dir()]
            except OSError:
                continue
            for name in entries:
                if not name.endswith(".scope") or name.removesuffix(".scope") in units:
                    continue
                pids = procs.cgroup_pids(f"{parent}/{name}")
                if pids and (job_id := self._job_of(min(pids), shims, units)) is not None:
                    found[f"{parent}/{name}"] = job_id
        return found

    def _escaped_recent(self, job: Job, now: float) -> int:
        """The most a job's programs held after leaving its scope over the last RECENT_PEAK (#265)."""
        return max((held for t, held in self._recent_escaped.get(job.id) or () if t >= now - RECENT_PEAK), default=0)

    def _tell_escaped(self, job: Job, held: int, names: list[str], now: float) -> None:
        """Tell the session once that its job's --mem doesn't hold programs that left its scope (#265),
        at most once per ADVISE_EVERY for the same script."""
        job.escaped_told = True
        self.store.update_job(job)
        key = f"advised:{job.session}:escaped:{script_of(job.argv) or ' '.join(job.argv)}"
        if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
            return
        self.store.set_meta(key, repr(now))
        message = (f"Job {job.id} ({job.name}) started programs that left its scope ({', '.join(names)}), as snap apps "
                   f"do: they hold {format_size(held)} that its --mem doesn't limit, and dibs counts them as the "
                   "job's. A browser that isn't a snap, like Playwright's bundled Chromium or Google Chrome, runs "
                   "inside the job's limit.")  # fmt: skip
        self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _stop_thrashing(self, now: float) -> None:
        """Stop a job that has waited on memory THRASH_PRESSURE or more of the time for THRASH_AFTER at
        its own limit, its memory spilling into swap faster than it can work (#257). It runs again, or
        is resubmitted, with what it held in RAM and swap: the quick failure at the limit it had before
        it could spill, and sooner than systemd-oomd, which would stop the biggest thing in the session."""
        paused = self.suspend.paused_jobs() if self.suspend is not None else set()
        for job in self.store.jobs([State.RUNNING]):
            since = self._thrash_since.get(job.id)
            if since is None or now - since < THRASH_AFTER or job.id in paused:  # its GPU memory is in its RAM (#293)
                continue
            if job.stop_requested is not None or job.cancel_requested is not None:
                continue
            job.swap_stopped = True
            swap = self._swap.get(job.id, 0)
            job.stop_reason = (f"stopped: it waited on memory {self._pressing.get(job.id, (0.0, THRASH_PRESSURE))[1]:.0f}% of the time "
                               f"at its RAM limit" + (f", with {format_size(swap)} spilled into swap" if swap else ""))  # fmt: skip
            job.stop_requested = now
            self.store.update_job(job)
            log.info("job %d %s", job.id, job.stop_reason)
            self._push_stop(job, now)

    def _ram_kills(self, job: Job) -> tuple[int, bool]:
        """How many of a running job's processes the kernel killed for lack of RAM, read from its own
        scope, and whether at the job's own limit; none when dibs can't see them."""
        cg = procs.cgroup(job.shim_pid) if job.unit and job.shim_pid else None
        if not cg or not cg.endswith(f"/{job.unit}.scope"):
            return 0, False
        return procs.oom_kills(procs._read(f"{procs.CGROUP_ROOT}{cg}/memory.events"))

    def _stop_ram_killed(self, now: float) -> None:
        """Stop the rest of a job once the kernel has killed one of its processes for lack of RAM (#125).
        The kernel kills only the process that went over, and the job's scope lives on so its launcher
        can report: a parent waiting on a killed worker, like a Python process pool, would wait forever
        and keep the job's reservation."""
        for job in self.store.jobs([State.RUNNING]):
            if job.stop_reason is not None or job.cancel_requested is not None:
                continue  # already on its way out, for its own reason
            kills, at_limit = self._ram_kills(job)
            if not kills:
                continue
            job.stop_reason = _ram_kill_reason(job, {"hit_limit": at_limit})
            job.stop_requested = now
            self.store.update_job(job)
            log.info("job %d %s; stopping the rest of it", job.id, job.stop_reason)
            self._push_stop(job, now)

    def _grow(self, now: float) -> None:
        """Let a running job grow past its RAM reservation, a step at a time, when what it holds comes
        within half a step of its limit (#155). Only into RAM no job has reserved and nothing outside dibs
        uses: every running job counts at its reservation or raised limit, whichever is larger, never at
        what it uses, since a job may grow back into RAM it reserved. The planner counts a grown job at
        its new limit at once, so that RAM is never handed out twice. Limits only rise during a run."""
        if self.set_mem_limit is None:
            return
        running = self.store.jobs([State.RUNNING])
        outside = self._outside_mem(now, running)
        room = self.capacity.mem - outside - sum(_limit(j) + self._escaped_recent(j, now) for j in running)
        # Failing that, RAM other jobs reserved but aren't using, by the plan by use that lets a waiting
        # job start in it (#149, #182): a job at its limit has work to lose, so it goes ahead of them.
        lend = self.capacity.mem - self.config.ram_reserve - outside - sum(
            self._planned_mem(j, now) + self._escaped_recent(j, now) for j in running
        )
        lend = lend if self._borrowing() else 0
        # Failing both, the margins dibs keeps over other jobs' peaks, when the machine really has room:
        # a kill at the limit loses the work for certain, and the margins may never be used (#228).
        spare, keep = self._spare(running)
        paused = self.suspend.paused_jobs() if self.suspend is not None else set()
        for job in sorted(running, key=lambda j: (j.started or 0, j.id)):
            if job.id in paused:  # its GPU memory sits in its RAM until the wake, its limit lifted (#293)
                continue
            held = self._held.get(job.id)
            # Past its request into the headroom it was launched with (#249): the kernel already let it,
            # so the plan counts it now, whatever room there is, and it is given back first.
            if held is not None and job.hard_limit and (job.ram_limit or 0) < job.hard_limit and held > job.request.mem:
                extra = job.hard_limit - _limit(job)
                if job.ram_limit is None:
                    launcher.raise_oom_score(job)
                job.ram_limit, job.grew_borrowed = job.hard_limit, job.grew_borrowed or room < extra
                room, lend = room - extra, lend - extra
                self.store.update_job(job)
                log.info("job %d used the headroom past its %s RAM reservation: its limit is %s", job.id,
                         format_size(job.request.mem), format_size(job.hard_limit))  # fmt: skip
            held = self._held.get(job.id)
            if held is None or job.request.exclusive or job.stop_requested is not None or job.cancel_requested is not None:
                continue
            limit, step = _limit(job), max(GiB, int(job.request.mem * GROW_SHARE))
            # Near its limit: within half a step, or an eighth of its limit for a small job, whose 1G step
            # would otherwise make its usual peak look like growth.
            borrowing = room < step
            margins = borrowing and lend < step  # neither unreserved nor lendable: the machine's own room
            if held < limit - min(step // 2, limit // 8) or (borrowing and job.no_borrow):
                continue
            if margins and not _room_for(step, spare, keep):
                continue
            if now - self._grow_failed.get(job.id, -math.inf) < GROW_RETRY:
                continue
            if not self.set_mem_limit(job, limit + step):
                self._grow_failed[job.id] = now  # a slow or failing systemd shouldn't stall every tick
                continue
            if job.ram_limit is None:  # past its reservation now: if the machine runs out, it goes first
                launcher.raise_oom_score(job)
            job.ram_limit = limit + step
            job.grew_borrowed = job.grew_borrowed or borrowing  # given back first in a shortage (#182)
            room, lend, spare = room - step, lend - step, spare - step
            self.store.update_job(job)
            into = ("the margins kept over other jobs' peaks, with the machine's RAM free" if margins
                    else "other jobs reserved but weren't using" if borrowing else "nobody reserved")  # fmt: skip
            log.info("job %d grew past its %s RAM reservation into RAM %s: its limit is now %s", job.id,
                     format_size(job.request.mem), into, format_size(job.ram_limit))  # fmt: skip

    def _tell_grown(self, now: float) -> None:
        """Tell a job's session, once, as soon as the job holds more RAM than it asked for (#251, #336).
        Growing (#155, #182, #228, #249) spared it the kill, whose reason said what --mem to ask, and its
        next run may find no room to grow. What it holds in swap counts, as its --mem holds that too: a job
        at its limit spills into swap instead (#257, #350). Not the swap cache, which is in both (#354). As
        request advice: once, at a command from the job's own folder (#221) or, half an hour on, from any
        (#306), at most once an hour per script."""
        for job in self.store.jobs([State.RUNNING]):
            ram = self._held.get(job.id)
            swap = max(0, (self._swap.get(job.id) or 0) - self._swap_cached.get(job.id, 0))
            held = None if ram is None else ram + swap
            if held is None or job.grew_told or held <= GROWN_TELL * job.request.mem:
                continue
            job.grew_told = True
            self.store.update_job(job)
            script = script_of(job.argv)
            key = f"advised:{job.session}:grew:{script or ' '.join(job.argv)}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                continue
            self.store.set_meta(key, repr(now))
            ask = suggest_mem(max(held, job.peak_mem or 0))
            # Told at the first sample past its request (#336), while it may still be growing: what it holds
            # so far is a floor.
            how = ["grown into RAM the machine had free"] if ram > job.request.mem else []
            how += [f"{format_size(swap)} of it spilled into swap"] if swap else []  # #350
            message = (f"Job {job.id} ({job.name}) asked for {format_size(job.request.mem)} of RAM and holds "
                       f"{format_size_against(held, job.request.mem)} so far, {' and '.join(how)}: "
                       f"--mem {format_size(ask)} or more would size its next run.")  # fmt: skip
            self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _tell_overrun(self, now: float) -> None:
        """Tell a job's session, once, when the job runs past its estimate and a little more, the planner's "a
        little longer" (#336): agents set their own estimates, and get better at them only if they hear. Time
        asleep doesn't count. With how long its script's last runs that finished well took. At most once an
        hour per script, so a sweep past its estimates gives one message. A job that limit holds back is looked
        at again, and told once the hour is up if it is still running (#386)."""
        reached = []
        for job in self.store.jobs([State.RUNNING]):
            est = job.request.time
            if job.overrun_told or job.started is None:
                continue
            ran, line = now - job.started - self._asleep(job), est + max(OVERRUN_FRACTION * est, OVERRUN_MIN)
            if ran <= line:
                continue
            script = script_of(job.argv)
            key = f"advised:{job.session}:overrun:{script or ' '.join(job.argv)}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                continue  # not marked told: a later tick looks again
            self.store.set_meta(key, repr(now))
            job.overrun_told = True
            reached.append(job)
            earlier = (self.store.earlier_runs_of_script(job.cwd, script, limit=ADVISE_RUNS) if script
                       else self.store.earlier_runs(job.cwd, job.argv, limit=ADVISE_RUNS))  # fmt: skip
            took = [r.ended - r.started - (r.asleep or 0.0) for r in earlier
                    if r.state == State.DONE and r.started is not None and r.ended is not None]  # fmt: skip
            message = (f"Job {job.id} ({job.title or job.name}) has run past its {format_duration(est)} estimate "
                       f"({format_duration(ran)} so far)")  # fmt: skip
            if took:
                name = script_name(job.argv) or os.path.basename(job.argv[0])
                runs = f"the last {len(took)} runs of {name}" if len(took) > 1 else f"the last run of {name}"
                times = ", ".join(format_duration(t) for t in took)
                if max(took) <= line:  # they kept to the estimate: this run is the odd one, and may be stuck
                    message += (f", though {runs} that succeeded took {times}: check that it isn't stuck, and estimate "
                                "closer next time if this run does more.")  # fmt: skip
                else:
                    message += f". {runs[0].upper()}{runs[1:]} that succeeded took {times}: estimate closer next time."
            else:
                message += ": estimate closer next time, so dibs can plan around it."
            self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)
        self.store.update_jobs(reached)  # one commit, however many were told on this tick (#318)

    def _tell_unused(self, now: float) -> None:
        """Tell a running job's session, once for GPU memory and once for RAM, when the job holds far less than it
        asked for and another job waits for what it leaves unused (#361): a job that asked for all 8G of the GPU
        held 2.5G, and a 1G job waited an hour behind it. Nothing is stopped or resized."""
        if now - self._unused_at < UNUSED_EVERY:
            return
        self._unused_at = now
        current, running, queued = self._plan(now)
        waiting = [(j, p) for j in queued if (p := current.predictions.get(j.id)) and p.lacks]
        if not waiting:
            return
        shared = self._tell_shared(current, running, waiting, now)
        for job in running:
            if job.started is None or now - job.started - self._asleep(job) < UNUSED_AFTER:
                continue
            if job.request.exclusive or job.stop_requested or job.cancel_requested:
                continue
            counted, asked = current.counted[job.id], job.request
            if not job.unused_vram_told and asked.gpus and job.peak_vram is not None and job.peak_vram < asked.vram * UNUSED_SHARE:
                # What the plan would have free on its GPUs, were this job counted at what it has held.
                freed = max(0, min(counted.vram, asked.vram) - job.peak_vram)
                after = {g: free + (freed if g in job.gpu_ids else 0) for g, free in current.free_vram.items()}
                fits = [w.id for w, p in waiting if freed and {"VRAM", "GPUs"} & set(p.lacks)
                        and sum(free >= current.need_vram[w.id][g] for g, free in after.items()) >= w.request.gpus
                        and w.id not in shared.get(job.id, ())]  # said already, with a better ask (#413)  # fmt: skip
                if fits:
                    self._say_unused(job, "unused_vram_told", fits, "GPU memory", asked.vram, job.peak_vram, "vram", suggest_size(job.peak_vram),
                                     "A job that needs the GPU to itself, such as a timing run, can keep its ask.", now)  # fmt: skip
            # What it holds in swap counts, as its --mem holds that too (#257).
            held = None if job.peak_mem is None else job.peak_mem + (job.peak_swap or 0)
            if not job.unused_ram_told and held is not None and held < asked.mem * UNUSED_SHARE:
                freed = max(0, min(counted.mem, asked.mem) - held)
                fits = [w.id for w, p in waiting
                        if freed and "RAM" in p.lacks and current.free_mem + freed >= w.request.mem]  # fmt: skip
                if fits:
                    self._say_unused(job, "unused_ram_told", fits, "RAM", asked.mem, held, "mem", suggest_mem(held),
                                     "A job that needs more later in its run can keep its ask.", now)  # fmt: skip

    def _tell_shared(self, current: Plan, running: list[Job], waiting: list, now: float) -> dict[int, set[int]]:
        """Tell a session whose jobs of one script wait for GPU memory behind its own running jobs, on asks far above
        what the script's runs held, what ask would let two run at once (#413): four 4.5G jobs that held 2.1G at most
        ran one at a time on an 8G card. At most once an hour per script. Returns, for each running job they wait
        behind, the waiting jobs this covers, whether or not it was told again now."""
        def kind(j: Job) -> str:
            return script_of(j.argv) or " ".join(j.argv)

        groups: dict[tuple[str, str, str], list[Job]] = {}
        for job, p in waiting:
            if job.request.gpus == 1 and "VRAM" in p.lacks:
                groups.setdefault((job.session, job.cwd, kind(job)), []).append(job)
        covered: dict[int, set[int]] = {}
        for (session, cwd, script), jobs in groups.items():
            for card in self.capacity.gpus:
                behind = [r for r in running if r.session == session and r.request.gpus and card.index in r.gpu_ids]
                # Behind its own: with those gone there'd be room.
                room = current.free_vram[card.index] + sum(current.counted[r.id].vram for r in behind)
                blocked = [j for j in jobs if behind and j.request.vram <= room]
                if blocked:
                    break
            else:
                continue
            alike = [r for r in behind if r.request.gpus == 1 and (r.cwd, kind(r)) == (cwd, script)]
            pair = sorted((j.request for j in blocked + alike), key=lambda r: r.vram)[:2]
            # Two can't share the card today, and nothing but GPU memory would keep them from it.
            if (len(pair) < 2 or sum(r.vram for r in pair) <= card.vram
                    or sum(r.cpus for r in pair) > len(self.capacity.cpus) or sum(r.mem for r in pair) > self.capacity.mem):  # fmt: skip
                continue
            first = blocked[0]
            here = (self.store.earlier_runs_of_script(cwd, script_of(first.argv), limit=1) if script_of(first.argv)
                    else self.store.earlier_runs(cwd, first.argv, limit=1))  # fmt: skip

            def newest(keep, limit: int) -> list[Job]:
                if not here:  # a fresh copy of the code (#229)
                    return self._in_other_folders(session, first.argv, first.script_hash, now, keep, limit)
                if script_of(first.argv):
                    return self.store.earlier_runs_of_script(cwd, script_of(first.argv), limit=limit, keep=keep)
                return self.store.earlier_runs(cwd, first.argv, limit=limit, keep=keep)

            runs = newest(lambda r: r.state == State.DONE and r.request.gpus and r.peak_vram is not None, ADVISE_RUNS)
            if len(runs) < OVER_ASK_RUNS:
                continue
            ran = max(r.peak_vram for r in runs)
            so_far = max((r.peak_vram or 0 for r in alike), default=0)
            peak = max(ran, so_far)
            ask = suggest_size(peak)
            if not peak or 2 * ask > card.vram or ask >= min(j.request.vram for j in blocked):
                continue
            ids = [j.id for j in blocked]
            for r in behind:
                covered.setdefault(r.id, set()).update(ids)
            key = f"advised:{session}:share:{script}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                continue
            self.store.set_meta(key, repr(now))
            asks = sorted({j.request.vram for j in blocked})
            each = ("it asks for" if len(ids) == 1 else "each asks for" if len(asks) == 1 else "they ask for") + " "
            each += " to ".join(format_size(a) for a in ([asks[0], asks[-1]] if len(asks) > 1 else asks))
            name = script_name(first.argv) or os.path.basename(first.argv[0])
            of = f"the last {len(runs)} runs of {name}" + ("" if here else elsewhere_runs([r.id for r in runs]))
            if so_far > ran:
                of += f", and {_job_list([r.id for r in alike])} so far,"
            message = (f"{_job_list(ids).capitalize()} {'waits' if len(ids) == 1 else 'wait'} for GPU memory behind your "
                       f"{_job_list([r.id for r in behind])}: {each}, and {of} held at most {format_size(peak)}. Asks of "
                       f"{format_size(ask)} would let two run at once, unless your jobs size their work from DIBS_VRAM.")  # fmt: skip
            # An ask that low may have been tried: say so.
            stopped = newest(lambda r: r.request.gpus and r.request.vram >= ask and (r.reason or "").startswith(VRAM_STOP), 1)
            if stopped:
                message += (f" Job {stopped[0].id} was stopped for going over a {format_size(stopped[0].request.vram)} "
                            "ask.")  # fmt: skip
            self._event("advice", {"session": session, "job": first.id, "message": message}, now)
        return covered

    def _say_unused(self, job: Job, told: str, waiting: list[int], what: str, asked: int, held: int, flag: str, ask: int,
                    keep: str, now: float) -> None:  # fmt: skip
        """At most once an hour per script and resource, as the overrun notice, so a sweep gives one message: a job
        that limit holds back isn't marked `told`, and a later look tells it if it still keeps others waiting."""
        if ask < asked:  # else, rounded up, it's what the job asked: nothing to suggest
            key = f"advised:{job.session}:{told}:{script_of(job.argv) or ' '.join(job.argv)}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                return
            self.store.set_meta(key, repr(now))
        setattr(job, told, True)
        self.store.update_job(job)
        if ask >= asked:
            return
        message = (f"Job {job.id} ({job.title or job.name}) asked for {format_size(asked)} of {what} and has held at most "
                   f"{format_size_against(held, asked)} of it, while {_job_list(waiting)} "
                   f"{'waits' if len(waiting) == 1 else 'wait'} for {what} that the rest would cover: --{flag} "
                   f"{format_size(ask)} would size its next run. {keep}")  # fmt: skip
        self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _spare(self, running: list[Job], launch: bool = False) -> tuple[int, int]:
        """RAM the machine really has free beyond what dibs planned, and what must stay free: available
        memory, less headroom running jobs were launched with and haven't used yet (it doesn't show as
        used), when memory pressure is low and borrowing is on, or for headroom at `launch`, which with
        borrowing off comes only from RAM nobody reserved (#339); 0 otherwise. Used for growing into other
        jobs' margins (#228) and for headroom at launch (#249)."""
        info = self._meminfo()
        if not info or not (self.config.borrow_ram or launch) or self._machine_pressure() >= MARGIN_PRESSURE:
            return 0, 0
        unused = sum(j.hard_limit - _limit(j) for j in running if j.hard_limit and j.hard_limit > _limit(j))
        # A young job with no earlier runs may still be growing into its request, which free memory
        # doesn't show yet: the plan counts it whole, and so does this (#249).
        now = self.clock()
        growing = sum(max(0, j.request.mem - (self._held.get(j.id) or 0)) for j in running
                      if not j.history_mem and now - (j.started or now) - self._asleep(j) < YOUNG)  # fmt: skip
        return info[0] - info[1] - unused - growing, self.config.ram_reserve

    def notices(self, session: str, now: float, seen: Sequence[int] = (), at_submit: bool = False,
                cwd: str | None = None) -> dict:  # fmt: skip
        """What the guard stopped of this session's since it was last told, each told once: the note in a
        stopped program's own output can be lost, in a pipe through grep or a log nobody reads (#135).
        And its jobs that failed in the last hour, at each of its dibs commands until one of them looks
        at the job (seen: the jobs this command shows), or it runs the same command again (#176): a failed
        job drops out of dibs queue as a finished one does, and a loop's command may be the one told."""
        self._mark_seen(session, seen, now)
        # A job's failure and advice go to commands from its own folder or working tree (cwd), since a coding
        # agent's subagents share its session id (#221). A command that names no folder gets them all.
        place = self._place(cwd) if cwd else None
        if place is not None:
            self._place_seen[(session, place)] = now
        disk = [{"time": now, "message": self._disk_line, "kind": "disk"}] if self._disk_line else []  # #211
        if self.store.get_meta(f"hooked:{session}") is not None:  # its Claude Code hook takes the rest (#333)
            mailed = self.store.get_meta(f"mailed:{session}")
            if mailed is None or now - float(mailed) < HOOK_WAIT:
                return {"ok": True, "notices": disk}
            # A message waited HOOK_WAIT for the hook: it was removed, or the agent sits idle. This command takes
            # them all, from any folder, so none stays stuck for a folder whose commands may not come. A submit
            # takes no advice, so the wait stays for the next command.
            if not at_submit:
                self.store.delete_meta([f"mailed:{session}"])
            place = None
        return {"ok": True, "notices": self._take(session, now, place, at_submit) + disk}

    def hook(self, session: str, now: float) -> dict:
        """A session's messages for its Claude Code hook, after a tool call of its main agent (#333): all of them,
        from any of its folders, since only the main agent hears them. A failed job is told once, as it stays in
        the conversation. Not the disk line: every command says that."""
        if _FLAG_NAME.fullmatch(session):
            with contextlib.suppress(OSError):
                (self.paths.mail_dir / session).unlink()
        self.store.delete_meta([f"mailed:{session}"])
        self.store.set_meta(f"hooked:{session}", repr(now))
        notices = self._take(session, now, None, at_submit=False)
        self._mark_seen(session, [n["job"] for n in notices if n["kind"] == "failed"], now)
        return {"ok": True, "notices": notices}

    def _take(self, session: str, now: float, place: str | None, at_submit: bool) -> list[dict]:
        """The session's messages not yet told, for a command from `place` (None: all of them), marked told."""
        key = f"told:{session}"
        told = float(self.store.get_meta(key) or 0.0)
        events = [e for e in self.store.events(min(max(told, now - TOLD_WINDOW), now - FAILED_FOR)) if e.get("session") == session]
        stops = [e for e in events if e["kind"] in ("stop", "heavy", "idle_gpu", "disk_writer", "gpu_unasked")
                 and e["time"] > told and e.get("message")]  # fmt: skip
        if stops:
            self.store.set_meta(key, repr(stops[-1]["time"]))
        told_now = [{"time": e["time"], "message": e["message"], "kind": e["kind"]} for e in stops]
        failed = [e for e in events if e["kind"] == "failed" and now - FAILED_FOR <= e["time"] <= now]
        told_now += [n for n in (self._failure_notice(e, session) for e in failed)
                     if n is not None and self._here(n["job"], n["time"], session, place, now)]  # fmt: skip
        if not at_submit:  # advice on a request goes out at the session's other commands (#169)
            key = f"told_advice:{session}"  # until #221, advice was told by session: what it told, it told
            advised = float(self.store.get_meta(key) or 0.0)
            advice = [e for e in self.store.events(max(advised, now - TOLD_WINDOW))
                      if e["kind"] == "advice" and e.get("session") == session and e["time"] > advised
                      and self.store.get_meta(f"told_advice_event:{e['event_id']}") is None
                      and self._here(e.get("job"), e["time"], session, place, now, advice=True)]  # fmt: skip
            for e in advice:
                if place is None:
                    self.store.set_meta(key, repr(e["time"]))
                else:
                    self.store.set_meta(f"told_advice_event:{e['event_id']}", repr(now))
            told_now += [{"time": e["time"], "message": e["message"], "kind": "advice"} for e in advice]
        return told_now

    def _place(self, path: str) -> str:
        """Where a job or a command works (#221): the git working tree around `path` (the folder that holds
        `.git`, a directory or a worktree's file), else the folder itself."""
        if path not in self._places:
            if len(self._places) > 10000:
                self._places.clear()
            place = here = os.path.normpath(path)
            while True:
                if os.path.exists(os.path.join(here, ".git")):
                    place = here
                    break
                parent = os.path.dirname(here)
                if parent == here:
                    break
                here = parent
            self._places[path] = place
        return self._places[path]

    def _here(self, job_id: int | None, since: float, session: str, place: str | None, now: float,
              advice: bool = False) -> bool:  # fmt: skip
        """Whether a notice about this job goes to a command from `place`: from the job's own folder or
        working tree, or from any once nothing has run there in the PLACE_WAIT since `since`, as when the
        subagent that submitted it has ended (#221). For advice, submits there don't count: a submit isn't
        told advice (#169), and the job's own submit asks for its notices just after its advice is recorded
        (#306). Any other command from there would have been told it, so advice untold after PLACE_WAIT goes
        to any command."""
        job = self.store.get_job(int(job_id)) if place is not None and job_id is not None else None
        if job is None:
            return True
        own = self._place(job.cwd)
        quiet = advice or self._place_seen.get((session, own), -math.inf) < since
        return own == place or (now - since >= PLACE_WAIT and quiet)

    def _advise(self, job: Job, view: dict, now: float) -> None:
        """Tell the session, at its next dibs command other than a submit, when this job's request doesn't
        match how the same command or script ran before (#169): little of submit's own output reaches
        agents, and a loop's submit may be the one told. Each kind at most once an hour per script."""
        script = script_of(job.argv)
        name = os.path.basename(script) if script and not script.startswith("-m ") else (script or os.path.basename(job.argv[0]))
        last = (self.store.earlier_runs(job.cwd, job.argv, limit=1)
                or (self.store.earlier_runs_of_script(job.cwd, script, limit=1) if script else []))  # fmt: skip
        # No run here: a fresh copy of the code, so the advice is from the session's other folders (#229), and says
        # where they ran and which jobs they were (#389).
        elsewhere = bool(script) and not last

        def newest(keep, limit: int = 6) -> list[Job]:
            """The newest runs `keep` accepts, of those this advice speaks of: the script's here, or the command's."""
            if elsewhere:
                return self._in_other_folders(job.session, job.argv, job.script_hash, now, keep, limit)
            if script:
                return self.store.earlier_runs_of_script(job.cwd, script, limit=limit, keep=keep)
            return self.store.earlier_runs(job.cwd, job.argv, limit=limit, keep=keep)

        req, said = job.request, []
        if last and last[0].state == State.FAILED and (last[0].reason or "").startswith("killed: went over its"):
            limit = max(last[0].request.mem, last[0].ram_limit or 0, last[0].hard_limit or 0)
            if req.mem <= limit:
                more = self._more_ram(last[0])
                said.append(("ram_kill", f"Job {job.id} asks for {format_size(req.mem)} of RAM, and the last run of this "
                             f"command (#{last[0].id}) was killed at its {format_size(limit)} RAM limit"
                             + (f"; dibs suggested --mem {format_size(more)}" if more else "")
                             + f". dibs submit --replace {job.id} with more RAM fixes it before it runs."))  # fmt: skip
        sizing = view.get("sizing")
        if "RAM" in (view.get("lacks") or []) and sizing:  # the rule on submit's first line (#212)
            of = name + (elsewhere_runs(sizing["elsewhere"]) if sizing.get("elsewhere") else "")
            said.append(("ram_high", f"Job {job.id} waits for {format_size(req.mem)} of RAM; the last {sizing['runs']} runs of "
                         f"{of} peaked at {format_size(sizing['peak'])} at most: --mem {format_size(sizing['suggest'])} "
                         f"would do (dibs submit --replace {job.id})."))  # fmt: skip
        if req.gpus:
            # What dibs plans it at, from the runs it plans from: the command's own before the script's (#405).
            planned = job.history_vram or 0
            # A run that showed no GPU use says the script needs none only when it finished (#406).
            used = newest(lambda r: r.request.gpus and r.peak_vram is not None and _shows_vram(r)
                          and (r.peak_vram or r.state == State.DONE))  # fmt: skip
            vram = [r.peak_vram for r in used]
            if len(vram) >= ADVISE_RUNS and max(vram) < req.vram / 4:
                of = name + (elsewhere_runs([r.id for r in used]) if elsewhere else "")  # runs to name: here only (#396)
                # Never less than dibs plans it at: the command's own runs may have held more than the script's newest,
                # with other arguments (#410).
                if not max(vram) and not planned:
                    said.append(("vram_high", f"The last {len(vram)} runs of {of} used no GPU memory, and job {job.id} "
                                 f"asks for {format_size(req.vram)}: leave --vram out, so the GPU's memory stays free "
                                 "for jobs that use it."))  # fmt: skip
                elif max(vram):
                    # Never an ask below the smallest one a run finished with: a job that sizes its work from DIBS_VRAM
                    # plans for less when given less, and fails short of it. None finished: no ask shown to work (#398).
                    least = min((r.request.vram for r in used if r.state == State.DONE and r.request.gpus), default=None)
                    ask = max(suggest_size(max(vram)), least or 0)
                    if least is not None and planned <= ask < req.vram:
                        line = (f"The last {len(vram)} runs of {of} held at most {format_size(max(vram))} of GPU memory, "
                                f"and job {job.id} asks for {format_size(req.vram)}: --vram {format_size(ask)}"
                                + (", the smallest ask they finished with," if ask > suggest_size(max(vram)) else "")
                                + " would do.")  # fmt: skip
                        failed = newest(lambda r: r.state == State.FAILED and r.request.gpus and r.request.vram < least
                                        and r.started is not None and r.ended is not None, limit=1)  # fmt: skip
                        if failed:  # the newest of the runs at a smaller ask, which failed
                            f = failed[0]
                            line += (f" Job {f.id}, at {format_size(f.request.vram)}, failed after "
                                     f"{format_duration(f.ended - f.started - (f.asleep or 0.0))}.")  # fmt: skip
                        said.append(("vram_high", line))
            if planned > req.vram:
                plan_runs, match = self._earlier(job.cwd, job.argv, job.session, job.script_hash, _held_vram)
                if match == "session":
                    # The run it's planned from, named: it may be other code that shares the file's name, and asking
                    # for more would only raise the plan further (#389).
                    top = max(plan_runs, key=lambda r: r.peak_vram or 0)
                    said.append(("vram_low", f"Job {job.id} asks for {format_size(req.vram)} of GPU memory, and job "
                                 f"{top.id} ({top.title or top.name}), a run of {name} in another folder "
                                 f"{format_duration(now - (top.ended or now))} ago, held {format_size(planned)}: dibs "
                                 "plans it at that until it shows its own use."))  # fmt: skip
                else:
                    # An ask past the largest GPU is named "all", as the stop messages name it (#401). Runs of this
                    # command are told from the script's runs with other arguments, which other advice may cite (#410).
                    runs_of = "this command" if match == "command" else name
                    held = (f"last {len(plan_runs)} runs of {runs_of} held up to" if len(plan_runs) > 1
                            else f"last run of {runs_of} held")  # not "1 runs" (#418)
                    said.append(("vram_low", f"Job {job.id} asks for {format_size(req.vram)} of GPU memory, and the "
                                 f"{held} {format_size(planned)}: dibs plans it at that until it shows its own use, "
                                 f"and --vram {self._vram_text(suggest_size(planned))} would ask for it."))  # fmt: skip
        done = newest(lambda r: r.state == State.DONE and r.started is not None and r.ended is not None, limit=ADVISE_RUNS)
        if len(done) >= ADVISE_RUNS:
            took = [r.ended - r.started - (r.asleep or 0.0) for r in done]
            ratios = sorted(t / r.request.time for t, r in zip(took, done) if r.request.time)
            done_median = ratios[len(ratios) // 2] if ratios else 1.0
            # With every other run that went past its estimate, however it ended or if it still runs (#387).
            counted = {r.id for r in done[:ADVISE_RUNS]}
            over = [(r, t) for r, t in self._past_estimates(job, elsewhere, now) if r.id not in counted]
            ratios = sorted(ratios + [t / r.request.time for r, t in over])
            median = ratios[len(ratios) // 2] if ratios else 1.0
            estimates = sorted({r.request.time for r in done})
            est = format_duration(estimates[0]) + (f"-{format_duration(estimates[-1])}" if len(estimates) > 1 else "")
            times = ", ".join(format_duration(t) for t in took)
            of = name + (elsewhere_runs([r.id for r in done]) if elsewhere else "")
            if median < 0.25:
                said.append(("estimate", f"The last {len(took)} runs of {of} took {times}, against {est} estimates: "
                             "a closer --time gets its jobs started sooner."))  # fmt: skip
            elif median > 2 and done_median > 2:
                said.append(("estimate", f"The last {len(took)} runs of {of} took {times}, over twice their {est} "
                             "estimates: a longer --time keeps predictions right."))  # fmt: skip
            elif median > 2:  # the runs that succeeded didn't run that long: the others past their estimates did
                longest, t = max(over, key=lambda o: o[1])
                more = f"{len(over)} more went past their estimates" if len(over) > 1 else "1 more went past its estimate"
                how = "running" if longest.state == State.RUNNING else "which ran"
                said.append(("estimate", f"The last {len(took)} runs of {of} that succeeded took {times}, and {more}, "
                             f"the longest {how} {format_duration(t)}. At least half of all these ran over twice their "
                             "estimates: a longer --time keeps predictions right."))  # fmt: skip
        for kind, message in said:
            key = f"advised:{job.session}:{kind}:{script or ' '.join(job.argv)}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                continue
            self.store.set_meta(key, repr(now))
            self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _event(self, kind: str, data: dict, now: float) -> None:
        """Record an event. A message for a session also leaves a flag its Claude Code hook looks for, and notes
        since when one has waited (#333)."""
        self.store.add_event(kind, data, now)
        session = data.get("session")
        if kind not in MESSAGES or not session:
            return
        if _FLAG_NAME.fullmatch(session):
            with contextlib.suppress(OSError):
                self.paths.mail_dir.mkdir(mode=0o700, exist_ok=True)
                (self.paths.mail_dir / session).touch()
        if self.store.get_meta(f"mailed:{session}") is None:
            self.store.set_meta(f"mailed:{session}", repr(now))

    def _mark_seen(self, session: str, ids: Sequence[int], now: float) -> None:
        """The session looked at these jobs (dibs show, wait or logs): the ended ones are no longer told (#176)."""
        for job_id in ids:
            looked = self.store.get_job(int(job_id))
            if looked is not None and looked.session == session and looked.ended is not None:
                self.store.set_meta(f"seen:{looked.id}", repr(now))

    def _failure_notice(self, event: dict, session: str) -> dict | None:
        """A failed job's notice (#176), unless the session has looked at it or run the same command again."""
        job = self.store.get_job(int(event["job"]))
        if job is None or job.state != State.FAILED or self.store.get_meta(f"seen:{job.id}") is not None:
            return None
        ended = job.ended or event["time"]
        if self.store.ran_again(job, session, ended):  # it knows the job ended
            return None
        ran = ended - job.started - (job.asleep or 0.0) if job.started is not None else None
        return {"time": event["time"], "kind": "failed", "job": job.id, "exit_code": job.exit_code, "ran": ran,
                "reason": job.reason or "", "message": ""}  # fmt: skip

    def _watch_panes(self, now: float) -> None:
        """Tell an agent when a program in its terminal keeps a sixth of the machine's cores busy outside
        dibs for two minutes (#158), from each terminal pane's cgroup: at most once an hour per program
        in a pane, so one program's notice doesn't hold back another's (#170)."""
        if now - self._panes_at < PANE_EVERY:
            return
        self._panes_at = now
        seen = self.panes()
        for path in set(self._pane_samples) - set(seen):
            del self._pane_samples[path]
        heavy = max(2.0, len(self.capacity.cpus) * HEAVY_SHARE)
        for path, usec in seen.items():
            samples = self._pane_samples.setdefault(path, deque())
            samples.append((now, usec))
            while samples[0][0] < now - HEAVY_FOR - PANE_EVERY:
                samples.popleft()
            (t0, u0), (t1, u1) = samples[0], samples[-1]
            if t1 - t0 < HEAVY_FOR:
                continue
            tp, up = samples[-2]  # there's one: the samples span HEAVY_FOR
            cores = (u1 - u0) / 1e6 / (t1 - t0)
            # Busy over the last interval too: once a heavy program ends, the two-minute average stays
            # high for a while, and the busiest program left would be named with it (#213).
            recent = (u1 - up) / 1e6 / (t1 - tp)
            if cores < heavy or recent < heavy:
                continue
            event = guard.heavy_notice(path, cores, t1 - t0, least=heavy, recent=recent,
                                       folders=self.config.guard_allow_folders)  # fmt: skip
            if event is None:
                continue
            # The same program is the same script, whatever its arguments: a sweep gets one notice an hour.
            program = (path, script_of(event["command"]) or next(iter(event["command"]), ""))
            if now - self._told_programs.get(program, -math.inf) < TELL_EVERY:
                continue
            self._told_programs[program] = now
            self._event("heavy", event, now)
            log.info("told the agent in %s: %s kept %.0f cores busy outside dibs", path.rsplit("/", 1)[-1],
                     event["command"], cores)  # fmt: skip
        self._watch_pane_writes(now, seen)

    def _watch_pane_writes(self, now: float, seen: Collection[str]) -> None:
        """Tell an agent when its terminal's programs wrote most of what filled a low disk outside dibs
        (#417): the terminal that wrote the most over DISK_STOP_WINDOW, if that's DISK_PANE_WROTE or more,
        the disk is still down by half of it, and the jobs didn't write half of the drop. At most once an
        hour per terminal. Nothing is stopped."""
        for gone in set(self._pane_counts) - set(seen):
            del self._pane_counts[gone], self._pane_writes[gone], self._pane_written_at[gone]
        for path in seen:
            counts, wrote, programs = guard.pane_writes(path, self._pane_counts.get(path), self.config.guard_allow_folders)
            samples = self._pane_writes.setdefault(path, deque())
            if wrote:
                samples.append((self._pane_written_at[path], now, wrote, programs))
            while samples and samples[0][1] <= now - DISK_STOP_WINDOW:
                samples.popleft()
            self._pane_counts[path], self._pane_written_at[path] = counts, now
        low = [(s[-1][1], dev) for dev, s in self._disk.items() if s and s[-1][1] < DISK_LOW]
        totals = {path: sum(s[2] for s in samples) for path, samples in self._pane_writes.items()}
        top = max(totals, key=totals.__getitem__, default=None)
        if not low or top is None or totals[top] < DISK_PANE_WROTE:
            return
        if now - self._told_writers.get(top, -math.inf) < TELL_EVERY:
            return
        free, dev = min(low)
        since = self._pane_writes[top][0][0]
        before = self._free_at(dev, since)
        # The most free lately: a scratch file written and deleted within seconds gave its space back.
        most = max(f for t, f in self._disk[dev] if t >= now - DISK_PANE_BACK or t == self._disk[dev][-1][0])
        if before is None or before - most < totals[top] / 2:
            return
        jobs = 0
        for counted in self._writes.values():
            then = [w for t, w in counted if t >= since - DISK_EVERY]
            jobs += then[-1] - then[0] if then else 0
        if jobs >= (before - most) / 2:  # the drop is mostly the jobs' own
            return
        by: dict[str, int] = {}
        for *_, programs in self._pane_writes[top]:
            for name, size in programs.items():
                by[name] = by.get(name, 0) + size
        event = guard.disk_notice(top, max(by, key=by.__getitem__, default=None), totals[top], _in_the_last(now - since), free)
        if event is None:
            return
        self._told_writers[top] = now
        self._event("disk_writer", event, now)
        log.info("told the agent in %s: %s", top.rsplit("/", 1)[-1], event["message"])

    def _relieve_shortage(self, now: float) -> None:
        """While the machine stays short of memory, stop one program per stretch of shortage: a program
        outside dibs that holds a quarter of the RAM or more (#308), else a job dibs squeezed in (#114),
        else the largest program outside dibs that holds a tenth of the RAM or more (#135). The kernel's
        OOM killer acts only after minutes of thrashing, and then kills whatever is largest: a job, or
        the program an agent runs in its own terminal."""
        if not self._shortage():
            if self._pressured_since is not None:
                self.store.delete_meta(["short_since"])
            self._pressured_since = None
            return
        if self._pressured_since is None:
            self._pressured_since = now
            self.store.set_meta("short_since", repr(now))  # kept across a restart (#190)
            return
        if now - self._pressured_since < EVICT_AFTER:
            return
        self._pressured_since = now
        self.store.set_meta("short_since", repr(now))
        # A program outside dibs that holds a quarter of the RAM goes first: while it grows, stopping jobs
        # frees RAM it takes at once (#308). Then, short of swap, the job that spilled the most into it
        # (#257); then RAM dibs lent a job to grow into (#182), then RAM a job started on (#114), and only
        # then a smaller program outside dibs (#135): dibs squeezes jobs in, so they go before it (#253).
        self._relief_note = "nothing to stop"
        if (not self._stop_outside_program(now, HOG_FIRST_SHARE) and not self._give_back_swap(now)
                and not self._give_back_growth(now) and not self._give_back_borrowed(now)):  # fmt: skip
            self._stop_ram_hog(now)
        self._log_shortage(now)

    def _shortage(self) -> bool:
        """Whether the machine is short of memory: less RAM available than the reserve, with swap nearly
        full or memory pressure rising, since with room in swap the kernel can first move idle programs'
        memory there (#253); or, as before, high pressure with little RAM available (#114, #129)."""
        info = self._meminfo()
        if info is not None and info[0] - info[1] < self.config.ram_reserve:
            swap = self.swap_free()
            if swap is not None and swap < SWAP_CUSHION:
                return True
            # Pressure from a job waiting on memory at its own limit is that job's (#257): stopping
            # another job wouldn't help it, and it is stopped itself if it thrashes.
            if self._machine_pressure() >= RESERVE_PRESSURE:
                return True
        return self.pressure() >= EVICT_PRESSURE and self._short_of_ram()

    def _log_shortage(self, now: float) -> None:
        """Once a minute while short of memory: how short, what the relief did, and the longest pass of
        the daemon's loop (#191), so a shortage it didn't relieve can be told from one it couldn't see."""
        if now - self._shortage_logged < SHORTAGE_LOG_EVERY:
            return
        self._shortage_logged = now
        info = self._meminfo()
        total, used = info if info is not None else (self.capacity.mem, self.capacity.mem)
        passes = f"; longest pass in the last minute {max(t for _, t in self._passes):.1f} s" if self._passes else ""
        log.info("short of memory: %s of %s available, memory pressure %.0f%%: %s%s", format_size(max(0, total - used)),
                 format_size(total), self.pressure(), self._relief_note, passes)  # fmt: skip

    def _give_back_growth(self, now: float) -> bool:
        """Stop the most recently started job that grew into RAM other jobs reserved (#182): dibs lent it
        that RAM, so in a shortage it's the first to go. Whether one was stopped."""
        growers = [j for j in self.store.jobs([State.RUNNING])
                   if j.grew_borrowed and j.stop_requested is None and j.cancel_requested is None]  # fmt: skip
        if not growers:
            return False
        job = max(growers, key=lambda j: (j.started or 0, j.id))
        self._relief_note = f"stopped job {job.id}, which had grown into RAM other jobs reserved"
        job.evicted = True
        job.stop_reason = ("stopped to give back RAM other jobs reserved, which it had grown into: the machine was "
                           "short of memory")  # fmt: skip
        job.stop_requested = now
        self.store.update_job(job)
        log.info("job %d %s", job.id, job.stop_reason)
        self._push_stop(job, now)
        return True

    def _stop_ram_hog(self, now: float) -> bool:
        """Stop the largest program outside dibs that holds a tenth of the RAM or more (#135). Whether one
        was stopped."""
        return self._stop_outside_program(now, HOG_SHARE)

    def _stop_outside_program(self, now: float, share: float) -> bool:
        """Stop the largest program outside dibs that holds `share` of the RAM or more, with a note in its
        output on why and on running it as a job instead (#135). Whether one was stopped."""
        if self.config.guard == "off":
            return False
        info = self._meminfo()
        total, used = info if info is not None else (self.capacity.mem, self.capacity.mem)
        minimum = int(total * share)
        running = self.store.jobs([State.RUNNING])
        shims = {j.shim_pid: j.id for j in running if j.shim_pid}
        units = {j.unit: j.id for j in running if j.unit}
        mine = {os.getpid(), *self._ancestors}
        left: list[tuple[int, int, str]] = []
        hog = guard.ram_hog(
            self.programs(minimum),
            minimum=minimum,
            in_dibs=lambda pid: pid in mine or self._job_of(pid, shims, units) is not None,
            mode=self.config.guard,
            allow=self.config.guard_allow,
            since=self.guard_since,
            my_uid=os.getuid(),
            parents=self.guard_parents,
            instance=self.paths.instance,
            desktop=self.config.guard_desktop,
            folders=self.config.guard_allow_folders,
            left=left,
        )
        if hog is None:
            if left:
                pid, held, why = left[0]
                self._relief_note = f"nothing to stop: the largest program outside dibs, pid {pid} holding {format_size(held)}, is left alone ({why})"
            else:
                self._relief_note = f"nothing to stop: no program outside dibs holds {format_size(minimum)} or more"
            return False
        pid, held, kind = hog
        if kind == "warn":
            log.info("guard would stop pid %d, holding %s of RAM while the machine is short of memory (warn mode): %s",
                     pid, format_size(held), procs.cmdline(pid))  # fmt: skip
            return False
        event = guard.stop_for_ram(pid, held, max(0, total - used), total, self.config.guard_allow_folders)
        if event is None:
            return False
        self._event("stop", event, now)
        log.info("guard stopped pid %d, holding %s of RAM while the machine was short of memory: %s",
                 pid, format_size(held), event["command"])  # fmt: skip
        self._relief_note = f"stopped pid {pid}, holding {format_size(held)}"
        return True

    def _give_back_swap(self, now: float) -> bool:
        """With swap nearly full, stop the job that spilled the most into it past its own limit (#257):
        the newest borrower may hold none. Whether one was stopped."""
        swap = self.swap_free()
        if swap is None or swap >= SWAP_CUSHION:
            return False
        paused = self.suspend.paused_jobs() if self.suspend is not None else set()
        spilled = [
            j for j in self.store.jobs([State.RUNNING])
            if j.id in self._at_limit and self._swap.get(j.id, 0) >= SPILLED_ENOUGH
            and j.stop_requested is None and j.cancel_requested is None and j.id not in paused
        ]  # fmt: skip
        if not spilled:
            return False
        job = max(spilled, key=lambda j: (self._swap[j.id], j.id))
        held = format_size(self._swap[job.id])
        self._relief_note = f"stopped job {job.id}, which spilled {held} into swap"
        job.swap_stopped = True
        job.stop_reason = f"stopped: the machine ran short of swap, and it held the most of it ({held}) past its RAM limit"
        job.stop_requested = now
        self.store.update_job(job)
        log.info("job %d %s", job.id, job.stop_reason)
        self._push_stop(job, now)
        return True

    def _give_back_borrowed(self, now: float) -> bool:
        """Stop the most recently started job on borrowed RAM, to run again within RAM nobody reserved
        (#114). Whether one was stopped."""
        borrowers = [
            j for j in self.store.jobs([State.RUNNING])
            if j.borrowed_ram and j.stop_requested is None and j.cancel_requested is None
        ]  # fmt: skip
        if not borrowers:
            return False
        job = max(borrowers, key=lambda j: (j.started or 0, j.id))
        self._relief_note = f"stopped job {job.id}, which started on RAM other jobs reserved"
        job.evicted = True
        job.stop_reason = "stopped to give back borrowed RAM: the machine was short of memory"
        job.stop_requested = now
        self.store.update_job(job)
        log.info("job %d %s", job.id, job.stop_reason)
        self._push_stop(job, now)
        return True

    def _short_of_ram(self) -> bool:
        """Whether little of the machine's RAM is available. Pressure alone doesn't say so: one job
        stalling inside itself, at its own limit or while the kernel compacts memory for huge pages,
        raises it with most of the RAM free (#129), and so does the minute after a real shortage, while
        pages pushed out to swap come back in (#131). Unreadable, it leaves the pressure to decide."""
        info = self._meminfo()
        return info is None or info[0] - info[1] < info[0] * SHORT_OF_RAM

    def _watch_beside(self, now: float) -> None:
        """Beside an exclusive job (a timing run), sample the CPU other programs keep busy, so dibs show
        can say whether its timing was disturbed (#112): the machine's busy cores minus its own."""
        for job in self.store.jobs([State.RUNNING]):
            if not job.request.exclusive or not (job.unit and job.shim_pid):
                continue
            busy = self.cpu_busy()
            own = self._job_cpu_seconds(job)
            if busy is None or own is None:
                continue
            last = self._beside.get(job.id)
            if last is not None and now - last[0] < 4.0:
                continue
            self._beside[job.id] = (now, busy, own)
            if last is None:
                continue
            others = max(0.0, (busy - last[1]) - (own - last[2])) / (now - last[0])
            stats = dict(job.background or {"seconds": 0.0, "core_seconds": 0.0, "max": 0.0})
            stats["seconds"] += now - last[0]
            stats["core_seconds"] += others * (now - last[0])
            stats["max"] = max(stats["max"], others)
            stats["mean"] = stats["core_seconds"] / stats["seconds"]
            job.background = stats
            self.store.update_job(job)

    def _job_cpu_seconds(self, job: Job) -> float | None:
        """The CPU time a running job's own scope has used, in core-seconds; None if it can't be read."""
        cg = procs.cgroup(job.shim_pid) if job.unit and job.shim_pid else None
        if not cg or not cg.endswith(f"/{job.unit}.scope"):
            return None
        usage = procs.keyed_numbers(procs._read(f"{procs.CGROUP_ROOT}{cg}/cpu.stat")).get("usage_usec")
        return None if usage is None else usage / 1e6

    def _watch_outside_cpu(self, now: float) -> None:
        """Sample the cores programs outside dibs keep busy, for dibs top (#120): the machine's busy
        core-seconds less the running jobs' own, over the last OUTSIDE_CPU_WINDOW seconds. Unknown
        (None) when a job's own use can't be read, a job started or ended between samples, or the
        machine slept: each would count a job's work, or nothing, as outside dibs. Only shown: the
        planner doesn't use it."""
        if self._cpu_samples and now - self._cpu_samples[-1][0] < OUTSIDE_CPU_EVERY:
            return
        running = self.store.jobs([State.RUNNING])
        busy, own = self.cpu_busy(), [self._job_cpu_seconds(j) for j in running]
        if busy is None or None in own:
            self._cpu_samples.clear()
            self._outside_cpu = None
            return
        sample = (now, busy, sum(o for o in own if o is not None), frozenset(j.id for j in running), self.slept())
        if self._cpu_samples and (
            self._cpu_samples[-1][3] != sample[3] or sample[4] - self._cpu_samples[-1][4] > 1.0
        ):
            self._cpu_samples.clear()
        self._cpu_samples.append(sample)
        while now - self._cpu_samples[0][0] > OUTSIDE_CPU_WINDOW:
            self._cpu_samples.popleft()
        first = self._cpu_samples[0]
        if now - first[0] <= 0:
            self._outside_cpu = None
            return
        self._outside_cpu = max(0.0, (busy - first[1]) - (sample[2] - first[2])) / (now - first[0])

    def _watch_load(self, now: float) -> None:
        """Keep the machine's busy core-seconds every LOAD_EVERY seconds over LOAD_WINDOW, for dibs top's
        load row (#122). Its own samples: they don't reset when jobs start or end."""
        if self._load and now - self._load[-1][0] < LOAD_EVERY:
            return
        busy = self.cpu_busy()
        if busy is None:
            return
        self._load.append((now, busy, self.slept()))
        while len(self._load) > LOAD_WINDOW / LOAD_EVERY + 1:
            self._load.popleft()

    def _watch_heat(self, now: float) -> None:
        """The CPU's and GPUs' temperatures, and how much of the last HEAT_WINDOW the CPU slowed itself for
        heat, every LOAD_EVERY seconds, for dibs top (#278): only shown, never acted on."""
        if self._heat and now - self._heat["at"] < LOAD_EVERY:
            return
        cpu, gpus, ms = self.cpu_heat(), self.backend.temperatures(), self.throttled()
        if ms is not None:
            self._throttled.append((now, ms))
            while self._throttled[0][0] < now - HEAT_WINDOW:
                self._throttled.popleft()
        heat: dict = {"at": now}
        if cpu is not None:
            heat["cpu"], heat["cpu_limit"] = cpu
        if gpus:
            heat["gpus"] = {str(i): t for i, t in gpus.items()}
        if len(self._throttled) >= 2:
            (t0, ms0), (t1, ms1) = self._throttled[0], self._throttled[-1]
            if t1 > t0:
                heat["slowed"], heat["over"] = min(1.0, max(0, ms1 - ms0) / ((t1 - t0) * 1000)), t1 - t0
        self._heat = heat

    def _job_written(self, job: Job) -> int | None:
        """Bytes a running job's processes have had written to disk (procs.written_bytes); None if unseen."""
        if not (job.unit and job.shim_pid):
            return None
        cg = procs.cgroup(job.shim_pid)
        if not cg or not cg.endswith(f"/{job.unit}.scope"):
            return None
        return self.written(cg)

    def _watch_disk(self, now: float) -> None:
        """Every DISK_EVERY, the free space of the disks the jobs use (their folders and outputs, and
        dibs's own, which holds --snapshot copies) and what each running job has written. Under DISK_LOW
        free, every dibs command says so, and what used the space lately; the session behind it is told
        once an hour (#211). Between looks, a glance at their free space each tick brings the next look
        at once when a disk is falling fast (#315)."""
        if now - self._disk_at < DISK_EVERY and not self._disk_falling(now):
            return
        self._disk_at = now
        jobs = self.store.jobs([State.RUNNING, State.QUEUED])
        disks: dict[int, str] = {}
        for path in (str(self.paths.state_dir), *(p for j in jobs for p in (j.cwd, os.path.dirname(j.output or "")))):
            try:
                disks.setdefault(os.stat(path).st_dev, path)
            except OSError:
                continue
        for dev in [d for d in self._disk if d not in disks]:
            del self._disk[dev]
        for dev, path in disks.items():
            free = self.disk_free(path)
            if free is not None:
                samples = self._disk.setdefault(dev, deque())
                if samples and samples[-1][0] == now:  # this tick's glance read it already
                    samples.pop()
                samples.append((now, free))
                while samples[0][0] < now - DISK_WINDOW:
                    samples.popleft()
        self._disk_paths = disks
        for job in jobs:
            if job.state == State.RUNNING and (wrote := self._job_written(job)) is not None:
                self._writes.setdefault(job.id, deque()).append((now, wrote))
        for job_id in list(self._writes):  # a job that ended lately still counts for what it wrote, if kept (#367)
            samples = self._writes[job_id]
            while samples and samples[0][0] < now - DISK_WINDOW:
                samples.popleft()
            if not samples:
                del self._writes[job_id]
        self._stop_disk_writer(now, jobs)
        self._disk_line, told = self._disk_report(jobs)
        if told:
            session, message = told
            key = f"disk_told:{session}"
            if now - float(self.store.get_meta(key) or -math.inf) >= DISK_TELL_EVERY:
                self.store.set_meta(key, repr(now))
                self._event("disk_writer", {"session": session, "message": message}, now)

    def _disk_falling(self, now: float) -> bool:
        """A glance at the free space of the disks the last look found, which costs a microsecond, kept as
        a sample: whether one would pass DISK_STOP_FREE before the next look, at the rate it fell since
        the sample before (#315). A job writing 200 MB/s once took a disk from 5.6G free to 396M between
        two looks 30 s apart."""
        falling = False
        for dev, path in self._disk_paths.items():
            samples = self._disk.get(dev)
            free = self.disk_free(path) if samples else None
            if free is None or now <= samples[-1][0]:
                continue
            t, before = samples[-1]
            rate = max(0.0, (before - free) / (now - t))
            samples.append((now, free))
            while samples[0][0] < now - DISK_WINDOW:
                samples.popleft()
            if free - rate * (self._disk_at + DISK_EVERY - now) < DISK_STOP_FREE:
                falling = True
        return falling

    def _stop_disk_writer(self, now: float, jobs: list[Job]) -> None:
        """Under DISK_STOP_FREE free on a disk, or when it would be full within DISK_STOP_AHEAD at the
        rate it fell over the last two samples, a second apart, or within DISK_STOP_NEXT at the last
        one's (#315), stop the running job there that wrote at least half of its drop over the last
        DISK_STOP_WINDOW, before the disk fills: programs that can't write then fail, agent CLIs among
        them (#224). One big file written within a second, which leaves room, isn't a writer about to
        fill the disk (#362), and a fast drop no bigger than one the disk got back lately waits a glance:
        a scratch file written again, unless the disk goes on falling (#388). A disk filling from outside dibs stops no job, and --retry doesn't run the
        stopped one again."""
        for dev, samples in self._disk.items():
            recent = [s for s in samples if s[0] >= now - DISK_STOP_WINDOW]
            (t0, free0), (t1, free) = recent[0], recent[-1]
            last, lately = self._disk_fall(recent, 1), self._disk_fall(recent, 2)
            next_ = free < last * DISK_STOP_NEXT
            soon = next_ or free < lately * DISK_STOP_AHEAD
            waited = len(recent) > 2 and recent[-2][0] == self._disk_waited.get(dev)
            if waited:  # the glance after the wait: `lately` still counts the drop it waited on
                soon = free < last * DISK_STOP_AHEAD
            repeat = not waited and soon and free >= DISK_STOP_FREE and self._got_back(recent)
            if (free >= DISK_STOP_FREE and not soon) or free0 <= free or t1 - t0 < 60:
                continue
            wrote, since = {}, {}
            for job in jobs:
                if job.state == State.RUNNING and job.stop_reason is None and self._on_disk(job, dev):
                    counts = [(t, w) for t, w in self._writes.get(job.id, ()) if t >= now - DISK_STOP_WINDOW]
                    if len(counts) >= 2:
                        wrote[job.id], since[job.id] = counts[-1][1] - counts[0][1], counts[0][0]
            top = max(wrote, key=wrote.__getitem__, default=None)
            if top is None or wrote[top] < (free0 - free) / 2:
                continue
            if repeat:
                self._disk_waited[dev] = t1
                continue
            job = next(j for j in jobs if j.id == top)
            # Over the time its writes were counted, not all the disk's samples': a job that began a minute ago (#422).
            job.stop_reason = (f"stopped: it wrote {format_size(wrote[top])} {_in_the_last(t1 - max(t0, since[top]))}, "
                               f"and the disk had {format_size(free)} free")  # fmt: skip
            if free >= DISK_STOP_FREE:  # too fast to reach the floor: name the drop (#388)
                since_t, before = recent[-2] if next_ and not waited else recent[max(-3, -len(recent))]
                took = round(t1 - since_t)
                job.stop_reason = (f"stopped: it wrote {format_size(wrote[top])} {_in_the_last(t1 - max(t0, since[top]))}, "
                                   f"and the disk fell from {format_size(before)} to {format_size(free)} free within "
                                   f"{'a second' if took <= 1 else f'{took} seconds'} while it wrote")  # fmt: skip
            job.stop_requested = now
            self.store.update_job(job)
            self._name_writer(job, dev, now)
            log.info("job %d %s", job.id, job.stop_reason)
            self._push_stop(job, now)

    def _named_writers(self, now: float) -> dict[str, dict]:
        """The sessions whose job dibs named as a disk's writer in the last DISK_HOLD_FOR, by session."""
        named = json.loads(self.store.get_meta("disk_named") or "{}")
        return {session: n for session, n in named.items() if now - n["time"] < DISK_HOLD_FOR}

    def _name_writer(self, job: Job, dev: int, now: float) -> None:
        """Note that a disk notice or a disk stop named this job as the writer on disk `dev` (#378). Kept in
        the store, so a restart doesn't start what was held."""
        named = self._named_writers(now)
        named[job.session] = {"job": job.id, "name": job.name, "dev": dev, "time": now}
        self.store.set_meta("disk_named", json.dumps(named))

    def _disk_holds(self, queued: list[Job], now: float) -> dict[int, str]:
        """The queued jobs that don't start, and why (#378): their session's job was named as filling the
        disk their folder is on, and that disk is still under DISK_LOW. A session once filled a low disk
        with a second job, and its first, 80 minutes in, stopped itself for lack of disk."""
        named = self._named_writers(now)
        held = {}
        for job in queued:
            if not (n := named.get(job.session)):
                continue
            try:
                if os.stat(job.cwd).st_dev != n["dev"]:
                    continue
            except OSError:
                continue
            free = self.disk_free(job.cwd)
            if free is None or free >= DISK_LOW:
                continue
            minutes = int((now - n["time"]) // 60)
            ago = "just now" if minutes < 1 else "a minute ago" if minutes == 1 else f"{minutes} minutes ago"
            held[job.id] = (f"dibs named job {n['job']} ({n['name']}) of this session {ago} as filling the disk, which "
                            f"has {format_size(free)} free. This session's jobs start again once it has over "
                            f"{format_size(DISK_LOW)} free")  # fmt: skip
        return held

    @staticmethod
    def _got_back(samples: list[tuple[float, int]]) -> bool:
        """Whether the fall over the last two glances is no bigger than one the disk got back before it:
        a fall of that size followed by a rise of it, among the earlier samples."""
        if len(samples) < 3:
            return False
        fall = samples[-3][1] - samples[-1][1]
        earlier = [free for _, free in samples[:-2]]
        later = list(itertools.accumulate(reversed(earlier), max))[::-1]  # the most free from each on
        back = max(min(before, after) - free for before, free, after in zip(itertools.accumulate(earlier, max), earlier, later))
        return fall <= back * DISK_REPEAT

    @staticmethod
    def _disk_fall(samples: list[tuple[float, int]], back: int) -> float:
        """Bytes a second the disk lost from `back` samples before the last one to the last; 0 without them."""
        if len(samples) <= back:
            return 0.0
        (t, before), (now, free) = samples[-1 - back], samples[-1]
        return max(0.0, (before - free) / max(now - t, 1.0))

    @staticmethod
    def _on_disk(job: Job, dev: int) -> bool:
        """Whether the job's folder or its output is on this disk."""
        for path in (job.cwd, os.path.dirname(job.output or "")):
            try:
                if os.stat(path).st_dev == dev:
                    return True
            except OSError:
                continue
        return False

    def _disk_report(self, jobs: list[Job]) -> tuple[str | None, tuple[str, str] | None]:
        """The line every command says while a disk is low, and (session, what it's told) when one
        session's jobs used most of the drop: by writing, or by --snapshot copies taken lately. A job that
        ended counts only while the disk hasn't got back what it wrote (#367): one that wrote scratch files
        and deleted them isn't blamed for what a program outside dibs takes after it."""
        low = [(samples[-1][1], dev) for dev, samples in self._disk.items() if samples and samples[-1][1] < DISK_LOW]
        if not low:
            return None, None
        free, dev = min(low)
        (t0, free0), (t1, _) = self._disk[dev][0], self._disk[dev][-1]
        line = f"the disk has {format_size(free)} free"
        drop = free0 - free
        if drop < DISK_DROP or t1 - t0 < 60:
            return line + ".", None
        minutes = round((t1 - t0) / 60)
        line += f", {format_size(drop)} less than {'a minute' if minutes == 1 else f'{minutes} minutes'} ago"  # #415
        copies = [(j, self._copy_size(j)) for j in jobs if j.snapshot and j.submitted >= t0]
        copied = sum(size for _, size in copies)
        wrote = {job_id: s[-1][1] - s[0][1] for job_id, s in self._writes.items() if len(s) >= 2}
        running = {j.id for j in jobs if j.state == State.RUNNING}
        for job_id in [i for i in wrote if i not in running]:
            # Free space now still below where it was when its writes were first counted, by half of them.
            before = self._free_at(dev, self._writes[job_id][0][0])
            if before is None or before - free < wrote[job_id] / 2:
                del wrote[job_id]
        top = max(wrote, key=wrote.__getitem__, default=None)
        if copies and copied >= drop / 2:
            by: dict[str, int] = {}
            for j, size in copies:
                by[j.session] = by.get(j.session, 0) + size
            owner = max(by, key=by.__getitem__)
            mine = [j for j, _ in copies if j.session == owner]
            n = len(copies)
            what = f"{n} job's code copy" if n == 1 else f"{n} jobs' code copies"
            told = (f"Your {len(mine)} job{'' if len(mine) == 1 else 's'} with --snapshot hold "
                    f"{format_size(by[owner])} of code copies until they end, and the disk has {format_size(free)} free.")  # fmt: skip
            return f"{line}: {what} (--snapshot) took {format_size(copied)} of it.", (owner, told)
        if top is not None and wrote[top] >= drop / 2:
            j = next((j for j in jobs if j.id == top), None) or self.store.get_job(top)
            name = f"job {top} ({j.name})" if j else f"job {top}"
            # Since its writes were first counted, not over the disk's whole window: a job that began 2 minutes
            # ago and wrote 3.3G was said to have written it "in the last 30 minutes", 15 times too slowly (#422).
            span = t1 - max(t0, self._writes[top][0][0])
            told = (f"{name[0].upper()}{name[1:]} wrote {format_size(wrote[top])} {_in_the_last(span)}, "
                    f"and the disk has {format_size(free)} free.")  # fmt: skip
            if j:
                self._name_writer(j, dev, t1)
            share = "of it" if wrote[top] <= drop else "in that time, more than the disk lost"  # #367
            return f"{line}: {name} wrote {format_size(wrote[top])} {share}.", (j.session, told) if j else None
        return f"{line}, mostly written outside dibs.", None

    def _free_at(self, dev: int, t: float) -> int | None:
        """A disk's free space at time `t`: its last sample then, else its first one after."""
        samples = self._disk.get(dev) or ()
        before = [free for when, free in samples if when <= t]
        if before:
            return before[-1]
        return next((free for _, free in samples), None)

    def _copy_size(self, job: Job) -> int:
        """Bytes of a job's --snapshot copy, from the list of files it copied (#172)."""
        if job.id not in self._copy_sizes:
            try:
                taken = json.loads((self.paths.job_dir(job.id) / "snapshot" / snapshot.MANIFEST).read_text())
                # What it copied, not what it shares with an earlier copy (#233); older copies shared nothing.
                self._copy_sizes[job.id] = taken.get("copied", sum(size for size, _ in taken["files"].values()))
            except (OSError, ValueError, KeyError, TypeError):
                return 0
        return self._copy_sizes[job.id]

    def _load_history(self) -> list[float | None]:
        """Busy cores between consecutive samples, oldest first; None for an interval the machine slept."""
        samples = list(self._load)
        return [
            None if s1 - s0 > 1.0 or t1 <= t0 else max(0.0, (b1 - b0) / (t1 - t0))
            for (t0, b0, s0), (t1, b1, s1) in zip(samples, samples[1:])
        ]

    def _watch_idle(self, now: float, running: dict[int, Job], held: dict[int, dict[int, dict[int, int]]]) -> None:
        """Record which jobs hold GPU memory with the GPU idle (#180), and tell a job's session once its
        hold has gone on IDLE_AFTER while other jobs wait for GPU memory (#186): a job keeps its memory
        until its processes free it or exit, and one did so, idle, for hours. Nothing is stopped."""
        if now - self._idle_at < IDLE_EVERY:
            return
        slept = self.slept()
        if self._idle_slept is not None and slept > self._idle_slept:
            # Time asleep isn't idle time: an open stretch starts that much later, for every reader (#402). One
            # begun before the sleep still begins before the wake, as the after-sleep check needs (#292).
            for job in running.values():
                if job.gpu_idle_since is not None:
                    job.gpu_idle_since += slept - self._idle_slept
        if self._idle_slept is not None and slept - self._idle_slept >= IDLE_EVERY:
            self._woke = (self._idle_at, now)  # the machine slept since the last look (#292)
        self._idle_at, self._idle_slept = now, slept
        for gone in set(self._gpu_busy_at) - set(running):
            del self._gpu_busy_at[gone]
        asking = any(job.request.gpus and job.gpu_ids for job in running.values())
        util = self.backend.utilization() if held or asking else {}
        per_process = self.backend.process_utilization() if held or asking else None
        size = {g.index: g.vram for g in self.capacity.gpus}
        waiting: int | None = None  # jobs waiting for GPU memory, counted only when someone is to be told
        for job in running.values():
            holds = {g: sum(pids.values()) for g, pids in held.get(job.id, {}).items()}
            # What keeps other jobs off a GPU is the more of what the job's processes hold there and what it asked
            # for, which the planner sets aside for it: a job holding little under a big ask kept it idle (#412).
            kept = dict(holds)
            for g in job.gpu_ids if job.request.gpus else ():
                kept[g] = max(kept.get(g, 0), job.request.vram)
            big = {g: amount for g, amount in kept.items() if amount >= max(GiB, size.get(g, 0) * IDLE_SHARE)}
            by_ask = not any(holds.get(g, 0) >= max(GiB, size.get(g, 0) * IDLE_SHARE) for g in big)
            idle = bool(big) and util is not None and all(
                self._gpu_idle(job.id, g, held, util, per_process) for g in big
            )
            if not idle:
                if util is not None and any(g in holds for g in big):  # its own processes there: work to lose (#412)
                    self._gpu_busy_at[job.id] = now
                if job.gpu_idle_since is not None:
                    self._end_idle(job, now)
                    self.store.update_job(job)
                continue
            if job.gpu_idle_since is None:
                job.gpu_idle_since, job.gpu_idle_held = now, 0
            job.gpu_idle_held = max(job.gpu_idle_held or 0, sum(holds.get(g, 0) for g in big))
            if self._lost_at_sleep(job, now):  # told at once, whether or not others wait (#292)
                job.gpu_idle_told = now
                self._event("idle_gpu", {"session": job.session, "job": job.id,
                                                  "message": _sleep_lost_message(job, now - self._woke[1])}, now)  # fmt: skip
                log.info("told the session of job %d: its GPU work most likely didn't survive the suspend", job.id)
            elif now - job.gpu_idle_since >= IDLE_AFTER and (job.gpu_idle_told is None or now - job.gpu_idle_told >= IDLE_TELL_EVERY):
                if waiting is None:
                    current, _, _ = self._plan(now)
                    waiting = sum(1 for p in current.predictions.values()
                                  if p.start is not None and {"VRAM", "GPUs"} & set(p.lacks))  # fmt: skip
                if waiting:
                    job.gpu_idle_told = now
                    message = _idle_message(job, now, waiting, by_ask)
                    self._event("idle_gpu", {"session": job.session, "job": job.id, "message": message}, now)
                    log.info("told the session of job %d: it holds %s of GPU memory with the GPU idle", job.id,
                             format_size(job.gpu_idle_held))  # fmt: skip
            self.store.update_job(job)

    def _restore_failed(self, failed: dict[int, str]) -> None:
        """Tell the sessions of jobs dibs paused for a suspend and couldn't restore after the wake (#293)."""
        now = self.clock()
        for job_id, error in failed.items():
            job = self.store.get_job(job_id)
            if job is None:
                continue
            message = (f"dibs paused job {job.id}'s GPU work for the suspend and couldn't restore it after the wake "
                       f"({error}): it most likely won't continue. Check its output: if it has stopped, cancel it and "
                       "resubmit it, from a checkpoint if it has one.")  # fmt: skip
            self._event("idle_gpu", {"session": job.session, "job": job.id, "message": message}, now)
            log.info("told the session of job %d: its GPU work couldn't be restored after the suspend", job.id)

    def _lost_at_sleep(self, job: Job, now: float) -> bool:
        """Whether a job holding GPU memory most likely lost its GPU work to a suspend (#292): it used the GPU
        at the last look before the machine slept and not since, has held its memory with the GPU idle from
        the first look after the wake for WAKE_LOST_AFTER, and its session hasn't been told since the wake.
        On this machine GPU work running at a suspend doesn't come back: the driver's save of GPU memory fails."""
        if self._woke is None or job.gpu_idle_since is None or not job.gpu_idle_held:  # none held: no work spins (#412)
            return False
        before, after = self._woke
        return (before <= self._gpu_busy_at.get(job.id, -math.inf) < after and job.gpu_idle_since >= after
                and now - job.gpu_idle_since >= WAKE_LOST_AFTER
                and (job.gpu_idle_told is None or job.gpu_idle_told < after))  # fmt: skip

    def _gpu_idle(self, job_id: int, gpu: int, held: dict, util: dict[int, float], per_process: dict[int, float] | None) -> bool:
        """Whether a job's processes on a GPU are using it: by each process's use where the driver says,
        else by the whole GPU's, when no other job holds memory there. So is a job none of whose processes shows
        there: they may be unseen (#412)."""
        pids = held.get(job_id, {}).get(gpu)
        if per_process is not None and pids:
            return all(per_process.get(pid, 0.0) < IDLE_UTIL for pid in pids)
        alone = all(gpu not in gpus for other, gpus in held.items() if other != job_id)
        return alone and gpu in util and util[gpu] < IDLE_UTIL

    def _end_idle(self, job: Job, now: float) -> None:
        """An idle stretch ends (the job used the GPU again, freed its memory, or ended): it counts in the
        job's record if it went on IDLE_AFTER or more (#180)."""
        if job.gpu_idle_since is not None and now - job.gpu_idle_since >= IDLE_AFTER:
            job.gpu_idle += now - job.gpu_idle_since
        job.gpu_idle_since = None

    def _job_of(self, pid: int, shims: dict[int, int], units: dict[str, int]) -> int | None:
        """The running job a process belongs to: by its systemd scope, else by its shim ancestor."""
        cg = procs.cgroup(pid) or ""
        scope = cg.rsplit("/", 1)[-1].removesuffix(".scope")
        if scope in units:
            return units[scope]
        for _ in range(64):  # the shim is a subreaper, so job processes always descend from it
            if pid in shims:
                return shims[pid]
            parent = procs.parent(pid)
            if not parent or parent == pid:
                return None
            pid = parent
        return None

    def _watch_gpus(self, now: float) -> None:
        """Hold jobs to their VRAM reservations, and run the guard on everything else. Not while the machine is
        going to sleep: the driver is suspending the GPUs, and a look would hold up every answer (#329)."""
        if self.suspend is not None and self.suspend.sleeping():
            return
        seen = self.backend.processes() if self.capacity.gpus else []
        managed = {g.index for g in self.capacity.gpus}
        graphics = []  # processes rendering through EGL or OpenGL: they count only toward job peaks (#173)
        if seen is not None:
            graphics = [p for p in self.backend.graphics_processes() or [] if p.gpu_index in managed]
        if not seen and not graphics:
            if self.suspend is not None and seen is not None:
                self.suspend.tick({})  # no job holds GPU memory: no sleep waits on dibs (#293)
            self.outside = []
            self._outside_vram = {}
            self._note_kept_vram(now, {})
            self._watch_idle(now, {j.id: j for j in self.store.jobs([State.RUNNING])}, {})
            return
        visible = seen is not None
        seen = [p for p in seen or [] if p.gpu_index in managed]
        running = {j.id: j for j in self.store.jobs([State.RUNNING])}
        shims = {j.shim_pid: j.id for j in running.values() if j.shim_pid}
        units = {j.unit: j.id for j in running.values() if j.unit}
        job_of_pid = {}
        for p in seen:
            job_id = self._job_of(p.pid, shims, units)
            if job_id is not None:
                job_of_pid[p.pid] = job_id
        if self.suspend is not None and visible:  # the CUDA processes of jobs, to pause across a sleep (#293)
            self.suspend.tick(dict(job_of_pid))
        verdicts = guard.classify(
            seen,
            job_of_pid=job_of_pid,
            mode=self.config.guard,
            allow=self.config.guard_allow,
            desktop=self.config.guard_desktop,
            folders=self.config.guard_allow_folders,
            since=self.guard_since,
            my_uid=os.getuid(),
            parents=self.guard_parents,
            instance=self.paths.instance,
        )
        self._remember(verdicts)

        usage: dict[int, dict[int, int]] = {}
        held: dict[int, dict[int, dict[int, int]]] = {}  # job -> GPU -> pid -> bytes, for its peak
        for v in verdicts:
            if v.kind == "job" and v.used is not None:
                per_gpu = usage.setdefault(v.job_id, {})
                per_gpu[v.gpu_index] = per_gpu.get(v.gpu_index, 0) + v.used
                pids = held.setdefault(v.job_id, {}).setdefault(v.gpu_index, {})
                pids[v.pid] = pids.get(v.pid, 0) + v.used
        # A job that renders through EGL or OpenGL holds VRAM only the graphics-process list shows
        # (#173). It counts toward the job's peak, and a process holding both kinds of context counts
        # once. The watch below still holds jobs to their reservations by compute use alone.
        for p in graphics:
            job_id = self._job_of(p.pid, shims, units) if p.used is not None else None
            if job_id is not None:
                pids = held.setdefault(job_id, {}).setdefault(p.gpu_index, {})
                pids[p.pid] = max(pids.get(p.pid, 0), p.used)
        self._watch_idle(now, running, held)
        # A job may borrow VRAM beyond its reservation that no other job holds and no program outside
        # dibs uses (#88); it's stopped only when it reaches into theirs. A job holds its reservation,
        # or more while it borrows.
        outside_use: dict[int, int] = {}
        kept: dict[int, int] = {}  # of that, what stays: the guard won't stop its programs (#384)
        for v in verdicts:
            if v.kind != "job" and v.used is not None:
                outside_use[v.gpu_index] = outside_use.get(v.gpu_index, 0) + v.used
                if v.kind != "stop":
                    kept[v.gpu_index] = kept.get(v.gpu_index, 0) + v.used
        self._outside_vram = {str(g): used for g, used in outside_use.items() if used}
        self._note_kept_vram(now, kept)
        capacity_of = {g.index: g.vram for g in self.capacity.gpus}

        def holds(j: Job, g: int) -> int:
            return max(j.request.vram, usage.get(j.id, {}).get(g, 0)) if g in j.gpu_ids else 0

        def allowed(j: Job, g: int) -> int:
            others = sum(holds(o, g) for o in running.values() if o.id != j.id)
            free = capacity_of.get(g, 0) - others - outside_use.get(g, 0)
            if g not in j.gpu_ids:
                # A job that asked for no GPU may hold a little that nobody reserved: CUDA can't see a GPU
                # in it, but a browser's own GPU process opens one anyway (#246). A GPU job may not.
                return 0 if j.request.gpus else max(0, min(UNASKED_GPU, free))
            return max(j.request.vram, free)

        for job_id, per_gpu_pids in held.items():
            job = running[job_id]
            per_gpu = usage.get(job_id, {})
            peak = max(sum(pids.values()) for pids in per_gpu_pids.values())
            changed = job.peak_vram is None or peak > job.peak_vram
            if changed:
                job.peak_vram = peak
            over = [(g, used) for g, used in sorted(per_gpu.items()) if used > allowed(job, g)]
            if per_gpu and not over and not job.request.gpus and not job.gpu_unasked_told:
                job.gpu_unasked_told = True  # told once, the first time it's seen (#246)
                changed = True
                g, used = max(per_gpu.items(), key=lambda kv: kv[1])
                pid = max(per_gpu_pids.get(g, {}).items(), key=lambda kv: kv[1], default=(None, 0))[0]
                program = os.path.basename((procs.cmdline(pid) or [""])[0]) if pid else ""
                self._event("gpu_unasked", {"session": job.session, "job": job.id, "message": (
                    f"Job {job.id} ({job.name}) asked for no GPU, and {f'its program {program}' if program else 'it'} "
                    f"holds {format_size(used)} on GPU {g}: CUDA can't see a GPU in it, but a browser or a graphics "
                    f"library may open one anyway. A job without --vram may hold up to {format_size(UNASKED_GPU)} on "
                    "a GPU, and is stopped past that. To keep it off the GPU, use the program's own switch (a "
                    "browser's --disable-gpu).")}, now)  # fmt: skip
            if over and job.stop_reason is None:
                gpu, used = over[0]
                reserved = job.request.vram if gpu in job.gpu_ids else 0
                total = next((g.vram for g in self.capacity.gpus if g.index == gpu), None)
                early = now - (job.started or now) - self._asleep(job) < EARLY_STOP
                ask = vram_to_ask(max(used, job.peak_vram or 0), total, early=early)
                job.retry_vram = total if ask == "all" else parse_size(ask)
                job.stop_reason = (
                    f"{VRAM_STOP}{format_size_against(used, reserved)} VRAM on GPU {gpu}, "
                    f"reserved {format_size(reserved)}"
                    + (EARLY_WHY if early else "")
                )
                job.stop_requested = now
                changed = True
                log.info("job %d %s", job.id, job.stop_reason)
            if changed:
                self.store.update_job(job)
            if job.stop_requested is not None:
                self._push_stop(job, now)

        for event in guard.enforce(verdicts, self.config.guard_allow_folders):
            self._event("stop", event, now)
            log.info("guard stopped pid %d on GPU %d: %s", event["pid"], event["gpu"], event["command"])
        self.outside = [
            {
                "pid": v.pid,
                "gpu": v.gpu_index,
                "used": v.used,
                "command": procs.cmdline(v.pid) or [],
                "why": guard.WHY[v.kind],
            }
            for v in verdicts
            if v.kind in guard.WHY
        ]

    def _remember(self, verdicts: list) -> None:
        """Remember the programs that started GPU processes which were running when the guard
        started (torchrun, a Jupyter server, a pipeline script), so what they start next is spared.
        Never init, the session manager or dibs's own ancestors: they adopt orphans, and sparing
        them would spare everything."""
        remembered = {p for p in self.guard_parents if procs.alive(p[0], p[1])}
        for v in verdicts:
            if v.kind != "preexisting":
                continue
            parent = procs.parent(v.pid) or 0
            if parent <= 1 or parent in self._ancestors or procs.exe_name(parent) == "systemd":
                continue
            ticks = procs.start_ticks(parent)
            if ticks is not None:
                remembered.add((parent, ticks))
        if remembered != self.guard_parents:
            self.guard_parents = remembered
            self.store.set_meta("guard_parents", json.dumps(sorted(remembered)))

    # Internals ----------------------------------------------------------------------------------

    def _push_stop(self, job: Job, now: float) -> None:
        """Move a requested cancel or stop along: SIGTERM until it lands, then SIGKILL after a grace."""
        asked = job.cancel_requested if job.cancel_requested is not None else job.stop_requested
        if asked is None:
            return
        if now - asked >= KILL_AFTER:
            launcher.signal_job(job, signal.SIGKILL)
        elif job.id not in self._terminated and launcher.signal_job(job, signal.SIGTERM):
            self._terminated.add(job.id)

    def _finish(self, job: Job, result: dict, now: float) -> None:
        launcher.remove_job_tmp(self.paths, job.id)
        if job.sleep_at_start is not None:  # counted to the command's exit, so a later sleep isn't added
            slept = result.get("slept")
            job.asleep = max(0.0, (slept if slept is not None else self.slept()) - job.sleep_at_start)
        job.exit_code = result.get("exit_code")
        job.ended = result.get("ended") or now
        self._end_idle(job, now)  # an idle hold ends with the job (#180)
        job.cpu_seconds = result.get("cpu_seconds")
        if job.peak_mem is None:  # never sampled while it ran: the launcher's figure is all there is
            job.peak_mem = result.get("peak_mem")
        if job.request.vram and job.peak_vram is None and self._sees_processes:
            job.peak_vram = 0  # it reserved VRAM and never showed on a GPU dibs could see (#139)
        at_limit = bool(result.get("oom_killed")) and result.get("hit_limit") is not False
        if at_limit:  # it reached its limit, maybe after dibs's last sample: that's what killed it (#127)
            job.peak_mem = max(job.peak_mem or 0, _limit(job))
        oom = self._gpu_oom(job, result) if job.cancel_requested is None else None
        retry = self._retry_with(job, result, oom) if job.cancel_requested is None else None
        if retry is not None:
            request, how, reason = retry
            self._retry(job, f"{reason}; retrying" + (f" {how}" if how else ""), request)
            return
        if job.cancel_requested is not None:
            job.state = State.CANCELLED
        elif job.exit_code == 0 and job.stop_reason is None and not result.get("oom_killed"):
            job.state = State.DONE  # a process killed for RAM failed it even if the rest exited 0 (#125)
        else:
            job.state = State.FAILED
        if job.stop_reason:
            more = f"; resubmit with --vram {self._vram_text(job.retry_vram)}" if job.retry_vram else ""
            if more and not job.request.gpus:  # it asked for no GPU: maybe it needn't use one (#246)
                more = f"; keep its program off the GPU (a browser's --disable-gpu), or resubmit with --vram {self._vram_text(job.retry_vram)}"
            job.reason = job.stop_reason + more
        elif job.cancel_requested is not None:
            job.reason = "cancelled"
        elif oom:
            vram, why = oom
            same = "the same " if vram == job.request.vram else ""
            job.reason = f"{why}; resubmit with {same}--vram {self._vram_text(vram)}"
        elif result.get("oom_killed"):
            job.reason = _ram_kill_reason(job, result)
        else:
            job.reason = result.get("reason")
        if (at_limit or job.swap_stopped) and job.state == State.FAILED and (mem := self._more_ram(job)):
            job.reason += f"; resubmit with --mem {format_size(mem)}"  # as a VRAM stop says its size
        grown = bool(job.ram_limit and job.ram_limit > job.request.mem)
        if job.state == State.FAILED and grown and not at_limit and result.get("oom_killed") and (mem := self._more_ram(job)):
            job.reason += f"; resubmit with --mem {format_size(mem)}"  # it needed more than it reserved (#155)
        lost_borrowing = job.evicted or (result.get("oom_killed") and result.get("hit_limit") is False and job.borrowed_ram)
        if job.state == State.FAILED and lost_borrowing and not job.retry:  # dibs chose to start it there (#148)
            more = f" with --mem {format_size(mem)}" if job.grew_borrowed and (mem := self._more_ram(job)) else ""  # #182
            job.reason += f"; resubmit it{more}, or submit it with --retry so dibs runs it again by itself"
        self.store.update_job(job)
        self._terminated.discard(job.id)
        self._notify(job)
        if job.state == State.DONE:
            self._advise_used(job, now)

    def _advise_used(self, job: Job, now: float) -> None:
        """Tell a job's session, when the job finished well, that it asked for far more RAM or CPUs than it and
        its script's last runs used (#336): agents set their own requests, and trim them only if they hear.
        RAM: each run peaked under half the request, and 1G or more under it. CPUs: of 2 or more asked for,
        each run of 2 minutes or more kept under half of them busy. It takes OVER_ASK_RUNS runs that finished
        well, this one too. For RAM, the script's runs that ended otherwise count too when they show what it
        needs (#280), so a run cancelled after two minutes above half the request holds the advice back (#351), and
        so does a try with less that failed at start (#420). Each kind at most once an hour per script."""
        script = script_of(job.argv)

        def done(r: Job) -> bool:
            return r.state == State.DONE and r.started is not None and r.ended is not None

        def before(keep) -> list[Job]:
            """This job, and the newest other runs of its script that `keep` accepts, ADVISE_RUNS in all."""
            def wanted(r: Job) -> bool:
                return r.id != job.id and keep(r)

            others = (self.store.earlier_runs_of_script(job.cwd, script, limit=ADVISE_RUNS - 1, keep=wanted) if script
                      else self.store.earlier_runs(job.cwd, job.argv, limit=ADVISE_RUNS - 1, keep=wanted))  # fmt: skip
            return [job, *others]

        runs = before(done)
        if len(runs) < OVER_ASK_RUNS:
            return
        req, said = job.request, []
        name = script_name(job.argv) or os.path.basename(job.argv[0])
        # What it held in swap counts: its --mem holds that too (#257), and pages moved there under pressure
        # aren't in its RAM peak. Its newest runs that show what it needs, looked for past failed starts (#351, #406).
        shown = before(lambda r: done(r) or _shows_ram(r))
        peaks = [None if r.peak_mem is None else r.peak_mem + (r.peak_swap or 0) for r in shown]
        if None not in peaks and max(peaks) < req.mem / 2 and req.mem - max(peaks) >= GiB and not self._tried_less(job):
            said.append(("ram_over", f"Job {job.id} ({job.title or job.name}) peaked at {format_size(peaks[0])} of the "
                         f"{format_size(req.mem)} RAM it asked for. The last {len(shown)} runs of {name} peaked at "
                         f"{format_size(max(peaks))} at most: --mem {format_size(suggest_mem(max(peaks)))} would do."))  # fmt: skip
        ran = [r.ended - r.started - (r.asleep or 0.0) for r in runs]
        if req.cpus >= 2 and all(t >= OVER_ASK_CPU_RAN and r.cpu_seconds is not None for t, r in zip(ran, runs)):
            cores = [r.cpu_seconds / t for t, r in zip(ran, runs)]
            fewer = max(1, math.ceil(max(cores) * 1.25))
            if max(cores) < req.cpus / 2 and fewer < req.cpus:  # a single thread on 2 CPUs: 2 is no advice
                said.append(("cpu_over", f"Job {job.id} ({job.title or job.name}) kept {cores[0]:.1f} of the {req.cpus} CPUs "
                             f"it asked for busy. The last {len(runs)} runs of {name} kept {max(cores):.1f} at most: "
                             f"--cpus {fewer} would do."))  # fmt: skip
        for kind, message in said:
            key = f"advised:{job.session}:{kind}:{script or ' '.join(job.argv)}"
            if now - float(self.store.get_meta(key) or -math.inf) < ADVISE_EVERY:
                continue
            self.store.set_meta(key, repr(now))
            self._event("advice", {"session": job.session, "job": job.id, "message": message}, now)

    def _gpu_oom(self, job: Job, result: dict) -> tuple[int, str] | None:
        """For a job that crashed on CUDA's out-of-memory error (#382), the --vram to run it with and why. It
        is its own --vram when the card was full: it held no more than it asked for, or no larger ask exists."""
        start = result.get("output_start")  # None: the launcher of an older dibs, or it never started
        if not job.request.vram or job.stop_reason is not None or result.get("oom_killed") or not job.exit_code or start is None:
            return None
        tail = _output_tail(job.output, start)
        if not CUDA_OOM.search(tail):
            return None
        said = _held_by_error(tail)
        if said:  # it may have grown past dibs's last sample: this is what later runs are sized from
            job.peak_vram = max(job.peak_vram or 0, said)
        held, ask = job.peak_vram, job.request.vram  # with several processes, the error counts only one
        if not held:
            return ask, "ran out of GPU memory; dibs didn't see how much it held"
        if held > ask:
            total = min((g.vram for g in self.capacity.gpus if g.index in job.gpu_ids), default=None)
            early = job.ended - (job.started or job.ended) - job.asleep < EARLY_STOP
            size = vram_to_ask(held, total, early=early)
            larger = total if size == "all" else parse_size(size)
            if larger > ask:
                return larger, (f"ran out of GPU memory: it held {format_size_against(held, ask)}, reserved "
                                f"{format_size(ask)}" + (EARLY_WHY if early else ""))  # fmt: skip
        return ask, (f"ran out of GPU memory: the card was full. It held {format_size_against(held, ask)} of the "
                     f"{format_size(ask)} it reserved")  # fmt: skip

    def _retry_with(self, job: Job, result: dict, oom: tuple[int, str] | None = None) -> tuple[Request, str, str] | None:
        """For a job that failed for a resource reason and may run again: the request to run it with,
        how (after "retrying") and why. None when it isn't such a failure, or it can't fit."""
        if not job.retry:
            return None
        if job.evicted or (result.get("oom_killed") and result.get("hit_limit") is False and job.borrowed_ram):
            # It ran on borrowed RAM, dibs's choice rather than the job's, so it's always queued again,
            # outside the retry limit: it then can't borrow, so this happens once (#114).
            job.no_borrow = True
            reason = job.stop_reason if job.evicted else _ram_kill_reason(job, result)
            if job.grew_borrowed and (mem := self._more_ram(job)):  # it showed it needs more (#182)
                return replace(job.request, mem=mem), f"with --mem {format_size(mem)}, without borrowing", reason
            return job.request, "without borrowing", reason
        if len(job.attempts) >= MAX_RETRIES:
            return None
        if oom:
            vram, why = oom
            how = f"with --vram {self._vram_text(vram)}" if vram > job.request.vram else ""
            return replace(job.request, vram=vram), how, why
        if job.swap_stopped and (mem := self._more_ram(job)):  # sized from what it held in RAM and swap (#257)
            return replace(job.request, mem=mem), f"with --mem {format_size(mem)}", job.stop_reason
        if job.stop_reason and job.retry_vram and job.retry_vram > job.request.vram:
            return replace(job.request, vram=job.retry_vram), f"with --vram {self._vram_text(job.retry_vram)}", job.stop_reason
        if result.get("oom_killed") and result.get("hit_limit") is False:
            # The machine ran out, not the job's own limit: run it as it was, within RAM nobody reserved
            # if it had borrowed (#86).
            job.no_borrow = job.no_borrow or job.borrowed_ram
            if job.ram_limit and job.ram_limit > job.request.mem and (mem := self._more_ram(job)):
                return replace(job.request, mem=mem), f"with --mem {format_size(mem)}", _ram_kill_reason(job, result)
            return job.request, "without borrowing" if job.borrowed_ram else "", _ram_kill_reason(job, result)
        if result.get("oom_killed") and (mem := self._more_ram(job)):
            return replace(job.request, mem=mem), f"with --mem {format_size(mem)}", _ram_kill_reason(job, result)
        return None

    def _more_ram(self, job: Job) -> int | None:
        """The RAM to run a job killed at its RAM limit with: 25% more than it reached in RAM and swap
        (#257), rounded up to a whole gigabyte (#84); None when the machine hasn't that much."""
        mem = math.ceil(max((job.peak_mem or 0) + (job.peak_swap or 0), job.request.mem) * 1.25 / GiB) * GiB
        return mem if mem <= self.capacity.mem else None

    def _vram_text(self, vram: int) -> str:
        return "all" if self.capacity.gpus and vram >= max(g.vram for g in self.capacity.gpus) else format_size(vram)

    def _retry(self, job: Job, reason: str, request: Request) -> None:
        """Queue a job that failed for a resource reason again (#84): same id, same place in line, with
        the failed run on record and a note in its output. It never looks finished, so `dibs wait` and
        `dibs run` keep waiting: the agent needn't work out what happened and resubmit."""
        self._end_idle(job, job.ended if job.ended is not None else self.clock())  # it ends with its run (#290)
        job.attempts.append(
            {
                "started": job.started,
                "ended": job.ended,
                "exit_code": job.exit_code,
                "reason": reason,
                "request": asdict(job.request),
                "peak_mem": job.peak_mem,
                "peak_vram": job.peak_vram,
                "asleep": job.asleep,
                "gpu_idle": job.gpu_idle,
            }
        )
        # The next run's idle record starts empty: it kept the last run's, and closed an idle stretch that
        # run had open at its own first look, counting the gap between the runs as idle (#290).
        job.gpu_idle, job.gpu_idle_since, job.gpu_idle_held, job.gpu_idle_told = 0.0, None, None, None
        job.request, job.state, job.reason = request, State.QUEUED, None
        job.started = job.ended = job.exit_code = job.cpu_seconds = None
        job.cpu_ids, job.gpu_ids = [], []
        job.shim_pid = job.shim_ticks = job.unit = None
        job.stop_reason = job.stop_requested = job.retry_vram = None
        job.borrowed_ram = job.evicted = job.grew_borrowed = job.swap_stopped = False
        job.peak_mem = job.peak_shmem = job.peak_shmem_mapped = job.peak_vram = job.ram_limit = job.peak_swap = None
        job.peak_escaped = None
        job.vram_beside = 0
        job.sleep_at_start, job.asleep = None, 0.0
        with contextlib.suppress(FileNotFoundError):
            (self.paths.job_dir(job.id) / "exit.json").unlink()
        launcher.remove_job_tmp(self.paths, job.id)  # the next try starts with an empty one
        with contextlib.suppress(OSError), open(job.output, "a") as f:
            f.write(f"\ndibs: {reason} (try {len(job.attempts) + 1} of {MAX_RETRIES + 1})\n")
        self.store.update_job(job)
        self._terminated.discard(job.id)
        log.info("job %d %s", job.id, reason)

    def _shim_said(self, job: Job) -> str:
        """The last thing the job's launcher logged, as " (...)", for a job that was lost."""
        try:
            lines = (self.paths.job_dir(job.id) / "shim.log").read_text(errors="replace").splitlines()
        except OSError:
            return ""
        last = next((line.strip() for line in reversed(lines) if line.strip()), "")
        return f" ({last[:200]})" if last else ""

    def _lose(self, job: Job, now: float, reason: str, asleep: float | None = None) -> None:
        launcher.remove_job_tmp(self.paths, job.id)
        job.asleep = self._asleep(job) if asleep is None else asleep
        job.state, job.ended, job.reason = State.FAILED, now, reason
        self._end_idle(job, now)  # an idle hold ends with its run, not when dibs next looks (#290)
        self.store.update_job(job)
        self._notify(job)

    def _notify(self, job: Job) -> None:
        if job.snapshot and job.snapshot_kept is None:  # its copy goes, unless it wrote into it (#172)
            job.snapshot_kept = snapshot.clear(self.paths.job_dir(job.id) / "snapshot")
            if job.snapshot_kept:
                self.store.update_job(job)
        if job.state == State.FAILED:  # its session is told at its next dibs commands (#176)
            self._event("failed", {"session": job.session, "job": job.id}, job.ended or self.clock())
        for callback in self._callbacks:
            callback(job)

    def _retention(self, now: float) -> None:
        cutoff = now - self.config.keep_days * 86400
        old = self.store.finished_before(cutoff)
        for job in old:
            shutil.rmtree(self.paths.job_dir(job.id), ignore_errors=True)
        self.store.delete_jobs(j.id for j in old)
        self.store.delete_events_before(cutoff)
        lapsed = [k for k, v in self.store.meta_items("owed:") if now - json.loads(v).get("time", 0) > OWED_FOR]
        lapsed += [k for k, v in self.store.meta_items("seen:") if now - float(v) > TOLD_WINDOW]  # #176
        lapsed += [k for k, v in self.store.meta_items("advised:") if now - float(v) > TOLD_WINDOW]  # #169
        lapsed += [k for k, v in self.store.meta_items("told_advice_event:") if now - float(v) > TOLD_WINDOW]  # #221
        lapsed += [k for k, v in self.store.meta_items("hooked:") if now - float(v) > TOLD_WINDOW]  # #333
        lapsed += [k for k, v in self.store.meta_items("mailed:") if now - float(v) > TOLD_WINDOW]  # #333
        mail = self.paths.mail_dir
        for flag in mail.iterdir() if mail.is_dir() else ():
            with contextlib.suppress(OSError):
                if now - flag.stat().st_mtime > TOLD_WINDOW:
                    flag.unlink()
        staging = self.paths.state_dir / "snapshots"  # copies a submit never claimed (#172)
        for folder in staging.iterdir() if staging.is_dir() else ():
            with contextlib.suppress(OSError):
                if now - folder.stat().st_mtime > TOLD_WINDOW:
                    shutil.rmtree(folder, ignore_errors=True)
        self.store.delete_meta(lapsed)
        self._last_retention = now

    def _capacity(self) -> dict:
        return {
            "cpus": list(self.capacity.cpus),
            "mem": self.capacity.mem,
            "gpus": [
                {"index": g.index, "uuid": g.uuid, "name": g.name, "vram": g.vram} for g in self.capacity.gpus
            ],
            **({"igpu": {"pci": self.igpu[0], "jobs": self.capacity.igpu}} if self.igpu else {}),  # #274, #276
        }

    def _view(self, job: Job, now: float, current: Plan) -> dict:
        view = job_to_dict(job)
        if job.id in self._igpu_busy:  # #274
            view["igpu_busy"] = self._igpu_busy[job.id]
        if job.state == State.QUEUED:
            p = current.predictions.get(job.id)
            if self._on_hold(job, hold := self._hold(now)):  # #342
                view["held"] = {"until": hold["until"], "why": hold["why"]}
            elif why := self._disk_holds([job], now).get(job.id):  # #378: no end time to give
                view["held"] = {"until": None, "why": why}
            view.update(
                position=p.position if p else None,
                predicted_start=p.start if p else None,
                predicted_end=p.end if p else None,
                waiting_for=p.reason if p else "",
                lacks=list(p.lacks) if p else [],
                behind=p.behind if p else None,
                after=dict(zip(("id", "over", "estimate"), p.after)) if p and p.after else None,
            )
            # What its session's run times did to its place (#385), once that's a minute or more.
            later = self._moved.get(job.id, 0.0)
            if abs(later) >= 60:
                balance = self._balances[job.id]
                view["placed"] = {"later": later, "over": balance.over, "under": balance.under}
            kept = self._planned_outside_vram()
            big = [g.index for g in self.capacity.gpus if g.vram >= job.request.vram]
            if big:  # the card "all" would take, as the planner names it
                view["beside_gpu"] = min(big, key=lambda g: kept.get(g, 0))
                view["vram_beside"] = self._beside_all(job.request, [view["beside_gpu"]])
        elif job.state == State.RUNNING:
            started = (job.started or now) + self._asleep(job)
            view["asleep"] = self._asleep(job)
            view["expected_end"] = current.running_ends.get(job.id, started + job.request.time)
            view["over_estimate"] = max(0.0, now - (started + job.request.time))
            own = self._job_cpu_seconds(job)  # for CPU use on dibs show's peak line (#175)
            if own is not None:
                view["cpu_seconds"] = own
            # What it holds now, for dibs top's meters (#309): RAM as _outside_mem takes it off what's in
            # use (at its reservation while dibs can't see it), and swap.
            view["mem_in_use"] = self._held.get(job.id, job.request.mem) + self._escaped.get(job.id, 0)
            view["swap_in_use"] = self._swap.get(job.id, 0)
            view["swap_limit"] = swap_limit(job)
            if job.gpu_idle_since is not None:  # whether the notice of its idle hold has reached anyone (#383)
                view["notices_read_to"] = self._read_to(job.session, now)
        return view

    def _read_to(self, session: str, now: float) -> float | None:
        """When the newest notice this session has read was recorded, None if it has read none (#383): a session
        that runs no command gets no notice, however long its job holds the GPU idle. It was read then or later."""
        times = [float(v) for key in (f"told:{session}", f"told_advice:{session}") if (v := self.store.get_meta(key))]
        times += [e["time"] for e in self.store.events(now - TOLD_WINDOW)  # advice read from a job's own folder (#221)
                  if e["kind"] == "advice" and e.get("session") == session
                  and self.store.get_meta(f"told_advice_event:{e['event_id']}") is not None]  # fmt: skip
        return max(times, default=None)

    def _swap_shown(self) -> dict | None:
        """The machine's swap for dibs top's swap meter (#309): its size, and what programs outside dibs
        hold in it, being what's in use less what the running jobs' scopes hold. None without swap."""
        info = self.swapinfo()
        if info is None or info[0] <= 0:
            return None
        total, used = info
        return {"total": total, "outside": max(0, used - sum(self._swap.values()))}

    def _asleep(self, job: Job) -> float:
        """How long the machine has slept since a running job started (#76); 0 for jobs started
        before dibs kept count."""
        if job.state != State.RUNNING:
            return job.asleep
        return max(0.0, self.slept() - job.sleep_at_start) if job.sleep_at_start is not None else 0.0


_lock_fd: int | None = None  # held for the daemon's whole life


def _setup_logging(paths: Paths) -> None:
    # Size-capped while running, so even an error repeating every second can't fill the disk.
    handler = logging.handlers.RotatingFileHandler(paths.daemon_log, maxBytes=LOG_MAX, backupCount=1)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)


def run_daemon(env: Mapping[str, str] = os.environ) -> int:
    """Run the daemon in this process until it's told to stop. Returns an exit code."""
    global _lock_fd
    # The CLI sets SIGPIPE to its default for `dibs queue | head`. The daemon must outlive a client
    # that hangs up before its answer: then writing it raises BrokenPipeError instead (#82).
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    paths = get_paths(env)
    ensure_dirs(paths)
    fd = os.open(paths.lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return 0  # another daemon is already running here
    _lock_fd = fd
    _setup_logging(paths)
    try:
        config = load_config(paths.config_file)
        backend = open_backend(env)
        igpu = procs.find_igpu()  # #274
        capacity = build_capacity(config, detect_cpus(), detect_mem(), backend.list_gpus(), igpu=igpu is not None)
    except (ConfigError, ValueError, OSError) as e:
        log.error("can't start: %s", e)
        print(f"dibs: can't start: {e}", file=sys.stderr)
        return 1
    use_systemd = launcher.systemd_available(env)
    suspend = _suspend_for(backend, use_systemd, paths)
    daemon = Daemon(paths, config, capacity, backend, use_systemd=use_systemd, programs=procs.big_programs,
                    set_mem_limit=launcher.set_memory_max if use_systemd else None,
                    panes=lambda: procs.pane_cpu(PANE_SCOPES), disk_free=procs.disk_free, written=procs.written_bytes,
                    swap_free=procs.swap_free, swapinfo=procs.swapinfo, igpu=igpu, cpu_heat=procs.cpu_temp, throttled=procs.heat_throttled_ms,
                    suspend=suspend)  # fmt: skip
    daemon.recover()
    if suspend is not None:
        suspend.gave_up = daemon._restore_failed
        suspend.start()
    gpus = ", ".join(f"GPU {g.index} {format_size(g.vram)}" for g in capacity.gpus) or "no GPUs"
    log.info(
        "dibs %s started (pid %d): %d CPUs, %s RAM, %s; guard %s",
        build_id(), os.getpid(), len(capacity.cpus), format_size(capacity.mem), gpus, config.guard,
    )
    try:
        asyncio.run(daemon.serve())
    finally:
        daemon.close()
    return 0
