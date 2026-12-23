# How dibs works

One scheduler per user runs in the background and owns the queue. The `dibs` command talks to it
over a Unix socket, and starts it if it isn't running. With `dibs setup`, a systemd user service
keeps it running from login on, guard included. The queue lives in SQLite, so a crash or restart
loses nothing, and jobs keep running while the scheduler is down. Every second the scheduler
starts what can start, notices what has finished, measures memory, and looks at the GPUs.

## Who goes next

If two jobs both need the whole machine and one takes a minute while the other takes ten, the
one-minute job goes first: its agent is unblocked nine minutes sooner, and the long job starts only
a minute later.

Each job is due at its submit time plus its estimate, and the job due first goes first. That gives
three guarantees:

1. **Shortest first.** Jobs submitted around the same time run shortest first.
2. **No starvation.** Once a job's place in line comes due (for a job at the default priority,
   after it has waited its estimate), no newer job can pass it.
3. **No crowding out.** A session's queued jobs line up behind each other, so an agent that queues
   fifty jobs interleaves with everyone else instead of going ahead of them all. A job lines up
   only behind its session's jobs that are still waiting: when one starts or is cancelled, the ones
   after it move up, so a busy session's line never runs ahead of the clock (#150).

Every queued job gets a place on a timeline: the earliest moment it fits for its whole estimated
run, around the running jobs and the places already given to the jobs ahead of it. A small job
whose place is "now" starts now, so gaps get filled without delaying anyone. A job past its
estimate is assumed to need another 10% of it (at least a minute), and nothing is ever stopped for
running long: the estimate only orders the queue. `dibs top` draws it live, in a panel per agent:
its running jobs, then its waiting jobs' bars on a timeline that every panel shares. Its meters
show, for CPU and each GPU, what jobs reserved (in their colours), what programs outside dibs use
(grey) and what's free. For RAM and swap, each job's segment is what it holds now (`█`), then, in a
shade of its colour (`▓`), the rest of its reservation on the RAM meter, or of its swap limit on the
swap meter: half its RAM request, none for an `--exclusive` job (#309, #331). Programs outside dibs are
grey (`▒`), and free space is light (`░`). With `borrow_ram` on, dibs lends RAM jobs reserved but aren't
using (below), so reservations can add up past the RAM. When they do, what's in use stays to scale, the shaded parts
shrink to fit what's left, and the meter's right edge turns the warning colour. Its load row shows the
machine's busy cores over the last 10 minutes. RAM in use outside dibs is never handed out; CPU busy outside dibs is
only shown, since dibs still starts a job on cores another program keeps busy: the job's threads
then come first on them (#152).

**Priority.** `--priority N` (1 to 10, default 5) lets an agent say a job is urgent. A higher
priority makes the job count as shorter in line (at 10, a tenth of its estimate), so it goes ahead
sooner, and its session's next job pays that time back: it lands that much later than it would
have. A lower priority does the reverse and earns the next job a head start, up to an
hour. Priority moves an agent's own work around but can't take other agents' share, so an agent
that always picks 10 gains nothing after its first job. What a session owes lapses after a day.

**Run times.** How long a session's jobs really ran moves its place in line too (#385). The time
its jobs ran past their estimates, running now or ended in the last day, however they ended, less
the time its jobs that finished well gave back by ending early (never more than a job ran), is its
balance, up to an hour each way. Every waiting job of the session goes that much later, or earlier,
but never earlier than its own submit, so credit passes no job that had already come due. Time the
machine slept doesn't count. `dibs submit` and `dibs show` say how far a job moved and why.

`dibs queue` says why each waiting job waits, e.g. `needs 6 CPUs (2 free), 4G VRAM (3G free)`.

## What a job gets, and what's enforced

| | How | Where |
|---|---|---|
| CPU cores | pinned to its cores, with first claim on them (its scope's `CPUWeight` is 1000, other programs' 100); `OMP_NUM_THREADS` and the like set to match | Linux (first claim: systemd user session) |
| RAM | its own systemd scope with `MemoryMax`, and `MemorySwapMax` at half its request (none for `--exclusive`): going over spills into swap up to that, and past it kills the job, not its neighbours; when the kernel kills only one of its processes, dibs stops the rest within a second or two (with `--retry`, dibs runs it again with more). A job at its own limit whose processes all wait on memory 40% of the time for 10 seconds is stopped the same way, sized from what it held in RAM and swap, before systemd-oomd would stop the biggest thing in the session; the plan counts a job's swap with its RAM, so pages moved to swap aren't handed out again (#257). A job nearing its limit may grow past its reservation, a quarter of it at a time, into RAM no job reserved; the planner counts it at its raised limit, so that RAM is never handed out twice (#155) | systemd user session |
| VRAM | watched every second; a job may borrow VRAM nobody reserved, and one that reaches another job's is stopped, with the reason (with `--retry`, run again with more). One that crashes on CUDA's out-of-memory error gets the same, or keeps its request when the card was full (#382) | NVIDIA (NVML or nvidia-smi), AMD (amd-smi) |
| Integrated GPU | `--igpu` jobs, `igpu_jobs` at a time (1 by default; 0 hands it out to none), get their OpenGL (EGL, GLX) and Vulkan pointed at it; its memory is shmem in the job's scope, so `--mem` holds it. Every 10 s dibs reads how busy each job keeps it, from its processes' DRM fdinfo; a job seen keeping it 5% busy or more holds a seat whether or not it asked, and its session is told once (#274, #276). It counts how many jobs use it, not how hard: one heavy render can still make the screen it draws stutter | an Intel GPU, through Mesa |
| Which GPUs | `CUDA_VISIBLE_DEVICES` (NVIDIA) or `ROCR_VISIBLE_DEVICES` (AMD) shows a job only its GPUs, and none to a job without `--vram` | |
| GPU use outside dibs | the guard stops it within about a second, after writing into its output how to queue it | daemon running |
| RAM use outside dibs | when the machine runs short of memory, the guard stops the largest program outside dibs that holds a tenth of the RAM or more, before any job if it holds a quarter (#308), after writing into its output why and how to run it as a job | daemon running |
| Time | never enforced: the estimate only orders the queue | |

`dibs info` shows what's enforced on your machine.

**RAM other programs use.** Browsers, editors and the agents themselves use RAM too, and dibs
doesn't hand that out. It measures the RAM in use outside its jobs (in use, minus what each job
holds) and plans with its highest value over the last 30 seconds, so a job doesn't start into RAM
a busy program let go of for a moment. A program a job started counts as the job's even after it
leaves the job's scope, as snapd moves a snap app (Chromium, chromedriver) into a scope of its own:
dibs follows its processes back to the job's shim. The job's `--mem` doesn't hold such a program,
and its session is told once (#265). A job that doesn't fit beside it waits with a reason like
`needs 12G RAM (10G free, 6G in use outside dibs)`.

**GPU memory other programs hold.** A program outside dibs that dibs won't stop keeps its GPU memory,
so dibs doesn't hand that out either: a job that doesn't fit beside it on a GPU waits, with a reason
like `needs 6G VRAM (4.6G free, 3.4G in use outside dibs)`. With `guard = "off"` or `"warn"` that's
every program outside dibs; with the guard on, the ones it leaves alone (above). A program the guard is
about to stop isn't counted. As with RAM, dibs plans with the most held over the last 30 seconds, and
takes it first from any memory `vram` keeps back from jobs. A job asking for all of a GPU
(`--vram all`, or as much as it has) doesn't wait for those programs: it gets what they leave, once no
other job holds memory there, and is told so: `all of GPU 0 (7.6G, with 0.4G in use outside dibs)`.
Its `DIBS_VRAM` is that size. In every mode, `dibs top` and `dibs queue`
show what's used outside dibs, and a job may borrow only what those programs leave.

**Timing runs.** `--exclusive` gives a job the machine to itself, for benchmarks: it waits until no
other job is running, and no job starts beside it. It is still pinned to its own `--cpus` and sees
only its own GPUs; in the plan it holds everything.

**RAM by request.** A running job counts at the RAM it asked for, or at the limit it grew to past it:
dibs doesn't guess that a job will use less than it asked for (#339). Agents do reserve more than
their jobs use, so when a job and its script's last runs used far less, its agent is told what
`--mem` would do (#336); until agents trim their requests, jobs wait for RAM that sits reserved and
unused. A job may still grow past its request into RAM nobody reserved (#155), and while nobody has
reserved it (headroom other jobs were launched with counts as taken), a job launches with its hard
limit a step above its request, so a quick jump past the request isn't killed (#249). The plan still
counts the request, so a job that starts later may reserve that RAM; if the first job then jumps into
it, it counts at that limit from then on, and is the first given back when the machine runs short.

**Asks that keep others waiting.** When a job has run 5 minutes, has held under half of the GPU
memory or the RAM it asked for, and another job waits for that resource and would have enough of it
free if the running job counted at what it has held, its session is told once: which jobs wait,
what it asked for and held, and what `--vram` or `--mem` would size its next run (#361). A session
gets one such notice per script and resource an hour at most. Nothing is stopped or resized.

When a session's jobs of one script wait for GPU memory behind its own running jobs, and the
script's last 3 or more finished runs held so little that two could share the card on smaller asks,
the session is told the numbers instead, at most once an hour per script (#413). A job that sizes
its work from `DIBS_VRAM` may need its ask, and the message says so.

**RAM by use**, with `borrow_ram = true`. Each job keeps its own reservation as a hard cap. To let
others use what sits idle, dibs plans with what a running job uses: the most it
used over the last ten minutes, with no margin, never more than its limit (for ten minutes after dibs
restarts, its peak so far). For its first ten minutes, while it may still be growing, a job counts at
least at half its reservation, or half its earlier runs' peak if it has some (#266); it counts whole
once it grew past its reservation or while dibs can't see what it holds, and an exclusive job always
counts whole.
Any job may start in the RAM this frees (#148), as long as it leaves the machine `ram_reserve` free
by that count (1.5G by default): it is marked as borrowing and runs with a high OOM score, and a job
grows into such RAM on the same terms. No job starts this way while pressure is above 10%.

**Running short**, with either setting. The machine is short of memory when less than `ram_reserve`
is available and swap is nearly full (under 2G free) or memory pressure (PSI some avg10) reaches
10%, or when pressure stays above 40% with less than a fifth of the RAM available; with room in swap
and no pressure, the kernel first moves idle programs' memory there. Pressure from a job waiting on
memory at its own limit is that job's: it doesn't count. After 10 seconds short, dibs stops one thing
itself rather than wait for the kernel's OOM killer, which acts only after minutes of thrashing: a
program outside dibs that holds a quarter of the RAM or more, since while it grows, stopping jobs only
frees RAM it takes at once (#308); else, with swap nearly full, the job that spilled the most into it
past its limit; else a job that grew into RAM other jobs reserved, else the newest borrower, else the
largest program outside dibs if one holds a tenth of the RAM or more (see the guard below); one per
stretch of shortage. If the kernel gets there first, it kills a borrower rather than anything else. A
borrower submitted with `--retry` runs again within RAM nobody reserved, outside its retry limit,
since starting it there was dibs's choice; any other fails with a note to resubmit.
Pressure with RAM to spare stops nothing: it comes from one job stalling inside itself, at its own
limit or while the kernel compacts memory for huge pages, or from the minute after a real shortage,
while pages pushed out to swap come back in (pressure stayed at 99.5% for a minute with half the RAM
free).

**Momentum.** For a project working better than expected and held up by another project's jobs,
the user can agree to a boost: the agent asks them in plain words and, after their yes, records it
with `dibs momentum --for 6h --why "…"`. dibs accepts it only while another project's jobs are in
the way, for one project at a time; the project's jobs then count as a quarter of their estimates,
with no payback, until it runs out. `dibs queue` shows it, and every grant is logged.

**The guard.** It stops GPU processes that aren't dibs jobs. It leaves alone other users'
processes, programs listed in `guard_allow`, programs in a folder listed in `guard_allow_folders`
(below), programs launched from the desktop, and work that was
already running when it was switched on (including what that work starts later, like torchrun
restarting a worker), and lists all of them in `dibs queue`. "Launched from the desktop" means the
process runs in the scope a desktop launcher gives an app (`app-gnome-…`, `app-…@….service`), for an
app that doesn't host a shell: terminals and editors with a built-in terminal, where agents run,
are still policed, and so is a process an agent detached with `nohup` or `setsid`, which keeps its
terminal's scope. `guard_desktop = false` polices desktop programs too. On AMD machines it only looks at processes with the ROCm compute device
(`/dev/kfd`) open, so a desktop's graphics clients are never touched. `guard = "warn"` only lists
offenders; `guard = "off"` turns stopping off. In either, and for what it leaves alone, GPU memory used
outside dibs is still counted (above).

**Folders left alone.** `guard_allow_folders` exempts a project by where it runs, such as one that
drives hardware in real time and can't wait in line. A program whose working folder is inside a listed
folder, and everything it starts, is never stopped by the guard (on the GPU, or when RAM runs short) and
gets no notice about heavy work outside dibs. A program counts as inside a folder when it, or a program
it runs under, works there, so one that changed folder still counts; dibs looks no higher than the
program's terminal, so a tmux server started in a listed folder doesn't exempt every pane. When dibs
stops a program that started one in a listed folder, that one is spared. A background program whose
starter has exited counts only by its own folder. What these programs use still counts as used outside
dibs.

The guard also watches RAM, but only while the machine is short of it (the test above). Then it
stops the largest program outside dibs that holds a tenth of the RAM or more (one that holds a
quarter goes before any job, #308), writing into its
output what it held, why it was stopped and the `dibs run --mem` command that keeps it from
happening again. Left running, such a program stalls everything for minutes until the kernel's
OOM killer kills whatever is largest, a job or the program itself, and systemd may then stop the
terminal it ran in, the agent with it. It leaves alone what it leaves alone on the GPU, the agent
CLIs themselves, and any program an agent runs under (the tmux server, a pane's shell), since
stopping a program stops what it started; a job is never stopped this way, since it holds the RAM
it reserved. Only
programs where agents work qualify: in a tmux or VTE terminal pane (`tmux-spawn-*`, `vte-spawn-*`
scopes), or started by an agent CLI, as in an editor's terminal; snap apps, the desktop shell and
user services never do. A note in a stopped program's output can be lost (a pipe through `grep`, a
log nobody reads), so the agent's session also gets it, once, from its next `dibs` command; this
holds for GPU stops too.

CPU-heavy work outside dibs is never stopped: jobs have first claim on their cores (#152), and when
a terminal pane keeps a sixth of the machine's cores busy for two minutes (from its cgroup's CPU
time), dibs tells that pane's agent at its next `dibs` command which program it was and the
`dibs run --cpus` line to queue it with (#158). The program named is the one the agent ran, the
process its command shell started, whose processes together keep the most cores busy: a busy browser
helper or compiler is named as the script or build that started it. What the agent CLI started
itself, with no shell in between, such as a tool server, isn't named: the agent never ran it as a
command. Each program gets a notice at most once an hour per pane, a script whatever its arguments,
so in a terminal that subagents share, one program's notice doesn't hold back another's (#170).
Nothing is written into the program's own output, which may be data.

**A low disk.** Under 5G free on a disk the jobs use, every `dibs` command says so, and a job that
is writing it nearly full is stopped. A fast drop no bigger than one the disk got back in the last
10 minutes, as a scratch file written again makes, is left a second to see whether it goes on
(#388). A session whose job dibs named as the writer, in that line, a
notice or a stop, in the last 30 minutes, starts no new job in a folder on that disk until it is
over 5G free again (#378). Its running jobs go on, and other sessions' jobs are unaffected.
`dibs queue` and `dibs show` say why a held job waits.
When the drop comes mostly from outside dibs, the terminal whose programs wrote the most in the
last 10 minutes is told, at most once an hour: if they wrote 0.5G or more and the disk has been down
by half of that for a minute, so scratch files deleted at once draw nothing (#417). Nothing outside
dibs is stopped, and programs in `guard_allow_folders` are left out.

**A laptop's sleep.** GPU work running when the machine sleeps may not come back: the NVIDIA
driver's save of GPU memory can fail, leaving the job spinning with its memory held and the GPU
idle. So while jobs hold GPU memory, dibs holds a "delay" sleep lock from logind. When logind says
the machine is about to sleep, dibs pauses each of those jobs' CUDA state with the CUDA driver's
checkpoint API (driver 570 or later), from a process of its own: a job's GPU memory moves into its
RAM, its RAM limit lifted for the pause, and the sleep goes on. After the wake dibs restores them,
and no job starts until it has. A restore that fails is tried again every 5 seconds, since the
driver can wake a few seconds after the machine; after 5 minutes the job's session is told (#293).
This needs NVML, a systemd user session, `gdbus` and `systemd-inhibit`. Without it, a job that was
using the GPU when the machine slept and then holds its memory idle for a minute after the wake
gets its session told that its work most likely didn't survive (#292): with NVML, by the job's own
use of the GPU; with nvidia-smi alone, only when no other job holds memory on that GPU. dibs
doesn't read AMD GPUs' use yet, so on AMD nothing is said.

**Sizing.** `dibs show ID` lists a job's peak RAM (memory in use, not file cache) and peak VRAM.
`dibs submit` shows what earlier runs of the same command in the same folder used:

```
Earlier runs of this command here:
  #41 done after 19m (estimated 40m): 2.9 of 6 CPUs, RAM 2.8G of 6G, VRAM 4.1G of 5G
```

## Commands

| | |
|---|---|
| `dibs submit [resources] -- CMD …` | queue a job; prints its id, when it's expected to start, and earlier runs |
| `dibs run [resources] -- CMD …` | queue it, show its output, exit with its exit code |
| `dibs queue [--all] [--mine]` | running and queued jobs (`--all`: and the last day's finished ones) |
| `dibs top` | the live view from the demo, a panel per agent; the arrows, PgUp/PgDn, Home/End or the mouse wheel scroll it |
| `dibs show ID` | everything about one job |
| `dibs wait ID… [--timeout 9m]` | wait for jobs to end (exit 124 when the timeout runs out) |
| `dibs logs ID [-f] [-n N]` | a job's output |
| `dibs cancel ID…` | cancel queued or running jobs |
| `dibs info` | what dibs hands out and enforces |
| `dibs setup [--dry-run] [--undo]` | tell your agent CLIs about dibs, keep dibs running |
| `dibs agent-help` | the full instructions agents follow |
| `dibs daemon start\|stop\|restart\|status` | the scheduler itself; stopping it never stops jobs |

Resources: `--cpus N --mem SIZE --time DURATION` are required, plus `--vram SIZE` for a GPU
(`--gpus 2` for two); `all` asks for a whole machine or a whole GPU. `--priority N` is optional. Sizes are binary (`16G` is 16
GiB); times look like `90s`, `20m`, `1h30m` or `2d`. Commands that show something take `--json`.
The command runs in the current folder with the current environment, so virtualenvs work.

## Configuration

dibs hands out every CPU, the RAM not in use by other programs, and every GPU it finds.
`~/.config/dibs/config.toml` can hold some back:

```toml
cpus = 20            # hand out only this many CPUs (the lowest-numbered ones)
mem = "24G"          # and at most this much RAM
gpus = [0]           # manage only these GPUs
vram = "7.5G"        # at most this much VRAM per GPU
guard = "all"        # "all" stops GPU processes outside dibs, and the largest program outside dibs
                     # when memory runs short; "warn" only lists them, "off" stops nothing
guard_allow = ["ollama"]
guard_allow_folders = ["~/robot"]  # leave alone programs working here, and what they start
guard_desktop = true # leave alone GPU programs launched from the desktop (not terminals or editors)
borrow_ram = false   # true plans RAM by use: jobs start in RAM others reserved but aren't using
huge_pages = false   # true lets jobs have transparent huge pages; off, a job never waits on the
                     # kernel to find or make one
ram_reserve = "1.5G" # less available than this, with swap nearly full or pressure, is a shortage;
                     # a launch's headroom leaves it free, and so do jobs started by borrow_ram
keep_days = 14       # how long finished jobs' logs are kept
agent_files = ["~/.cursor/rules/dibs.mdc"]   # more instructions files for dibs setup
```

Run `dibs daemon restart` after changing it; running jobs keep running.

## Files

| | |
|---|---|
| `~/.config/dibs/config.toml` | the configuration above |
| `~/.local/state/dibs/dibs.db` | the queue and job history, with each job's environment; only you can read it |
| `~/.local/state/dibs/jobs/ID/output.log` | a job's output, unless it was given `-o FILE` |
| `~/.local/state/dibs/daemon.log` | what the scheduler did, size-capped |
| `$XDG_RUNTIME_DIR/dibs/dibs.sock` | the socket the `dibs` command talks to |
| `~/.config/systemd/user/dibs.service` | the service `dibs setup` installs |
| `~/.config/systemd/user/{tmux,vte}-spawn-.scope.d/50-dibs.conf` | keeps a terminal pane, and the agent in it, running when the kernel kills a program there for lack of memory (`OOMPolicy=continue`) |
| `~/.config/dibs/setup.json` | what `dibs setup` changed, so `--undo` can put it back |
| `~/.local/share/dibs-install/record` | what `install.sh` added, so `--uninstall` removes only that |

`dibs setup` also adds a marked block to each agent CLI's instructions file it finds
(`~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`, `~/.config/opencode/AGENTS.md`,
`~/.pi/agent/AGENTS.md`, `~/.gemini/GEMINI.md`, and the files in `agent_files`), plus a Claude Code
skill. Where /tmp is a tmpfs, the block also says in one plain line that /tmp is stored in RAM.
`dibs setup --undo` puts every file back as it was, keeping edits you made since.

The full design, with the reasoning behind each choice, is in
[docs/superpowers/specs/2026-11-13-dibs-design.md](superpowers/specs/2026-11-13-dibs-design.md).
