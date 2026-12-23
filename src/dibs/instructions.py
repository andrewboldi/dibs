"""What agents are told about dibs: a short block for their always-loaded instructions file, and
the full instructions (`dibs agent-help`, and the Claude Code skill)."""

BEGIN = "<!-- dibs:begin -->"
END = "<!-- dibs:end -->"

BLOCK = """\
## Heavy jobs and the GPU: use dibs

This machine's GPUs, and its CPU cores and RAM for heavy work, are shared with other agents
through `dibs`, a job queue. Anything that uses a GPU must run through dibs: GPU processes
started any other way are stopped within seconds. Also queue CPU- or RAM-heavy work that runs
for more than a minute or two, every step of it and not only the GPU step: when the machine runs
short of memory, dibs stops the largest program running outside it.

    dibs submit --title "Train the model for 3 epochs" --cpus 4 --mem 16G --vram 6G --time 20m -- python train.py

Give every job a --title saying what it does in plain words: the user watches `dibs top` to see
what's running, and a script name or label means nothing to them. Then `dibs wait ID` (in the
background if your commands time out), `dibs logs ID`, `dibs queue`.
Run `dibs agent-help` before your first job: it explains how to size a request.

Lines starting with `dibs:` are messages to you from dibs, in a command's output or after a tool
call. Read them, and don't filter them out of dibs's output."""

# Added to the block by `dibs setup` where /tmp is a tmpfs: the fact, with no advice either way (#165).
TMP_IN_RAM = "/tmp on this machine is stored in RAM (a tmpfs), not on disk."

AGENT_HELP = """\
# dibs: share this machine's GPUs, CPUs and RAM with the other agents

This machine runs several coding agents at once. Its GPUs, CPU cores and RAM are shared through
dibs, a job queue: you say what a job needs and how long you expect it to take, and dibs runs it
when those resources are free, so jobs never crash each other by running out of memory.

Lines starting with `dibs:` are messages to you from dibs, in a command's output or after a tool
call. Read them, and don't filter them out of dibs's output.

## When to use it

- Anything that uses a GPU: training, fine-tuning, inference, evals, benchmarks, tests that touch
  CUDA, a model server. A GPU process started outside dibs is stopped within seconds, with a
  message saying how to resubmit it.
- Work that keeps several CPU cores or a lot of RAM busy for more than a minute or two: big builds,
  data processing, CPU training, long test suites. That includes the CPU steps of a pipeline whose
  GPU step already runs through dibs. When the machine runs short of memory, dibs stops the largest
  program outside it (one holding a tenth of the RAM or more), with a message saying why and how to
  run it as a job, which your next dibs command repeats: a job gets the RAM it reserved, so it is
  never stopped that way. CPU-heavy work outside dibs isn't stopped, but when a program in your
  terminal keeps many cores busy for a couple of minutes, your next dibs command says so.
- Not needed for quick commands: git, editing, small scripts, light unit tests.

## Submitting

    dibs submit --title "Train the model for 3 epochs" --cpus 4 --mem 16G --vram 6G --time 20m -- python train.py --epochs 3

- `--title TEXT`: what the job does, in plain words, for the person watching `dibs top`, like
  "Train the image classifier for 3 epochs" or "Run the parser tests on the new grammar": not a
  script name, an id or an abbreviation. Give every job one, in at most 80 characters.
- `--cpus N`: CPU cores. The job is pinned to exactly these, and OMP_NUM_THREADS and friends are
  set to N.
- `--mem SIZE`: RAM, like 16G or 512M. Where the system allows it, a job that goes over spills into
  swap, up to half its --mem more, and keeps running, slower whenever it touches what went there.
  Past that it is killed, all of it, even when only one of its processes went over, and a job that
  waits on swap most of the time is stopped, with the --mem to ask for (with --retry, dibs runs it
  again with that). While RAM nobody reserved is free, a job's limit sits a step (a quarter of --mem,
  at least 1G) above it, so a quick jump past --mem stays in RAM; a job that starts later may
  reserve that RAM, so a job that jumps into it is the first stopped if the machine runs short.
  dibs counts a running job at what it reserved, however little of that it uses, so other jobs
  wait for RAM yours reserved and doesn't use: dibs tells you when a job and its last runs used far
  less than they asked for. A job that nears its --mem may grow past it into RAM no other job
  reserved; if the machine then runs short, a job grown that way is the first one stopped. (Where
  borrow_ram is on, dibs also starts jobs in RAM others reserved but aren't using, and grows jobs
  into it and, while the machine has RAM free, into the room it keeps beside other jobs; those are
  stopped first when the machine runs short: with --retry dibs runs one again, otherwise it fails
  with a note to resubmit it.) Only --mem is promised: size it for the job's real peak.
- `--vram SIZE`: GPU memory on each GPU it uses. Leave it out for a CPU-only job: CUDA can't see a
  GPU in it then, though a browser or a graphics library may still open one. Such a job may hold up
  to 64M on a GPU, and is stopped past that; to keep a program off the GPU, use its own switch (a
  browser's --disable-gpu). A job may use more VRAM than it reserved while nobody else needs that memory,
  but it is stopped as soon as it reaches memory another job reserved. A job keeps the GPU memory
  it took until its processes free it or exit, so a long CPU-only stretch after the GPU work can be
  a job of its own, without --vram.
- `--gpus N`: more than one GPU (each with --vram).
- `--igpu`: the machine's integrated GPU, where there is one, to render on through OpenGL or Vulkan
  (Blender's EEVEE, a simulator's renders, a headless browser's WebGL): not CUDA or PyTorch. dibs
  points the job's OpenGL and Vulkan at it and gives it to one job at a time, since it also draws the
  screen; its memory comes out of --mem. It's far smaller than the NVIDIA GPU, but free while that
  one is busy. It works beside --vram, for a job that computes there and draws here. A job seen
  keeping it busy without --igpu holds it all the same.
- `--time DURATION`: your honest estimate, like 90s, 20m or 1h30m. It only decides the order:
  shorter jobs go first, and once a job's place in line comes due (at the default priority, after
  waiting its estimate) newer jobs can't pass it. Nothing is ever stopped for running longer than its estimate.
  How long your jobs really ran counts too: after jobs run past their estimates, your waiting jobs go
  later in line, and after jobs finish well under them, earlier (up to an hour, over the last day).
  `dibs submit` tells you when your session's recent jobs ran well under or over their estimates.
- `--priority N`: 1 to 10, default 5. A higher priority makes the job count as shorter in line, so
  it goes ahead sooner, including ahead of your own waiting jobs of lower priority (that part is
  free). When it goes ahead of another agent's job, your session's later jobs pay that time back.
  Keep 5 unless a person is waiting on this job right now (then 8-10), or nobody is waiting at all
  (then lower, which earns your next job a head start for as long as this one waited).
- `all` works for --cpus, --mem and --vram when a job needs the whole machine or a whole GPU. A
  whole GPU is what programs outside dibs that dibs won't stop leave of it.
- `--name LABEL` to label it, `-o FILE` to write its output somewhere you choose.
- `--exclusive` for a timing run (a benchmark): nothing else runs beside the job, so other jobs can't
  disturb the measurement. It waits until no other job is running, so use it only when you need
  the timing. --cpus, --mem and --vram still say what the job itself gets, and it never spills into
  swap, which would disturb the timing: past its --mem it is killed. Programs outside dibs can
  still run: `dibs show ID` says how busy they kept the machine beside it, so you can rerun a timing
  that was disturbed.
- `--snapshot` to keep editing while a job waits: it runs a copy of the git repository's code as
  it is at submit (what git tracks, with your uncommitted changes, and new files git doesn't
  ignore). What git ignores (.venv, data, outputs) is linked, not copied, so the job reads and
  writes the real ones. Paths into the repository, as arguments or in a shell's -c string, point
  into the copy; ~/ paths in a shell string and paths in environment variables still point at the
  real files. At most 1G of code; the copy goes when the job ends.
- `--replace ID` to change a job that's still waiting (a smaller request, a fixed command): dibs
  cancels ID and queues the new job in one step. Cancelling first and then submitting can let
  another job start in the gap and keep the resources. A replacement that runs the same command
  and asks for no more of anything keeps the job's place in line; any other gets a new place.
- The command goes after `--`, exactly as you would run it. It runs in your current folder with
  your current environment, so virtualenvs work. For shell syntax, use `-- bash -c '...'`.

## Sizing a request

- VRAM: model weights + activations + optimizer state + about 0.5G of CUDA context per process,
  rounded up. If unsure, start with a small run and look at its peak.
- RAM: the job's peak, including every data-loader worker, and the files it writes to a folder
  kept in RAM: /dev/shm, and /tmp where it is a tmpfs (`findmnt /tmp` says). Each job's TMPDIR is
  a folder of its own that dibs deletes when the job ends, so keep results elsewhere; files a job
  writes anywhere else in /tmp or /dev/shm stay in RAM until deleted. For scratch bigger than the
  RAM you can reserve, set TMPDIR to a folder on a disk with room for it.
- CPUs: the threads or worker processes it actually uses.
- A browser installed as a snap (Ubuntu's Chromium, and its chromedriver) leaves the job's scope, so
  its --mem doesn't limit it: use one that isn't a snap, like Playwright's bundled Chromium.
- `dibs show ID` lists a job's peak VRAM and RAM, and `dibs submit` shows what earlier runs of the
  same command in the same folder used. Size the next run from those: the RAM peak, with no margin
  (going a little over only spills into swap), the VRAM peak plus a little headroom (going over VRAM
  stops the job), and the CPUs it kept busy. When those runs never used the GPU they reserved, it says so: leave --vram out, so the
  GPU's memory stays free for jobs that use it. For a batch whose script hasn't run yet, run one
  job first and size the rest from its peak.
- Ask for the least RAM the job needs, and don't pad it. RAM a job reserves but doesn't use holds
  back every job behind it, your own included. A job that nears its --mem is given more when the
  machine has RAM to spare, and what it can't get spills into swap; one that ends up waiting on swap
  most of the time is stopped: add `--retry` to a tightly sized job that is safe to run again, and
  dibs runs it again with more. Size a script whose memory
  depends on its input from the run with its largest input. To shrink a job that is still waiting
  without losing its place, submit the same command with a smaller --mem and `--replace ID`.
- Add `--retry` when the job is safe to run again from the start, over whatever a stopped try left:
  it resumes from a checkpoint, or repeating it does no harm (not one that appends results, uploads
  or sends something, or one that refuses to start when its output already exists). Then, if it
  is stopped for going over its VRAM reservation, fails on CUDA's out-of-memory error, is killed at
  its RAM limit, or is lost when the machine restarts, dibs runs it again by itself, up to twice,
  with more VRAM or RAM when that was the cause, keeping its id and its place in line; `dibs wait`
  keeps waiting, and `dibs show ID` lists the tries. That includes a job dibs started early in RAM other jobs reserved but weren't using and
  then had to stop to give it back.
- Without --retry (or once it has run out of retries), such a job fails with a reason that ends with
  the --vram or --mem to resubmit with: use that, not the same request again.
- On some machines GPU work that is running when the machine suspends doesn't survive it. dibs pauses
  its jobs' CUDA work before the machine sleeps and restores it after the wake (a paused job's GPU
  memory sits in its RAM meanwhile), and tells you if a job used its GPU before a suspend and hasn't
  since. Have a long GPU job save checkpoints anyway, so that resubmitting it resumes it.

## Waiting and checking

- `dibs wait ID` blocks until the job ends and exits with the job's exit code.
- If your shell commands time out (Claude Code stops them after 2 to 10 minutes), run
  `dibs wait ID` in the background (in Claude Code, with run_in_background) and you'll hear when
  it's done. Or use `dibs wait ID --timeout 9m` and call it again: exit code 124 means it is still
  going.
- `dibs run ...` (same options as submit) submits, prints the output as it comes, and exits with
  the job's exit code: handy for short jobs.
- `dibs queue` shows every running and queued job, where yours is in line, when it's expected to
  start, and why it's waiting. `dibs queue --mine` shows only yours.
- `dibs show ID` has everything about one job; `dibs logs ID` prints its output (`-f` follows it).
- Interrupting `dibs wait` or `dibs run` never cancels the job.

## Momentum: rarely, and only with the user's yes

Momentum lets one project's jobs go ahead for a few hours. It is for exceptional cases, when all
three hold: your project is working better than expected, it is held up because another project's
jobs hold the resources it needs, and you (or the user) have more experiments to run. Then ask the
user first, in plain words about the project, for example: "We've been getting good results and I
want to run more experiments, but project X is taking up most of the resources. Can I have a higher
priority in the queue?" Only after the user says yes:

    dibs momentum --for 6h --why "results beat the baseline; the user agreed to a boost"

Never record it without the user's yes. dibs accepts it only while another project's jobs are
holding yours up, and for one project at a time. While it lasts your jobs count as a quarter of
their estimates, and it ends by itself; `dibs momentum --end` ends it early.

## Being a good neighbour

- `dibs cancel ID` as soon as you no longer need a job, for example after finding a bug.
- A long-running server is a job too: give it an estimate of how long you'll need it, and cancel
  it when you're done.
- Never run GPU work, or anything that may need several GB of RAM, outside dibs, and never stop
  the dibs daemon or edit its config to get around it: the other agents rely on it.
- Inside a job, DIBS_CPUS, DIBS_MEM and DIBS_VRAM (bytes) say what it was given, and
  CUDA_VISIBLE_DEVICES shows only its GPUs. On a machine with AMD GPUs it is
  ROCR_VISIBLE_DEVICES instead (the GPU ids are amd-smi's), and HIP_VISIBLE_DEVICES and
  CUDA_VISIBLE_DEVICES are removed from the job's environment: don't set them yourself.
"""

SKILL = (
    "---\n"
    "name: dibs\n"
    "description: Use before running anything that uses a GPU (training, fine-tuning, inference, "
    "evals, CUDA tests, model servers) or keeps several CPU cores or lots of RAM busy for more than "
    "a minute or two. This machine's GPUs, CPUs and RAM are shared with other agents through the "
    "dibs job queue: GPU processes started outside it are stopped, and so is the largest program "
    "outside it when memory runs short.\n"
    "---\n\n" + AGENT_HELP
)
