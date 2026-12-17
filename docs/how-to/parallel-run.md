---
myst:
    html_meta:
        "description": "Run AgentKernelArena experiments across multiple GPUs with one Docker worker container per GPU, dynamic task claiming, isolated caches, and shared post-processing."
        "keywords": "AgentKernelArena, multi-GPU, parallel run, Docker worker, GPU isolation, qa_auditor, ROCm"
---

# Run tasks in parallel across multiple GPUs in AgentKernelArena

Use `make docker-parallel-run` when one machine has multiple GPUs and you want
AgentKernelArena to keep all of them busy. The parallel runner starts one
long-lived Docker worker container per GPU. Each worker sees exactly one GPU,
claims one task at a time from a shared queue, runs it to completion, and then
claims the next available task.

This keeps the serial `make docker-run` workflow unchanged while adding a
host-side scheduler for multi-GPU servers.

## Start a parallel run

Select a run configuration, then list the GPUs to use with `GPU_IDS`:

```bash
CONFIG_PATH=example_configs/benchmark_cursor_mi355x.yaml
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1,2,3
```

On an 8-GPU server:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1,2,3,4,5,6,7
```

If `GPU_IDS` is omitted, the runner discovers GPUs with `rocm-smi --showid` and
starts one worker for each discovered GPU:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH"
```

Use `RUN_ARGS` the same way as `docker-run`:

```bash
make docker-parallel-run \
  CONFIG="$CONFIG_PATH" \
  GPU_IDS=0,1,2,3,4,5,6,7 \
  RUN_ARGS="--run-suffix cursor_parallel8"
```

## How scheduling works

The runner creates a shared queue in the run directory:

```text
workspace_<gpu>_<agent>/
└── run_<timestamp>[_suffix]/
    └── .parallel/
        ├── pending/
        ├── running/
        ├── done/
        └── failed/
```

Each task has one descriptor file. Workers claim tasks by atomically renaming a
descriptor from `pending/` to `running/`. After the task finishes, the descriptor
moves to `done/` or `failed/`. This prevents duplicate task claims while allowing
faster tasks to free a GPU and immediately claim more work.

After all workers exit, the runner starts a single post-processing container to
aggregate results for the whole run.

## GPU isolation

Each worker container is assigned one host GPU. The Docker runner configures the
container so that ROCm masks to the host GPU, while framework code inside the
masked container sees that GPU as logical device `0`:

```text
AGENT_KERNEL_ARENA_HOST_GPU_ID=<host_gpu_id>
ROCR_VISIBLE_DEVICES=<host_gpu_id>
HIP_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0
GPU_DEVICE_ORDINAL=0
```

The runner also gives each worker its own temporary `HOME`, `CODEX_HOME`, and
cache directories for Torch extensions, Triton, MIOpen, Matplotlib, and agent
state. Only the agent selected by the run configuration is provisioned: its host
CLI is mounted read-only, and its login files are mounted read-only and copied
into the worker-local home and into the new home that each task's agent gets
([What a task gets from the host](agents.md#what-a-task-gets-from-the-host)).

## GPU groups for multi-GPU tasks

Serving tasks declare how many GPUs one measurement needs in their runtime lock.
The run configuration maps the scheduler-provided pool onto workers with
`resources.gpu_groups`, whose entries are indices into that pool:

```yaml
resources:
  gpu_groups: [[0, 1, 2, 3], [4, 5, 6, 7]]
```

With `GPU_IDS=0,1,2,3,4,5,6,7` this starts two workers with four GPUs each.
Inside a grouped worker, `ROCR_VISIBLE_DEVICES` lists the host GPUs of the group
and `HIP_VISIBLE_DEVICES` enumerates them as logical `0..n-1`. Overlapping
groups, indices outside the pool, and a group size that does not match every
selected task's lock fail before any container starts. Without `resources`,
each GPU remains its own worker, so kernel runs are unchanged. See
[the e2e guide](e2e-kernel-tasks.md) for budgets and the host-side runtime
that serving tasks also need.

Multi-GPU kernel tasks (a `distributed` block in `task.yaml`, see
[Multi-GPU tasks](add-task.md#multi-gpu-tasks)) use the same groups: every group
must have exactly the task's `distributed.world_size` GPUs, and rank `r` runs on
logical GPU `r` of its worker's group. Without `resources`, or with groups of
another size, the run fails before any container starts. A scheduler can also
allocate fewer GPUs than requested (some burst nodes expose 7 of 8); an
allocation or a group smaller than `world_size` fails the same way, and the
error names the GPUs that were allocated, so rerun on a full allocation. All kernel tasks of one
run must share one world size, so run multi-GPU tasks separately from
single-GPU tasks and from multi-GPU tasks of another world size. A serial
`make docker-run` of multi-GPU tasks needs exactly one group:

```yaml
resources:
  gpu_groups: [[0, 1, 2, 3]]     # world_size: 4
```

Several groups on one node can set up their ranks' HIP IPC memory at the same
time. Privileged workers, and workers started with `AKA_DOCKER_NETWORK=host`,
share the host network namespace. ROCr's default socket IPC path names its
sockets by the PID inside each container, and those names collide across such
workers. On gfx950 the runner therefore selects ROCr's legacy IPC path
(`HSA_ENABLE_IPC_MODE_LEGACY=1`) in every container. That path needs the DKMS
`amdgpu` driver; on a host with the in-tree driver, set `AKA_HIP_IPC_LEGACY=0`
and run one multi-GPU group per node. See
[the MI355X runtime guide](../reference/mi355x-runtime.md#known-issue-hip-ipc-sockets-across-host-network-workers).

## Share a GPU between agents

An agent spends most of a task reading and editing, and its GPU is idle for most
of that time. A run can therefore give each GPU to several agents:

```yaml
gpu_sharing:
  agents_per_gpu: 2
```

`make docker-parallel-run` then starts `agents_per_gpu` workers for every GPU in
`GPU_IDS` (worker `w` uses GPU `w mod N`), each in its own container as before.
The GPU is still used by one worker at a time:

- **Leases.** A small library (`src/gpu_lease/shim.c`) is preloaded into every
  process of a worker container through `/etc/ld.so.preload`. When a process
  first initializes the ROCm runtime, it asks its worker's broker
  (`src/gpu_lease/broker.py`) for the GPU and keeps it until the process exits.
  The broker holds a node-wide lock for that GPU; a process of another worker
  waits at that point and prints `aka-gpu: waiting for the GPU`. Processes of
  one worker share their worker's lease.
- **Framework checks are exclusive and go first.** Worker start-up, the
  initial validation and the final evaluation each hold the GPU for their whole
  length, and a waiting check is served before new agent commands. An agent
  process that is still on the GPU when the final evaluation starts is stopped.
- **Limits for the agent.** One agent process may hold the GPU for 20 minutes,
  or three times the task's longest initial check if that is longer; a process
  over the limit is stopped. A task with an initial check longer than 10 minutes
  keeps its GPU for the whole task instead. The agent's prompt gains a
  "Shared GPU" section with these rules (`src/prompts/gpu_sharing.py`), and
  the time in which the agent only waits for a queued command is not counted
  against `agent.timeout_seconds` in either
  [budget mode](agents.md#agent-budgets). In `limits` mode, queue time in which
  the agent's model goes on generating, because its CLI started the command in
  the background, is counted.
- **Audit from outside the containers.** A program can avoid the preloaded
  library, so the runner also starts a sampler on the host
  (`src/gpu_lease/host_audit.py`). Twice a second it reads which process holds
  memory on which GPU from `/sys/class/kfd/kfd/proc` and names the owning
  container: from the process's `/proc` entry, or through `docker top` where a
  job scheduler started the runner in a PID namespace of its own, in which
  `/proc` does not show the processes of containers. A process it cannot place
  is recorded as `unidentified/<pid>` and counts as somebody else.
  A final evaluation counts only when the sampler watched all of it
  and saw nobody else on that GPU, and a candidate is not accepted when its
  agent's container held GPU memory without a lease. Both fail closed:
  `candidate_accepted` is `false` and `task_result.yaml` carries the evidence.

Each task's `task_result.yaml` gains a `gpu_lease` record: the task's limits,
what the agent used (leases, GPU seconds, queue time, stopped processes), how
long each framework check waited and held the GPU, and the audit of each
window. The brokers' event logs are copied to `<run_dir>/gpu_lease/`.

Requirements and limits:

- Only `make docker-parallel-run` leases GPUs. `make docker-run` and a bare
  `python main.py` refuse a configuration with a `gpu_sharing` section.
- The section itself turns the leases on. `agents_per_gpu: 1` keeps one agent
  per GPU and still registers, limits and audits its GPU use in the same way,
  which makes it the like-for-like reference for a shared run.
- The host needs `python3` and a readable `/sys/class/kfd/kfd/proc`; the image
  needs a C compiler (`cc`, `gcc` or `clang`) to build the preloaded library.
  The run stops before any worker starts when one of them is missing.
- The lease directory is created under `/tmp`. Set `AKA_GPU_LEASE_DIR` to
  another directory on a local filesystem if `/tmp` is not one; file locks and
  sockets on a network filesystem are not reliable.
- When the run ends, containers that still carry its label are removed. That
  matters for a run that is stopped while its workers are running (a signal, a
  scheduler's time limit): their containers would otherwise stay on the GPU
  with no sampler watching them.
- Multi-GPU tasks, serving tasks, and the GEAK, Forge, Grok Build and
  `qa_auditor` agents cannot be leased; a run that selects them with a `gpu_sharing` section fails
  when it starts.
- An agent now waits for the GPU at times, is told so in its prompt, and its
  processes are capped. Compare scores only between runs with the same
  `agents_per_gpu`.

## Resume a parallel run

Resume works the same way as serial runs. Completed tasks are skipped, and
unfinished tasks are returned to the pending queue.

```bash
make docker-parallel-run \
  CONFIG="$CONFIG_PATH" \
  GPU_IDS=0,1,2,3,4,5,6,7 \
  RUN_ARGS="--resume-run run_20260702_041903_parallel8"
```

You can also resume the most recent run:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1 RUN_ARGS="--resume-latest"
```

Completion is detected from the per-task workspace:

- Normal optimization agents: `task_result.yaml`
- `qa_auditor`: a framework-finalized `qa_report.yaml` with its `.qa_complete` marker

## Run the QA auditor in parallel

The `qa_auditor` agent uses the same worker queue. This is useful when
auditing many tasks before a release or shared experiment. Start from
`example_configs/qa_audit_all_mi355x.yaml`, or save this example as
`config_parallel_qa_mi355x.yaml`:

```yaml
agent:
  template: qa_auditor
  backend: claude_code      # claude_code | codex | none

tasks:
  - "*/normalization"   # every baseline language

target_gpu_model: MI355X
log_directory: logs
workspace_directory_prefix: workspace
```

```bash
make docker-parallel-run \
  CONFIG=config_parallel_qa_mi355x.yaml \
  GPU_IDS=0,1,2,3,4,5,6,7 \
  RUN_ARGS="--run-suffix qa_parallel8"
```

The final `qa_summary.json` is written once after all workers complete.

## Failure behavior

If one task fails, its descriptor moves to `.parallel/failed/` and that worker
continues with the next task. Other GPU workers keep running. At the end of the
run, the final command returns nonzero if any descriptor is left in `failed/`,
`pending/`, or `running/`.

Task-level failures are different from runner failures. For example, the shared
evaluator can finalize `task_result.yaml` with `pass_correctness: false`; that
task is still considered completed by the scheduler and appears in the aggregate
report. Completion requires matching framework session, result, and
source evidence; an agent-written report alone does not satisfy this check.
