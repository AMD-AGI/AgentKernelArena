---
myst:
    html_meta:
        "description": "Configure and run a controlled AgentKernelArena experiment, resume interrupted work, and read its outcome and reward signals."
        "keywords": "AgentKernelArena, A/B experiment, config.yaml, GPU kernel, ROCm, AMD, task results, resume run, reward, scoring"
---

# Run an experiment in AgentKernelArena

An experiment runs one agent configuration against a task set and produces
structured outcome and score signals. Repeat the run with one controlled change
to create an A/B comparison. This topic explains how to configure, execute,
resume, and inspect a run.

## Choose or create a run configuration

A run configuration selects the agent, tasks, the target language for kernel
tasks, and the target GPU. The repository
ships quickstarts and specialized examples, including:

| Configuration | Purpose |
| --- | --- |
| `example_configs/quickstart_claude_mi300.yaml` | Generic MI300-series (`gfx942`) Claude Code RMSNorm task; inspect the physical model before tuning. |
| `example_configs/quickstart_claude_mi300x.yaml` | Claude Code RMSNorm task with the MI300X hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi325x.yaml` | Claude Code RMSNorm task with the MI325X hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi300a.yaml` | Claude Code RMSNorm task with the MI300A hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi355x.yaml` | One Claude Code RMSNorm task on MI355X (`gfx950`). |
| `example_configs/benchmark_cursor_mi355x.yaml` | Cursor Agent over a whole task category on MI355X; use only after installing and authenticating Cursor Agent. |
| `example_configs/benchmark_limits_mi355x.yaml` | The comparison protocol on MI355X: [`budget_mode: limits`](agents.md#agent-budgets) with the standard limits and two agents per GPU, over the Triton tasks. |
| `example_configs/evaluation_tools_advisory_mi355x.yaml` | Template with an explicit, disabled `evaluation_tools` section for task-declared adapters on `gfx950`. Schema-v3 runs need no section: the default sanitizers run without one. |
| `example_configs/qa_audit_all_mi355x.yaml` | [QA audit](qa-auditor.md) of every task on MI355X. |
| `example_configs/eval_only_mi355x.yaml` | Evaluate given implementation files on MI355X without an agent; see [Evaluate a given implementation](evaluate-solution.md). |
| `example_configs/e2e_*_qa_mi355x.yaml` | QA audit of an end-to-end serving task. |

For a first run, select the quickstart that matches the physical GPU:

```bash
CONFIG_PATH=example_configs/quickstart_claude_mi300.yaml
# For MI355X instead:
# CONFIG_PATH=example_configs/quickstart_claude_mi355x.yaml
```

Install and authenticate the agent named by the selected config, then verify it
inside the runtime container:

```bash
make docker-check-agents CONFIG="$CONFIG_PATH"
```

To define a different experiment, copy the nearest example and edit the copy:

```bash
cp "$CONFIG_PATH" my_experiment.yaml
CONFIG_PATH=my_experiment.yaml
```

For example, replace the contents of `my_experiment.yaml` with the following to
use Cursor Agent. Install and authenticate Cursor before selecting it:

```yaml
agent:
  template: cursor          # one agent template per run

target_language: triton     # triton | gluon | hip | flydsl | asm

tasks:
  - triton/normalization/rms_norm/bf16_h8192
  - {path: gemm/gemm_a8w8, target_language: hip}   # per-task override
  # - normalization           # all tasks under a category
  # - all                     # every available task

target_gpu_model: MI300
log_directory: logs
workspace_directory_prefix: workspace
```

### Select tasks

Each entry in `tasks` is a path relative to the `tasks/` directory. Kernel
tasks are filed as `<baseline_language>/<category>/<operator>/<scenario>`, where
the first directory is the language of the vendored baseline, not the language
the agent writes. A path prefix matches whole directories, and `*` matches any one
directory, so you can select tasks at any level of granularity.

| Entry | Selects |
| --- | --- |
| `all` | Every task in `tasks/` |
| `flydsl` | All tasks whose baseline is FlyDSL |
| `triton/normalization` | One category, Triton baselines only |
| `"*/normalization"` | One category, every baseline language |
| `"*/normalization/rms_norm"` | All scenarios of one operator |
| `triton/normalization/rms_norm/bf16_h8192` | A single task |
| `{path: triton/gemm/gemm_a8w8, target_language: hip}` | The selected tasks, in a per-task language |

Quote an entry that starts with `*`: unquoted, YAML reads it as an alias.

### Select the target language

Kernel tasks name no implementation language. Set `target_language` to
`triton`, `gluon`, `hip`, `flydsl` or `asm` for the run, or per task with a
`{path, target_language}` entry, which overrides the run value. A kernel task
with no language fails task discovery, and a task selected twice with different
languages is rejected. The `qa_auditor` agent and the `tasks/e2e/` serving tasks
need no `target_language`.

When the language equals the baseline's, the candidate starts as a copy of the
baseline; otherwise it starts as an unimplemented template with the baseline as
a read-only reference. All five languages are verified on MI355X (`gfx950`);
other architectures are implemented but unverified.

`asm` candidates write AMDGPU assembly. `solution/kernel.py` defines `run` and
launches kernels from `.s` files beside it through the evaluator's `aka_asm`
helper: `aka_asm.load("kernel.s", "symbol")` assembles a file with the image's
ROCm `clang` and `ld.lld` for the current GPU and loads it, and
`kernel.launch(grid=, block=, args=)` launches it on the current stream, where
CUDA-graph timing captures it. `aka_asm` is a facade that exposes only `load`,
the typed scalars and `AsmError`; the evaluator keeps its internals, launch
records and build evidence private, and loads only audited `.s` text and the
baseline's hash-pinned code objects. Each load assembles in a new private
directory; a code object found on disk is never reused. The audit allows only
`.py` and `.s` files and rejects `.incbin`/`.include` anywhere in a source,
`.altmacro`, and statements that start with a macro argument or build a directive
name from one, so no macro expansion can produce those directives. The runtime
rules are those of the other Python languages, and every call must launch an
assembly kernel. The agent-facing guide is
`src/prompts/guides/asm_guide.md`. A language whose toolchain
is missing fails the run before it starts. See the
[task contract](add-task.md#run-configuration).

See [Configuration and API reference](../reference/api-reference.md) for the full
set of run-configuration fields.

Sanitizer sidecars run after ordinary correctness and before performance. On
MI355X (`gfx950`) a run configuration without an `evaluation_tools` section
runs the default schema-v3 set; the runner builds any missing sidecar image on
first use, which needs network access, and stops the run if a build fails.
Set `evaluation_tools: false` to turn it off. See [Check kernels
with evaluation tools](use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks).

## Start a run

```bash
make docker-run CONFIG="$CONFIG_PATH"
```

Use a non-default config file to keep multiple task sets side-by-side:

```bash
CONFIG_PATH=config_triton.yaml
make docker-run CONFIG="$CONFIG_PATH"
```

Add a suffix to label a run directory (useful for A/B testing):

```bash
make docker-run CONFIG="$CONFIG_PATH" RUN_ARGS="--run-suffix cursor_with_mcp"
# → workspace_MI300_cursor/run_20260617_101500_cursor_with_mcp
```

For debugging, enter the same Docker runtime used by the experiment:

```bash
make docker-shell
```

To run one command non-interactively in that runtime, without provisioning an
agent CLI or forwarding credentials (for example, a baseline-only measurement):

```bash
AKA_VISIBLE_GPU=0 bash src/scripts/docker_benchmark.sh exec python3 <script> [args...]
```

The Docker runner currently supports Codex, Claude Code, Cursor Agent, and Grok
Build login reuse from the host. It preflights the selected config before starting the run.

## Run across multiple GPUs

Use `make docker-parallel-run` when a server has multiple GPUs and the task set
is large enough to keep them busy. The parallel runner starts one Docker worker
container per GPU, masks each worker to one GPU, and lets workers claim tasks
from a shared queue:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1,2,3,4,5,6,7
```

If `GPU_IDS` is omitted, the runner discovers GPU IDs with `rocm-smi --showid`:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH"
```

`RUN_ARGS` works the same way as `docker-run`:

```bash
make docker-parallel-run \
  CONFIG="$CONFIG_PATH" \
  GPU_IDS=0,1 \
  RUN_ARGS="--run-suffix parallel_smoke"
```

The Docker parallel path is verified for `cursor`, `claude_code`, `codex`, and
`qa_auditor`. Other integrations require their documented runtime
dependencies and worker-visible GPU configuration. See
[Run tasks in parallel across multiple GPUs](parallel-run.md) for scheduling,
GPU isolation, resume behavior, and failure handling. To run more agents than
GPUs, see [Share a GPU between agents](parallel-run.md#share-a-gpu-between-agents).

## What happens during a run

```mermaid
flowchart TD
    A[Load run configuration] --> B[Register agent launcher]
    B --> C[Discover tasks]
    C --> D[Create timestamped workspace per task]
    D --> E[Validate task and initial state; freeze and evaluate baseline]
    E --> F[Launch agent in workspace]
    F --> G[Evaluate: compile, correctness, performance]
    G --> H[Write task_result.yaml + score]
    H --> I[Post-processing: aggregate report]
```

For each task, the framework:

1. Copies the task and materializes declared sources in an isolated workspace.
2. Uses `TaskSession` to validate the manifest and initial state, freeze the
   declared baseline, and run baseline compile, correctness, and performance.
   The task config selects a provided or initial-candidate baseline; an
   unimplemented candidate is allowed only during initial validation.
3. Launches the configured agent with a generated prompt.
4. Evaluates the agent's kernel for compilation, correctness, and performance.
5. Writes a standardized `task_result.yaml` and computes a score.

After all tasks finish, a post-processing step aggregates the per-task results
into a run report.

`qa_auditor` runs the same initial task/baseline/candidate checks, a control
suite and an optional model review. It performs no optimization or kernel
scoring; it writes a framework-finalized `qa_report.yaml` per task and
aggregates a `qa_summary.json`. See [Audit tasks with the QA auditor](qa-auditor.md).

For kernel tasks the final evaluation remeasures the baseline interleaved with
the candidate under amortized cold-cache CUDA-graph timing, in four fresh
processes per arm, and the task's speedup is the geometric mean of its
performance cases' speedups (a task with
[case weights](add-task.md#case-weights) uses the serving-weighted speedup,
the ratio of total weighted times). `interleaved_statistics` records each case's
run-to-run spread and a paired 95% speedup interval. The `score` is the
candidate's progress from that baseline toward the task's roofline
([Scoring](../reference/api-reference.md#scoring)).

Candidate code runs in the evaluator's process, so the static audit cannot rule
out every reflective change to the code that times and judges it. The evaluator
therefore snapshots the bindings of its own modules (including the timing
helper), of `torch`, `torch.cuda` and their tensor, event, stream and graph
classes, of `builtins` and the standard-library modules it uses, and the
interpreter's trace, profile and garbage-collection hooks before candidate code
imports. It verifies them after the import, after every candidate call and after
every timing sample. Any change fails the action with `failure_kind:
harness_tampering`, including a change found inside the timing helper. The
static audit separately rejects the direct routes to these objects: process,
FFI and interpreter modules reached as attributes of an allowed package
(`torch.sys`, `torch.builtins`, `torch.ctypes`) and `getattr` with a computed
name on anything but `self`. This detects rebinding; it is not a sandbox.

Run the same configuration again with one agent capability changed and a new
`--run-suffix` to form a controlled A/B pair. See
[Configure agents and models](agents.md#ab-testing-and-ablation-studies).

## Resume an interrupted run

Long runs can be resumed; completed tasks are skipped.

```bash
# Resume a specific run directory
make docker-run CONFIG="$CONFIG_PATH" RUN_ARGS="--resume-run run_20260617_101500"

# Resume the most recent run
make docker-run CONFIG="$CONFIG_PATH" RUN_ARGS="--resume-latest"
```

For a parallel run, use the same `RUN_ARGS` with `docker-parallel-run`:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1,2,3 RUN_ARGS="--resume-latest"
```

On schedulers that prohibit privileged containers, set
`AKA_DOCKER_PRIVILEGED=0` for the same `make docker-*` commands. This retains the
assigned GPU visibility and caller UID, but uses Docker's default capabilities,
seccomp, private IPC and bridge network instead of elevated capabilities and host
namespaces. Profilers or agents requiring those privileges need separate runtime
qualification. The default remains the existing privileged mode. This option alone
does not make mounted repositories or credentials a security sandbox.

Worker containers run with core dumps switched off (`--ulimit core=1` and
`HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`). After a GPU fault the runtime would
otherwise write the device memory out as a core file, hundreds of GB per card,
and fill the host's system disk.

## Read the results

A run produces this layout under the workspace directory:

```text
workspace_<gpu>_<agent>/
└── run_<timestamp>/
    ├── .parallel/              # present for docker-parallel-run
    │   ├── pending/
    │   ├── running/
    │   ├── done/
    │   └── failed/
    ├── <task_name>_<timestamp>/
    │   ├── task_result.yaml      # per-task outcome + reward/score
    │   └── ...                   # modified source and task artifacts
    └── reports/
        ├── overall_summary.csv
        ├── task_type_breakdown.json
        └── overall_report.txt
```

Each `task_result.yaml` contains the scored outcome:

```yaml
task_name: triton/normalization/rms_norm/bf16_h8192
pass_compilation: true
pass_correctness: true
base_execution_time: 1.82        # ms
best_optimized_execution_time: 1.15
speedup_ratio: 1.58
optimization_summary: "..."
score: 0.335
```

Candidate acceptance, agent execution and source changes describe different
outcomes. `agent_execution.status` is `COMPLETED`, `FAILED`, or `NOT_RUN`;
an agent failure does not discard a candidate accepted by independent evaluation.
These statuses describe launcher return/exception outcomes, not independently
verified native backend completion.
`agent_execution.candidate_changed` compares the declared candidate files before
and after the invocation. It is `null` when the agent did not run or source identity
could not be established. A change may be only a comment or a failed implementation;
it is not proof of an optimization gain.

CSV, text and JSON reports include execution and source-change outcomes separately
from scores. The run comparison includes these counts when present. Historical
reports without these fields remain unknown rather than being classified as
successful executions or unchanged submissions. In particular, a failed agent that
leaves the original kernel can still have a valid candidate and approximately 1x
timing; that measurement does not establish a successful agent optimization.

The `score` applies a bounded power curve to valid speedup measurements after
compilation and correctness pass. It can be consumed as a reward by an external
policy-search or RL system. A zero score can also mean a correct candidate did
not exceed the speedup cutoff. See
[Configuration and API reference](../reference/api-reference.md#scoring) for the
scoring formula, and [Visualize and compare runs](visualization.md) to render and
compare reports across agents.
