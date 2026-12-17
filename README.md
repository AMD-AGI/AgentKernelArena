# AgentKernelArena: An RL Environment for GPU Kernel Agents

**Develop and evaluate kernel optimization policies with real GPU feedback.**

AgentKernelArena (AKA) provides GPU optimization tasks, controlled execution and independently evaluated reward signals for agent reinforcement learning. Tasks range from individual operators to end-to-end model workloads. Use Arena to collect task outcomes for an external RL pipeline, evaluate trained policies, and compare agents, models, prompts or tools under the same conditions.

[Quickstart](#run-your-first-task) · [Tasks](#choose-what-to-evaluate) · [Rewards and results](#understand-rewards-and-results) · [Agent comparison](#compare-agents-or-configurations) · [Documentation](#documentation)

## Choose what to evaluate

| Task scope | What the agent can change | What Arena measures |
| --- | --- | --- |
| **Kernel tasks** | Implement and optimize one operator in one scenario in the language the run selects (`target_language`: Triton, Gluon, HIP, FlyDSL or AMDGPU assembly). | Correctness against a high-precision PyTorch reference and cold-cache CUDA-graph GPU time against the task's vendored baseline. |
| **End-to-end tasks** | Rewrite kernel implementations and fuse computation across the model's declared source trees. | Model correctness and serving throughput under a fixed workload. |

For end-to-end tasks, model weights, precision, TP/EP/PP, serving flags and workload settings stay fixed. Gains must come from valid compute implementation changes. The supplied example kernels are starting points; they do not limit optimization to those operators. Implementations must satisfy the task's input contract; hard-coded answers and evaluator changes are outside the allowed scope. Profiling the actual workload is encouraged, and agents choose their own tools.

A kernel task is a schema-v3 package, `tasks/<baseline_language>/<category>/<operator>/<scenario>/`: `task.yaml` (interface), `reference.py`, a vendored `baseline/`, `workloads.json` taken from production use, and a README. The first directory is the language of the vendored baseline (`triton`, `flydsl`, `hip`, `gluon`, `asm` or `tilelang`). The task itself names no implementation language, so the same task can be run in any supported language and scored against the same baseline. Categories include activation, attention, convolution, elementwise, embedding, gemm, kv_cache, moe, normalization, other, positional, quantization, reduction, sampling, sorting and state_space. See the [task contract](docs/how-to/add-task.md).

Browse [kernel tasks](tasks/) or the [Magpie workload catalog](tasks/e2e/magpie/README.md). The catalog includes text, multimodal and AgentX workloads, with one selectable task directory per recipe. End-to-end runs require a prepared runtime binding; use the [e2e guide](docs/how-to/e2e-kernel-tasks.md) before launching them. A catalog entry alone does not establish GPU qualification.

## Run your first task

You need a Linux AMD GPU host with GPU access through Docker, Git and an installed, authenticated agent CLI. Follow the [installation guide](docs/install/install.md) for driver, CLI and authentication setup. The example below uses Claude Code on MI355X and runs one Triton RMSNorm task.

```bash
git clone https://github.com/AMD-AGI/AgentKernelArena.git
cd AgentKernelArena

CONFIG_PATH=example_configs/quickstart_claude_mi355x.yaml

# Check the GPU/runtime and the selected agent, then run the task.
make docker-smoke
make docker-check-agents CONFIG="$CONFIG_PATH"
make docker-run CONFIG="$CONFIG_PATH"
```

Choose a quickstart matching your physical GPU:

| GPU | Claude Code quickstart |
| --- | --- |
| MI355X | [quickstart_claude_mi355x.yaml](example_configs/quickstart_claude_mi355x.yaml) |
| MI300X | [quickstart_claude_mi300x.yaml](example_configs/quickstart_claude_mi300x.yaml) |
| MI325X | [quickstart_claude_mi325x.yaml](example_configs/quickstart_claude_mi325x.yaml) |
| RDNA4 (`gfx1201`) | [quickstart_claude_rdna4.yaml](example_configs/quickstart_claude_rdna4.yaml) |
| Radeon PRO W7900 (`gfx1100`) | [quickstart_claude_w7900.yaml](example_configs/quickstart_claude_w7900.yaml) |

Triton, Gluon, HIP, FlyDSL and assembly (`asm`) are verified on MI355X (`gfx950`). Other architectures are implemented but unverified, and the shipped task declares `gfx950`; select a task whose `platform_support` includes your GPU. Check the [compatibility matrix](docs/reference/compatibility-matrix.md) for runtime requirements, additional hardware profiles and task-specific limits. GPU experiments run through Docker; Slurm/Spur launches that same workflow on an allocated compute node.

## Configure a run

A **run config** selects the agent, task set, target language, GPU and search budget. Each **task** defines its interface, reference, baseline, workloads and correctness bounds. Changing the agent does not change the task contract.

Copy an example into an untracked local configuration:

```bash
cp "$CONFIG_PATH" config_experiment.yaml
```

For example:

```yaml
agent:
  template: claude_code
  budget_mode: limits
  timeout_seconds: 3600

target_language: triton   # triton | gluon | hip | flydsl | asm

tasks:
  - triton/normalization/rms_norm/bf16_h8192
  - {path: triton/gemm/gemm_a8w8, target_language: hip}   # per-task override

target_gpu_model: MI355X
log_directory: logs
workspace_directory_prefix: workspace
```

Then run `make docker-run CONFIG=config_experiment.yaml`.

Task selectors are relative to `tasks/`: a full path selects one task, and a parent directory selects its descendants. Every kernel task needs a `target_language`, set for the run or per task; a task cannot be selected with two languages. The end-to-end tasks ignore it. Each task retains its own architecture requirements and dependencies. End-to-end tasks need their additional runtime, GPU-group and evaluation-budget settings; they cannot be added to an operator run by changing only this list.

The CLI integrations include **Codex, Claude Code, Cursor, DeepSeek Harness and Qwen Code**. **GEAK and KernelForge** have separate integration setup. Model, provider and effort settings are integration-specific; see [agents and budgets](docs/how-to/agents.md) and the [selectable template registry](src/module_registration.py). Whole-model end-to-end tasks currently support Codex, Claude Code, Cursor and DeepSeek Harness; GEAK and KernelForge adaptation is separate work.

## Understand rewards and results

For each task, Arena preserves the baseline, runs the agent in a task workspace, and independently compiles, checks and benchmarks the delivered implementation. The evaluator writes the result; an agent's completion message is not an acceptance verdict.

The correctness reference defines valid output. The performance baseline supplies the timing comparison. They can be different implementations.

For kernel tasks, each performance case is timed cold: a 1 GiB cache flush runs before every call. Up to 32 calls, each on its own input draw and in its own CUDA graph, run back to back, and the time of the same graphs without the calls is subtracted, so the fixed cost of launching and timing a graph is not charged to the kernel. The outputs of every call are checked. Multi-GPU tasks keep one synchronized call per sample on every rank. See the [benchmark methodology](docs/reference/benchmark-methodology.md#schema-v3-kernel-tasks). The final evaluation remeasures the baseline interleaved with the candidate, and the task's speedup is the geometric mean of the per-case speedups (for a task with case weights, the serving-weighted speedup `Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ`). A failed correctness case scores zero.

```text
workspace_<gpu>_<agent>/run_<timestamp>/
├── <task workspace>/task_result.yaml  # Per-task checks, timing and outcome
├── agent_costs/                      # Usage/cost records; unavailable values are null
└── reports/                          # Run-level CSV, JSON and text summaries
```

Read these outcomes separately:

| Question | Evidence |
| --- | --- |
| Did the agent finish its invocation? | `agent_execution` |
| Does the delivered implementation build and pass the checks? | `pass_compilation`, `pass_correctness` |
| Did it satisfy the applicable acceptance gates? | `candidate_accepted`, with method, workload and review evidence |
| How fast was it, and what score did it earn? | `speedup_ratio`, timing metadata, raw measurements and `score` |

On MI355X, default sanitizers also check each candidate after correctness. A definite finding that the task's baseline does not share blocks performance credit; see [default sanitizers](docs/how-to/use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks).

A correct implementation can receive zero reward. Every kernel task ships a roofline (`roofline.json`): for each performance case, the time a well-built kernel should reach on the target GPU and a time no correct kernel can beat. For candidates eligible for performance credit, the reward is the progress from the baseline, measured beside the candidate, toward that roofline:

```text
per case   p = ln(speedup, less a 2% dead band) / ln(baseline time / roofline estimate)
           0 at the baseline's speed, 1 at the estimate, more than 1 only down to the hard bound
task       P = mean of p over the performance cases (by the case weights, when the task has them)
reward = score = min(1, P), scaled down when the slowest case runs below 0.95x of the baseline
```

A task with 1.5× of room and a task with 100× of room are therefore scored on one scale. The agent is told how the score works and is not given the roofline's times. A correct candidate written from an empty template (a target language other than the baseline's) starts at 0.10. The score is in `[0, 1]`; compilation and correctness are prerequisites. Tasks without a roofline, such as the end-to-end serving tasks, keep the speedup score `max(0, 1 - 1.05 / s)`. Correctness, acceptance and reward remain separate fields. See the [result and scoring reference](docs/reference/api-reference.md#scoring) and [scoring implementation](src/score.py) for the exact formula, eligibility and parameters.

End-to-end evaluation uses fresh paired baseline/candidate serving runs and a separate read-only verifier for scope, computation and measurement evidence. It reports model throughput rather than substituting kernel-only timing. Numerical checks and semantic review have finite coverage; passing them is not a proof against every possible invalid implementation. See [e2e measurement and results](docs/how-to/e2e-kernel-tasks.md#measurement-and-results).

Arena supplies the environment and reward signals; an external system owns training and policy updates. Retain the evaluator's original result and reward alongside any trainer-specific transformations so experiments remain comparable.

## Compare agents or configurations

There are two comparisons:

- **Inside a task:** Arena compares the delivered implementation with the preserved performance baseline.
- **Across runs:** You compare agents or agent settings on the same task set and hardware.

For an agent or policy-checkpoint comparison, create two run configs and change only the setting being tested, such as the model, prompt or enabled tool. Keep tasks, hardware, runtime, evaluation policy, reward definition and search budget matched.

```bash
cp "$CONFIG_PATH" config_control.yaml
cp "$CONFIG_PATH" config_treatment.yaml
# Edit config_treatment.yaml to make the intended agent-setting change.

make docker-run CONFIG=config_control.yaml RUN_ARGS="--run-suffix control"
make docker-run CONFIG=config_treatment.yaml RUN_ARGS="--run-suffix treatment"
```

Compare the actual run directories printed by Arena:

```bash
# Replace these paths with the directories from the two runs.
CONTROL_RUN_DIR="workspace_MI355X_claude_code/run_TIMESTAMP_control"
TREATMENT_RUN_DIR="workspace_MI355X_claude_code/run_TIMESTAMP_treatment"
python3 src/tools/compare_runs.py "$CONTROL_RUN_DIR" "$TREATMENT_RUN_DIR"
```

The suffix labels the result directory; it does not enable a capability. Repeat matched runs when assessing stochastic agents, retain the full results and interpret gains alongside measurement variation.

## Audit and extend tasks

Kernel tasks share one [task contract](docs/how-to/add-task.md) regardless of agent or language. End-to-end tasks keep their own serving contract.

- **Audit a task:** the [`qa_auditor`](docs/how-to/qa-auditor.md) agent runs deterministic checks, a control suite of known-wrong implementations and an optional model review, and writes an itemized `qa_report.yaml`. Each finding is blocking or a warning; any blocking finding fails the task. The report is separate from an optimization result.
- **Repair task quality:** [`quality_loop`](docs/how-to/quality-loop.md) can run bounded repairs with fresh audits and independent review. Its repair-only mode preserves the scored contract and does not treat repairs as optimization gains.
- **Add a task or agent:** Follow the [task authoring guide](docs/how-to/add-task.md), [agent integration guide](docs/how-to/agents.md#add-a-new-agent) and [contribution checklist](CONTRIBUTING.md).

New tasks and material changes to a task require a fresh GPU `qa_report.yaml` with `status: PASS` (every blocking finding fixed). Warnings never block but must be read. A schema-valid task or CPU test pass does not establish GPU qualification across agents, runtimes or architectures. Audit task semantics and measurement integrity before using their scores as training rewards.

Task workspaces preserve reproducibility and separate concurrent runs. By default, optimizing agents run under a Linux Landlock sandbox that confines them to their task workspace; see the [agent sandbox](docs/how-to/agents.md#agent-sandbox) for which agents and tasks it covers. The privileged worker containers still mount repository and authentication state and are not a security boundary.

## Documentation

| Goal | Guide |
| --- | --- |
| Install the runtime and authenticate an agent | [Installation](docs/install/install.md) |
| Run, select tasks or resume an experiment | [Run an experiment](docs/how-to/run-evaluation.md) |
| Configure an agent, model, budget or the agent sandbox | [Agents and models](docs/how-to/agents.md) |
| Evaluate an existing kernel without an agent | [Evaluate a given implementation](docs/how-to/evaluate-solution.md) |
| Run model-wide kernel optimization or an AgentX workload | [End-to-end tasks](docs/how-to/e2e-kernel-tasks.md) |
| Spread tasks across GPUs or GPU groups | [Parallel execution](docs/how-to/parallel-run.md) |
| Submit from a Slurm/Spur login node | [Cluster execution](docs/how-to/slurm-run.md) |
| Understand timing or optional evaluator-side analysis | [Benchmark methodology](docs/reference/benchmark-methodology.md) · [Evaluation tools](docs/how-to/use-evaluation-tools.md) |
| Evaluate a policy's generalization on supported tasks | [Held-out evaluation](docs/how-to/held-out-evaluation.md) |
| Interpret rewards and result fields | [Scoring and results](docs/reference/api-reference.md#scoring) |
| Audit a task before its PR | [QA auditor](docs/how-to/qa-auditor.md) |
| Build tasks from a dataset bundle | [Task builder](docs/how-to/sikl-task-builder.md) |
| Derive weighted task workloads from production traces | [AgentX workloads](docs/how-to/agentx-workloads.md) |
| Estimate a lower bound on each case's time | [Roofline floors](docs/how-to/roofline-floors.md) |
| Visualize and compare runs | [Visualization](docs/how-to/visualization.md) |

See the [documentation index](docs/index.rst) for the full guide and [configuration reference](docs/reference/api-reference.md) for individual fields.

## Repository layout

| Path | Purpose |
| --- | --- |
| `tasks/` | Task contracts, candidate sources and task-owned evaluation |
| `agents/` | Optimization integrations, verifier and maintenance workflows |
| `src/` | Shared task lifecycle, evaluator, scoring, runtime and reporting |
| `example_configs/` | Maintained run configurations |
| `docker/` | Runtime recipes and evaluator-side tool images |
| `tests/` | Framework and task regression coverage |

## Maintainers

- **Lead maintainer:** Wenwen (Vincent) Ouyang ([@irvineoy](https://github.com/irvineoy))
- **Maintainers:** Sina Rafati ([@sinarafati-amd](https://github.com/sinarafati-amd)), Sharareh Younesian ([@sharareh-y](https://github.com/sharareh-y))

Review ownership is defined in [`.github/CODEOWNERS`](.github/CODEOWNERS). See the [contributor graph](https://github.com/AMD-AGI/AgentKernelArena/graphs/contributors) for everyone who has contributed code, tasks and documentation.

## Citation and license

If you use AgentKernelArena in research, please cite:

```bibtex
@misc{younesian2026agentkernelarena,
  title = {{AgentKernelArena}: Generalization-Aware Benchmarking of {GPU} Kernel Optimization Agents},
  author = {Sharareh Younesian and Wenwen Ouyang and Sina Rafati
            and Mehdi Rezagholizadeh and Sharon Zhou and Ji Liu
            and Yue Liu and Yuchen Yang and Hao Li and Ziqiong Liu
            and Dong Li and Vikram Appia and Zhenyu Gu and Emad Barsoum},
  year = {2026},
  eprint = {2605.16819},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2605.16819}
}
```

GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff), which lists this paper as the preferred citation.

Report the repository revision, task selection, hardware and evaluation configuration with your results. AgentKernelArena is licensed under [Apache 2.0](LICENSE).
