---
myst:
    html_meta:
        "description": "Common AgentKernelArena configuration reference: run config.yaml schema, task contract links, CLI flags, scoring formula, and the agent registry."
        "keywords": "AgentKernelArena, API reference, config.yaml, CLI flags, scoring, agent registry, ROCm, GPU kernel"
---

# AgentKernelArena configuration and API reference

This topic documents run configuration files, per-task
configuration, command-line flags, scoring formula, and agent registry.

## Run configuration

A run configuration defines a single experiment. Start from a file under
`example_configs/` and copy it when creating a new experiment.

| Field | Type | Description |
| --- | --- | --- |
| `agent.template` | string | Agent to run. One of the [supported agents](../how-to/agents.md#supported-agents). |
| `tasks` | list of strings or mappings | Task selectors relative to `tasks/`. Use `all` for every task, a path prefix for a group, or a full path for a single task. A `{path, target_language}` mapping selects the same tasks with a per-task language. A task cannot be selected twice with different languages. |
| `target_language` | `triton`, `gluon`, `hip`, `flydsl` or `asm` | Implementation language for schema-v3 kernel tasks, which name none. Required for every kernel task unless the task has a per-task override; not needed by `qa_auditor` or the schema-v2 `tasks/e2e/` serving tasks. Verified on MI355X (`gfx950`) for all five languages; other architectures are implemented but unverified. |
| `target_gpu_model` | string | Target GPU model, for example `MI300X`, `MI325X`, `MI300A`, `MI355X`, or `RDNA4`; `MI300` remains the generic `gfx942` fallback. Used to select the Docker image architecture, set `PYTORCH_ROCM_ARCH`, and name the workspace. |
| `log_directory` | string | Directory for run logs. |
| `workspace_directory_prefix` | string | Prefix for the workspace directory. The full name is `<prefix>_<gpu>_<agent>`. |
| `agent_sandbox` | `auto`, `landlock` or `none` | Default `auto`: confine each optimizing agent's process tree to its task workspace with Linux Landlock wherever the sandbox supports the launch, and run other launches unconfined. `landlock` fails a run or task the sandbox does not support; `none` turns it off. See [Agent sandbox](../how-to/agents.md#agent-sandbox). |

GEAK resolves GPU IDs within the process-visible namespace; a masked Docker
worker uses logical device zero. Host allocations remain controlled by the
Docker/Slurm runner. GEAK search settings use the `agent` mapping in the
[GEAK guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/geak/README.md#runtime-setup). The `geak_v4` template
name is a registry alias for this same integration.

Agent-specific defaults live in `agents/<agent_name>/agent_config.yaml`.
Supported fields in the run config's `agent` mapping override those defaults;
see [agent settings](../how-to/agents.md#models-providers-and-agent-settings)
and the selected integration's directory for supported fields and precedence.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `agent.budget_mode` | `iterations` or `limits` | `iterations` | Cursor, Claude Code, Codex, DeepSeek Harness and Qwen Code. `limits` asks for no number of versions: the agent works until it ends its session or reaches a limit, agent time (`agent.timeout_seconds`) or model output (`agent.token_budget`), and a run that names neither gets the benchmark's standard limits. Any other value, `limits` with another agent, or a `limits` run whose `agent.timeout_seconds` is not a positive integer fails when the run starts. See [Agent budgets](../how-to/agents.md#agent-budgets). |
| `agent.token_budget` | mapping | none | Only allowed with `budget_mode: limits`. `output_tokens` (positive integer) is the limit on model output and defaults to the standard limit; `context_tokens` (positive integer) and `gpu_seconds` (positive number, needs a `gpu_sharing` section) are optional limits; `gateway: false` switches the task's metering gateway off: no request is counted or refused by it, and usage comes from the CLI's event stream, session files or session report (Qwen Code, and DeepSeek Harness with `api_key_header`, still send their requests through a forwarding-only gateway of their own launch). Tokens are counted as each provider reports them. See [Agent budgets](../how-to/agents.md#agent-budgets). |

Each launched task also gets an agent cost record at
`<run_dir>/agent_costs/<task_workspace>.json`. Unreported dollars and tokens
are `null`. See [Agent cost records](../how-to/agents.md#agent-cost-records)
for the fields and per-agent sources.

Example:

```yaml
agent:
  template: cursor

target_language: triton

tasks:
  - triton/normalization/rms_norm/bf16_h8192
  - {path: triton/gemm/gemm_a8w8, target_language: hip}

target_gpu_model: MI355X
log_directory: logs
workspace_directory_prefix: workspace
```

## Evaluation tools

`evaluation_tools` configures isolated kernel-analysis sidecars. When the
section is absent, the Docker runner starts the default set from
`src/eval_tools/defaults.py` on `gfx950` (`page_fault_guard`, `csan`,
`tilelens`, `triton_fpsan`, `rocjitsu_waitcheck`, `rocjitsu`, `volta`) and the scoring
process plans it under the `gated` policy with a 1200-second per-tool deadline;
elsewhere, or without the runner, an absent section is disabled. `null`,
`false` and an empty `enabled` list disable the stage. A configured mapping with
no enabled tools is also disabled unless the host runner supplies
`AKA_EVAL_TOOLS`; for a mapping, that host subset replaces its `enabled` value.
The built-in IDs are `triton_fpsan`, `gpu_asan`, `rocjitsu`,
`rocjitsu_waitcheck`, `rocjitsu_consan`, `hip_fpsan`, `page_fault_guard`,
`csan`, `tilelens`, and `volta`.

Sidecar build locks, integrated positive controls, and end-to-end fixtures
currently exist only for `gfx950`. GPU ASan's controls pass only on bare-metal
hosts, as recorded in the [runtime compatibility guide](mi355x-runtime.md).
Schema-v3 tasks use framework adapters; other task kinds need a task-specific
adapter and attestation, and enabling an image alone does not imply that a
kernel was analyzed. See [Check kernels with evaluation
tools](../how-to/use-evaluation-tools.md) for the support matrix and operational
requirements.

When tools are enabled, the selected scoring image must resolve to the same
immutable local Docker image ID as the scoring manifest pinned in
[`docker/eval-tools/images.lock.yaml`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/eval-tools/images.lock.yaml). The runner rejects a different build, launches by the verified ID,
and records both the selected reference and verified ID in plan source evidence.

Worker reports live at repository-root
`.eval-tool-artifacts/<worker-label>`. The runner mounts that specific host
directory read/write into both sidecars and the scoring container; the latter
submount remains writable when the quality-loop repository root is read-only.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `evaluation_tools.enabled` | boolean, string, or list of strings | empty | Tool IDs to plan. `true` expands to all nine built-ins; `false` disables the feature. A single string is accepted. Hyphens are normalized to underscores. When the host sets `AKA_EVAL_TOOLS`, its normalized subset is authoritative for both started sidecars and the in-container plan. |
| `evaluation_tools.policy` | `advisory`, `required` or `gated` | `advisory` for an explicit section; `gated` for the default set | `advisory` always permits performance but records an unsatisfied policy. `required` permits performance only when every applicable selected tool is ready, completes, and reports `clean`. `gated` blocks only on a `gate` tool's definite finding that the task's baseline, rechecked with the same tool, does not share. |
| `evaluation_tools.positive_control` | `required`, `optional`, `disabled`, or boolean | `required` | Requires the applicable synthetic known-bug startup control to pass before runtime capability is ready. `optional`, `disabled`, and `false` normalize to not required; the worker still runs and reports its control. |
| `evaluation_tools.timeout_s` | exact integer from 1 through 3600 | `3600` | Default maximum execution time for each selected tool. Booleans, floats, and numeric strings are rejected. |
| `evaluation_tools.runtime_profile` | string or `null` | `null` | Fallback runtime-identity assertion for plans whose tool has no `runtime_ref`. It does not select an image and must exactly match worker health when set. |
| `evaluation_tools.tools` | mapping | `{}` | Per-tool configuration keyed by normalized tool ID. Entries do not enable tools. |
| `evaluation_tools.tools.<id>.runtime_ref` | string or `null` | automatic host image ID | Exact bare local Docker image ID (`sha256:...`) asserted by the plan and compared with worker health. The `image_digest` key is an alias. This field does not select an image; omit it when using automatic host injection. |
| `evaluation_tools.tools.<id>.timeout_s` | exact integer from 1 through 3600 | top-level timeout | Per-tool timeout; it cannot exceed the top-level timeout. |
| `evaluation_tools.tools.<id>.role` | `gate` or `signal` | `signal` for `triton_fpsan` and `hip_fpsan`, otherwise `gate` | How the `gated` policy treats the tool's findings. Part of the plan and its fingerprint. |
| `evaluation_tools.tools.<id>.options` | mapping | `{}` | Adapter options, including argv lists and candidate-evidence paths. Reserved framework keys are rejected at run and task level: `positive_control_required`; GPU ASan runtime/preload/library keys; rocJITsu binary/config keys; the Volta binary key; Waitcheck CLI/C API keys; ConSan hook keys; and HIP-FpSan include/header keys. |

The exact reserved option keys are `positive_control_required` for every tool;
`asan_runtime_dir`, `hip_asan_runtime`, `host_asan_preload`,
`host_asan_lib_dir`, and `normal_rocm_lib_dir` for `gpu_asan`;
`rocjitsu_binary` and `config_path` for `rocjitsu`; `volta_binary` for
`volta`; `waitcheck_binary` and
`waitcheck_capi_wrapper` for `rocjitsu_waitcheck`; `consan_hook` for
`rocjitsu_consan`; and `include_dir` and `public_header` for `hip_fpsan`. They
are selected and attested by worker health, not YAML.

An explicit `evaluation_tools` mapping and each per-tool configuration reject
unknown fields. Unknown enabled tool IDs are also rejected. If both
`runtime_ref` and `image_digest` are supplied, they must be identical.

Example run-level section:

```yaml
evaluation_tools:
  enabled:
    - gpu_asan
  policy: advisory
  positive_control: required
  timeout_s: 600
  tools:
    gpu_asan:
      options: {}
```

The image is selected separately with a host override. The runner resolves and
attests its immutable local image ID automatically:

```bash
export AKA_EVAL_TOOL_IMAGE_GPU_ASAN='registry.example/eval-tool-gpu-asan@sha256:<digest>'
```

## Command-line flags

The in-container `main.py` entrypoint accepts these flags:

| Flag | Description |
| --- | --- |
| `--config_name <file>` | Config file to load (default `example_configs/quickstart_claude_mi300.yaml` for the generic MI300-series target). Pass a matching config explicitly on another GPU |
| `--run-suffix <suffix>` | Suffix appended to the run directory name (letters, numbers, `.`, `_`, `-` only). Useful for labeling A/B runs |
| `--resume-run <run_dir>` | Resume a specific run directory, skipping completed tasks |
| `--resume-latest` | Resume the most recent run in the workspace |

These flags are passed to the in-container entrypoint through `make docker-run`
or `make docker-parallel-run` (`CONFIG=` sets `--config_name`; `RUN_ARGS=`
forwards the rest):

```bash
make docker-run CONFIG=config_triton.yaml RUN_ARGS="--run-suffix with_mcp"
make docker-parallel-run CONFIG=config_triton.yaml GPU_IDS=0,1 RUN_ARGS="--run-suffix with_mcp_parallel"
```

The following flags are internal implementation details used by
`docker-parallel-run` and should not be passed manually in normal use:

| Flag | Description |
| --- | --- |
| `--run-name <run_dir>` | Explicit run directory shared by parallel init, workers, and post-processing |
| `--parallel-init` | Initialize the shared `.parallel/` queue |
| `--parallel-worker` | Claim and execute tasks from the shared queue |
| `--worker-id <id>` | Worker identifier used in queue descriptors and logs |
| `--postprocess-only` | Aggregate results once after all workers finish |

## Docker runner Make targets

The following Make targets are available for running experiments.

| Target | Description |
| --- | --- |
| `make docker-run CONFIG=example_configs/quickstart_claude_mi300.yaml` | Run tasks serially in one Docker container |
| `make docker-parallel-run CONFIG=example_configs/benchmark_cursor_mi355x.yaml GPU_IDS=0,1` | Run one Docker worker per listed GPU, using a shared dynamic task queue |
| `make docker-smoke` | Verify Docker, ROCm runtime visibility, Python imports, and GPU access |
| `make docker-check-agents CONFIG=example_configs/quickstart_claude_mi300.yaml` | Verify the first-class host CLI selected by the config inside Docker (`qa_auditor` resolves to its review backend; GEAK and its v2 aliases resolve to Claude Code). Override with `AGENTS=claude_code,codex`; use `AGENTS=all` for all three. Engine/SDK checks are separate from this CLI check |
| `make docker-shell` | Open an interactive shell in the experiment runtime |

`docker-parallel-run` accepts these environment variables:

| Variable | Description |
| --- | --- |
| `GPU_IDS` | Comma- or space-separated host GPU IDs. If omitted, the runner uses `rocm-smi --showid` |
| `RUN_ARGS` | Additional `main.py` flags, such as `--run-suffix`, `--resume-run`, or `--resume-latest` |
| `AKA_LOGICAL_GPU` | Logical GPU index inside a masked worker container. Defaults to `0` and normally should not be changed |

Each parallel worker sets `ROCR_VISIBLE_DEVICES` to the host GPU ID and sets
`HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and `GPU_DEVICE_ORDINAL` to the
logical GPU index inside the masked container. See
[Run tasks in parallel across multiple GPUs](../how-to/parallel-run.md) for the
full scheduling model.

## Task configuration

[Task definition, schema, and authoring](../how-to/add-task.md) is the canonical
reference for task configuration. It replaces the former task-family-specific
field tables on this page and covers:

- The schema-v3 `task.yaml`: axes, inputs, outputs, comparison bounds, baseline provenance and platform support.
- The reference, baseline, workloads and the `run()` candidate interface in every language.
- Static and runtime candidate rules, evaluation actions, cold-cache CUDA-graph timing and geometric-mean scoring.
- How to add or modify a task, and the QA requirement ([QA auditor](../how-to/qa-auditor.md)).

**Implementation status:** kernel tasks use schema v3 through the shared task
contract loader and evaluator; the end-to-end serving tasks under `tasks/e2e/`
keep schema v2 ([e2e kernel tasks](../how-to/e2e-kernel-tasks.md)). GPU
qualification is a separate claim, recorded by a QA auditor report. Run and
final-result schemas remain documented on this page; the task guide describes
executable task contracts.

### Evaluation profile

The evaluator infers a profile from `candidate.language`, declared candidate
paths, and source ownership. Add `evaluation_profile` only when that
inference is insufficient. Recognized profile overrides, including
`submission_paths`, are recorded in
`resolved_task_profile.explicit_overrides`. Unknown profile fields are currently
ignored, so use only the documented keys.

| Field | Type | Description |
| --- | --- | --- |
| `evaluation_profile.language` | string | Canonical values are `triton`, `gluon`, `hip`, `flydsl`, and `unknown`. For a task with an execution config it must equal `candidate.language`. `gluon` and `unknown` report every tool as `unsupported`. |
| `evaluation_profile.artifact_kind` | string | `source_aot`, `python_jit`, `hsaco_precompiled`, or `unknown`. |
| `evaluation_profile.framework` | string | Framework identity such as `standalone`, `aiter`, `rocblas`, or `rccl`. |
| `evaluation_profile.instrumentation_control` | string | `compiler_controlled`, `recompile`, `none`, or `unknown`. This describes whether the selected candidate can be rebuilt/instrumented. |
| `evaluation_profile.adapter` | string or `null` | Explicit adapter identity, for example `triton_aot`, `flydsl_aot`, or `hip_fpsan_manual`. It is a claim that must still be supported by adapter options/evidence. |
| `evaluation_profile.source_available` | boolean | Whether source for the selected candidate is available to the evaluator. |
| `evaluation_profile.submission_paths` | string or list of strings | Additional workspace-relative evidence files. The execution config always includes candidate declarations and protected task inputs; this field extends that set and cannot hide candidate edits. Absolute paths and `..` are rejected. |
| `evaluation_profile.fpsan_ported` | boolean | Explicit evidence that the HIP reference and candidate were manually ported to HIP-FpSan value semantics. |
| `evaluation_profile.rebuilt_from_source` | boolean | Explicit evidence used when a framework/library path is rebuilt from controlled source. It does not replace artifact attestation. |

### Task-level tool adapters

Schema-v3 kernel tasks declare neither `evaluation_profile` nor `evaluation_tools`:
the `task.yaml` contract has no such fields, and every tool uses the framework's
own v3 adapter. The candidate is the `solution/` tree and the language is the
run's `target_language`. The rest of this section applies to task kinds whose
execution config carries these sections.

A task can register adapters for known tools, including tools the current run
does not enable. Disabled adapters are validated and remain dormant. The only
allowed task-level structure is:

```yaml
evaluation_tools:
  tools:
    gpu_asan:
      timeout_s: 300
      options:
        command: [python3, scripts/eval_tools/run_gpu_asan.py]
```

For an enabled tool, `timeout_s` must be between 1 and the run-level value. Task configuration cannot
enable another tool, change the top-level `policy` or `positive_control`, select
another runtime image, increase a timeout, or set any reserved framework option
listed above. Other options are merged over the run-level options.

Commands are argv lists, not shell strings. The built-in adapter keys are:

| Tool | Adapter keys |
| --- | --- |
| `triton_fpsan` | `comparison_command` or `command`; optional invocation-artifact-contained `attestation_path`. |
| `gpu_asan` | `command`; optional invocation-artifact-contained candidate `attestation_path`. ASan runtime/preload/library paths come only from verified sidecar health. |
| `rocjitsu` | HIP uses `launcher` or `command`, with optional `expected_kernel` and invocation-artifact-contained `race_report` whose filename must be `race.log`. Triton/FlyDSL requires `capsule` and the exact `triton_aot`/`flydsl_aot` profile adapter; arbitrary launchers and task-configured race-report paths are rejected. The capsule must be workspace-contained, single-dispatch, contain a golden expected output, be manifest-valid, and target `gfx950`. Binary/config and the trusted replay helper come only from the image/health. Automatic trusted capsule capture from correctness is not implemented. |
| `rocjitsu_waitcheck` | `code_object`, `expected_kernel`, and non-negative integer `kernel_entry`. The workspace-contained unbundled final ELF is SHA-256-bound to the plan; an image-owned inventory must match its exact `gfx950` descriptor before structured C API analysis. |
| `rocjitsu_consan` | `code_object`, focused native `command`, and independent `oracle_command`. The instrumented command must explicitly name and load the code object. Strict record/replay, SHA-256/FNV identity, complete accounting, and an oracle pass are required. Broad AITER/rocBLAS/RCCL runtimes are rejected. |
| `hip_fpsan` | `comparison_command` or `command`; optional invocation-artifact-contained candidate `attestation_path`; requires `evaluation_profile.fpsan_ported: true`. The include path comes only from verified sidecar health. |

Sidecar health attests and injects runtime-internal assets. Candidate/task
configuration cannot override or supply ASan preload/library paths, the
rocJITsu binary/config path, the Volta binary, the Waitcheck CLI/C API wrapper, the ConSan hook,
or the HIP-FpSan include path.

Build-attestation JSON must store `artifact_path` relative to the directory
containing that JSON. The artifact must be beside or below the attestation;
absolute paths, `..`, and symlink resolutions that escape the directory are
rejected. The parser resolves the relative path in the scoring namespace and
verifies the declared SHA-256.

Each execution uses a fresh
`<tool>/<plan-fingerprint>/<invocation-id>` artifact directory. Custom
attestation and race-report paths are resolved against that directory; an
absolute path is accepted only when its resolution remains inside it.

### Platform support

`platform_support.status: skip` excludes a task unconditionally. An active task
with `platform_support.required_arch` is run only when that value matches the
detected GPU architecture. If `platform_support` is omitted, the task remains
runnable on every architecture.

## Result schema (`task_result.yaml`)

Each task produces a `task_result.yaml` in its workspace:

| Field | Description |
| --- | --- |
| `task_name` | Full task-directory path relative to `tasks/`, including any suite/difficulty levels |
| `pass_compilation` | Whether the optimized kernel compiled |
| `compilation_error_message` | Error text if compilation failed, else `null` |
| `pass_correctness` | Whether correctness passed |
| `correctness_error_message` | Error text if correctness failed, else `null` |
| `pass_tool_gate` | Whether the selected evaluation-tool policy allows performance to proceed. Defaults to `true` when tools are disabled. This is independent of `pass_correctness`. |
| `tool_policy_satisfied` | Whether every applicable selected tool was ready and completed with a `clean` finding status. Under `advisory`, this can be `false` while `pass_tool_gate` remains `true`. |
| `tool_evaluation` | Versioned complete plan, plan fingerprint, profile, capability, execution, finding, evidence, and decision data. Omitted when no tool is enabled. |
| `base_execution_time` | Baseline runtime in ms |
| `best_optimized_execution_time` | Best optimized runtime in ms |
| `speedup_ratio` | Speedup over baseline: the geometric mean of the per-case speedups, or with `case_weights` the serving-weighted speedup `Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ` |
| `case_weights` | Present only for a task with [case weights](../how-to/add-task.md#case-weights): performance case ID to weight |
| `score`, `score_method` | The task's [score](#scoring) in `[0, 1]` and the formula that produced it |
| `roofline`, `candidate_initial_state`, `roofline_score` | Present for a kernel task with a roofline: the inputs and the parts of its [roofline progress score](#roofline-progress) |
| `baseline_benchmark_methods` | Timing methods observed while measuring the baseline |
| `optimized_benchmark_methods` | Timing methods observed while measuring the optimized kernel |
| `benchmark_method_consistent` | Whether baseline and optimized timing methods matched |
| `workload_consistent` | Whether every baseline/optimized case paired and reported the same shape, parameters, and dtype |
| `workload_mismatches` | Per-case workload differences; mismatches disable performance scoring |
| `valid_baseline_cases` | Number of baseline test cases with usable timing results |
| `valid_optimized_cases` | Number of optimized test cases with usable timing results |
| `speedup_calculation_error_message` | Error text if speedup could not be calculated, else `null` |
| `optimization_summary` | Framework-generated note identifying the optimizing agent and centralized evaluator |
| `agent_sandbox` | Present unless the agent is the QA auditor. Combines every invocation of the task that launched its agent: `mode` (of this invocation), `status` (`enforced`, `unattested`, `invalid`, `mixed`, `not_applied`, `off` or `not_launched`), `invocations`, `launches`, and when they apply `abi`, `reason` and `home_isolated: false`. `unattested` and `invalid` are never accepted, and `landlock` accepts only `enforced`. Each invocation's own record is under `agent_execution.sandbox`. See [Agent sandbox](../how-to/agents.md#agent-sandbox). |
| `score` | Computed score (see below) |

`tool_evaluation` uses this high-level shape:

| Field | Description |
| --- | --- |
| `schema_version` | Evaluation-tool result schema version. |
| `plan_fingerprint` | SHA-256 over normalized configuration, resolved task profile, plugin versions, captured original/candidate evidence for declared paths, verified scoring-image reference/ID, and the content digest of a configured replay capsule. |
| `plan` | Complete immutable plan: schema, policy, profile, ordered tool records (runtime reference, plugin version, timeout, and options), fingerprint, and source evidence. |
| `policy` | `advisory`, `required` or `gated`. |
| `overall_status` | `clean`, `finding`, `incomplete`, or `not_applicable`. |
| `resolved_task_profile` | Inferred profile plus auditable explicit overrides. |
| `source_evidence` | Captured-original and candidate fingerprints plus manifest metadata, including `metadata.scoring_runtime.image_id` and `.reference` when tools run. |
| `decision` | `allowed`, `policy_satisfied`, machine-readable reason strings, and under `gated` the `blocking` findings that stopped performance. |
| `tools.<id>.capability` | Separate `engine`, `adapter`, `runtime`, and resolved `effective` checks. |
| `tools.<id>.result.execution` | `not_run`, `completed`, `tool_error`, or `timeout`. |
| `tools.<id>.result.finding` | `not_evaluated`, `clean`, `found`, or `inconclusive`. |
| `tools.<id>.result.findings` | Structured finding records. |
| `tools.<id>.result.artifacts` | Paths to retained reports/attestations. Raw stdout/stderr is omitted from the YAML summary by default. |

Execution status and finding status are deliberately independent. A sanitizer
can terminate the candidate while producing a valid finding, and a process can
exit zero without proving that an instrumented kernel ran.

The complete `plan.tools` records make the selected runtime, plugin version,
timeout, and options reconstructable from the report. Ordinary option path
strings still do not hash referenced adapter, HSACO, or input contents; include
those files in `evaluation_profile.submission_paths` or add explicit digests. A
configured rocJITsu `capsule` is handled specially: its JSON SHA-256/size are
added to source evidence and the fingerprint, while capsule validation verifies
the manifest's HSACO and blob hashes. This does not prove the capsule came from
the ordinary correctness run.

## Scoring

`score` is in `[0, 1]`. It is computed only when compilation and correctness
pass and the comparison is valid: `benchmark_method_consistent: true`, a finite
positive `speedup_ratio`, complete case coverage, matching workloads, and no
blocking tool or verification finding. Otherwise it is `0`; aggregate timing
fields are not a fallback for missing evidence. `score_method` records which of
the two formulas below applied.

### Roofline progress

`score_method: roofline_progress` applies to a kernel task that ships a
[`roofline.json`](../how-to/add-task.md#rooflinejson), which every kernel task in
this repository does. The roofline gives, for each performance case, an
estimate `E` of the time a well-built kernel should reach on the target GPU and
a hard lower bound `L <= E` that no correct kernel can beat. The score is how
much of the way from the baseline to the roofline the candidate went, so a task
with 1.5× of room and a task with 100× of room are on one scale. An agent is
never given the roofline's times: the evaluator reads them from the task
package and records them in `task_result.yaml` after the agent has finished
([what an agent is given](../how-to/add-task.md#rooflinejson)).

For performance case `i`, let `b` be the baseline time measured in this
evaluation and `s` the measured speedup:

```text
u = sign(ln s) * max(|ln s| - ln 1.02, 0)     a change within 2% is no change
d = ln(max(1.3, b / E))                       the case's room, at least 1.3x
h = max(1, ln(b / L) / d)                     the progress at the hard bound
p = clip(u / d, -1, h)                        0 at the baseline, 1 at the estimate, h at the bound

P = sum of q_i * p_i                          q_i: the case weights, else 1 / n
w = clip((min_i s_i - 0.80) / 0.15, 0, 1)     discount by the slowest case
a = 0.10 for a candidate that started from an empty template, else 0

score = min(1, a + (1 - a) * w * P)           when P >= 0
      = max(0.01 if a > 0 else 0, a * (1 + P))   when P < 0
```

- **Measured inputs.** The final evaluation runs each arm in several fresh
  processes ([final evaluation](benchmark-methodology.md#final-evaluation)).
  The k-th baseline process is paired with the k-th candidate process; `s` is
  the median of the paired time ratios and `b` the median baseline time, both
  from `interleaved_rounds`. Roofline times are microseconds per timed call.
- **Progress above 1.** A candidate faster than the estimate keeps earning
  progress down to the hard bound, which can make up for other cases; the score
  itself stops at 1.
- **Slower cases.** A case slower than the baseline has negative progress, at
  most `-1`. Independently, the slowest case scales positive progress: it
  counts in full at 0.95× of the baseline or faster, and not at all at 0.80× or
  slower. Progress on the other cases therefore does not hide a case that
  became much slower.
- **Starting state.** A candidate in the baseline's language starts from a copy
  of the baseline (`candidate_initial_state: implemented`) and earns nothing
  for handing it back. A candidate in another language starts from an empty
  template (`unimplemented`): a correct implementation earns `0.10` at the
  baseline's speed, progress earns the remaining `0.90`, and a candidate slower
  than the baseline keeps `0.10 * (1 + P)`, at least `0.01`.
- **Alerts.** A candidate or baseline time more than 5% below a case's hard
  bound is listed in `roofline_score.alerts` (`candidate_below_bound`,
  `baseline_below_bound`). The score is unchanged; the measurement or the
  roofline of that case needs checking. Cases marked `data_dependent` in the
  roofline raise no alert, because their work varies with the generated inputs.

The constants are in `src/score.py`:

| Constant | Default | Effect |
| --- | ---: | --- |
| `BLANK_START_BASE` | `0.10` | Score of a correct candidate written from an empty template, before any speedup |
| `SLOWER_FLOOR` | `0.01` | Least score of such a candidate when it is slower than the baseline |
| `SPEEDUP_DEADBAND` | `1.02` | Speedup factor, either way, that counts as no change |
| `MIN_HEADROOM` | `1.3` | Least room `b / E` a case is scored with |
| `DISCOUNT_ZERO_SPEEDUP`, `DISCOUNT_FULL_SPEEDUP` | `0.80`, `0.95` | Slowest-case speedups at which the score is fully discounted and not discounted |
| `BOUND_ALERT_MARGIN` | `0.05` | Fraction below a hard bound at which a time is reported |

**Example**: eight cases whose baselines are each 4× above the estimate, all
made 2× faster, give `p = (ln 2 - ln 1.02) / ln 4 = 0.486` per case, so
`P = 0.486`. A candidate that started from the baseline scores `0.486`; one
written from an empty template scores `0.10 + 0.90 * 0.486 = 0.537`. The same 2×
on cases with 100× of room is `P = 0.146`. If one of the eight cases instead
runs at 0.9× of the baseline, `P = 0.417` and the discount is `0.667`.

The result records what the score was computed from:

| Field | Description |
| --- | --- |
| `score_method` | `roofline_progress` or `speedup` |
| `roofline` | The task's roofline record: `version`, `arch` and per-case `estimate_us`, `bound_us` |
| `candidate_initial_state` | `implemented` or `unimplemented` |
| `roofline_score.progress` | The task's progress `P` |
| `roofline_score.slowest_case_speedup`, `.slowest_case_discount` | `min s` and `w` |
| `roofline_score.blank_start_base` | `a` |
| `roofline_score.cases.<id>` | The case's `speedup`, `baseline_us`, `progress` and `progress_at_bound` (`h`) |
| `roofline_score.alerts` | Cases with a time below a strict bound |
| `roofline_score.error` | Why a valid comparison could not be scored (it then scores `0`) |

Record `roofline.version` with any score you report: scores computed from
different roofline versions are not comparable.

`tests/fixtures/roofline_progress_vectors.json` holds reference vectors for the
formula: synthetic inputs with the expected score, progress, discount, per-case
progress and alerts, to an absolute tolerance of `1e-9`. Use them to check
another implementation of the score.

### Speedup

`score_method: speedup` applies where no roofline exists: the end-to-end serving
tasks, a kernel task without a `roofline.json`, a kernel task evaluated on
another GPU architecture than its roofline's `arch`, and
[held-out evaluation](../how-to/held-out-evaluation.md), whose generated cases
have no roofline. It is a bounded power-family reward, by default the linear
curve (`p = 1`) with a `1.05×` speedup cutoff:

```text
s = speedup_ratio
score = max(0, 1 - speedup_threshold / s) ** p
```

`s` is the task's `speedup_ratio`: the geometric mean of the per-case speedups,
the serving-weighted speedup of a task with case weights, or the paired
throughput ratio of a serving task. Apply the formula **once to that ratio**;
do not average per-case rewards or divide the two aggregate timing fields. At
the default cutoff the candidate must be more than `1.05×` faster to score
above zero, and a positive task score does not guarantee every case improved.

| Constant | Default | Effect |
| --- | ---: | --- |
| `SCORE_POWER` | `1.0` | Exponent `p`: `1.0` linear, `0.5` concave, `2.0` convex |
| `SCORE_SPEEDUP_THRESHOLD` | `1.05` | Speedup at or below which the score is zero |

Both constants must be finite and positive. With the default `p = 1`, the score
is the fraction of runtime saved beyond the threshold, and its slope stays
finite at the cutoff. Any `p < 1` has an unbounded slope as `s` approaches the
cutoff from above, so scores of candidates just above `1.05×` swing with timing
noise.

**Example**: For a correct candidate with `s = 1.25`, the default score is
`1 - 1.05 / 1.25 = 0.16`.

### Result interpretation and historical reports

Scores are in `[0, 1]`, with faster valid candidates approaching `1`. Compilation
and correctness are prerequisites. A correct candidate that is no faster than
the baseline can score `0`; use the explicit correctness and acceptance fields
for those outcomes.

Kernel tasks were scored by the speedup formula before they had rooflines, and
by a `20 + 100 + 100 * speedup_ratio` scale before that. Stored historical
scores, and runs using different constants or roofline versions, are not
directly comparable. Existing reports are not migrated automatically. Running
post-processing again recalculates each `task_result.yaml` score using the
current constants, so use copies when rescoring historical runs and retain the
code revision and parameter values with the experiment. A report scored before
`score_method` existed keeps its fields and its speedup score, so its run still
counts as complete. A report that names `score_method: roofline_progress`, or
holds a roofline, is scored by progress or not at all: when its roofline record
is missing or unusable it scores `0` with a `framework_error` and keeps the
method, and the run reports show the error beside the task. A roofline record
that does not name exactly the cases the report's paired timing rounds
measured, or rounds in which one process lists a case twice, counts as
unusable. Post-processing reads `task_result.yaml` only as a regular file of at
most 64 MiB and does not follow a link at its path. In a run that keeps session
records (`.task-sessions/`), a task without its completion record
(`completion.json`) is not scored and is left out of the run reports, with a
warning that names it.

`reports/task_type_breakdown.json` counts the tasks of each measurement group
by method (`measurement_groups.<kind>.score_methods`), and post-processing warns
when one group mixes methods, as a run resumed across a change of the scoring
rule does: the group's total and average score then mix two scales. The same
file counts the tasks of each group by the budget their agents searched under
(`measurement_groups.<kind>.agent_budgets`: `modes`, `time_limits_s` and
`output_token_limits`; a task whose agent was never launched is not counted).
It also lists, by task and target language (`""` for a result that names
none), the roofline version of each result scored by roofline progress
(`roofline_versions`; `null` where the scorer refused the roofline), the
digest of the package each result ran from (`task_packages`) and the digest
of the candidate source policy its session began under (`harness_policies`,
from the session's `harness.json`); the last two are `null` where no record
names the value, for a result whose report cannot be read and for two results
of one task and language.

For an A/B pair, compare completed run directories with:

```bash
python3 src/tools/compare_runs.py <baseline-run-directory> <treatment-run-directory>
```

The comparison prints a note when the two runs were scored by different
methods, or when a run mixes methods within a measurement group, and does not
mark the score difference as better or worse; compare their speedups then, not
their scores. It prints the same kind of note when the agents of the two runs
searched under a different [budget](../how-to/agents.md#agent-budgets) (mode,
agent time limit or output-token limit, compared within each measurement
group): a longer search finds more, so neither the scores nor the speedups of
such runs are like for like, and no line of the comparison, overall or per task
type, is marked as better or worse. The same holds unless both runs hold the
same tasks and each ran in the same target languages from the same task
package in both, as the reports list them: under another package the task's
instructions or checks changed, in another target language the candidate
starts from another state and the progress score from another base, and a task
that only one run has moves that run's sums and rates while no result of both
runs changed. Nor is a line marked when a result of both runs was checked by
another harness policy, or no session record names its policy: a candidate
that one set of source rules refuses another accepts. A score difference is not
marked either when a result of both runs was scored against two roofline
versions, or when a report names no version for a result it scored by roofline
progress.

## Agent registry

Agents register themselves into a shared registry with the `register_agent`
decorator, and the framework loads only the selected agent:

```python
from agents import register_agent

@register_agent("your_agent")
def launch_agent(eval_config, task_config_dir, workspace):
    ...
    return result
```

The selectable agent names are defined by the `AgentType` enum in
`src/module_registration.py`. See [Configure agents and models](../how-to/agents.md)
for the integration steps.
