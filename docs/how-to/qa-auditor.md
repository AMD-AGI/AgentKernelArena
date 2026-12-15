---
myst:
    html_meta:
        "description": "Use the AgentKernelArena qa_auditor agent to audit GPU kernel tasks: itemized blocking and warning findings, reproduced counterexamples, and a framework-finalized qa_report.yaml."
        "keywords": "AgentKernelArena, QA auditor, task quality, GPU kernel, ROCm, qa_report, counterexample"
---

# Audit tasks with the QA auditor

The `qa_auditor` agent audits tasks; it does not optimize kernels. Use it to
qualify a new or changed task before its PR and to audit existing tasks before
using them in a controlled comparison or in RL data collection.

Before adding or modifying a task, read
[Task definition, schema, and authoring](add-task.md). That guide owns the task
contract; this page owns the audit rubric.

## How an audit works

1. The framework materializes the task into a workspace and runs its **initial
   validation**: `validate-task`, then baseline compile, correctness and
   performance, and a copy of the baseline as a candidate when the baseline is
   in a target language. The captured evidence is trusted framework state.
2. The auditor runs its **deterministic checks** over the task package, that
   evidence and a GPU **control suite** (known-wrong implementations the
   correctness check must reject). A perturbing control that never changes a
   checked tensor (for example fp8 rounding of integer outputs, or zeroing half
   of a single-element output) is reported as not applicable instead. No model
   is involved, and the checks run before any model sees the workspace. For a
   [multi-GPU task](add-task.md#multi-gpu-tasks) the suite runs on every rank,
   and a control that fails on any rank is rejected.
3. A **model review** reads the task for problems the deterministic checks
   cannot see (semantic mismatches, unexercised input domains,
   unrepresentative workloads, false README or provenance claims). Its
   findings are warnings unless it supplies a counterexample the framework
   reproduces (below).
4. The framework verifies that the audit changed neither the initial candidate
   nor the captured evidence, then writes `qa_report.yaml`.

Kernel tasks are audited as the task itself: the audit does not need
`target_language`. The candidate is the baseline when the baseline's language is
a target language. The e2e serving tasks under `tasks/e2e/` are also audited
(see [e2e kernel tasks](e2e-kernel-tasks.md)).

## Run the auditor

Use `example_configs/qa_audit_all_mi355x.yaml` to audit every task, or save a
local config such as `config_qa.yaml` (the repository ignores `config_*.yaml`;
keep PR-specific task lists out of `example_configs/`):

```yaml
agent:
  template: qa_auditor
  backend: claude_code        # claude_code | codex | none
tasks:
  - "*/normalization/rms_norm"   # every baseline language
  # - all                     # audit every task
target_gpu_model: MI355X
log_directory: logs
workspace_directory_prefix: workspace
```

```bash
make docker-run CONFIG=config_qa.yaml
```

For a large batch on a multi-GPU server, run one auditor worker per GPU:

```bash
make docker-parallel-run CONFIG=config_qa.yaml GPU_IDS=0,1,2,3,4,5,6,7 \
  RUN_ARGS="--run-suffix qa_round1"
```

Resume skips only tasks whose `qa_report.yaml` is finalized (below). A partial,
edited or copied report is rerun. Tasks excluded by `platform_support` are
filtered before workspace creation and produce no report.

Qualify a task on MI355X (gfx950), where the Triton, Gluon, HIP and FlyDSL
languages are verified. Claims for other architectures are reported as
`QA-UNVERIFIED-ARCH` warnings.

## Configure the review backend

The review's defaults live in `agents/qa_auditor/agent_config.yaml`:

```yaml
review:
  backend: claude_code        # claude_code | codex | none
  model: null                 # null uses the backend CLI's default
  effort: high
  timeout_seconds: 3600       # model review
  counterexample_timeout_seconds: 1800   # each reproduction run
```

A run configuration overrides `backend`, `model`, `effort` and
`timeout_seconds` under `agent:`. `controls_timeout_seconds` (default 7200)
limits the control suite. Selecting another backend without a `model` or
`effort` uses that CLI's defaults rather than inheriting the previous backend's.

Set `backend: none` to run only the deterministic checks. The report then
carries a `QA-REVIEW-UNAVAILABLE` warning ("model review disabled by
configuration"); every blocking check still applies. Backend CLI installation
and authentication are described in [Configure agents](agents.md).

## Findings and severity

Each finding names one check, its severity, a detail and a fix. **Blocking**
findings come only from deterministic checks or from a counterexample the
framework reproduced. **Warnings** never block, and each carries the reason and
a suggested fix; read them, since a warning can be a real defect the audit could
not prove.

| Check | Severity | Meaning | Fix |
| --- | --- | --- | --- |
| `QA-AUDIT` | blocking | The audit did not run to completion (framework or environment failure, a missing or altered report, or the audit changed protected task state). | Fix the reported failure and rerun. |
| `QA-SPEC` | blocking | `task.yaml` or `workloads.json` does not load, including the [case-weight](add-task.md#case-weights) rules. | Fix them until the framework loads them. |
| `QA-PACKAGE` | blocking | A task file imports a production package (`aiter`, `vllm`, `sglang`, ...), uses a process, network, dynamic-import or file API (including one reached as an attribute, such as `torch.ctypes` or `torch.os`), names an absolute path, includes a vendor library header in a HIP baseline, or ships a binary. | Vendor the code into the task; use only the task and allowed libraries. |
| `QA-REFERENCE` | blocking | The reference imports anything but PyTorch, standard math helpers and task-root helpers, or returns a bfloat16, float16 or float8 result. | Write `reference.py` in float32/float64 PyTorch only. |
| `QA-PROVENANCE` | blocking | The baseline's (or `pytorch_baseline`'s) revision is not a fixed commit or release, a provenance field is a placeholder, or non-Apache-2.0 code has no `LICENSE` in its directory (`baseline/LICENSE` or `pytorch_baseline/LICENSE`). | Fill the provenance (`baseline.provenance`, `pytorch_baseline.provenance`) with the real source, revision, path and license. |
| `QA-PYTORCH-BASELINE` | blocking | A PyTorch baseline (`baseline.language: pytorch` or `pytorch_baseline/`) uses something other than eager PyTorch and the standard library (`torch.compile`, `torch.ops`, `torch._C`, `torch.library`, Triton, a production package), or its directory holds a file other than Python source, `LICENSE` or README; or a `pytorch_baseline` failed a baseline case's check or timing (which does not fail the baseline). | Rewrite it in eager PyTorch; keep it graph-capturable; make it pass every case. |
| `QA-INITIAL` | blocking | Framework initial validation did not accept the task. The detail names every failed case, grouped by role, action and failure kind; `evidence.failed` holds up to eight of them with reasons built from the evaluator's structured records (a reason that starts with `pytorch_baseline` comes from the PyTorch baseline checked and timed beside the baseline), and `evidence.errors` the framework's error text. | Make `validate-task` and baseline compile, correctness and performance pass; see [Reading a QA-INITIAL failure](#reading-a-qa-initial-failure). |
| `QA-POSITIVE` | blocking | A copy of the baseline fails as a candidate, including a `harness_tampering` failure. | Make the baseline satisfy its language's candidate rules (kernels only, no PyTorch computation, no process/FFI/interpreter modules reached through attributes, capturable launches) and stop changing evaluator, PyTorch or interpreter bindings. |
| `QA-TIMING-METHOD` | blocking | A performance case, or the `pytorch_baseline` timed beside it, was not timed as an amortized cold-cache CUDA graph (`cuda_graph_cold_cache_amortized`), or, for a multi-GPU task, with the synchronized single-call cold-cache timing (`cuda_graph_cold_cache`). | Make the baseline (and the PyTorch baseline) graph-capturable on the current stream. |
| `QA-TIMING-FLOOR` | blocking | A performance case takes the baseline under 4 us of amortized cold-cache time (the scored `execution_time_ms`, not `single_call_cold_ms`), or, for a multi-GPU task, under 10 us. The PyTorch baseline has no floor of its own. | Use larger production shapes; keep small shapes correctness-only. |
| `QA-TIMING-CONTROL` | blocking | The baseline's output checks accepted a timed call that never ran the operator (`reference_control_undetected_calls` > 0), so the checks cannot show that each timed call did its work. | Make the outputs or updated mutable inputs differ from what preparation leaves for every performance case. |
| `QA-EVAL-BUDGET` | blocking | A multi-GPU task's final evaluation, estimated from the audit's own actions (each role's compile and correctness once, performance twice), takes more than 600 s. | Compile fewer specializations or use fewer or smaller performance cases. |
| `QA-SPAN-EVIDENCE` | blocking | A task with the [production-range span exemption](add-task.md#production-range-span-exemption) has a `perf_min` or `perf_max` endpoint case that the baseline run did not measure or that takes under 10 us, or a narrowed endpoint whose probe (the nearest observed value just outside it, which the auditor times in a scratch copy of the workspace) takes 10 us or more. | Remeasure and correct the evidence's perf range, or drop the exemption and meet the 100× rule; keep faster shapes correctness-only. |
| `QA-CONTROLS` | blocking | A known-wrong control implementation passes correctness. | Strengthen inputs, cases or the error bound. |
| `QA-CONTROLS-RUN` | blocking | The control suite timed out, wrote no report or did not complete. | Fix the input, reference or baseline failure it reports. |
| `QA-INPUTS` | blocking | An input draw is degenerate (constant, or exactly representable in a lower precision than declared). | Use a distribution whose values vary. |
| `QA-COUNTEREXAMPLE` | blocking | A wrong implementation that the task accepts fails an in-domain case, reproduced by the framework. | Add the counterexample's input domain to the workloads or tighten the bound. |
| `QA-POSITIVE-UNAVAILABLE` | warning | The baseline language (TileLang or PyTorch) cannot be copied as a candidate, so no positive control ran. | Consider a Triton baseline. |
| `QA-BOUND-OVERRIDE` | warning | `compare` departs from `baseline_relative` with `k: 2`, or sets `baseline_min_sqnr_db`, a violation fraction or a `decode` hook. | Justify the override in README.md or return to the default. |
| `QA-BOUND-CALIBRATION` | warning | The reference evaluated with float32 instead of float64 (a correct implementation with float32 accumulation and library reduction orders) fails a non-exact bound (`baseline_relative`, `sqnr`, `tolerance` or `output_rounding`). | Unless the baseline is known to be more accurate than float32 accumulation, loosen the bound (`sqnr` `min_db`, `tolerance`, or `k` and `max_violation_fraction`) and justify it in README.md. |
| `QA-NONDETERMINISTIC` | warning | The baseline is not bitwise deterministic across repeated runs. | Informational: `baseline_relative` compares against one baseline run per draw. |
| `QA-SPAN-EXEMPTION` | warning | The performance cases use the production-range span exemption instead of the 100× span rule; the finding shows the observed range, the perf range, the share of observed calls it covers and the evidence source. | Informational: confirm the evidence and that no context or sequence axis could meet the 100× rule. |
| `QA-README` | warning | The task has no README.md. | Describe the operator, production source and workload origin. |
| `QA-UNVERIFIED-ARCH` | warning | `platform_support.required_arch` names an architecture the audit did not run on. | Audit on each claimed architecture or document it as unverified. |
| `QA-REVIEW` | warning | A model-review finding without a reproduced counterexample. | Review it; supply a counterexample to make it blocking. |
| `QA-REVIEW-UNAVAILABLE` | warning | The review is disabled, failed, timed out or wrote an unusable draft. | Rerun with a working backend, or accept a deterministic-only audit. |

The authoritative table is `agents/qa_auditor/rubric.py`; the report records its
`rubric_version`.

### Reading a QA-INITIAL failure

A report that stops at `QA-INITIAL` has no control evidence, so the finding
itself records what failed. Its detail names every failed case, sorted and
grouped by role, action and failure kind, which stay the same when the same
cases fail again for the same reasons (a long case ID shows as a prefix and a
digest, and a list too long to show ends with a digest of the whole set). Up
to eight failed cases are under `evidence.failed`, each with a reason built
only from the evaluator's structured records: the outputs that failed and
their diagnostics, the sample, call and draw or the seed, the rank, or the
evaluator's consistency or control message. Free-form error text (an
exception, a runner's message) is not copied into the report, since every
consumer of the report would have to filter it for credentials; it stays in
the task session's action records. The framework's own error text, with the
credentials it can recognize removed, is under `evidence.errors`, and is the
detail when no action record explains the failure. The failure kind tells you
where to look:

- `numerical_mismatch`: an output of the measured or checked calls failed its
  bound. The reason names the output, its bound, the diagnostics that failed
  it (non-finite and out-of-bound elements, violation fraction, peak, bias z
  score or SQNR) and the sample, call and draw (performance) or seed
  (correctness). When the baseline or the exact-copy initial candidate fails
  this way in a performance action but passes when rerun, suspect the
  baseline itself, for example a race between workgroup threads that only
  shows when warps fall out of step. Do not treat it as noise.
- `unverifiable_measurement`: the timed calls could not be shown to do the
  operator's work. Either the per-call output control passed buffers that the
  operator never wrote, or the amortized median fell below the
  [consistency bound](../reference/benchmark-methodology.md#draws-and-checks) on both
  single-call references. The reason quotes that message, which gives the
  amortized median and both references.
- `execution_error`: the case crashed, or its timing was invalid. Its error
  text is in the action record.
- `action_deadline`, `invalid_evidence`, `action_not_started` or
  `action_error`: the action produced no usable result, because it ran past its
  deadline, its evidence was rejected, its command could not be started, or for
  another reason. When the framework rejected the evidence of a command that
  did report a failure (a multi-GPU failure without the manifest's cases, for
  example), the command's own kind is used.

A multi-GPU case names the failing rank. When a task declares a
`pytorch_baseline`, the baseline correctness and performance actions check and
time it beside the baseline, and its failure fails that baseline case: the
reason starts with `pytorch_baseline`, and an `execution_error` row's metadata
says which implementation raised (`implementation`). A serving task's case takes the
runner's failure category (for example `model_numerical`) as its kind. A kind
outside the known set is reported as `other_failure`. A failed baseline
correctness action that a `diagnostic` correctness policy accepted did not
stop the task and is not listed. Model prompts (the QA review, and the quality
loop's repair and repair-review prompts) receive only each failed case's role,
action, case and kind; a finding without action records reaches them as a
fixed notice. A value the evaluator wrote as `1e300` (an infinite peak, an
SQNR of minus infinity) is shown as non-finite.

## The counterexample rule

A model opinion alone never fails a task. To make a review finding blocking, the
reviewer supplies a complete wrong candidate solution in the baseline's language
and one additional workload case inside the declared interface domain (every
`var` axis within its `[min, max]` and `multiple_of`). In a fresh copy of the
workspace the framework runs the task's own correctness check twice: the
solution must **pass** the task as written, and must then **fail** only the added
case. If both reproductions succeed, the finding becomes `QA-COUNTEREXAMPLE`
(blocking); otherwise it stays a `QA-REVIEW` warning with the reason the
reproduction failed. At most three counterexamples are verified per audit.

## Report format

Each workspace receives `qa_report.yaml` and a `.qa_complete` marker. The marker
holds the report's SHA-256 and status; a report without a matching marker, an
edited report, a symlink, or a status inconsistent with the findings is treated
as absent. Key fields:

```yaml
qa_report_version: 1
rubric_version: "2026-12-01.2"
task_id: triton/normalization/rms_norm/bf16_h8192
task_package_sha256: ...        # the exact task package audited
target_language: triton         # the candidate language used for the positive control
audit_request_id: ...
status: PASS                    # PASS | FAIL
blocking: 0
warnings: 2
checks: {QA-SPEC: PASS, QA-README: WARN, ...}   # PASS | WARN | FAIL per check
findings:
  - id: QA-BOUND-OVERRIDE
    severity: warning
    title: ...
    detail: ...
    evidence: {}
    fix: ...
evidence: {...}                 # raw control and action evidence
```

A report qualifies only the exact `task_package_sha256` and the current
`rubric_version`. Any change to the task package, or a new rubric, requires a new
audit.

## PASS rule

`status: PASS` requires zero blocking findings: every blocking finding must be
fixed and the task re-audited. Warnings never block. A `FAIL`, a timed-out or
partial audit, a stale report (different package hash or rubric), or a skipped
task does not satisfy the pre-PR gate in [CONTRIBUTING.md](https://github.com/AMD-AGI/AgentKernelArena/blob/main/CONTRIBUTING.md).

## Run summary

After the run, `qa_summary.json` is written next to the task workspaces:

```json
{"tasks": 12, "pass": 10, "fail": 1, "invalid_reports": ["<workspace>"],
 "blocking_by_check": {"QA-CONTROLS": 1},
 "warnings_by_check": {"QA-README": 3},
 "results": [{"task_id": "...", "status": "PASS", "blocking": 0, "warnings": 1,
              "workspace": "...", "blocking_findings": []}]}
```

The audit run succeeds only when every task has a valid report and passed.
Keep reports and summaries in their run directories or an external artifact
archive with the source, config and runtime identity. Do not copy them into
`tasks/` or commit them; describe the outcome in the PR. Follow the
[commit checklist](https://github.com/AMD-AGI/AgentKernelArena/blob/main/CONTRIBUTING.md#repository-cleanliness-before-committing)
before staging task changes.
