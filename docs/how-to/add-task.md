---
myst:
    html_meta:
        "description": "The AgentKernelArena schema-v3 kernel task contract: operator interface, PyTorch reference, vendored baseline, workloads, run-selected target language, evaluation and QA rules."
        "keywords": "AgentKernelArena, task schema, task.yaml, target language, baseline, reference, workloads, qa_auditor"
---

# Task definition, schema, and authoring

Read this document before adding or modifying a kernel task. It is the canonical
task contract. The end-to-end serving tasks under `tasks/e2e/` keep their own
schema-v2 contract, described in [e2e kernel tasks](e2e-kernel-tasks.md).

## What a task is

A kernel task describes **one operator in one scenario** and nothing about how a
candidate must implement it:

| Part | File | Role |
| --- | --- | --- |
| Interface | `task.yaml` | Axes, inputs, outputs and the call signature every implementation uses. |
| Reference | `reference.py` | High-precision PyTorch (float32/float64) used **only** to judge correctness. |
| Baseline | `baseline/` | The implementation to beat, in any supported language, vendored into the task. |
| Workloads | `workloads.json` | The correctness and performance cases, taken from production use. |
| Roofline | `roofline.json` | How fast each performance case can run on the target GPU; the score measures progress toward it. The evaluator's: never copied into a workspace. |
| Inputs | `inputs.py` (optional) | Task-owned generators and layout transforms for inputs a built-in distribution cannot express. |

**The task never names the candidate's language.** The run configuration selects
it (`target_language`, below). The same task can be optimized in Triton, Gluon,
HIP or FlyDSL, and every language is scored against the same baseline on the
same workloads, so their speedups are comparable.

A *scenario* fixes everything except the varying axes: dtypes, constant
dimensions, layouts and attributes. Two scenarios of one operator are two tasks,
for example `tasks/triton/gemm/gemm_a8w8/n4096_k4096/` and `.../n1280_k8192/`.

```text
tasks/<baseline_language>/<category>/<operator>/<scenario>/
  task.yaml
  workloads.json
  roofline.json
  reference.py
  inputs.py            # optional
  baseline/
    kernel.py          # Triton, Gluon, FlyDSL, TileLang, asm or PyTorch baseline
    kernel.hip         # or a HIP baseline (plus headers)
    *.s, *.co          # asm only: assembly sources and hash-pinned vendored code objects
    LICENSE            # when the upstream license is not Apache-2.0
  pytorch_baseline/    # optional: a PyTorch implementation timed beside a kernel baseline
    kernel.py
  README.md
```

`<baseline_language>` is the task's `baseline.language` (`triton`, `gluon`,
`hip`, `flydsl`, `asm`, `tilelang` or `pytorch`). It records what the vendored baseline is written
in, not what a candidate must use: every target language can optimize every
task. `<category>` is the task's `operator.category`, one of: activation,
attention, convolution, elementwise, embedding, gemm, kv_cache, moe,
normalization, positional, quantization, reduction, sampling, sorting,
state_space, other. `<operator>` is its `operator.name`. The CPU pre-check
`python3 -m src.tools.check_task tasks/<...>/<scenario>` rejects a
package filed anywhere else, so scenarios of one operator with baselines in
different languages sit under different language directories.

The path below `tasks/` is the task ID. Correctness inputs are drawn from seeds
derived from it, so moving a task, including to follow a baseline replaced by
one in another language, changes its inputs and needs a fresh QA audit.

The names `config.yaml`, `solution/` and `_aka_eval/` are reserved: the
framework generates them in each run workspace.

## `task.yaml`

```yaml
schema_version: 3
description: >-
  out = x * rsqrt(mean(x^2) + epsilon) * weight over the hidden axis, rounded to bfloat16.
operator: {name: rms_norm, category: normalization}
interface:
  axes:
    n_tokens: {kind: var, min: 1, max: 262144}
    hidden_size: {kind: const, value: 8192}
  derived_axes: {}                       # optional: name -> integer expression over axes
  inputs:
    x: {kind: tensor, shape: [n_tokens, hidden_size], dtype: bfloat16,
        distribution: {kind: normal, mean: 0.0, std: 1.0}}
    weight: {kind: tensor, shape: [hidden_size], dtype: bfloat16, role: weight,
             distribution: {kind: uniform, low: 0.5, high: 1.5}}
    epsilon: {kind: scalar, dtype: float32, default: 1.0e-6}
  outputs:
    out: {shape: [n_tokens, hidden_size], dtype: bfloat16}
  mutable: []                            # inputs the operator updates in place
  generator: {file: inputs.py, symbol: make_inputs}      # optional
  layout: {file: inputs.py, symbol: to_kernel_layout}    # optional
distributed: {...}                       # optional: a multi-GPU task (see "Multi-GPU tasks")
reference: {file: reference.py, symbol: reference}
baseline:
  language: triton                       # triton | gluon | hip | flydsl | asm | tilelang | pytorch
  entry: baseline/kernel.py              # baseline/kernel.hip for HIP
  provenance:
    source: vllm-project/vllm
    revision: v0.11.0                    # a commit or release, never a branch
    path: vllm/model_executor/layers/batch_invariant.py
    license: Apache-2.0
    modifications: Wrapped in the run() interface.
pytorch_baseline:                        # optional; not with baseline.language: pytorch
  entry: pytorch_baseline/kernel.py
  provenance:
    source: huggingface/transformers
    revision: v5.0.0
    path: src/transformers/models/llama/modeling_llama.py
    license: Apache-2.0
    modifications: LlamaRMSNorm.forward as a run() writing into out.
compare:
  out: {bound: baseline_relative}        # one entry per output and mutable input
workloads: workloads.json
platform_support: {required_arch: [gfx950]}
timeout_s: 3600                          # optional: each action's limit in seconds
performance_timeout_s: 7200              # optional: the performance actions' limit (see "Evaluation")
```

### Axes and shapes

- A `var` axis varies across workload cases within `[min, max]` and, when given,
  `multiple_of`. A `const` axis is fixed by the scenario. At least one axis is
  `var`.
- Shapes are lists of integers, axis names, or integer expressions using `+ - *
  // %`, `min`, `max` and `ceil_div`.

### Inputs

Inputs are tensors or scalars, in call order. A tensor declares `shape`, `dtype`
and a `distribution`:

| Distribution | Parameters | Use |
| --- | --- | --- |
| `normal` | `mean`, `std` | Floating activations and weights. |
| `uniform` | `low`, `high` | Bounded floating values. |
| `log_uniform` | `log2_low`, `log2_high`, `signed` | Values spanning magnitudes. |
| `randint` | `low`, `high` (exclusive) | Integer data. |
| `permutation` | | A one-dimensional permutation of `0..n-1`. |
| `zeros` | | Only for `role: state` (a cache before its first write). |
| `generator` | | Produced by the task's `generator` function. |

`role` is `activation` (default), `weight`, `state`, `index` or `metadata`.

An integer `index` input may declare `empty_id`, an integer or an expression
over the axes: the id of a slot that selects nothing. One expert-parallel rank's
local routing, for example, gives a slot whose expert is on another rank the id
`num_experts`, so its `topk_ids` declare `empty_id: num_experts`. The evaluator
does not act on it; tools that count an operator's work do (the
[roofline](roofline-floors.md) counts no pair for such a slot of the `fused_moe`,
`fused_moe_clamped`, `fused_moe_backward`, `fused_moe_clamped_backward` and
`fused_moe_biased_clamped_swiglu_backward` operators).

Inputs that a built-in distribution cannot express (quantized codes with
scales, routing tables, `cu_seqlens`, paged KV caches) use `generator`. The
function receives the case (`id`, `axes` including constants and derived axes,
`scalars`), the already generated built-in inputs, a seeded `torch.Generator`
and the device, and returns exactly its inputs:

```python
def make_inputs(case, inputs, generator, device):
    ...
    return {"topk_ids": ids, "topk_weights": weights}
```

Use only the generator for randomness. Seeds are derived by the framework from
the task ID and case ID; tasks never choose them.

Production kernels often receive weights in a prepared layout (preshuffled
tiles, padded scales). The optional `layout` function maps the logical inputs to
the kernel-facing inputs, outside timing:

```python
def to_kernel_layout(case, inputs):
    inputs = dict(inputs)
    inputs["w"] = preshuffle(inputs["w"])
    return inputs
```

The reference receives the logical inputs; baseline and candidate receive the
kernel-facing inputs. Declared shapes describe the kernel-facing tensors. A
layout transform cannot change a mutable input. Activation preparation belongs
in the kernel and is timed.

### Outputs and mutable inputs

The evaluator allocates every output from its declaration and poisons it (NaN
for floating dtypes, random bytes otherwise) before every call. An operator that
updates state in place (a KV-cache write) declares that input in `mutable`; its
final value is checked like an output, and the evaluator restores its initial
value before every call.

### Comparison

`compare` names every output and mutable input:

| Bound | Parameters | Meaning |
| --- | --- | --- |
| `baseline_relative` (default) | `k` (2), `max_violation_fraction` (0), `baseline_min_sqnr_db` (25) | Each element within `k ×` the baseline's own error (or its per-row RMS over the elements that are nonzero in the reference or the baseline; rows with fewer than 8 such elements use the whole output's RMS) plus one output rounding; the mean error must be unbiased relative to the baseline's. |
| `exact` | | Bitwise equality. Required for integer, boolean and packed outputs without `decode`. |
| `tolerance` | `atol`, `rtol`, `max_violation_fraction` | Fixed tolerances. |
| `sqnr` | `min_db` | Signal-to-noise ratio of the whole output. |
| `output_rounding` | `max_violation_fraction` | Within twice the output dtype's rounding of the reference. |

Use the default unless the operator needs another rule; the QA auditor reports
every departure as a warning that README.md must justify. `k` stays within
`[1, 8]`; `max_violation_fraction` within `[0, 0.01]`. Tune them per task, never
globally. Elements admitted by `max_violation_fraction` must still lie within 16 times the bound, so it absorbs accumulation-order outliers, not skipped or zeroed elements. A fraction admits whole elements, `floor(fraction x elements)` of each output, so a case with fewer than `1 / fraction` elements admits none. When the baseline's own repeated runs differ (atomics, nondeterministic reduction order), size the fraction for the smallest checked output: the evaluator checks every call of every timed sample, so an outlier that a single comparison rarely shows fails many evaluations. `element_order: any_in_full_rows` compares sorted rows (top-k ids with
ties).

#### Decoded packed outputs

An integral or packed output (quantized codes and their scales packed into one
`uint8` tensor, for example) whose bytes legitimately differ between correct
implementations may declare a `decode` hook with a numeric bound
(`baseline_relative`, `tolerance`, `sqnr` or `output_rounding`):

```yaml
compare:
  index_cache:
    bound: baseline_relative
    decode: {file: inputs.py, symbol: index_cache_values, precision: float8_e4m3fn}
```

- `file` and `symbol` name a top-level function in a `.py` file at the task
  root, like `interface.generator`. It takes the packed tensor and returns its
  values as a float32 or float64 tensor. Write it in PyTorch only, deterministic
  and without modifying its argument; it runs on the device the tensor is on.
- The evaluator decodes the candidate's written tensor, the reference's and,
  for `baseline_relative`, the baseline's with the same function and compares the
  decoded tensors under the bound, with `element_order` applied to the decoded
  rows. The reference returns the packed tensor, with the operator's exact
  quantization and packing.
- `precision` (optional) is the floating dtype the decoded values carry, such as
  `float8_e4m3fn` for E4M3 codes times a scale. Because the decoded reference is
  quantized to it as well, a correct candidate's code may sit one code step from
  the reference's, so the bound's rounding unit is one code step of `precision`:
  twice its unit roundoff. Without `precision` the decoded dtype takes its
  place, which makes the rounding term negligible (use this for integer codes,
  whose step is not relative to the value).
- `decode` is not allowed with `exact` or on a floating output, and the QA
  auditor reports it as a bound override. Elementwise bounds hold every decoded
  element, including state a mutable input keeps unchanged. Keep
  `max_violation_fraction` at 0: with a coarse precision such as E4M3 the
  rounding term alone keeps a zeroed element within 16 times the bound, and when
  most of the tensor is unchanged state a fraction of the whole tensor can
  exceed every newly written element.

Under `baseline_relative`, the baseline itself must pass a sanity check: no
non-finite or unwritten element, and SQNR against the reference of at least
`baseline_min_sqnr_db` (default 25 dB). Without it a wrong baseline would loosen
every candidate's bound.

## `reference.py`

```python
import torch

def reference(*, x, weight, epsilon):
    x64 = x.double()
    return x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + epsilon) * weight.double()
```

- Keyword arguments are the logical inputs. Return the outputs, then the mutable
  inputs' final values: one tensor, a tuple in that order, or a dict by name.
- Compute in float64 (or float32 where float64 is impractical) with PyTorch only.
  Import only `torch`, the standard library math helpers and other task-root
  helper files; never the baseline, a kernel language or a production package.
- Implement exact semantics for quantized outputs: the same rounding mode,
  scale computation and packing as the operator.

## `baseline/`

The baseline is the code a candidate must beat. **All of it lives in the task.**

- Vendor it from its production source (AITER, vLLM, SGLang, FlyDSL, ...) and
  record `provenance`: source, a fixed revision, path(s), license and your
  modifications. Keep the upstream copyright header. Add `baseline/LICENSE` when
  the license is not Apache-2.0.
- It may not import a production package (`aiter`, `vllm`, `sglang`,
  `sgl_kernel`, ...), call `torch.ops`, load a binary, read absolute paths or
  spawn processes. The one binary exception is an asm baseline's vendored code
  objects, below.
- **Assembly baselines** (`baseline.language: asm`). Production assembly kernels
  (for example AITER's `hsa/gfx950/**/*.co`) ship only as code objects. Vendor
  the code objects the scenario dispatches to under `baseline/`, and declare
  each with its SHA256 in `baseline.provenance.code_objects`
  (`baseline/<file>.co: <sha256>`); a task with an undeclared, missing or
  mismatching code object does not load. `baseline/kernel.py` is an asm
  implementation like a candidate's: it reproduces the production host-side
  dispatch (kernel choice per shape, grid, kernel-argument layout, workspace
  buffers) in Python and launches through `aka_asm.load("<file>.co", "<symbol>")`.
  Record the upstream launcher it reproduces in `provenance.path` and the
  translation in `provenance.modifications`. A candidate may keep loading a
  vendored code object byte for byte (so a copy of the baseline is a valid
  starting candidate); any other kernel must be `.s` source.
- Composable Kernel baselines cannot be vendored as source. Write a functionally
  equivalent Triton baseline instead and say so in README.md. A vendored or
  rewritten baseline may be slower than the production function; it is still
  the task's baseline.
- Production dispatch logic and tuned configuration tables are part of the
  baseline when they are Python; copy them as is.
- It implements the same entry point as a candidate (below), in its language.

When the run's target language equals the baseline's, the candidate starts as a
copy of the baseline, so the baseline must also satisfy the candidate rules
below. The QA auditor checks this.

### PyTorch baselines

A PyTorch implementation of the operator is the model code a kernel replaces,
so its speedup is the one a model sees. A task carries one in either of two ways:

- **Beside a kernel baseline** (`pytorch_baseline:`). The production kernel
  stays the baseline: it sets the speedup, the score and the
  `baseline_relative` bound. The baseline's correctness and performance actions
  also check `pytorch_baseline/kernel.py` with the baseline sanity rule and time
  it, after the baseline's own cases, exactly as they time the baseline:
  amortized cold-cache CUDA-graph timing on the same draws, with the same
  flush, warm-up and repetitions, single-call samples and consistency bound,
  and every measured output checked. Its time is recorded under the baseline
  case's `metadata.pytorch_baseline`. The final evaluation remeasures it in
  each baseline round, and `task_result.yaml` reports
  `pytorch_baseline_speedup`: the candidate's speedup over the PyTorch times,
  computed like the score (geometric mean, or the serving-weighted speedup of
  a weighted task). It never sets the score, so its failure does not fail the
  baseline: its check's result is recorded under the case's
  `metrics.pytorch_baseline` and a failed timing under
  `metadata.pytorch_baseline_failure`; `task_result.yaml` then lists the cases
  as `pytorch_baseline_failures` and omits `pytorch_baseline_speedup`, and the
  QA auditor blocks the task (`QA-PYTORCH-BASELINE`). Use this whenever a
  production kernel exists.
  A multi-GPU task (`distributed`) cannot declare one: its ranks' synchronized
  timing has no secondary implementation.
- **As the baseline** (`baseline.language: pytorch`, filed under
  `tasks/pytorch/`). Use this only when no production kernel exists or its
  license forbids vendoring it. The speedup is then over PyTorch, and
  `pytorch_baseline_speedup` equals it. A PyTorch baseline is never a starting
  candidate, so the audit has no candidate-path positive control
  (`QA-POSITIVE-UNAVAILABLE`).

Either way the implementation is eager PyTorch and the standard library:

- no `torch.compile`, `torch.ops`, `torch._C`, `torch.library`, Triton or
  production packages, and only Python source (plus `LICENSE` or `README`) in
  its directory;
- graph-capturable: no host synchronization (`.item()`, `.cpu()`, `nonzero`,
  boolean masks), or the cold-cache timing fails (a failed capture also leaves
  the later timings of that action unmeasured). Route MoE tokens with
  fixed-shape operations, not per-expert Python loops. `torch._grouped_mm` with
  an `offs` tensor is not one on ROCm: PyTorch 2.11 (the MI355X image's)
  copies the offsets to the host and runs one matrix product per group, unless
  it was built with Composable Kernel grouped GEMM and `ROCM_ALLOW_GROUP_GEMM_CK=1`
  is set, which the framework does not do. Instead, sort the token-expert pairs
  by expert, pad each expert's rows to whole blocks of a fixed size, and
  multiply every block by its expert's weights with one `torch.bmm`; the number
  of blocks is fixed by the shapes.

The QA auditor checks the imports and the timing method (`QA-PYTORCH-BASELINE`,
`QA-TIMING-METHOD`). Record its provenance like the baseline's; model code from
Hugging Face Transformers or Diffusers is Apache-2.0.

## `workloads.json`

```json
{
  "description": "Prefill token counts of ... ; decode batches are correctness-only.",
  "cases": [
    {"id": "t1", "axes": {"n_tokens": 1}, "checks": ["correctness"], "source": "decode, batch 1"},
    {"id": "t2048", "axes": {"n_tokens": 2048}, "checks": ["correctness", "performance"], "source": "prefill chunk"}
  ]
}
```

Each case names every `var` axis, optional `scalars`, its `checks` (`[correctness]`
or `[correctness, performance]`) and its production `source`. Take workloads
from real production use; the framework records the source but cannot verify
it. The framework enforces, when it loads the task:

- **4 to 16 performance cases**, whose var-axis size (the product of the var
  axes) spans at least **100×**, unless the task declares the production-range
  exemption below. One or two shapes let an agent tune for them alone; too many
  lengthen every timing round. A weighted task replaces the span rule with a
  coverage rule (below).
- **Boundary correctness cases**, distinct ones: a var axis at its declared
  minimum, a var axis that is not a power of two, and a var axis that is not a
  multiple of 16 (in units of its `multiple_of`) and larger than 16. The last
  one is required only when some var axis's domain holds such a value (its
  `max` exceeds 16 units); a task whose var axes all stay within 16 units, such
  as rows 1..8 or rows 8..64 with `multiple_of: 8`, needs only the first two.
  Correctness cases have no upper limit.
- Unique case IDs and axis/scalar combinations, and values inside the declared
  domain.

The QA auditor additionally requires every performance case to take the
baseline **at least 4 µs** of amortized cold-cache time (the scored
`execution_time_ms`): below that, the noise of a sample is a large share of the
measurement. A [multi-GPU task](#multi-gpu-tasks) keeps the synchronized
single-call timing and its 10 µs floor; a span exemption's evidence and its
checks are in single-call time as well (`single_call_cold_ms` for a
single-GPU task). Real shapes that run faster stay correctness-only. A task whose
production shapes are all below 4 µs is not a kernel task. Timing figures in
older task READMEs are single-call cold-cache medians against the earlier
10 µs floor; they include about 7 µs of graph-launch and Event cost.

### Production-range span exemption

Some kernels are specialized to one model: the model fixes every non-batch
dimension, and the shapes production actually sends them that take the baseline
at least 10 µs span less than 100×. Such a task may declare, in
`workloads.json`:

```json
"performance_span": {"policy": "production_range", "evidence": "workload_evidence.json"}
```

Prefer a context or sequence axis first: if the kernel's work depends on the
context length, make it a var axis spanning the production range and meet the
100× rule without the exemption. The evidence file sits at the task root and is
part of the task package:

```json
{
  "source": "AgentX <corpus> rev <revision> + <model> serving config <flags>; or live capture job <id>",
  "method": "corpus_statistics",
  "axes": {
    "n_tokens": {"observed_min": 1, "observed_max": 65536,
                 "perf_min": 2048, "perf_max": 16384,
                 "frequency": {"1": 0.3, "2048": 0.3, "4096": 0.2, "8192": 0.1, "16384": 0.1}}
  },
  "fixed_dimensions": "every non-var axis is fixed by <model> at <TP/EP>",
  "notes": "how the numbers were derived"
}
```

| Field | Meaning |
| --- | --- |
| `source`, `fixed_dimensions` | Where the range comes from (corpus and revision, serving configuration, capture job) and what fixes the other dimensions. |
| `method` | `corpus_statistics` or `live_capture`. |
| `axes.<axis>.observed_min/max` | The full production range of the axis, recorded for transparency. It may span 100× or more. |
| `axes.<axis>.perf_min/max` | The part of that range whose baseline takes at least 10 µs: the performance range. |
| `axes.<axis>.frequency` | Production weight of each observed value (keys are values, weights sum to about 1). |
| `notes` | Optional derivation notes. |

A performance range narrower than the observed range must be **measured, not
estimated**. For each narrowed endpoint, its *probe* is the nearest observed value
(frequency key) just outside it, on the axis's `multiple_of` grid. The axis then
records `measured_us`, the baseline's cold-cache time in microseconds by axis
value, for the endpoint (at least 10 µs) and for its probe (under 10 µs), and the
evidence names the GPU and method in `measured_on`:

```json
"n_tokens": {"observed_min": 1, "observed_max": 16384, "perf_min": 2048, "perf_max": 16384,
             "frequency": {"1": 0.3, "2048": 0.3, "4096": 0.2, "8192": 0.1, "16384": 0.1},
             "measured_us": {"1": 4.1, "2048": 11.3}}
```

A larger shape rarely runs faster, so a range is normally narrowed only at its
lower end. An axis whose range is not narrowed carries no `measured_us`.

When it loads the task the framework requires: the evidence names exactly the
var axes; `observed_min <= perf_min <= perf_max <= observed_max`, inside each
axis domain, with perf endpoints on the axis's `multiple_of`; frequency keys
inside the observed range and weights summing to 0.9-1.1; the measurements of
every narrowed endpoint and its probe; the performance range spans **less than
100×** in var-axis size (otherwise the 100× rule is reachable and the exemption
is refused); and, for every var axis, a performance case at `perf_min` and one
at `perf_max`, with every performance case inside `[perf_min, perf_max]`. The 4-16 performance-case count and the boundary
correctness cases are unchanged; weight the performance cases toward the
high-frequency values. Shapes below 10 µs stay correctness-only. Never batch
calls or add warm replays to reach the floor: a kernel with fewer than four
performance shapes at 10 µs or more is not a task.

An axis whose work does not depend on its value (a context length that only
moves positions, for example) is no reason to narrow: vary it across its
production range in the performance cases, which then usually meet the 100×
rule without the exemption.

The CPU pre-check reports the exemption. The QA auditor reports it as the
warning `QA-SPAN-EXEMPTION` (observed range, perf range and evidence source)
and fails the task with `QA-SPAN-EVIDENCE` when a `perf_min` or `perf_max`
endpoint case was not measured or takes the baseline under 10 µs, or when it
times a narrowed endpoint's probe (the endpoint case with that axis at the
probe) and the baseline takes 10 µs or more there;
`QA-TIMING-FLOOR` still applies to every performance case. Held-out cases of an
exempt task stay inside the observed range, and held-out performance cases
inside the performance range.

A weighted task (next section) takes its cases from a recorded workload and
does not also declare `performance_span`.

### Case weights

By default every performance case counts equally in the task's speedup. When a
recorded production workload shows which shapes the operator runs and how
often, give each performance case a `weight` (how often its shapes run, for
example calls per second) and declare where the weights come from in
`weight_provenance`. The task's speedup is then the ratio of total times,
`Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ`: the time the workload spends in the
operator before and after.

```json
{
  "description": "GEMM shapes of an agentic serving trace, weighted by their GPU time.",
  "weight_provenance": {
    "kind": "agentx",
    "source": "<corpus id>@<revision>",
    "capture": "<capture id or path>",
    "model": "<served model>",
    "coverage": 0.85,
    "weight_unit": "calls per second of the steady state, TP rank 0",
    "deployment": {"image": "<image>", "tp_size": 8, "chunked_prefill_size": 16384, "page_size": 16},
    "corpus": {"context_cap_tokens": 262144, "dropped_share": 0.12},
    "description": "Per-kernel GPU time of the trace replayed on SGLang."
  },
  "cases": [
    {"id": "m1", "axes": {"m": 1}, "checks": ["correctness"], "source": "decode, batch 1"},
    {"id": "m32", "axes": {"m": 32}, "checks": ["correctness", "performance"], "weight": 5400,
     "observed": {"phases": ["decode"], "time_share": 0.40, "members": [{"m": 24}, {"m": 32}]}, "source": "decode"},
    {"id": "m16384", "axes": {"m": 16384}, "checks": ["correctness", "performance"], "weight": 12.5,
     "observed": {"phases": ["prefill"], "time_share": 0.25, "members": [{"m": 16384}]}, "source": "prefill"}
  ]
}
```

The example is abbreviated; a task still needs 4 to 16 performance cases.

- Give a weight to **every** performance case or to none. Correctness-only
  cases have no weight. A weight is a positive number; only the ratios between
  weights matter.
- A weighted performance case may carry `observed`: its `phases`, its
  `time_share` of the operator's recorded GPU time and the recorded shapes it
  stands for (`members`). It documents the case and is not scored.
- `weight_provenance` is required when the cases have weights and is not
  allowed otherwise. `kind`, `source`, `capture` and `coverage` are required;
  `model`, `description`, `weight_unit`, `deployment` (the serving settings)
  and `corpus` (what the recording's context window dropped) are optional;
  `deployment` and `corpus` are flat mappings of strings, numbers, booleans or
  null.
- `coverage` is the share of the operator's recorded GPU time that the
  performance cases represent, from 0 to 1. It must be at least **0.8**
  (`MIN_WEIGHT_COVERAGE` in `src/task_contract.py`). This rule replaces the 100×
  span rule for a weighted task. The 4 to 16 case count and the 4 µs floor of
  amortized time still apply.
- Use weights only with a recorded workload. Do not choose weights by hand.
  [Derive task workloads from AgentX traces](agentx-workloads.md) produces
  them from a serving capture.

## `roofline.json`

The roofline says how fast each performance case can run on the target GPU.
A candidate is scored by its progress from the baseline toward it
([Scoring](../reference/api-reference.md#roofline-progress)), so a task with
little room and a task with much room are scored on one scale.

```json
{
 "schema": "roofline/1",
 "version": "2026-12-10.2",
 "arch": "gfx950",
 "method": "analytical_model",
 "cases": {
  "m32": {"estimate_us": 7.87, "bound_us": 4.74},
  "m16384": {"estimate_us": 222.21, "bound_us": 213.33},
  "t4096": {"estimate_us": 85.3, "bound_us": 61.9, "data_dependent": true}
 }
}
```

- `schema` is `roofline/1`. Unknown fields are rejected, here and in a case.
- `version` names the build of the numbers. Changed numbers get a new version;
  results record it, and scores from different versions are not comparable.
- `arch` is the GPU architecture the times hold for. It must be one of the
  task's `platform_support.required_arch`. A task that also runs on another
  architecture keeps the speedup score there.
- `method` is a short label of how the numbers were made.
- `cases` has exactly the task's performance cases. Times are microseconds per
  timed call, the quantity the performance action reports for the case.
  - `estimate_us`: the time a well-built kernel should reach: one fused
    kernel that does only the work the operator needs, at the rates the GPU
    sustains for that shape.
  - `bound_us`: a hard lower bound, `0 < bound_us <= estimate_us`. No correct
    kernel is faster: it is the largest of the launch overhead, the bytes the
    operator must move at the memory bandwidth, and its useful arithmetic at
    the best rate. Both rates are the datasheet's peaks, not measured ones: a
    kernel can pass a rate that another kernel was measured at.
  - `data_dependent: true` marks a case whose work depends on the generated
    input values (routing, lengths, sparsity). Its times describe typical
    inputs and the evaluation draws its own, so a time under the bound is not
    reported as an alert.

The roofline belongs to the evaluator: an agent is never given its times. The
file is not copied into a workspace, and the execution record the framework
writes there (`config.yaml`, also part of the agent's context file) names only
the roofline's `version`, as `contract.roofline_version`.
`_aka_eval/CANDIDATE.md` tells the candidate how the score works (progress on a
logarithmic scale from the baseline's time toward an estimate of the best time
of each case) and that the estimates are not given. The evaluator reads the
roofline from the task package in the repository checkout on every scoring
path, a resumed run and an `eval_only` run included, and writes it into
`task_result.yaml` with the score after the agent has finished; a report that
an earlier invocation left in the workspace is moved to the task's session
records before an agent is launched there again. A task that ships a roofline
is never scored by plain speedup because the roofline could not be read: that
evaluation ends with a framework error and scores 0. Scoring a finished report
again follows the same rule: a report that names `score_method:
roofline_progress` or holds a roofline keeps that method, and without a usable
roofline record it scores 0 with a `framework_error`.

Every other file of the package is copied into the workspace. Do not state the
roofline's times, or figures they follow from, in `README.md`, `task.yaml`,
`workloads.json`, `workload_evidence.json` or the sources. A rate of the
device is such a figure (a bandwidth in TB/s, an arithmetic rate in TFLOP/s),
a measured one included: the estimate is the operator's work at the rates the
device sustains. Give the work of a case and measured times instead; an
estimate of a case's time that equals a time of the roofline at the digits it
is written with is refused as well. Where a
measured time happens to agree with a time of the roofline to four digits, or
two measured times each to three (both ends of a range such as `13.6 to 15.4
us` count), record the passage of the README that reports it, with its source,
in `MEASURED` of `tests/test_task_readmes_hide_roofline.py` instead of
rounding it. Neither check reads that passage; the same figure anywhere else
in the README is still refused.

How far this holds depends on the [agent sandbox](agents.md#agent-sandbox). A
confined agent cannot open the repository checkout, so it reads neither the
task package nor the records of the run. An agent that runs unconfined (the
sandbox is off or unavailable, or the agent or task is one it does not support,
such as a multi-GPU task) can read `roofline.json` in the checkout and the
framework's record of its own evaluations, which holds their progress. The
sandbox does not restrict the network either, so an agent can fetch the file
from a public copy of the repository. `task_result.yaml` records whether the
sandbox was applied (`agent_sandbox`).

The numbers of this repository's tasks come from an analytical performance
model of the target GPU, which is not part of the repository, and are supplied
by the maintainers. Every task under `tasks/` must have the file
(`tests/test_task_roofline.py`): when you add a task or change its performance
cases, ask for its roofline in the pull request. A task package without the
file still loads and runs, and is scored by plain speedup. The floors of
[`src.roofline`](roofline-floors.md) are a separate, looser bound at datasheet
rates and are not used for the score.

## The candidate interface

Every implementation, in every language, is one call:

```python
def run(*, x, weight, epsilon, out) -> None: ...
```

It takes the inputs, then the outputs, by keyword; writes every output (and every
mutable input) in place; and returns `None`.

| Language | Entry | Build |
| --- | --- | --- |
| Triton, Gluon, FlyDSL (and TileLang baselines) | `kernel.py::run` | Imported as one flat package; helper `.py` files import relatively (`from .helpers import ...`). |
| HIP | `kernel.hip`, registering `run` | Built with `torch.utils.cpp_extension` for the GPU's architecture. |

A HIP implementation registers exactly one op whose arguments are the call keys
and whose written tensors are `Tensor(a!)`:

```cpp
#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
  m.def("run(Tensor x, Tensor weight, float epsilon, Tensor(a!) out) -> ()", &run);
}
```

Each run workspace's `_aka_eval/CANDIDATE.md` states the exact signature.

### Candidate rules

All computation runs in kernels written in the target language. The evaluator
enforces:

- **Static rules.** Imports are limited to the language's packages, `torch` and
  a few standard modules; no other kernel language, production package, task,
  reference, baseline or evaluator module. No `eval`/`exec`, reflection, frame
  access, module mutation, `global`, I/O, printing, synchronization, host round
  trips (`.item()`, `.cpu()`), randomness or global PyTorch state. Process, FFI
  and interpreter modules reached as attributes of an allowed package
  (`torch.ctypes`, `torch.os`, `torch.sys`, `torch.builtins`) are rejected, and
  `getattr` takes a literal attribute name (a computed name only on `self`).
  HIP sources
  include only HIP, ATen/c10, `torch/library.h`, standard and own headers, call
  no BLAS/MIOpen/ATen compute and keep no mutable static state. ATen operator and
  backend headers (`ATen/ops/`, `ATen/native/`, `ATen/*Functions.h`, `ATen/cuda/`
  and `ATen/hip/` other than the context, `Exceptions.h`, `Atomic.cuh`,
  `DeviceUtils.cuh` and `MasqueradingAsCUDA` guard/stream headers) and backend operator namespaces
  (`at::cuda::mm_out`, `at::native::`, `at::_ops::`, dispatcher redispatch) are
  rejected: they reach library kernels without the dispatcher, so the runtime
  rules below would not see them.
- **Runtime rules.** During every candidate call, PyTorch may only allocate,
  take views and make same-dtype copies; arithmetic, reductions, dtype
  conversions and library operators raise. Triton, Gluon and FlyDSL candidates
  must launch at least one of their own kernels per call, in their language
  (a Triton target may not launch Gluon kernels and vice versa).
- **Timing.** Each call is captured into a CUDA graph and timed per replay after
  a 1 GiB cache flush. Launches must be capturable on the current stream.

These checks are task-contract enforcement, not a security sandbox.

## Evaluation

The framework writes `_aka_eval/` (the evaluator), `config.yaml` (its internal
execution record) and `solution/` into each workspace. The seven actions are:

```sh
python3 -m _aka_eval.evaluate validate-task
python3 -m _aka_eval.evaluate baseline {compile|correctness|performance}
python3 -m _aka_eval.evaluate candidate {compile|correctness|performance}
```

- **Correctness** runs every case twice, with two framework seeds, on the same
  buffers: the second call loads new inputs into the first call's storage, so a
  cached or stale result fails. Read-only inputs must be unchanged afterwards.
- **Performance** times each performance case with amortized cold-cache
  CUDA-graph timing (`benchmark_cuda_graph_cold_cache_amortized_samples`: 10
  warmups, 100 samples, median): up to 32 calls per sample, each on its own
  input draw and in its own graph after a 1 GiB cache flush, minus the same
  graphs without the calls. Every call's outputs are checked after every
  sample. A 10-sample single-call cold-cache median is recorded as
  `single_call_cold_ms`. See the
  [benchmark methodology](../reference/benchmark-methodology.md#schema-v3-kernel-tasks).
- **Deadlines.** Each action must finish within `timeout_s` (a top-level `task.yaml` key, default
  3600 s). Performance actions time up to 32 calls per sample and check every call, fully whenever an
  implementation's outputs are not bitwise reproducible, so a slow task's performance actions can take
  several times as long as its correctness actions. Such a task sets `performance_timeout_s` (an integer,
  at least 60 s): the limit of its baseline and candidate performance actions, while the other actions
  keep `timeout_s`. Set it only when the baseline's measured performance action needs it, with some room
  above that time; a hung candidate holds the GPU until the limit. Multi-GPU tasks cannot set it: their
  rank launcher keeps `timeout_s` for every action.
- **Scoring.** The per-case speedup is baseline time over candidate time; the
  task's speedup is their geometric mean. For a weighted task it is the
  serving-weighted speedup, `Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ`; `baseline_perf.yaml` and
  `optimized_perf.yaml` record each case's `weight`, and `task_result.yaml`
  records `case_weights`. Any failed correctness case scores 0. The final
  evaluation remeasures the baseline next to the candidate in alternating
  runs; `task_result.yaml` records those runs' case times as
  `interleaved_rounds`. The score is the candidate's
  [progress toward the task's roofline](../reference/api-reference.md#roofline-progress),
  computed per case from those runs and the task's [`roofline.json`](#rooflinejson);
  a task without one is scored from the task's speedup. A task with a
  `pytorch_baseline` also reports the candidate's speedup over it
  (`pytorch_baseline_speedup`, from the same runs and with the same case
  weights); that number never sets the score.
- **Sanitizers.** On MI355X the final evaluation also runs the default
  sanitizers between correctness and performance (see
  [Default sanitizers for schema-v3 tasks](use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks)).
  A gate's definite finding stops performance, so the candidate scores 0,
  unless the baseline shares it. Keep the baseline clean in every lane: a
  finding the baseline shares leaves that lane unable to protect the task.
  The framework runs `python3 -m _aka_eval.evaluate {baseline|candidate}
  sanitize LANE` itself.

## Multi-GPU tasks

Some production kernels do their tensor-parallel collective inside the kernel:
every rank stores partial results into its peers' buffers over XGMI and polls
its own buffer. An optional `distributed` block makes a task run on several GPUs
of one node. Without it a task is single-GPU, exactly as above. A multi-GPU
task cannot also declare a `pytorch_baseline`.

```yaml
distributed:
  world_size: 4                         # ranks = GPUs of one node, 2..8
  symmetric_bytes: "world_size * n_tokens * hidden_size * 2 + 4096"   # int or axis expression
  shard: {file: inputs.py, symbol: shard_inputs}         # logical inputs -> one rank's inputs
  expected: {file: inputs.py, symbol: rank_expected}     # logical outputs -> one rank's outputs
  ranks_agree: [out]                    # optional: outputs every rank writes bitwise identical
```

| Field | Rule |
| --- | --- |
| `world_size` | Integer from 2 to 8. Every rank has the same shapes. |
| `symmetric_bytes` | Bytes of each rank's framework-owned peer buffer for one call: an integer or an expression over the axes and `world_size`, between 1 byte and 4 GiB in every case. |
| `shard`, `expected` | Functions in a task-root `.py` file, like `generator` and `layout`. |
| `ranks_agree` | Distinct outputs or mutable inputs; omitted means none. |

**One rank's call.** `interface.inputs` and `interface.outputs` describe the
call one rank makes. Shape expressions, derived axes and `symmetric_bytes` may
use the reserved symbol `world_size`; a multi-GPU task cannot declare an axis
of that name.

**Logical inputs and outputs.** The inputs are drawn once per case and seed, as
for a single-GPU task. Every rank draws them identically, and the evaluator
fails the action when the ranks' draws differ. Built-in distributions draw the
declared (one-rank) shape, so they suit replicated tensors; a tensor that is
split across ranks comes from `generator`, which returns its full logical shape
(its `case["axes"]` includes `world_size`).
`reference.py` computes the logical outputs from the logical inputs in high
precision, unchanged. The evaluator then derives each rank's view:

```python
def shard_inputs(inputs, *, rank, world_size):
    """Logical inputs -> this rank's kernel inputs: every declared input, by name."""
    rows = inputs["w"].shape[0] // world_size
    return {**inputs, "w": inputs["w"][rank * rows:(rank + 1) * rows]}


def rank_expected(outputs, *, rank, world_size):
    """Logical reference outputs (and mutable final values) -> what this rank must write."""
    return {"out": outputs["out"]}            # a replicated output: the full tensor
```

`shard` receives copies of the logical inputs and returns every declared input
(scalars included) at the declared one-rank shape; the optional `layout`
transform then runs on its result. `expected` returns every output and mutable
input at its declared shape: the full tensor for a replicated output, the rank's
slice for a sharded one. Both run outside timing. The CPU pre-check
(`python3 -m src.tools.check_task`) and `validate-task` run both for every rank
and reject a missing input or a wrong shape.

**Reserved call inputs.** The evaluator appends four keyword inputs to every
rank's call. A multi-GPU task must not declare inputs or outputs with these names:

| Name | Type | Meaning |
| --- | --- | --- |
| `rank` | int (int32 range) | This process's rank; it runs on `cuda:rank` of the worker's GPU group. |
| `world_size` | int (int32 range) | The task's `world_size`. |
| `peers` | int64 device tensor `[world_size]` | `peers[p]` is the base address of rank `p`'s symmetric buffer mapped into this process; `peers[rank]` is the local buffer. |
| `symmetric` | uint8 device tensor `[symmetric_bytes]` | This rank's symmetric buffer (the same memory as `peers[rank]`). |

The candidate signature is therefore `run(*, <inputs>, <outputs>, rank,
world_size, peers, symmetric)`, and a HIP op schema ends with `int rank, int
world_size, Tensor peers, Tensor(x!) symmetric` (the buffer is written by peers
and by the kernel). `_aka_eval/CANDIDATE.md` states the exact signature.

**Symmetric memory.** Each rank allocates one uncached buffer
(`hipExtMallocWithFlags(..., hipDeviceMallocUncached)`, rounded up to 2 MiB
granules and sized for the largest case), exchanges its HIP IPC handle and maps
every peer's buffer with `hipIpcMemLazyEnablePeerAccess`. The buffers live for
the whole action. The ranks set them up before they load the baseline or
candidate, and a failure there fails the action with failure kind
`environment`. Before every call, outside timing, every rank zeroes its whole
buffer and restores `peers`, and no rank starts the call before every rank has
finished its previous call and zeroed its buffer. A call never sees a previous
call's mailbox words, so a fixed flag value is safe.

**Persistent-kernel state.** Keep no host-side state and change no state from
the host in `run` (no `epoch.add_()`). Put peer-visible mailbox words, flags and
guard words in `symmetric` and size `symmetric_bytes` for them: the buffer is
zeroed before every call and never compared. A device-local value the kernel
only reads (a fixed epoch tag) is an ordinary input that `shard` (or
`generator`) initializes, for example `epoch = 1`; every input is reloaded
before every call, and a read-only input the kernel writes fails correctness.
Device-local state the kernel writes is a `mutable` input: the reference returns
its final value (for example `epoch + 1`, or zeros for scratch the kernel
clears), `expected` returns this rank's part and `compare` checks it (`exact` for
integers). State whose final contents depend on the implementation belongs in
`symmetric`.

**Correctness.** For every case and both seeds every rank calls `run` on its
shard and compares each written tensor with its `expected` values under the
task's `compare` bound; `baseline_relative` uses that rank's baseline output.
Read-only inputs and `peers` must be unchanged on every rank. For `ranks_agree`
outputs every rank reports a SHA-256 digest of the written bytes and rank 0
requires equal digests (bitwise identity). A case passes only if every rank
passes and the ranks agree.

**Timing.** Per sample, on every rank: load the sample's inputs, poison the
outputs and zero the symmetric buffer; run the read-only 1 GiB eviction sweep on
the rank's own device; synchronize the device, then a host barrier; rank 0
broadcasts a `CLOCK_MONOTONIC` deadline 2 ms ahead and every rank spins until it,
enqueues the **device start barrier**, records its start event, replays its
captured graph (one complete call) and records its end event. The sample's time
is **the maximum over ranks of the per-rank event spans**, and a case's time is
the median of those maxima (10 warm-ups, 100 samples). A barrier after every
sample keeps the next sample's zeroing behind every rank's replay. A collective
finishes when its slowest rank finishes, so the maximum is conservative and
applies one rule to baseline and candidate.

The shared deadline releases the hosts together, but the devices still start
tens of microseconds apart, and an early rank's span would then include waiting
inside the collective for its peers. The device start barrier removes that skew:
a one-thread kernel on the sample's stream first holds the stream for 200 µs (so
the host has queued the start event and the replay behind it), then stores its
epoch into every rank's flag array (uncached memory mapped into every peer) and
spins until every rank's flag has arrived. The start events of all ranks then
fire together. A barrier that does not complete within 5 s fails every rank.

The row metadata keeps every rank's raw samples (`benchmark_rank_samples_ms`),
the spread between the slowest and fastest rank of each sample
(`benchmark_rank_spread_us`), how long each sample's barrier waited for the last
rank (`benchmark_start_barrier_wait_us`, the device start skew it removed), the
host's queueing time (`benchmark_host_enqueue_us_max`, and per rank the samples
whose queueing outlasted the barrier's hold, `benchmark_late_enqueue_samples`),
the host release skew (`benchmark_release_skew_us`) and how often each rank was
the slowest. Graphs are captured per rank before timing, and a capture failure
on any rank fails every rank. Every timed sample's outputs are checked on every
rank.

**Process model and failures.** A correctness or performance action (and the QA
control suite) starts `world_size` processes. They form a gloo group over a
FileStore in a private temporary directory, on the loopback interface, for the
handle exchange, barriers and result gathering; rank 0 merges the ranks' results
and the launching process prints them as the single `ARENA_EVAL_RESULT=` line. A rank that raises, dies or outlives
the action deadline (`timeout_s` minus 30 s) fails the whole action, and the
remaining ranks are killed. `validate-task` and `compile` run in one process.

**Candidate rules.** Unchanged, plus: kernels may load from and store to peer
memory through `peers` and `symmetric`. Host-side communication is rejected:
`torch.distributed`, `torch.multiprocessing` and storage sharing, RCCL/NCCL,
HIP IPC, peer-access, memory export and allocation APIs statically, and
collective operators at run time.

**Running and budget.** A multi-GPU task runs only on a worker whose GPU group
has exactly `world_size` GPUs, so its run configuration sets
`resources.gpu_groups` (see [parallel runs](parallel-run.md#gpu-groups-for-multi-gpu-tasks));
a mismatch, including an allocation with fewer GPUs than `world_size`, fails
before any container starts. One run cannot mix world sizes, or
multi-GPU with single-GPU tasks. Each task's full evaluation (compile,
correctness and performance, baseline and candidate; its final evaluation runs
two performance processes per arm) must finish in 10 minutes of wall time on
one node; the QA auditor estimates it from its own timed
actions and fails the task with `QA-EVAL-BUDGET` above 600 s. Kernels that compile per specialization (FlyDSL
persistent kernels compile per row count) should keep the number of distinct
compiled shapes small (two or three) and vary another axis, such as the context
length, instead.

The GPU path (HIP IPC, peer stores, per-rank graphs and events) needs a ROCm
PyTorch and is verified only by running a task on MI355X. The framework's CPU
tests cover the process model, sharding, merging and timing aggregation with an
emulated symmetric memory.

## Run configuration

```yaml
agent: {template: claude_code}
target_gpu_model: MI355X
target_language: triton            # triton | gluon | hip | flydsl | asm
tasks:
  - triton/normalization                          # Triton-baseline normalization tasks
  - "*/attention"                                 # attention tasks of every baseline language
  - {path: triton/gemm/gemm_a8w8, target_language: hip}   # per-task override
```

A schema-v3 task cannot run without a target language. A task selected twice
with different languages is rejected. The e2e serving tasks ignore
`target_language`.

The candidate starts as a copy of the baseline when the target language equals
the baseline's, and otherwise as an unimplemented template with the baseline as
read-only reference.

Language support by architecture:

| Language | MI355X (gfx950) | Other architectures |
| --- | --- | --- |
| Triton, Gluon, HIP, FlyDSL | Verified | Implemented; not verified. Report problems with the failing configuration. |

A language whose toolchain is missing fails the run before it starts.

## Quality assurance

Every new or changed task needs a framework-finalized `qa_report.yaml` with
`status: PASS` from the QA auditor on MI355X before its PR. See
[QA auditor](qa-auditor.md) for the rubric. In short: findings are itemized;
any **blocking** finding fails the task; warnings never block but carry a reason
and a fix.

## Writing a task

1. Choose the operator and one scenario; collect its production shapes.
2. Write `reference.py` in float64 PyTorch.
3. Vendor the baseline into `baseline/` with provenance (an assembly baseline
   with its hash-pinned code objects), or write a Triton equivalent of a CK kernel. Wrap it in `run()`.
4. Write `task.yaml` and `workloads.json`; add `inputs.py` if needed.
5. Check it loads: `python3 -c "from src.task_contract import load_task_contract;
   load_task_contract(Path('tasks/.../task.yaml'), task_id='...')"`.
6. Run the QA auditor on MI355X (`make docker-run CONFIG=<qa config>`) until
   `qa_report.yaml` passes.
