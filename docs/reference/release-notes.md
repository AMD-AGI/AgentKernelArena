---
myst:
    html_meta:
        "description": "Release notes for AgentKernelArena, including current A/B experimentation, the RL environment, GPU task environments, and known limitations."
        "keywords": "AgentKernelArena, release notes, A/B testing, agent RL, ROCm, GPU kernel, HIP, Triton, agents"
---

# AgentKernelArena release notes

This topic summarizes the features available in each AgentKernelArena release. For the hardware and software versions validated for a release, see the [Compatibility matrix](compatibility-matrix.md).

## Unreleased

### Schema-v3 kernel tasks, run-selected language and the QA auditor

- Kernel tasks are schema v3: one operator in one scenario at
  `tasks/<baseline_language>/<category>/<operator>/<scenario>/`, with an
  interface (`task.yaml`), a float64 PyTorch reference, a vendored baseline with
  provenance, and workloads taken from production use. The first directory is
  the baseline's language; `"*/<category>"` selects a category across them. A
  task names no implementation language. The run's `target_language` (`triton`, `gluon`, `hip` or `flydsl`, with per-task
  `{path, target_language}` overrides) selects it. See
  [Task definition, schema, and authoring](../how-to/add-task.md).
- The suite has 400 kernel tasks covering 256 operators in 16 categories, with
  production baselines vendored from vLLM, SGLang, sgl-amd-mono, AITER and FlyDSL
  (278 Triton, 76 FlyDSL, 38 HIP, 7 Gluon and one TileLang). Every task has a
  framework-finalized QA `PASS` on MI355X for its exact package.
- 21 tasks vendor the sgl-amd-mono SGLang plugin's persistent FlyDSL
  monokernels (DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5.3, GLM-5.3-Flash, Kimi-K3, Kimi-K3.1,
  MiniMax-M3, MiniMax-M3.1-Flash, Muse Spark, Qwen3.8-Flash-Next), with
  workloads derived from the AgentX agentic-coding traces. The first,
  `flydsl/other/qwen38_flash_next_layers`, is one launch of the Qwen3.8-Flash-Next
  kernel: four whole decoder layers (three Gated DeltaNet, one QSA sparse
  attention, each with a 512-expert MXFP4 MoE) of a speculative-verify step in
  one persistent kernel, with the pools it writes compared as outputs. 14 of the
  others are multi-GPU tasks: a `distributed` block in `task.yaml` runs one kernel call
  per rank on 4 or 8 GPUs with framework-owned symmetric peer memory, checks
  every rank against its part of the reference and times the slowest rank of
  each cold-cache sample. A device barrier right before every start event
  starts the ranks together on their GPUs, so a rank's time does not include
  waiting for a peer that started late. See
  [Multi-GPU tasks](../how-to/add-task.md#multi-gpu-tasks).
- A model-specialized task whose production range spans less than 100× may use
  that range with recorded evidence
  (`performance_span: {policy: production_range}`); the QA auditor reports it.
  A range narrowed to the shapes that take the baseline at least 10 µs must be
  measured, and the QA auditor times the nearest production shape outside it.
- The QA rubric is `2026-12-01.1` (the span-probe check), so earlier QA
  reports are stale.
- 53 tasks from production kernels add 28 operators and the first Gluon
  baselines. They cover convolution (conv2d, conv3d), attention backward,
  HSTU, sliding-window and sparse MLA attention, fused GEMM epilogues
  (gated, split-and-concatenate, multiply-add, quantize), batched and grouped
  GEMM, MLA and paged-attention decode, KV-cache fusions, and gated-delta-net
  state-space kernels.
- All four languages are verified on MI355X (`gfx950`); other architectures are
  implemented but unverified.
- Correctness compares every output with the float64 reference. The default
  `baseline_relative` bound allows twice the baseline's own error (or its
  per-row RMS over the row's nonzero elements) plus one output rounding.
  `max_violation_fraction` never admits an element more than 16× over the
  bound. Integer and packed outputs compare exactly, unless the task declares a
  `decode` hook that maps them to values for a numeric bound.
- Single-GPU kernel tasks are timed with amortized cold-cache CUDA-graph timing
  (`cuda_graph_cold_cache_amortized`): up to 32 calls per sample, each in its
  own graph after a 1 GiB cache flush, minus the same graphs without the calls,
  with every call's outputs checked. The case's input draws are reassigned to
  the calls by a secret random permutation before every sample, and a per-call
  time far below the single-call time on the same draws fails the case. A case
  whose four calls would hold more than 48 GiB uses fewer calls, down to two. It replaces one
  call per replay (`cuda_graph_cold_cache`), which charged about 7 us of Event
  and graph-launch cost to every call on MI355X; a 10-sample median of that is
  still recorded as `single_call_cold_ms`. The amortized time also includes the
  write-back of a call's outputs that are still in the caches when the kernel
  returns, which the single-call time left out, so cases that write much change
  by more than the fixed cost. Short cases score lower than before,
  `QA-TIMING-FLOOR` is 4 us of amortized time (was 10 us single-call), a new
  `QA-TIMING-CONTROL` check requires the output checks to reject a call that did
  not run, and results of the two methods are not compared. The final
  evaluation runs four processes per arm and reports each case's spread and a
  paired 95% speedup interval. Multi-GPU tasks keep the synchronized single-call
  timing, its 10 us floor and two processes per arm. The final evaluation
  remeasures the baseline interleaved with the candidate, and a task's speedup
  is the geometric mean over its performance cases.
- The `qa_auditor` agent replaces `task_validator`. It reports itemized
  blocking and warning findings, makes a model-review finding blocking only
  through a counterexample the framework reproduces twice, and writes
  `qa_report.yaml` and a `qa_summary.json`. Seven known-wrong control
  implementations must fail correctness, and a float32 evaluation of the
  reference is checked against each task's bound (`QA-BOUND-CALIBRATION`). See
  [Audit tasks with the QA auditor](../how-to/qa-auditor.md).
- The earlier task families (`triton2triton`, `hip2hip`, `torch2hip`,
  `triton2flydsl`, `torch2flydsl`, `flydsl2flydsl`, `Aiter-task`,
  `Aiter-task-mi300`, `image_kernel`) are replaced by the new tasks; no compatibility layer is
  provided. The end-to-end serving tasks keep schema v2.

### Known issue: hipBLASLt in the MI355X image

- The MI355X image's hipBLASLt has bfloat16/float16 GEMM kernels that return wrong results at a few exact sizes
  ([rocm-libraries#14129](https://github.com/ROCm/rocm-libraries/issues/14129), fixed by
  [PR #14147](https://github.com/ROCm/rocm-libraries/pull/14147), in no ROCm release as of 2026-11-27; backport
  request: [rocm-libraries#16919](https://github.com/ROCm/rocm-libraries/issues/16919)). Kernel-task references compute their products in float64 (rocBLAS), no task case
  uses an affected size, and the end-to-end serving tasks run in ROCm 7.2.0 images without these kernels. See the
  [MI355X runtime guide](mi355x-runtime.md#known-issue-hipblaslt-bfloat16float16-gemm-kernels).

### Default sanitizers for schema-v3 tasks

- A run configuration without an `evaluation_tools` section now runs sanitizers
  on every schema-v3 kernel task on MI355X (`gfx950`), for any target language
  and with no task configuration. `src/eval_tools/defaults.py` defines the set:
  - the new page-fault guard (correctness with the caching allocators off);
  - PyTorch CSAN;
  - TileLens (symbolic out-of-bounds checks of Triton kernels; a reported access
    counts only when a concrete interpreter rerun reproduces it);
  - rocJITsu Waitcheck and the rocJITsu race detector, fed by an automatic
    capture of the kernels each call dispatches;
  - Triton FpSan.
- The new `gated` policy gives each tool a role:
  - A `gate` blocks performance only on a definite finding that the task's
    baseline, rechecked with the same tool, does not share.
  - A `signal` (FpSan) never blocks.
  - Unverified results (unsupported, tool error, timeout, inconclusive) are
    recorded and never count as clean.
- GPU ASan supports HIP (including the torch-extension build), Triton and
  Gluon. It needs a bare-metal host and stays opt-in: virtualized GPU hosts
  cannot run its runtime.
- Gluon candidates are supported by FpSan, GPU ASan, Waitcheck and rocJITsu
  through the v3 path; TileLens 3.1.1 reports Gluon unsupported.
- The runner builds missing default sidecar images on first use and rebuilds
  one whose recorded tool sources differ from the checkout. The Waitcheck
  sidecar now gets the worker's GPU for capture.
- The defaults do not start for a `qa_auditor` run or for a run that selects
  no schema-v3 kernel task (the schema-v2 serving tasks under `tasks/e2e/`),
  and every default tool records a multi-GPU task as `unsupported`.
- The quality loop gates a candidate on `pass_tool_gate`, not on
  `tool_policy_satisfied`, so a clean candidate in a language that a default
  tool does not support is no longer rejected. It promotes a candidate to
  baseline only when every gate tool that can check that language ran to
  completion (a timeout, tool error or missing runtime blocks promotion) without
  a new finding.
- `asm` candidates get the page-fault guard, CSAN and Waitcheck (on every code
  object `aka_asm` loaded); rocJITsu and GPU ASan report them unsupported.
- A baseline recheck excuses a finding only when the baseline reports it in
  the same kernel at the same location (unlocated findings: the same kind).
- `evaluation_tools: false` disables the stage. See
  [Check kernels with evaluation tools](../how-to/use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks).

### Case weights for performance cases

- A schema-v3 task can give each performance case a `weight`, how often it
  runs in a recorded production workload (calls per second). Either every
  performance case has a weight or none does. The task's speedup is then the
  serving-weighted speedup, `Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ` (the
  aggregate of GEAK's kernel extraction), so a win on a rare shape cannot hide
  a loss on a frequent one. A case may record what it `observed` (phases, time
  share, merged shapes), and `weight_provenance` may record the `deployment`
  and the `corpus` coverage. Unweighted tasks score, serialize and hash as
  before. See [Case weights](../how-to/add-task.md#case-weights).
- A weighted task declares `weight_provenance` in `workloads.json`. Its
  `coverage` (the share of the recorded GPU time that the cases represent) must
  be at least 0.8, and this rule replaces the 100× size-span rule. The 4 to 16
  case count and the timing floor (`QA-TIMING-FLOOR`) still apply.
- `baseline_perf.yaml` and `optimized_perf.yaml` record each case's `weight`,
  and `task_result.yaml` and held-out results record `case_weights`.
  `task_result.yaml` of a schema-v3 task also records `interleaved_rounds`,
  the per-round case times whose per-case means are scored, so the task value
  can be reproduced from the file alone. A quality-loop repair cannot change
  weights or their provenance.
- Nine tasks (11 scenarios) carry AgentX weights: `flydsl` `gemm_a16w16`
  `n5120_k2880` (GPT-OSS-120B), `gluon` `gemm_a8w8_blockscale` `n7168_k2048`
  and `triton` `fused_moe_fp8_blockscale` (DeepSeek-V3), `triton`
  `fused_moe_mxfp4` (GLM-5.2-MXFP4), `flydsl` `causal_conv1d_fwd`,
  `gdn_chunk_fwd_h` and `gdn_fused_recurrent_decode` (Qwen3-Next-80B-A3B),
  `flydsl` `paged_attention_decode` `fp8kv_pertensor_q8_kv1_d128_p1024`
  (Qwen3-235B-A22B), whose `max_seq_len` axis now reaches 262144, and the three
  `triton` `flash_mla_sparse_decode_fp8` scenarios (DeepSeek-V4-Flash). Their
  earlier performance cases are correctness-only, and correctness cases found
  by the QA audit were added; each README describes the capture.
- `flash_mla_sparse_decode_fp8` no longer takes `sm_scale`: the softmax scale
  is fixed at DeepSeek-V4's `512 ** -0.5`, the former default, in the
  reference and the baseline. Candidates written for the old interface must
  drop the argument.
- The weighted scenarios have new workloads and a new aggregate, so their
  scores are not comparable with results from earlier releases.

### AgentX workload tool

- `python3 -m src.tools.agentx_workloads` derives weighted performance cases
  from the AgentX agentic serving corpus. `capture` serves a model with SGLang
  in Docker, replays the corpus with exact prompt lengths and prefix sharing,
  and records profiler windows in steady state; `census` lists every kernel's
  op, shapes, calls and GPU time; `propose` writes a task's `workloads.json`
  with case weights, `weight_provenance` and the required correctness cases,
  validated against the task contract. See
  [Derive task workloads from AgentX traces](../how-to/agentx-workloads.md).
- Decode is measured in a second server leg without CUDA graphs, because the
  ROCm profiler does not record shapes for HIP-graph replays; decode shapes are
  then padded to the production graph batch sizes. Each phase's measured
  per-step costs are scaled to the step counts of the production scheduler log,
  and GEMM time is rebuilt from every logged batch and a per-call cost model by
  M, so shapes no profiler window caught still get their weight.
- `capture` sets the chunked-prefill size (default 16384) and memory fraction
  (default 0.80), and restarts a crashed server, resuming the replay and
  skipping only the affected profiler windows; crashes and restarts are
  recorded in `capture.json` and `census.md`.
- `capture` runs the server with `TZ=UTC`, and `census` reads the server
  log's times as UTC, so a census gives the same result on any host.
- Speculative decoding (MTP, EAGLE, DSpark) is recorded as its own phases
  (`verify`, `draft`, `draft_prefill`). Shape hooks give kernels that Python
  wrappers launch (Triton, Gluon, FlyDSL) the wrapper's input shapes. Requests
  that do not fit the context window are skipped and their share is recorded.
- Matchers cover dense, batched and skinny GEMM, decode attention, RMSNorm and
  fused add-RMSNorm, QK-norm, RoPE, quantization, gated activations, MoE
  routing and sorting, fused FP8 block-scale and MXFP4 MoE, causal conv1d and
  Gated DeltaNet, and the DeepSeek-V4 sparse MLA, indexer and top-k kernels.
  The tool changes no task unless run with `--write`.

### Agent sandbox

- Optimizing agents now run confined to their task workspace with Linux
  Landlock by default (`agent_sandbox: auto`). A confined agent can no longer
  read or change framework code, task packages or other workspaces in the
  checkout. Every confined launch is attested, and an unattested one is not
  accepted. The sandbox covers Claude Code, Codex, Cursor and DeepSeek Harness on
  single-GPU kernel tasks. Other agents, serving tasks, multi-GPU tasks and
  kernels without Landlock ABI 3 run unconfined, and `task_result.yaml` records
  why. `agent_sandbox: landlock` instead refuses what it cannot confine, and
  `none` turns the sandbox off. See
  [Agent sandbox](../how-to/agents.md#agent-sandbox).
- The sandbox applies only when the run directory is inside the checkout. A
  resumed task's `agent_sandbox` status combines all of its invocations, so a
  resume that no longer launches the agent keeps the earlier evidence, and a
  task confined only in part reports `mixed`. Run summaries and the CSV report
  show the status.
- `make docker-run` now gives agents a private HOME in the container, as
  `make docker-parallel-run` already did. The agents' configuration is mounted
  read-only and copied in, so an agent can no longer change the host's
  `~/.claude`, `~/.codex` or Cursor configuration, and serial runs no longer
  record `home_isolated: false`. Logins refreshed inside a run are not written
  back to the host.
- The final evaluation compiles into new private build caches (Triton, PyTorch
  extensions, TorchInductor, the HIP kernel cache, MIOpen, `XDG_CACHE_HOME`, the
  AITER JIT directory, the FlyDSL runtime and autotune caches, and Python
  bytecode through `PYTHONPYCACHEPREFIX`), so an artifact an agent planted in a
  shared cache or a workspace `__pycache__` is never loaded. This also applies
  without the sandbox.

### Evaluate a given implementation

- The `eval_only` agent evaluates implementation files you already have
  instead of running an optimizing agent. It installs
  `<source_dir>/<task_id>/<editable path>` files into each task workspace,
  refusing any file outside the task's editable paths, symlinks and missing
  entry points, and the framework then evaluates them as usual. It runs no
  model and needs no credentials; its installer runs under the agent sandbox,
  where a refused or missing solution is never accepted.
  See [Evaluate a given implementation](../how-to/evaluate-solution.md).
- `make docker-check-agents` succeeds without starting a container when the
  config selects no agent CLI (the `eval_only` agent, or a `qa_auditor` with
  backend `none`) instead of failing with "No agent selected".

### Roofline floors

- `python3 -m src.roofline` computes a theoretical lower bound (floor) on the
  time of every schema-v3 performance case: the largest of matrix FLOPs,
  vector FLOPs and bytes, each over its MI355X datasheet peak. Each floor has a
  tier (`verified`, `estimated` or `none`); no model is reviewed yet, so no
  floor is `verified`.
- `join` and `report` compare floors with task-session performance records,
  downgrade any model that a baseline beats, list candidates that beat a floor
  as suspect, and report how close each baseline and candidate is to its floor. See
  [Estimate roofline floors](../how-to/roofline-floors.md).

### Radeon PRO W7900 (`gfx1100`)

- `target_gpu_model: W7900` selects the Radeon PRO W7900 and W7900 Dual Slot.
  `gfx1100` also names the W7800 and the RX 7900 series, so every visible GPU
  must report `gfx1100` and one of the two W7900 rocminfo marketing names.
  Any other board, an empty name or a missing `rocminfo` is refused before a run
  directory is created. Accepted runs write `gpu_identity/<role>.json`.
- The W7900 runs the RDNA4 image, `agent-kernel-arena:rdna4-rocm10-v1`, which
  the runner builds on first use (`make docker-build-rdna4`;
  `AKA_DOCKER_IMAGE_GFX1100` overrides it). The recipe now names its base by
  the versioned `rocm/vllm` tag and checks for `rocminfo`; existing images are
  reused. See the
  [runtime guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md).
- W7900 prompts use RDNA3 architecture, HIP and Triton guides.
- Evaluation-tool sidecars are refused on `gfx1100`. Every shipped kernel task
  declares `gfx950`, so a W7900 run skips it, as on the other non-MI355X GPUs.

## AgentKernelArena 0.4.0

AgentKernelArena 0.4.0 makes Arena an RL-ready environment with bounded,
independently evaluated rewards. Every task now uses one schema-v2 contract.
The release adds fixed-workload end-to-end model tasks and production-operator
suites, and repairs task correctness and benchmark integrity across the suite.

### Release highlights

#### Rewards and evaluation

- Replaced the additive point score with a bounded reward in `[0, 1]`:
  `max(0, 1 - 1.05 / speedup)`. Compilation and correctness are prerequisites
  with no point bonuses, and a correct candidate at or below 1.05× scores zero.
  An interim square-root curve used on `main` during development was replaced
  by this linear default (`SCORE_POWER` 1.0) before the release. The linear
  curve has a finite slope at the threshold, so scores just above it do not
  swing with timing noise. See [Scoring](api-reference.md#scoring).
- Reported agent execution and candidate source changes separately from
  independent candidate acceptance in results, summaries, CSV export and run
  comparison.
- Added an opt-in wall-clock `budget_mode: time` for Claude Code, Cursor, Codex
  and DeepSeek Harness, and per-task `agent_costs/` records with
  provider-reported cost and token usage. Unreported values are `null`, not
  estimated. See [Agents and models](../how-to/agents.md).

#### Unified task contract and new task scopes

- Migrated all retained tasks to one TaskSpec v2 `config.yaml` contract. It
  separates the provided baseline from the candidate, supports initially
  unimplemented candidates, and keeps workloads, numerical comparison and
  evaluation task-owned. Every integration uses the same candidate and
  evaluator interfaces. See
  [Task definition, schema, and authoring](../how-to/add-task.md).
- Added end-to-end tasks for model-wide kernel implementation and fusion under
  fixed weights, precision, parallelism, serving flags and workloads.
  Evaluation uses paired baseline/candidate serving runs and a separate
  read-only candidate verifier. The 50 Magpie recipes (45 text, three
  multimodal and two AgentX) have individual selectable task directories and
  shared runtime binding. Catalog coverage does not imply that every
  model/runtime combination has passed GPU qualification. See
  [End-to-end tasks](../how-to/e2e-kernel-tasks.md).
- Added `sikl_task_builder` (`make docker-sikl-task-builder`), which converts
  SIKL bundles into self-contained schema-v2 tasks while preserving their
  workloads, references and comparison rules. See
  [Task builder](../how-to/sikl-task-builder.md).
- Added 46 production-operator tasks under `Aiter-task`: BF16 and block-scaled
  FP8 GEMM, MXFP4 MoE, MLA, mHC and paged top-k, including the DeepSeek-V4
  Flash operator set. Added three MI300X FlyDSL BF16 GEMM variants under
  `Aiter-task-mi300`.
- Added split-K GEMM, top-k routing, large paged attention, A8W4 MoE and SGLang
  request-to-token pool tasks.
- Version 0.4.0 ships 472 task packages, including 52 end-to-end tasks.
  Availability depends on each task's runtime and architecture contract.

#### Benchmark integrity and task quality

- Repaired 114 GPU task packages for correctness and benchmark integrity:
  narrower editable boundaries, independently drawn timed inputs with replay
  checks, restored input state and wider correctness coverage. Each changed
  task's README describes its revision. The protected wrappers of the
  symbol-scoped Triton tasks fix the launch configuration (tiles, `num_warps`
  and `num_stages`).
- Strengthened correctness and replay checks for further Triton, HIP and
  FlyDSL tasks, added rotating timed inputs for AITER GEMM tasks, and protected
  evaluator state in the FlyDSL task runtimes.
- Added the canonical cold-cache graph protocol, used by the new MI300X GEMM,
  A8W4 MoE and request-to-token pool tasks. It prepares inputs, runs a
  read-only 1 GiB eviction sweep, then times one operator graph replay with
  same-stream GPU Events. An opt-in `cuda_graph_cold_weights` method is also
  available; no task uses it yet. See
  [Performance measurement methodology](benchmark-methodology.md).
- The harness guard now rejects added runtime patching and library operator
  delegation before scoring.
- Added bounded `repair_only` task maintenance with fresh validator results,
  preservation of scored cases and numerical gates, and independent review of
  retained findings. Repairs are not optimization gains. See
  [Quality loop](../how-to/quality-loop.md).

#### Agents and runtime

- Added the opt-in `deepseek_harness` agent with a pinned headless CLI,
  API-key authentication, isolated per-task sessions, and Docker/Slurm
  quickstarts. See the [integration guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md)
  for installation, model settings, and validation limits. `AGENTS=all`
  continues to check Cursor, Claude Code, and Codex.
- Provisioned the pinned Forge engine in Docker (`make docker-setup-forge`),
  with a separate installation per engine revision for concurrent campaigns.
- Updated the MI355X default to the immutable SGLang 0.5.20 / ROCm 10 runtime.
  Scoring and resumed workspaces are bound to their runtime image.
  Task-specific runtime requirements and optional analysis-tool qualifications
  remain separate; see [MI355X runtime and compatibility](mi355x-runtime.md).
- Added shared CDNA 3 (`gfx942`) architecture guidance with separate MI300X,
  MI325X and MI300A hardware profiles and quickstarts. This adds
  model-specific configuration and prompt coverage; physical GPU qualification
  remains task- and runtime-specific.
- Added `configuration_symbols`, which makes the launch settings of
  symbol-scoped Triton tasks tunable while their host wrappers stay protected.
  It is piloted on `triton2triton/vllm/triton_bmm`.
- Reorganized the README and guides around task scopes, a minimal Docker run
  and reward interpretation.

### Upgrade notes

- Scores are not comparable with 0.3.0. The 0.3.0 score was `120 + 100 ×
  speedup` points for a correct candidate; the 0.4.0 score is bounded in
  `[0, 1]`, and 2× now scores 0.475. Recompute both arms rather than
  relabeling historical results.
- Some repaired tasks change their timed input distributions or invocation
  preparation, so recompute their baselines. Compare scores only within one
  task revision.
- HIP task directories are flat (`hip2hip/gpumode/GELU` is now
  `hip2hip/GELU`). Duplicate `instruction2triton` tasks were removed and the
  unique flip task moved to `triton2triton/rocmbench`. The `repository` tasks
  were removed.
- Retired five ROCmBench primitive tasks (`test_reverse_range`,
  `test_triton_swizzle2d`, `test_random_int`, `test_randn`, `test_kernel_sub`)
  and 16 `torch2hip/gpumode` generation tasks whose PyTorch references and
  workload manifests match retained `hip2hip` optimization tasks. Remove these
  retired selectors from custom run configs; use the corresponding HIP
  optimization task when appropriate. Earlier qualification records describe
  their original revisions.
- Custom tasks must use the schema-v2 contract; see
  [Task definition, schema, and authoring](../how-to/add-task.md).
- To reproduce an older MI355X result, select `GFX950_V0514_IMMUTABLE_IMAGE`
  with `docker_image` or `AKA_DOCKER_IMAGE` and start a fresh run. Evaluation
  tools need the matching repository revision; the ROCm 10 tool profile
  rejects the old scoring image.
- Generic `MI300` no longer assumes MI300X topology or memory limits. Select
  `MI300X`, `MI325X` or `MI300A` for a model-specific profile; the `MI325`
  alias remains supported.
- Removed the standalone `make vllm` local model-serving target and its
  provider documentation.
- Reports from earlier revisions lack the agent-execution and candidate-change
  fields; treat them as unknown.
- Removed retired-task-only CPU tests and parameter cases. CPU CI uses Python
  3.12, limits nested numerical-library threads and uploads per-test timing
  results.

### Known limitations

- End-to-end tasks need a prepared runtime binding, GPU groups and evaluation
  budget. Whole-model tasks currently support the Codex, Claude Code, Cursor
  and DeepSeek Harness integrations; GEAK and KernelForge adaptation is
  separate work.
- Numerical checks and semantic review have finite coverage and do not prove
  the absence of every invalid implementation.
- Task additions and repairs carry GPU qualification evidence scoped to the
  runtime and source revision recorded with them. CPU checks do not establish
  GPU correctness or performance for every task.
- AgentKernelArena supplies the environment and reward signals; it does not
  include an RL trainer, replay buffer, or policy-update loop.
- Evaluation-tool sidecars are experimental and `gfx950`-only. Startup controls
  prove a tool installation can detect its synthetic bug, not that a candidate
  was instrumented. No bundled task currently supplies a production-qualified
  adapter/attestation. All six integrated startup controls passed on the
  ROCm 7.2 MI355X qualification host; the ROCm 10 profile has separate
  [qualification requirements](runtime-upgrade-qualification.md). Synthetic manager-to-sidecar candidate pairs also
  distinguished clean from seeded-bug Triton FpSan, HIP/Triton GPU ASan, and
  HIP-FpSan runs; trusted AOT replay produced a clean Triton result and found the
  seeded FlyDSL LDS race. Waitcheck distinguished a correct wait from a missing
  `lgkmcnt(0)`, and strict ConSan record/replay distinguished clean single-wave
  LDS accesses from seeded cross-wave conflicts. These fixtures do not qualify
  a bundled task. Keep the policy advisory until each selected candidate path
  is independently qualified.
- Evaluation-tool parsing and execution now fail closed on ambiguous FpSan
  markers, process failure, non-finite protocol numbers, stale artifact reuse,
  unsupported GPU-library kernels, and replay capsules without a golden output.
  Each attempt receives a fresh artifact directory. The worker contains the
  complete descendant process tree, including session-detached children, and
  treats required cleanup as a failed execution. Replay launch geometry is
  validated as exact `uint32` input and checked against runtime device limits.
- Native HIP rocJITsu no longer accepts task-launcher stdout/stderr as clean
  dispatch attestation; only canonical records in the evaluator-owned report
  sink are eligible. Waitcheck and ConSan startup controls now execute their
  production entrypoints and parsers. The Waitcheck control covers inventory
  and the C API, while ConSan uses exact raw HSACO identities, separate
  instrumented/oracle argv, and an oracle that rejects leaked hook state.
- The current runner exposes evaluation-tool sockets and agent-writable report
  paths during the same container run. Per-tool writable socket directories and
  a read-only top-level artifact namespace plus one writable
  `.eval-tool-artifacts/<label>` child prevent cross-socket mutation,
  cross-worker writable aliases, and the previous writable whole-`experiments`
  alias. Sibling reports remain visible read-only. The current worker report
  directory is explicitly mounted read/write into scoring, including when the
  quality-loop repository root is read-only. The agent can still call
  unauthenticated evaluator sockets and write its own worker's diagnostic
  artifacts in the same phase. Tool reports are not a tamper-resistant reward
  boundary until agent and evaluation phases are separated and candidate
  provenance is strengthened.
- Tool startup requires the selected scoring image to resolve to the same
  immutable local Docker image ID as the pinned SGLang content-addressed
  manifest reference. The selected reference and ID are serialized in plan
  evidence. Build-attestation artifact paths are relative to and contained
  below the attestation directory; absolute and escaping paths are rejected.
- Triton/FlyDSL rocJITsu AOT replay now validates a workspace-contained,
  language-matched, single-dispatch `gfx950` capsule, forbids task launchers, and
  invokes the image-owned native replay helper. Automatic evaluator-owned
  capsule capture and binding to the ordinary correctness dispatch are not yet
  implemented, so this path remains advisory.

## AgentKernelArena 0.3.0

AgentKernelArena 0.3.0 expands kernel-agent integrations, adds task quality
auditing and optional GPU analysis tools, and strengthens benchmark integrity
across the task suite.

### Release highlights

#### Agents and task quality

- Added GEAK v4 integration, including lifecycle handling for its background
  optimization workflow. Arena independently checks and scores the resulting
  kernel.
- Added Forge integration and compatibility with KernelForge as shipped in
  Hyperloom, including kernel identity metadata, editable-source boundaries,
  and task-owned correctness and benchmark drivers.
- Added the separate `quality_loop` workflow: task validation and bounded
  repair, one optimization candidate, centralized evaluation, independent
  review, and gated baseline/case improvements.
- Strengthened task-validator report finalization, completion handling, and
  benchmark-fairness checks.

#### Benchmark integrity and task coverage

- Expanded canonical graph-replay timing across kernel benchmarks, with
  device-event fallback and state restoration support. Added shared Python and
  native HIP helpers, stricter case matching, and benchmark-method consistency
  checks.
- Added harness integrity checks around agent execution and strengthened
  protection of test/configuration files, performance entrypoints, and
  colocated harness code.
- Added the `image_kernel` task type for kernels shipped in the selected
  runtime image, plus MI355X attention, MoE, quantization, and related tasks.
- Added FlyDSL optimization examples grouped by compute-pattern complexity.
- Version 0.3.0 shipped 426 task packages across nine task types. This
  historical count is not the current task inventory.

#### Runtime and optional analysis

- Added a Slurm/Spur wrapper that allocates one or eight MI355X GPUs before launching Docker on the assigned compute node.
- Added native standalone Codex mounting alongside the existing npm installation path.
- Added a pinned, non-root RDNA4 `gfx1201` Docker runtime, automatic first-use
  image builds, an RDNA4 quickstart, and architecture-specific agent guidance.
- Added opt-in, per-tool sidecar plumbing and typed reports for Triton FpSan,
  ROCm GPU ASan, rocJITsu Race Detector, rocJITsu Waitcheck, rocJITsu ConSan,
  and HIP-FpSan. The initial sidecar locks are verified only for `gfx950`.
  Workers automatically execute synthetic startup controls, while useful
  candidate runs still require task-specific adapters and attestations.

### Upgrade notes

- Removed the unused `geak_v3`, `geak_v3_triton`, and `mini_swe_triton`
  integrations, their configuration files, and their shared parallel-count
  helper. These names, including hyphenated and uppercase spellings, are no
  longer accepted as `agent.template` values. New runs must select a
  [supported agent](../how-to/agents.md#supported-agents); to resume an old run
  with its original retired agent, use a revision from before this removal.
- Removed the retired integrations' `num_parallel` and `run_mode` settings
  from the configuration reference. GEAK v4 and Forge remain supported, and
  GEAK-derived task packages and saved experiment results are unchanged.
- `quality_loop` is a separate repository maintenance workflow. Normal task
  runs still use centralized evaluation; they do not automatically start its
  independent reviewer.

### Known limitations

- Evaluation tools were experimental, candidate-dependent and qualified only
  on MI355X (`gfx950`). A passing sidecar startup control did not establish
  that a candidate was instrumented. See the current
  [evaluation-tool guide](../how-to/use-evaluation-tools.md).
- RDNA4 runtime checks were performed on a 16 GB `gfx1201` device; task
  memory, LDS, language, and architecture restrictions still apply.

## AgentKernelArena 0.2.0

AgentKernelArena 0.2.0 evolves the initial kernel-agent framework into a
Docker-first platform for controlled A/B experiments, scalable multi-GPU
execution, and RL-ready GPU kernel evaluation.

### Release highlights

#### Controlled experimentation and evaluation

- Added first-class A/B experimentation workflows with labeled baseline and treatment runs.
- Exposed compilation, correctness, latency, speedup, and score fields as structured signals for external agent-RL systems.
- Added run comparison through `src/tools/compare_runs.py` and the standalone visualization dashboard.
- Added held-out evaluation for testing kernel generalization on unseen shapes.
- Centralized compilation, correctness, performance measurement, result generation, and scoring outside agent-editable code.

#### Docker-first execution

- Docker is now the supported execution path; the legacy host virtual-environment workflow has been removed.
- Added architecture-aware ROCm/SGLang runtime selection for gfx942 and gfx950.
- Added GPU, agent CLI, authentication-state, and writable runtime-cache provisioning.
- Improved environment handling for PyTorch, Triton, MIOpen, and HIP tasks.
- Stopped mounting host SSH credentials into benchmark containers.

#### Multi-GPU parallel runs

- Added `make docker-parallel-run`.
- Runs one long-lived worker container per GPU.
- Workers atomically claim tasks from a shared run-local queue.
- Added per-worker GPU visibility, HOME, cache, and agent-state isolation.
- Runs aggregation and post-processing once after all workers finish.
- Preserved the existing serial `make docker-run` workflow.

#### Expanded task coverage

This release adds 146 task packages:

- 33 KernelBench-derived torch2hip tasks across Levels 1–3.
- 45 torch2flydsl tasks.
- 51 triton2flydsl tasks.
- 17 GEAK-oriented triton2triton tasks covering GEMM, attention, MoE, normalization, quantization, routing, and other workloads.

Version 0.2.0 shipped 397 task packages. This historical count is not the current task inventory.

The legacy 184-task `instruction2triton/tritonbench` suite and several obsolete HIP tasks were removed as part of repository cleanup.

#### More reliable performance measurement

- Added CUDA-graph timing with automatic CUDA-event fallback.
- Records the timing method with benchmark results to make mixed-method comparisons visible.
- Moved benchmark ownership out of agent-editable kernels for the remaining GEAK tasks.
- Added canonical shared performance helpers under `src/tools/perf/`.
- Added CI checks to keep task-local performance-helper stubs synchronized.
- Strengthened handling of warmup, repeated measurements, per-shape results, and baseline-versus-optimized comparisons.

#### Agent and validator updates

The agent templates shipped in 0.2.0 were:

- `claude_code`
- `codex`
- `cursor`
- `geak_v3`
- `geak_v3_triton`
- `mini_swe_triton`
- `task_validator`

The task validator now includes Codex backend support, improved Python-environment propagation, stronger source and target checks, starter-stub detection, and standardized validation reports.

#### Documentation and onboarding

- Reorganized the documentation around installation, experimentation, agents, task authoring, validation, parallel execution, held-out evaluation, visualization, and benchmark methodology.
- Added MI300/MI300X and MI355X quickstarts.
- Added a curated 60-task MI355X Cursor benchmark configuration.
- Improved setup guidance for native and npm-installed Claude Code, Codex, and Cursor Agent.
- Clarified that task workspaces provide reproducibility and separation between runs, but are not security sandboxes.

### Notable fixes

- Corrected a GELU implementation that previously computed ReLU.
- Fixed large-shape reduction accuracy in `InnerProd` and `MaskedLanguageModel`.
- Strengthened `ball_query` correctness validation against its CPU reference.
- Fixed MIOpen cache permission and lockfile failures.
- Added `/usr/bin/time` to the container where required by build scripts.
- Rejected missing or unimplemented generated targets before performance scoring.
- Improved benchmark integrity by moving correctness and timing logic outside editable kernel files.

### Upgrade notes

- Docker is now required for supported experiment execution.
- The root `requirements.txt` and host-venv workflow have been removed.
- The legacy `SWE_agent`, `geak_hip`, `geak_optimagentv2`, `geak_ourllm_kernel2kernel`, `openevolve`, and `single_llm_call` templates were removed. The GEAK v3 and mini-swe replacements shipped in this release have since been retired; see [0.3.0](#agentkernelarena-030) for their removal.
- The legacy instruction2triton/tritonbench task paths are no longer available.
- Held-out evaluation moved under `src.held_out`.
- Visualization is now invoked through `python3 -m src.visualization`.
- The former root run configuration moved to `example_configs/benchmark_cursor_mi355x.yaml`.
- `make docker-run` now defaults to the MI300 Claude Code quickstart.

### Known limitations

- AgentKernelArena provides RL-ready environments and reward signals, but does not include an RL trainer, replay buffer, or policy-update loop.
- One agent template is selected per run; heterogeneous agents must be compared through separate labeled runs.
- `cuda2hip` is recognized by the prompt system, but no bundled cuda2hip task suite is currently included.
- Local vLLM provider configuration remains specific to the selected agent integration.
- GPU task execution requires compatible physical AMD hardware and ROCm driver access.

## AgentKernelArena 0.1.0

The initial release established the core task-discovery, workspace,
agent-launch, evaluation, scoring, logging, and report-generation pipeline.

At that release, the registry included Cursor, Claude Code, Codex, SWE-agent,
single-call, OpenEvolve, and earlier GEAK integrations. The bundled top-level
task directories included `hip2hip`, `triton2triton`, `instruction2triton`,
`torch2hip`, and `flydsl2flydsl`. Later development replaced
several agent integrations and added the current parallel runner, shared
performance helpers, FlyDSL conversion suites, and other capabilities listed
above.
