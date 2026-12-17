---
myst:
    html_meta:
        "description": "Release notes for AgentKernelArena, including current A/B experimentation, the RL environment, GPU task environments, and known limitations."
        "keywords": "AgentKernelArena, release notes, A/B testing, agent RL, ROCm, GPU kernel, HIP, Triton, agents"
---

# AgentKernelArena release notes

This topic summarizes the features available in each AgentKernelArena release. For the hardware and software versions validated for a release, see the [Compatibility matrix](compatibility-matrix.md).

## AgentKernelArena 2.0.0

AgentKernelArena 2.0.0 changes what a kernel task's score measures and how an
agent's budget is set. A score is the candidate's progress from the baseline
toward a roofline, a time that the agent is not shown. The agent decides when
it is done, within limits of agent time and model output that are the same for
every agent and model, and several agents can share one GPU. An agent launch no
longer sees what the host's agent CLIs did before, and the prompt rules out the
web. The suite grows to 418 kernel tasks, among them the first with an eager
PyTorch baseline, and Qwen Code joins the agents. The default sanitizers check
the launches of every language with a newer rocJITsu race detector and a new
tool, Volta, and the gate compares a candidate's findings with its baseline's
one for one. Scores are not comparable with 1.0.0.

### Release highlights

#### Roofline-progress scores

- Kernel tasks are scored by progress toward a roofline
  ([Scoring](api-reference.md#scoring)). Every schema-v3 task now ships a
  [`roofline.json`](../how-to/add-task.md#rooflinejson): per performance case
  on MI355X, an estimate of the time a well-built kernel should reach and a
  hard lower bound. `score` is how far the candidate moved each case from the
  baseline, measured beside it, toward the estimate on a log scale (0 at the
  baseline, 1 at the estimate), averaged over the cases, discounted when the
  slowest case falls below 0.95× of the baseline, and capped at 1. A correct
  candidate written from an empty template starts at 0.10. This replaces
  `max(0, 1 - 1.05 / speedup)` for these tasks, so their scores are not
  comparable with earlier releases; `speedup_ratio` and the timing fields are
  unchanged. `task_result.yaml` gains `score_method`, `roofline`,
  `candidate_initial_state` and `roofline_score`, and the candidate's
  instructions explain the score. The serving tasks, held-out evaluation and a
  task evaluated on another GPU architecture than its roofline's keep the
  speedup score. A report from an earlier run keeps its fields when it is
  post-processed again; run reports count tasks by scoring method, and
  `compare_runs.py` says when two runs were scored by different methods. A
  report scored by roofline progress that has lost its roofline record, or
  whose roofline record does not name exactly the cases its timing rounds
  measured, scores 0 with a framework error when it is scored again, never by
  speedup. `agentx_workloads propose --write` leaves a task whose
  `roofline.json` names other performance cases than the proposal, and task
  repair may not change the roofline. Adding the file changes every task's
  package digest, so earlier QA reports are stale.
- An agent is no longer given a task's roofline
  ([details](../how-to/add-task.md#rooflinejson)). `roofline.json` is not
  copied into a workspace, the workspace's `config.yaml` names only the
  roofline's version (`contract.roofline_version` replaces
  `contract.roofline`), and the candidate's instructions describe the score
  without the times. The evaluator reads the roofline from the task package,
  and an evaluation that cannot read it fails with a framework error instead of
  falling back to the speedup score. The formula is unchanged, but agents of
  earlier runs could read the estimates, so compare scores only between runs
  with the same rule; workspaces of earlier runs do not resume. An agent that
  runs outside the [agent sandbox](../how-to/agents.md#agent-sandbox) can still
  read the task package in the checkout.
- The hard lower bounds of 380 tasks are rebuilt; their `roofline.json` has
  version `2026-12-17.1`. The earlier bounds charged the bytes an operator
  must move at a measured 7.02 TB/s, and correct candidates that do the full
  work ran below the bounds of five tasks (up to 7.55 TB/s), each raising a
  `candidate_below_bound` alert. `bound_us` is now the largest of the launch
  overhead, the bytes at the datasheet's 8.192 TB/s and the useful arithmetic
  at the datasheet's peak rates. No bound rose and no `estimate_us` changed. A
  bound enters a score only as the limit on a case that has passed its
  estimate, so the scores of such candidates rise a little and every other
  score is unchanged; compare scores only between results of one roofline
  version. A run report now lists the roofline version of each result scored
  by roofline progress (`roofline_versions` in `task_type_breakdown.json`, by
  task and target language; `null` for a result whose roofline the scorer
  refused), and `compare_runs.py` marks no score difference as better or worse
  when a result of both runs was scored against different versions, or when a
  report names no version for a result it scored by roofline progress
  (post-process an earlier run again to record them). The package digests of
  these tasks change, so their earlier QA reports are stale.
- Task READMEs no longer state a roofline time or a figure it follows from.
  The READMEs of 124 tasks gave the time of a case at the device's peak
  bandwidth or peak arithmetic rate, called a figure a lower bound or an ideal
  time, said how far the baseline is from it, estimated the baseline's time
  from its bytes at an assumed read rate, or gave an estimate that equals a
  time of the task's roofline; an agent reads the README, so each of these
  gave away what hiding the roofline withholds. The work of a case, measured
  baseline times and which cases are timed are kept, and a test now refuses a
  stated limit, a device rate and an estimated time that equals a roofline
  time at the digits it is written with, in the README and in
  `workload_evidence.json`. The workload evidence of three multi-GPU tasks,
  which the workspace also receives, no longer names a read rate or a time
  estimated from one. The prompt of these tasks changes: compare their scores
  only between runs with the same text.
- `python3 -m src.roofline` has models for 95 more operators, 199 in all:
  attention blocks with their projections (grouped-query variants, encoder
  blocks, sliding-window, MLA and sparse MLA), routed experts and top-k
  routers, state-space mixers (gated DeltaNet, Mamba), MLP and normalization
  blocks, and the backwards of these. Each model counts only the work every
  correct implementation must do. The floors of the tasks that already had a
  model are unchanged. See [Estimate roofline floors](../how-to/roofline-floors.md).

#### Agent budgets and shared GPUs

- `agent.budget_mode: limits` replaces `budget_mode: time`
  ([guide](../how-to/agents.md#agent-budgets)). The agent decides when it is
  done, within limits that are the same for every agent and model: agent time
  (`agent.timeout_seconds`) and model output
  (`agent.token_budget.output_tokens`, with optional `context_tokens` and
  `gpu_seconds`). A run that names neither gets the benchmark's standard
  limits, 8 hours of agent time for a kernel task. What changes against `time`:
  - A session that the agent ends with its stop report written is the end of
    the run; it is no longer sent back to work until the deadline. A session
    that ended in an error is continued, until six sessions in a row have
    failed; with the pauses between them that is about twelve minutes, enough
    to outlast a provider's rate-limit or overload period. A session that
    ended normally without the stop report is continued as well, and the agent
    is asked to go on or to write the report, at most twice in a run: a model
    that describes its next step and makes no tool call ends its turn without
    having decided to stop.
  - Agent time excludes the time in which the agent only waits for a command
    queued for a shared GPU (queue time in which its model goes on generating
    is counted) and the framework's pauses before continued sessions. Time
    lost to model requests that failed, were rate-limited or were cut off by
    the provider is counted for every agent; the model gateway reports it for
    the CLIs that go through it.
  - The standard output limit is 5 million tokens, a safety limit against
    runaway generation that an ordinary run does not reach
    ([methodology](benchmark-methodology.md#agent-budget-protocol)).
  - The candidate files are copied at fixed points of agent time (0.5 hours,
    then every full hour up to 7), outside the workspace. A copy is scored
    afterwards with the `eval_only` agent, which gives scores at fixed
    budgets that are measured like final scores.
  - Claude Code, DeepSeek Harness and Qwen Code are pointed at a model gateway
    in the worker that counts every model request and refuses further ones at
    a token limit; Codex is counted per response from the session files of
    its threads, the agents a thread starts included, and Cursor from its
    session reports. Tokens are counted as each provider
    reports them.
  - The prompt states the limits, and the agent reads what is left from the
    file named by `ARENA_AGENT_BUDGET`, writes its reason for stopping to
    `ARENA_STOP_REPORT`, and may run the task's checks whenever it likes: the
    schema-v3 evaluator notes each such run, and Arena keeps them with the
    agent time and tokens used at that moment.
  - A task that `--resume-run` finds unfinished goes on from the agent time,
    tokens and sessions it has used, under the limits it started with; resumed
    with another budget mode or other limits, it is refused before anything is
    launched or evaluated. A search that had ended, by the agent's decision or
    at a limit, is not started again: the task goes to its final evaluation. A
    search that an error or the interruption cut off is continued. A task whose
    final evaluation completed is complete, whatever ended its search.
  - A run with a wall-time `budget` section keeps both limits: agent time is
    counted as above, and no session runs past the wall time left for the
    search.
  - `task_result.yaml` records all of it under `agent_execution.budget`, in
    `iterations` mode as well, where the meter counts without limits. Run
    reports state why each search ended and what it used, and add
    `agent_budget.json` and `agent_evaluation_points.csv`, the data of
    score-against-budget curves. Token use that no source reported, or that a
    session ended without reporting, is shown as unknown, not as zero.
    `compare_runs.py` says when two runs differ in budget mode, agent time
    limit or output-token limit within a measurement group, and then marks no
    line of the comparison as better or worse. In a run that keeps session
    records, post-processing scores a task only when the framework completed
    it: a report without its completion record is left out of the run reports
    with a warning.

  A run config with `budget_mode: time` is refused with a pointer to `limits`,
  and a `limits` run whose `agent.timeout_seconds` is not a positive integer
  fails when it starts.
  Scores of `limits` runs are not comparable with `time` runs.
- Several agents can share one GPU in a parallel run
  ([guide](../how-to/parallel-run.md#share-a-gpu-between-agents)):
  `gpu_sharing.agents_per_gpu` starts that many workers per GPU. A preloaded
  library makes every process ask its worker's broker for the GPU when it first
  initializes ROCm, so one worker uses the GPU at a time; the framework's
  checks hold it exclusively and go first; and a sampler on the host rejects a
  final evaluation during which anyone else held memory on the GPU, as well as
  a candidate whose agent used the GPU without a lease. One agent process may
  hold the GPU for 20 minutes (longer for tasks with long checks), queue time is
  not counted against the agent's time, and the prompt states the rules.
  `task_result.yaml` gains a `gpu_lease` record. Runs without the setting are
  unchanged; compare scores only between runs with the same `agents_per_gpu`.

#### What an agent is given

- An agent no longer finds the records of what an agent CLI did before
  ([What a task gets from the host](../how-to/agents.md#what-a-task-gets-from-the-host)).
  A container of a run gets the selected CLI's login file and its
  configuration files, one read-only mount per file, and `~/.claude.json`
  reduced to its login settings. The host's `~/.claude`, `~/.codex`,
  `~/.cursor` and `~/.config/cursor` directories were mounted whole before,
  with their sessions, prompt history, memory and instruction files. The
  configuration files are copied whole (`settings.json` for Claude Code,
  `config.toml` for Codex), so the hooks, MCP servers and environment entries
  in them still reach every task: keep them minimal on a host that runs
  benchmarks. Every agent launch of a task also gets a new `HOME`, and in it a
  Codex home of its own, so the tasks of a serial run or of one parallel
  worker no longer share the CLI's state. That includes a container started
  with a Codex home at another place: a launch takes the `auth.json` and
  `config.toml` of that directory and writes nothing there. Host instruction
  files, skills and plugins therefore no longer reach a run. The runner stops
  before a container starts when the Codex directory holds neither
  `auth.json` nor `config.toml`, or Cursor's `auth.json` is missing; a Codex
  directory with `config.toml` alone passes, and the missing login shows in
  the agent check. `make docker-check-agents` now checks the login in the
  same private `HOME` that a run uses; `AGENT_HOME_ISOLATION=0` restores the
  check of the host's state in place.
- Agents are told to work from the workspace and the task's runtime alone: the
  task prompt rules out web search, downloads and looking for an existing
  implementation of the operator. The Claude Code, Codex and Qwen Code
  launchers also switch off the CLI's own web search and fetch tools in every
  launch ([guide](../how-to/agents.md#what-a-task-gets-from-the-host)); Cursor
  Agent and DeepSeek Harness have no such switch. The container's network is
  unchanged. The prompt differs from earlier releases, so compare scores only
  between runs with the same rule.
- The hardware and language context of the prompt is now called a guide:
  `src/prompts/cheatsheet/` became `src/prompts/guides/`,
  `default_cheatsheet.yaml` became `default_guides.yaml`, and each language
  file is `<language>_guide.md`. Run configurations do not name these files
  and are unaffected. The MI355X hardware guide and the Triton, Gluon, FlyDSL,
  HIP and assembly guides were revised against the toolchains in the default
  image and the evaluator's audit rules, so the prompt for those targets
  differs from earlier releases; compare scores only between runs with the
  same guides.

#### Kernel tasks

- 2.0.0 ships 418 kernel tasks covering 268 operators in 16 categories (by
  baseline language: 287 Triton, 76 FlyDSL, 38 HIP, 7 Gluon, 5 PyTorch, 4
  assembly and one TileLang), 14 of them multi-GPU, plus the 52 end-to-end
  serving tasks. Every kernel task has a `roofline.json`. Every kernel task
  package of this release passed the QA auditor on MI355X under rubric
  `2026-12-01.2`, each with a framework-finalized report for exactly the
  released package: the deterministic checks and the control implementations,
  without the optional model review. The 14 tasks added since 1.0.0 also
  passed the QA auditor when they were added.
- Nine Triton tasks take kernels that current open models run in SGLang
  serving on MI355X, at the shapes the serving runs used: MLA decode and
  prefill attention over an FP8 latent cache and attention-residual
  aggregation with RMSNorm (Kimi-K3), the absorbed MLA value projection
  (GLM-5.2), MLA query absorption with RoPE and the FP8 cache write
  (DeepSeek-R1), and the gated-delta-net decode step and prefill (Qwen3.5 and
  Qwen3-Next). The baselines are the production Triton kernels, vendored from
  SGLang v0.5.18, AITER and flash-linear-attention.
- Five tasks under `tasks/pytorch/` are the first with an eager PyTorch
  baseline. Four are one block each of an open model's Hugging Face
  Transformers code at a pinned commit and at training shapes: a
  sliding-window attention block with sinks, forward and backward, and the
  routed experts with clamped SwiGLU (GPT-OSS-120B), and the backward of a
  gated SiLU MLP (Phi-4). The fifth is a paged-KV grouped-query attention
  prefill from a FlashInfer trace. Candidates are written in the run's
  `target_language`, as for every other task.
- Kernel tasks can take an eager PyTorch implementation as their baseline
  (`baseline.language: pytorch`, under `tasks/pytorch/`) when no production
  kernel exists, and a kernel-language task can time a PyTorch implementation
  beside its baseline (`pytorch_baseline/`), reported as
  `pytorch_baseline_speedup` without changing the score. A failure of that
  PyTorch implementation does not fail the baseline: `task_result.yaml` lists
  the cases as `pytorch_baseline_failures` and omits
  `pytorch_baseline_speedup`. The new blocking QA check `QA-PYTORCH-BASELINE`
  keeps such code to eager PyTorch and the standard library and reports such a
  failure. See [Task definition, schema, and authoring](../how-to/add-task.md).
- A single-GPU task may set its own performance limit, `performance_timeout_s`
  in `task.yaml`: its baseline and candidate performance actions get it, and
  its other actions keep `timeout_s`. Amortized timing checks every timed call,
  fully whenever an implementation's outputs are not bitwise reproducible; a
  slow eager backward baseline used 3596 s of the 3600 s default. Tasks without
  the key are unchanged.
- An integer `index` input of a task may declare `empty_id`, the id of a slot
  that selects nothing, such as an expert-parallel rank's off-rank slot. The
  evaluator does not act on it; the roofline counts no pair for such a slot of
  the `fused_moe` family. See [Inputs](../how-to/add-task.md#inputs).
- `triton/gemm/ff_a16w16_fused_gated/bf16_silu_h4096_i14336`:
  `max_violation_fraction` is 0.00025 instead of 0.0001. A fraction admits
  whole elements, and 0.0001 of the smallest case's 4096 elements admitted
  none, so one element outside the bound failed a correct kernel, the
  baseline's own copy included, in about a quarter of the runs. A comparison
  declares one fraction for all cases of an output, so the larger cases admit
  more elements than before (262 instead of 104 at 256 tokens); every admitted
  element still has to lie within 16 times the bound. A candidate that failed
  the earlier check can pass this one, so results of this task from before and
  after the change are not like for like.
- `triton/sampling/apply_penalties/f32_v151936` draws its frequency penalties
  from 0.1, 0.3 and 0.45 instead of 0.1, 0.3 and 0.5. Its input seeds changed
  when the task moved to its schema-v3 path, and the new draws left more than
  half of one case's frequency penalties exactly representable in bfloat16,
  which the QA auditor's input check rejects. Its scores are not comparable
  with 1.0.0.
- The baseline of `flydsl/attention/paged_attention_decode_swa/fp8kv_q16_kv1_d128_p1024_w256`
  adds a workgroup barrier to its partition kernel. The kernel stores the
  per-head query scales and then the warps' QK maxima in the same LDS floats,
  and a warp that ran ahead could overwrite scales that a slower warp had not
  read yet. Four heads of a tile then got wrong or NaN results. On MI355X this
  failed the baseline and exact-copy candidates alike, intermittently and far
  more often when another process shared the GPU, so the task could fail QA at
  random. Its scores are not comparable with 1.0.0.

#### Benchmark integrity

- The default sanitizers on MI355X check every language's launches with a
  newer rocJITsu race detector and a new tool, Volta
  ([Default sanitizers](../how-to/use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks)).
  The `sanitize capture` lane records HIP, FlyDSL and asm launches at the HIP
  runtime, with each launch's arguments decoded from its code object's
  metadata, so rocJITsu now replays them as it replays Triton and Gluon
  launches. The rocJITsu image moves to `rocm-systems` commit `32557c8c`: the
  race detector runs with register wait checking and LDS write-after-write
  checking on, and reports races of direct-to-LDS loads. A replay still
  counts only when it reproduced every output byte the GPU wrote. One whose
  outputs differ is unverified, and the races it reports are listed in the
  record but do not block: in a trial run on MI355X, 27 of 28 replayed
  kernels that use MFMA instructions had differing outputs.
  `volta` (new, on by default) symbolically executes each distinct captured
  launch's ISA and reports LDS races, barrier-epoch violations, reads of a
  register with a load pending, and out-of-bounds LDS and global accesses.
  Waitcheck moves to `rocm-systems` commit `38accdf9` and its experimental C
  API. The tool images are rebuilt on first use. Sanitizer decisions are not
  comparable with earlier runs; timing, scoring and the agent's task
  description are unchanged.
- The sanitizer gate no longer blocks a candidate for a hazard its task's
  baseline has, and compares findings one for one
  ([Gate and signal roles](../how-to/use-evaluation-tools.md#gate-and-signal-roles)).
  The comparison "does the baseline report the same finding" matched a
  rocJITsu finding on its whole location, which names the workgroup the race
  was first seen in. That differs between two runs of the same code, so on a
  task whose baseline has a rocJITsu finding in a kernel of several
  workgroups, every candidate was blocked, the unchanged baseline included
  (found on `flydsl/attention/flash_attention_fwd/fp8_causal_gqa_h64_kv8_d128`).
  The new comparison:

  - identifies a rocJITsu finding by the offsets of its two accesses, a
    Waitcheck finding by both of its instructions (it used the one that
    reads the result alone), and the Volta witnesses between one pair of
    instructions as one finding;
  - matches a candidate that changed the kernel, so that the baseline's
    hazards lie at other offsets, by the kernel's name, the hazard and the
    names of the instructions involved; in a code object the baseline ran
    too, a finding matches only at its site;
  - lets each baseline finding excuse one candidate finding, counted per
    site and code object.

  This is stricter than before in places. A candidate with more findings
  than the baseline is blocked where the old rule compared sets of
  locations: the same site in a second code object, a second missing wait at
  one instruction, a Volta conflict between another pair of instructions. A
  Waitcheck diagnostic without an offset is no longer placed at offset 0:
  alone it leaves its kernel unverified, and next to placed hazards those
  are findings no baseline excuses. Nor is a rocJITsu report whose program
  counters could not be read as offsets in its code object (a runtime
  without the loader extension, or a task's own launcher outside the
  schema-v3 lane). A result whose candidate was excused
  through the baseline should be evaluated again, and so should one that
  Waitcheck left unverified for an empty diagnostic record (the hazards
  next to it are now findings); any other result without a gate finding is
  not affected.
  The rerun on the baseline now happens for schema-v3 tasks only. For a
  task that declares its own adapter (a command, a code object, a replay
  capsule) the rerun analysed the same artifact again, the candidate's, and
  so excused every finding; such a finding now blocks.
  TileLens lists the first 16 stray accesses of its concrete run. A
  candidate with more than that was compared by those 16 alone, so a
  seventeenth at a new place was excused with them; the run now counts
  every stray access, and a candidate whose list is not whole, or whose
  run ended in an error or in an exit the role asked for, is not excused.
  The page-fault guard reported only the fault of a role that faults in
  one case and returns changed outputs in another; it now reports both,
  and a baseline that only faults does not excuse the changed outputs, nor
  a fault next to a report that cannot be used. Changed outputs next to a
  fault are not excused, and in a baseline they excuse nothing. A finding
  judged from a report with an entry of another shape than the runner
  writes is not excused, and in a baseline it excuses nothing. A tool run
  whose output was cut at the worker's byte limit is not compared with the
  baseline.
  `baseline_check` records the findings on both sides with what they were
  matched on, and for a blocked candidate the findings left without a
  baseline finding with the reason. The default tool images are rebuilt on first use (their label
  covers `src/eval_tools`); an image named with `AKA_EVAL_TOOL_IMAGE_<TOOL>`
  is used as it is, with a warning. The tools themselves are unchanged.
- The harness guard no longer refuses a FlyDSL candidate for naming its own
  kernel. `kernel._func.__name__ = NAME`, the line the FlyDSL GEMM and GDN
  baselines use, was counted as added runtime patching whenever the candidate
  renamed the kernel, moved it to another file or started from an empty
  template, and the evaluation an agent runs in its workspace does not apply
  the rule, so the agent could not see the refusal coming. Two assignments are
  no longer counted: the name of a kernel the file itself defines with
  FlyDSL's `kernel` decorator and no other (`kernel._func.__name__`), and an
  attribute with a literal key of an MLIR operation the file itself
  constructed by calling an operation class of a FlyDSL dialect, such as
  `llvm.FPExtOp` (`op.operation.attributes["fastmathFlags"] = value`). The
  receiver, and the import the decorator or constructor is reached through,
  are looked up in the scope where they are used, under the name Python
  compiles there (a private `__name` inside a class is `_Class__name`), and
  must have no other binding there. The same lines on a parameter, an
  imported name, an alias or the result of any other call, in a class body
  or in a file with a star
  import, through a name the file imports anywhere, a kernel name in a file
  that assigns a `_func` attribute of any object (`self._func = f` included:
  a method's `self` is whatever its caller passes), an operation attribute in
  a file that assigns an `operation` attribute, deletions and every other
  assignment through an attribute chain are still counted. A bare annotation
  (`kernel: object`) assigns nothing and changes none of this. The count stays
  a check on
  chains written out in one statement, as before, and not a sandbox. A
  resumed session counts the starting file's sites again with the current
  rule instead of using the counts it saved, opening only the files of its
  verified starting package.
- A run report now lists the package digest of each result (`task_packages`
  in `task_type_breakdown.json`, by task and target language, read from the
  framework's record of the workspace). A package is the task as the agent and
  the evaluator had it: instructions, inputs, checks and tolerances.
  `compare_runs.py` marks no line as better or worse, the pass rates and
  speedups included, unless both runs hold the same tasks and each ran in the
  same target languages from the same package in both: a candidate that fails
  one package's checks can pass another's, as between a run of this release
  and an earlier run of a task these notes change, a candidate in another
  target language starts from another state and its score from another base,
  and a task that only one run has moves that run's sums and rates (a run
  without the task the other failed shows a higher pass rate). The lines
  still print both runs' numbers. A report that names no package for a task
  gets no verdict either; post-process an earlier run again to record its
  packages.
- A run report also lists the candidate source policy each result's session
  began under (`harness_policies`, a digest of the policy description in the
  session's `harness.json`). `compare_runs.py` marks no line as better or
  worse where a result of both runs was checked by another policy or no
  session record names one: a candidate that the earlier rules refused, such
  as the FlyDSL candidates above, is accepted by the later ones with nothing
  else changed. Post-processing an earlier run again reads that run's own
  records, so its results never count as checked by the current policy. The
  record is the policy in force when a session began: a session resumed under
  a later framework is checked by that one's rules and still lists the
  earlier policy.
- The amortized timing's consistency bound measures the single-call reference
  on the timed draws a second time before it fails a case, and the lower of the
  two references decides (`single_call_timed_draws_first_ms` and
  `single_call_timed_draws_retry_ms` in the case metadata). On MI355X, a
  reference stage that ran slow as a whole had failed the exact-copy candidate
  or the baseline of four kernel tasks. A case fails only when its amortized
  median is below the bound for both references; its failure record keeps the
  amortized median and both references. The bound still limits, rather than
  rules out, timed calls that do less work. See
  [Performance measurement methodology](benchmark-methodology.md).
- The final evaluation of a multi-GPU task runs two performance processes per
  arm, as the 1.0.0 notes said. In 1.0.0 it ran four, the single-GPU order:
  the evaluation order looked for the task's `distributed` block on an object
  that never has one
  ([#167](https://github.com/AMD-AGI/AgentKernelArena/issues/167)).
- A `QA-INITIAL` finding of the QA auditor names each failed case with its
  role, action and failure kind, and lists them under `evidence.failed` with
  reasons built from the evaluator's structured records (failing outputs,
  sample, draw, seed, rank).
  Before, it gave only the case names, and the report kept no other evidence, so
  a numerical mismatch could not be told apart from a timing failure without
  rerunning the task. The rubric and its pass rule are unchanged. See
  [Reading a QA-INITIAL failure](../how-to/qa-auditor.md#reading-a-qa-initial-failure).
- The QA review asks for counterexamples in the candidate's language. For a
  PyTorch or TileLang baseline it asked for that language, which the candidate
  rules reject, so `QA-COUNTEREXAMPLE` could never fire on such tasks.
- A sanitizer lane's failure keeps its kind (`environment`, `unsupported`,
  ...) instead of `execution_error`: the lane runner imported the evaluator a
  second time, whose `ActionFailure` the runner did not catch.
- The QA rubric stays `2026-12-01.2`. `QA-PYTORCH-BASELINE` and the review's
  counterexample language change only audits of tasks with a PyTorch or
  TileLang baseline: five tasks have a PyTorch baseline, and one has a TileLang
  baseline.

#### Agents and runtime

- `agent.template: qwen_code` runs the Qwen Code CLI (`qwen`) headless against
  a Chat Completions endpoint that serves a Qwen model, for example a vLLM or
  SGLang server of your own. `agent.base_url` or `QWEN_BASE_URL` names the
  endpoint; `QWEN_API_KEY` is optional, and `api_key_header` works as for
  DeepSeek Harness, as does the refusal of a URL with a user name or password
  in it. The launcher pins the CLI version, gives every task launch
  a home of its own with a settings file written for it, and supports both
  budget modes, the agent sandbox and `gpu_sharing`. `make docker-check-agents`
  checks it when the run config or `AGENTS=qwen_code` selects it. See the
  [guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md)
  and `example_configs/quickstart_qwen_code_mi355x.yaml`.
- `agent.template: grok_build` runs the Grok Build CLI (`grok`), the newer
  client of the product behind the Cursor Agent CLI; `cursor` keeps running
  `cursor-agent`. The integration follows the CLI's own headless-mode guide and
  was checked up to the start of a session: the account available for the
  checks is not allowed to start Grok Build sessions, so no model session has
  run through it. It runs one session per task; `budget_mode: limits`, the
  agent sandbox and `gpu_sharing` refuse it. See the
  [verification record](agent-model-defaults.md#grok-build).
- The Cursor integration defaults to `grok-4.7-xhigh` instead of
  `composer-2.5`: Grok 4.7 at the highest effort the Cursor CLI lists for it,
  as the Codex and Claude Code defaults use their highest effort. A run that
  should keep the earlier model sets `agent.model: composer-2.5`. See the
  [verification record](agent-model-defaults.md#defaults-and-model-evidence).
- DeepSeek Harness accepts `api_key_header` for an endpoint that takes the API
  key under a header name of its own: the launcher sends the CLI through the
  local model gateway, which forwards the CLI's key under that name
  ([guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md)).
- DeepSeek Harness refuses an endpoint URL that names a user or a password
  (`user:password@host`), in `agent.base_url` and in `DEEPSEEK_BASE_URL`; the
  key belongs in `DEEPSEEK_API_KEY`. The launch's `invocation.json` names the
  endpoint by its scheme, host, port and path, without a query.
- DeepSeek Harness's default `max_tokens`, the output limit of one response, is
  163840 instead of 32768. At `reasoning_effort: max` a response could spend
  the whole 32768 tokens on reasoning; such a response ends the session in an
  error, and repeated ones end a `limits` run.
- A Claude Code session that cannot sign in fails its task with the CLI's own
  message and the login the session used, instead of `exited with code 1`, and
  `make docker-check-agents` prints which login a run will use
  (`claude_login=`): the long-lived token of `CLAUDE_CODE_OAUTH_TOKEN`, or a
  copy of the host's login files with the end of that sign-in. See
  [Agent logins in a run](../how-to/agents.md#agent-logins-in-a-run).
- On gfx950, worker containers set `HSA_ENABLE_IPC_MODE_LEGACY=1`, and the
  multi-GPU rank launcher applies the same default to its ranks. With the
  default socket IPC path of the MI355X image, two TP4 groups on one node could
  fail `hipIpcGetMemHandle` with `invalid argument`. That path names its sockets
  by the PID inside each container, and those names collide in the host network
  namespace that privileged workers share. The failed task was scored 0
  ([#166](https://github.com/AMD-AGI/AgentKernelArena/issues/166)). The legacy
  path needs the DKMS `amdgpu` driver; `AKA_HIP_IPC_LEGACY=0` or `1` overrides
  the default on any architecture. A failure to set up the ranks' peer memory
  now has failure kind `environment` instead of `execution_error`. See
  [the MI355X runtime guide](mi355x-runtime.md#known-issue-hip-ipc-sockets-across-host-network-workers).
- Worker containers of the Docker runner start with core dumps off
  (`--ulimit core=1` and `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`): a GPU fault in
  a candidate could write a core file of tens of gigabytes to the node's system
  disk.
- On the MI355X image, `rocprofv3` now works for agents as it does for the
  framework. The runner's wrapper around the ROCm SDK core profiler is mounted
  read-only at `/opt/aka-runtime-bin` and stays first on `PATH`; before, an
  agent's `PATH` put the image's own entry point first, which aborts when it is
  given a workload, and a confined agent could not open the wrapper at all.
- A confined agent can use `/dev/shm`, as the [agent sandbox](../how-to/agents.md#agent-sandbox)
  documents. The sandbox's exclusion of `/dev` had also dropped it, so POSIX
  shared memory and semaphores were denied: `rocm-smi` failed with
  `shm_open: Permission denied`, and Python `multiprocessing` queues and
  PyTorch DataLoader workers raised `PermissionError`. The rest of `/dev` stays
  closed apart from the terminal, null/random and GPU device nodes.
- A confined agent gets `TMPDIR` set to a directory it can write (`/tmp` unless
  the caller names another one it may write), so programs that would create
  temporary files in `/var/tmp`, such as SQLite, no longer fail there.
- The Docker runner normalizes the agent template it reads from a run config
  as the agent registry does, to lower case with `-` as `_`, and looks for a
  run's workspace directory under the registry's name of the agent. A parallel
  `--resume-latest` of a config that selects GEAK or Forge by an alias
  (`geak_v4`, `forge_operator2flydsl`) looked in a directory named after the
  alias and found no run. As before, the runner reads the template from a
  block-style `template:` line.
- The Codex launcher asks for full access with two configuration overrides
  (`sandbox_mode="danger-full-access"`, `approval_policy="on-request"`) in place
  of `--dangerously-bypass-approvals-and-sandbox`. The flag also sets the
  approval policy to `never`. An account whose managed requirements forbid that
  policy had every command of the agent rejected, so a run ended without the
  agent having done anything. The agent's access in the container is the same
  as before: full access, without a sandbox of the CLI's own
  ([Invocation and failure contract](agent-model-defaults.md#invocation-and-failure-contract)).

### Upgrade notes

- Scores are not comparable with 1.0.0. Kernel tasks are scored by roofline
  progress instead of `max(0, 1 - 1.05 / speedup)`, the prompt changed (no
  web, revised guides, no roofline times in the task text), and under `limits`
  the agent decides when to stop. Run both arms of a comparison on 2.0.0; to
  reproduce a 1.0.0 result, check out `v1.0.0`. `speedup_ratio` and the timing
  fields keep their meaning.
- Sanitizer decisions are not comparable with 1.0.0. The default tools changed
  (a newer rocJITsu race detector that now checks every language, Volta, a
  newer Waitcheck), and so did the gate's comparison with the baseline. The
  tool images are rebuilt on first use, because their label covers
  `src/eval_tools`. Evaluate a 1.0.0 candidate again before you compare gate
  outcomes.
- Within 2.0.0, compare runs only when they agree in budget mode and limits,
  `gpu_sharing.agents_per_gpu`, target languages, task packages, roofline
  versions and candidate source policy. `compare_runs.py` checks these and
  marks no line as better or worse when they differ.
- Replace `agent.budget_mode: time` with `limits`: a run config with `time` is
  refused. A `limits` run that names no limit gets the standard ones (8 hours
  of agent time and 5 million output tokens for a kernel task). `iterations`
  stays the default.
- Workspaces of 1.0.0 runs do not resume: the workspace's `config.yaml` names
  the roofline's version instead of the roofline, and a task resumed with
  another budget mode or other limits is refused.
- Earlier QA reports are stale: `roofline.json` changed every kernel task's
  package digest. A new kernel task needs a
  [`roofline.json`](../how-to/add-task.md#rooflinejson) with exactly its
  performance cases.
- Post-process the reports of a run made before this release again before
  you compare it with `compare_runs.py`: such a report names no package,
  roofline version or source policy per result, and the tool gives no verdict
  without them.
- A run no longer gets the host's `~/.claude`, `~/.codex`, `~/.cursor` and
  `~/.config/cursor` directories, only the login and configuration files of
  the selected CLI. Host instruction files, skills, plugins, sessions and
  memory do not reach a run, and the runner stops before a container starts
  when the login files are missing. Hooks, MCP servers and environment entries
  in `settings.json` or `config.toml` still reach every task, so keep those
  files minimal on a benchmark host.
- The prompt's hardware and language files moved from
  `src/prompts/cheatsheet/` to `src/prompts/guides/`
  (`default_guides.yaml`, `<language>_guide.md`). Run configurations are
  unaffected; update a fork that edits or reads these files.
- The Cursor integration's default model is `grok-4.7-xhigh`. Set
  `agent.model: composer-2.5` to keep the earlier default. DeepSeek Harness's
  default `max_tokens` is 163840.
- On gfx950, worker containers use the legacy HIP IPC path, which needs the
  DKMS `amdgpu` driver; `AKA_HIP_IPC_LEGACY=0` selects the socket path. Worker
  containers also start with core dumps off.
- Results of `triton/gemm/ff_a16w16_fused_gated/bf16_silu_h4096_i14336`,
  `triton/sampling/apply_penalties/f32_v151936` and
  `flydsl/attention/paged_attention_decode_swa/fp8kv_q16_kv1_d128_p1024_w256`
  are not comparable with 1.0.0 beyond the score change: their checks, inputs
  or baseline changed.

### Known limitations

- Every shipped kernel task declares `gfx950`, and every `roofline.json` holds
  MI355X times. A run on MI300X, MI325X, RDNA4 or the W7900 skips the tasks,
  a task evaluated on another architecture than its roofline's keeps the
  speedup score, and all languages are verified only on MI355X.
- A roofline estimate is a model of what a well-built kernel reaches, not a
  measurement, and no roofline model has been reviewed yet. In the runs made
  for this release, a candidate reached or passed the estimate of at least one
  case on about a quarter of the single-GPU tasks, and a few percent of the
  tasks reached a score of 1. Such a case counts as 1, so these tasks separate
  strong agents less than the others.
- Hiding the roofline is not a security boundary. Task READMEs still state the
  work of a case (bytes and operations), an agent outside the
  [agent sandbox](../how-to/agents.md#agent-sandbox) can read the task package
  in the checkout, and the candidate's instructions describe the score's form.
- Working without the web is a prompt rule. The Claude Code, Codex and Qwen
  Code launchers switch off the CLI's own web tools; Cursor Agent and DeepSeek
  Harness have no such switch, and a command in any agent's shell can still
  reach the network.
- Tokens are counted as each provider reports them, so an output-token limit
  is not the same amount of text for every model. Token use that no source
  reported is shown as unknown.
- Multi-GPU tasks, serving tasks and the GEAK, Forge, Grok Build and QA
  auditor agents cannot share a GPU: a run that selects them with a
  `gpu_sharing` section fails when it starts. An agent on a shared GPU waits
  at times; the wait is not agent time, but the run takes longer on the
  clock.
- Grok Build has not run a model session: the integration was checked up to
  the start of a session only, and it supports `iterations` mode alone.
- The harness guard's count of runtime-patching sites is a check on attribute
  chains written out in one statement, not a sandbox. `harness_policies` names
  the policy a session began under: a session resumed under a later framework
  is checked by that framework's rules and still lists the earlier policy.
- The `baseline_relative` bound can refuse an implementation that is closer to
  the float64 reference than the baseline. Where a baseline rounds
  intermediates to bfloat16 or FP8 at several places, a candidate passes only
  if it rounds at the same places or at none of them
  ([#178](https://github.com/AMD-AGI/AgentKernelArena/issues/178)). Known on
  the `gdn_prefill` and `gdn_fused_decode` tasks and on
  `triton/attention/mla_prefill/fp8kv_h12_lora512_rope64_p1`.
- A comparison declares one `max_violation_fraction` for all cases of an
  output. On `triton/gemm/ff_a16w16_fused_gated/bf16_silu_h4096_i14336` the
  fraction that admits one element of the smallest case admits 262 of the
  largest.
- The end-to-end serving tasks keep schema v2 and the speedup score, and need
  a prepared runtime binding, GPU groups and evaluation budget. A catalog
  entry does not establish GPU qualification.
- The MI355X image's hipBLASLt has bfloat16/float16 GEMM kernels that return
  wrong results at a few exact sizes
  ([rocm-libraries#14129](https://github.com/ROCm/rocm-libraries/issues/14129)).
  Kernel-task references compute their products in float64, no task case uses
  an affected size, and the serving tasks run in ROCm 7.2.0 images. See the
  [MI355X runtime guide](mi355x-runtime.md#known-issue-hipblaslt-bfloat16float16-gemm-kernels).
- The default sanitizers record every multi-GPU task as `unsupported`. GPU ASan
  needs a bare-metal host and stays opt-in, and TileLens checks only Triton
  kernels. Evaluation-tool sidecars run only on `gfx950`.
- A rocJITsu replay counts only when it reproduced every output byte the GPU
  wrote. In a trial run on MI355X, 27 of 28 replayed kernels that use MFMA
  instructions had differing outputs, so the races rocJITsu reports in such
  kernels are listed but do not block; Volta and Waitcheck still check them.
- The gate's comparison with the baseline has known limits in both directions
  ([Gate and signal roles](../how-to/use-evaluation-tools.md#gate-and-signal-roles)).
  For example, a candidate that repeats the baseline's code, such as an
  unrolled loop, has more findings of the pattern than the baseline and is
  blocked, and one that gives the kernel another name is blocked on the
  hazards the baseline has in it.
- The agent sandbox covers Claude Code, Codex, Cursor, DeepSeek Harness and
  Qwen Code on single-GPU kernel tasks. GEAK, Forge, Grok Build, serving tasks
  and multi-GPU tasks run unconfined. The privileged worker containers are not
  a security boundary.
- Forge searches weighted tasks by the geometric mean, while Arena scores them
  by the serving-weighted speedup.
- The largest cases of a few tasks use most of an MI355X's memory. `rms_norm`
  `bf16_h8192` case `t204800` peaks at about 261 GiB of the GPU's 288 GiB, so
  another process on the same GPU can make it run out of memory before the
  agent starts.
- Numerical checks and semantic review have finite coverage and do not prove
  the absence of every invalid implementation.
- AgentKernelArena supplies the environment and reward signals; it does not
  include an RL trainer, replay buffer or policy-update loop.

## AgentKernelArena 1.0.0

AgentKernelArena 1.0.0 rebuilds the kernel suite on schema-v3 tasks. Each task
is one operator in one production scenario, with a float64 PyTorch reference, a
vendored production baseline and production workloads, and the run chooses the
implementation language. Scoring changes with the suite: amortized cold-cache
timing for single-GPU tasks, an interleaved baseline remeasurement and
optional production case weights. Sanitizers run by default, and optimizing agents run in a Landlock
sandbox. Scores are not comparable with 0.4.0.

### Release highlights

#### Schema-v3 kernel tasks

- Kernel tasks are schema v3: one operator in one scenario at
  `tasks/<baseline_language>/<category>/<operator>/<scenario>/`, with an
  interface (`task.yaml`), a float64 PyTorch reference, a vendored baseline with
  provenance, and workloads taken from production use. The first directory is
  the baseline's language; `"*/<category>"` selects a category across them. A
  task names no implementation language: the run's `target_language`
  (`triton`, `gluon`, `hip`, `flydsl` or `asm`, with per-task
  `{path, target_language}` overrides) selects it, and every language is scored
  against the same baseline. See
  [Task definition, schema, and authoring](../how-to/add-task.md).
- 1.0.0 ships 404 kernel tasks covering 257 operators in 16 categories, with
  baselines vendored from vLLM, SGLang, sgl-amd-mono, AITER and FlyDSL (278
  Triton, 76 FlyDSL, 38 HIP, 7 Gluon, 4 assembly and one TileLang), plus the 52
  end-to-end serving tasks. Each kernel task passed the QA auditor on MI355X
  when it was added. Under the timing below, every kernel task was measured on
  MI355X as the baseline and as an exact-copy candidate. No QA reports under
  rubric `2026-12-01.2` exist yet.
- 53 tasks from production kernels add 28 operators and the first Gluon
  baselines: convolution (conv2d, conv3d), attention backward, HSTU,
  sliding-window and sparse MLA attention, fused GEMM epilogues (gated,
  split-and-concatenate, multiply-add, quantize), batched and grouped GEMM, MLA
  and paged-attention decode, KV-cache fusions, and gated-delta-net
  state-space kernels.
- 21 tasks vendor the sgl-amd-mono SGLang plugin's persistent FlyDSL
  monokernels (DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5.3, GLM-5.3-Flash,
  Kimi-K3, Kimi-K3.1, MiniMax-M3, MiniMax-M3.1-Flash, Muse Spark,
  Qwen3.8-Flash-Next), with workloads derived from the AgentX agentic-coding
  traces. `flydsl/other/qwen38_flash_next_layers`, for example, is one launch of
  four whole decoder layers of a speculative-verify step.
- 14 of them are multi-GPU tasks: a `distributed` block in `task.yaml` runs one
  kernel call per rank on 4 or 8 GPUs with framework-owned symmetric peer
  memory, checks every rank against its part of the reference and times the
  slowest rank of each sample. A device barrier right before every start event
  starts the ranks together, so a rank's time does not include waiting for a
  late peer. See [Multi-GPU tasks](../how-to/add-task.md#multi-gpu-tasks).
- Assembly is a target and baseline language. An `asm` candidate writes AMDGPU
  assembly in `.s` files and launches it from `solution/kernel.py` through the
  evaluator's `aka_asm` helper, which assembles each file with the image's ROCm
  toolchain in a private directory and launches it on the current stream. A task
  can vendor an assembly baseline as code objects pinned by SHA-256. Four
  `tasks/asm/` scenarios vendor AITER's assembly GEMM and top-k softmax kernels.
  See [Select the target language](../how-to/run-evaluation.md#select-the-target-language).
- A model-specialized task whose production range spans less than 100× may use
  that range with recorded evidence (`performance_span: {policy:
  production_range}`); the QA auditor reports it and times the nearest
  production shape outside a narrowed range.

#### Correctness, timing and scoring

- Correctness compares every output with the float64 reference. The default
  `baseline_relative` bound allows twice the baseline's own error (or its
  per-row RMS over the row's nonzero elements) plus one output rounding, and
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
  See [Performance measurement methodology](benchmark-methodology.md).
- A schema-v3 task can instead give each performance case a `weight`, how
  often it runs in a recorded production workload. Its speedup is then the
  serving-weighted speedup, `Σ wᵢ·t_baselineᵢ / Σ wᵢ·t_candidateᵢ`, so a win on
  a rare shape cannot hide a loss on a frequent one. A weighted task records
  `weight_provenance` with at least 0.8 coverage of the recorded GPU time. See
  [Case weights](../how-to/add-task.md#case-weights).
- Nine operators (11 scenarios) carry AgentX weights: FlyDSL `gemm_a16w16`
  `n5120_k2880` (GPT-OSS-120B), Gluon `gemm_a8w8_blockscale` `n7168_k2048` and
  Triton `fused_moe_fp8_blockscale` (DeepSeek-V3), Triton `fused_moe_mxfp4`
  (GLM-5.2-MXFP4), FlyDSL `causal_conv1d_fwd`, `gdn_chunk_fwd_h` and
  `gdn_fused_recurrent_decode` (Qwen3-Next-80B-A3B), FlyDSL
  `paged_attention_decode` `fp8kv_pertensor_q8_kv1_d128_p1024`
  (Qwen3-235B-A22B), and the three Triton `flash_mla_sparse_decode_fp8`
  scenarios (DeepSeek-V4-Flash).
- `task_result.yaml` of a schema-v3 task records `case_weights` and
  `interleaved_rounds`, the per-round case times whose means are scored, so the
  task value can be reproduced from the file alone.

#### Benchmark integrity

- The `qa_auditor` agent replaces `task_validator`. It reports itemized
  blocking and warning findings and writes `qa_report.yaml` and a
  `qa_summary.json`. A model-review finding becomes blocking only through a
  counterexample the framework reproduces twice. Seven known-wrong control
  implementations must fail correctness, and a float32 evaluation of the
  reference is checked against each task's bound. See
  [Audit tasks with the QA auditor](../how-to/qa-auditor.md).
- A run configuration without an `evaluation_tools` section runs sanitizers on
  every schema-v3 kernel task on MI355X, for any target language and with no
  task configuration: a page-fault guard (correctness with the caching
  allocators off), PyTorch CSAN, TileLens, rocJITsu Waitcheck, the rocJITsu race
  detector and Triton FpSan. Under the new `gated` policy a definite finding
  that the task's baseline does not share blocks performance credit; FpSan only
  reports; and an unsupported, failed or inconclusive tool run is recorded and
  never counts as clean. `evaluation_tools: false` disables the stage. See
  [Default sanitizers](../how-to/use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks).
- The evaluator records the identity of its timing and judging objects (its own
  modules, the timing helper, and the PyTorch, CUDA-event, graph and interpreter
  bindings it relies on) before candidate code is imported, and checks them
  after every candidate call and timing sample. A candidate that rebinds one
  fails the action as `harness_tampering`. The HIP audit rejects ATen operator
  and backend headers and backend operator calls such as `at::cuda::mm_out`,
  which reach library kernels without passing the PyTorch dispatcher.
- The final evaluation compiles into new private build caches (Triton, PyTorch
  extensions, TorchInductor, the HIP kernel cache, MIOpen, the AITER JIT
  directory, the FlyDSL caches and Python bytecode), so an artifact planted in a
  shared cache or a workspace `__pycache__` is never loaded.

#### Agents and runtime

- Optimizing agents run confined to their task workspace with Linux Landlock by
  default (`agent_sandbox: auto`). A confined agent cannot read or change
  framework code, task packages or other workspaces. Every confined launch is
  attested, and `task_result.yaml` records why a launch ran unconfined.
  `agent_sandbox: landlock` refuses what it cannot confine, and `none` turns the
  sandbox off. See [Agent sandbox](../how-to/agents.md#agent-sandbox).
- `make docker-run` gives agents a private HOME in the container, as
  `make docker-parallel-run` already did. The agents' configuration is mounted
  read-only and copied in, so an agent can no longer change the host's
  `~/.claude`, `~/.codex` or Cursor configuration.
- The `eval_only` agent evaluates implementation files you already have,
  without a model or credentials. It installs
  `<source_dir>/<task_id>/<editable path>` files into each task workspace and
  refuses files outside the task's editable paths. See
  [Evaluate a given implementation](../how-to/evaluate-solution.md).
- The Forge adapter works with the current KernelForge engine. It passes the
  task's new-file paths and the geometric case aggregate to `forge-loop`, lets a
  run set the engine's `lanes`, and runs `asm` targets on KernelForge's assembly
  backend. See the
  [Forge guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/forge/README.md).
- `target_gpu_model: W7900` selects the Radeon PRO W7900 (`gfx1100`) on the
  RDNA4 image. Every visible GPU must report `gfx1100` and a W7900 marketing
  name; other `gfx1100` boards are refused before a run directory is created.
  W7900 prompts use RDNA3 guides.

#### Task authoring and analysis tools

- `python3 -m src.tools.agentx_workloads` derives weighted performance cases
  from the AgentX agentic serving corpus: `capture` serves a model with SGLang
  and records steady-state profiler windows, `census` lists every kernel's
  shapes, calls and GPU time, and `propose` writes a task's `workloads.json`.
  See [Derive task workloads from AgentX traces](../how-to/agentx-workloads.md).
- `python3 -m src.roofline` computes a lower bound on the time of every
  schema-v3 performance case from MI355X datasheet peaks, and `join` and
  `report` compare floors with baseline and candidate times and flag candidates
  that beat a floor. See [Estimate roofline floors](../how-to/roofline-floors.md).
- The repository has a `CITATION.cff` (GitHub's **Cite this repository**) and
  lists its maintainers in the README.

### Upgrade notes

- Scores are not comparable with 0.4.0: the kernel tasks, the timing method,
  the case aggregate of weighted tasks and the final remeasurement all changed.
  Recompute both arms rather than relabeling historical results. To reproduce a
  0.4.0 result, check out `v0.4.0`.
- The earlier task families (`triton2triton`, `hip2hip`, `torch2hip`,
  `triton2flydsl`, `torch2flydsl`, `flydsl2flydsl`, `Aiter-task`,
  `Aiter-task-mi300`, `image_kernel`) are removed with no compatibility layer.
  Replace their selectors in custom run configs with schema-v3 task paths.
- Every kernel task needs a `target_language`, set for the run or per task. A
  kernel task without one fails task discovery, and a task selected twice with
  different languages is rejected. The end-to-end serving tasks ignore it.
- Custom kernel tasks must use schema v3 (`task.yaml`). Schema-v2
  `config.yaml` remains only for the end-to-end serving tasks under
  `tasks/e2e/`.
- Use the `qa_auditor` agent instead of `task_validator`. Task PRs need a
  framework-finalized `qa_report.yaml` with `status: PASS`. QA reports from an
  earlier rubric version are stale.
- On MI355X, runs now start the default sanitizers. The first run builds the
  sidecar images, which needs network access, and the sanitizer stage adds
  evaluation time. Set `evaluation_tools: false` to run without it.
- With the default `agent_sandbox: auto`, agents can no longer read files
  outside their task workspace, such as other tasks or framework source. The
  sandbox applies only when the run directory is inside the checkout. Set
  `agent_sandbox: none` to restore the previous behavior.
- Logins an agent refreshes during a serial or parallel Docker run are not
  written back to the host.
- `flash_mla_sparse_decode_fp8` no longer takes `sm_scale`: the softmax scale is
  fixed at DeepSeek-V4's `512 ** -0.5`, the former default. Candidates written
  for the old interface must drop the argument. The weighted scenarios have new
  workloads, and their earlier performance cases are correctness-only.

### Known limitations

- Every shipped kernel task declares `gfx950`. A run on MI300X, MI325X, RDNA4 or
  the W7900 skips them, and all five languages are verified only on MI355X.
- The end-to-end serving tasks keep schema v2 and need a prepared runtime
  binding, GPU groups and evaluation budget. A catalog entry does not establish
  GPU qualification.
- The MI355X image's hipBLASLt has bfloat16/float16 GEMM kernels that return
  wrong results at a few exact sizes
  ([rocm-libraries#14129](https://github.com/ROCm/rocm-libraries/issues/14129)).
  Kernel-task references compute their products in float64, no task case uses
  an affected size, and the serving tasks run in ROCm 7.2.0 images. See the
  [MI355X runtime guide](mi355x-runtime.md#known-issue-hipblaslt-bfloat16float16-gemm-kernels).
- The default sanitizers record every multi-GPU task as `unsupported`. GPU ASan
  needs a bare-metal host and stays opt-in; TileLens does not support Gluon; an
  `asm` candidate gets only the page-fault guard, CSAN and Waitcheck.
  Evaluation-tool sidecars run only on `gfx950`.
- The agent sandbox covers Claude Code, Codex, Cursor and DeepSeek Harness on
  single-GPU kernel tasks. Other agents, serving tasks and multi-GPU tasks run
  unconfined. Tasks in one Docker container share its private HOME. The
  privileged worker containers are not a security boundary.
- Forge searches weighted tasks by the geometric mean, while Arena scores them
  by the serving-weighted speedup.
- No roofline model has been reviewed yet, so no floor is `verified`.
- The largest cases of a few tasks use most of an MI355X's memory. Under the
  amortized timing, `rms_norm` `bf16_h8192` case `t204800` peaks at about
  261 GiB of the GPU's 288 GiB (253 GiB with single-call timing), so another
  process on the same GPU can make it run out of memory before the agent
  starts.
- Numerical checks and semantic review have finite coverage and do not prove
  the absence of every invalid implementation.
- AgentKernelArena supplies the environment and reward signals; it does not
  include an RL trainer, replay buffer or policy-update loop.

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
