.. meta::
   :description: Learn how AgentKernelArena serves as an RL environment and supports controlled A/B experiments for GPU kernel agents.
   :keywords: AgentKernelArena, A/B testing, agent reinforcement learning, GPU kernel optimization, AI agents, ROCm, HIP, Triton, AMD

*************************
What is AgentKernelArena?
*************************

AgentKernelArena provides real GPU optimization tasks and independently
evaluated reward signals for developing and benchmarking kernel agents.
External reinforcement-learning systems can consume the structured task
outcomes and final score. Matched runs compare agents, policy checkpoints,
models, prompts or tools under the same task and evaluation conditions.

The platform supplies isolated environments and reward signals. It does not
currently include an RL trainer, replay buffer, or policy-update loop.

The AgentKernelArena source code is hosted in the
`AMD-AGI/AgentKernelArena <https://github.com/AMD-AGI/AgentKernelArena>`_ GitHub
repository.

What AgentKernelArena does
==========================

AgentKernelArena runs one agent configuration per experiment. To test a change,
run the same task set as a baseline and treatment while holding the hardware,
workspace setup, and evaluation rules constant. Each task executes in an
isolated, timestamped workspace and follows the same outcome pipeline:

* **Compile**: Build the agent's kernel and confirm it compiles cleanly.
* **Validate**: Run the task's correctness check against a reference.
* **Benchmark**: Measure cold-cache CUDA-graph GPU time (kernel tasks, with the
  baseline remeasured next to the candidate and each performance case scored
  by its progress toward the task's roofline) or fixed-workload model
  throughput against an independently preserved performance baseline.
* **Reward**: Write structured outcomes and a bounded performance score. The
  correctness reference and performance baseline have separate roles.

Key features
============

AgentKernelArena includes the following key features.

* **Controlled A/B testing**: Compare a baseline with a treatment that changes a
  model, prompt, MCP server, skill, tool, memory strategy, or agent policy.
* **RL environment**: Export compilation and correctness results, timing,
  speedup, and a bounded reward score for external reinforcement-learning
  systems.
* **Roofline-progress score**: A kernel task's score is the candidate's
  progress from the baseline toward a roofline, the time a well-built kernel
  should reach on the target GPU, so tasks with little room and tasks with
  much room are scored on one scale. The agent is told how the score works and
  is not given the times.
* **Agent budgets**: With ``budget_mode: limits`` the agent decides when it is
  done, within limits of agent time and model output that are the same for
  every agent and model. See :doc:`the agent guide <how-to/agents>`.
* **Agent integrations**: CLI integrations include Cursor, Claude Code, Codex,
  DeepSeek Harness and Qwen Code. GEAK and KernelForge have separate setup requirements. The
  ``eval_only`` agent evaluates existing implementation files without a model.
  See :doc:`the agent guide <how-to/agents>` for selectable templates and
  support boundaries.
* **Docker-first runtime**: Experiments execute inside pinned ROCm/SGLang
  Docker images selected from the target GPU architecture.
* **Kernel tasks**: Each task is one operator in one scenario, organized as
  ``tasks/<baseline_language>/<category>/<operator>/<scenario>/`` with an
  interface, a PyTorch reference, a vendored baseline and production
  workloads. The first directory is the baseline's language, which is eager
  PyTorch where no production kernel exists. Tasks name no
  implementation language: the run's ``target_language`` (Triton, Gluon, HIP,
  FlyDSL or AMDGPU assembly; per-task overrides allowed) selects it, and every
  language is scored against the same baseline. All five languages are
  verified on MI355X; other architectures are implemented but unverified.
  Task selectors are paths relative to ``tasks/``; the
  :doc:`task contract <how-to/add-task>` defines behavior.
* **End-to-end tasks**: Rewrite kernel implementations and fuse compute across
  a model's declared source trees. Weights, precision, TP/EP/PP, serving flags
  and workload settings remain fixed. The Magpie catalog provides one task
  directory per text, multimodal or AgentX recipe. Runtime binding and GPU
  qualification are required separately; see :doc:`how-to/e2e-kernel-tasks`.
* **Objective metrics**: Automated compilation, correctness, and real GPU
  performance speedups.
* **Performance timing provenance**: Timing method metadata is recorded for
  baseline and optimized runs so mixed-method comparisons are visible.
* **Workspace isolation**: Each task runs in its own timestamped workspace for
  reproducibility.
* **Agent sandbox**: By default, optimizing agents run under a Linux Landlock
  sandbox confined to their task workspace, and every confined launch is
  attested. See :doc:`the agent guide <how-to/agents>`.
* **Default sanitizers**: On MI355X, sanitizers check every schema-v3 kernel
  task's candidate after correctness. A definite finding that the baseline
  does not share blocks performance credit. See
  :doc:`how-to/use-evaluation-tools`.
* **Multi-GPU parallel runs**: Start Docker workers with one GPU or a declared
  GPU group, then distribute tasks through a shared queue. Several agents can
  share one GPU; see :doc:`how-to/parallel-run`.
* **QA auditor**: The :doc:`qa_auditor <how-to/qa-auditor>` agent audits tasks
  with deterministic checks, a control suite of known-wrong implementations and
  an optional model review. Findings are itemized as blocking or warning; a
  model opinion becomes blocking only through a counterexample the framework
  reproduces. Its framework-finalized ``qa_report.yaml`` gates tasks before
  they are used in shared experiments.
* **Task repair**: The :doc:`quality loop <how-to/quality-loop>` supports bounded
  repairs, fresh audits and independent review. Its repair-only mode
  preserves the scored contract and does not report repairs as speedups.
* **Held-out evaluation**: Re-evaluate supported kernels on unseen shapes and
  quantify generalization regressions. This is a separate post-run workflow;
  see :doc:`how-to/held-out-evaluation`.

The score lies in ``[0, 1]``. A kernel task is scored by its progress toward
the roofline, less a 2% dead band. A task without a roofline, such as an
end-to-end serving task, keeps the speedup score, which requires more than
``1.05×`` speedup from a valid comparison. Compilation and correctness are
prerequisites, with no separate point bonuses. An agent completing its invocation, a candidate
passing correctness and a positive reward are distinct outcomes. See
:doc:`the configuration and scoring reference <reference/api-reference>`.

Task workspaces preserve reproducibility and separate concurrent runs. The
agent sandbox covers only some agents and tasks, and the privileged worker
containers are not a security boundary.

Use cases
=========

AgentKernelArena supports the following use cases.

* A/B test whether a model, prompt, MCP server, skill, tool, or policy improves
  outcomes under controlled conditions.
* Generate objective rewards for an external agent-RL or policy-search loop.
* Compare agent configurations while keeping tasks and evaluation rules fixed.
* Run large task suites faster by distributing tasks across all GPUs on a
  multi-GPU server.
* Curate and audit a high-quality, self-contained GPU kernel task suite.
