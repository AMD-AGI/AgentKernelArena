# MI355X runtime and compatibility

The MI355X default is the immutable SGLang 0.5.20 / ROCm 10 manifest
selected in [`docker_benchmark.sh`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/scripts/docker_benchmark.sh).
The `gfx942` and `gfx1201` defaults are unchanged. Explicit image overrides and
task-specific runtime requirements still apply. GPU ASan passes its safe and
out-of-bounds HIP, HIP-extension, Triton and Gluon probes with this image on
bare-metal MI355X hosts, under ordinary and hardened container flags. It fails
on virtualized MI355X hosts: there the GPU reports `xnack+` and pageable
memory access with `HSA_XNACK=1`, yet a kernel touching `malloc()` memory
faults, and so does the ASan runtime's heap-initialization kernel. GPU ASan is
therefore opt-in, for bare-metal hosts, and stays unavailable wherever its
startup controls fail. Earlier image qualifications do not qualify a changed
source/image combination.

All nine evaluation-tool runtimes use the same scoring base and distinct
`gfx950-rocm10` tags. The scoring-image verifier rejects mismatched images and
freezes accepted aliases to their local image IDs. See the maintained
[tool capability matrix](../how-to/use-evaluation-tools.md) for startup and
candidate-analysis boundaries. GPU ASan needs working GPU access to ordinary
host allocations; a successful build or an `HSA_XNACK=1` setting alone does not
establish that prerequisite. Required safe and known-bug probes remain mandatory.

Ordinary runs now propagate their selected image into materialization and session
identity. Start a fresh run after changing the image, including for workspaces
created before image identity was recorded. Custom mutable tags must be frozen
to a digest. Keep earlier artifacts and compare baseline and candidate within
the same runtime; do not treat an image change as a kernel optimization.

The new runtime contains Python 3.12, PyTorch 2.11, Triton 3.8 and FlyDSL 0.3.2.
ROCm SDK and HIP component versions are distinct. AITER is installed from source
without distribution metadata, so retain the image identity and materialized
source hashes. Image-acquired AITER trees can change even when task config and
candidate bytes do not. Tasks that require a vLLM installation still need their
explicitly documented runtime; the SGLang default does not provide it.

## Known issue: hipBLASLt bfloat16/float16 GEMM kernels

The image's hipBLASLt (`100401-8d1ae90e`, from ROCm/rocm-libraries `8d1ae90e`) has the race reported in
[rocm-libraries#14129](https://github.com/ROCm/rocm-libraries/issues/14129) and fixed by
[PR #14147](https://github.com/ROCm/rocm-libraries/pull/14147) (merge commit `46a10bc9cd28`), which postdates this build.
As of 2026-11-27, no ROCm (TheRock) release up to and including 10.2 contains the fix. Backport request:
[rocm-libraries#16919](https://github.com/ROCm/rocm-libraries/issues/16919).

- **Affected kernels:** bfloat16/float16 TN GEMMs with macro tile 256x160x64, the custom main-loop schedule (`_CMS_`
  in the kernel name) and DirectToLds loads (`DTLA1`/`DTLB1`). In the kernel's naming, Tensile's A is torch's `b` (the
  `[n, k]` weight) and Tensile's B is torch's `a` (the activations). The prologue's last prefetch of `a` can still be
  in flight when the main loop first reads it from LDS, so rows of the output tile use stale values.
- **Sizes the default heuristic sends to them (no TunableOp):** hipBLASLt's exact-size table for MI355X maps bfloat16
  (M, N, K) = (1280, 7680, 3840), (1919, 5120, 4096), (2056, 8192, 2048), (1792, 5120, 256) and (150000, 1024, 1024),
  and float16 (6144, 1536, 3072), to these kernels. At the first three, with two alternating input sets,
  `torch.matmul` returned wrong results in 13,818 of 13,824 calls in this image; the other three sizes were not run in
  this image. Other sizes use other kernels; PyTorch TunableOp can also select the affected kernels at other sizes.
- **Kernel tasks with kernel baselines are not affected.** For the 384 schema-v3 kernel tasks, a GPU scan of every
  reference at every case found only float64 matrix products, which PyTorch sends to rocBLAS, not hipBLASLt. The QA
  calibration probe evaluates references in float32, which selects none of the affected kernels. No task case has
  an affected size. Candidates cannot call library GEMMs, kernel-language baselines are vendored kernels, and
  AgentKernelArena does not enable TunableOp.
- **PyTorch baselines can be affected.** A PyTorch baseline (`baseline.language: pytorch`, or `pytorch_baseline/`
  beside a kernel baseline) runs its bfloat16/float16 matrix products eagerly, through hipBLASLt, so a product of
  one of the sizes above reaches the affected kernels. No check looks at GEMM sizes. What catches a wrong result
  is the output check of the baseline roles: every call of the baseline's correctness action, and every timed call
  of its performance action, is compared with the task's float64 reference. For an output with a
  `baseline_relative` bound that comparison is only the baseline sanity rule: finite values and an SQNR of at
  least `baseline_min_sqnr_db` (default 25 dB). For an output with any other bound it is that bound. A wrong
  result inside the bound passes: stale values in a few rows of the output can keep the SQNR above 25 dB, and
  under `baseline_relative` a baseline with a larger error also loosens every candidate's bound. When you write a
  PyTorch baseline, check its matrix products' (M, N, K) at every case against the sizes above. A caught failure
  fails a `baseline.language: pytorch` baseline's case; a `pytorch_baseline` failure only withdraws
  `pytorch_baseline_speedup` (see [PyTorch baselines](../how-to/add-task.md#pytorch-baselines)).
- **End-to-end serving tasks are not affected.** `qwen3_0_6b_sglang` and `qwen3_next_80b_sglang` run in their own
  locked ROCm 7.2.0 images (hipBLASLt `1.2.1.70200`), whose hipBLASLt library contains no kernel of the affected
  schedule. A Magpie catalog workload runs in the image its run config binds; a binding to an image with this
  hipBLASLt build could reach the affected kernels if a model GEMM has one of the sizes above.
- **Outside scoring:** a bfloat16/float16 `torch.matmul` or `F.linear` in this image (for example an agent's own test)
  can hit the affected kernels at the sizes above. Do not use a reduced-precision PyTorch GEMM as an oracle, and do
  not set `PYTORCH_TUNABLEOP_ENABLED` in this image.
- **Image update:** no qualifying release image exists yet. When one whose hipBLASLt contains PR #14147 is
  available, check the sizes above against a float64 reference before switching the `gfx950` default, then
  requalify as described in the last section of this guide. The
  [earlier runtime qualification record](runtime-upgrade-qualification.md) shows the procedure used for a previous
  image change.

## Known issue: HIP IPC sockets across host-network workers

The ROCr runtime in this image exports HIP IPC memory through a socket server by default. The server binds an
abstract Unix socket named `hsa<pid>`, where `<pid>` is the PID inside the process's PID namespace. Abstract sockets
are scoped to the network namespace. Privileged worker containers, and workers started with
`AKA_DOCKER_NETWORK=host`, share the host's network namespace while each has its own PID namespace; unprivileged
workers on Docker's default network each have their own network namespace. Two host-network workers on one node,
for example two TP4 groups of a parallel run, often spawn ranks with equal PIDs, and the second bind fails.
`hipIpcGetMemHandle` then reports `invalid argument`
([#166](https://github.com/AMD-AGI/AgentKernelArena/issues/166),
[ROCm/rocm-systems#16886](https://github.com/ROCm/rocm-systems/issues/16886)).

- **Runner setting:** on gfx950, where multi-GPU tasks run, every worker container sets
  `HSA_ENABLE_IPC_MODE_LEGACY=1`, which selects ROCr's legacy KFD IPC path; it binds no socket. Other architectures
  keep the image's default. `AKA_HIP_IPC_LEGACY=1` or `AKA_HIP_IPC_LEGACY=0` on the host sets the variable for every
  container of a run on any architecture. The multi-GPU rank launcher applies the legacy default to its ranks
  unless the variable is already set, so the evaluator does not depend on the runner for it and keeps a value the
  runner passes.
- **Driver requirement:** the legacy path exports memory through the KFD IPC ioctls of the DKMS `amdgpu` driver
  (`amdgpu-dkms`). The in-tree kernel driver does not have them, so with legacy IPC every `hipIpcGetMemHandle`
  fails there ([vllm-project/vllm#61055](https://github.com/vllm-project/vllm/issues/61055),
  [ROCm/rocm-systems#282](https://github.com/ROCm/rocm-systems/issues/282)). On a gfx950 host with the in-tree
  driver, set `AKA_HIP_IPC_LEGACY=0`, and do not run two host-network groups of multi-GPU tasks on one node.
- **Failure kind:** if the symmetric peer memory still cannot be set up, the action fails with failure kind
  `environment`. The ranks set up that memory before they load the action's baseline or candidate code.
- **Outside scoring:** an agent's own multi-process HIP IPC code (for example RCCL) in a worker inherits the
  container's setting. Socket-mode processes in host-network containers on one node can collide with each other;
  legacy-mode processes bind no socket.
- **Serving containers:** serving evaluation containers also use the host network and do not set the variable. Two
  TP4 serving groups on one node may collide in the same way; this has not been reproduced
  ([#171](https://github.com/AMD-AGI/AgentKernelArena/issues/171)).
- **Image update:** ROCr's default IPC mode has changed more than once upstream. Check this setting at every image
  change, and remove it once the image's ROCr no longer derives the socket name from the namespace PID alone
  (ROCm/rocm-systems#16886).

## SDK and profiling

The runner selects SDK core libraries before starting workloads and routes
`rocprofv3` through that same tree: the wrapper is mounted read-only at
`/opt/aka-runtime-bin`, which stays ahead of the image's own entry point on
`PATH` for the framework and for agents, confined ones included. Loading both the SDK developer and core copies
of COMGR can abort a Python workload with duplicate LLVM registration, including
when vLLM loads a PyTorch library before importing PyTorch. `rocprof-compute` is
optional and absent from the base image; profiler availability is separate from
successful trace/counter collection and from ordinary graph/event timing.
GEAK's SDK cache is separated by Python ABI to prevent reuse of Python 3.10
extension modules in Python 3.12.

## Tasks and analysis tools

FlyDSL tasks use task-local compatibility adapters for removed buffer/vector
APIs and retain their existing cases, numerical gates and timing contracts.
The gfx950 MLA decode path uses four waves per block to retain its two-stage
pipeline. The two-wave pipelined configuration produced incorrect results on
the new runtime; the four-wave configuration preserves asynchronous loads and
double-buffered shared memory.

The FP8 fused-MoE task exceeded its historical 1% numerical gate on both runtimes.
It now uses the maintainer-approved 1.3% gate and has been requalified against
that revised contract. This tolerance change is not a compiler accuracy fix.

Triton AOT extraction resolves named signature keys against function argument
names and rejects unrepresented global scratch. FlyDSL extraction accepts the
asynchronous launch form while rejecting additional launches. GPU ASan candidate
invocations use the same attested HIP/HSA and library paths as startup probes;
those paths cannot be supplied or overridden by task configuration.

Keep current validation reports, source/config fingerprints, scheduler outcomes
and old/new comparison data outside the repository. Report completed checks and
remaining limitations in the PR. Each changed task needs a fresh full
framework-finalized QA auditor `qa_report.yaml` with `status: PASS`; initial actions, CPU tests and interrupted
runs do not replace that requirement.
