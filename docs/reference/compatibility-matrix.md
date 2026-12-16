---
myst:
    html_meta:
        "description": "Supported and tested hardware, Docker images, software versions, agent CLIs, and model providers for AgentKernelArena."
        "keywords": "AgentKernelArena, compatibility matrix, Docker, SGLang, ROCm, AMD Instinct, Python, PyTorch, GPU, agents, model providers"
---

# AgentKernelArena compatibility matrix

Supported and tested hardware, Docker images, software versions, agent CLIs, and model providers for AgentKernelArena.

## Hardware requirements

The following hardware configurations are supported and tested.

| AMD GPU | ROCm version | Notes |
| --- | --- | --- |
| MI300X | 7.2 (Bundled in the selected SGLang image.) | `target_gpu_model: MI300X` |
| MI325X | 7.2 (Bundled in the selected SGLang image.) | `target_gpu_model: MI325X` |
| MI355X | 10.0 (Bundled in the selected SGLang image.) | `target_gpu_model: MI355X`. Known issue: some hipBLASLt bfloat16/float16 GEMM kernels in this image return wrong results ([rocm-libraries#14129](https://github.com/ROCm/rocm-libraries/issues/14129)). Kernel-task scoring does not reach them, and the end-to-end serving tasks run in their own ROCm 7.2.0 images. See the [MI355X runtime guide](mi355x-runtime.md#known-issue-hipblaslt-bfloat16float16-gemm-kernels). |
| RDNA4 (`gfx1201`, 16 GB tested) | Pinned in the [RDNA4 recipe](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/Dockerfile) | `target_gpu_model: RDNA4`; HIP/Triton task runtime checks, with limits in the [recipe guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md). |
| Radeon PRO W7900 and W7900 Dual Slot (`gfx1100`, 48 GB) | Pinned in the [RDNA4 recipe](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/Dockerfile) (same image) | `target_gpu_model: W7900`; every visible GPU must report `gfx1100` and one of the two W7900 marketing names. Other `gfx1100` boards (W7800, RX 7900 series) and `gfx1101`/`gfx1102` are refused. See the [recipe guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md). |

Model-specific prompt profiles and Claude quickstarts are also available for
MI300A (`gfx942`). This is configuration coverage; this change does not establish
physical MI300A GPU qualification. `MI300` remains a generic fallback and `MI325`
remains an alias for MI325X. Runtime routing shares the existing `gfx942` image;
individual task and runtime qualification still applies.

## Kernel languages

Schema-v3 kernel tasks are implemented in the language the run selects with
`target_language`. See [Run an experiment](../how-to/run-evaluation.md#select-the-target-language).

| Language | MI355X (`gfx950`) | Other architectures |
| --- | --- | --- |
| Triton | Verified | Implemented; not verified |
| Gluon | Verified | Implemented; not verified |
| HIP | Verified | Implemented; not verified |
| FlyDSL | Verified | Implemented; not verified |
| AMDGPU assembly (`asm`) | Verified | Implemented; not verified |

A task's `platform_support` can further restrict the architectures it runs on.
Report problems on an unverified architecture with the failing configuration.

## Software requirements

The following software versions are required or verified.

| Component | Version | Notes |
| --- | --- | --- |
| Linux | Ubuntu 22.04, Ubuntu 24.04 | |
| hipcc | Matches ROCm image | Required for `target_language: hip` and HIP baselines. |
| Profiler tools | Match runtime image | Smoke reports `rocprof-compute` and `rocprofv3` availability. Core graph/event timing needs neither; profiling runs can require specific binaries with `AKA_REQUIRED_PROFILERS`. Availability does not establish candidate analysis. See the [runtime guide](mi355x-runtime.md#sdk-and-profiling). |
| Docker | Current stable release | Required; serial experiments run through `make docker-run`; multi-GPU experiments run through `make docker-parallel-run`. |
| SGLang runtime image | `lmsysorg/sglang:v0.5.12-rocm720-mi30x` for `gfx942`; SGLang 0.5.20 / ROCm 10 for `gfx950` | The MI355X default is `lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69`. Override with `AKA_DOCKER_IMAGE`, `AKA_DOCKER_IMAGE_GFX942`, or `AKA_DOCKER_IMAGE_GFX950`. Task-specific runtime requirements still apply. |
| RDNA4 runtime image | [Versioned `rocm/vllm` base and layout adapter](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/Dockerfile) | Used for `gfx1201` and the Radeon PRO W7900 (`gfx1100`). Default image builds on first use if missing; `make docker-build-rdna4` prebuilds or rebuilds it. Image overrides, including `AKA_DOCKER_IMAGE_GFX1100`, disable automatic builds; see the [runtime guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md). |
| Python for GPU experiments | Provided by the qualified task runtime image | Task-specific qualification applies; older images do not support every retained task. |
| Python for the full repository CPU/source audit | CPython 3.12 | The complete source set requires 3.12 syntax, and migration AST fingerprints are pinned to this minor version. Use full Git history; see [contributor verification](https://github.com/AMD-AGI/AgentKernelArena/blob/main/CONTRIBUTING.md#testing-and-verification). |
| Node.js and npm | Node.js 22+ for Claude Code's npm installation and for Qwen Code; Node.js 24 for DeepSeek Harness | Required on the host for npm-installed agent CLIs; DeepSeek uses a dedicated prefix. |
| PyTorch | ROCm build bundled in the image | Provided by the selected runtime image. |
| Triton | Bundled with the image's ROCm PyTorch | Required for `target_language: triton` and `gluon` and for Triton baselines. |
| AITER | Source installation bundled in the pinned `gfx950` image | Required by AITER-backed task oracles and kernels. Distribution metadata alone may not identify a source installation; retain the image identity and materialized source hashes. |
| FlyDSL | `0.3.2` in the default `gfx950` image (or `make docker-setup-flydsl` when absent) | Required for `target_language: flydsl` and tasks with a FlyDSL baseline. |

## Evaluation-tool sidecars

The page-fault guard, PyTorch CSAN, TileLens, Triton FpSan, GPU ASan,
rocJITsu Race Detector, rocJITsu Waitcheck, rocJITsu ConSan, and HIP-FpSan
dependencies are kept out of the scoring image and installed in one isolated
sidecar image per tool. Enabling a tool does not install packages into the
scoring image or change its dependency versions.

On MI355X (`gfx950`), a run configuration without an `evaluation_tools`
section runs the default set on every schema-v3 kernel task: the page-fault
guard, PyTorch CSAN, TileLens, rocJITsu Waitcheck, the rocJITsu race detector
and Triton FpSan. The runner builds missing default images on first use. GPU
ASan and the other tools stay opt-in. See
[Default sanitizers](../how-to/use-evaluation-tools.md#default-sanitizers-for-schema-v3-tasks).

| GPU architecture | Sidecar status | Notes |
| --- | --- | --- |
| `gfx950` (MI355X) | Migration qualification incomplete, candidate-dependent | Five ROCm 10 runtime startup controls pass; GPU ASan safe probes fail on the tested hosts and remain unqualified. See the [runtime guide](mi355x-runtime.md). End-to-end readiness still depends on language, artifact, adapter, and candidate attestation. Waitcheck and ConSan are qualified only for explicitly configured advisory pilots. Trusted single-dispatch Triton/FlyDSL rocJITsu capsule replay is implemented, but automatic evaluator-owned capsule capture and binding to the correctness run remain advisory-only gaps. |
| `gfx942` (MI300X/MI325X) | Unverified | No equivalent image/adapter/positive-control qualification has completed; the host runner currently rejects evaluation-tool sidecars. |
| `gfx1201` (RDNA4) | Unverified | Runtime task checks do not qualify evaluation-tool sidecars; the host runner rejects them. |
| `gfx1100` (Radeon PRO W7900) | Unsupported | The integrations are qualified only for `gfx950`. The host runner rejects the sidecars, and `main.py` refuses a W7900 run config that enables `evaluation_tools` before creating a run directory. |

The runtime base digest and per-tool package/source locks are recorded in
`docker/eval-tools/images.lock.yaml`. See [Check kernels with evaluation
tools](../how-to/use-evaluation-tools.md#strict-support-matrix) for the strict
Triton, HIP, FlyDSL, AITER, rocBLAS, and RCCL matrix. Normal task compatibility
does not imply sanitizer coverage. Tool startup resolves both the selected
scoring-image reference and the pinned `gfx950` SGLang content-addressed
manifest reference to immutable local image IDs and requires those local IDs to
match. Aliases of that exact image are allowed, but rebuilt, upgraded, or
retagged images are rejected. The scoring container is launched by the verified
image ID.

## Agents

The following templates are selectable in the current `AgentType` registry. See
[Install AgentKernelArena](../install/install.md) and
[Configure agents and models](../how-to/agents.md) for setup instructions.

| Template | Runtime dependency |
| --- | --- |
| `cursor` | Cursor Agent CLI and host login state. |
| `grok_build` | Grok Build CLI (`grok`) and host login state, with an account the provider lets start Grok Build sessions. |
| `claude_code` | Native/local or npm-installed Claude Code CLI and host login state. |
| `codex` | Codex CLI and host login state. |
| `deepseek_harness` | Dedicated Node.js 24 prefix with the `dsh` version pinned in [agent_config.yaml](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/agent_config.yaml), plus `DEEPSEEK_API_KEY`; see [setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md). |
| `qwen_code` | Node.js 22+ prefix with the `qwen` version pinned in [agent_config.yaml](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/agent_config.yaml), plus a Chat Completions endpoint that serves the model (`QWEN_BASE_URL` or `agent.base_url`; `QWEN_API_KEY` only where the endpoint asks for a key); see [setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md). |
| `forge` | Pinned KernelForge engine and selected backend/provider, on schema-v3 tasks with target language `triton`, `gluon`, `hip`, `flydsl` or `asm` (`asm` runs on KernelForge's `assembly` backend and only optimizes a verified candidate that has `.s` sources; an unsupported language, baseline or starting state fails closed); see the [Forge guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/forge/README.md). |
| `geak` | Pinned GEAK checkout, Claude Code Workflow support and SDK, on schema-v3 tasks with target language `triton`, `gluon`, `hip` or `flydsl` (Gluon has not yet run through GEAK on a GPU); see the [GEAK guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/geak/README.md). |
| `geak_v4` | Registry alias for `geak`; uses the same launcher, configuration and Workflow runtime. |
| `forge_operator2flydsl` | Compatibility name for `forge`, using the same launcher and configuration. |
| `qa_auditor` | Model-review backend `claude_code` or `codex` (or `none` for deterministic checks only), with defaults in `agents/qa_auditor/agent_config.yaml` and run-level `agent` overrides. See [QA auditor](../how-to/qa-auditor.md). |
| `eval_only` | None: installs the implementation files under `source_dir` and runs no model or credentials. See [Evaluate a given implementation](../how-to/evaluate-solution.md). |

Selectable names are defined in [the registry](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/module_registration.py).
This dependency list does not assert that every agent/model/task combination
has completed qualification.

DeepSeek Harness qualification is recorded in
[PR #111](https://github.com/AMD-AGI/AgentKernelArena/pull/111), including the
SIKL FlyDSL GEMM and HIP quantization image tasks (historical task identities, since
replaced by schema-v3 packages) on MI355X through Slurm and Docker. Results apply
to the recorded task, candidate, and runtime; earlier HIP GELU and Triton RMSNorm
observations predate that rebase.
Its MI300 example, RDNA4 execution, and multi-GPU scheduling have not yet been
validated on hardware.

Qwen Code has no recorded qualification yet: its integration is covered by
offline tests with a fake CLI, and no run with the real CLI or on GPU hardware
has been recorded.

## Model providers

Model/provider support and run-level overrides are integration-specific; there
is no shared top-level provider field.

For supported providers, model selection and custom endpoint settings, use the
[selected integration's configuration guide](../how-to/agents.md) and its
`agents/<agent_name>/agent_config.yaml`. Provider configuration remains local
to that integration.
