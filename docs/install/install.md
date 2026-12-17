---
myst:
    html_meta:
        "description": "Install the Docker-first AgentKernelArena experimentation environment, pinned ROCm/SGLang images, and supported agent integrations."
        "keywords": "AgentKernelArena, install, Docker, ROCm, SGLang, AMD GPU, HIP, PyTorch, agent CLI"
---

# Install AgentKernelArena

AgentKernelArena runs controlled agent experiments against GPU kernel tasks on
an AMD GPU. Docker is the supported workflow: each experiment runs inside the
GPU-architecture-specific runtime image and bind-mounts the required local agent
CLI. Authentication uses the integration's host login state or provider environment
variables.

## Prerequisites

The following prerequisites are required before running AgentKernelArena.

- **Linux host with a supported AMDGPU kernel driver:** `/dev/kfd` and
  `/dev/dri` must be present. The runner also mounts `/dev/mem` when present.
- **Docker Engine:** the current user must be able to access the Docker daemon
  without `sudo`.
- **Runtime image:** `gfx942` uses
  `lmsysorg/sglang:v0.5.12-rocm720-mi30x`; `gfx950` uses
  the digest-pinned SGLang 0.5.20 / ROCm 10 image declared in
  [`docker_benchmark.sh`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/scripts/docker_benchmark.sh). The runner selects from
  `target_gpu_model` for experiment runs and from the visible host GPU for shell
  and smoke commands.
  For `gfx1201`, the runner automatically builds the default
  [RDNA4 runtime](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md) on first use if it is missing.
  `gfx1100` uses the same image, qualified only for the Radeon PRO W7900.
- **Git**
- **Node.js 22+ and npm**, when using the alternative npm installation of Claude
  Code or another npm-installed agent CLI. DeepSeek Harness uses a dedicated
  Node.js 24 prefix; see [its setup guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md).
  Qwen Code needs a Node.js 22+ prefix that holds its CLI; see
  [its setup guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md).
- The selected agent CLI installed and authenticated on the host. The Docker
  runner provisions only the configured agent for a normal run. Codex, Claude
  Code, Cursor Agent, Grok Build, DeepSeek Harness, and Qwen Code have host-CLI checks. See
  [Configure agents and models](../how-to/agents.md).

## Docker runner

From the repository root, use the Docker-first Makefile targets. The runner does
not copy credentials into an image; it mounts the selected integration's host
login state or forwards its provider environment variables.

An optional top-level `docker_image` string in a run YAML selects the image for
that run. Prefer an immutable `repository@sha256:...` reference. Image selection
uses this priority: `AKA_DOCKER_IMAGE`, `AKA_DOCKER_IMAGE_<ARCH>`, the config's
`docker_image`, then the architecture default. Experiment GPU architecture still
comes from `target_gpu_model` or `AKA_GPU_ARCH`; agent checks use the host GPU or
`AKA_GPU_ARCH`. Selecting an image does not change the architecture.
The setting applies to preflight, agent checks, serial runs, parallel workers,
and quality-loop runs. Shell and smoke commands use environment overrides and
architecture defaults because they do not select a run config. Config image
overrides also disable automatic RDNA4 builds. Invalid explicit values fail
before a container is launched.

A run config may pin its MI355X run to the tested ROCm 10 image with `docker_image`. The runner supplies writable
AITER/FlyDSL caches and AITER configuration storage for that image, which is also
the MI355X default. Other GPU architecture defaults are unchanged.

Start a separate run after changing images. Ordinary runs record the selected
image reference in materialization and baseline state, and resume rejects a
different runtime. Older workspaces without that image identity also require a
fresh run; their runtime cannot be verified retrospectively. Pin custom images
by digest when comparing experiments.
An image upgrade changes the compiler and runtime libraries as well as ROCm;
measure baseline and candidate in the same runtime and keep older results
associated with their original image.

To roll back, select `GFX950_V0514_IMMUTABLE_IMAGE` from the
[runner image definitions](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/scripts/docker_benchmark.sh) with
`docker_image` or `AKA_DOCKER_IMAGE`, and start a fresh run. Evaluation tools
also need the matching repository revision and sidecar set; the ROCm 10 tool
profile deliberately rejects the old scoring image.

The MI355X runner selects the SDK core libraries for workloads and routes
`rocprofv3` to that same installation used by PyTorch.
The image's original console entrypoint chooses a separate developer tree;
loading both trees in a Python workload can abort with duplicate LLVM option
registration. The wrapper preserves profiler arguments and GPU selection.
`rocprof-compute` is an optional package and is not bundled in this image; see
the [runtime guide](../reference/mi355x-runtime.md#sdk-and-profiling) for
SDK library selection and profiler availability boundaries.

Some image-backed tasks require a dedicated runtime, including tasks that
materialize vLLM source directories. Select their documented image explicitly
through the run config's `docker_image` field; the MI355X default does not supply
every task's external dependencies. Optional evaluation tools have their own
[scoring-image compatibility requirements](../how-to/use-evaluation-tools.md).

To reproduce a run on the previous MI355X runtime, explicitly select its digest:

```bash
AKA_DOCKER_IMAGE_GFX950=lmsysorg/sglang-rocm@sha256:b435b508b5aa696abb25c909341ce73e41574c4271cf716bed72418dcea86b78 \
  make docker-run CONFIG=example_configs/quickstart_claude_mi355x.yaml
```

```bash
git clone https://github.com/AMD-AGI/AgentKernelArena.git
cd AgentKernelArena

# Verify the container runtime and GPU.
make docker-smoke
```

Start an interactive shell in the same environment:

```bash
make docker-shell
```

On a Slurm/Spur cluster where the login node has no GPU or Docker daemon, use
the scheduler wrapper instead. It allocates the GPU node before invoking this
same Docker runtime. See [Run on Slurm/Spur GPU nodes](../how-to/slurm-run.md).

Install and authenticate the agent selected by your configuration before
starting an experiment; the next section covers the first-class host CLIs.

### RDNA4 (`gfx1201`)

The RDNA4 image normalizes the upstream Python and ROCm SDK paths so the same
runner can execute as the host user. On the GPU host, the first command builds
the default image if it is missing, then checks the runtime:

```bash
make docker-smoke
```

You can also start a task directly; its preflight prepares the same image.
After installing and authenticating Claude Code, use:

```bash
CONFIG_PATH=example_configs/quickstart_claude_rdna4.yaml
make docker-check-agents CONFIG="$CONFIG_PATH"
make docker-run CONFIG="$CONFIG_PATH"
```

Existing images are reused. `make docker-build-rdna4` remains available for
prebuilding or rebuilding after recipe changes. Explicit image overrides disable
automatic builds; see the runtime guide for custom image handling.

The smoke check requires `rocprofv3` on `gfx1201`; the CDNA profiler requirement
is unchanged. See the [image recipe and limitations](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md)
for its pinned base, non-root runtime layout, and task coverage. A successful
smoke establishes runtime availability, not support for every task or profiler
analysis of an optimized candidate.

### Radeon PRO W7900 (`gfx1100`)

The W7900 runs the RDNA4 image. `gfx1100` also names other boards, so `target_gpu_model: W7900` requires every visible GPU to
report the rocminfo marketing name `AMD Radeon Pro W7900` or
`AMD Radeon Pro W7900 Dual Slot`; anything else is refused before a run
directory is created. On a multi-GPU host, pin one board with
`AKA_VISIBLE_GPU`:

```bash
AKA_VISIBLE_GPU=0 make docker-smoke
CONFIG_PATH=example_configs/quickstart_claude_w7900.yaml
make docker-check-agents CONFIG="$CONFIG_PATH"
AKA_VISIBLE_GPU=0 make docker-run CONFIG="$CONFIG_PATH"
```

`make docker-build-rdna4` prebuilds or rebuilds the image. Evaluation-tool
sidecars are refused on `gfx1100`, and tasks whose `required_arch` excludes
`gfx1100` are skipped before workspace setup. Every shipped schema-v3 kernel
task currently declares `gfx950`, so select or locally adapt a task whose
`platform_support` includes `gfx1100`. See the [image recipe and limits](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docker/rdna4/README.md).

## Install agent CLIs

Install whichever agent you plan to run. Claude Code recommends its native
installer; npm is also supported by the Docker runner:

```bash
# Recommended native installation on Linux/macOS/WSL:
curl -fsSL https://claude.ai/install.sh | bash
claude --version

# Alternative npm installation (requires Node.js 22+):
# node --version
# npm --version
# npm install -g @anthropic-ai/claude-code

# Authenticate on the host after either installation, then exit Claude Code.
claude
claude auth status

# Alternatively, install Cursor Agent:
# make install-cursor-agent

# For Codex, follow its official CLI instructions and ensure `codex` is on PATH.
```

Installing an agent CLI is not enough: authenticate it on the host before an
agent check or experiment. The Docker runner supports both Claude Code's native
installation and its alternative npm installation. See the
[official Claude Code setup guide](https://code.claude.com/docs/en/installation)
for current installation alternatives.

For DeepSeek Harness, follow the [pinned CLI installation and API-key
setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md#install-and-configure). Its Node
prefix must contain both `bin/node` and `bin/dsh`; select that prefix with
`AKA_NODE_PREFIX` when necessary. Host `~/.dsh` state is not mounted.

For Qwen Code, follow the [pinned CLI installation and endpoint
setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md#install-and-configure). Its Node
prefix must contain both `bin/node` and `bin/qwen`; select that prefix with
`AKA_NODE_PREFIX` when necessary. Host `~/.qwen` state is not mounted.

Specialized integrations require additional runtime setup. Review
[GEAK](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/geak/README.md) or
[Forge](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/forge/README.md) before selecting one.

## Choose an example configuration

Choose the configuration that matches the physical GPU and installed agent.
The quickstart configurations each run one RMSNorm task with `target_language: triton`. The
shipped task declares `required_arch: [gfx950]`, so on other GPUs select a task whose
`platform_support` includes the architecture (languages are verified on MI355X only). For a
longer Cursor Agent run over a whole category, use
[`benchmark_cursor_mi355x.yaml`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/example_configs/benchmark_cursor_mi355x.yaml).

| Configuration | Purpose |
| --- | --- |
| `example_configs/quickstart_claude_mi300.yaml` | Generic MI300-series (`gfx942`) Claude Code RMSNorm task (Triton); inspect the physical model before tuning. |
| `example_configs/quickstart_claude_mi300x.yaml` | Claude Code RMSNorm task (Triton) with the MI300X hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi325x.yaml` | Claude Code RMSNorm task (Triton) with the MI325X hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi300a.yaml` | Claude Code RMSNorm task (Triton) with the MI300A hardware profile (`gfx942`). |
| `example_configs/quickstart_claude_mi355x.yaml` | First Claude Code run on MI355X (`gfx950`). |
| `example_configs/quickstart_claude_rdna4.yaml` | First Claude Code run on RDNA4 (`gfx1201`); builds the default runtime on first use if missing. |
| `example_configs/quickstart_claude_w7900.yaml` | First Claude Code run on a Radeon PRO W7900 (`gfx1100`); refuses other `gfx1100` boards. |
| `example_configs/quickstart_deepseek_harness_mi300.yaml` | First DeepSeek Harness run on MI300/MI300X (`gfx942`). |
| `example_configs/quickstart_deepseek_harness_mi355x.yaml` | First DeepSeek Harness run on MI355X (`gfx950`). |
| `example_configs/quickstart_qwen_code_mi355x.yaml` | First Qwen Code run on MI355X (`gfx950`); needs the endpoint of a served Qwen model. |
| `example_configs/benchmark_cursor_mi355x.yaml` | Cursor Agent over a task category on MI355X; requires an installed and authenticated Cursor Agent CLI. |
| `example_configs/benchmark_limits_mi355x.yaml` | The comparison protocol on MI355X: `budget_mode: limits` with the standard limits and two agents per GPU. |

The default `make docker-run` configuration is the generic MI300-series quickstart.
On another GPU, always pass the matching `CONFIG`; for MI355X, use
`example_configs/quickstart_claude_mi355x.yaml`.

Select one quickstart configuration in the current shell:

```bash
# MI300/MI300X:
CONFIG_PATH=example_configs/quickstart_claude_mi300.yaml

# For MI355X instead:
# CONFIG_PATH=example_configs/quickstart_claude_mi355x.yaml
```

Verify the agent selected by that configuration, then run the single task:

```bash
make docker-check-agents CONFIG="$CONFIG_PATH"
make docker-run CONFIG="$CONFIG_PATH"
```

To create another experiment, copy the nearest example and edit the copy rather
than changing a shared example in place:

```bash
cp "$CONFIG_PATH" my_experiment.yaml
```

## FlyDSL (optional)

Runs with `target_language: flydsl`, and tasks with a FlyDSL baseline,
need the `flydsl` package inside the container. The selected image may already
ship it (`make docker-smoke` prints `flydsl=ok <version>` when present). If
yours does not, install it once into the container's persistent pip user-base:

```bash
make docker-setup-flydsl
```

This is a no-op when the image already provides FlyDSL.

## Configure authentication and providers

Cursor, Grok Build, Claude Code, and Codex reuse their host CLI authentication. A normal run
preflights only its selected CLI. For another config that selects one of these
CLIs—or `qa_auditor`, whose review backend resolves to its configured backend—check the
same CLI without starting a task by passing that run config:

```bash
make docker-check-agents CONFIG=my_experiment.yaml

# Optional overrides:
make docker-check-agents AGENTS=claude_code,codex
make docker-check-agents AGENTS=all
```

`AGENTS=all` is the explicit strict check for Cursor, Claude Code, and Codex;
Grok Build, DeepSeek Harness, and Qwen Code are checked when named or selected by the config.

Codex uses the host's `~/.codex` directory by default. To use a separate
authentication/configuration directory, set `AKA_CODEX_AUTH_DIR` before an agent
check or run:

```bash
AKA_CODEX_AUTH_DIR="$HOME/.config/aka-codex-auth" \
  make docker-check-agents CONFIG=my_experiment.yaml
```

The directory must already exist, be readable, and contain the authentication
and configuration needed by the selected Codex CLI: `auth.json` and, if used,
`config.toml`. With a private HOME (a run, and the agent check by default), the
runner mounts these two files read-only and copies them into the container's
and each task's temporary home; nothing else of the directory, or of `~/.codex`,
is mounted, and updates in a container do not write back to the source. See
[What a task gets from the host](../how-to/agents.md#what-a-task-gets-from-the-host).
Without isolation (`AGENT_HOME_ISOLATION=0` for the agent check, `make
docker-shell`), the directory replaces the usual writable `~/.codex` mount.
Native Codex packages remain mounted from the host installation, independently
of this override. The normal CLI authentication check still runs.

DeepSeek Harness is opt-in: select its run config or pass
`AGENTS=deepseek_harness`. Export `DEEPSEEK_API_KEY` before the check/run; the
runner forwards it by environment-variable name only for DeepSeek runs.
Its check verifies CLI version and credential presence without contacting the
provider. Model and endpoint settings live in
[`agents/deepseek_harness/agent_config.yaml`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/agent_config.yaml).

Qwen Code is opt-in in the same way: select its run config or pass
`AGENTS=qwen_code`. Export `QWEN_BASE_URL` with the Chat Completions endpoint
of the model before the check/run, and `QWEN_API_KEY` where the endpoint asks
for a key; the runner forwards both by environment-variable name only for Qwen
Code runs. Its check verifies the CLI version and reports whether an endpoint
and a key are set, without contacting the endpoint. Model and endpoint settings
live in
[`agents/qwen_code/agent_config.yaml`](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/agent_config.yaml).

Specialized integrations read credentials and provider endpoints from their
own environment/configuration; their documentation describes the additional
setup and checks. There is no shared provider field in the root run
configuration.

## Verify the installation

The quickstart run above confirms that the framework, GPU, and agent CLI work
together. It creates a timestamped workspace directory
(`workspace_<gpu>_<agent>/run_<timestamp>/`), logs to `logs/`, and writes a
`task_result.yaml` for the task.

To run across multiple GPUs, list host GPU IDs or omit `GPU_IDS` to discover
them with `rocm-smi --showid`:

```bash
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1,2,3
```

See [Run an experiment](../how-to/run-evaluation.md) for the full workflow.
