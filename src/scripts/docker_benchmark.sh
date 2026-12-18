#!/usr/bin/env bash
set -euo pipefail

DEFAULT_DOCKER_IMAGE_GFX942="${AKA_DOCKER_IMAGE_GFX942:-lmsysorg/sglang:v0.5.12-rocm720-mi30x}"
GFX950_V0514_DOCKER_IMAGE="lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705"
GFX950_V0514_MANIFEST_DIGEST="sha256:b435b508b5aa696abb25c909341ce73e41574c4271cf716bed72418dcea86b78"
GFX950_V0514_IMMUTABLE_IMAGE="lmsysorg/sglang-rocm@${GFX950_V0514_MANIFEST_DIGEST}"
GFX950_V0519_DOCKER_IMAGE="lmsysorg/sglang-rocm:v0.5.19-rocm10-mi35x-20260913"
GFX950_V0519_IMMUTABLE_IMAGE="lmsysorg/sglang-rocm@sha256:106a7adbeec5554b6e66a4bda0b3694af442717b9fe92754a9885520077b6f93"
GFX950_V0520_DOCKER_IMAGE="lmsysorg/sglang:v0.5.20-rocm10-mi35x"
GFX950_V0520_IMMUTABLE_IMAGE="lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69"
GFX950_SGLANG_V0514_IMMUTABLE_IMAGE="lmsysorg/sglang@sha256:7a3087bc8b17b246a807215c37e2260e2b83c052423a92cb73966eea5d8b2d7f"
# Pin the MI355X runtime; retain the older manifest for explicit rollback.
DEFAULT_DOCKER_IMAGE_GFX950="${AKA_DOCKER_IMAGE_GFX950:-$GFX950_V0520_IMMUTABLE_IMAGE}"
# Built on first use when absent; its Dockerfile names the base. The W7900
# (gfx1100) runs the same image.
DEFAULT_DOCKER_IMAGE_GFX1201="${AKA_DOCKER_IMAGE_GFX1201:-agent-kernel-arena:rdna4-rocm10-v1}"
DEFAULT_DOCKER_IMAGE_GFX1100="${AKA_DOCKER_IMAGE_GFX1100:-agent-kernel-arena:rdna4-rocm10-v1}"
CONTAINER_WORKDIR="${AKA_DOCKER_WORKDIR:-/workspace}"
HOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST_HOME="${HOME:?HOME must be set}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
SELECTED_GPU_ARCH=""
SELECTED_IMAGE=""
CONFIG_DOCKER_IMAGE=""
# Inside a container the runner's own value arrives as AGENT_STATE_MOUNT_ROOT.
AGENT_STATE_MOUNT_ROOT="${AKA_AGENT_STATE_MOUNT_ROOT:-${AGENT_STATE_MOUNT_ROOT:-/opt/aka-agent-state}}"
# Framework commands that must come before the image's own on PATH (src/runtime_env.py keeps it first).
RUNTIME_BIN_MOUNT="/opt/aka-runtime-bin"
# What each agent CLI needs from the host to be signed in: its login and configuration files, by
# name. An isolated container is given these files and nothing else of the CLI's host state, so the
# host's sessions, prompt history, memory, instruction files, logs and per-project records never
# reach an agent. docs/how-to/agents.md#what-a-task-gets-from-the-host lists them.
CLAUDE_LOGIN_FILES=".credentials.json settings.json"    # of ~/.claude (or AKA_CLAUDE_AUTH_DIR)
CODEX_LOGIN_FILES="auth.json config.toml"               # of ~/.codex (or AKA_CODEX_AUTH_DIR)
CURSOR_LOGIN_FILES="cli-config.json"                    # of ~/.cursor
CURSOR_CONFIG_LOGIN_FILES="auth.json"                   # of ~/.config/cursor
GROK_LOGIN_FILES="auth.json config.toml"                # of ~/.grok
# ~/.claude.json also holds per-project records, so it is never mounted as it is: an isolated
# container gets a copy reduced to its login settings (agents/claude_code/login_state.py), made in
# this private host directory. The shell that builds a container's arguments removes it on exit.
AGENT_STATE_STAGE=""
DEFAULT_RUN_CONFIG="example_configs/quickstart_claude_mi300.yaml"
# Set by host-side commands after reading the selected run config. Keep this
# separate from REQUIRED_AGENTS because GEAK templates normalize to claude_code
# before Docker arguments are built.
GEAK_RUNTIME=0
# Forge templates likewise normalize to their agent backend's CLI; this flag
# selects the Hyperloom mount, engine install and credential forwarding.
FORGE_RUNTIME=0
FORGE_SOURCE_ROOT=""
FORGE_ENGINE_REVISION=""
# quality_loop keeps the repository checkout read-only in the agent container.
# Only these host-validated, run-specific subdirectories are over-mounted rw.
QUALITY_LOOP_ARTIFACT_REL=""
QUALITY_LOOP_WORKTREE_REL=""
SIKL_BUILDER_INPUT_HOST=""
SIKL_BUILDER_CONFIG_HOST=""
SIKL_BUILDER_ARTIFACT_REL=""
SIKL_BUILDER_OUTPUT_REL=""
EVAL_TOOL_SOCKET_CONTAINER_DIR="/run/aka-eval-tools"
EVAL_TOOL_INPUT_CONTAINER_DIR="/input"
EVAL_TOOL_FRAMEWORK_CONTAINER_ROOT="/opt/aka-eval-tools"
EVAL_TOOL_SCRATCH_CONTAINER_DIR="/work"
EVAL_TOOL_ARTIFACT_CONTAINER_DIR="/artifacts"
EVAL_TOOL_RUNTIME_DIR=""
EVAL_TOOL_SCORING_SDK_RUNTIME=0
EVAL_TOOL_SOCKET_HOST_DIR=""
EVAL_TOOL_ARTIFACT_HOST_ROOT=""
EVAL_TOOL_ARTIFACT_SCORING_ROOT=""
EVAL_TOOL_SELECTED=""
eval_tool_docker_args=()
# Every built-in evaluation tool (src/eval_tools/defaults.py ALL_TOOLS).
EVAL_TOOL_ALL="triton_fpsan gpu_asan rocjitsu rocjitsu_waitcheck rocjitsu_consan hip_fpsan page_fault_guard csan tilelens volta"
eval_tool_container_names=()
eval_tool_ids=()

# /opt/venv/bin is placed before /usr/local/bin and /usr/bin so that a bare
# `python3` / `pytest` resolves to the torch-enabled venv interpreter rather than
# the system python (which lacks torch). Without this, repository tasks whose
# commands call `python3 scripts/task_runner.py` fail with ModuleNotFoundError: torch.
container_path="/opt/claude-node/bin:/opt/node/bin:${HOST_HOME}/.local/bin:/opt/venv/bin:/usr/local/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"

usage() {
    cat <<'EOF'
Usage:
  src/scripts/docker_benchmark.sh run [main.py args...]
  src/scripts/docker_benchmark.sh parallel-run [main.py args...]
  src/scripts/docker_benchmark.sh preflight [--config_name <run-config.yaml>]
  src/scripts/docker_benchmark.sh shell
  src/scripts/docker_benchmark.sh exec <command> [args...]
  src/scripts/docker_benchmark.sh check-agents [--config_name <run-config.yaml>]
  src/scripts/docker_benchmark.sh quality-loop [--config <quality-loop-config.yaml>] [quality_loop args...]
  src/scripts/docker_benchmark.sh sikl-task-builder [--config <config.yaml>] <inspect|run|resume> [args...]
  src/scripts/docker_benchmark.sh smoke
  src/scripts/docker_benchmark.sh build-rdna4-image
  src/scripts/docker_benchmark.sh eval-tools-smoke
  src/scripts/docker_benchmark.sh build-eval-tool-images

Default run config:
  example_configs/quickstart_claude_mi300.yaml (generic MI300-series target).
  Pass a model-specific run config for the matching hardware profile.
  Optional docker_image in the run config pins that run's image. Environment
  image overrides take precedence over the config, then architecture defaults.

Environment overrides:
  GPU_IDS                 Comma/space separated GPU indices for parallel-run.
  AKA_LOGICAL_GPU         Logical GPU index inside a masked worker container (default: 0).
  AKA_DOCKER_IMAGE        Absolute Docker image override.
  AKA_DOCKER_PRIVILEGED   1 (default) retains the existing privileged runtime;
                         0 uses Docker's default capabilities, seccomp, IPC and network.
  AKA_DOCKER_NETWORK      Optional worker network: host, bridge or none, independently
                         of privileged mode. Unset preserves the existing network.
  AKA_HIP_IPC_LEGACY      HSA_ENABLE_IPC_MODE_LEGACY for every container: 1 selects ROCr's
                         legacy KFD IPC (needs the DKMS amdgpu driver), 0 its socket IPC.
                         Unset: 1 on gfx950, the image's default elsewhere.
  AKA_GPU_LEASE_DIR       Parent directory of the lease directory of a GPU-sharing
                         parallel-run (a gpu_sharing section). Default /tmp;
                         must be on a local filesystem.
  AKA_GPU_ARCH            GPU arch override for shell/smoke, or run configs without target_gpu_model.
  AKA_DOCKER_IMAGE_<ARCH> Per-arch image override, e.g. AKA_DOCKER_IMAGE_GFX950=...
  AKA_DOCKER_IMAGE_GFX942 Default image for gfx942.
  AKA_DOCKER_IMAGE_GFX950 Default image for gfx950.
  AKA_DOCKER_IMAGE_GFX1201 RDNA4 image (also the build-rdna4-image output tag).
  AKA_DOCKER_IMAGE_GFX1100 Radeon PRO W7900 image (default: the RDNA4 image).
  AKA_NODE_PREFIX         Host Node prefix containing bin/node and npm-installed agent CLI(s).
  AKA_CODEX_AUTH_DIR      Host Codex auth/config source directory (default: ~/.codex).
                         Isolated containers get its auth.json and config.toml, read-only,
                         and copy them into their private HOME; nothing else of it is mounted.
  AKA_CLAUDE_AUTH_DIR     Host Claude Code login directory (default: ~/.claude). Isolated
                         containers get its .credentials.json and settings.json in the same way.
  AKA_AGENTS              Agent CLI(s) to check; deepseek_harness and qwen_code are opt-in; all checks
                         the original three.
  AKA_REQUIRED_PROFILERS  Optional comma/space-separated profiler binaries required by
                          this run: rocprof-compute, rocprofv3. Smoke reports both;
                          core graph/event timing does not require either profiler.
  AKA_EVAL_TOOLS          Override evaluation_tools.enabled (comma/space separated).
  AKA_EVAL_TOOL_IMAGE_<TOOL>
                           Per-tool sidecar image override, e.g. AKA_EVAL_TOOL_IMAGE_GPU_ASAN.
  HYPERLOOM_ROOT          Pinned Hyperloom checkout for forge runs (mounted read-only;
                          make docker-setup-forge installs its committed HEAD).
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

warn() {
    echo "WARNING: $*" >&2
}

require_path() {
    local path="$1"
    local label="$2"
    [[ -e "$path" ]] || die "$label not found: $path"
}

normalize_gpu_arch() {
    local arch="$1"
    arch="${arch%%:*}"
    case "$arch" in
        gfx*) printf '%s\n' "$arch" ;;
        [0-9]*) printf 'gfx%s\n' "$arch" ;;
        *) printf '%s\n' "$arch" ;;
    esac
}

docker_image_for_arch() {
    local arch="$1"
    local config_image="${2:-}"
    local arch_upper env_name env_image
    arch_upper="$(printf '%s' "$arch" | tr '[:lower:]' '[:upper:]')"
    env_name="AKA_DOCKER_IMAGE_${arch_upper}"
    env_image="${!env_name:-}"
    if [[ -n "$env_image" ]]; then
        printf '%s\n' "$env_image"
        return
    fi
    if [[ -n "$config_image" ]]; then
        printf '%s\n' "$config_image"
        return
    fi

    case "$arch" in
        gfx942) printf '%s\n' "$DEFAULT_DOCKER_IMAGE_GFX942" ;;
        gfx950) printf '%s\n' "$DEFAULT_DOCKER_IMAGE_GFX950" ;;
        gfx1201) printf '%s\n' "$DEFAULT_DOCKER_IMAGE_GFX1201" ;;
        gfx1100) printf '%s\n' "$DEFAULT_DOCKER_IMAGE_GFX1100" ;;
        *)
            die "No Docker image mapping for GPU arch '$arch'. Set AKA_DOCKER_IMAGE or ${env_name}."
            ;;
    esac
}

uses_gfx950_aiter_cache_overrides() {
    [[ "$SELECTED_GPU_ARCH" == "gfx950" ]] || return 1
    # Evaluation-tool setup may replace SELECTED_IMAGE with its verified local
    # ID. That verifier checks the pinned scoring bytes, including custom aliases.
    local image_reference="$SELECTED_IMAGE"
    if [[ -n "${AKA_EVAL_TOOL_SOCKET_HOST_DIR:-}" ]]; then
        image_reference="${AKA_SCORING_IMAGE_REFERENCE:-$SELECTED_IMAGE}"
    fi
    [[ "$image_reference" == "$GFX950_V0514_DOCKER_IMAGE" \
        || "$image_reference" == "$GFX950_V0514_IMMUTABLE_IMAGE" \
        || "$image_reference" == "$GFX950_V0519_DOCKER_IMAGE" \
        || "$image_reference" == "$GFX950_V0519_IMMUTABLE_IMAGE" \
        || "$image_reference" == "$GFX950_V0520_DOCKER_IMAGE" \
        || "$image_reference" == "$GFX950_V0520_IMMUTABLE_IMAGE" \
        || "$image_reference" == "$GFX950_SGLANG_V0514_IMMUTABLE_IMAGE" \
        || ( -n "${AKA_SCORING_IMAGE_RUNTIME_REF:-}" \
            && "$SELECTED_IMAGE" == "$AKA_SCORING_IMAGE_RUNTIME_REF" ) ]]
}

read_config_docker_image() {
    # Agent-only checks can supply both an explicit agent list and GPU arch
    # without an on-disk run config, as before this optional field existed.
    [[ -f "$1" ]] || return 0
    # The selected image may be declared in YAML. Bootstrap metadata parsing in
    # the architecture default when host PyYAML is unavailable, using the same
    # restricted, read-only Docker parser as the task metadata path.
    if ! serving_host_python_available; then
        local arch
        if [[ -n "$(read_target_gpu_model "$1")" ]]; then
            arch="$(resolve_config_gpu_arch "$1")" || return 1
        else
            arch="$(detect_host_gpu_arch)"
        fi
        select_runtime "$arch"
    fi
    serving_runtime_metadata config-image "$1"
}

read_target_gpu_model() {
    local config="$1"
    [[ -f "$config" ]] || die "config file not found: $config"
    sed -nE "s/^[[:space:]]*target_gpu_model[[:space:]]*:[[:space:]]*['\"]?([^'\"#[:space:]]+).*/\1/p" "$config" | head -n 1
}

resolve_gfx_arch_from_model() {
    local model="$1"
    local guides="$HOST_ROOT/src/prompts/guides/default_guides.yaml"
    [[ -f "$guides" ]] || die "guide registry not found: $guides"
    awk -v key="$model" '
        function trim(s) {
            sub(/^[[:space:]]+/, "", s)
            sub(/[[:space:]]+$/, "", s)
            return s
        }
        # Older mawk in pinned serving images does not support interval regexes.
        /^[[:space:]][[:space:]][^[:space:]][^:]*:[[:space:]]*$/ {
            current = $0
            sub(/^[[:space:]]*/, "", current)
            sub(/:.*/, "", current)
            current = trim(current)
        }
        current != "" && toupper(current) == toupper(key) && /gfx_arch[[:space:]]*:/ {
            val = $0
            sub(/.*gfx_arch[[:space:]]*:[[:space:]]*/, "", val)
            sub(/[[:space:]#].*/, "", val)
            print val
            exit
        }
    ' "$guides"
}

resolve_config_gpu_arch() {
    local config="$1"
    local model
    model="$(read_target_gpu_model "$config")"
    if [[ -z "$model" ]]; then
        if [[ -n "${AKA_GPU_ARCH:-}" ]]; then
            normalize_gpu_arch "$AKA_GPU_ARCH"
            return
        fi
        die "target_gpu_model not found in $config; set AKA_GPU_ARCH or add target_gpu_model"
    fi

    local arch
    arch="$(resolve_gfx_arch_from_model "$model")"
    [[ -n "$arch" ]] || die "No gfx_arch mapping for target_gpu_model '$model' in default_guides.yaml"
    normalize_gpu_arch "$arch"
}

detect_host_gpu_arch() {
    if [[ -n "${AKA_GPU_ARCH:-}" ]]; then
        normalize_gpu_arch "$AKA_GPU_ARCH"
        return
    fi

    local enumerator=""
    if command -v rocm_agent_enumerator >/dev/null 2>&1; then
        enumerator="$(command -v rocm_agent_enumerator)"
    elif [[ -x /opt/rocm/bin/rocm_agent_enumerator ]]; then
        enumerator="/opt/rocm/bin/rocm_agent_enumerator"
    fi

    if [[ -n "$enumerator" ]]; then
        "$enumerator" 2>/dev/null | sed -nE 's/^(gfx[0-9a-zA-Z]+).*/\1/p' | head -n 1
        return
    fi

    local info=""
    if command -v rocminfo >/dev/null 2>&1; then
        info="$(command -v rocminfo)"
    elif [[ -x /opt/rocm/bin/rocminfo ]]; then
        info="/opt/rocm/bin/rocminfo"
    fi

    if [[ -n "$info" ]]; then
        "$info" 2>/dev/null | sed -nE 's/.*Name:[[:space:]]*(gfx[0-9a-zA-Z]+).*/\1/p' | head -n 1
    fi
}

select_runtime() {
    local arch="$1"
    [[ -n "$arch" ]] || die "Could not infer GPU arch; set AKA_GPU_ARCH (for example gfx942, gfx950, gfx1201, or gfx1100)"

    SELECTED_GPU_ARCH="$(normalize_gpu_arch "$arch")"
    CONFIG_DOCKER_IMAGE="${2:-}"
    if [[ -n "${AKA_DOCKER_IMAGE:-}" ]]; then
        SELECTED_IMAGE="$AKA_DOCKER_IMAGE"
    else
        SELECTED_IMAGE="$(docker_image_for_arch "$SELECTED_GPU_ARCH" "$CONFIG_DOCKER_IMAGE")"
    fi
    echo "Docker runtime: arch=${SELECTED_GPU_ARCH} image=${SELECTED_IMAGE}" >&2
}

SERVING_PYTHON="${AKA_SERVING_PYTHON:-python3}"

serving_host_python_available() {
    "$SERVING_PYTHON" -c 'import yaml' >/dev/null 2>&1
}

serving_runtime_metadata() {
    local mode="$1" config="$2" config_path
    shift 2
    if serving_host_python_available; then
        (cd "$HOST_ROOT" && "$SERVING_PYTHON" -m src.serving_runtime "$mode" --config "$config" "$@")
        return
    fi
    # Ordinary kernel runs need no host Python packages. Parse metadata using
    # the runtime image, without devices, credentials, network or writable mounts.
    config_path="$(cd "$HOST_ROOT" && cd "$(dirname "$config")" && pwd)/$(basename "$config")" || return 1
    [[ -f "$config_path" ]] || die "Run config not found: $config"
    ensure_runtime_image || return 1
    docker run --rm --network=none --read-only --user "$(id -u):$(id -g)" \
        -e PYTHONDONTWRITEBYTECODE=1 -e AKA_SERVING_METADATA_READONLY=1 \
        -e PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
        -v "$HOST_ROOT:/workspace:ro" -v "$config_path:/run/aka-run-config.yaml:ro" \
        -w /workspace --entrypoint python3 "$SELECTED_IMAGE" \
        -m src.serving_runtime "$mode" --config /run/aka-run-config.yaml "$@"
}

require_serving_host_python() {
    serving_host_python_available || die "Serving tasks require host Python with PyYAML for the clean executor. Install PyYAML in a dedicated venv and set AKA_SERVING_PYTHON to its bin/python (see docs/how-to/e2e-kernel-tasks.md)."
}

select_runtime_for_config() {
    local config="$1"
    local image arch locked_image arch_override
    image="$(read_config_docker_image "$config")" || die "Invalid runtime image configuration: $config"
    arch="$(resolve_config_gpu_arch "$config")" || return 1
    select_runtime "$arch" "$image"
    arch_override="AKA_DOCKER_IMAGE_${arch^^}"
    locked_image="$(serving_runtime_metadata image "$config")" || return 1
    if [[ -n "$locked_image" ]]; then
        require_serving_host_python
        [[ -z "${AKA_DOCKER_IMAGE:-}" || "$AKA_DOCKER_IMAGE" == "$locked_image" ]] \
            || die "Image override conflicts with the serving task runtime lock"
        [[ -z "${!arch_override:-}" || "${!arch_override}" == "$locked_image" ]] \
            || die "Architecture image override conflicts with the serving task runtime lock"
        [[ -z "$image" || "$image" == "$locked_image" ]] || die "Config image conflicts with the serving runtime lock"
        SELECTED_IMAGE="$locked_image"
    fi
}

SERVING_RUNTIME_DIR=""
SERVING_RUNTIME_PID=""
SERVING_TASK_TEMPLATE_DIR=""
SERVING_RECIPE_TASKS=""

start_serving_runtime() {
    local config="$1" image
    image="$(serving_runtime_metadata image "$config")" || return 1
    [[ -n "$image" ]] || return 0
    require_serving_host_python
    SERVING_RECIPE_TASKS="$(serving_runtime_metadata recipe-tasks "$config")" || return 1
    SERVING_RUNTIME_DIR="$(mktemp -d /tmp/aka-serving.XXXXXX)"
    # Artifacts are retained, including failed action evidence.
    local artifacts="${AKA_SERVING_ARTIFACT_ROOT:-$HOST_HOME/.local/state/aka-serving}/$(basename "$SERVING_RUNTIME_DIR")"
    SERVING_TASK_TEMPLATE_DIR="$artifacts/templates"
    mkdir -p "$artifacts"
    (cd "$HOST_ROOT" && exec "$SERVING_PYTHON" -m src.serving_runtime serve --config "$config" \
        --socket "$SERVING_RUNTIME_DIR/eval.sock" --artifacts "$artifacts" \
        --container-root "$CONTAINER_WORKDIR" \
        --devices "${AKA_VISIBLE_GPU:?serving GPU group must be assigned}") >"$artifacts/service.log" 2>&1 &
    SERVING_RUNTIME_PID=$!
    local attempt
    for attempt in {1..100}; do
        [[ -S "$SERVING_RUNTIME_DIR/eval.sock" ]] && return 0
        kill -0 "$SERVING_RUNTIME_PID" 2>/dev/null || die "Serving executor failed; see $artifacts/service.log"
        sleep 0.1
    done
    die "Serving executor did not become ready"
}

stop_serving_runtime() {
    if [[ -n "$SERVING_RUNTIME_PID" ]]; then
        kill "$SERVING_RUNTIME_PID" 2>/dev/null || true
        wait "$SERVING_RUNTIME_PID" 2>/dev/null || true
        SERVING_RUNTIME_PID=""
    fi
    SERVING_RECIPE_TASKS=""
    SERVING_TASK_TEMPLATE_DIR=""
}

append_serving_task_mounts() {
    [[ -n "${SERVING_RUNTIME_DIR:-}" ]] || return 0
    local serving_task_id serving_template
    while IFS= read -r serving_task_id; do
        [[ -n "$serving_task_id" ]] || continue
        [[ "$serving_task_id" =~ ^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$ \
            && "/$serving_task_id/" != *"/../"* && "/$serving_task_id/" != *"/./"* ]] \
            || die "Invalid prepared serving task ID"
        serving_template="${SERVING_TASK_TEMPLATE_DIR:?recipe template root is missing}/$serving_task_id"
        [[ -f "$serving_template/config.yaml" ]] || die "Prepared serving task is missing: $serving_task_id"
        docker_args+=(-v "$serving_template:$CONTAINER_WORKDIR/tasks/$serving_task_id:ro")
    done <<<"${SERVING_RECIPE_TASKS:-}"
}

assign_serial_gpu_group() {
    local config="$1" image world pool groups
    image="$(serving_runtime_metadata image "$config")" || return 1
    # Multi-GPU kernel tasks (task.yaml distributed.world_size > 1) also need one GPU group.
    world="$(serving_runtime_metadata world-size "$config")" || return 1
    [[ -n "$image" || "${world:-1}" != "1" ]] || return 0
    pool="$(resolve_gpu_ids | paste -sd, -)"
    groups="$(serving_runtime_metadata groups "$config" --devices "$pool")" || return 1
    [[ "$groups" != *$'\n'* ]] || die "A serial serving or multi-GPU kernel run requires exactly one GPU group"
    export AKA_VISIBLE_GPU="$groups"
}

select_runtime_for_host() {
    select_runtime "$(detect_host_gpu_arch)" "${1:-}"
}

build_rdna4_image() {
    # Send only the recipe, normalizer, and package lock as build context.
    docker build --pull=false \
        --file "$HOST_ROOT/docker/rdna4/Dockerfile" \
        --tag "${1:-$DEFAULT_DOCKER_IMAGE_GFX1201}" \
        "$HOST_ROOT/docker/rdna4"
}

ensure_runtime_image() {
    local arch_override
    [[ "$SELECTED_GPU_ARCH" == "gfx1201" || "$SELECTED_GPU_ARCH" == "gfx1100" ]] || return 0
    arch_override="AKA_DOCKER_IMAGE_$(printf '%s' "$SELECTED_GPU_ARCH" | tr '[:lower:]' '[:upper:]')"
    # Custom images retain Docker's normal pull/run behavior, even if an
    # override happens to equal our default tag. Never build over an override.
    [[ -z "$CONFIG_DOCKER_IMAGE" \
        && -z "${AKA_DOCKER_IMAGE:-}" \
        && -z "${!arch_override:-}" ]] || return 0
    if docker image inspect "$SELECTED_IMAGE" >/dev/null 2>&1; then
        return 0
    fi
    # An unavailable daemon is not evidence that the image is missing.
    docker info >/dev/null \
        || die "Cannot access Docker; check daemon access before building the RDNA4 runtime."
    echo "RDNA4 image '$SELECTED_IMAGE' is missing; building the pinned runtime before launch. The first build may download the base image and locked packages." >&2
    build_rdna4_image "$SELECTED_IMAGE" >&2 \
        || die "RDNA4 runtime build failed; no experiment was started. Retry the command or run make docker-build-rdna4."
}

detect_node_prefix() {
    if [[ -n "${AKA_NODE_PREFIX:-}" ]]; then
        printf '%s\n' "$AKA_NODE_PREFIX"
        return
    fi

    local node_bin
    node_bin="$(command -v node || true)"
    [[ -n "$node_bin" ]] || die "node not found on host PATH; needed for mounted Codex CLI"

    node_bin="$(readlink -f "$node_bin")"
    dirname "$(dirname "$node_bin")"
}

# Resolve the Node prefix that owns a CLI installed with `npm -g`. Prefer an
# explicit override, then the CLI found on PATH, then the active Node prefix.
# Return non-zero when no prefix contains both bin/node and bin/<cli>.
detect_node_cli_prefix() {
    local cli="$1"
    local prefix="" cli_bin=""

    if [[ -n "${AKA_NODE_PREFIX:-}" ]]; then
        prefix="$AKA_NODE_PREFIX"
        if [[ -e "$prefix/bin/node" && -e "$prefix/bin/$cli" ]]; then
            printf '%s\n' "$prefix"
            return 0
        fi
        return 1
    fi

    cli_bin="$(command -v "$cli" || true)"
    if [[ -n "$cli_bin" && "$(basename "$(dirname "$cli_bin")")" == "bin" ]]; then
        prefix="$(dirname "$(dirname "$cli_bin")")"
        if [[ -e "$prefix/bin/node" && -e "$prefix/bin/$cli" ]]; then
            printf '%s\n' "$prefix"
            return 0
        fi
    fi

    if command -v node >/dev/null 2>&1; then
        prefix="$(detect_node_prefix)"
        if [[ -e "$prefix/bin/node" && -e "$prefix/bin/$cli" ]]; then
            printf '%s\n' "$prefix"
            return 0
        fi
    fi
    return 1
}

# Return the installation root for Codex's native standalone distribution.
# The native installer places a launcher in ~/.local/bin and versioned binaries
# below ~/.codex/packages/standalone. Unlike the npm installation it does not
# require a host Node.js prefix.
detect_standalone_codex_root() {
    local cli_bin resolved root
    cli_bin="$(command -v codex || true)"
    [[ -n "$cli_bin" ]] || return 1

    resolved="$(readlink -f "$cli_bin" 2>/dev/null || true)"
    root="$HOST_HOME/.codex/packages/standalone"
    [[ -n "$resolved" && "$resolved" == "$root/"* ]] || return 1
    [[ -x "$resolved" ]] || return 1
    printf '%s\n' "$root"
}

docker_args=()
declare -A _MOUNTED_TARGETS=()

add_mount() {
    local source="$1"
    local target="$2"
    local mode="${3:-}"
    # Skip duplicate targets (e.g. ~/.local/bin is shared by claude + cursor).
    if [[ -n "${_MOUNTED_TARGETS[$target]:-}" ]]; then
        return 0
    fi
    _MOUNTED_TARGETS[$target]=1
    if [[ -n "$mode" ]]; then
        docker_args+=(-v "${source}:${target}:${mode}")
    else
        docker_args+=(-v "${source}:${target}")
    fi
}

# Require a path only when strict; otherwise return non-zero so the caller can
# skip an agent that is not installed (best-effort provisioning).
need_path() {
    local path="$1" label="$2" strict="${3:-1}"
    if [[ -e "$path" ]]; then
        return 0
    fi
    [[ "$strict" == "1" ]] && die "$label not found: $path"
    return 1
}

# Mount the login files of one CLI for an isolated container: every file of the list that the
# host directory holds, read-only, below the agent-state mount root. Nothing else of the directory
# is mounted. $1=host directory, $2=its path below the mount root, $3=file names, $4=label,
# $5=strict (1: at least one of the files must exist).
mount_login_files() {
    local source_dir="$1" state_path="$2" names="$3" label="$4" strict="${5:-1}"
    local name found=0
    for name in $names; do
        if [[ -f "$source_dir/$name" ]]; then
            add_mount "$source_dir/$name" "$AGENT_STATE_MOUNT_ROOT/$state_path/$name" ro
            found=1
        fi
    done
    if [[ "$found" == 0 && "$strict" == "1" ]]; then
        die "$label not found: none of ${names// /, } in $source_dir. A run is given these files only, not the rest of the directory"
    fi
}

remove_agent_state_stage() {
    [[ -z "$AGENT_STATE_STAGE" ]] || rm -rf -- "$AGENT_STATE_STAGE"
    AGENT_STATE_STAGE=""
}

# Make the reduced copy of the host's ~/.claude.json for one isolated container and mount it.
# When the copy cannot be made the container starts without the file: the whole file is never
# mounted in its place, because it names every project the CLI was used in. The agent check in
# the container reports a CLI that is then not signed in.
mount_reduced_claude_config() {
    local source="$1" problem=""
    if ! command -v python3 >/dev/null 2>&1; then
        problem="python3 is needed on the host to reduce it to its login settings"
    else
        if [[ -z "$AGENT_STATE_STAGE" ]]; then
            AGENT_STATE_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/aka-agent-state.XXXXXXXX")" \
                || die "Could not create the private directory for agent login files"
            chmod 0700 "$AGENT_STATE_STAGE" || die "Could not protect the private directory for agent login files"
        fi
        rm -f -- "$AGENT_STATE_STAGE/.claude.json"
        python3 "$HOST_ROOT/agents/claude_code/login_state.py" "$source" "$AGENT_STATE_STAGE/.claude.json" \
            || problem="it could not be reduced to its login settings"
    fi
    if [[ -n "$problem" ]]; then
        warn "Claude Code config file $source is not given to the container: $problem"
        return 0
    fi
    add_mount "$AGENT_STATE_STAGE/.claude.json" "$AGENT_STATE_MOUNT_ROOT/.claude.json" ro
}

# Parse the configured agent template from a run config (best-effort). The name is returned as
# the agent registry reads it: in lower case, with `-` as `_`.
read_agent_template() {
    local config="$1"
    [[ -f "$config" ]] || return 0
    sed -nE 's/^[[:space:]]+template:[[:space:]]*["'"'"']?([A-Za-z0-9_-]+).*/\1/p' "$config" | head -n 1 \
        | tr '[:upper:]' '[:lower:]' | tr '-' '_'
}

configure_geak_runtime() {
    local config="$1"
    GEAK_RUNTIME=0
    case "$(read_agent_template "$config")" in
        geak|geak_v4) GEAK_RUNTIME=1 ;;
    esac
}

configure_forge_runtime() {
    local config="$1"
    FORGE_RUNTIME=0
    case "$(read_agent_template "$config")" in
        forge|forge_operator2flydsl) FORGE_RUNTIME=1 ;;
    esac
    [[ "$FORGE_RUNTIME" != 1 ]] || pin_forge_source
}

pin_forge_source() {
    [[ -n "${HYPERLOOM_ROOT:-}" ]] || die "Forge runs need HYPERLOOM_ROOT naming the pinned checkout"
    FORGE_SOURCE_ROOT="$(realpath -e "$HYPERLOOM_ROOT")" || die "HYPERLOOM_ROOT does not exist"
    FORGE_ENGINE_REVISION="$(git -C "$FORGE_SOURCE_ROOT" rev-parse HEAD)" \
        || die "HYPERLOOM_ROOT is not a committed Git checkout"
}

# Read one scalar under the run config's top-level agent mapping (best-effort).
read_run_agent_field() {
    local run_config="${1:-}"
    local field="$2"
    [[ -f "$run_config" ]] || return 0
    awk -v field="$field" '
        /^[^[:space:]#][^:]*:[[:space:]]*/ {
            in_agent = ($0 ~ /^agent[[:space:]]*:/)
            next
        }
        in_agent && $0 ~ ("^[[:space:]]+" field "[[:space:]]*:") {
            sub(/^[^:]*:[[:space:]]*/, "")
            sub(/[[:space:]#].*/, "")
            gsub(/^["\047]|["\047]$/, "")
            print
            exit
        }
    ' "$run_config"
}

agent_list_contains() {
    local agents="$1"
    local expected="$2"
    local agent
    for agent in $agents; do
        [[ "$agent" == "$expected" ]] && return 0
    done
    return 1
}

# qa_auditor delegates its model review to a backend CLI; read which one.
read_auditor_backend() {
    local cfg="$HOST_ROOT/agents/qa_auditor/agent_config.yaml"
    [[ -f "$cfg" ]] || { printf 'claude_code\n'; return; }
    sed -nE 's/^[[:space:]]+backend:[[:space:]]*["'"'"']?([A-Za-z0-9_]+).*/\1/p' "$cfg" | head -n 1
}

read_run_agent_setting() {
    local run_config="${1:-}"
    local setting="${2:?}"
    [[ -f "$run_config" ]] || return 0
    awk -v setting="$setting" '
        /^[^[:space:]#][^:]*:[[:space:]]*/ {
            in_agent = ($0 ~ /^agent[[:space:]]*:/)
            next
        }
        in_agent && $0 ~ "^[[:space:]]+" setting "[[:space:]]*:" {
            sub(/^[^:]*:[[:space:]]*/, "")
            sub(/[[:space:]#].*/, "")
            gsub(/^["\047]|["\047]$/, "")
            print
            exit
        }
    ' "$run_config"
}

# Decide which agent CLIs to provision into the container.
# AKA_AGENTS env (comma/space list) overrides; else derive from config's
# agent.template (qa_auditor -> its review backend); else all three.
resolve_optimizer_agents() {
    local config="${1:-}"
    if [[ -n "${AKA_AGENTS:-}" ]]; then
        printf '%s\n' "${AKA_AGENTS//,/ }"
        return
    fi
    local tmpl=""
    [[ -n "$config" ]] && tmpl="$(read_agent_template "$config")"
    if [[ -z "$tmpl" ]]; then
        printf 'codex claude_code cursor\n'
        return
    fi
    if [[ "$tmpl" == "qa_auditor" ]]; then
        local run_backend
        run_backend="$(read_run_agent_setting "$config" backend)"
        tmpl="${run_backend:-$(read_auditor_backend)}"
        # A deterministic-only audit needs no model CLI in the container.
        [[ "$tmpl" == "none" ]] && { printf '\n'; return; }
    fi
    # The eval_only agent installs given files; it runs no agent CLI.
    [[ "$tmpl" == "eval_only" ]] && { printf '\n'; return; }
    case "$tmpl" in
        claude|claude_code) printf 'claude_code\n' ;;
        cursor|cursor-agent) printf 'cursor\n' ;;
        grok_build) printf 'grok_build\n' ;;
        codex) printf 'codex\n' ;;
        # All retained v2 tasks use GEAK's unified Claude Workflow engine.
        geak|geak_v4|geak-v4) printf 'claude_code\n' ;;
        # Forge sessions run on its agent backend, Claude unless set to codex.
        forge|forge_operator2flydsl)
            if [[ "$(read_run_agent_field "$config" agent_backend)" == "codex" ]]; then
                printf 'codex\n'
            else
                printf 'claude_code\n'
            fi
            ;;
        *) printf '%s\n' "$tmpl" ;;
    esac
}

# Final serving verification runs a separate CLI; provision it even when the
# optimization agent uses another backend or AKA_AGENTS is explicitly set.
resolve_required_agents() {
    local config="${1:-}" selected verifier
    selected="$(resolve_optimizer_agents "$config")" || return 1
    if [[ -n "$config" && -f "$config" ]]; then
        verifier="$(serving_runtime_metadata verifier "$config")" || return 1
        selected="$selected $verifier"
    fi
    printf '%s\n' "$selected" | awk '{for(i=1;i<=NF;i++) if (!seen[$i]++) printf "%s ", $i} END {print ""}'
}

# Normalize the user-facing check list and reject specialized integrations that
# do not use one of the supported host CLI mount paths.
normalize_check_agents() {
    local raw="$*"
    raw="${raw//,/ }"
    local -a normalized=()
    local agent
    for agent in $raw; do
        case "$agent" in
            all)
                normalized+=(codex claude_code cursor)
                ;;
            claude|claude_code|geak|geak_v4|geak-v4)
                normalized+=(claude_code)
                ;;
            cursor|cursor-agent)
                normalized+=(cursor)
                ;;
            grok_build|grok-build)
                normalized+=(grok_build)
                ;;
            codex)
                normalized+=(codex)
                ;;
            deepseek_harness)
                normalized+=(deepseek_harness)
                ;;
            qwen_code)
                normalized+=(qwen_code)
                ;;
            *)
                die "docker-check-agents only supports codex, claude_code, cursor, grok_build, deepseek_harness, qwen_code, or all; got '$agent'"
                ;;
        esac
    done
    [[ "${#normalized[@]}" -gt 0 ]] || die "No agent selected for docker-check-agents"
    printf '%s\n' "${normalized[*]}"
}

# Mount one agent's CLI install + auth dirs. $2=strict (1 require, 0 best-effort).
mount_agent() {
    local agent="$1" strict="${2:-1}"
    local isolate="${AGENT_HOME_ISOLATION:-0}"
    case "$agent" in
        deepseek_harness)
            local dsh_node_prefix
            dsh_node_prefix="$(detect_node_cli_prefix dsh || true)"
            if [[ -z "$dsh_node_prefix" ]]; then
                [[ "$strict" == "1" ]] && die "DeepSeek Harness needs bin/node and bin/dsh in one Node prefix; see agents/deepseek_harness/README.md"
                warn "DeepSeek Harness not found; skipping its CLI mount"
                return 0
            fi
            # Mount only the installation, never the host's ~/.dsh credentials,
            # profiles, plugins, or past sessions. Each task gets a fresh DSH_HOME.
            add_mount "$dsh_node_prefix" /opt/dsh-node ro
            ;;
        qwen_code)
            local qwen_node_prefix
            qwen_node_prefix="$(detect_node_cli_prefix qwen || true)"
            if [[ -z "$qwen_node_prefix" ]]; then
                [[ "$strict" == "1" ]] && die "Qwen Code needs bin/node and bin/qwen in one Node prefix; see agents/qwen_code/README.md"
                warn "Qwen Code not found; skipping its CLI mount"
                return 0
            fi
            # Mount only the installation, never the host's ~/.qwen settings,
            # credentials, memory, or past sessions. Each task gets a fresh QWEN_HOME.
            add_mount "$qwen_node_prefix" /opt/qwen-node ro
            ;;
        codex)
            local node_prefix standalone_root
            local codex_auth_dir="${AKA_CODEX_AUTH_DIR:-$HOST_HOME/.codex}"
            if [[ -n "${AKA_CODEX_AUTH_DIR:-}" ]]; then
                [[ -d "$codex_auth_dir" && -r "$codex_auth_dir" && -x "$codex_auth_dir" ]] \
                    || die "AKA_CODEX_AUTH_DIR must be a readable directory: $codex_auth_dir"
                codex_auth_dir="$(cd "$codex_auth_dir" && pwd -P)"
            fi
            standalone_root="$(detect_standalone_codex_root || true)"
            if [[ -n "$standalone_root" ]]; then
                need_path "$HOST_HOME/.local/bin/codex" "native Codex launcher" "$strict" || return 0
                need_path "$standalone_root" "native Codex installation" "$strict" || return 0
                add_mount "$HOST_HOME/.local/bin" "$HOST_HOME/.local/bin" ro
                # Isolated workers copy mutable auth/config into their temporary
                # HOME. Keep the large native package tree mounted at its original
                # absolute path so the launcher symlink remains valid without
                # copying the installation for every worker.
                # A replacement auth directory also hides the host .codex
                # package tree in a non-isolated container.
                if [[ "$isolate" == "1" || "$codex_auth_dir" != "$HOST_HOME/.codex" ]]; then
                    add_mount "$standalone_root" "$standalone_root" ro
                fi
            else
                node_prefix="$(detect_node_cli_prefix codex || true)"
                if [[ -z "$node_prefix" ]]; then
                    [[ "$strict" == "1" ]] && die "Codex not found as a native standalone or npm installation on host PATH"
                    warn "Codex not found as a native standalone or npm installation; skipping Codex agent mounts"
                    return 0
                fi
                need_path "$node_prefix/bin/node" "host node" "$strict" || return 0
                need_path "$node_prefix/bin/codex" "host codex" "$strict" || return 0
                add_mount "$node_prefix" /opt/node ro
            fi
            need_path "$codex_auth_dir" "Codex auth/config directory" "$strict" || return 0
            if [[ "$isolate" == "1" ]]; then
                mount_login_files "$codex_auth_dir" .codex "$CODEX_LOGIN_FILES" "Codex login" "$strict"
            else
                add_mount "$codex_auth_dir" "$HOST_HOME/.codex"
            fi
            ;;
        claude_code)
            local native_claude_bin="$HOST_HOME/.local/bin/claude"
            local native_claude_root="$HOST_HOME/.local/share/claude"
            local claude_node_prefix=""
            local claude_auth_dir="${AKA_CLAUDE_AUTH_DIR:-$HOST_HOME/.claude}"
            local claude_auth_required="$strict"
            # A setup-token supplies headless authentication without requiring
            # a browser-login credential directory. Never put its value in argv.
            [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]] || claude_auth_required=0
            if [[ -e "$native_claude_bin" && -d "$native_claude_root" ]]; then
                add_mount "$HOST_HOME/.local/bin" "$HOST_HOME/.local/bin" ro
                add_mount "$native_claude_root" "$native_claude_root" ro
            else
                claude_node_prefix="$(detect_node_cli_prefix claude || true)"
                if [[ -z "$claude_node_prefix" ]]; then
                    if [[ "$strict" == "1" ]]; then
                        die "Claude Code not found; install it with npm -g or the native installer, then ensure 'claude' is on PATH"
                    fi
                    warn "Claude Code not found; skipping Claude Code mounts"
                    return 0
                fi
                add_mount "$claude_node_prefix" /opt/claude-node ro
            fi
            need_path "$claude_auth_dir" "Claude Code auth directory" "$claude_auth_required" || true
            need_path "$HOST_HOME/.claude.json" "Claude Code auth/config file" "$claude_auth_required" || true
            if [[ "$isolate" == "1" ]]; then
                # Which of the files a login needs depends on the login (browser sign-in, API key
                # helper, token in the environment), so none is required here: the agent check
                # in the container reports a CLI that is not signed in.
                [[ ! -d "$claude_auth_dir" ]] \
                    || mount_login_files "$claude_auth_dir" .claude "$CLAUDE_LOGIN_FILES" "Claude Code login" 0
                [[ ! -f "$HOST_HOME/.claude.json" ]] || mount_reduced_claude_config "$HOST_HOME/.claude.json"
            else
                [[ ! -d "$claude_auth_dir" ]] || add_mount "$claude_auth_dir" "$HOST_HOME/.claude"
                [[ ! -f "$HOST_HOME/.claude.json" ]] || add_mount "$HOST_HOME/.claude.json" "$HOST_HOME/.claude.json"
            fi
            ;;
        cursor)
            need_path "$HOST_HOME/.local/bin" "host local bin directory" "$strict" || return 0
            need_path "$HOST_HOME/.local/share/cursor-agent" "Cursor Agent local install" "$strict" || return 0
            need_path "$HOST_HOME/.cursor" "Cursor Agent state directory" "$strict" || return 0
            need_path "$HOST_HOME/.config/cursor" "Cursor Agent config directory" "$strict" || return 0
            add_mount "$HOST_HOME/.local/bin" "$HOST_HOME/.local/bin" ro
            add_mount "$HOST_HOME/.local/share/cursor-agent" "$HOST_HOME/.local/share/cursor-agent" ro
            if [[ "$isolate" == "1" ]]; then
                mount_login_files "$HOST_HOME/.cursor" .cursor "$CURSOR_LOGIN_FILES" "Cursor Agent configuration" 0
                mount_login_files "$HOST_HOME/.config/cursor" .config/cursor "$CURSOR_CONFIG_LOGIN_FILES" \
                    "Cursor Agent login" "$strict"
            else
                add_mount "$HOST_HOME/.cursor" "$HOST_HOME/.cursor"
                add_mount "$HOST_HOME/.config/cursor" "$HOST_HOME/.config/cursor"
            fi
            ;;
        grok_build)
            # The installer links ~/.local/bin/grok into ~/.grok/bin, whose links
            # point at the binary in ~/.grok/downloads.
            need_path "$HOST_HOME/.local/bin/grok" "Grok Build launcher" "$strict" || return 0
            need_path "$HOST_HOME/.grok/bin" "Grok Build install directory" "$strict" || return 0
            need_path "$HOST_HOME/.grok/downloads" "Grok Build binaries" "$strict" || return 0
            add_mount "$HOST_HOME/.local/bin" "$HOST_HOME/.local/bin" ro
            if [[ "$isolate" == "1" ]]; then
                # The installation stays read-only at its own path. A worker's
                # private home receives the login and configuration files only:
                # the host's sessions, memory and logs are not mounted.
                add_mount "$HOST_HOME/.grok/bin" "$HOST_HOME/.grok/bin" ro
                add_mount "$HOST_HOME/.grok/downloads" "$HOST_HOME/.grok/downloads" ro
                local grok_file
                for grok_file in $GROK_LOGIN_FILES; do
                    [[ ! -f "$HOST_HOME/.grok/$grok_file" ]] \
                        || add_mount "$HOST_HOME/.grok/$grok_file" "$AGENT_STATE_MOUNT_ROOT/.grok/$grok_file" ro
                done
            else
                add_mount "$HOST_HOME/.grok" "$HOST_HOME/.grok"
            fi
            ;;
        *)
            warn "Unknown agent '$agent'; not provisioning any CLI for it"
            ;;
    esac
}

add_device_if_present() {
    local dev="$1"
    if [[ -e "$dev" ]]; then
        docker_args+=(--device="$dev")
    else
        warn "Skipping missing device $dev"
    fi
}

normalize_eval_tool_id() {
    local tool="${1//-/_}"
    tool="$(printf '%s' "$tool" | tr '[:upper:]' '[:lower:]')"
    case "$tool" in
        triton_fpsan|gpu_asan|rocjitsu|rocjitsu_waitcheck|rocjitsu_consan|hip_fpsan|page_fault_guard|csan|tilelens|volta) printf '%s\n' "$tool" ;;
        *) die "Unsupported evaluation tool '$1'" ;;
    esac
}

resolve_eval_tools() {
    local config="${1:-}"
    local raw=""
    if [[ -n "${AKA_EVAL_TOOLS:-}" ]]; then
        raw="${AKA_EVAL_TOOLS//,/ }"
    elif [[ -n "$config" && -f "$config" ]]; then
        # A config without an evaluation_tools section runs the default
        # sanitizers on a default architecture (src/eval_tools/defaults.py).
        raw="$(python3 "$HOST_ROOT/src/eval_tools/defaults.py" select "$config" "${SELECTED_GPU_ARCH:-}")" \
            || die "Cannot resolve evaluation tools from $config"
    fi

    local seen=" " tool normalized
    for tool in $raw; do
        normalized="$(normalize_eval_tool_id "$tool")"
        [[ "$seen" != *" $normalized "* ]] \
            || die "Duplicate evaluation tool '$normalized'"
        seen+="$normalized "
        printf '%s\n' "$normalized"
    done
}

eval_tool_image() {
    local tool="$1" tool_upper env_name override
    [[ "$SELECTED_GPU_ARCH" == "gfx950" ]] \
        || die "Evaluation-tool sidecars are verified only for gfx950; selected ${SELECTED_GPU_ARCH:-unknown}"
    tool_upper="$(printf '%s' "$tool" | tr '[:lower:]' '[:upper:]')"
    env_name="AKA_EVAL_TOOL_IMAGE_${tool_upper}"
    override="${!env_name:-}"
    if [[ -n "$override" ]]; then
        printf '%s\n' "$override"
    else
        printf 'agent-kernel-arena/eval-tool-%s:gfx950-rocm10\n' "${tool//_/-}"
    fi
}

verify_eval_tool_scoring_image() {
    local selected_id pinned_id
    [[ "$SELECTED_GPU_ARCH" == "gfx950" ]] \
        || die "Evaluation-tool sidecars are verified only for gfx950"
    selected_id="$(docker image inspect --format '{{.Id}}' "$SELECTED_IMAGE" 2>/dev/null || true)"
    pinned_id="$(docker image inspect --format '{{.Id}}' "$GFX950_V0520_IMMUTABLE_IMAGE" 2>/dev/null || true)"
    [[ "$selected_id" == sha256:* ]] \
        || die "Could not resolve immutable scoring image ID for $SELECTED_IMAGE"
    [[ "$pinned_id" == sha256:* ]] \
        || die "Pinned evaluation scoring image is unavailable: $GFX950_V0520_IMMUTABLE_IMAGE"
    [[ "$selected_id" == "$pinned_id" ]] \
        || die "Evaluation tools are unverified with scoring image $SELECTED_IMAGE ($selected_id); expected $GFX950_V0520_DOCKER_IMAGE ($pinned_id)"
    export AKA_SCORING_IMAGE_RUNTIME_REF="$selected_id"
    export AKA_SCORING_IMAGE_REFERENCE="$SELECTED_IMAGE"
    EVAL_TOOL_SCORING_SDK_RUNTIME=1
    # Launch by immutable local config ID after verification.  This closes the
    # gap in which a mutable tag could move between inspection and docker run.
    SELECTED_IMAGE="$selected_id"
}

path_has_symlink_component() {
    local path="$1" current="/" component
    local -a components=()
    [[ "$path" == /* ]] || return 0
    IFS='/' read -r -a components <<< "${path#/}"
    for component in "${components[@]}"; do
        [[ -z "$component" ]] && continue
        current="${current%/}/$component"
        [[ ! -L "$current" ]] || return 0
    done
    return 1
}

prepare_eval_tool_artifact_dir() {
    local artifact_host_parent="$1" label="$2"
    local artifact_label artifact_host_dir artifact_namespace_root
    local artifact_parent_real host_root_real
    artifact_label="$(safe_label "$label")"
    [[ -n "$artifact_label" && "$artifact_label" != "." && "$artifact_label" != ".." ]] \
        || die "invalid evaluation-tool artifact label: $label"
    [[ -d "$artifact_host_parent" ]] \
        || die "evaluation-tool artifact parent not found: $artifact_host_parent"
    path_has_symlink_component "$artifact_host_parent" \
        && die "evaluation-tool artifact parent contains a symlink: $artifact_host_parent"
    host_root_real="$(realpath -e "$HOST_ROOT")"
    artifact_parent_real="$(realpath -e "$artifact_host_parent")"
    case "$artifact_parent_real" in
        "$host_root_real"|"$host_root_real"/*) ;;
        *) die "evaluation-tool artifact parent must stay inside repository: $artifact_parent_real" ;;
    esac
    artifact_namespace_root="$artifact_parent_real/.eval-tool-artifacts"
    [[ ! -L "$artifact_namespace_root" ]] \
        || die "evaluation-tool artifact namespace must not be a symlink: $artifact_namespace_root"
    mkdir -p "$artifact_namespace_root"
    artifact_host_dir="$artifact_namespace_root/$artifact_label"
    [[ ! -L "$artifact_host_dir" ]] \
        || die "evaluation-tool worker artifact directory must not be a symlink: $artifact_host_dir"
    mkdir -p "$artifact_host_dir"
    artifact_host_dir="$(realpath -e "$artifact_host_dir")"
    case "$artifact_host_dir" in
        "$artifact_namespace_root"/*) ;;
        *) die "evaluation-tool artifact root escaped its namespace: $artifact_host_dir" ;;
    esac
    # Docker's daemon may be root-squashed on NFS homes. Execute-only access
    # lets it resolve the already-created bind source without exposing a
    # directory listing; the host/container worker UID remains the owner.
    chmod 0711 "$artifact_namespace_root" "$artifact_host_dir"
    printf '%s\n' "$artifact_host_dir"
}

prepare_rocjitsu_passwd_file() {
    local image="$1" target="$2"
    local base_passwd

    # ROCr currently crashes inside rocJITsu when getpwuid(3) cannot resolve
    # the caller. Keep the sidecar at the host UID (never root), but give this
    # one container an image-derived passwd file containing that UID. The file
    # lives in the mode-0700 per-run runtime directory and is mounted read-only.
    base_passwd="$(
        docker run --rm --network=none --entrypoint /bin/cat \
            "$image" /etc/passwd
    )"
    [[ -n "$base_passwd" ]] \
        || die "Could not read /etc/passwd from rocJITsu image $image"
    printf '%s\n' "$base_passwd" > "$target"

    if ! awk -F: -v uid="$HOST_UID" \
        '$3 == uid { found = 1 } END { exit(found ? 0 : 1) }' "$target"; then
        printf 'aka-eval:x:%s:%s:rocJITsu eval worker:%s:/usr/sbin/nologin\n' \
            "$HOST_UID" "$HOST_GID" "${EVAL_TOOL_SCRATCH_CONTAINER_DIR}/home" \
            >> "$target"
    fi
    chmod 0644 "$target"
}

build_eval_tool_docker_args() {
    local tool="$1" image="$2" container_name="$3"
    local socket_host_dir="$4" scratch_host_dir="$5" artifact_host_dir="$6"
    local runtime_ref="${7:-unverified}"
    local passwd_host_file="${8:-}"

    # Inspection, plan identity, and execution must refer to the same immutable
    # object. Refuse a tag here so future callers cannot reopen a tag-movement
    # race after start_eval_tool_sidecars has resolved the local config ID.
    [[ "$image" == sha256:* && "$image" == "$runtime_ref" ]] \
        || die "evaluation-tool sidecars must launch by their resolved immutable image ID"

    require_path "$HOST_ROOT" "evaluation-tool input root"
    require_path "$socket_host_dir" "evaluation-tool socket directory"
    require_path "$scratch_host_dir" "evaluation-tool scratch directory"
    require_path "$artifact_host_dir" "evaluation-tool artifact directory"
    if [[ "$tool" == "rocjitsu" ]]; then
        [[ -n "$passwd_host_file" ]] \
            || die "rocJITsu sidecar requires an image-derived passwd file"
        require_path "$passwd_host_file" "rocJITsu passwd file"
    elif [[ -n "$passwd_host_file" ]]; then
        die "passwd override is restricted to the rocJITsu sidecar"
    fi

    eval_tool_docker_args=(
        run -d --rm
        --name "$container_name"
        --entrypoint /opt/venv/bin/python
        --network=none
        --cap-drop=ALL
        --security-opt=no-new-privileges
        --read-only
        --user "${HOST_UID}:${HOST_GID}"
        --tmpfs "/tmp:rw,nosuid,nodev,uid=${HOST_UID},gid=${HOST_GID},mode=1777"
        -e "HOME=${EVAL_TOOL_SCRATCH_CONTAINER_DIR}/home"
        -e "TMPDIR=/tmp"
        -e "XDG_CACHE_HOME=${EVAL_TOOL_SCRATCH_CONTAINER_DIR}/cache"
        -e "TORCH_EXTENSIONS_DIR=${EVAL_TOOL_SCRATCH_CONTAINER_DIR}/torch-extensions"
        -e "TRITON_CACHE_DIR=${EVAL_TOOL_SCRATCH_CONTAINER_DIR}/triton-cache"
        # Keep trusted worker/helper imports exclusive to the image-owned tree.
        # Candidate files remain addressable by argv and cwd under /input:ro.
        -e "PYTHONPATH=${EVAL_TOOL_FRAMEWORK_CONTAINER_ROOT}"
        -e "PYTHONDONTWRITEBYTECODE=1"
        -e "AKA_EVAL_TOOL_FRAMEWORK_ROOT=${EVAL_TOOL_FRAMEWORK_CONTAINER_ROOT}"
        -e "AKA_EVAL_TOOL_RUNTIME_REF=${runtime_ref}"
        -e "AKA_EVAL_TOOL_INSTANCE=${container_name}"
        -v "${HOST_ROOT}:${EVAL_TOOL_INPUT_CONTAINER_DIR}:ro"
        -v "${scratch_host_dir}:${EVAL_TOOL_SCRATCH_CONTAINER_DIR}:rw"
        -v "${artifact_host_dir}:${EVAL_TOOL_ARTIFACT_CONTAINER_DIR}:rw"
        -v "${socket_host_dir}:${EVAL_TOOL_SOCKET_CONTAINER_DIR}:rw"
    )

    if [[ "$tool" == "rocjitsu" ]]; then
        eval_tool_docker_args+=(
            -v "${passwd_host_file}:/etc/passwd:ro"
        )
    fi

    # Every sidecar, Waitcheck included, gets the worker's GPU: schema-v3 tasks
    # capture the dispatched kernels on the device before analysing them.
    local gpu_grp gpu_gid
    for gpu_grp in render video; do
        gpu_gid="$(getent group "$gpu_grp" 2>/dev/null | cut -d: -f3 || true)"
        [[ -z "$gpu_gid" ]] || eval_tool_docker_args+=(--group-add "$gpu_gid")
    done
    [[ ! -e /dev/kfd ]] || eval_tool_docker_args+=(--device=/dev/kfd)
    [[ ! -e /dev/dri ]] || eval_tool_docker_args+=(--device=/dev/dri)
    # In a GPU-sharing run the host sampler counts a sidecar's device memory as
    # its worker's: it runs only while that worker holds the GPU for an evaluation.
    if [[ -n "${AKA_GPU_LEASE_WORKER_DIR:-}" ]]; then
        eval_tool_docker_args+=(--label "aka.run=${AKA_GPU_LEASE_RUN}" --label "aka.worker=${AKA_WORKER_ID}")
    fi

    if [[ -n "${AKA_VISIBLE_GPU:-}" ]]; then
        eval_tool_docker_args+=(
            -e "ROCR_VISIBLE_DEVICES=${AKA_VISIBLE_GPU}"
            -e "HIP_VISIBLE_DEVICES=${AKA_LOGICAL_GPU:-0}"
            -e "CUDA_VISIBLE_DEVICES=${AKA_LOGICAL_GPU:-0}"
            -e "GPU_DEVICE_ORDINAL=${AKA_LOGICAL_GPU:-0}"
        )
    fi

    eval_tool_docker_args+=(
        "$image"
        -m src.eval_tools.worker
        --tool "$tool"
        --socket "${EVAL_TOOL_SOCKET_CONTAINER_DIR}/${tool}.sock"
        --input-root "$EVAL_TOOL_INPUT_CONTAINER_DIR"
        --scratch-root "$EVAL_TOOL_SCRATCH_CONTAINER_DIR"
        --artifact-root "$EVAL_TOOL_ARTIFACT_CONTAINER_DIR"
    )
}

start_eval_tool_sidecars() {
    local config="$1" label="$2"
    local artifact_host_parent="${3:-$HOST_ROOT}"
    local artifact_scoring_parent="${4:-$CONTAINER_WORKDIR}"
    eval_tool_ids=()
    while IFS= read -r tool; do
        [[ -z "$tool" ]] || eval_tool_ids+=("$tool")
    done < <(resolve_eval_tools "$config")
    [[ "${#eval_tool_ids[@]}" -gt 0 ]] || return 0
    verify_eval_tool_scoring_image

    [[ "$artifact_scoring_parent" == /* ]] \
        || die "evaluation-tool scoring artifact parent must be absolute: $artifact_scoring_parent"
    local artifact_namespace artifact_host_dir artifact_scoring_root artifact_label
    artifact_label="$(safe_label "$label")"
    artifact_namespace=".eval-tool-artifacts/$artifact_label"
    artifact_host_dir="$(prepare_eval_tool_artifact_dir "$artifact_host_parent" "$label")"
    artifact_scoring_root="${artifact_scoring_parent%/}/$artifact_namespace"

    EVAL_TOOL_RUNTIME_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aka-eval-tools-$(safe_label "$label").XXXXXX")"
    EVAL_TOOL_SOCKET_HOST_DIR="$EVAL_TOOL_RUNTIME_DIR/sockets"
    EVAL_TOOL_ARTIFACT_HOST_ROOT="$artifact_host_dir"
    EVAL_TOOL_ARTIFACT_SCORING_ROOT="$artifact_scoring_root"
    EVAL_TOOL_SELECTED="$(IFS=,; printf '%s' "${eval_tool_ids[*]}")"
    mkdir -p "$EVAL_TOOL_SOCKET_HOST_DIR" "$EVAL_TOOL_RUNTIME_DIR/scratch"
    chmod 0700 "$EVAL_TOOL_RUNTIME_DIR" "$EVAL_TOOL_SOCKET_HOST_DIR"
    export AKA_EVAL_TOOL_SOCKET_HOST_DIR="$EVAL_TOOL_SOCKET_HOST_DIR"
    export AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT="$EVAL_TOOL_ARTIFACT_HOST_ROOT"
    export AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT="$EVAL_TOOL_ARTIFACT_SCORING_ROOT"
    export AKA_EVAL_TOOLS_SELECTED="$EVAL_TOOL_SELECTED"
    eval_tool_container_names=()

    local tool image name scratch socket socket_host_dir attempt runtime_ref runtime_env passwd_host_file
    for tool in "${eval_tool_ids[@]}"; do
        image="$(eval_tool_image "$tool")"
        ensure_eval_tool_image "$tool" "$image"
        runtime_ref="$(docker image inspect --format '{{.Id}}' "$image")"
        [[ "$runtime_ref" == sha256:* ]] \
            || die "Could not resolve immutable image ID for $tool image $image"
        runtime_env="AKA_EVAL_TOOL_RUNTIME_REF_$(printf '%s' "$tool" | tr '[:lower:]' '[:upper:]')"
        printf -v "$runtime_env" '%s' "$runtime_ref"
        export "$runtime_env"
        name="aka-eval-$(safe_label "$label")-${tool//_/-}-$$"
        scratch="$EVAL_TOOL_RUNTIME_DIR/scratch/$tool"
        # Each sidecar receives only its own writable socket directory. The
        # scoring container mounts their parent read-only and selects the
        # matching nested path, so one tool cannot replace another tool's UDS.
        socket_host_dir="$EVAL_TOOL_SOCKET_HOST_DIR/$tool"
        mkdir -p "$scratch/home" "$scratch/cache" "$socket_host_dir"
        chmod 0700 "$socket_host_dir"
        passwd_host_file=""
        if [[ "$tool" == "rocjitsu" ]]; then
            passwd_host_file="$EVAL_TOOL_RUNTIME_DIR/rocjitsu.passwd"
            prepare_rocjitsu_passwd_file "$runtime_ref" "$passwd_host_file"
        fi
        build_eval_tool_docker_args \
            "$tool" "$runtime_ref" "$name" "$socket_host_dir" \
            "$scratch" "$artifact_host_dir" "$runtime_ref" "$passwd_host_file"
        docker "${eval_tool_docker_args[@]}" >/dev/null
        eval_tool_container_names+=("$name")
        socket="$socket_host_dir/$tool.sock"
        # Workers run one synthetic known-bug positive control before exposing
        # the socket. HIP compilation and rocJITsu simulation can take a minute
        # on a cold cache, so readiness is bounded at five minutes.
        for attempt in $(seq 1 600); do
            [[ -S "$socket" ]] && break
            if ! docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
                die "Evaluation-tool sidecar exited before readiness: tool=$tool container=$name"
            fi
            sleep 0.5
        done
        [[ -S "$socket" ]] || die "Timed out waiting for evaluation-tool sidecar: $tool"
        # Publish a stable flat client path only after readiness. The sidecar
        # cannot tamper with this symlink because its RW bind is the nested
        # directory, while the scoring container receives the parent read-only.
        ln -s -- "$tool/$tool.sock" "$EVAL_TOOL_SOCKET_HOST_DIR/$tool.sock"
    done
}

stop_eval_tool_sidecars() {
    local name
    for name in "${eval_tool_container_names[@]:-}"; do
        [[ -z "$name" ]] || docker stop --time 5 "$name" >/dev/null 2>&1 || true
    done
    eval_tool_container_names=()
    unset AKA_EVAL_TOOL_SOCKET_HOST_DIR
    unset AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT
    unset AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT
    unset AKA_EVAL_TOOLS_SELECTED
    unset AKA_SCORING_IMAGE_RUNTIME_REF
    unset AKA_SCORING_IMAGE_REFERENCE
    local tool runtime_env
    for tool in $EVAL_TOOL_ALL; do
        runtime_env="AKA_EVAL_TOOL_RUNTIME_REF_$(printf '%s' "$tool" | tr '[:lower:]' '[:upper:]')"
        unset "$runtime_env"
    done
    if [[ -n "$EVAL_TOOL_RUNTIME_DIR" && -d "$EVAL_TOOL_RUNTIME_DIR" ]]; then
        case "$EVAL_TOOL_RUNTIME_DIR" in
            "${TMPDIR:-/tmp}"/aka-eval-tools-*) rm -rf -- "$EVAL_TOOL_RUNTIME_DIR" ;;
            *) warn "Refusing to remove unexpected eval-tool runtime path: $EVAL_TOOL_RUNTIME_DIR" ;;
        esac
    fi
    EVAL_TOOL_RUNTIME_DIR=""
    EVAL_TOOL_SOCKET_HOST_DIR=""
    EVAL_TOOL_ARTIFACT_HOST_ROOT=""
    EVAL_TOOL_ARTIFACT_SCORING_ROOT=""
    EVAL_TOOL_SELECTED=""
}

# The label that records which checkout files an evaluation-tool image was
# built from (see eval_tool_source_digest).
EVAL_TOOL_SOURCE_LABEL="com.amd.agent-kernel-arena.eval-tool-source"

eval_tool_dockerfile() {
    case "$1" in
        rocjitsu_waitcheck|rocjitsu_consan)
            printf '%s\n' "$HOST_ROOT/docker/eval-tools/rocjitsu-sanitizers/Dockerfile"
            ;;
        *)
            printf '%s\n' "$HOST_ROOT/docker/eval-tools/${1//_/-}/Dockerfile"
            ;;
    esac
}

eval_tool_source_digest() {
    # SHA-256 over the Dockerfile and every checkout path it COPYs. Each image
    # runs its own copy of src/eval_tools, so an image built from other sources
    # would run old tool code.
    local dockerfile="$1" line word
    local -a words sources=()
    while IFS= read -r line; do
        read -r -a words <<<"$line"
        for word in "${words[@]:1:${#words[@]}-2}"; do
            [[ "$word" == --* ]] || sources+=("$word")
        done
    done < <(grep -E '^COPY[[:space:]]' "$dockerfile" | grep -v -- '--from=')
    (
        cd "$HOST_ROOT" || exit 1
        find "${dockerfile#"$HOST_ROOT"/}" "${sources[@]}" -type f \
            ! -name '*.py[cod]' ! -path '*/__pycache__/*' -print0 \
            | LC_ALL=C sort -z | xargs -0 sha256sum
    ) | sha256sum | cut -d' ' -f1
}

build_eval_tool_image() {
    local tool="$1" image="$2" dockerfile target="" source_digest
    dockerfile="$(eval_tool_dockerfile "$tool")"
    case "$tool" in
        rocjitsu_waitcheck|rocjitsu_consan) target="${tool//_/-}-runtime" ;;
    esac
    source_digest="$(eval_tool_source_digest "$dockerfile")"
    # Pull each pinned FROM image through the daemon first. BuildKit resolves a
    # missing base itself and, on hosts whose registry TLS only the daemon
    # trusts, fails; with --pull=false it uses the local copy instead.
    local base
    while IFS= read -r base; do
        docker image inspect "$base" >/dev/null 2>&1 || docker pull -q "$base" >&2 \
            || die "Cannot pull $base for evaluation-tool image $image"
    done < <(sed -nE 's/^ARG (BASE_IMAGE|BUILDER_IMAGE)=(.+)$/\2/p' "$dockerfile")
    local -a build_args=(build --pull=false --label "$EVAL_TOOL_SOURCE_LABEL=$source_digest" -f "$dockerfile" -t "$image")
    [[ -z "$target" ]] || build_args+=(--target "$target")
    docker "${build_args[@]}" "$HOST_ROOT"
}

ensure_eval_tool_image() {
    # Default tools run without a separate build step: a missing default image
    # is built once per host, and one built from other tool sources is rebuilt.
    # An overridden image must already exist and is used as given.
    local tool="$1" image="$2" tool_upper expected actual
    tool_upper="$(printf '%s' "$tool" | tr '[:lower:]' '[:upper:]')"
    local env_name="AKA_EVAL_TOOL_IMAGE_${tool_upper}"
    if docker image inspect "$image" >/dev/null 2>&1; then
        expected="$(eval_tool_source_digest "$(eval_tool_dockerfile "$tool")")"
        actual="$(docker image inspect --format "{{ index .Config.Labels \"$EVAL_TOOL_SOURCE_LABEL\" }}" "$image" \
            2>/dev/null || true)"
        [[ "$actual" != "$expected" ]] || return 0
        if [[ -n "${!env_name:-}" ]]; then
            warn "Evaluation-tool image $image ($env_name) was not built from this checkout's tool sources"
            return 0
        fi
        echo "Rebuilding evaluation-tool image $image: it was built from other tool sources" >&2
    else
        [[ -z "${!env_name:-}" ]] || die "Evaluation-tool image $image ($env_name) is not present on this host"
        echo "Building missing evaluation-tool image $image" >&2
    fi
    build_eval_tool_image "$tool" "$image" >&2 || die "Failed to build evaluation-tool image $image"
}

build_eval_tool_images() {
    select_runtime_for_host
    [[ "$SELECTED_GPU_ARCH" == "gfx950" ]] \
        || die "Tool images currently have verified build locks only for gfx950"
    local tool
    for tool in $EVAL_TOOL_ALL; do
        build_eval_tool_image "$tool" "$(eval_tool_image "$tool")"
    done
}

build_docker_args() {
    local interactive="${1:-0}"
    # Which agent CLIs to provision, and whether their absence is fatal.
    # Defaults (no caller override) are best-effort over all three — used by
    # interactive `shell`/`smoke` so any installed agent works.
# Use `-` (not `:-`) so an explicitly-empty REQUIRED_AGENTS means "no agents"
# (e.g. setup-flydsl), while unset falls back to all three.
    local agents="${REQUIRED_AGENTS-codex claude_code cursor}"
    local strict="${AGENTS_STRICT:-0}"
    local container_home="${AKA_CONTAINER_HOME:-$HOST_HOME}"
    local codex_home="${AKA_CODEX_HOME:-$container_home/.codex}"
    local cache_suffix="${AKA_CACHE_SUFFIX:-}"
    local cache_postfix=""
    local container_username
    # Arbitrary host UIDs need not exist in the image's passwd database.
    # Python getpass (used by TorchInductor/AITER) also accepts USER/LOGNAME.
    container_username="$(id -un 2>/dev/null)" || container_username="aka-$HOST_UID"
    local runtime_path="$container_path"
    if agent_list_contains "$agents" deepseek_harness; then
        runtime_path="/opt/dsh-node/bin:$runtime_path"
    fi
    if agent_list_contains "$agents" qwen_code; then
        runtime_path="/opt/qwen-node/bin:$runtime_path"
    fi

    if [[ -n "$cache_suffix" ]]; then
        cache_suffix="${cache_suffix//[^A-Za-z0-9_.-]/_}"
        cache_postfix="-$cache_suffix"
    fi

    [[ -n "$SELECTED_IMAGE" ]] || select_runtime_for_host
    # Parallel runs finish their preflight before starting any workers, so the
    # first container builds a missing default and subsequent containers reuse it.
    ensure_runtime_image
    local scoring_image_reference="$SELECTED_IMAGE"
    if [[ -n "${AKA_EVAL_TOOL_SOCKET_HOST_DIR:-}" ]]; then
        scoring_image_reference="${AKA_SCORING_IMAGE_REFERENCE:?missing verified scoring image reference}"
    fi

    docker_args=(run --rm --entrypoint bash)
    # A GPU fault makes the runtime write the device memory out as a core file: hundreds of GB per
    # card, into the process's working directory and, through the host's crash handler, onto the
    # system disk. A worker has no use for it. The limit is one byte, not zero: where the host pipes
    # core dumps to a crash handler the size limit is not applied to the pipe, and the kernel skips
    # the dump only for this value.
    docker_args+=(--ulimit core=1 -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1)
    unset _MOUNTED_TARGETS
    declare -gA _MOUNTED_TARGETS=()
    if [[ "$interactive" == "1" && -t 0 ]]; then
        docker_args+=(-it)
    fi

    case "${AKA_DOCKER_PRIVILEGED:-1}" in
        1)
            docker_args+=(--ipc=host --privileged
                --cap-add=SYS_ADMIN --cap-add=SYS_PTRACE --security-opt=seccomp=unconfined)
            ;;
        0) ;;
        *) die "AKA_DOCKER_PRIVILEGED must be 0 or 1" ;;
    esac
    case "${AKA_DOCKER_NETWORK:-}" in
        "") [[ "${AKA_DOCKER_PRIVILEGED:-1}" != 1 ]] || docker_args+=(--network=host) ;;
        host|bridge|none) docker_args+=("--network=$AKA_DOCKER_NETWORK") ;;
        *) die "AKA_DOCKER_NETWORK must be host, bridge or none" ;;
    esac
    docker_args+=(
        --user "${HOST_UID}:${HOST_GID}"
        -e "HOME=${container_home}"
        -e "USER=${container_username}"
        -e "LOGNAME=${container_username}"
        -e "CODEX_HOME=${codex_home}"
        -e "XDG_CACHE_HOME=/tmp/agent-cache${cache_postfix}"
        -e "MPLCONFIGDIR=/tmp/matplotlib${cache_postfix}"
        -e "TORCH_EXTENSIONS_DIR=/tmp/torch-extensions${cache_postfix}"
        -e "TRITON_CACHE_DIR=/tmp/triton-cache${cache_postfix}"
        -e "PYTHONUSERBASE=${CONTAINER_WORKDIR}/.aka-pyuserbase"
        -e "MIOPEN_USER_DB_PATH=/tmp/miopen-cache${cache_postfix}"
        -e "MIOPEN_CACHE_DIR=/tmp/miopen-cache${cache_postfix}"
        -e "MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-cache${cache_postfix}"
        -e "AGENT_KERNEL_ARENA_DOCKER=1"
        -e "AGENT_KERNEL_ARENA_WORKDIR=${CONTAINER_WORKDIR}"
        -e "AGENT_KERNEL_ARENA_GPU_ARCH=${SELECTED_GPU_ARCH}"
        # Bind ordinary runs as well as tool-enabled runs to their selected
        # runtime. Materialization and session resume compare this identity.
        -e "AKA_SCORING_IMAGE_REFERENCE=$scoring_image_reference"
        -e "AKA_REQUIRED_PROFILERS=${AKA_REQUIRED_PROFILERS:-}"
        -e "PYTORCH_ROCM_ARCH=${SELECTED_GPU_ARCH}"
        -e "AGENT_STATE_MOUNT_ROOT=${AGENT_STATE_MOUNT_ROOT}"
        -e "PATH=${runtime_path}"
        -w "$CONTAINER_WORKDIR"
    )

    # ROCr's socket IPC binds an abstract Unix socket named after the process's
    # PID in its PID namespace. Workers on the host network share one network
    # namespace, where two workers' ranks with equal PIDs collide and
    # hipIpcGetMemHandle fails (issue #166). The legacy KFD IPC path binds no
    # socket, but it needs the DKMS amdgpu driver. Multi-GPU tasks run only on
    # gfx950, so only gfx950 defaults to it; AKA_HIP_IPC_LEGACY overrides that.
    local hip_ipc_legacy="${AKA_HIP_IPC_LEGACY:-}"
    if [[ -z "$hip_ipc_legacy" && "$SELECTED_GPU_ARCH" == "gfx950" ]]; then
        hip_ipc_legacy=1
    fi
    case "$hip_ipc_legacy" in
        "") ;;
        0|1) docker_args+=(-e "HSA_ENABLE_IPC_MODE_LEGACY=$hip_ipc_legacy") ;;
        *) die "AKA_HIP_IPC_LEGACY must be 0 or 1" ;;
    esac

    local sdk_core_runtime="$EVAL_TOOL_SCORING_SDK_RUNTIME"
    case "$scoring_image_reference" in
        "$GFX950_V0520_DOCKER_IMAGE"|"$GFX950_V0520_IMMUTABLE_IMAGE"|"${GFX950_V0520_DOCKER_IMAGE}@${GFX950_V0520_IMMUTABLE_IMAGE##*@}")
            sdk_core_runtime=1
            ;;
    esac
    if [[ "$sdk_core_runtime" == "1" ]]; then
        # The image's own rocprofv3 entry point aborts when it is given a workload. The wrapper runs
        # the SDK core package's profiler instead. It is mounted read-only outside the checkout: a
        # confined agent can read it there and cannot rewrite it. The file is part of the checkout,
        # like the rest of the framework: a process that may write the checkout (an unconfined
        # agent) can edit it there, and the sandbox does not mediate a change of its mode.
        docker_args+=(-e "AKA_ROCM_SDK_CORE_RUNTIME=1" -e "AKA_RUNTIME_BIN=${RUNTIME_BIN_MOUNT}"
            -v "${HOST_ROOT}/src/scripts/rocm_sdk_runtime.py:${RUNTIME_BIN_MOUNT}/rocprofv3:ro")
    fi

    if [[ -n "$SERVING_RUNTIME_DIR" ]]; then
        docker_args+=(-v "$SERVING_RUNTIME_DIR:/run/aka-serving:ro"
            -e "AKA_SERVING_SOCKET=/run/aka-serving/eval.sock")
    fi

    # GEAK's claude-agent-sdk is installed with `pip install --target` into
    # this host-mounted dir (see container_setup_geak). Only put it on
    # a GEAK-only root for the bootstrap to qualify by Python ABI and prepend
    # to PYTHONPATH. A ROCm image upgrade can change that ABI.
    # Do not replace the image's PYTHONPATH: it can supply AITER/source imports.
    if [[ "$GEAK_RUNTIME" == "1" ]]; then
        docker_args+=(-e "AKA_GEAK_SDK_PATH=${CONTAINER_WORKDIR}/.aka-pyuserbase/geak-sdk")
    fi
    # Hyperloom[forge] is installed the same way from the pinned checkout
    # (see container_setup_forge), isolated by interpreter, image and revision,
    # and prepended only for Forge runs.
    if [[ "$FORGE_RUNTIME" == "1" ]]; then
        local forge_image_id
        forge_image_id="$(docker image inspect --format '{{.Id}}' "$SELECTED_IMAGE")" \
            || die "Could not resolve the Forge runtime image identity"
        [[ -n "$forge_image_id" ]] || die "Forge runtime image identity is empty"
        docker_args+=(
            -e "AKA_FORGE_ENGINE_CACHE=${CONTAINER_WORKDIR}/.aka-pyuserbase/forge-engine"
            -e "AKA_FORGE_ENGINE_REVISION=$FORGE_ENGINE_REVISION"
            -e "AKA_FORGE_ENGINE_IMAGE_ID=$forge_image_id"
        )
    fi

    # Explicit DeepSeek runs alone receive these provider variables. Pass names,
    # not secret values, so Docker argv/logs do not expose the API key.
    if agent_list_contains "$agents" deepseek_harness; then
        local dsh_env_var
        for dsh_env_var in DEEPSEEK_API_KEY DEEPSEEK_BASE_URL; do
            if [[ -n "${!dsh_env_var:-}" ]]; then
                docker_args+=(-e "$dsh_env_var")
            fi
        done
    fi

    # Explicit Qwen Code runs alone receive the endpoint and its key, by name as above.
    if agent_list_contains "$agents" qwen_code; then
        local qwen_env_var
        for qwen_env_var in QWEN_API_KEY QWEN_BASE_URL; do
            if [[ -n "${!qwen_env_var:-}" ]]; then
                docker_args+=(-e "$qwen_env_var")
            fi
        done
    fi

    # These known gfx950 images ship root-owned AITER/FlyDSL caches, and their
    # /tmp/aiter_configs directory is not writable by the host UID used below.
    # Keep these overrides tied to their references so custom images and
    # other GPU architectures retain their existing cache behavior.
    if uses_gfx950_aiter_cache_overrides; then
        docker_args+=(
            -e "AITER_JIT_DIR=/tmp/aiter-jit${cache_postfix}"
            -e "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache${cache_postfix}"
            --tmpfs "/tmp/aiter_configs:rw,uid=${HOST_UID},gid=${HOST_GID},mode=1777"
        )
    fi

    if [[ "$SELECTED_GPU_ARCH" == "gfx1201" || "$SELECTED_GPU_ARCH" == "gfx1100" ]]; then
        # AITER's repository and installed-package builds use separate caches.
        # The host-UID container does not have a writable host-home mount.
        docker_args+=(
            -e "AITER_ROOT_DIR=/tmp/aiter-root${cache_postfix}"
            -e "AITER_JIT_DIR=/tmp/aiter-jit${cache_postfix}"
        )
    fi
    if [[ "$SELECTED_GPU_ARCH" == "gfx1100" ]]; then
        # FlyDSL compiles into ~/.flydsl by default, which is not writable here.
        docker_args+=(-e "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache${cache_postfix}")
    fi

    if [[ -n "${AKA_VISIBLE_GPU:-}" ]]; then
        local logical_gpu="${AKA_LOGICAL_GPU:-0}"
        if [[ -z "${AKA_LOGICAL_GPU:-}" && "${AKA_VISIBLE_GPU}" == *,* ]]; then
            logical_gpu="$(python3 -c 'import sys; print(",".join(str(i) for i in range(len(sys.argv[1].split(",")))))' "$AKA_VISIBLE_GPU")"
        fi
        docker_args+=(
            -e "AGENT_KERNEL_ARENA_HOST_GPU_ID=${AKA_VISIBLE_GPU}"
            -e "ROCR_VISIBLE_DEVICES=${AKA_VISIBLE_GPU}"
            -e "HIP_VISIBLE_DEVICES=${logical_gpu}"
            -e "CUDA_VISIBLE_DEVICES=${logical_gpu}"
            -e "GPU_DEVICE_ORDINAL=${logical_gpu}"
        )
    fi
    if [[ -n "${AKA_WORKER_ID:-}" ]]; then
        docker_args+=(-e "AGENT_KERNEL_ARENA_WORKER_ID=${AKA_WORKER_ID}")
    fi
    if [[ "${AKA_DEDICATED_CONTAINER:-0}" == "1" ]]; then
        # Lets the framework sweep agent leftovers before final evaluation;
        # never set for shells or preflight where other processes are legitimate.
        docker_args+=(-e "AGENT_KERNEL_ARENA_DEDICATED_CONTAINER=1")
    fi
    if [[ "${AGENT_HOME_ISOLATION:-0}" == "1" ]]; then
        docker_args+=(-e "AGENT_KERNEL_ARENA_ISOLATED_HOME=1")
    fi
    if agent_list_contains "$agents" claude_code && [[ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
        docker_args+=(-e CLAUDE_CODE_OAUTH_TOKEN)
    fi
    # Forward the host's Claude / Anthropic auth+config only for GEAK and Forge
    # execution containers that provision Claude Code. Requiring both conditions
    # keeps existing Claude/task-validator runs unchanged and prevents setup-geak
    # and setup-forge (which have no agent CLI) from receiving runtime
    # credentials. Each var is passed by name only (no "=value") so secrets stay
    # out of argv / process listings.
    if [[ "$GEAK_RUNTIME" == "1" || "$FORGE_RUNTIME" == "1" ]] && agent_list_contains "$agents" claude_code; then
        local claude_env_var
        for claude_env_var in \
            ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_BASE_URL ANTHROPIC_CUSTOM_HEADERS \
            ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL \
            ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
            CLAUDE_CODE_SUBAGENT_MODEL API_TIMEOUT_MS \
            CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS \
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC \
            NODE_EXTRA_CA_CERTS SSL_CERT_FILE CURL_CA_BUNDLE \
            REQUESTS_CA_BUNDLE NODE_TLS_REJECT_UNAUTHORIZED; do
            if [[ -n "${!claude_env_var:-}" ]]; then
                docker_args+=(-e "$claude_env_var")
            fi
        done
    fi

    # GPU device nodes are group-owned (ROCm): /dev/dri/renderD* by `render` and
    # /dev/kfd by `render` or `video` depending on the host's udev rules. Add the
    # non-root container user to both supplementary groups so it can reach the ROCm
    # compute device (otherwise torch.cuda is unavailable).
    local gpu_grp gpu_gid
    for gpu_grp in render video; do
        gpu_gid="$(getent group "$gpu_grp" 2>/dev/null | cut -d: -f3 || true)"
        if [[ -n "$gpu_gid" ]]; then
            docker_args+=(--group-add "$gpu_gid")
        fi
    done

    add_device_if_present /dev/kfd
    add_device_if_present /dev/dri
    # Spur authorizes Docker device passthrough against the active allocation
    # and rejects /dev/mem. It is not required by AgentKernelArena's kernel
    # tasks, so the Slurm wrapper disables this optional mount explicitly.
    if [[ "${AKA_SKIP_DEV_MEM:-0}" != "1" ]]; then
        add_device_if_present /dev/mem
    fi

    if [[ -n "$SIKL_BUILDER_INPUT_HOST" ]]; then
        # The builder needs only its input bundle, drafts/evidence and explicit
        # output directory. Keep framework code and source data read-only.
        add_mount "$HOST_ROOT" "$CONTAINER_WORKDIR" ro
        add_mount "$SIKL_BUILDER_INPUT_HOST" /sikl-input ro
        add_mount "$SIKL_BUILDER_CONFIG_HOST" /sikl-config.yaml ro
        add_mount "$HOST_ROOT/$SIKL_BUILDER_ARTIFACT_REL" "$CONTAINER_WORKDIR/$SIKL_BUILDER_ARTIFACT_REL"
        add_mount "$HOST_ROOT/$SIKL_BUILDER_OUTPUT_REL" "$CONTAINER_WORKDIR/$SIKL_BUILDER_OUTPUT_REL"
        docker_args+=(-e "AGENT_KERNEL_ARENA_IMAGE=$SELECTED_IMAGE")
    elif [[ -n "$QUALITY_LOOP_ARTIFACT_REL" || -n "$QUALITY_LOOP_WORKTREE_REL" ]]; then
        [[ -n "$QUALITY_LOOP_ARTIFACT_REL" && -n "$QUALITY_LOOP_WORKTREE_REL" ]] \
            || die "quality_loop requires both artifact and worktree mount paths"
        require_path "$HOST_ROOT/$QUALITY_LOOP_ARTIFACT_REL" "quality_loop artifact directory"
        require_path "$HOST_ROOT/$QUALITY_LOOP_WORKTREE_REL" "quality_loop worktree"
        add_mount "$HOST_ROOT" "$CONTAINER_WORKDIR" ro
        add_mount \
            "$HOST_ROOT/$QUALITY_LOOP_ARTIFACT_REL" \
            "$CONTAINER_WORKDIR/$QUALITY_LOOP_ARTIFACT_REL"
        add_mount \
            "$HOST_ROOT/$QUALITY_LOOP_WORKTREE_REL" \
            "$CONTAINER_WORKDIR/$QUALITY_LOOP_WORKTREE_REL"
    else
        add_mount "$HOST_ROOT" "$CONTAINER_WORKDIR"
    fi
    # Keep normal discovery and session behavior unchanged. Mount only selected
    # host-frozen recipe packages, read-only, after their parent checkout mount.
    append_serving_task_mounts
    # A scoring container receives the per-worker Unix-socket directory and its
    # dedicated report tree. Tool images, credentials, Docker access, and the
    # rest of the experiments/workspace tree never enter a sidecar writable.
    if [[ -n "${AKA_EVAL_TOOL_SOCKET_HOST_DIR:-}" ]]; then
        local artifact_host_namespace artifact_scoring_namespace
        local artifact_host_label artifact_scoring_label
        [[ -d "$AKA_EVAL_TOOL_SOCKET_HOST_DIR" ]] \
            || die "evaluation-tool socket directory not found: $AKA_EVAL_TOOL_SOCKET_HOST_DIR"
        add_mount \
            "$AKA_EVAL_TOOL_SOCKET_HOST_DIR" \
            "$EVAL_TOOL_SOCKET_CONTAINER_DIR" ro
        [[ -d "${AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT:-}" ]] \
            || die "evaluation-tool artifact directory not found: ${AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT:-unset}"
        [[ "${AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT:-}" == /* ]] \
            || die "evaluation-tool scoring artifact root must be absolute"
        artifact_host_namespace="${AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT%/*}"
        artifact_scoring_namespace="${AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT%/*}"
        artifact_host_label="${AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT##*/}"
        artifact_scoring_label="${AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT##*/}"
        [[ "${artifact_host_namespace##*/}" == ".eval-tool-artifacts" \
            && "${artifact_scoring_namespace##*/}" == ".eval-tool-artifacts" ]] \
            || die "evaluation-tool artifact roots must use the .eval-tool-artifacts namespace"
        [[ -n "$artifact_host_label" && "$artifact_host_label" == "$artifact_scoring_label" ]] \
            || die "evaluation-tool host/scoring worker labels must match"
        [[ -d "$artifact_host_namespace" ]] \
            || die "evaluation-tool artifact namespace not found: $artifact_host_namespace"
        # The broad repository mount is writable in ordinary/parallel runs.
        # Hide its artifact namespace behind a read-only bind, then over-mount
        # only this worker's validated child as writable. A sibling worker can
        # neither alter reports nor swap another worker's bind source by symlink.
        add_mount \
            "$artifact_host_namespace" \
            "$artifact_scoring_namespace" ro
        add_mount \
            "$AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT" \
            "$AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT"
        docker_args+=(
            -e "AKA_EVAL_TOOL_SOCKET_DIR=$EVAL_TOOL_SOCKET_CONTAINER_DIR"
            -e "AKA_EVAL_TOOL_SCORING_ROOT=$CONTAINER_WORKDIR"
            -e "AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT=$AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT"
            -e "AKA_SCORING_IMAGE_RUNTIME_REF=${AKA_SCORING_IMAGE_RUNTIME_REF:?missing verified scoring image ID}"
        )
        if [[ -n "${AKA_EVAL_TOOLS_SELECTED:-}" ]]; then
            docker_args+=(-e "AKA_EVAL_TOOLS_SELECTED=${AKA_EVAL_TOOLS_SELECTED}")
        fi
        local eval_tool runtime_env
        for eval_tool in $EVAL_TOOL_ALL; do
            runtime_env="AKA_EVAL_TOOL_RUNTIME_REF_$(printf '%s' "$eval_tool" | tr '[:lower:]' '[:upper:]')"
            if [[ -n "${!runtime_env:-}" ]]; then
                docker_args+=(-e "$runtime_env=${!runtime_env}")
            fi
        done
    fi
    # Persistent pip user-base (PYTHONUSERBASE) so `make docker-setup-flydsl` survives
    # across runs. It lives INSIDE the repo dir, which is already bind-mounted above and
    # is owned by the host user — this avoids a separate mount whose source the docker
    # daemon would have to create (which fails on NFS/root-squashed homes).
    mkdir -p "$HOST_ROOT/.aka-pyuserbase" 2>/dev/null || true
    local _agent
    for _agent in $agents; do
        mount_agent "$_agent" "$strict"
    done

    # Mount the pinned GEAK checkout only for GEAK runs so an exported
    # host setting does not change the container surface for existing agents.
    # The v2 adapter also reads git identity and perf_knowledge in its parent.
    if [[ "$GEAK_RUNTIME" == "1" && ( -n "${GEAK_HOME:-}" || -n "${GEAK_V4_WORKFLOW_DIR:-}" ) ]]; then
        local geak_dir geak_root
        if [[ -n "${GEAK_HOME:-}" ]]; then
            geak_root="$GEAK_HOME"
        else
            geak_root="$(dirname "${GEAK_V4_WORKFLOW_DIR%/}")"
        fi
        geak_dir="$(cd "$geak_root" 2>/dev/null && pwd || true)"
        if [[ -n "$geak_dir" && -d "$geak_dir" ]]; then
            add_mount "$geak_dir" "$geak_dir" ro
            docker_args+=(-e "GEAK_HOME=$geak_dir" -e "GEAK_V4_WORKFLOW_DIR=$geak_dir/kernel_workflow")
        elif [[ "$strict" == "1" ]]; then
            die "GEAK checkout is not a directory: $geak_root"
        else
            warn "GEAK checkout is not a directory: $geak_root; skipping GEAK mount"
        fi
    fi

    # The pinned Hyperloom checkout is the Forge engine's install source and
    # stays read-only; container_setup_forge refuses a run without it.
    if [[ "$FORGE_RUNTIME" == "1" ]]; then
        add_mount "$FORGE_SOURCE_ROOT" "$FORGE_SOURCE_ROOT" ro
        docker_args+=(-e "HYPERLOOM_ROOT=$FORGE_SOURCE_ROOT")
    fi

    # The base image lacks the GNU `time` binary and the container runs as a
    # non-root user (so it cannot apt-install it). Bind-mount the host binary
    # read-only so commands that invoke `/usr/bin/time` do not fail with 127.
    if [[ -x /usr/bin/time ]]; then
        add_mount /usr/bin/time /usr/bin/time ro
    fi

    if [[ -e "$HOST_HOME/.gitconfig" ]]; then
        add_mount "$HOST_HOME/.gitconfig" "$HOST_HOME/.gitconfig" ro
    fi

    # GPU leases (a gpu_sharing section in the run config). Every container of the run is
    # told the count, which the framework checks against the run config. Only
    # worker containers get the lease shim (preloaded into every process through
    # /etc/ld.so.preload, which the non-root container user cannot change), this
    # worker's lease directory, the node-wide locks, the host sampler's records,
    # and the labels the sampler names their processes by.
    if [[ -n "${AKA_GPU_SHARING:-}" ]]; then
        docker_args+=(-e "AGENT_KERNEL_ARENA_GPU_SHARING=${AKA_GPU_SHARING}")
        if [[ -n "${AKA_GPU_LEASE_WORKER_DIR:-}" ]]; then
            add_mount "$AKA_GPU_LEASE_WORKER_DIR" /run/aka-gpu
            add_mount "$AKA_GPU_LEASE_ROOT/locks" /run/aka-gpu/locks
            add_mount "$AKA_GPU_LEASE_ROOT/lib" /run/aka-gpu/lib ro
            add_mount "$AKA_GPU_LEASE_ROOT/audit" /run/aka-gpu/audit ro
            add_mount "$AKA_GPU_LEASE_ROOT/ld.so.preload" /etc/ld.so.preload ro
            docker_args+=(
                -e "AGENT_KERNEL_ARENA_GPU_LEASE_OWNER=${AKA_GPU_LEASE_RUN}/${AKA_WORKER_ID}"
                --label "aka.run=${AKA_GPU_LEASE_RUN}" --label "aka.worker=${AKA_WORKER_ID}"
            )
        fi
    fi

    docker_args+=("$SELECTED_IMAGE")
}

docker_exec() {
    local interactive="${1:-0}"
    shift
    # A subshell: it owns what build_docker_args stages for this one container (the reduced copy
    # of a login file), and its EXIT trap removes that however the container ends, without
    # replacing a trap of the caller.
    (
        trap remove_agent_state_stage EXIT
        build_docker_args "$interactive"
        docker "${docker_args[@]}" -lc 'cd "$AGENT_KERNEL_ARENA_WORKDIR" && if [[ -n "${AKA_GEAK_SDK_PATH:-}" ]]; then export AKA_GEAK_SDK_PATH="${AKA_GEAK_SDK_PATH}/$(python -c "import sys; print(sys.implementation.cache_tag)")"; export PYTHONPATH="${AKA_GEAK_SDK_PATH}${PYTHONPATH:+:$PYTHONPATH}"; fi && if [[ -n "${AKA_FORGE_ENGINE_CACHE:-}" ]]; then AKA_FORGE_ENGINE_PATH="$(python src/scripts/forge_runtime.py path --cache "$AKA_FORGE_ENGINE_CACHE" --revision "$AKA_FORGE_ENGINE_REVISION" --image-id "$AKA_FORGE_ENGINE_IMAGE_ID")" || exit; export AKA_FORGE_ENGINE_PATH; export PYTHONPATH="${AKA_FORGE_ENGINE_PATH}${PYTHONPATH:+:$PYTHONPATH}"; fi && if [[ "${AKA_ROCM_SDK_CORE_RUNTIME:-0}" == "1" ]]; then sdk_library_path="$(python src/scripts/rocm_sdk_runtime.py --print-library-path)" && export LD_LIBRARY_PATH="$sdk_library_path" && export PATH="${AKA_RUNTIME_BIN}:$PATH"; fi && if [[ "${AGENT_KERNEL_ARENA_ISOLATED_HOME:-0}" == "1" ]]; then bash src/scripts/docker_benchmark.sh _container_prepare_worker_home; fi && exec "$@"' _ "$@"
    )
}

extract_config_name() {
    local config="$DEFAULT_RUN_CONFIG"
    local arg
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --config_name)
                shift
                [[ $# -gt 0 ]] || die "--config_name requires a value"
                config="$1"
                ;;
            --config_name=*)
                config="${arg#--config_name=}"
                ;;
        esac
        shift || true
    done
    printf '%s\n' "$config"
}

extract_quality_loop_config() {
    local config="agents/quality_loop/agent_config.yaml"
    local arg
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --config)
                shift
                [[ $# -gt 0 ]] || die "--config requires a value"
                config="$1"
                ;;
            --config=*)
                config="${arg#--config=}"
                ;;
        esac
        shift || true
    done
    printf '%s\n' "$config"
}

extract_quality_loop_resume() {
    local arg
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --resume)
                shift
                [[ $# -gt 0 ]] || die "--resume requires a run ID"
                printf '%s\n' "$1"
                return
                ;;
            --resume=*)
                printf '%s\n' "${arg#--resume=}"
                return
                ;;
        esac
        shift || true
    done
}

container_smoke() {
    python - <<'PY'
import importlib
import os
import shutil
import sys

print(f"python={sys.executable}")
print(f"version={sys.version.split()[0]}")

selected_arch = os.environ.get("AGENT_KERNEL_ARENA_GPU_ARCH")
for cmd in ("hipcc",):
    path = shutil.which(cmd)
    if not path:
        raise SystemExit(f"missing command: {cmd}")
    print(f"{cmd}={path}")

# Core correctness and graph/event timing do not launch a profiler. Report
# binary availability separately; it does not attest profiling support on this
# device, or that any candidate was analyzed. Optional evaluation-tool sidecars
# retain their own capability and evidence gates.
profilers = ("rocprof-compute", "rocprofv3")
required = set(os.environ.get("AKA_REQUIRED_PROFILERS", "").replace(",", " ").split())
unknown = required.difference(profilers)
if unknown:
    raise SystemExit(f"unknown required profiler(s): {', '.join(sorted(unknown))}")
for profiler in profilers:
    path = shutil.which(profiler)
    print(f"{profiler}={path or 'optional-missing'}")
    if profiler in required and not path:
        raise SystemExit(f"missing required profiler: {profiler}")

for mod_name in ("torch", "triton", "pytest", "yaml", "numpy"):
    mod = importlib.import_module(mod_name)
    print(f"{mod_name}=ok {getattr(mod, '__version__', '')}")

try:
    flydsl = importlib.import_module("flydsl")
    print(f"flydsl=ok {getattr(flydsl, '__version__', '')}")
except ModuleNotFoundError:
    print("flydsl=optional-missing (run `make docker-setup-flydsl` before FlyDSL tasks)")

import torch
print(f"torch_cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is False")
print(f"torch_cuda_device={torch.cuda.get_device_name(0)}")
actual_arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
if actual_arch:
    print(f"torch_cuda_arch={actual_arch}")
if selected_arch and actual_arch and not actual_arch.startswith(selected_arch):
    raise SystemExit(
        f"selected GPU arch {selected_arch} does not match visible device arch {actual_arch}; "
        "fix target_gpu_model for experiment runs, or use AKA_GPU_ARCH only for shell/smoke diagnostics"
    )

# Product-qualified models (W7900) also require the board's marketing name; a
# gfx11 device without one is refused. Preflight passes the run config.
from src.gpu_identity import smoke_identity_lines
for identity_line in smoke_identity_lines(selected_arch, os.environ.get("AKA_SMOKE_CONFIG") or None):
    print(identity_line)

# Device discovery and memory copies can succeed even when the first actual
# kernel crashes. Exercise arithmetic and validate its result before task work.
host_values = torch.arange(32, dtype=torch.float32)
device_values = host_values.to("cuda:0")
device_result = device_values + 2.0
torch.cuda.synchronize()
if not torch.equal(device_result.cpu(), host_values + 2.0):
    raise SystemExit("GPU arithmetic smoke produced incorrect values")
print("torch_gpu_numerical_smoke=PASS")
PY
}

container_check_agents() {
    # Verify only the requested agents (default: all three). Driven by the same
    # agent set as the mounts, so a single-agent run does not require the others.
    local agents="$*"
    [[ -n "$agents" ]] || agents="codex claude_code cursor"
    AKA_CHECK_AGENTS="$agents" python - <<'PY'
import json
import os
import shutil
import subprocess

agents = os.environ.get("AKA_CHECK_AGENTS", "").split()


def require_cmd(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"missing command: {name}")
    print(f"{name}={path}")
    return path


def run_checked(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed with exit {proc.returncode}:\n{output[:1000]}")
    return output.strip()


if "codex" in agents:
    require_cmd("codex")
    codex_status = run_checked(["codex", "login", "status"])
    codex_line = next((line for line in codex_status.splitlines() if "Logged in" in line), codex_status.splitlines()[-1])
    print(f"codex_status={codex_line}")

if "deepseek_harness" in agents:
    from agents.deepseek_harness.launch_agent import check_installation
    print(check_installation())

if "qwen_code" in agents:
    from agents.qwen_code.launch_agent import check_installation
    print(check_installation())

if "claude_code" in agents:
    require_cmd("claude")
    claude_version = run_checked(["claude", "--version"]).splitlines()[-1]
    claude_status_raw = run_checked(["claude", "auth", "status"])
    claude_status = json.loads(claude_status_raw)
    if not claude_status.get("loggedIn"):
        raise SystemExit("claude is not logged in")
    print(
        "claude_status=loggedIn "
        f"authMethod={claude_status.get('authMethod')} "
        f"subscriptionType={claude_status.get('subscriptionType')} "
        f"version={claude_version}"
    )
    # Which login the run's sessions use, and what goes with it. Both lines come from the CLI's
    # local state: they do not show that the provider accepts the login.
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        print("claude_login=CLAUDE_CODE_OAUTH_TOKEN (long-lived token; a run renews nothing)")
    else:
        # The CLI names the end of a browser sign-in on a line of its own (dates only).
        text_status = subprocess.run(["claude", "auth", "status", "--text"], capture_output=True, text=True,
                                     check=False, timeout=30).stdout
        sign_in = next((line.strip() for line in text_status.splitlines() if line.strip().startswith("Sign-in")), None)
        print("claude_login=copy of the host's login files"
              + (f" ({sign_in})" if sign_in else " (the CLI reports no end of the sign-in)")
              + ". Sessions fail once the sign-in ends, and a login renewed inside a worker is not"
              " written back to the host; see docs/how-to/agents.md#agent-logins-in-a-run")

if "cursor" in agents:
    require_cmd("cursor-agent")
    cursor_version = run_checked(["cursor-agent", "--version"]).splitlines()[-1]
    cursor_status = json.loads(run_checked(["cursor-agent", "status", "--format", "json"]))
    if not cursor_status.get("isAuthenticated"):
        raise SystemExit("cursor-agent is not authenticated")
    print(
        "cursor_status=authenticated "
        f"hasAccessToken={cursor_status.get('hasAccessToken')} "
        f"hasRefreshToken={cursor_status.get('hasRefreshToken')} "
        f"version={cursor_version}"
    )

if "grok_build" in agents:
    require_cmd("grok")
    grok_version = run_checked(["grok", "--version"]).splitlines()[-1]
    # `grok whoami` names the account and its team. Nothing it prints is repeated here, also
    # when it fails: only whether it reports a login.
    whoami = subprocess.run(["grok", "whoami"], capture_output=True, text=True, check=False, timeout=30)
    if whoami.returncode != 0 or "Logged in" not in (whoami.stdout or "") + (whoami.stderr or ""):
        raise SystemExit(f"grok is not logged in (grok whoami exited {whoami.returncode})")
    print(f"grok_status=logged_in version={grok_version}")
PY
}

container_preflight() {
    local config_name="${1:-$DEFAULT_RUN_CONFIG}"
    AKA_SMOKE_CONFIG="$config_name" container_smoke
    # Only verify the agent(s) this config actually uses (mounts are scoped the same way).
    # A deterministic-only audit (qa_auditor with backend none) needs no agent CLI.
    local required
    required="$(resolve_required_agents "$config_name")"
    if [[ -n "${required// /}" ]]; then
        container_check_agents $required
    fi
    # GEAK aliases all use the same v2 SDK and pinned engine.
    case "$(read_agent_template "$config_name")" in
        geak|geak_v4)
            container_setup_geak
            container_check_geak
            ;;
        forge|forge_operator2flydsl)
            container_setup_forge
            container_check_forge
            ;;
    esac
python - "$config_name" <<'PY'
import pathlib
import sys

import yaml

config_path = pathlib.Path(sys.argv[1])
if not config_path.exists():
    raise SystemExit(f"config file not found: {config_path}")

config = yaml.safe_load(config_path.read_text()) or {}
if not isinstance(config, dict):
    raise SystemExit(f"config file must contain a mapping: {config_path}")

print(f"config_ok={config_path}")
PY
}

container_setup_flydsl() {
    # If the image already provides FlyDSL, do nothing — installing a --user copy
    # could shadow the image version with an incompatible one.
    if python -c 'import flydsl' 2>/dev/null; then
        python -c 'import flydsl; print("flydsl already provided by image: " + str(getattr(flydsl, "__version__", "unknown")) + "; nothing to install")'
        return 0
    fi
    # Otherwise install into the persistent pip user-base (PYTHONUSERBASE), a
    # host-mounted dir, so it survives the --rm container and is importable in later runs.
    echo "flydsl not found in image; installing into persistent pip user-base..."
    python -m pip install --user --upgrade flydsl
    python -c 'import flydsl; print("flydsl=" + str(getattr(flydsl, "__version__", "unknown")) + " setup OK")'
}

container_setup_geak() {
    # Install only the SDK version qualified by the adapter, even when an image
    # or earlier setup supplies a different version.
    if python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
required = next(line.split("==", 1)[1].strip() for line in
                Path("agents/geak/requirements.txt").read_text().splitlines()
                if line.startswith("claude-agent-sdk=="))
try:
    installed = version("claude-agent-sdk")
except PackageNotFoundError:
    installed = None
raise SystemExit(0 if installed == required else 1)
PY
    then
        python -c 'from importlib.metadata import version; print("claude-agent-sdk=" + version("claude-agent-sdk") + " already qualified")'
        return 0
    fi
    # Install into a host-mounted target dir (survives the --rm container) and
    # rely on the forwarded PYTHONPATH (see build_docker_args) to import it.
    # `pip install --target` is the only option that works on the standard sglang
    # runtimes: their python is a virtualenv rooted at /opt/venv, which both
    # rejects `--user` (user-site disabled) and is unwritable by the non-root
    # container user (so a plain in-venv install fails with EACCES). --target
    # writes to a dir owned by the host UID and works on system-python images too.
    # Trade-off: --target cannot see the venv's already-installed deps, so it
    # pulls the SDK's full dependency closure (a few hundred MB, several minutes
    # on first run). This is a one-time provisioning cost — later runs import the
    # SDK via PYTHONPATH and short-circuit above.
    local target="${AKA_GEAK_SDK_PATH:-${PYTHONUSERBASE:-$PWD/.aka-pyuserbase}/geak-sdk/$(python -c 'import sys; print(sys.implementation.cache_tag)')}"
    echo "claude-agent-sdk not found in image; installing into $target ..."
    python -m pip install --upgrade --target "$target" -r agents/geak/requirements.txt
    PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}" python -c 'import claude_agent_sdk; print("claude-agent-sdk=" + str(getattr(claude_agent_sdk, "__version__", "unknown")) + " setup OK")'
}

container_check_geak() {
    python - <<'PY'
import os
from pathlib import Path
from agents.geak.compatibility import verify_upstream

root = os.environ.get("GEAK_HOME")
if not root and os.environ.get("GEAK_V4_WORKFLOW_DIR"):
    root = str(Path(os.environ["GEAK_V4_WORKFLOW_DIR"]).parent)
if not root:
    raise SystemExit("Set GEAK_HOME to the pinned checkout before starting Docker")
verify_upstream(Path(root))
print("geak_engine=pinned clean checkout; live Workflow capability is checked by the agent")
PY
}

copy_worker_state() {
    # $3 is `file` for a single file; for a directory it is the list of file names to copy from it.
    # Only those files are copied, also when the source holds more: sessions, history, memory and
    # anything else of a CLI's state stay out of the HOME.
    local source="$1" target="$2" names="$3"
    # State that the HOME already holds is left alone, as before. A failed new copy never
    # creates this path, so the next launch cannot mistake partial state for it.
    [[ ! -e "$target" && ! -L "$target" ]] || return 0

    local attempt scratch name copied
    for attempt in 1 2 3 4; do
        scratch="$(mktemp -d "$HOME/.aka-agent-state-stage.XXXXXXXX")" \
            || die "Could not create private worker state staging directory"
        if ! chmod 0700 "$scratch"; then
            rm -rf -- "$scratch"
            die "Could not protect worker state staging directory"
        fi
        copied=0
        if [[ "$names" == file ]]; then
            if cp -pL "$source" "$scratch/state" 2>/dev/null && chmod u+rw "$scratch/state" 2>/dev/null; then
                copied=1
            fi
        elif mkdir -m 0700 "$scratch/state"; then
            copied=1
            for name in $names; do
                [[ -f "$source/$name" ]] || continue
                # -L: a login file that is a link is copied as the file it names.
                if ! cp -pL "$source/$name" "$scratch/state/$name" 2>/dev/null \
                    || ! chmod u+rw "$scratch/state/$name" 2>/dev/null; then
                    copied=0
                    break
                fi
            done
        fi
        if [[ "$copied" == 1 ]]; then
            if [[ -e "$target" || -L "$target" ]]; then
                rm -rf -- "$scratch"
                die "Worker state destination appeared during staging"
            fi
            if mv -- "$scratch/state" "$target" 2>/dev/null; then
                rmdir -- "$scratch"
                return 0
            fi
        fi
        # Only this mktemp-created private staging tree is disposable. Never
        # remove or expose the mounted source or a published worker home.
        rm -rf -- "$scratch"
        if [[ "$attempt" -lt 4 ]]; then
            warn "Worker state copy changed or failed; retrying ($attempt/4)"
            sleep 0.2
        fi
    done
    die "Worker state copy failed after four attempts"
}

# Install Hyperloom[forge] from HYPERLOOM_ROOT into a host-mounted target, as
# for GEAK's SDK. The checkout is mounted read-only and setuptools builds in
# tree, so install from an exported copy of HEAD; the recorded revision is then
# exactly the installed code. Uncommitted changes are never installed.
container_setup_forge() {
    [[ -n "${HYPERLOOM_ROOT:-}" ]] || die "Forge runs need HYPERLOOM_ROOT naming the pinned Hyperloom checkout"
    [[ -n "${AKA_FORGE_ENGINE_REVISION:-}" && -n "${AKA_FORGE_ENGINE_IMAGE_ID:-}" ]] \
        || die "Forge setup requires the host-pinned revision and image identity"
    if [[ -n "$(git -C "$HYPERLOOM_ROOT" status --porcelain --untracked-files=no)" ]]; then
        warn "HYPERLOOM_ROOT has uncommitted changes; installing committed revision $AKA_FORGE_ENGINE_REVISION only"
    fi
    python src/scripts/forge_runtime.py install --cache "$AKA_FORGE_ENGINE_CACHE" \
        --revision "$AKA_FORGE_ENGINE_REVISION" --image-id "$AKA_FORGE_ENGINE_IMAGE_ID" \
        --source "$HYPERLOOM_ROOT"
    echo "hyperloom=$AKA_FORGE_ENGINE_REVISION installed in $AKA_FORGE_ENGINE_PATH"
}

container_check_forge() {
    python agents/forge/engine.py --arena-probe > /dev/null \
        || die "The installed KernelForge does not accept the commands the Forge adapter builds"
    echo "forge_engine=hyperloom $(cat "${AKA_FORGE_ENGINE_PATH:-/nonexistent}/.aka-hyperloom-revision" 2>/dev/null || echo unknown)"
}

# Give $HOME the login files of the agent CLIs. Run for the private HOME of a container when it
# starts, and by src/agent_home.py for the new HOME of every agent launch of a task.
container_prepare_worker_home() {
    local state_root="${AGENT_STATE_MOUNT_ROOT:-/opt/aka-agent-state}"
    mkdir -p "$HOME"

    if [[ -d "$state_root/.codex" ]]; then
        copy_worker_state "$state_root/.codex" "$HOME/.codex" "$CODEX_LOGIN_FILES"
    fi
    if [[ -d "$state_root/.claude" ]]; then
        copy_worker_state "$state_root/.claude" "$HOME/.claude" "$CLAUDE_LOGIN_FILES"
    fi
    if [[ -f "$state_root/.claude.json" ]]; then
        copy_worker_state "$state_root/.claude.json" "$HOME/.claude.json" file
    fi
    if [[ -d "$state_root/.cursor" ]]; then
        copy_worker_state "$state_root/.cursor" "$HOME/.cursor" "$CURSOR_LOGIN_FILES"
    fi
    if [[ -d "$state_root/.config/cursor" ]]; then
        mkdir -p "$HOME/.config"
        copy_worker_state "$state_root/.config/cursor" "$HOME/.config/cursor" "$CURSOR_CONFIG_LOGIN_FILES"
    fi
    if [[ -d "$state_root/.grok" ]]; then
        copy_worker_state "$state_root/.grok" "$HOME/.grok" "$GROK_LOGIN_FILES"
    fi
}

read_workspace_prefix() {
    local config="$1"
    sed -nE "s/^[[:space:]]*workspace_directory_prefix[[:space:]]*:[[:space:]]*['\"]?([^'\"#[:space:]]+).*/\1/p" "$config" | head -n 1
}

extract_run_suffix_arg() {
    local arg
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --run-suffix)
                shift
                [[ $# -gt 0 ]] || die "--run-suffix requires a value"
                printf '%s\n' "$1"
                return
                ;;
            --run-suffix=*)
                printf '%s\n' "${arg#--run-suffix=}"
                return
                ;;
        esac
        shift || true
    done
}

extract_resume_run_arg() {
    local arg
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --resume-run)
                shift
                [[ $# -gt 0 ]] || die "--resume-run requires a value"
                printf '%s\n' "$1"
                return
                ;;
            --resume-run=*)
                printf '%s\n' "${arg#--resume-run=}"
                return
                ;;
        esac
        shift || true
    done
}

has_arg() {
    local needle="$1"
    shift
    local arg
    for arg in "$@"; do
        [[ "$arg" == "$needle" ]] && return 0
    done
    return 1
}

# The agent registry's aliases (AGENT_ALIASES in src/module_registration.py).
canonical_agent_name() {
    case "$1" in
        geak_v4) printf 'geak\n' ;;
        forge_operator2flydsl) printf 'forge\n' ;;
        *) printf '%s\n' "$1" ;;
    esac
}

# main.py names a run's workspace directory after the agent's registry name, whatever spelling
# or alias the run config uses.
resolve_workspace_dir_for_config() {
    local config="$1"
    local prefix model agent
    prefix="$(read_workspace_prefix "$config")"
    model="$(read_target_gpu_model "$config")"
    agent="$(canonical_agent_name "$(read_agent_template "$config")")"
    [[ -n "$prefix" ]] || die "workspace_directory_prefix not found in $config"
    [[ -n "$model" ]] || die "target_gpu_model not found in $config"
    [[ -n "$agent" ]] || die "agent.template not found in $config"
    printf '%s/%s_%s_%s\n' "$HOST_ROOT" "$prefix" "$model" "$agent"
}

resolve_latest_run_name() {
    local config="$1"
    local workspace_dir
    workspace_dir="$(resolve_workspace_dir_for_config "$config")"
    [[ -d "$workspace_dir" ]] || die "No workspace directory found for resume-latest: $workspace_dir"
    find "$workspace_dir" -maxdepth 1 -mindepth 1 -type d -name 'run_*' ! -name '*_heldout' \
        -printf '%f\n' | sort -r | head -n 1
}

resolve_parallel_run_name() {
    local config="$1"
    shift
    local resume_run suffix latest
    resume_run="$(extract_resume_run_arg "$@" || true)"
    if [[ -n "$resume_run" ]]; then
        printf '%s\n' "$resume_run"
        return
    fi

    if has_arg --resume-latest "$@"; then
        latest="$(resolve_latest_run_name "$config")"
        [[ -n "$latest" ]] || die "No run directories found for --resume-latest"
        printf '%s\n' "$latest"
        return
    fi

    suffix="$(extract_run_suffix_arg "$@" || true)"
    if [[ -n "$suffix" ]]; then
        [[ "$suffix" =~ ^[A-Za-z0-9._-]+$ ]] || die "--run-suffix may only contain letters, numbers, dot, underscore, and dash"
        printf 'run_%s_%s\n' "$(date +%Y%m%d_%H%M%S)" "$suffix"
    else
        printf 'run_%s\n' "$(date +%Y%m%d_%H%M%S)"
    fi
}

resolve_gpu_ids() {
    if [[ -n "${GPU_IDS:-}" ]]; then
        printf '%s\n' "${GPU_IDS//,/ }" | tr ' ' '\n' | sed '/^$/d'
        return
    fi

    if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then
        printf '%s\n' "${ROCR_VISIBLE_DEVICES//,/ }" | tr ' ' '\n' | sed '/^$/d'
        return
    fi

    if command -v rocm-smi >/dev/null 2>&1; then
        rocm-smi --showid 2>/dev/null \
            | sed -nE 's/.*GPU\[([0-9]+)\].*/\1/p' \
            | sort -n \
            | uniq
        return
    fi

    die "GPU_IDS is not set and rocm-smi is not available for GPU discovery"
}

safe_label() {
    local value="$1"
    value="${value//[^A-Za-z0-9_.-]/_}"
    printf '%s\n' "$value"
}

# GPU sharing: several workers per GPU, each agent process leasing the GPU when
# it first initializes ROCm (src/gpu_lease). The lease directory is created on a
# local filesystem: it holds flock files and Unix sockets, which NFS does not
# serve reliably. It is removed when the run ends; each worker copies its lease
# events into the run directory.
GPU_LEASE_ROOT=""
GPU_LEASE_AUDIT_PID=""

stop_gpu_sharing() {
    # Workers end before the run does. A runner that is stopped while they run
    # (a signal, a scheduler's time limit) would leave their containers on the
    # GPU with no sampler watching: remove what still carries this run's label.
    if [[ -n "${AKA_GPU_LEASE_RUN:-}" ]]; then
        local leftover
        leftover="$(docker ps -q --filter "label=aka.run=${AKA_GPU_LEASE_RUN}" 2>/dev/null || true)"
        if [[ -n "$leftover" ]]; then
            echo "GPU sharing: removing $(wc -w <<< "$leftover" | tr -d ' ') container(s) this run left running" >&2
            # shellcheck disable=SC2086
            docker rm -f $leftover >/dev/null 2>&1 || true
        fi
    fi
    if [[ -n "$GPU_LEASE_AUDIT_PID" ]]; then
        kill "$GPU_LEASE_AUDIT_PID" 2>/dev/null || true
        wait "$GPU_LEASE_AUDIT_PID" 2>/dev/null || true
        GPU_LEASE_AUDIT_PID=""
    fi
    if [[ -n "$GPU_LEASE_ROOT" && -d "$GPU_LEASE_ROOT" ]]; then
        rm -rf "$GPU_LEASE_ROOT"
        GPU_LEASE_ROOT=""
    fi
}

start_gpu_sharing() {
    local run_label="$1" workers="$2"
    command -v python3 >/dev/null 2>&1 \
        || die "GPU sharing needs python3 on the host for the device-memory sampler"
    # Fail closed: without the kernel's per-process device memory the framework
    # could not tell whether an evaluation had its GPU to itself.
    python3 "$HOST_ROOT/src/gpu_lease/host_audit.py" --check >/dev/null \
        || die "GPU sharing needs a readable /sys/class/kfd/kfd/proc on the host"

    GPU_LEASE_ROOT="$(mktemp -d "${AKA_GPU_LEASE_DIR:-/tmp}/aka-gpu-lease.XXXXXXXX")" \
        || die "Could not create the GPU lease directory"
    chmod 0700 "$GPU_LEASE_ROOT"
    mkdir -p "$GPU_LEASE_ROOT/locks" "$GPU_LEASE_ROOT/lib" "$GPU_LEASE_ROOT/audit" "$GPU_LEASE_ROOT/ready"
    local worker
    for (( worker = 0; worker < workers; worker++ )); do
        mkdir -p "$GPU_LEASE_ROOT/worker-${worker}/locks" "$GPU_LEASE_ROOT/worker-${worker}/lib" \
            "$GPU_LEASE_ROOT/worker-${worker}/audit" "$GPU_LEASE_ROOT/worker-${worker}/private"
    done

    # Built with the runtime image's own compiler, so the shim matches the libc
    # of every process it is loaded into. No network, no devices, no credentials.
    ensure_runtime_image
    docker run --rm --network=none --user "${HOST_UID}:${HOST_GID}" \
        -v "$HOST_ROOT/src/gpu_lease/shim.c:/aka-gpu-lease/shim.c:ro" -v "$GPU_LEASE_ROOT/lib:/aka-gpu-lease/out" \
        --entrypoint /bin/sh "$SELECTED_IMAGE" -c '
            for compiler in cc gcc clang; do
                command -v "$compiler" >/dev/null 2>&1 || continue
                "$compiler" -O2 -fPIC -shared -o /aka-gpu-lease/out/libaka_gpu_lease.so \
                    /aka-gpu-lease/shim.c -ldl -lpthread && exit 0
            done
            echo "no C compiler in the runtime image could build the GPU lease shim" >&2
            exit 1' \
        || die "Could not build the GPU lease shim; GPU sharing cannot be enforced"
    [[ -s "$GPU_LEASE_ROOT/lib/libaka_gpu_lease.so" ]] \
        || die "The GPU lease shim was not built; GPU sharing cannot be enforced"
    # Keep whatever the image itself preloads.
    {
        printf '%s\n' /run/aka-gpu/lib/libaka_gpu_lease.so
        docker run --rm --network=none --entrypoint /bin/sh "$SELECTED_IMAGE" \
            -c 'cat /etc/ld.so.preload 2>/dev/null || true'
    } > "$GPU_LEASE_ROOT/ld.so.preload"

    python3 "$HOST_ROOT/src/gpu_lease/host_audit.py" --output "$GPU_LEASE_ROOT/audit" --watch-pid "$$" &
    GPU_LEASE_AUDIT_PID="$!"
    local attempt
    for attempt in $(seq 1 50); do
        [[ -s "$GPU_LEASE_ROOT/audit/samples.jsonl" ]] && break
        kill -0 "$GPU_LEASE_AUDIT_PID" 2>/dev/null || die "The GPU device-memory sampler stopped"
        sleep 0.2
    done
    [[ -s "$GPU_LEASE_ROOT/audit/samples.jsonl" ]] || die "The GPU device-memory sampler wrote no sample"
    # The run's name counts seconds. The lease directory's random suffix keeps the owner names of two runs
    # that start on one node in the same second apart, so neither sampler takes the other's workers for its own.
    export AKA_GPU_LEASE_ROOT="$GPU_LEASE_ROOT" AKA_GPU_LEASE_RUN="${run_label}.${GPU_LEASE_ROOT##*.}"
    echo "GPU sharing: ${AKA_GPU_SHARING} agents per GPU, ${workers} workers, lease directory ${GPU_LEASE_ROOT}" >&2
}

# Evaluation-tool sidecars run positive controls on the GPU when they start. In a
# GPU-sharing run no worker may begin its first task while another worker's
# sidecars still do, so every worker waits here until all of them are up (or failed).
wait_for_gpu_sharing_workers() {
    local worker_id="$1" workers="$2" other missing
    : > "$GPU_LEASE_ROOT/ready/${worker_id}"
    while :; do
        missing=0
        for (( other = 0; other < workers; other++ )); do
            [[ -e "$GPU_LEASE_ROOT/ready/${other}" ]] || missing=1
        done
        [[ "$missing" == 1 ]] || return 0
        sleep 0.5
    done
}

run_parallel() {
    local config_name
    config_name="$(extract_config_name "$@")"
    select_runtime_for_config "$config_name"
    configure_geak_runtime "$config_name"
    configure_forge_runtime "$config_name"

    REQUIRED_AGENTS="$(resolve_required_agents "$config_name")"
    AGENTS_STRICT=1

    local run_name safe_run_name
    run_name="$(resolve_parallel_run_name "$config_name" "$@")"
    safe_run_name="$(safe_label "$run_name")"

    local -a gpu_ids=()
    local gpu_id
    while IFS= read -r gpu_id; do
        [[ -n "$gpu_id" ]] && gpu_ids+=("$gpu_id")
    done < <(resolve_gpu_ids)
    [[ "${#gpu_ids[@]}" -gt 0 ]] || die "No GPU IDs available; set GPU_IDS=0,1,..."

    local grouped_pool groups_text
    grouped_pool="$(IFS=,; echo "${gpu_ids[*]}")"
    groups_text="$(serving_runtime_metadata groups "$config_name" --devices "$grouped_pool")" || return 1
    gpu_ids=()
    while IFS= read -r gpu_id; do
        [[ -n "$gpu_id" ]] && gpu_ids+=("$gpu_id")
    done <<< "$groups_text"

    # A gpu_sharing section leases the GPUs (0: no section). Its agents_per_gpu workers
    # use each GPU: worker w uses GPU w mod N.
    local agents_per_gpu round
    agents_per_gpu="$(serving_runtime_metadata agents-per-gpu "$config_name")" || return 1
    [[ "$agents_per_gpu" =~ ^[0-9]+$ ]] || die "Could not read gpu_sharing from $config_name"
    if (( agents_per_gpu > 0 )); then
        local -a shared_gpus=("${gpu_ids[@]}")
        for gpu_id in "${shared_gpus[@]}"; do
            [[ "$gpu_id" != *,* ]] || die "GPU sharing needs one GPU per worker, not the group $gpu_id"
        done
        for (( round = 1; round < agents_per_gpu; round++ )); do
            gpu_ids+=("${shared_gpus[@]}")
        done
        export AKA_GPU_SHARING="$agents_per_gpu"
        trap stop_gpu_sharing EXIT
    fi

    echo "Parallel run: run_name=${run_name} workers=${#gpu_ids[@]} gpu_ids=${gpu_ids[*]}" >&2

    (
        export AKA_VISIBLE_GPU="${gpu_ids[0]}"
        export AKA_WORKER_ID="preflight"
        export AKA_CONTAINER_HOME="/tmp/aka-home-${safe_run_name}-preflight"
        export AKA_CACHE_SUFFIX="${safe_run_name}-preflight"
        export AGENT_HOME_ISOLATION=1
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_preflight "$config_name"
    )

    if (( agents_per_gpu > 0 )); then
        start_gpu_sharing "$safe_run_name" "${#gpu_ids[@]}"
    fi

    (
        export AKA_VISIBLE_GPU="${gpu_ids[0]}"
        export AKA_WORKER_ID="init"
        export AKA_CONTAINER_HOME="/tmp/aka-home-${safe_run_name}-init"
        export AKA_CACHE_SUFFIX="${safe_run_name}-init"
        export AGENT_HOME_ISOLATION=1
        docker_exec 0 python main.py "$@" --parallel-init --run-name "$run_name"
    )

    local -a pids=()
    local worker_id
    for worker_id in "${!gpu_ids[@]}"; do
        gpu_id="${gpu_ids[$worker_id]}"
        (
            export AKA_VISIBLE_GPU="$gpu_id"
            export AKA_WORKER_ID="$worker_id"
            export AKA_CONTAINER_HOME="/tmp/aka-home-${safe_run_name}-worker-${worker_id}"
            export AKA_CACHE_SUFFIX="${safe_run_name}-worker-${worker_id}"
            export AGENT_HOME_ISOLATION=1
            if (( agents_per_gpu > 0 )); then
                export AKA_GPU_LEASE_WORKER_DIR="${GPU_LEASE_ROOT}/worker-${worker_id}"
                # Also on a failed start: the other workers must not wait for this one.
                trap '{ : > "$GPU_LEASE_ROOT/ready/'"$worker_id"'"; } 2>/dev/null || true; stop_serving_runtime; stop_eval_tool_sidecars' EXIT
            else
                trap 'stop_serving_runtime; stop_eval_tool_sidecars' EXIT
            fi
            start_serving_runtime "$config_name"
            start_eval_tool_sidecars "$config_name" "${safe_run_name}-worker-${worker_id}"
            if (( agents_per_gpu > 0 )); then
                wait_for_gpu_sharing_workers "$worker_id" "${#gpu_ids[@]}"
            fi
            AKA_DEDICATED_CONTAINER=1 docker_exec 0 python main.py "$@" --parallel-worker --worker-id "$worker_id" --run-name "$run_name"
        ) &
        pids+=("$!")
    done

    local worker_failed=0
    local pid
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            worker_failed=1
        fi
    done

    local postprocess_failed=0
    if ! (
        export AKA_VISIBLE_GPU="${gpu_ids[0]}"
        export AKA_WORKER_ID="postprocess"
        export AKA_CONTAINER_HOME="/tmp/aka-home-${safe_run_name}-postprocess"
        export AKA_CACHE_SUFFIX="${safe_run_name}-postprocess"
        export AGENT_HOME_ISOLATION=1
        docker_exec 0 python main.py "$@" --postprocess-only --run-name "$run_name"
    ); then
        postprocess_failed=1
    fi

    if (( agents_per_gpu > 0 )); then
        stop_gpu_sharing
        trap - EXIT
    fi

    if [[ "$worker_failed" != "0" || "$postprocess_failed" != "0" ]]; then
        return 1
    fi
}

case "${1:-}" in
    run)
        shift
        config_name="$(extract_config_name "$@")"
        select_runtime_for_config "$config_name"
        configure_geak_runtime "$config_name"
        configure_forge_runtime "$config_name"
        # Only the configured agent's CLI/auth is required for a run.
        REQUIRED_AGENTS="$(resolve_required_agents "$config_name")"
        AGENTS_STRICT=1
        # As in parallel runs, agents get a private HOME inside each container:
        # their configuration is mounted read-only and copied into it, so what an
        # agent writes there never reaches the host HOME and ends with the container.
        AGENT_HOME_ISOLATION=1
        assign_serial_gpu_group "$config_name"
        AKA_CONTAINER_HOME=/tmp/aka-home-serial-preflight \
            docker_exec 0 bash src/scripts/docker_benchmark.sh _container_preflight "$config_name"
        trap 'stop_serving_runtime; stop_eval_tool_sidecars' EXIT
        start_serving_runtime "$config_name"
        start_eval_tool_sidecars "$config_name" "run-${BASHPID}"
        AKA_CONTAINER_HOME=/tmp/aka-home-serial AKA_DEDICATED_CONTAINER=1 docker_exec 0 python main.py "$@"
        stop_serving_runtime
        stop_eval_tool_sidecars
        trap - EXIT
        ;;
    parallel-run)
        shift
        run_parallel "$@"
        ;;
    sikl-task-builder)
        shift
        sikl_config="agents/sikl_task_builder/agent_config.yaml"
        sikl_args=("$@")
        [[ -z "${SIKL_INPUT:-}" ]] || sikl_args+=(--input-dir "$SIKL_INPUT")
        sikl_mount_args=()
        sikl_action=""
        for ((sikl_index=0; sikl_index<${#sikl_args[@]}; sikl_index++)); do
            sikl_arg="${sikl_args[$sikl_index]}"
            case "$sikl_arg" in
                --config|--input-dir|--run-id)
                    sikl_value="${sikl_args[$((sikl_index+1))]:?option requires a value}"
                    sikl_mount_args+=("$sikl_arg" "$sikl_value")
                    [[ "$sikl_arg" != "--config" ]] || sikl_config="$sikl_value"
                    sikl_index=$((sikl_index+1))
                    ;;
                --config=*) sikl_config="${sikl_arg#*=}"; sikl_mount_args+=("$sikl_arg") ;;
                --input-dir=*|--run-id=*) sikl_mount_args+=("$sikl_arg") ;;
                inspect|run|resume)
                    [[ -z "$sikl_action" ]] || die "Specify exactly one builder action"
                    sikl_action="$sikl_arg"
                    ;;
                *) die "Unknown sikl_task_builder argument: $sikl_arg" ;;
            esac
        done
        [[ -n "$sikl_action" ]] || die "Specify inspect, run or resume"
        if [[ "$sikl_action" == "inspect" ]]; then
            python3 -m agents.sikl_task_builder "${sikl_args[@]}"
            exit
        fi
        sikl_mount_output="$(python3 -m agents.sikl_task_builder mount-info "${sikl_mount_args[@]}")"
        mapfile -t sikl_mounts <<< "$sikl_mount_output"
        [[ "${#sikl_mounts[@]}" -eq 5 ]] || die "Invalid sikl_task_builder mount configuration"
        SIKL_BUILDER_INPUT_HOST="${sikl_mounts[0]}"
        SIKL_BUILDER_CONFIG_HOST="${sikl_mounts[1]}"
        SIKL_BUILDER_ARTIFACT_REL="${sikl_mounts[2]}"
        SIKL_BUILDER_OUTPUT_REL="${sikl_mounts[3]}"
        REQUIRED_AGENTS="${sikl_mounts[4]}"
        AGENTS_STRICT=1
        AGENT_HOME_ISOLATION=1
        AKA_CONTAINER_HOME="/tmp/aka-sikl-builder-${BASHPID}"
        AKA_CACHE_SUFFIX="sikl-builder-${BASHPID}"
        select_runtime_for_config "$sikl_config"
        docker_exec 0 python3 -m agents.sikl_task_builder "${sikl_args[@]}" \
            --config /sikl-config.yaml --input-dir /sikl-input
        ;;
    quality-loop)
        shift
        quality_loop_config="$(extract_quality_loop_config "$@")"
        [[ -f "$quality_loop_config" ]] || die "quality_loop config file not found: $quality_loop_config"
        if has_arg --plan "$@"; then
            python3 -m agents.quality_loop "$@"
            exit
        fi
        quality_loop_resume="$(extract_quality_loop_resume "$@" || true)"
        if [[ -n "$quality_loop_resume" ]]; then
            quality_loop_run_id="$(python3 -m agents.quality_loop.host check "$@")"
        else
            quality_loop_run_id="$(python3 -m agents.quality_loop.host start "$@")"
        fi
        echo "quality_loop run ID: $quality_loop_run_id" >&2
        mapfile -t quality_loop_paths < <(
            python3 -m agents.quality_loop.host paths "$@" --run-id "$quality_loop_run_id"
        )
        [[ "${#quality_loop_paths[@]}" -eq 2 ]] \
            || die "quality_loop host returned invalid runtime paths"
        QUALITY_LOOP_ARTIFACT_REL="${quality_loop_paths[0]}"
        QUALITY_LOOP_WORKTREE_REL="${quality_loop_paths[1]}"
        select_runtime_for_config "$quality_loop_config"
        REQUIRED_AGENTS="codex"
        AGENTS_STRICT=1
        AGENT_HOME_ISOLATION=1
        AKA_CONTAINER_HOME="/tmp/aka-quality-loop-${quality_loop_run_id}"
        AKA_CACHE_SUFFIX="quality-loop-${quality_loop_run_id}"
        quality_loop_container_args=("$@")
        if [[ -z "$quality_loop_resume" ]]; then
            quality_loop_container_args+=(--resume "$quality_loop_run_id")
        fi
        quality_loop_container_args+=(--defer-github --skip-preflight)
        trap stop_eval_tool_sidecars EXIT
        start_eval_tool_sidecars \
            "$quality_loop_config" \
            "quality-loop-${quality_loop_run_id}"
        docker_exec 0 python3 -m agents.quality_loop "${quality_loop_container_args[@]}"
        stop_eval_tool_sidecars
        trap - EXIT
        python3 -m agents.quality_loop.host finalize "$@" --run-id "$quality_loop_run_id"
        ;;
    preflight)
        shift
        config_name="$(extract_config_name "$@")"
        select_runtime_for_config "$config_name"
        configure_geak_runtime "$config_name"
        configure_forge_runtime "$config_name"
        REQUIRED_AGENTS="$(resolve_required_agents "$config_name")"
        AGENTS_STRICT=1
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_preflight "$config_name"
        ;;
    exec)
        # Run one command non-interactively in the runtime, e.g. a baseline-only
        # measurement. No agent CLI is provisioned, so no credentials are forwarded.
        shift
        [[ $# -gt 0 ]] || die "exec needs a command"
        select_runtime_for_host
        REQUIRED_AGENTS=""
        AGENTS_STRICT=0
        docker_exec 0 "$@"
        ;;
    shell)
        select_runtime_for_host
        # Interactive shell: provision whichever agents are installed (best-effort).
        REQUIRED_AGENTS="${AKA_AGENTS:-codex claude_code cursor}"
        REQUIRED_AGENTS="${REQUIRED_AGENTS//,/ }"
        AGENTS_STRICT=0
        trap remove_agent_state_stage EXIT
        build_docker_args 1
        docker "${docker_args[@]}"
        ;;
    check-agents)
        shift
        config_name="$(extract_config_name "$@")"
        if [[ -z "${AKA_AGENTS:-}" ]]; then
            [[ -f "$config_name" ]] || die "config file not found: $config_name"
        fi
        config_image="$(read_config_docker_image "$config_name")" || die "Invalid runtime image configuration: $config_name"
        select_runtime_for_host "$config_image"
        configure_geak_runtime "$config_name"
        configure_forge_runtime "$config_name"
        # By default, check only the CLI selected by CONFIG. AKA_AGENTS can
        # request one, several, or `all` explicitly.
        REQUIRED_AGENTS="$(resolve_required_agents "$config_name")"
        if [[ -z "${REQUIRED_AGENTS// /}" ]]; then
            echo "agent.template $(read_agent_template "$config_name") needs no agent CLI; nothing to check"
            exit 0
        fi
        REQUIRED_AGENTS="$(normalize_check_agents "$REQUIRED_AGENTS")"
        AGENTS_STRICT=1
        # The check sees what the containers of a run see: a private HOME that holds the selected
        # CLI's login files and nothing else of its host state, so a login that needs more than
        # those files fails here and not in a run. AGENT_HOME_ISOLATION=0 checks the host's own
        # state in place instead.
        AGENT_HOME_ISOLATION="${AGENT_HOME_ISOLATION:-1}"
        if [[ "$AGENT_HOME_ISOLATION" == "1" ]]; then
            AKA_CONTAINER_HOME="${AKA_CONTAINER_HOME:-/tmp/aka-home-check-agents}"
        fi
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_check_agents $REQUIRED_AGENTS
        ;;
    build-rdna4-image)
        build_rdna4_image
        ;;
    smoke)
        select_runtime_for_host
        # Runtime smoke checks need no agent credentials. Keeping the mount set
        # empty also makes cluster smoke jobs safe to run before auth is wired.
        REQUIRED_AGENTS=""
        AGENTS_STRICT=0
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_smoke
        ;;
    eval-tools-smoke)
        select_runtime_for_host
        export AKA_EVAL_TOOLS="${AKA_EVAL_TOOLS:-${EVAL_TOOL_ALL// /,}}"
        trap stop_eval_tool_sidecars EXIT
        start_eval_tool_sidecars "" "smoke-${BASHPID}"
        for eval_tool in "${eval_tool_ids[@]}"; do
            python3 -m src.eval_tools health \
                --socket "$EVAL_TOOL_SOCKET_HOST_DIR/$eval_tool.sock"
        done
        stop_eval_tool_sidecars
        trap - EXIT
        ;;
    build-eval-tool-images)
        build_eval_tool_images
        ;;
    setup-flydsl)
        select_runtime_for_host
        # FlyDSL install needs no agent CLIs.
        REQUIRED_AGENTS=""
        AGENTS_STRICT=0
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_setup_flydsl
        ;;
    setup-geak)
        select_runtime_for_host
        GEAK_RUNTIME=1
        REQUIRED_AGENTS=""
        AGENTS_STRICT=0
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_setup_geak
        ;;
    setup-forge)
        select_runtime_for_host
        FORGE_RUNTIME=1
        pin_forge_source
        REQUIRED_AGENTS=""
        AGENTS_STRICT=0
        docker_exec 0 bash src/scripts/docker_benchmark.sh _container_setup_forge
        ;;
    _container_setup_flydsl)
        container_setup_flydsl
        ;;
    _container_setup_geak)
        container_setup_geak
        container_check_geak
        ;;
    _container_setup_forge)
        container_setup_forge
        container_check_forge
        ;;
    _container_smoke)
        container_smoke
        ;;
    _container_check_agents)
        shift
        container_check_agents "$@"
        ;;
    _container_preflight)
        shift
        container_preflight "$@"
        ;;
    _container_prepare_worker_home)
        container_prepare_worker_home
        ;;
    _print_eval_tool_docker_args)
        shift
        [[ "$#" -eq 6 || "$#" -eq 7 || "$#" -eq 8 ]] \
            || die "_print_eval_tool_docker_args expects TOOL IMAGE NAME SOCKET SCRATCH ARTIFACT [RUNTIME_REF [PASSWD_FILE]]"
        build_eval_tool_docker_args "$@"
        printf '%s\n' "${eval_tool_docker_args[@]}"
        ;;
    _resolve_workspace_dir)
        shift
        [[ "$#" -eq 1 ]] || die "_resolve_workspace_dir expects CONFIG"
        resolve_workspace_dir_for_config "$1"
        ;;
    _resolve_eval_tools)
        shift
        [[ "$#" -eq 2 ]] || die "_resolve_eval_tools expects CONFIG ARCH"
        SELECTED_GPU_ARCH="$2"
        resolve_eval_tools "$1"
        ;;
    _verify_eval_tool_scoring_image)
        shift
        [[ "$#" -eq 2 ]] \
            || die "_verify_eval_tool_scoring_image expects ARCH IMAGE"
        SELECTED_GPU_ARCH="$1"
        SELECTED_IMAGE="$2"
        verify_eval_tool_scoring_image
        printf '%s\n' "$SELECTED_IMAGE" "$AKA_SCORING_IMAGE_RUNTIME_REF" "$AKA_SCORING_IMAGE_REFERENCE"
        ;;
    _ensure_eval_tool_image)
        shift
        [[ "$#" -eq 2 ]] || die "_ensure_eval_tool_image expects TOOL IMAGE"
        ensure_eval_tool_image "$1" "$2"
        ;;
    _eval_tool_source_digest)
        shift
        [[ "$#" -eq 1 ]] || die "_eval_tool_source_digest expects TOOL"
        eval_tool_source_digest "$(eval_tool_dockerfile "$1")"
        ;;
    _prepare_eval_tool_artifact_dir)
        shift
        [[ "$#" -eq 2 ]] \
            || die "_prepare_eval_tool_artifact_dir expects PARENT LABEL"
        prepare_eval_tool_artifact_dir "$1" "$2"
        ;;
    ""|-h|--help|help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
