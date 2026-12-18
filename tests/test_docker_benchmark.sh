#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$ROOT/src/scripts/docker_benchmark.sh"
cd "$ROOT"
PINNED_GFX950_IMAGE="lmsysorg/sglang:v0.5.20-rocm10-mi35x"
PINNED_GFX950_IMMUTABLE_IMAGE="lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69"
export PINNED_GFX950_IMMUTABLE_IMAGE
DEFAULT_GFX950_IMAGE="lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69"
OLD_GFX950_IMAGE="lmsysorg/sglang:v0.5.12-rocm720-mi35x"
REAL_PYTHON3="$(command -v python3)"
export REAL_PYTHON3

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

assert_has() {
    local expected="$1"
    shift
    local value
    for value in "$@"; do
        [[ "$value" == "$expected" ]] && return 0
    done
    fail "missing Docker argument: $expected"
}

assert_not_has() {
    local unexpected="$1"
    shift
    local value
    for value in "$@"; do
        [[ "$value" != "$unexpected" ]] || fail "unexpected Docker argument: $unexpected"
    done
}

assert_has_match() {  # glob pattern
    local pattern="$1"
    shift
    local value
    for value in "$@"; do
        # shellcheck disable=SC2053
        [[ "$value" == $pattern ]] && return 0
    done
    fail "no Docker argument matches: $pattern"
}

assert_no_match() {  # glob pattern
    local pattern="$1"
    shift
    local value
    for value in "$@"; do
        # shellcheck disable=SC2053
        [[ "$value" != $pattern ]] || fail "unexpected Docker argument: $value"
    done
}

assert_before() {
    local first="$1" second="$2"
    shift 2
    local value index=0 first_index="" second_index=""
    for value in "$@"; do
        [[ "$value" != "$first" || -n "$first_index" ]] || first_index="$index"
        [[ "$value" != "$second" || -n "$second_index" ]] || second_index="$index"
        index=$((index + 1))
    done
    [[ -n "$first_index" && -n "$second_index" && "$first_index" -lt "$second_index" ]] \
        || fail "Docker argument '$first' must precede '$second'"
}

# Capture the exact argv that the runner would pass to Docker without requiring
# a daemon, GPU devices, or the benchmark images on this host.
docker() {
    if [[ -n "${FAKE_METADATA_ARGS:-}" && " $* " == *" -m src.serving_runtime "* ]]; then
        printf '%s\n' "$@" > "$FAKE_METADATA_ARGS"
        [[ "${FAKE_METADATA_FAILURE:-0}" == 0 ]] || return 42
        local config="" mode="" pool="0" index
        local -a metadata_args=("$@")
        for ((index = 0; index < ${#metadata_args[@]}; index++)); do
            case "${metadata_args[$index]}" in
                *:/run/aka-run-config.yaml:ro) config="${metadata_args[$index]%:/run/aka-run-config.yaml:ro}" ;;
                src.serving_runtime) mode="${metadata_args[$((index + 1))]}" ;;
                --devices) pool="${metadata_args[$((index + 1))]}" ;;
            esac
        done
        "$REAL_PYTHON3" -m src.serving_runtime "$mode" --config "$config" --devices "$pool"
        return
    fi
    if [[ -n "${FAKE_RUNTIME_DIR:-}" ]]; then
        printf '%s\n' "$1" >> "$FAKE_RUNTIME_DIR/events"
        case "$1" in
            info) return "${FAKE_DOCKER_INFO_STATUS:-0}" ;;
            build)
                printf '%s\n' "$@" > "$FAKE_RUNTIME_DIR/build-args"
                [[ "${FAKE_DOCKER_BUILD_STATUS:-0}" == "0" ]] || return 42
                touch "$FAKE_RUNTIME_DIR/image-present"
                ;;
            image) [[ -f "$FAKE_RUNTIME_DIR/image-present" ]] || return 1 ;;
        esac
    fi
    if [[ "${1:-}" == "image" && "${2:-}" == "inspect" && " $* " == *".Config.Labels"* ]]; then
        printf '%s\n' "${FAKE_EVAL_TOOL_LABEL:-}"
        return 0
    fi
    if [[ "${1:-}" == "image" && "${2:-}" == "inspect" ]]; then
        local reference="${!#}"
        if [[ "$reference" == "$PINNED_GFX950_IMMUTABLE_IMAGE" ]]; then
            printf '%s\n' "${FAKE_PINNED_IMAGE_ID:-sha256:pinned-image-id}"
        else
            printf '%s\n' "${FAKE_SELECTED_IMAGE_ID:-sha256:pinned-image-id}"
        fi
        return 0
    fi
    if [[ "${1:-}" == "run" && "${2:-}" == "-d" ]]; then
        local index mount="" name="" socket_path=""
        local -a docker_argv=("$@")
        for ((index = 0; index < ${#docker_argv[@]}; index++)); do
            case "${docker_argv[$index]}" in
                --name) name="${docker_argv[$((index + 1))]}" ;;
                -v)
                    if [[ "${docker_argv[$((index + 1))]}" == *":/run/aka-eval-tools:rw" ]]; then
                        mount="${docker_argv[$((index + 1))]}"
                    fi
                    ;;
                --socket) socket_path="${docker_argv[$((index + 1))]}" ;;
            esac
        done
        [[ -n "$mount" && -n "$socket_path" ]] \
            || fail "fake sidecar launch did not receive a socket mount/path"
        local socket_host_dir="${mount%:/run/aka-eval-tools:rw}"
        "$REAL_PYTHON3" -c \
            'import socket, sys; sock = socket.socket(socket.AF_UNIX); sock.bind(sys.argv[1]); sock.close()' \
            "$socket_host_dir/${socket_path##*/}"
        [[ -z "${FAKE_DOCKER_EVENTS:-}" ]] \
            || printf 'sidecar-start:%s\n' "$name" >> "$FAKE_DOCKER_EVENTS"
        printf 'fake-sidecar-id\n'
        return 0
    fi
    if [[ "${1:-}" == "stop" ]]; then
        [[ -z "${FAKE_DOCKER_EVENTS:-}" ]] \
            || printf 'sidecar-stop:%s\n' "${!#}" >> "$FAKE_DOCKER_EVENTS"
        return 0
    fi
    local value
    for value in "$@"; do
        if [[ "$value" == "agents.quality_loop" ]]; then
            [[ -z "${FAKE_DOCKER_EVENTS:-}" ]] \
                || printf 'quality-loop-container\n' >> "$FAKE_DOCKER_EVENTS"
            [[ "${FAKE_SCORING_DOCKER_FAILURE:-0}" == "0" ]] || return 42
            break
        fi
    done
    # The reduced copy of a login file exists only while its container runs: keep a copy of it,
    # and the modes of the file and of its directory, for checks after the runner has exited.
    # FAKE_DOCKER_EXIT is the exit status of that container.
    local container_exit=0
    if [[ -n "${FAKE_AGENT_STATE_CAPTURE:-}" ]]; then
        for value in "$@"; do
            [[ "$value" == *":/opt/aka-agent-state/.claude.json:ro" ]] || continue
            value="${value%:/opt/aka-agent-state/.claude.json:ro}"
            cp "$value" "$FAKE_AGENT_STATE_CAPTURE/claude.json"
            "$REAL_PYTHON3" -c \
                'import os, sys; print(*(oct(os.stat(path).st_mode & 0o777) for path in sys.argv[1:]))' \
                "$value" "$(dirname "$value")" > "$FAKE_AGENT_STATE_CAPTURE/modes"
            container_exit="${FAKE_DOCKER_EXIT:-0}"
        done
    fi
    printf '%s\n' "$@"
    return "$container_exit"
}
export -f docker

run_shell_args() {
    env \
        HOME="$TEST_HOME" \
        AKA_AGENTS=test-noop-agent \
        "$@" \
        bash "$RUNNER" shell 2>/dev/null
}

# check-agents with the host's agent state used in place (AGENT_HOME_ISOLATION=0): most checks
# below are about which CLI and which credentials a config selects. AGENT_HOME_ISOLATION=1 among
# the arguments selects what the command does by default, the private HOME of a run's containers.
run_check_args() {
    local home="$1"
    local config="$2"
    shift 2
    env \
        HOME="$home" \
        AKA_GPU_ARCH=gfx950 \
        AGENT_HOME_ISOLATION=0 \
        "$@" \
        bash "$RUNNER" check-agents --config_name "$config" 2>/dev/null
}

assert_cache_args_present() {
    local suffix="$1"
    shift
    assert_has "AITER_JIT_DIR=/tmp/aiter-jit${suffix}" "$@"
    assert_has "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache${suffix}" "$@"
    assert_has "/tmp/aiter_configs:rw,uid=$(id -u),gid=$(id -g),mode=1777" "$@"
}

assert_cache_args_absent() {
    assert_not_has "AITER_JIT_DIR=/tmp/aiter-jit" "$@"
    assert_not_has "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache" "$@"
    assert_not_has "/tmp/aiter_configs:rw,uid=$(id -u),gid=$(id -g),mode=1777" "$@"
}

TEST_HOME="$(mktemp -d)"
PATH_TEST_PARENT="$ROOT/.eval-tool-runner-test-$$"
QUALITY_TEST_RUN_ID="runner-test-$$-${RANDOM:-0}"
QUALITY_ARTIFACT_REL="quality_loop_runs/$QUALITY_TEST_RUN_ID"
QUALITY_WORKTREE_REL=".quality_loop_worktrees/$QUALITY_TEST_RUN_ID"
QUALITY_EVAL_ARTIFACT_DIR="$ROOT/.eval-tool-artifacts/quality-loop-$QUALITY_TEST_RUN_ID"
trap 'rm -rf -- "$TEST_HOME" "$PATH_TEST_PARENT" "$ROOT/$QUALITY_ARTIFACT_REL" "$ROOT/$QUALITY_WORKTREE_REL" "$QUALITY_EVAL_ARTIFACT_DIR" "$ROOT/tasks/.sikl-runner-test-$$"' EXIT
UNRELATED_GEAK_WORKFLOW_DIR="$TEST_HOME/unrelated-geak-workflow"
GEAK_SDK_PYTHONPATH="AKA_GEAK_SDK_PATH=/workspace/.aka-pyuserbase/geak-sdk"
mkdir -p "$UNRELATED_GEAK_WORKFLOW_DIR"
touch "$UNRELATED_GEAK_WORKFLOW_DIR/kernel_workflow.js"

bash -n "$RUNNER"

mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_PRIVILEGED=1)
assert_has --privileged "${args[@]}"
assert_has --cap-add=SYS_ADMIN "${args[@]}"
# A GPU fault must not write the device memory out as a core file onto the host's system disk.
assert_has core=1 "${args[@]}"
assert_has "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1" "${args[@]}"
# Host-network workers would otherwise collide on ROCr's PID-named IPC sockets
# (issue #166). Legacy IPC needs the DKMS amdgpu driver, so only gfx950, where
# multi-GPU tasks run, selects it by default; AKA_HIP_IPC_LEGACY overrides that.
assert_has --network=host "${args[@]}"
assert_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
for ipc_arch in gfx942 gfx1201 gfx1100; do
    mapfile -t args < <(run_shell_args AKA_GPU_ARCH="$ipc_arch")
    assert_not_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
    assert_not_has "HSA_ENABLE_IPC_MODE_LEGACY=0" "${args[@]}"
done
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_HIP_IPC_LEGACY=0)
assert_has "HSA_ENABLE_IPC_MODE_LEGACY=0" "${args[@]}"
assert_not_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1201 AKA_HIP_IPC_LEGACY=1)
assert_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
if run_shell_args AKA_GPU_ARCH=gfx950 AKA_HIP_IPC_LEGACY=yes >/dev/null; then
    fail "invalid HIP IPC mode was accepted"
fi
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_PRIVILEGED=0 AKA_VISIBLE_GPU=2)
for elevated in --privileged --cap-add=SYS_ADMIN --cap-add=SYS_PTRACE \
    --security-opt=seccomp=unconfined --ipc=host --network=host; do
    assert_not_has "$elevated" "${args[@]}"
done
assert_has 'ROCR_VISIBLE_DEVICES=2' "${args[@]}"
assert_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
assert_has "$(id -u):$(id -g)" "${args[@]}"
assert_has core=1 "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_PRIVILEGED=0 AKA_DOCKER_NETWORK=host)
assert_has --network=host "${args[@]}"
assert_not_has --privileged "${args[@]}"
assert_not_has --cap-add=SYS_ADMIN "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_NETWORK=none)
assert_has --network=none "${args[@]}"
assert_not_has --network=host "${args[@]}"
if run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_NETWORK=invalid >/dev/null; then
    fail "invalid worker network was accepted"
fi
if run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_PRIVILEGED=invalid >/dev/null; then
    fail "invalid privilege mode was accepted"
fi

# exec runs one command in the runtime with the requested GPU, no agent CLI and
# no forwarded credentials, and refuses an empty command.
mapfile -t args < <(env HOME="$TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_VISIBLE_GPU=3 \
    ANTHROPIC_AUTH_TOKEN=exec-must-not-receive-this \
    bash "$RUNNER" exec python3 -c 'print("screen")' 2>/dev/null)
assert_has 'ROCR_VISIBLE_DEVICES=3' "${args[@]}"
assert_has "HSA_ENABLE_IPC_MODE_LEGACY=1" "${args[@]}"
assert_has 'print("screen")' "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "-it" "${args[@]}"
if env HOME="$TEST_HOME" AKA_GPU_ARCH=gfx950 bash "$RUNNER" exec >/dev/null 2>&1; then
    fail "exec without a command was accepted"
fi

# Sanitizer sidecars accept the scoring runtime only when the selected reference
# and the known manifest reference resolve to the same immutable local config ID,
# and launch that ID rather than a mutable tag. An alias to identical content is
# valid; a retagged image is rejected.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950)
assert_has "AKA_ROCM_SDK_CORE_RUNTIME=1" "${args[@]}"
# The profiler wrapper is a read-only mount outside the checkout, named to the framework.
assert_has "AKA_RUNTIME_BIN=/opt/aka-runtime-bin" "${args[@]}"
assert_has "$ROOT/src/scripts/rocm_sdk_runtime.py:/opt/aka-runtime-bin/rocprofv3:ro" "${args[@]}"
for profiler_arch in gfx942 gfx1201; do
    mapfile -t args < <(run_shell_args AKA_GPU_ARCH="$profiler_arch")
    assert_not_has "AKA_ROCM_SDK_CORE_RUNTIME=1" "${args[@]}"
    assert_not_has "AKA_RUNTIME_BIN=/opt/aka-runtime-bin" "${args[@]}"
done
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE=custom/image:tag)
assert_not_has "AKA_ROCM_SDK_CORE_RUNTIME=1" "${args[@]}"

mapfile -t verified_image < <(
    FAKE_SELECTED_IMAGE_ID=sha256:verified-config \
    FAKE_PINNED_IMAGE_ID=sha256:verified-config \
    bash "$RUNNER" _verify_eval_tool_scoring_image gfx950 "$PINNED_GFX950_IMAGE"
)
[[ "${verified_image[0]}" == "sha256:verified-config" ]] \
    || fail "verified scoring launch did not freeze the immutable image ID"
[[ "${verified_image[1]}" == "sha256:verified-config" ]] \
    || fail "verified scoring image ID was not exported"
[[ "${verified_image[2]}" == "$PINNED_GFX950_IMAGE" ]] \
    || fail "human-readable scoring image reference was not preserved"

mapfile -t verified_alias < <(
    FAKE_SELECTED_IMAGE_ID=sha256:verified-config \
    FAKE_PINNED_IMAGE_ID=sha256:verified-config \
    bash "$RUNNER" _verify_eval_tool_scoring_image gfx950 example.invalid/scoring:alias
)
[[ "${verified_alias[0]}" == "sha256:verified-config" ]] \
    || fail "byte-identical scoring image alias was not frozen by ID"

mapfile -t alias_args < <(
    AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE=example.invalid/scoring:alias \
    bash -c 'source "$1" smoke >/dev/null; verify_eval_tool_scoring_image; build_docker_args 0; printf "%s\n" "${docker_args[@]}"' _ "$RUNNER"
)
assert_has "AKA_ROCM_SDK_CORE_RUNTIME=1" "${alias_args[@]}"

if FAKE_SELECTED_IMAGE_ID=sha256:retagged \
    FAKE_PINNED_IMAGE_ID=sha256:verified-config \
    bash "$RUNNER" _verify_eval_tool_scoring_image \
        gfx950 "$PINNED_GFX950_IMAGE" >/dev/null 2>&1; then
    fail "retagged scoring image unexpectedly passed immutable verification"
fi

# A rollback runtime needs its matching historical sidecars; it must not be
# accepted by the ROCm 10 tool profile.
if FAKE_SELECTED_IMAGE_ID=sha256:rocm72 \
    FAKE_PINNED_IMAGE_ID=sha256:rocm10 \
    bash "$RUNNER" _verify_eval_tool_scoring_image gfx950 \
        lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705 >/dev/null 2>&1; then
    fail "ROCm 7.2 scoring runtime unexpectedly passed ROCm 10 tool verification"
fi

# Artifact bind sources must be physical repository directories. Reject both a
# symlink in the parent and symlinks pre-created at namespace/worker boundaries.
mkdir -p "$PATH_TEST_PARENT/good"
prepared_path="$(
    bash "$RUNNER" _prepare_eval_tool_artifact_dir \
        "$PATH_TEST_PARENT/good" worker-safe
)"
[[ "$prepared_path" == "$PATH_TEST_PARENT/good/.eval-tool-artifacts/worker-safe" ]] \
    || fail "artifact directory was not physically canonicalized"

ln -s "$PATH_TEST_PARENT/good" "$PATH_TEST_PARENT/parent-link"
if bash "$RUNNER" _prepare_eval_tool_artifact_dir \
    "$PATH_TEST_PARENT/parent-link" worker >/dev/null 2>&1; then
    fail "symlinked artifact parent unexpectedly passed containment"
fi

mkdir -p "$PATH_TEST_PARENT/namespace-link" "$TEST_HOME/outside-namespace"
ln -s "$TEST_HOME/outside-namespace" \
    "$PATH_TEST_PARENT/namespace-link/.eval-tool-artifacts"
if bash "$RUNNER" _prepare_eval_tool_artifact_dir \
    "$PATH_TEST_PARENT/namespace-link" worker >/dev/null 2>&1; then
    fail "symlinked artifact namespace unexpectedly passed containment"
fi

mkdir -p "$PATH_TEST_PARENT/worker-link/.eval-tool-artifacts" "$TEST_HOME/outside-worker"
ln -s "$TEST_HOME/outside-worker" \
    "$PATH_TEST_PARENT/worker-link/.eval-tool-artifacts/worker"
if bash "$RUNNER" _prepare_eval_tool_artifact_dir \
    "$PATH_TEST_PARENT/worker-link" worker >/dev/null 2>&1; then
    fail "symlinked worker artifact directory unexpectedly passed containment"
fi

if bash "$RUNNER" _prepare_eval_tool_artifact_dir \
    "$PATH_TEST_PARENT/good" .. >/dev/null 2>&1; then
    fail "dot-dot artifact label unexpectedly passed validation"
fi

# The internal container subcommand must forward the selected agent list instead
# of falling back to its all-three default. A fake Python records the environment
# without invoking any real agent CLI.
FAKE_BIN="$TEST_HOME/fake-bin"
mkdir -p "$FAKE_BIN"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$AKA_CHECK_AGENTS"\n' > "$FAKE_BIN/python"
chmod +x "$FAKE_BIN/python"
forwarded_agents="$(PATH="$FAKE_BIN:$PATH" bash "$RUNNER" _container_check_agents cursor)"
[[ "$forwarded_agents" == "cursor" ]] || fail "container check received '$forwarded_agents', expected cursor"

# The Claude Code login check names the login a run's sessions will use: the long-lived token when
# the variable is set, otherwise the copied login files with the end of the sign-in. It prints
# neither the account nor the token.
CLAUDE_CHECK_BIN="$TEST_HOME/claude-check-bin"
mkdir -p "$CLAUDE_CHECK_BIN"
ln -s "$REAL_PYTHON3" "$CLAUDE_CHECK_BIN/python"
cat > "$CLAUDE_CHECK_BIN/claude" <<'CLAUDE_EOF'
#!/usr/bin/env bash
case "$*" in
    --version) echo "9.9.9 (Claude Code)" ;;
    "auth status")
        printf '{"loggedIn": true, "authMethod": "claude.ai", "subscriptionType": "team", "email": "acct-secret@example.com"}\n' ;;
    "auth status --text")
        printf 'Login method: Claude Team account\nOrganization: acct-secret-org\nEmail: acct-secret@example.com\n'
        [[ -n "${FAKE_CLAUDE_NO_END:-}" ]] \
            || printf 'Sign-in ends: between 2026-12-20 and 2026-12-23 (2026-12-23T17:04:11.000Z)\n' ;;
esac
CLAUDE_EOF
chmod +x "$CLAUDE_CHECK_BIN/claude"
claude_check="$(env -u CLAUDE_CODE_OAUTH_TOKEN PATH="$CLAUDE_CHECK_BIN:$PATH" \
    bash "$RUNNER" _container_check_agents claude_code 2>&1)" || fail "Claude Code login check failed: $claude_check"
[[ "$claude_check" == *"claude_status=loggedIn authMethod=claude.ai subscriptionType=team version=9.9.9 (Claude Code)"* ]] \
    || fail "Claude Code login check output changed: $claude_check"
[[ "$claude_check" == *"claude_login=copy of the host's login files (Sign-in ends: between 2026-12-20 and 2026-12-23"* ]] \
    || fail "Claude Code login check did not name the copied login and its end: $claude_check"
[[ "$claude_check" == *"Sessions fail once the sign-in ends"*"docs/how-to/agents.md#agent-logins-in-a-run"* ]] \
    || fail "Claude Code login check did not point to the login guide: $claude_check"
# A CLI that reports no end (an older release, or a login without one) is said to report none.
claude_check="$(env -u CLAUDE_CODE_OAUTH_TOKEN FAKE_CLAUDE_NO_END=1 PATH="$CLAUDE_CHECK_BIN:$PATH" \
    bash "$RUNNER" _container_check_agents claude_code 2>&1)" || fail "Claude Code login check failed: $claude_check"
[[ "$claude_check" == *"claude_login=copy of the host's login files (the CLI reports no end of the sign-in)."* ]] \
    || fail "Claude Code login check did not say that no end is reported: $claude_check"
[[ "$claude_check" != *"acct-secret"* ]] || fail "Claude Code login check repeated account details: $claude_check"
claude_check="$(CLAUDE_CODE_OAUTH_TOKEN=fixture-token-not-a-secret PATH="$CLAUDE_CHECK_BIN:$PATH" \
    bash "$RUNNER" _container_check_agents claude_code 2>&1)" || fail "Claude Code token check failed: $claude_check"
[[ "$claude_check" == *"claude_login=CLAUDE_CODE_OAUTH_TOKEN (long-lived token; a run renews nothing)"* ]] \
    || fail "Claude Code login check did not name the token: $claude_check"
[[ "$claude_check" != *"copy of the host's login files"* && "$claude_check" != *"fixture-token-not-a-secret"* ]] \
    || fail "Claude Code token check named the login files or printed the token: $claude_check"

# The Grok Build login check says whether the CLI is signed in. It repeats nothing that
# `grok whoami` prints, which names the account and its team, also when the command fails.
GROK_CHECK_BIN="$TEST_HOME/grok-check-bin"
mkdir -p "$GROK_CHECK_BIN"
ln -s "$REAL_PYTHON3" "$GROK_CHECK_BIN/python"
cat > "$GROK_CHECK_BIN/grok" <<'GROK_EOF'
#!/usr/bin/env bash
case "$1" in
    --version) echo "grok 9.9.9 (test)" ;;
    whoami)
        if [[ "${FAKE_GROK_LOGIN:-1}" == "1" ]]; then
            printf 'Logged in as acct-secret@example.com\nTeam: acct-secret-team\n'
        else
            echo "The session of acct-secret@example.com has expired" >&2
            exit 1
        fi
        ;;
esac
GROK_EOF
chmod +x "$GROK_CHECK_BIN/grok"
grok_check="$(PATH="$GROK_CHECK_BIN:$PATH" bash "$RUNNER" _container_check_agents grok_build 2>&1)" \
    || fail "Grok Build login check failed for a signed-in CLI: $grok_check"
[[ "$grok_check" == *"grok_status=logged_in version=grok 9.9.9 (test)"* ]] \
    || fail "Grok Build login check printed: $grok_check"
[[ "$grok_check" != *acct-secret* ]] || fail "Grok Build login check printed the account"
if grok_check="$(FAKE_GROK_LOGIN=0 PATH="$GROK_CHECK_BIN:$PATH" bash "$RUNNER" _container_check_agents grok_build 2>&1)"; then
    fail "Grok Build login check passed for a CLI that is not signed in"
fi
[[ "$grok_check" == *"grok is not logged in"* ]] || fail "Grok Build login check failed with: $grok_check"
[[ "$grok_check" != *acct-secret* ]] || fail "Grok Build login check printed the account of a failed login"

# The gfx950 default uses the immutable manifest, not the movable dated tag,
# and retains the verified image's writable caches.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950)
assert_has "$DEFAULT_GFX950_IMAGE" "${args[@]}"
assert_has "AKA_SCORING_IMAGE_REFERENCE=$DEFAULT_GFX950_IMAGE" "${args[@]}"
assert_not_has "$PINNED_GFX950_IMAGE" "${args[@]}"
assert_cache_args_present "" "${args[@]}"
assert_not_has "AITER_ROOT_DIR=/tmp/aiter-root" "${args[@]}"

# An explicit analysis requirement reaches the container instead of being
# confused with the core graph/event timing prerequisites.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_REQUIRED_PROFILERS=rocprof-compute,rocprofv3)
assert_has "AKA_REQUIRED_PROFILERS=rocprof-compute,rocprofv3" "${args[@]}"

# A worker suffix must isolate both runtime cache directories.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_CACHE_SUFFIX=worker/3)
assert_cache_args_present "-worker_3" "${args[@]}"

# Explicitly selecting the same verified tag has the same behavior.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_SCORING_IMAGE_REFERENCE=stale-host-image)
assert_has "AKA_SCORING_IMAGE_REFERENCE=$DEFAULT_GFX950_IMAGE" "${args[@]}"
assert_not_has "AKA_SCORING_IMAGE_REFERENCE=stale-host-image" "${args[@]}"

mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE=lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705)
assert_has "AKA_SCORING_IMAGE_REFERENCE=lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705" "${args[@]}"

mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE="$PINNED_GFX950_IMAGE")
assert_has "$PINNED_GFX950_IMAGE" "${args[@]}"
assert_has "AKA_SCORING_IMAGE_REFERENCE=$PINNED_GFX950_IMAGE" "${args[@]}"
assert_cache_args_present "" "${args[@]}"

# The qualification image has the same non-root cache requirement. Test both
# public references and per-worker isolation without promoting it to default.
for image in \
    lmsysorg/sglang@sha256:7a3087bc8b17b246a807215c37e2260e2b83c052423a92cb73966eea5d8b2d7f \
    lmsysorg/sglang-rocm:v0.5.19-rocm10-mi35x-20260913 \
    lmsysorg/sglang-rocm@sha256:106a7adbeec5554b6e66a4bda0b3694af442717b9fe92754a9885520077b6f93 \
    lmsysorg/sglang:v0.5.20-rocm10-mi35x \
    lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69; do
    mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE="$image" AKA_CACHE_SUFFIX=worker-3)
    assert_has "$image" "${args[@]}"
    assert_cache_args_present "-worker-3" "${args[@]}"
done

# A DeepSeek run config that pins the ROCm 10 image selects it without an
# environment image override.
# Check the emitted Docker argv for all config-driven execution modes.
DEEPSEEK_IMAGE="lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69"
DEEPSEEK_CONFIG="$TEST_HOME/deepseek-config-image.yaml"
cp "$ROOT/example_configs/quickstart_deepseek_harness_mi355x.yaml" "$DEEPSEEK_CONFIG"
printf '\ndocker_image: %s\n' "$DEEPSEEK_IMAGE" >> "$DEEPSEEK_CONFIG"
# Image selection only: keep the default sanitizer sidecars out of this argv.
printf 'evaluation_tools: false\n' >> "$DEEPSEEK_CONFIG"
IMAGE_TEST_HOME="$TEST_HOME/image-home"
IMAGE_TEST_PREFIX="$TEST_HOME/image-node"
# A host whose Claude Code was used before: beside the login files, its state directory holds an
# instruction file, the prompt history and a project's sessions, and ~/.claude.json names the
# projects it was started in.
mkdir -p "$IMAGE_TEST_HOME/.claude/projects/-work-private-project" "$IMAGE_TEST_PREFIX/bin"
touch "$IMAGE_TEST_HOME/.claude/.credentials.json" "$IMAGE_TEST_HOME/.claude/settings.json" \
    "$IMAGE_TEST_HOME/.claude/CLAUDE.md" "$IMAGE_TEST_HOME/.claude/history.jsonl" \
    "$IMAGE_TEST_HOME/.claude/projects/-work-private-project/session.jsonl" \
    "$IMAGE_TEST_PREFIX/bin/node" "$IMAGE_TEST_PREFIX/bin/claude"
printf '%s\n' '{"numStartups": 7, "oauthAccount": {"emailAddress": "user@example.com"}, "hasCompletedOnboarding": true, "projects": {"/work/private-project": {"lastSessionId": "s1", "history": [{"display": "an earlier prompt"}]}}}' \
    > "$IMAGE_TEST_HOME/.claude.json"
for mode in check-agents preflight run parallel-run; do
    env HOME="$IMAGE_TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" GPU_IDS=0,1 \
        bash "$RUNNER" "$mode" --config_name "$DEEPSEEK_CONFIG" \
        > "$TEST_HOME/deepseek-$mode.args" 2> "$TEST_HOME/deepseek-$mode.err" || {
        cat "$TEST_HOME/deepseek-$mode.err" >&2
        fail "DeepSeek config failed for $mode"
    }
    mapfile -t args < "$TEST_HOME/deepseek-$mode.args"
    assert_has "$DEEPSEEK_IMAGE" "${args[@]}"
    assert_not_has "lmsysorg/sglang-rocm@sha256:b435b508b5aa696abb25c909341ce73e41574c4271cf716bed72418dcea86b78" "${args[@]}"
    if [[ "$mode" != parallel-run ]]; then
        assert_cache_args_present "" "${args[@]}"
    else
        [[ "$(awk -v image="$DEEPSEEK_IMAGE" '$0 == image {n++} END {print n+0}' \
            "$TEST_HOME/deepseek-$mode.args")" == 5 ]] \
            || fail "parallel DeepSeek run did not use ROCm 10 for all five containers"
    fi
done

# A serial run gives agents a private HOME in both of its containers, as
# parallel workers have: the agent's login files are mounted read-only for
# copying, and the host's HOME and agent state are never mounted writable.
mapfile -t args < "$TEST_HOME/deepseek-run.args"
assert_has "HOME=/tmp/aka-home-serial-preflight" "${args[@]}"
assert_has "HOME=/tmp/aka-home-serial" "${args[@]}"
assert_has "CODEX_HOME=/tmp/aka-home-serial/.codex" "${args[@]}"
assert_not_has "HOME=$IMAGE_TEST_HOME" "${args[@]}"
[[ "$(awk '$0 == "AGENT_KERNEL_ARENA_ISOLATED_HOME=1" {n++} END {print n+0}' \
    "$TEST_HOME/deepseek-run.args")" == 2 ]] \
    || fail "serial run did not isolate HOME in its preflight and run containers"
assert_not_has "$IMAGE_TEST_HOME/.claude:$IMAGE_TEST_HOME/.claude" "${args[@]}"
assert_not_has "$IMAGE_TEST_HOME/.claude.json:$IMAGE_TEST_HOME/.claude.json" "${args[@]}"
assert_before "HOME=/tmp/aka-home-serial-preflight" "_container_preflight" "${args[@]}"
assert_before "HOME=/tmp/aka-home-serial" "main.py" "${args[@]}"

# Of the host's Claude Code state, every container of a run and the agent check get the login
# files alone: one read-only mount per file, and ~/.claude.json as a reduced copy from a private
# directory. The state directory and the file itself, which hold the sessions, the prompt history,
# the instruction file and the list of projects, are never mounted.
for mode in check-agents run parallel-run; do
    mapfile -t args < "$TEST_HOME/deepseek-$mode.args"
    for name in .credentials.json settings.json; do
        assert_has "$IMAGE_TEST_HOME/.claude/$name:/opt/aka-agent-state/.claude/$name:ro" "${args[@]}"
    done
    assert_has_match "*/aka-agent-state.*/.claude.json:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"
    assert_not_has "$IMAGE_TEST_HOME/.claude:/opt/aka-agent-state/.claude:ro" "${args[@]}"
    assert_not_has "$IMAGE_TEST_HOME/.claude.json:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"
    assert_no_match "$IMAGE_TEST_HOME/.claude:*" "${args[@]}"
    assert_no_match "$IMAGE_TEST_HOME/.claude.json:*" "${args[@]}"
    for name in CLAUDE.md history.jsonl projects; do
        assert_no_match "*$IMAGE_TEST_HOME/.claude/$name*" "${args[@]}"
    done
done
[[ "$(grep -c -- '/\.claude\.json:/opt/aka-agent-state/\.claude\.json:ro$' "$TEST_HOME/deepseek-run.args")" == 2 ]] \
    || fail "serial run did not give the reduced Claude Code config to its preflight and run containers"

# The agent check sees what the containers of a run see, in a private HOME of its own.
# AGENT_HOME_ISOLATION=0 checks the host's state in place, as a non-isolated container uses it.
mapfile -t args < "$TEST_HOME/deepseek-check-agents.args"
assert_has "AGENT_KERNEL_ARENA_ISOLATED_HOME=1" "${args[@]}"
assert_has "HOME=/tmp/aka-home-check-agents" "${args[@]}"
assert_not_has "HOME=$IMAGE_TEST_HOME" "${args[@]}"
mapfile -t args < <(run_check_args "$IMAGE_TEST_HOME" "$DEEPSEEK_CONFIG" \
    AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX")
assert_has "HOME=$IMAGE_TEST_HOME" "${args[@]}"
assert_has "$IMAGE_TEST_HOME/.claude:$IMAGE_TEST_HOME/.claude" "${args[@]}"
assert_has "$IMAGE_TEST_HOME/.claude.json:$IMAGE_TEST_HOME/.claude.json" "${args[@]}"
assert_not_has "AGENT_KERNEL_ARENA_ISOLATED_HOME=1" "${args[@]}"
assert_no_match "*:/opt/aka-agent-state/*" "${args[@]}"

# The reduced config holds the login and first-run settings and none of the host's use of the
# CLI. It is readable by its owner only, in a directory of the runner's own that is gone once
# the container has ended, whether the container succeeded or failed.
STATE_STAGE_TMP="$TEST_HOME/state-stage-tmp"
for container_exit in 0 7; do
    STATE_CAPTURE="$TEST_HOME/state-capture-$container_exit"
    rm -rf "$STATE_STAGE_TMP"
    mkdir -p "$STATE_STAGE_TMP" "$STATE_CAPTURE"
    status=0
    env HOME="$IMAGE_TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" \
        TMPDIR="$STATE_STAGE_TMP" FAKE_AGENT_STATE_CAPTURE="$STATE_CAPTURE" FAKE_DOCKER_EXIT="$container_exit" \
        bash "$RUNNER" check-agents --config_name "$DEEPSEEK_CONFIG" > "$STATE_CAPTURE/args" 2>/dev/null || status=$?
    [[ "$status" == "$container_exit" ]] || fail "check-agents exited $status for a container that exited $container_exit"
    [[ -s "$STATE_CAPTURE/claude.json" ]] || fail "no reduced Claude Code config was mounted"
    "$REAL_PYTHON3" - "$STATE_CAPTURE/claude.json" <<'PY' || fail "the reduced Claude Code config is not the login settings alone"
import json, sys
config = json.load(open(sys.argv[1]))
assert config == {"oauthAccount": {"emailAddress": "user@example.com"}, "hasCompletedOnboarding": True}, config
PY
    ! grep -q "private-project" "$STATE_CAPTURE/claude.json" \
        || fail "the reduced Claude Code config names a project of the host"
    [[ "$(cat "$STATE_CAPTURE/modes")" == "0o600 0o700" ]] \
        || fail "the reduced Claude Code config is readable by others: $(cat "$STATE_CAPTURE/modes")"
    mapfile -t args < "$STATE_CAPTURE/args"
    assert_has_match "$STATE_STAGE_TMP/aka-agent-state.*/.claude.json:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"
    ! compgen -G "$STATE_STAGE_TMP/aka-agent-state.*" > /dev/null \
        || fail "the runner left its copy of a login file behind (container exit $container_exit)"
done
grep -q '"projects"' "$IMAGE_TEST_HOME/.claude.json" || fail "the host's Claude Code config was changed"

# A ~/.claude.json that cannot be reduced is not given to the container at all, never whole:
# the agent check in the container then reports a CLI that is not signed in.
UNREADABLE_CLAUDE_HOME="$TEST_HOME/unreadable-claude-home"
mkdir -p "$UNREADABLE_CLAUDE_HOME/.claude"
touch "$UNREADABLE_CLAUDE_HOME/.claude/.credentials.json"
printf 'not json, with a private-project name\n' > "$UNREADABLE_CLAUDE_HOME/.claude.json"
env HOME="$UNREADABLE_CLAUDE_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" \
    bash "$RUNNER" check-agents --config_name "$DEEPSEEK_CONFIG" \
    > "$TEST_HOME/unreadable-claude.args" 2> "$TEST_HOME/unreadable-claude.err" \
    || fail "check-agents did not start its container without the Claude Code config"
mapfile -t args < "$TEST_HOME/unreadable-claude.args"
assert_has "$UNREADABLE_CLAUDE_HOME/.claude/.credentials.json:/opt/aka-agent-state/.claude/.credentials.json:ro" "${args[@]}"
assert_no_match "*:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"
grep -q "is not given to the container" "$TEST_HOME/unreadable-claude.err" \
    || fail "the runner did not say that it withheld the Claude Code config"
! grep -q "private-project" "$TEST_HOME/unreadable-claude.err" \
    || fail "the runner quoted the Claude Code config in its message"

# Global and architecture overrides retain their established priority.
mapfile -t args < <(run_check_args "$IMAGE_TEST_HOME" "$DEEPSEEK_CONFIG" \
    AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" AKA_DOCKER_IMAGE_GFX950=example.invalid/arch:override)
assert_has example.invalid/arch:override "${args[@]}"
assert_not_has "$DEEPSEEK_IMAGE" "${args[@]}"
mapfile -t args < <(run_check_args "$IMAGE_TEST_HOME" "$DEEPSEEK_CONFIG" \
    AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" AKA_DOCKER_IMAGE_GFX950=example.invalid/arch:override \
    AKA_DOCKER_IMAGE=example.invalid/global:override)
assert_has example.invalid/global:override "${args[@]}"
assert_not_has example.invalid/arch:override "${args[@]}"
assert_not_has "$DEEPSEEK_IMAGE" "${args[@]}"

# Invalid explicit values must fail instead of silently falling back to ROCm 7.2.
for value in null true 123 '[]' '{}' '""' '"--privileged"' '"image name"'; do
    printf 'target_gpu_model: MI355X\ndocker_image: %s\n' "$value" > "$TEST_HOME/bad-image.yaml"
    if run_check_args "$IMAGE_TEST_HOME" "$TEST_HOME/bad-image.yaml" \
        AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" > "$TEST_HOME/bad-image.args"; then
        fail "invalid config docker_image was accepted: $value"
    fi
    [[ ! -s "$TEST_HOME/bad-image.args" ]] || fail "invalid config launched Docker"
done

# Old and custom gfx950 images retain their existing Docker arguments.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE="$OLD_GFX950_IMAGE")
assert_cache_args_absent "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx950 AKA_DOCKER_IMAGE_GFX950=example.invalid/custom:latest)
assert_cache_args_absent "${args[@]}"

# The unchanged gfx942 default does not receive the gfx950-only configuration.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx942)
assert_has "lmsysorg/sglang:v0.5.12-rocm720-mi30x" "${args[@]}"
assert_cache_args_absent "${args[@]}"
assert_not_has "AITER_ROOT_DIR=/tmp/aiter-root" "${args[@]}"

# RDNA4 selects its derived image, keeps the host UID and standard
# runtime paths, and receives no gfx950-specific FlyDSL cache or tmpfs mount.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1201)
assert_has "agent-kernel-arena:rdna4-rocm10-v1" "${args[@]}"
assert_has "$(id -u):$(id -g)" "${args[@]}"
expected_username="$(id -un 2>/dev/null)" || expected_username="aka-$(id -u)"
assert_has "USER=$expected_username" "${args[@]}"
assert_has "LOGNAME=$expected_username" "${args[@]}"
assert_has "AITER_ROOT_DIR=/tmp/aiter-root" "${args[@]}"
assert_has "AITER_JIT_DIR=/tmp/aiter-jit" "${args[@]}"
assert_has "AGENT_KERNEL_ARENA_GPU_ARCH=gfx1201" "${args[@]}"
assert_has "PYTORCH_ROCM_ARCH=gfx1201" "${args[@]}"
assert_not_has "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache" "${args[@]}"
assert_not_has "/tmp/aiter_configs:rw,uid=$(id -u),gid=$(id -g),mode=1777" "${args[@]}"
mapfile -t args < <(
    id() {
        # GNU id prints a numeric UID and exits nonzero when passwd has no name.
        if [[ "$*" == "-un" ]]; then command id -u; return 1; fi
        command id "$@"
    }
    export -f id
    run_shell_args AKA_GPU_ARCH=gfx1201
)
assert_has "USER=aka-$(id -u)" "${args[@]}"
assert_has "LOGNAME=aka-$(id -u)" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1201 AKA_CACHE_SUFFIX=worker-0)
assert_has "AITER_ROOT_DIR=/tmp/aiter-root-worker-0" "${args[@]}"
assert_has "AITER_JIT_DIR=/tmp/aiter-jit-worker-0" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1201 \
    AKA_DOCKER_IMAGE_GFX1201=example.invalid/rdna:custom)
assert_has "example.invalid/rdna:custom" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1201 \
    AKA_DOCKER_IMAGE_GFX1201=example.invalid/rdna:custom \
    AKA_DOCKER_IMAGE=example.invalid/global:override)
assert_has "example.invalid/global:override" "${args[@]}"

# Explicit prebuild/rebuild is GPU-independent and uses only docker/rdna4 as context.
mapfile -t args < <(bash "$RUNNER" build-rdna4-image)
assert_has "build" "${args[@]}"
assert_has "--pull=false" "${args[@]}"
assert_has "$ROOT/docker/rdna4/Dockerfile" "${args[@]}"
assert_has "$ROOT/docker/rdna4" "${args[@]}"
assert_not_has "$ROOT" "${args[@]}"
mapfile -t args < <(AKA_DOCKER_IMAGE_GFX1201=example.invalid/rdna:build \
    bash "$RUNNER" build-rdna4-image)
assert_has "example.invalid/rdna:build" "${args[@]}"

# Radeon PRO W7900 (gfx1100) runs the RDNA4 image with the same container-local
# AITER paths, a container-local FlyDSL kernel cache (the host-home path is not
# writable), and no gfx950 tmpfs mount.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1100)
assert_has "agent-kernel-arena:rdna4-rocm10-v1" "${args[@]}"
assert_has "AGENT_KERNEL_ARENA_GPU_ARCH=gfx1100" "${args[@]}"
assert_has "PYTORCH_ROCM_ARCH=gfx1100" "${args[@]}"
assert_has "AITER_ROOT_DIR=/tmp/aiter-root" "${args[@]}"
assert_has "AITER_JIT_DIR=/tmp/aiter-jit" "${args[@]}"
assert_has "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache" "${args[@]}"
assert_not_has "/tmp/aiter_configs:rw,uid=$(id -u),gid=$(id -g),mode=1777" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1100 AKA_CACHE_SUFFIX=worker-0)
assert_has "AITER_JIT_DIR=/tmp/aiter-jit-worker-0" "${args[@]}"
assert_has "FLYDSL_RUNTIME_CACHE_DIR=/tmp/flydsl-runtime-cache-worker-0" "${args[@]}"
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx1100 \
    AKA_DOCKER_IMAGE_GFX1100=example.invalid/w7900:custom)
assert_has "example.invalid/w7900:custom" "${args[@]}"
# Other gfx11 parts have no image and are refused rather than given the W7900 one.
if env HOME="$TEST_HOME" AKA_AGENTS=test-noop-agent AKA_GPU_ARCH=gfx1101 \
    bash "$RUNNER" shell > "$TEST_HOME/gfx1101.out" 2> "$TEST_HOME/gfx1101.err"; then
    fail "gfx1101 unexpectedly has a Docker image mapping"
fi
grep -q "No Docker image mapping for GPU arch 'gfx1101'" "$TEST_HOME/gfx1101.err" \
    || fail "gfx1101 refusal does not name the unmapped architecture"

# Image equality alone is insufficient: the selected architecture must be gfx950.
mapfile -t args < <(run_shell_args AKA_GPU_ARCH=gfx942 AKA_DOCKER_IMAGE="$PINNED_GFX950_IMAGE")
assert_cache_args_absent "${args[@]}"

# By default, check-agents provisions only the CLI selected by the config.
CURSOR_HOME="$TEST_HOME/cursor-home"
CURSOR_CONFIG="$TEST_HOME/cursor-config.yaml"
mkdir -p \
    "$CURSOR_HOME/.local/bin" \
    "$CURSOR_HOME/.local/share/cursor-agent" \
    "$CURSOR_HOME/.cursor" \
    "$CURSOR_HOME/.config/cursor"
touch "$CURSOR_HOME/.local/bin/cursor-agent"
printf 'agent:\n  template: cursor\n' > "$CURSOR_CONFIG"

mapfile -t args < <(run_check_args \
    "$CURSOR_HOME" \
    "$CURSOR_CONFIG" \
    ANTHROPIC_AUTH_TOKEN=cursor-must-not-receive-this \
    ANTHROPIC_BASE_URL=https://gateway.example/api \
    GEAK_V4_WORKFLOW_DIR="$UNRELATED_GEAK_WORKFLOW_DIR")
assert_has "$CURSOR_HOME/.local/share/cursor-agent:$CURSOR_HOME/.local/share/cursor-agent:ro" "${args[@]}"
assert_has "$CURSOR_HOME/.cursor:$CURSOR_HOME/.cursor" "${args[@]}"
assert_has "$CURSOR_HOME/.config/cursor:$CURSOR_HOME/.config/cursor" "${args[@]}"
assert_has "_container_check_agents" "${args[@]}"
assert_has "cursor" "${args[@]}"
assert_not_has "$CURSOR_HOME/.claude:$CURSOR_HOME/.claude" "${args[@]}"
assert_not_has "$CURSOR_HOME/.codex:$CURSOR_HOME/.codex" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "ANTHROPIC_BASE_URL" "${args[@]}"
assert_not_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
assert_not_has "$UNRELATED_GEAK_WORKFLOW_DIR:$UNRELATED_GEAK_WORKFLOW_DIR:ro" "${args[@]}"
assert_not_has "GEAK_V4_WORKFLOW_DIR=$UNRELATED_GEAK_WORKFLOW_DIR" "${args[@]}"

# An isolated container gets Cursor Agent's configuration file and its login file, and nothing
# else of its two host directories: not the chats, the prompt history or the per-project records.
# With no login file to give, the runner stops before a container starts and names the file;
# it does not fall back to the directory.
if cursor_error="$(run_check_args "$CURSOR_HOME" "$CURSOR_CONFIG" AGENT_HOME_ISOLATION=1 2>&1)"; then
    fail "an isolated Cursor Agent check started without a login file"
fi
cursor_error="$(env HOME="$CURSOR_HOME" AKA_GPU_ARCH=gfx950 \
    bash "$RUNNER" check-agents --config_name "$CURSOR_CONFIG" 2>&1 >/dev/null || true)"
[[ "$cursor_error" == *"Cursor Agent login not found: none of auth.json in $CURSOR_HOME/.config/cursor"* ]] \
    || fail "a missing Cursor Agent login file is reported as: $cursor_error"
mkdir -p "$CURSOR_HOME/.cursor/chats" "$CURSOR_HOME/.cursor/projects"
touch "$CURSOR_HOME/.cursor/cli-config.json" "$CURSOR_HOME/.cursor/prompt_history.json" \
    "$CURSOR_HOME/.cursor/chats/chat.json" "$CURSOR_HOME/.config/cursor/auth.json"
mapfile -t args < <(run_check_args "$CURSOR_HOME" "$CURSOR_CONFIG" AGENT_HOME_ISOLATION=1 \
    AKA_CONTAINER_HOME=/tmp/cursor-worker-home)
assert_has "$CURSOR_HOME/.local/share/cursor-agent:$CURSOR_HOME/.local/share/cursor-agent:ro" "${args[@]}"
assert_has "$CURSOR_HOME/.cursor/cli-config.json:/opt/aka-agent-state/.cursor/cli-config.json:ro" "${args[@]}"
assert_has "$CURSOR_HOME/.config/cursor/auth.json:/opt/aka-agent-state/.config/cursor/auth.json:ro" "${args[@]}"
assert_has "HOME=/tmp/cursor-worker-home" "${args[@]}"
assert_no_match "$CURSOR_HOME/.cursor:*" "${args[@]}"
assert_no_match "$CURSOR_HOME/.config/cursor:*" "${args[@]}"
for name in prompt_history.json chats projects; do
    assert_no_match "*$CURSOR_HOME/.cursor/$name*" "${args[@]}"
done

# Grok Build's launcher in ~/.local/bin links into ~/.grok/bin, whose links point
# at the binary in ~/.grok/downloads. An isolated worker gets that installation
# read-only in place and the login and configuration files alone as state: the
# host's sessions, memory and logs are not mounted.
GROK_HOST_HOME="$TEST_HOME/grok-home"
GROK_CONFIG="$TEST_HOME/grok-config.yaml"
mkdir -p "$GROK_HOST_HOME/.local/bin" "$GROK_HOST_HOME/.grok/bin" "$GROK_HOST_HOME/.grok/downloads" \
    "$GROK_HOST_HOME/.grok/sessions"
touch "$GROK_HOST_HOME/.grok/downloads/agent-host" "$GROK_HOST_HOME/.grok/auth.json" \
    "$GROK_HOST_HOME/.grok/config.toml" "$GROK_HOST_HOME/.grok/sessions/private"
ln -s "$GROK_HOST_HOME/.grok/downloads/agent-host" "$GROK_HOST_HOME/.grok/bin/grok"
ln -s "$GROK_HOST_HOME/.grok/bin/grok" "$GROK_HOST_HOME/.local/bin/grok"
printf 'agent:\n  template: grok_build\n' > "$GROK_CONFIG"

mapfile -t args < <(run_check_args \
    "$GROK_HOST_HOME" \
    "$GROK_CONFIG" \
    AGENT_HOME_ISOLATION=1 \
    AKA_CONTAINER_HOME=/tmp/grok-worker-home)
assert_has "$GROK_HOST_HOME/.local/bin:$GROK_HOST_HOME/.local/bin:ro" "${args[@]}"
assert_has "$GROK_HOST_HOME/.grok/bin:$GROK_HOST_HOME/.grok/bin:ro" "${args[@]}"
assert_has "$GROK_HOST_HOME/.grok/downloads:$GROK_HOST_HOME/.grok/downloads:ro" "${args[@]}"
assert_has "$GROK_HOST_HOME/.grok/auth.json:/opt/aka-agent-state/.grok/auth.json:ro" "${args[@]}"
assert_has "$GROK_HOST_HOME/.grok/config.toml:/opt/aka-agent-state/.grok/config.toml:ro" "${args[@]}"
assert_has "_container_check_agents" "${args[@]}"
assert_has "grok_build" "${args[@]}"
assert_not_has "$GROK_HOST_HOME/.grok:$GROK_HOST_HOME/.grok" "${args[@]}"
assert_not_has "$GROK_HOST_HOME/.grok:/opt/aka-agent-state/.grok:ro" "${args[@]}"
assert_not_has "$GROK_HOST_HOME/.cursor:/opt/aka-agent-state/.cursor:ro" "${args[@]}"

# Without worker isolation the CLI's home is used in place.
mapfile -t args < <(run_check_args "$GROK_HOST_HOME" "$GROK_CONFIG")
assert_has "$GROK_HOST_HOME/.grok:$GROK_HOST_HOME/.grok" "${args[@]}"
assert_has "grok_build" "${args[@]}"

# The runner reads the template as the agent registry does: `Grok-Build` selects the same agent
# there, so it gets the same mounts here. `grok` alone names no agent in either place.
printf 'agent:\n  template: "Grok-Build"\n' > "$GROK_CONFIG"
mapfile -t args < <(run_check_args "$GROK_HOST_HOME" "$GROK_CONFIG")
assert_has "$GROK_HOST_HOME/.grok:$GROK_HOST_HOME/.grok" "${args[@]}"
assert_has "grok_build" "${args[@]}"
printf 'agent:\n  template: grok\n' > "$GROK_CONFIG"
if grok_alias="$(HOME="$GROK_HOST_HOME" AKA_GPU_ARCH=gfx950 bash "$RUNNER" check-agents --config_name "$GROK_CONFIG" 2>&1)"; then
    fail "check-agents accepted the template grok, which the agent registry refuses"
fi
[[ "$grok_alias" == *"only supports"*"got 'grok'"* ]] || fail "check-agents refused the template grok with: $grok_alias"

# --resume-latest looks for a run where main.py wrote it: in the directory named after the agent's
# registry name, whatever spelling or alias the run config uses.
WORKSPACE_NAME_CONFIG="$TEST_HOME/workspace-name-config.yaml"
while read -r spelling registry_name; do
    printf 'workspace_directory_prefix: ws\ntarget_gpu_model: MI355X\nagent:\n  template: %s\n' "$spelling" \
        > "$WORKSPACE_NAME_CONFIG"
    workspace_name="$(bash "$RUNNER" _resolve_workspace_dir "$WORKSPACE_NAME_CONFIG")" \
        || fail "the workspace directory of template $spelling was not resolved"
    [[ "$workspace_name" == "$ROOT/ws_MI355X_$registry_name" ]] \
        || fail "template $spelling: runs are looked up in $workspace_name, main.py writes ws_MI355X_$registry_name"
done <<'WORKSPACE_NAMES'
claude_code claude_code
Claude-Code claude_code
grok-build grok_build
geak geak
geak_v4 geak
geak-v4 geak
forge forge
forge_operator2flydsl forge
forge-operator2flydsl forge
WORKSPACE_NAMES

# The native Codex installer uses a ~/.local/bin symlink into the standalone
# package tree and does not provide a Node.js prefix. Isolated Slurm workers
# mount the immutable package tree in place and copy auth/config state from the
# read-only agent-state mount into their temporary HOME.
NATIVE_CODEX_HOME="$TEST_HOME/native-codex-home"
NATIVE_CODEX_RELEASE="$NATIVE_CODEX_HOME/.codex/packages/standalone/releases/0.147.0/bin"
NATIVE_CODEX_CONFIG="$TEST_HOME/native-codex-config.yaml"
mkdir -p "$NATIVE_CODEX_HOME/.local/bin" "$NATIVE_CODEX_RELEASE" "$NATIVE_CODEX_HOME/.codex/sessions/2026" \
    "$NATIVE_CODEX_HOME/.codex/memories"
touch "$NATIVE_CODEX_RELEASE/codex" "$NATIVE_CODEX_HOME/.codex/auth.json" "$NATIVE_CODEX_HOME/.codex/config.toml" \
    "$NATIVE_CODEX_HOME/.codex/AGENTS.md" "$NATIVE_CODEX_HOME/.codex/history.jsonl" \
    "$NATIVE_CODEX_HOME/.codex/sessions/2026/rollout.jsonl" "$NATIVE_CODEX_HOME/.codex/memories/notes.md"
chmod +x "$NATIVE_CODEX_RELEASE/codex"
ln -s "$NATIVE_CODEX_RELEASE/codex" "$NATIVE_CODEX_HOME/.local/bin/codex"
printf 'agent:\n  template: codex\n' > "$NATIVE_CODEX_CONFIG"

mapfile -t args < <(run_check_args \
    "$NATIVE_CODEX_HOME" \
    "$NATIVE_CODEX_CONFIG" \
    PATH="$NATIVE_CODEX_HOME/.local/bin:$PATH" \
    AGENT_HOME_ISOLATION=1 \
    AKA_CONTAINER_HOME=/tmp/native-codex-home)
assert_has "$NATIVE_CODEX_HOME/.local/bin:$NATIVE_CODEX_HOME/.local/bin:ro" "${args[@]}"
assert_has "$NATIVE_CODEX_HOME/.codex/packages/standalone:$NATIVE_CODEX_HOME/.codex/packages/standalone:ro" "${args[@]}"
# Of the Codex state directory the container gets the login and configuration files, one
# read-only mount each: not the directory, with its sessions, prompt history, memories and
# instruction file.
for name in auth.json config.toml; do
    assert_has "$NATIVE_CODEX_HOME/.codex/$name:/opt/aka-agent-state/.codex/$name:ro" "${args[@]}"
done
assert_no_match "$NATIVE_CODEX_HOME/.codex:*" "${args[@]}"
for name in AGENTS.md history.jsonl sessions memories; do
    assert_no_match "*$NATIVE_CODEX_HOME/.codex/$name*" "${args[@]}"
done
assert_has "AGENT_KERNEL_ARENA_ISOLATED_HOME=1" "${args[@]}"
assert_not_has "/opt/node" "${args[@]}"

NATIVE_CODEX_STATE="$TEST_HOME/native-codex-state"
NATIVE_CODEX_WORKER_HOME="$TEST_HOME/native-codex-worker-home"
# The copy into a private HOME takes the login files by name as well: a state root that holds
# more (here every CLI's records of earlier use) gives a HOME the login files and nothing else.
# Inside a container the runner's own mount root arrives as AGENT_STATE_MOUNT_ROOT.
mkdir -p "$NATIVE_CODEX_STATE/.codex/packages/standalone" "$NATIVE_CODEX_STATE/.codex/sessions" \
    "$NATIVE_CODEX_STATE/.claude/projects/-work-private" "$NATIVE_CODEX_STATE/.cursor/chats" \
    "$NATIVE_CODEX_STATE/.config/cursor" "$NATIVE_CODEX_STATE/.grok/sessions"
touch "$NATIVE_CODEX_STATE/.codex/auth.json" "$NATIVE_CODEX_STATE/.codex/packages/standalone/large-runtime" \
    "$NATIVE_CODEX_STATE/.codex/config.toml" "$NATIVE_CODEX_STATE/.codex/history.jsonl" \
    "$NATIVE_CODEX_STATE/.codex/AGENTS.md" "$NATIVE_CODEX_STATE/.codex/sessions/rollout.jsonl" \
    "$NATIVE_CODEX_STATE/.claude/.credentials.json" "$NATIVE_CODEX_STATE/.claude/settings.json" \
    "$NATIVE_CODEX_STATE/.claude/CLAUDE.md" "$NATIVE_CODEX_STATE/.claude/history.jsonl" \
    "$NATIVE_CODEX_STATE/.claude/projects/-work-private/session.jsonl" "$NATIVE_CODEX_STATE/.claude.json" \
    "$NATIVE_CODEX_STATE/.cursor/cli-config.json" "$NATIVE_CODEX_STATE/.cursor/prompt_history.json" \
    "$NATIVE_CODEX_STATE/.cursor/chats/chat.json" "$NATIVE_CODEX_STATE/.config/cursor/auth.json" \
    "$NATIVE_CODEX_STATE/.grok/auth.json" "$NATIVE_CODEX_STATE/.grok/config.toml" \
    "$NATIVE_CODEX_STATE/.grok/sessions/session.json"
HOME="$NATIVE_CODEX_WORKER_HOME" \
    AGENT_STATE_MOUNT_ROOT="$NATIVE_CODEX_STATE" \
    bash "$RUNNER" _container_prepare_worker_home
worker_files="$(cd "$NATIVE_CODEX_WORKER_HOME" && find . -type f | LC_ALL=C sort | tr '\n' ' ')"
expected_files="./.claude.json ./.claude/.credentials.json ./.claude/settings.json ./.codex/auth.json ./.codex/config.toml ./.config/cursor/auth.json ./.cursor/cli-config.json ./.grok/auth.json ./.grok/config.toml "
[[ "$worker_files" == "$expected_files" ]] \
    || fail "a private HOME received more or less than the login files: $worker_files"
[[ -z "$(find "$NATIVE_CODEX_WORKER_HOME" -mindepth 2 -type d ! -path "$NATIVE_CODEX_WORKER_HOME/.config/cursor")" ]] \
    || fail "a private HOME received a state directory of a CLI"
[[ -f "$NATIVE_CODEX_STATE/.codex/sessions/rollout.jsonl" && -f "$NATIVE_CODEX_STATE/.claude/history.jsonl" ]] \
    || fail "the copy into a private HOME changed its source"

# A small auth/config seed avoids copying host sessions and worktrees. Native
# packages must still come from the real host installation, not the seed.
CODEX_PRIVATE_AUTH_DIR="$TEST_HOME/private codex auth"
mkdir -p "$CODEX_PRIVATE_AUTH_DIR"
touch "$CODEX_PRIVATE_AUTH_DIR/auth.json" "$CODEX_PRIVATE_AUTH_DIR/config.toml"
for isolation in 0 1; do
    mapfile -t args < <(run_check_args \
        "$NATIVE_CODEX_HOME" "$NATIVE_CODEX_CONFIG" \
        PATH="$NATIVE_CODEX_HOME/.local/bin:$PATH" \
        AGENT_HOME_ISOLATION="$isolation" AKA_CODEX_AUTH_DIR="$CODEX_PRIVATE_AUTH_DIR")
    assert_has "$NATIVE_CODEX_HOME/.local/bin:$NATIVE_CODEX_HOME/.local/bin:ro" "${args[@]}"
    assert_has "$NATIVE_CODEX_HOME/.codex/packages/standalone:$NATIVE_CODEX_HOME/.codex/packages/standalone:ro" "${args[@]}"
    assert_not_has "$NATIVE_CODEX_HOME/.codex:/opt/aka-agent-state/.codex:ro" "${args[@]}"
    assert_not_has "$NATIVE_CODEX_HOME/.codex:$NATIVE_CODEX_HOME/.codex" "${args[@]}"
    assert_has "_container_check_agents" "${args[@]}"
    assert_has "codex" "${args[@]}"
    if [[ "$isolation" == "1" ]]; then
        for name in auth.json config.toml; do
            assert_has "$CODEX_PRIVATE_AUTH_DIR/$name:/opt/aka-agent-state/.codex/$name:ro" "${args[@]}"
            assert_not_has "$NATIVE_CODEX_HOME/.codex/$name:/opt/aka-agent-state/.codex/$name:ro" "${args[@]}"
        done
        assert_not_has "$CODEX_PRIVATE_AUTH_DIR:/opt/aka-agent-state/.codex:ro" "${args[@]}"
        assert_has "AGENT_KERNEL_ARENA_ISOLATED_HOME=1" "${args[@]}"
    else
        assert_has "$CODEX_PRIVATE_AUTH_DIR:$NATIVE_CODEX_HOME/.codex" "${args[@]}"
    fi
done
# A Codex directory without a login file stops an isolated check before a container starts.
CODEX_EMPTY_AUTH_DIR="$TEST_HOME/empty-codex-auth"
mkdir -p "$CODEX_EMPTY_AUTH_DIR/sessions"
touch "$CODEX_EMPTY_AUTH_DIR/history.jsonl"
if codex_error="$(env HOME="$NATIVE_CODEX_HOME" AKA_GPU_ARCH=gfx950 PATH="$NATIVE_CODEX_HOME/.local/bin:$PATH" \
    AKA_CODEX_AUTH_DIR="$CODEX_EMPTY_AUTH_DIR" \
    bash "$RUNNER" check-agents --config_name "$NATIVE_CODEX_CONFIG" 2>&1)"; then
    fail "an isolated Codex check started without a login file"
fi
[[ "$codex_error" == *"Codex login not found: none of auth.json, config.toml in $CODEX_EMPTY_AUTH_DIR"* ]] \
    || fail "a missing Codex login file is reported as: $codex_error"
[[ "$codex_error" != *"/opt/aka-agent-state"* ]] || fail "a container was started without a Codex login file"

CODEX_PRIVATE_STATE="$TEST_HOME/private-codex-state"
CODEX_PRIVATE_WORKER_HOME="$TEST_HOME/private-codex-worker-home"
mkdir -p "$CODEX_PRIVATE_STATE"
ln -s "$CODEX_PRIVATE_AUTH_DIR" "$CODEX_PRIVATE_STATE/.codex"
HOME="$CODEX_PRIVATE_WORKER_HOME" \
    AKA_AGENT_STATE_MOUNT_ROOT="$CODEX_PRIVATE_STATE" \
    bash "$RUNNER" _container_prepare_worker_home
for name in auth.json config.toml; do
    [[ -f "$CODEX_PRIVATE_WORKER_HOME/.codex/$name" ]] \
        || fail "private Codex $name was not copied into worker HOME"
done
[[ ! -e "$CODEX_PRIVATE_WORKER_HOME/.codex/sessions" ]] \
    || fail "private Codex worker unexpectedly copied host sessions"
[[ ! -e "$CODEX_PRIVATE_WORKER_HOME/.codex/packages" ]] \
    || fail "private Codex worker unexpectedly copied native packages"
printf 'worker-only\n' > "$CODEX_PRIVATE_WORKER_HOME/.codex/config.toml"
[[ ! -s "$CODEX_PRIVATE_AUTH_DIR/config.toml" ]] \
    || fail "isolated Codex configuration wrote back into the auth seed"

# quality_loop provisions only isolated Codex state, never GitHub CLI state, and
# mounts the main checkout read-only while over-mounting only this run's state rw.
QUALITY_HOME="$TEST_HOME/quality-home"
QUALITY_PREFIX="$TEST_HOME/quality-node"
QUALITY_BIN="$TEST_HOME/quality-bin"
QUALITY_CONFIG="$TEST_HOME/quality-loop.yaml"
QUALITY_DOCKER_EVENTS="$TEST_HOME/quality-docker-events"
mkdir -p "$QUALITY_HOME/.codex/sessions" "$QUALITY_HOME/.config/gh" "$QUALITY_PREFIX/bin" "$QUALITY_BIN"
touch "$QUALITY_PREFIX/bin/node" "$QUALITY_PREFIX/bin/codex" "$QUALITY_HOME/.codex/auth.json"
printf '#!/usr/bin/env bash\nexit 0\n' > "$QUALITY_BIN/gh"
chmod +x "$QUALITY_BIN/gh"
printf '#!/usr/bin/env bash\ncase "$*" in *"agents.quality_loop.host start"*) echo "%s";; *"agents.quality_loop.host paths"*) printf "%%s\\n%%s\\n" "%s" "%s";; *"agents.quality_loop.host finalize"*) [[ -z "${FAKE_DOCKER_EVENTS:-}" ]] || printf "host-finalize\\n" >> "$FAKE_DOCKER_EVENTS"; echo test-pr;; *) exec "$REAL_PYTHON3" "$@";; esac\n' \
    "$QUALITY_TEST_RUN_ID" "$QUALITY_ARTIFACT_REL" "$QUALITY_WORKTREE_REL" \
    > "$QUALITY_BIN/python3"
chmod +x "$QUALITY_BIN/python3"
printf 'tasks:\n  - triton/normalization/rms_norm/bf16_h8192\ntarget_gpu_model: MI355X\nquality_loop: {}\nevaluation_tools:\n  enabled:\n    - gpu_asan\n  policy: advisory\n' > "$QUALITY_CONFIG"
mkdir -p "$ROOT/$QUALITY_ARTIFACT_REL" "$ROOT/$QUALITY_WORKTREE_REL"

mapfile -t args < <(
    env \
        HOME="$QUALITY_HOME" \
        PATH="$QUALITY_BIN:$PATH" \
        AKA_NODE_PREFIX="$QUALITY_PREFIX" \
        FAKE_DOCKER_EVENTS="$QUALITY_DOCKER_EVENTS" \
        bash "$RUNNER" quality-loop --config "$QUALITY_CONFIG" 2>/dev/null
)
assert_has "$QUALITY_PREFIX:/opt/node:ro" "${args[@]}"
assert_has "$QUALITY_HOME/.codex/auth.json:/opt/aka-agent-state/.codex/auth.json:ro" "${args[@]}"
assert_no_match "$QUALITY_HOME/.codex:*" "${args[@]}"
assert_has "$ROOT:/workspace:ro" "${args[@]}"
assert_has "$ROOT/$QUALITY_ARTIFACT_REL:/workspace/$QUALITY_ARTIFACT_REL" "${args[@]}"
assert_has "$ROOT/$QUALITY_WORKTREE_REL:/workspace/$QUALITY_WORKTREE_REL" "${args[@]}"
assert_not_has "$QUALITY_BIN/gh:$QUALITY_BIN/gh:ro" "${args[@]}"
assert_not_has "$QUALITY_HOME/.config/gh:$QUALITY_HOME/.config/gh:ro" "${args[@]}"
assert_has "python3" "${args[@]}"
assert_has "agents.quality_loop" "${args[@]}"
assert_has "--resume" "${args[@]}"
assert_has "$QUALITY_TEST_RUN_ID" "${args[@]}"
assert_has "--defer-github" "${args[@]}"
assert_has "--skip-preflight" "${args[@]}"
assert_has "$ROOT/.eval-tool-artifacts:/workspace/.eval-tool-artifacts:ro" "${args[@]}"
assert_has "$QUALITY_EVAL_ARTIFACT_DIR:/workspace/.eval-tool-artifacts/quality-loop-$QUALITY_TEST_RUN_ID" "${args[@]}"
assert_has "AKA_EVAL_TOOL_SOCKET_DIR=/run/aka-eval-tools" "${args[@]}"
assert_has "AKA_EVAL_TOOLS_SELECTED=gpu_asan" "${args[@]}"
assert_has "AKA_EVAL_TOOL_RUNTIME_REF_GPU_ASAN=sha256:pinned-image-id" "${args[@]}"
quality_socket_mount=""
for value in "${args[@]}"; do
    if [[ "$value" == *":/run/aka-eval-tools:ro" ]]; then
        quality_socket_mount="$value"
        break
    fi
done
[[ -n "$quality_socket_mount" ]] \
    || fail "quality_loop container did not receive the read-only evaluation-tool socket mount"
mapfile -t quality_events < "$QUALITY_DOCKER_EVENTS"
[[ "${quality_events[0]}" == sidecar-start:*gpu-asan* ]] \
    || fail "quality_loop did not start its configured evaluation-tool sidecar"
[[ "${quality_events[1]}" == "quality-loop-container" ]] \
    || fail "quality_loop container ran before its evaluation-tool sidecar"
[[ "${quality_events[2]}" == sidecar-stop:*gpu-asan* ]] \
    || fail "quality_loop did not stop its evaluation-tool sidecar"
[[ "${quality_events[3]}" == "host-finalize" ]] \
    || fail "quality_loop finalized before stopping its evaluation-tool sidecar"

# A failed quality-loop container still triggers sidecar cleanup and does not
# finalize/publish the incomplete run.
rm -f -- "$QUALITY_DOCKER_EVENTS"
rm -rf -- "$ROOT/$QUALITY_ARTIFACT_REL" "$ROOT/$QUALITY_WORKTREE_REL" "$QUALITY_EVAL_ARTIFACT_DIR"
mkdir -p "$ROOT/$QUALITY_ARTIFACT_REL" "$ROOT/$QUALITY_WORKTREE_REL"
if env \
    HOME="$QUALITY_HOME" \
    PATH="$QUALITY_BIN:$PATH" \
    AKA_NODE_PREFIX="$QUALITY_PREFIX" \
    FAKE_DOCKER_EVENTS="$QUALITY_DOCKER_EVENTS" \
    FAKE_SCORING_DOCKER_FAILURE=1 \
    bash "$RUNNER" quality-loop --config "$QUALITY_CONFIG" >/dev/null 2>&1; then
    fail "quality_loop unexpectedly succeeded after its container failed"
fi
mapfile -t quality_failure_events < "$QUALITY_DOCKER_EVENTS"
[[ "${quality_failure_events[0]}" == sidecar-start:*gpu-asan* ]] \
    || fail "failed quality_loop did not start its configured evaluation-tool sidecar"
[[ "${quality_failure_events[1]}" == "quality-loop-container" ]] \
    || fail "failed quality_loop did not enter its scoring container"
[[ "${quality_failure_events[2]}" == sidecar-stop:*gpu-asan* ]] \
    || fail "failed quality_loop leaked its evaluation-tool sidecar"
[[ "${#quality_failure_events[@]}" -eq 3 ]] \
    || fail "failed quality_loop unexpectedly finalized/published its run"
rm -rf -- "$ROOT/$QUALITY_ARTIFACT_REL" "$ROOT/$QUALITY_WORKTREE_REL" "$QUALITY_EVAL_ARTIFACT_DIR"

# A Codex-only config likewise receives neither Claude credentials nor GEAK's
# dependency path/mount, even when both are configured on the host.
CODEX_HOME="$TEST_HOME/codex-home"
CODEX_PREFIX="$TEST_HOME/codex-node"
CODEX_CONFIG="$TEST_HOME/codex-config.yaml"
mkdir -p "$CODEX_HOME/.codex" "$CODEX_PREFIX/bin"
touch "$CODEX_PREFIX/bin/node" "$CODEX_PREFIX/bin/codex"
printf 'agent:\n  template: codex\n' > "$CODEX_CONFIG"

mapfile -t args < <(run_check_args \
    "$CODEX_HOME" \
    "$CODEX_CONFIG" \
    AKA_NODE_PREFIX="$CODEX_PREFIX" \
    DEEPSEEK_API_KEY=codex-must-not-receive-deepseek \
    DEEPSEEK_BASE_URL=https://example.invalid \
    QWEN_API_KEY=codex-must-not-receive-qwen \
    QWEN_BASE_URL=https://example.invalid/v1 \
    ANTHROPIC_API_KEY=codex-must-not-receive-this \
    GEAK_V4_WORKFLOW_DIR="$UNRELATED_GEAK_WORKFLOW_DIR")
assert_has "$CODEX_PREFIX:/opt/node:ro" "${args[@]}"
assert_has "$CODEX_HOME/.codex:$CODEX_HOME/.codex" "${args[@]}"
assert_has "codex" "${args[@]}"
assert_not_has "DEEPSEEK_API_KEY" "${args[@]}"
assert_not_has "DEEPSEEK_BASE_URL" "${args[@]}"
assert_not_has "$CODEX_PREFIX:/opt/dsh-node:ro" "${args[@]}"
assert_not_has "QWEN_API_KEY" "${args[@]}"
assert_not_has "QWEN_BASE_URL" "${args[@]}"
assert_not_has "$CODEX_PREFIX:/opt/qwen-node:ro" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY" "${args[@]}"
assert_not_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
assert_not_has "$UNRELATED_GEAK_WORKFLOW_DIR:$UNRELATED_GEAK_WORKFLOW_DIR:ro" "${args[@]}"
assert_not_has "GEAK_V4_WORKFLOW_DIR=$UNRELATED_GEAK_WORKFLOW_DIR" "${args[@]}"

# npm installations use the same override without changing the CLI mount.
for isolation in 0 1; do
    mapfile -t args < <(run_check_args \
        "$CODEX_HOME" "$CODEX_CONFIG" AKA_NODE_PREFIX="$CODEX_PREFIX" \
        AGENT_HOME_ISOLATION="$isolation" AKA_CODEX_AUTH_DIR="$CODEX_PRIVATE_AUTH_DIR")
    assert_has "$CODEX_PREFIX:/opt/node:ro" "${args[@]}"
    assert_not_has "$CODEX_HOME/.codex:$CODEX_HOME/.codex" "${args[@]}"
    assert_not_has "$CODEX_HOME/.codex:/opt/aka-agent-state/.codex:ro" "${args[@]}"
    if [[ "$isolation" == "1" ]]; then
        assert_has "$CODEX_PRIVATE_AUTH_DIR/auth.json:/opt/aka-agent-state/.codex/auth.json:ro" "${args[@]}"
        assert_not_has "$CODEX_PRIVATE_AUTH_DIR:/opt/aka-agent-state/.codex:ro" "${args[@]}"
    else
        assert_has "$CODEX_PRIVATE_AUTH_DIR:$CODEX_HOME/.codex" "${args[@]}"
    fi
done
for invalid_auth in "$TEST_HOME/missing-codex-auth" "$CODEX_PRIVATE_AUTH_DIR/auth.json"; do
    if run_check_args "$CODEX_HOME" "$CODEX_CONFIG" AKA_NODE_PREFIX="$CODEX_PREFIX" \
        AKA_CODEX_AUTH_DIR="$invalid_auth" >"$TEST_HOME/invalid-codex-auth-output"; then
        fail "invalid Codex auth directory was accepted"
    fi
    [[ ! -s "$TEST_HOME/invalid-codex-auth-output" ]] \
        || fail "invalid Codex auth directory reached Docker execution"
done

# DeepSeek is opt-in and mounts only its npm installation. The key is forwarded
# by name, and host profiles/auth/history cannot leak into a fresh Arena session.
DSH_TEST_HOME="$TEST_HOME/dsh-home"
DSH_PREFIX="$TEST_HOME/dsh-node"
DSH_CONFIG="$TEST_HOME/dsh-config.yaml"
mkdir -p "$DSH_TEST_HOME/.dsh" "$DSH_PREFIX/bin"
touch "$DSH_PREFIX/bin/node" "$DSH_PREFIX/bin/dsh"
printf 'agent:\n  template: deepseek_harness\n' > "$DSH_CONFIG"
mapfile -t args < <(run_check_args \
    "$DSH_TEST_HOME" "$DSH_CONFIG" \
    AKA_NODE_PREFIX="$DSH_PREFIX" \
    DEEPSEEK_API_KEY=dsh-test-secret \
    DEEPSEEK_BASE_URL=https://example.invalid \
    ANTHROPIC_API_KEY=unrelated-secret)
assert_has "$DSH_PREFIX:/opt/dsh-node:ro" "${args[@]}"
assert_has "PATH=/opt/dsh-node/bin:/opt/claude-node/bin:/opt/node/bin:$DSH_TEST_HOME/.local/bin:/opt/venv/bin:/usr/local/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin" "${args[@]}"
assert_has "deepseek_harness" "${args[@]}"
assert_has "DEEPSEEK_API_KEY" "${args[@]}"
assert_has "DEEPSEEK_BASE_URL" "${args[@]}"
assert_not_has "DEEPSEEK_API_KEY=dsh-test-secret" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY" "${args[@]}"
assert_not_has "$DSH_TEST_HOME/.dsh:$DSH_TEST_HOME/.dsh" "${args[@]}"
assert_not_has "codex" "${args[@]}"
assert_not_has "claude_code" "${args[@]}"
assert_not_has "cursor" "${args[@]}"
if run_check_args "$DSH_TEST_HOME" "$DSH_CONFIG" \
    AKA_NODE_PREFIX="$TEST_HOME/missing-dsh" >/dev/null; then
    fail "DeepSeek check accepted a missing CLI installation"
fi

# Qwen Code is opt-in in the same way: only its npm installation is mounted, the
# endpoint and its key are forwarded by name, and the host's ~/.qwen stays out.
QWEN_TEST_HOME="$TEST_HOME/qwen-home"
QWEN_PREFIX="$TEST_HOME/qwen-node"
QWEN_CONFIG="$TEST_HOME/qwen-config.yaml"
mkdir -p "$QWEN_TEST_HOME/.qwen" "$QWEN_PREFIX/bin"
touch "$QWEN_PREFIX/bin/node" "$QWEN_PREFIX/bin/qwen"
printf 'agent:\n  template: qwen_code\n' > "$QWEN_CONFIG"
mapfile -t args < <(run_check_args \
    "$QWEN_TEST_HOME" "$QWEN_CONFIG" \
    AKA_NODE_PREFIX="$QWEN_PREFIX" \
    QWEN_API_KEY=qwen-test-secret \
    QWEN_BASE_URL=https://example.invalid/v1 \
    DEEPSEEK_API_KEY=unrelated-secret \
    ANTHROPIC_API_KEY=unrelated-secret)
assert_has "$QWEN_PREFIX:/opt/qwen-node:ro" "${args[@]}"
assert_has "PATH=/opt/qwen-node/bin:/opt/claude-node/bin:/opt/node/bin:$QWEN_TEST_HOME/.local/bin:/opt/venv/bin:/usr/local/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin" "${args[@]}"
assert_has "qwen_code" "${args[@]}"
assert_has "QWEN_API_KEY" "${args[@]}"
assert_has "QWEN_BASE_URL" "${args[@]}"
assert_not_has "QWEN_API_KEY=qwen-test-secret" "${args[@]}"
assert_not_has "QWEN_BASE_URL=https://example.invalid/v1" "${args[@]}"
assert_not_has "DEEPSEEK_API_KEY" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY" "${args[@]}"
assert_not_has "$QWEN_TEST_HOME/.qwen:$QWEN_TEST_HOME/.qwen" "${args[@]}"
assert_not_has "$QWEN_PREFIX:/opt/dsh-node:ro" "${args[@]}"
assert_not_has "codex" "${args[@]}"
assert_not_has "claude_code" "${args[@]}"
assert_not_has "cursor" "${args[@]}"
# A self-served endpoint needs no key: a run without one is still provisioned.
mapfile -t args < <(run_check_args \
    "$QWEN_TEST_HOME" "$QWEN_CONFIG" AKA_NODE_PREFIX="$QWEN_PREFIX" QWEN_API_KEY= QWEN_BASE_URL=)
assert_has "$QWEN_PREFIX:/opt/qwen-node:ro" "${args[@]}"
assert_not_has "QWEN_API_KEY" "${args[@]}"
assert_not_has "QWEN_BASE_URL" "${args[@]}"
if run_check_args "$QWEN_TEST_HOME" "$QWEN_CONFIG" \
    AKA_NODE_PREFIX="$TEST_HOME/missing-qwen" >/dev/null; then
    fail "Qwen Code check accepted a missing CLI installation"
fi

# qa_auditor may override its default review backend in the run config. Provision
# that selected CLI rather than the backend from agent_config.yaml.
AUDITOR_CODEX_CONFIG="$TEST_HOME/auditor-codex-config.yaml"
printf 'agent:\n  template: qa_auditor\n  backend: codex\ntasks:\n  - backend: ignored\n' > "$AUDITOR_CODEX_CONFIG"
mapfile -t args < <(run_check_args \
    "$CODEX_HOME" \
    "$AUDITOR_CODEX_CONFIG" \
    AKA_NODE_PREFIX="$CODEX_PREFIX")
assert_has "codex" "${args[@]}"
assert_not_has "claude_code" "${args[@]}"

# The eval_only agent installs given files and runs no agent CLI, so the
# config selects none and the check needs no container.
EVAL_ONLY_CONFIG="$TEST_HOME/eval-only-config.yaml"
printf 'agent:\n  template: eval_only\n  source_dir: solutions/example\n' > "$EVAL_ONLY_CONFIG"
eval_only_output="$(run_check_args "$CODEX_HOME" "$EVAL_ONLY_CONFIG" AKA_NODE_PREFIX="$CODEX_PREFIX")" \
    || fail "check-agents failed for the eval_only agent"
[[ "$eval_only_output" == "agent.template eval_only needs no agent CLI; nothing to check" ]] \
    || fail "unexpected eval_only check-agents output: $eval_only_output"

# A natively installed Claude CLI is a launcher in ~/.local/bin that resolves
# into ~/.local/share/claude/versions. Both sides of that symlink must be
# mounted at the same absolute paths inside the container.
NATIVE_CLAUDE_HOME="$TEST_HOME/native-claude-home"
NATIVE_CLAUDE_CONFIG="$TEST_HOME/native-claude-config.yaml"
mkdir -p \
    "$NATIVE_CLAUDE_HOME/.local/bin" \
    "$NATIVE_CLAUDE_HOME/.local/share/claude/versions" \
    "$NATIVE_CLAUDE_HOME/.claude"
touch \
    "$NATIVE_CLAUDE_HOME/.local/share/claude/versions/2.1.0" \
    "$NATIVE_CLAUDE_HOME/.claude.json"
ln -s ../share/claude/versions/2.1.0 "$NATIVE_CLAUDE_HOME/.local/bin/claude"
printf 'agent:\n  template: claude_code\n' > "$NATIVE_CLAUDE_CONFIG"

mapfile -t args < <(run_check_args \
    "$NATIVE_CLAUDE_HOME" \
    "$NATIVE_CLAUDE_CONFIG" \
    ANTHROPIC_AUTH_TOKEN=claude-must-not-receive-this \
    GEAK_V4_WORKFLOW_DIR="$UNRELATED_GEAK_WORKFLOW_DIR")
assert_has "$NATIVE_CLAUDE_HOME/.local/bin:$NATIVE_CLAUDE_HOME/.local/bin:ro" "${args[@]}"
assert_has "$NATIVE_CLAUDE_HOME/.local/share/claude:$NATIVE_CLAUDE_HOME/.local/share/claude:ro" "${args[@]}"
assert_has "$NATIVE_CLAUDE_HOME/.claude:$NATIVE_CLAUDE_HOME/.claude" "${args[@]}"
assert_has "$NATIVE_CLAUDE_HOME/.claude.json:$NATIVE_CLAUDE_HOME/.claude.json" "${args[@]}"
assert_has "claude_code" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
assert_not_has "$UNRELATED_GEAK_WORKFLOW_DIR:$UNRELATED_GEAK_WORKFLOW_DIR:ro" "${args[@]}"
assert_not_has "GEAK_V4_WORKFLOW_DIR=$UNRELATED_GEAK_WORKFLOW_DIR" "${args[@]}"

# An explicit private credential seed replaces only Claude's auth directory;
# worker isolation mounts its login files read-only and never writes back credentials.
CLAUDE_PRIVATE_AUTH_DIR="$TEST_HOME/private-claude-auth"
mkdir -p "$CLAUDE_PRIVATE_AUTH_DIR"
touch "$CLAUDE_PRIVATE_AUTH_DIR/.credentials.json" "$NATIVE_CLAUDE_HOME/.claude/.credentials.json"
printf '{"hasCompletedOnboarding": true}\n' > "$NATIVE_CLAUDE_HOME/.claude.json"
mapfile -t args < <(run_check_args \
    "$NATIVE_CLAUDE_HOME" "$NATIVE_CLAUDE_CONFIG" \
    AGENT_HOME_ISOLATION=1 AKA_CLAUDE_AUTH_DIR="$CLAUDE_PRIVATE_AUTH_DIR")
assert_has "$CLAUDE_PRIVATE_AUTH_DIR/.credentials.json:/opt/aka-agent-state/.claude/.credentials.json:ro" "${args[@]}"
assert_not_has "$CLAUDE_PRIVATE_AUTH_DIR:/opt/aka-agent-state/.claude:ro" "${args[@]}"
assert_no_match "$NATIVE_CLAUDE_HOME/.claude:*" "${args[@]}"
assert_no_match "$NATIVE_CLAUDE_HOME/.claude/*" "${args[@]}"
assert_has_match "*/aka-agent-state.*/.claude.json:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"
assert_not_has "$NATIVE_CLAUDE_HOME/.claude.json:/opt/aka-agent-state/.claude.json:ro" "${args[@]}"

# Official setup-token authentication is forwarded by name, never by value.
# It does not require browser-login state, including the .claude.json file.
CLAUDE_TOKEN_HOME="$TEST_HOME/claude-token-home"
mkdir -p "$CLAUDE_TOKEN_HOME/.local/bin" "$CLAUDE_TOKEN_HOME/.local/share/claude/versions"
touch "$CLAUDE_TOKEN_HOME/.local/share/claude/versions/2.1.0"
ln -s ../share/claude/versions/2.1.0 "$CLAUDE_TOKEN_HOME/.local/bin/claude"
mapfile -t args < <(run_check_args \
    "$CLAUDE_TOKEN_HOME" "$NATIVE_CLAUDE_CONFIG" \
    AGENT_HOME_ISOLATION=1 CLAUDE_CODE_OAUTH_TOKEN=fixture-token-not-a-secret)
assert_has "CLAUDE_CODE_OAUTH_TOKEN" "${args[@]}"
assert_has "claude_code" "${args[@]}"
assert_not_has "CLAUDE_CODE_OAUTH_TOKEN=fixture-token-not-a-secret" "${args[@]}"
assert_not_has "$CLAUDE_TOKEN_HOME/.claude:/opt/aka-agent-state/.claude:ro" "${args[@]}"
mapfile -t args < <(run_check_args \
    "$NATIVE_CODEX_HOME" "$CODEX_CONFIG" \
    CLAUDE_CODE_OAUTH_TOKEN=fixture-token-not-a-secret)
assert_not_has "CLAUDE_CODE_OAUTH_TOKEN" "${args[@]}"

# Every explicit MI300-series model resolves to the shared gfx942 runtime.
for gpu_model in MI300X MI325X MI300A; do
    model_config="$TEST_HOME/${gpu_model,,}-config.yaml"
    printf 'agent:\n  template: claude_code\ntarget_gpu_model: %s\n' "$gpu_model" > "$model_config"
    mapfile -t args < <(
        env \
            HOME="$NATIVE_CLAUDE_HOME" \
            bash "$RUNNER" preflight --config_name "$model_config" 2>/dev/null
    )
    assert_has "lmsysorg/sglang:v0.5.12-rocm720-mi30x" "${args[@]}"
    assert_has "AGENT_KERNEL_ARENA_GPU_ARCH=gfx942" "${args[@]}"
    assert_has "PYTORCH_ROCM_ARCH=gfx942" "${args[@]}"
done

# Omitting --config_name uses the one-task generic MI300-series Claude quickstart.
mapfile -t args < <(
    env \
        HOME="$NATIVE_CLAUDE_HOME" \
        AKA_GPU_ARCH=gfx942 \
        bash "$RUNNER" check-agents 2>/dev/null
)
assert_has "claude_code" "${args[@]}"
assert_not_has "cursor" "${args[@]}"

# An npm-installed Claude CLI is mounted from its Node prefix; the native
# ~/.local/share/claude layout is not required.
CLAUDE_HOME="$TEST_HOME/claude-home"
CLAUDE_PREFIX="$TEST_HOME/claude-node"
CLAUDE_CONFIG="$TEST_HOME/claude-config.yaml"
mkdir -p "$CLAUDE_HOME/.claude" "$CLAUDE_PREFIX/bin"
touch \
    "$CLAUDE_HOME/.claude.json" \
    "$CLAUDE_PREFIX/bin/node" \
    "$CLAUDE_PREFIX/bin/claude"
printf 'agent:\n  template: claude_code\n' > "$CLAUDE_CONFIG"

mapfile -t args < <(run_check_args \
    "$CLAUDE_HOME" \
    "$CLAUDE_CONFIG" \
    AKA_NODE_PREFIX="$CLAUDE_PREFIX")
assert_has "$CLAUDE_PREFIX:/opt/claude-node:ro" "${args[@]}"
assert_has "PATH=/opt/claude-node/bin:/opt/node/bin:$CLAUDE_HOME/.local/bin:/opt/venv/bin:/usr/local/bin:/opt/rocm/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin" "${args[@]}"
assert_has "$CLAUDE_HOME/.claude:$CLAUDE_HOME/.claude" "${args[@]}"
assert_has "$CLAUDE_HOME/.claude.json:$CLAUDE_HOME/.claude.json" "${args[@]}"
assert_has "_container_check_agents" "${args[@]}"
assert_has "claude_code" "${args[@]}"
assert_not_has "$CLAUDE_HOME/.local/share/claude:$CLAUDE_HOME/.local/share/claude:ro" "${args[@]}"
assert_not_has "$CLAUDE_HOME/.codex:$CLAUDE_HOME/.codex" "${args[@]}"

# First-use builds happen before any container, then reuse the image across
# preflight, workers, and subsequent invocations. These are daemon-free tests.
run_runtime_command() {
    local mode="$1"
    shift
    env HOME="$CLAUDE_HOME" AKA_NODE_PREFIX="$CLAUDE_PREFIX" \
        AKA_GPU_ARCH=gfx1201 GPU_IDS=0,1 AKA_EVAL_TOOLS= \
        FAKE_RUNTIME_DIR="$RUNTIME_DIR" "$@" \
        bash "$RUNNER" "$mode" \
        --config_name "${RUNTIME_TEST_CONFIG:-example_configs/quickstart_claude_rdna4.yaml}" \
        > "$RUNTIME_DIR/stdout" 2> "$RUNTIME_DIR/stderr"
}

# Simulate a Docker-only host with no usable PyYAML interpreter. Docker itself
# remains mocked; only the metadata parser is run by the test interpreter.
NO_YAML_BIN="$TEST_HOME/no-host-yaml-bin"
mkdir -p "$NO_YAML_BIN"
cat > "$NO_YAML_BIN/python3" <<'PYTHON'
#!/usr/bin/env bash
exec "$REAL_PYTHON3" -S "$@"
PYTHON
chmod +x "$NO_YAML_BIN/python3"
if "$NO_YAML_BIN/python3" -c 'import yaml' >/dev/null 2>&1; then
    fail "no-host-yaml fixture unexpectedly imports PyYAML"
fi
for runtime_mode in check-agents preflight run parallel-run; do
    RUNTIME_DIR="$TEST_HOME/no-host-yaml-$runtime_mode"
    mkdir -p "$RUNTIME_DIR"
    run_runtime_command "$runtime_mode" PATH="$NO_YAML_BIN:$PATH" AKA_SERVING_PYTHON=python3 \
        FAKE_METADATA_ARGS="$RUNTIME_DIR/metadata-args" || {
        cat "$RUNTIME_DIR/stderr" >&2
        fail "$runtime_mode requires undeclared host PyYAML"
    }
    # Agent-only checks also parse the optional image through the restricted
    # Docker fallback, without introducing a host PyYAML dependency.
    mapfile -t args < "$RUNTIME_DIR/metadata-args"
    assert_has --network=none "${args[@]}"
    assert_has --read-only "${args[@]}"
    assert_has PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin "${args[@]}"
    assert_has "$ROOT:/workspace:ro" "${args[@]}"
    assert_has python3 "${args[@]}"
    assert_not_has --privileged "${args[@]}"
    assert_not_has --device "${args[@]}"
    assert_not_has "$CLAUDE_HOME/.claude:$CLAUDE_HOME/.claude" "${args[@]}"
done
# A config image must survive the bootstrap parser on a Docker-only host.
RUNTIME_DIR="$TEST_HOME/no-host-yaml-config-image"
mkdir -p "$RUNTIME_DIR"
RUNTIME_TEST_CONFIG="$DEEPSEEK_CONFIG" run_runtime_command check-agents \
    PATH="$NO_YAML_BIN:$PATH" AKA_SERVING_PYTHON=python3 AKA_AGENTS=claude_code \
    FAKE_METADATA_ARGS="$RUNTIME_DIR/metadata-args" || {
        cat "$RUNTIME_DIR/stderr" >&2
        fail "config image parsing requires host PyYAML"
    }
mapfile -t args < "$RUNTIME_DIR/stdout"
assert_has "$DEEPSEEK_IMAGE" "${args[@]}"

if run_runtime_command run AKA_SERVING_PYTHON=/does-not-exist \
    FAKE_METADATA_ARGS="$RUNTIME_DIR/metadata-args" FAKE_METADATA_FAILURE=1; then
    fail "metadata parser failure launched an experiment"
fi
if env HOME="$CLAUDE_HOME" AKA_GPU_ARCH=gfx950 AKA_SERVING_PYTHON=/does-not-exist \
    FAKE_METADATA_ARGS="$RUNTIME_DIR/metadata-args" bash "$RUNNER" run \
    --config_name example_configs/e2e_qwen3_codex_mi355x.yaml \
    > "$RUNTIME_DIR/stdout" 2> "$RUNTIME_DIR/stderr"; then
    fail "serving executor ran without its declared host dependency"
fi
[[ "$(cat "$RUNTIME_DIR/stderr")" == *"AKA_SERVING_PYTHON"* ]] \
    || fail "serving host dependency error does not explain remediation"

for runtime_mode in shell smoke check-agents preflight run parallel-run; do
    RUNTIME_DIR="$TEST_HOME/runtime-$runtime_mode"
    mkdir -p "$RUNTIME_DIR"
    run_runtime_command "$runtime_mode" || {
        cat "$RUNTIME_DIR/stderr" >&2
        fail "$runtime_mode failed on first use"
    }
    mapfile -t events < "$RUNTIME_DIR/events"
    assert_before build run "${events[@]}"
    [[ "$(awk '$0 == "build" {n++} END {print n+0}' "$RUNTIME_DIR/events")" == 1 ]] \
        || fail "$runtime_mode built more than once"
    mapfile -t args < "$RUNTIME_DIR/build-args"
    assert_has "--pull=false" "${args[@]}"
    assert_has "$ROOT/docker/rdna4/Dockerfile" "${args[@]}"
    assert_has "$ROOT/docker/rdna4" "${args[@]}"
    assert_has "agent-kernel-arena:rdna4-rocm10-v1" "${args[@]}"
    assert_not_has "$ROOT" "${args[@]}"
    assert_not_has "$CLAUDE_HOME" "${args[@]}"
    if [[ "$runtime_mode" == parallel-run ]]; then
        [[ "$(awk '$0 == "run" {n++} END {print n+0}' "$RUNTIME_DIR/events")" == 5 ]] \
            || fail "parallel run did not launch preflight, init, two workers, and postprocess"
    fi
    : > "$RUNTIME_DIR/events"
    run_runtime_command "$runtime_mode" || fail "$runtime_mode failed with a cached image"
    mapfile -t events < "$RUNTIME_DIR/events"
    assert_has run "${events[@]}"
    assert_not_has build "${events[@]}"
    assert_not_has info "${events[@]}"
done

# A config image override also disables automatic RDNA4 builds, including an
# explicit selection of the usual default name. Do not build over pinned input.
RUNTIME_TEST_CONFIG="$TEST_HOME/rdna4-config-image.yaml"
cp example_configs/quickstart_claude_rdna4.yaml "$RUNTIME_TEST_CONFIG"
printf '\ndocker_image: agent-kernel-arena:rdna4-rocm10-v1\n' >> "$RUNTIME_TEST_CONFIG"
RUNTIME_DIR="$TEST_HOME/runtime-config-image"
mkdir -p "$RUNTIME_DIR"
run_runtime_command run || fail "RDNA4 config image override failed"
mapfile -t events < "$RUNTIME_DIR/events"
assert_has run "${events[@]}"
assert_not_has build "${events[@]}"
assert_not_has info "${events[@]}"
unset RUNTIME_TEST_CONFIG

# Build/daemon failures must propagate instead of launching a container.
for failure in FAKE_DOCKER_BUILD_STATUS=42 FAKE_DOCKER_INFO_STATUS=1; do
    RUNTIME_DIR="$TEST_HOME/runtime-failure-$failure"
    mkdir -p "$RUNTIME_DIR"
    if run_runtime_command run "$failure"; then
        fail "$failure did not stop the run"
    fi
    mapfile -t events < "$RUNTIME_DIR/events"
    assert_not_has run "${events[@]}"
    [[ ! -f "$RUNTIME_DIR/image-present" ]] || fail "failed setup cached an image"
    if [[ "$failure" == FAKE_DOCKER_INFO_STATUS=* ]]; then
        assert_not_has build "${events[@]}"
    else
        assert_has build "${events[@]}"
    fi
    # A later invocation can recover without a stale success flag.
    run_runtime_command run || fail "retry after $failure did not recover"
done

# Missing custom images and CDNA defaults keep the ordinary Docker run/pull
# path. Even an explicit override equal to the default tag opts out of builds.
for override in \
    AKA_DOCKER_IMAGE=example.invalid/rdna:custom \
    AKA_DOCKER_IMAGE_GFX1201=example.invalid/rdna:custom \
    AKA_DOCKER_IMAGE=agent-kernel-arena:rdna4-rocm10-v1 \
    AKA_DOCKER_IMAGE_GFX1201=agent-kernel-arena:rdna4-rocm10-v1 \
    AKA_GPU_ARCH=gfx942 AKA_GPU_ARCH=gfx950; do
    RUNTIME_DIR="$TEST_HOME/runtime-override-${override//\//_}"
    mkdir -p "$RUNTIME_DIR"
    run_runtime_command shell "$override" || fail "override failed: $override"
    mapfile -t events < "$RUNTIME_DIR/events"
    [[ "${events[*]}" == run ]] || fail "override attempted automatic image setup: $override"
done

# The W7900 quickstart resolves to gfx1100 through its target_gpu_model and
# builds the RDNA4 recipe on first use; host-selected modes do the same.
for runtime_mode in shell smoke check-agents preflight run parallel-run; do
    RUNTIME_DIR="$TEST_HOME/w7900-runtime-$runtime_mode"
    mkdir -p "$RUNTIME_DIR"
    RUNTIME_TEST_CONFIG=example_configs/quickstart_claude_w7900.yaml \
        run_runtime_command "$runtime_mode" AKA_GPU_ARCH=gfx1100 || {
        cat "$RUNTIME_DIR/stderr" >&2
        fail "W7900 $runtime_mode failed on first use"
    }
    grep -q "Docker runtime: arch=gfx1100 image=agent-kernel-arena:rdna4-rocm10-v1" \
        "$RUNTIME_DIR/stderr" || fail "W7900 $runtime_mode did not select the RDNA4 runtime"
    [[ "$(awk '$0 == "build" {n++} END {print n+0}' "$RUNTIME_DIR/events")" == 1 ]] \
        || fail "W7900 $runtime_mode built more than once"
    mapfile -t args < "$RUNTIME_DIR/build-args"
    assert_has "$ROOT/docker/rdna4/Dockerfile" "${args[@]}"
    assert_has "$ROOT/docker/rdna4" "${args[@]}"
    assert_has "agent-kernel-arena:rdna4-rocm10-v1" "${args[@]}"
done
# The first-use build tags the image the W7900 run selected, not a gfx1201 override.
RUNTIME_DIR="$TEST_HOME/w7900-runtime-gfx1201-override"
mkdir -p "$RUNTIME_DIR"
RUNTIME_TEST_CONFIG=example_configs/quickstart_claude_w7900.yaml \
    run_runtime_command run AKA_DOCKER_IMAGE_GFX1201=example.invalid/rdna:custom \
    || fail "W7900 run with a gfx1201 image override failed"
mapfile -t args < "$RUNTIME_DIR/build-args"
assert_has "agent-kernel-arena:rdna4-rocm10-v1" "${args[@]}"
assert_not_has "example.invalid/rdna:custom" "${args[@]}"
# A config without target_gpu_model must not pick the W7900 image from the host default.
RUNTIME_DIR="$TEST_HOME/w7900-runtime-preflight-rdna4"
mkdir -p "$RUNTIME_DIR"
run_runtime_command preflight AKA_GPU_ARCH=gfx1100 || fail "RDNA4 preflight failed"
grep -q "Docker runtime: arch=gfx1201 image=agent-kernel-arena:rdna4-rocm10-v1" \
    "$RUNTIME_DIR/stderr" || fail "RDNA4 config did not keep the RDNA4 runtime"
RUNTIME_DIR="$TEST_HOME/w7900-runtime-build-failure"
mkdir -p "$RUNTIME_DIR"
if RUNTIME_TEST_CONFIG=example_configs/quickstart_claude_w7900.yaml \
    run_runtime_command run FAKE_DOCKER_BUILD_STATUS=42; then
    fail "failed W7900 build launched a run"
fi
grep -q "RDNA4 runtime build failed" "$RUNTIME_DIR/stderr" \
    && grep -q "make docker-build-rdna4" "$RUNTIME_DIR/stderr" \
    || fail "W7900 build failure does not name the RDNA4 make target"

# Evaluation-tool sidecars remain gfx950-only: the W7900 runtime refuses them
# after the preflight and before any sidecar or experiment container starts.
if bash "$RUNNER" _verify_eval_tool_scoring_image gfx1100 agent-kernel-arena:rdna4-rocm10-v1 \
    > "$TEST_HOME/w7900-sidecar.out" 2> "$TEST_HOME/w7900-sidecar.err"; then
    fail "gfx1100 accepted evaluation-tool sidecars"
fi
grep -q "Evaluation-tool sidecars are verified only for gfx950" "$TEST_HOME/w7900-sidecar.err" \
    || fail "gfx1100 sidecar refusal does not explain the gfx950 restriction"
RUNTIME_DIR="$TEST_HOME/w7900-eval-tools"
mkdir -p "$RUNTIME_DIR"
if RUNTIME_TEST_CONFIG=example_configs/quickstart_claude_w7900.yaml \
    run_runtime_command run AKA_EVAL_TOOLS=gpu_asan; then
    fail "W7900 run started with evaluation tools"
fi
grep -q "verified only for gfx950" "$RUNTIME_DIR/stderr" \
    || fail "W7900 evaluation-tool run was not refused for the gfx950 restriction"
[[ "$(awk '$0 == "run" {n++} END {print n+0}' "$RUNTIME_DIR/events")" == 1 ]] \
    || fail "W7900 evaluation-tool run launched more than the preflight container"

# AGENTS=all is an explicit override and expands to all three first-class CLIs.
ALL_HOME="$TEST_HOME/all-home"
ALL_NODE_PREFIX="$TEST_HOME/all-node"
mkdir -p \
    "$ALL_HOME/.codex" \
    "$ALL_HOME/.claude" \
    "$ALL_HOME/.local/bin" \
    "$ALL_HOME/.local/share/cursor-agent" \
    "$ALL_HOME/.cursor" \
    "$ALL_HOME/.config/cursor" \
    "$ALL_NODE_PREFIX/bin"
touch \
    "$ALL_HOME/.claude.json" \
    "$ALL_NODE_PREFIX/bin/node" \
    "$ALL_NODE_PREFIX/bin/codex" \
    "$ALL_NODE_PREFIX/bin/claude"

mapfile -t args < <(run_check_args \
    "$ALL_HOME" \
    "$TEST_HOME/not-needed.yaml" \
    AKA_NODE_PREFIX="$ALL_NODE_PREFIX" \
    AKA_AGENTS=all)
assert_has "$ALL_NODE_PREFIX:/opt/node:ro" "${args[@]}"
assert_has "$ALL_NODE_PREFIX:/opt/claude-node:ro" "${args[@]}"
assert_has "$ALL_HOME/.local/share/cursor-agent:$ALL_HOME/.local/share/cursor-agent:ro" "${args[@]}"
assert_has "codex" "${args[@]}"
assert_has "claude_code" "${args[@]}"
assert_has "cursor" "${args[@]}"
assert_not_has "all" "${args[@]}"

# A geak_v4 config provisions the Claude Code CLI/auth and, when
# GEAK_V4_WORKFLOW_DIR is exported, mounts that checkout and forwards the var.
GEAK_HOME="$TEST_HOME/geak-home"
GEAK_PREFIX="$TEST_HOME/geak-node"
GEAK_CONFIG="$TEST_HOME/geak-config.yaml"
GEAK_WORKFLOW_DIR="$TEST_HOME/geak-checkout/kernel_workflow"
mkdir -p "$GEAK_HOME/.claude" "$GEAK_PREFIX/bin" "$GEAK_WORKFLOW_DIR"
touch \
    "$GEAK_HOME/.claude.json" \
    "$GEAK_PREFIX/bin/node" \
    "$GEAK_PREFIX/bin/claude" \
    "$GEAK_WORKFLOW_DIR/kernel_workflow.js"
printf 'agent:\n  template: geak_v4\n' > "$GEAK_CONFIG"

mapfile -t args < <(run_check_args \
    "$GEAK_HOME" \
    "$GEAK_CONFIG" \
    AKA_NODE_PREFIX="$GEAK_PREFIX" \
    GEAK_V4_WORKFLOW_DIR="$GEAK_WORKFLOW_DIR")
assert_has "$GEAK_PREFIX:/opt/claude-node:ro" "${args[@]}"
assert_has "$GEAK_HOME/.claude:$GEAK_HOME/.claude" "${args[@]}"
assert_has "$GEAK_HOME/.claude.json:$GEAK_HOME/.claude.json" "${args[@]}"
assert_has "claude_code" "${args[@]}"
assert_has "${GEAK_WORKFLOW_DIR%/kernel_workflow}:${GEAK_WORKFLOW_DIR%/kernel_workflow}:ro" "${args[@]}"
assert_has "GEAK_HOME=${GEAK_WORKFLOW_DIR%/kernel_workflow}" "${args[@]}"
assert_has "GEAK_V4_WORKFLOW_DIR=$GEAK_WORKFLOW_DIR" "${args[@]}"
# The Claude Agent SDK is installed with `pip install --target` into the mounted
# user-base (setup-geak); its dir must be forwarded on PYTHONPATH so the venv
# python in the standard sglang images can import it.
assert_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"

# Public GEAK and its v2 aliases need the complete read-only checkout, SDK path,
# and Claude authentication; other agents must not acquire that mount.
for geak_template in geak geak_v4; do
    printf 'agent:\n  template: %s\n' "$geak_template" > "$GEAK_CONFIG"
    mapfile -t args < <(run_check_args \
        "$GEAK_HOME" "$GEAK_CONFIG" \
        AKA_NODE_PREFIX="$GEAK_PREFIX" \
        GEAK_HOME="${GEAK_WORKFLOW_DIR%/kernel_workflow}")
    assert_has "${GEAK_WORKFLOW_DIR%/kernel_workflow}:${GEAK_WORKFLOW_DIR%/kernel_workflow}:ro" "${args[@]}"
    assert_has "GEAK_HOME=${GEAK_WORKFLOW_DIR%/kernel_workflow}" "${args[@]}"
    assert_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
    assert_has "claude_code" "${args[@]}"
done
printf 'agent:\n  template: geak_v4\n' > "$GEAK_CONFIG"

# Run the actual container bootstrap in a CPU shell. GEAK's dependency prefix
# must retain an image-owned source path such as AITER's import root.
for ((bootstrap_index=0; bootstrap_index<${#args[@]}; bootstrap_index++)); do
    if [[ "${args[$bootstrap_index]}" == "-lc" ]]; then
        bootstrap_script="${args[$((bootstrap_index+1))]}"
        break
    fi
done
combined_pythonpath="$(env \
    AGENT_KERNEL_ARENA_WORKDIR="$ROOT" \
    AGENT_KERNEL_ARENA_ISOLATED_HOME=0 \
    AKA_GEAK_SDK_PATH=/runtime/geak-sdk \
    PYTHONPATH=/runtime/image-aiter \
    bash -c "$bootstrap_script" _ python3 -c 'import os; print(os.environ["PYTHONPATH"])')"
python_abi="$("$REAL_PYTHON3" -c 'import sys; print(sys.implementation.cache_tag)')"
[[ "$combined_pythonpath" == "/runtime/geak-sdk/$python_abi:/runtime/image-aiter" ]] \
    || fail "GEAK bootstrap lost the image's Python import path"

# A legacy unqualified cache may contain binary wheels for the previous image.
# Only the current interpreter's cache can be imported after an upgrade.
sdk_cache="$TEST_HOME/geak-sdk-cache"
mkdir -p "$sdk_cache/$python_abi" "$sdk_cache/cpython-legacy"
printf 'value = "legacy"\n' > "$sdk_cache/aka_sdk_cache_probe.py"
printf 'value = "current"\n' > "$sdk_cache/$python_abi/aka_sdk_cache_probe.py"
printf 'value = "other-abi"\n' > "$sdk_cache/cpython-legacy/aka_sdk_cache_probe.py"
sdk_probe="$(env \
    AGENT_KERNEL_ARENA_WORKDIR="$ROOT" \
    AGENT_KERNEL_ARENA_ISOLATED_HOME=0 \
    AKA_GEAK_SDK_PATH="$sdk_cache" \
    PYTHONPATH=/runtime/image-aiter \
    bash -c "$bootstrap_script" _ "$REAL_PYTHON3" -c 'import aka_sdk_cache_probe; print(aka_sdk_cache_probe.value)')"
[[ "$sdk_probe" == current ]] || fail "GEAK imported an SDK cache for a different Python ABI"

# The explicit setup command has no run config or required agent CLI, but still
# needs the GEAK-only dependency path and workflow mount for its container check.
mapfile -t args < <(
    env \
        HOME="$TEST_HOME" \
        AKA_GPU_ARCH=gfx950 \
        GEAK_V4_WORKFLOW_DIR="$GEAK_WORKFLOW_DIR" \
        ANTHROPIC_AUTH_TOKEN=setup-must-not-receive-this \
        bash "$RUNNER" setup-geak 2>/dev/null
)
assert_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
assert_has "${GEAK_WORKFLOW_DIR%/kernel_workflow}:${GEAK_WORKFLOW_DIR%/kernel_workflow}:ro" "${args[@]}"
assert_has "GEAK_V4_WORKFLOW_DIR=$GEAK_WORKFLOW_DIR" "${args[@]}"
assert_has "_container_setup_geak" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"

# Without GEAK_V4_WORKFLOW_DIR the checkout mount/env are absent.
mapfile -t args < <(run_check_args \
    "$GEAK_HOME" \
    "$GEAK_CONFIG" \
    AKA_NODE_PREFIX="$GEAK_PREFIX")
assert_has "claude_code" "${args[@]}"
assert_not_has "GEAK_V4_WORKFLOW_DIR=$GEAK_WORKFLOW_DIR" "${args[@]}"
assert_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"

# The host's Claude gateway credentials are forwarded by name (value stays out of
# argv). These hosts use the AMD Core42 / Primus-safe gateway, where the credential
# is an ANTHROPIC_AUTH_TOKEN paired with an ANTHROPIC_BASE_URL.
mapfile -t args < <(run_check_args \
    "$GEAK_HOME" \
    "$GEAK_CONFIG" \
    AKA_NODE_PREFIX="$GEAK_PREFIX" \
    ANTHROPIC_AUTH_TOKEN=dummy-token-value \
    ANTHROPIC_BASE_URL=https://gateway.example/api)
assert_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN=dummy-token-value" "${args[@]}"
assert_has "ANTHROPIC_BASE_URL" "${args[@]}"

# A gateway that authenticates with a subscription header gets it by name too.
mapfile -t args < <(run_check_args \
    "$GEAK_HOME" \
    "$GEAK_CONFIG" \
    AKA_NODE_PREFIX="$GEAK_PREFIX" \
    ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: dummy-subscription")
assert_has "ANTHROPIC_CUSTOM_HEADERS" "${args[@]}"
assert_not_has "ANTHROPIC_CUSTOM_HEADERS=Ocp-Apim-Subscription-Key: dummy-subscription" "${args[@]}"

# A plain ANTHROPIC_API_KEY (e.g. api.anthropic.com auth) is likewise forwarded.
mapfile -t args < <(env -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_BASE_URL \
    HOME="$GEAK_HOME" AKA_GPU_ARCH=gfx950 AKA_NODE_PREFIX="$GEAK_PREFIX" \
    ANTHROPIC_API_KEY=dummy-key-value \
    bash "$RUNNER" check-agents --config_name "$GEAK_CONFIG" 2>/dev/null)
assert_has "ANTHROPIC_API_KEY" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY=dummy-key-value" "${args[@]}"

# When no Claude credentials are present on the host, none are forwarded.
mapfile -t args < <(env -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_API_KEY -u ANTHROPIC_BASE_URL \
    HOME="$GEAK_HOME" AKA_GPU_ARCH=gfx950 AKA_NODE_PREFIX="$GEAK_PREFIX" \
    bash "$RUNNER" check-agents --config_name "$GEAK_CONFIG" 2>/dev/null)
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY" "${args[@]}"

# A forge config provisions its agent backend's CLI (Claude unless the run sets
# agent_backend: codex), mounts the pinned Hyperloom checkout read-only, forwards
# Claude credentials by name, and prepends the installed engine. Other agents
# never receive the checkout, and setup-forge receives no credentials.
HYPERLOOM_CHECKOUT="$TEST_HOME/hyperloom"
FORGE_CONFIG="$TEST_HOME/forge-config.yaml"
FORGE_PREFIX="$TEST_HOME/forge-node"
FORGE_HOME="$TEST_HOME/forge-home"
FORGE_ENGINE_PYTHONPATH="AKA_FORGE_ENGINE_CACHE=/workspace/.aka-pyuserbase/forge-engine"
mkdir -p "$HYPERLOOM_CHECKOUT" "$FORGE_PREFIX/bin" "$FORGE_HOME/.claude" "$FORGE_HOME/.codex"
git init -q "$HYPERLOOM_CHECKOUT"
printf 'committed\n' > "$HYPERLOOM_CHECKOUT/marker.txt"
git -C "$HYPERLOOM_CHECKOUT" add marker.txt
git -C "$HYPERLOOM_CHECKOUT" -c user.email=t@example.com -c user.name=t commit -q -m fixture
forge_revision="$(git -C "$HYPERLOOM_CHECKOUT" rev-parse HEAD)"
touch "$FORGE_PREFIX/bin/node" "$FORGE_PREFIX/bin/claude" "$FORGE_PREFIX/bin/codex" "$FORGE_HOME/.claude.json"
HYPERLOOM_CHECKOUT="$(realpath -e "$HYPERLOOM_CHECKOUT")"
printf 'agent:\n  template: forge\n' > "$FORGE_CONFIG"
mapfile -t args < <(run_check_args \
    "$FORGE_HOME" "$FORGE_CONFIG" \
    AKA_NODE_PREFIX="$FORGE_PREFIX" \
    HYPERLOOM_ROOT="$HYPERLOOM_CHECKOUT" \
    ANTHROPIC_AUTH_TOKEN=dummy-token-value)
assert_has "claude_code" "${args[@]}"
assert_has "$FORGE_PREFIX:/opt/claude-node:ro" "${args[@]}"
assert_has "$HYPERLOOM_CHECKOUT:$HYPERLOOM_CHECKOUT:ro" "${args[@]}"
assert_has "HYPERLOOM_ROOT=$HYPERLOOM_CHECKOUT" "${args[@]}"
assert_has "$FORGE_ENGINE_PYTHONPATH" "${args[@]}"
assert_has "AKA_FORGE_ENGINE_REVISION=$forge_revision" "${args[@]}"
assert_has "AKA_FORGE_ENGINE_IMAGE_ID=sha256:pinned-image-id" "${args[@]}"
assert_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN=dummy-token-value" "${args[@]}"
assert_not_has "$GEAK_SDK_PYTHONPATH" "${args[@]}"
printf 'agent:\n  template: forge\n  agent_backend: codex\n' > "$FORGE_CONFIG"
mapfile -t args < <(run_check_args \
    "$FORGE_HOME" "$FORGE_CONFIG" \
    AKA_NODE_PREFIX="$FORGE_PREFIX" \
    HYPERLOOM_ROOT="$HYPERLOOM_CHECKOUT")
assert_has "codex" "${args[@]}"
assert_not_has "claude_code" "${args[@]}"
mapfile -t args < <(run_check_args \
    "$GEAK_HOME" "$GEAK_CONFIG" \
    AKA_NODE_PREFIX="$GEAK_PREFIX" \
    HYPERLOOM_ROOT="$HYPERLOOM_CHECKOUT")
assert_not_has "HYPERLOOM_ROOT=$HYPERLOOM_CHECKOUT" "${args[@]}"
assert_not_has "$FORGE_ENGINE_PYTHONPATH" "${args[@]}"
mapfile -t args < <(
    env \
        HOME="$TEST_HOME" \
        AKA_GPU_ARCH=gfx950 \
        HYPERLOOM_ROOT="$HYPERLOOM_CHECKOUT" \
        ANTHROPIC_AUTH_TOKEN=setup-must-not-receive-this \
        bash "$RUNNER" setup-forge 2>/dev/null
)
assert_has "_container_setup_forge" "${args[@]}"
assert_has "$HYPERLOOM_CHECKOUT:$HYPERLOOM_CHECKOUT:ro" "${args[@]}"
assert_has "$FORGE_ENGINE_PYTHONPATH" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"

# The container bootstrap prepends the installed engine to the image's path.
for ((bootstrap_index=0; bootstrap_index<${#args[@]}; bootstrap_index++)); do
    if [[ "${args[$bootstrap_index]}" == "-lc" ]]; then
        bootstrap_script="${args[$((bootstrap_index+1))]}"
        break
    fi
done
combined_pythonpath="$(env \
    AGENT_KERNEL_ARENA_WORKDIR="$ROOT" \
    AGENT_KERNEL_ARENA_ISOLATED_HOME=0 \
    AKA_FORGE_ENGINE_CACHE=/runtime/forge-engine \
    AKA_FORGE_ENGINE_REVISION="$forge_revision" \
    AKA_FORGE_ENGINE_IMAGE_ID=sha256:pinned-image-id \
    PYTHONPATH=/runtime/image-aiter \
    bash -c "$bootstrap_script" _ python3 -c 'import os; print(os.environ["PYTHONPATH"])')"
forge_image_key="$(python3 -c 'import hashlib; print(hashlib.sha256(b"sha256:pinned-image-id").hexdigest())')"
[[ "$combined_pythonpath" == "/runtime/forge-engine/$python_abi/$forge_image_key/$forge_revision:/runtime/image-aiter" ]] \
    || fail "Forge bootstrap lost the image's Python import path"

# The installer has independent regression coverage for exact exports,
# simultaneous setup, failed installs, and running campaigns on older revisions.
# Direct internal invocation must not silently resolve a different HEAD.
if env -u AKA_FORGE_ENGINE_REVISION -u AKA_FORGE_ENGINE_IMAGE_ID \
    HYPERLOOM_ROOT="$HYPERLOOM_CHECKOUT" \
    bash "$RUNNER" _container_setup_forge >/dev/null 2>&1; then
    fail "Forge setup accepted an unpinned runtime"
fi

# Evaluation-tool sidecars have a deliberately narrower security boundary than
# the scoring container: no network, no credentials, no privileged mode, and
# only immutable input plus explicit scratch/artifact/socket writes.
EVAL_FRAMEWORK_ROOT="/opt/aka-eval-tools"
for eval_image in triton-fpsan gpu-asan rocjitsu hip-fpsan page-fault-guard csan tilelens; do
    eval_dockerfile="$ROOT/docker/eval-tools/$eval_image/Dockerfile"
    grep -Fq "COPY src/eval_tools $EVAL_FRAMEWORK_ROOT/src/eval_tools" "$eval_dockerfile" \
        || fail "$eval_dockerfile does not bake the evaluation framework"
    grep -Fq "AKA_EVAL_TOOL_FRAMEWORK_ROOT=$EVAL_FRAMEWORK_ROOT" "$eval_dockerfile" \
        || fail "$eval_dockerfile does not declare its image-owned framework root"
    grep -Fq "PYTHONPATH=$EVAL_FRAMEWORK_ROOT" "$eval_dockerfile" \
        || fail "$eval_dockerfile does not default imports to its baked framework"
done
# A config without an evaluation_tools section starts the default sanitizers on
# gfx950 only, and only when it selects a schema-v3 kernel task; false or an
# explicit list keeps full control.
EVAL_DEFAULT_CONFIG="$TEST_HOME/eval-defaults.yaml"
EVAL_V3_TASKS='tasks:\n  - triton/normalization/rms_norm/bf16_h8192\n'
printf "$EVAL_V3_TASKS" > "$EVAL_DEFAULT_CONFIG"
defaults_gfx950="$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx950 | tr '\n' ' ')"
[[ "$defaults_gfx950" == "page_fault_guard csan tilelens triton_fpsan rocjitsu_waitcheck rocjitsu volta " ]] \
    || fail "default evaluation tools on gfx950 were: $defaults_gfx950"
[[ -z "$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx942)" ]] \
    || fail "default evaluation tools must stay off on gfx942"
printf 'tasks: []\nevaluation_tools: false\n' > "$EVAL_DEFAULT_CONFIG"
[[ -z "$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx950)" ]] \
    || fail "evaluation_tools: false must disable the default sanitizers"
printf 'tasks: []\nevaluation_tools:\n  enabled: [gpu_asan, csan]\n' > "$EVAL_DEFAULT_CONFIG"
[[ "$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx950 | tr '\n' ' ')" == "gpu_asan csan " ]] \
    || fail "an explicit evaluation_tools.enabled list must be used as given"
printf "${EVAL_V3_TASKS}agent:\n  template: qa_auditor\n" > "$EVAL_DEFAULT_CONFIG"
[[ -z "$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx950)" ]] \
    || fail "a QA-auditor run must not start the default sanitizers"
# Serving tasks keep schema v2 and run on their own runtime image, where the
# pinned-scoring-image check would stop the run: their configs start no defaults.
for serving_config in e2e_qwen3_codex_mi355x e2e_qwen3_next_80b_codex_mi355x e2e_qwen3_smoke_mi355x; do
    serving_tools="$(bash "$RUNNER" _resolve_eval_tools "$ROOT/example_configs/$serving_config.yaml" gfx950)"
    [[ -z "$serving_tools" ]] \
        || fail "serving config $serving_config must not start default sanitizers: $serving_tools"
done
printf 'tasks: []\n' > "$EVAL_DEFAULT_CONFIG"
[[ -z "$(bash "$RUNNER" _resolve_eval_tools "$EVAL_DEFAULT_CONFIG" gfx950)" ]] \
    || fail "a config that selects no schema-v3 kernel task must not start the defaults"
# A quality-loop config audits schema-v3 tasks and keeps the defaults.
qloop_tools="$(bash "$RUNNER" _resolve_eval_tools "$ROOT/example_configs/quality_loop_mi355x.yaml" gfx950 | tr '\n' ' ')"
[[ "$qloop_tools" == "page_fault_guard csan tilelens triton_fpsan rocjitsu_waitcheck rocjitsu volta " ]] \
    || fail "default evaluation tools for the quality loop were: $qloop_tools"

# Each image runs its own copy of the tool sources: a default image whose
# source label differs from this checkout is rebuilt, and an overridden one is
# used as given with a warning.
eval_digest="$(bash "$RUNNER" _eval_tool_source_digest page_fault_guard)"
[[ "$eval_digest" =~ ^[0-9a-f]{64}$ ]] || fail "evaluation-tool source digest was: $eval_digest"
[[ "$eval_digest" != "$(bash "$RUNNER" _eval_tool_source_digest tilelens)" ]] \
    || fail "images with different Dockerfiles must have different source digests"
EVAL_IMAGE_DIR="$TEST_HOME/eval-image"
mkdir -p "$EVAL_IMAGE_DIR"
touch "$EVAL_IMAGE_DIR/image-present"
FAKE_RUNTIME_DIR="$EVAL_IMAGE_DIR" FAKE_EVAL_TOOL_LABEL="$eval_digest" \
    bash "$RUNNER" _ensure_eval_tool_image page_fault_guard example.invalid/pfg:test >/dev/null 2>&1 \
    || fail "a current evaluation-tool image was rejected"
[[ ! -e "$EVAL_IMAGE_DIR/build-args" ]] || fail "a current evaluation-tool image was rebuilt"
FAKE_RUNTIME_DIR="$EVAL_IMAGE_DIR" FAKE_EVAL_TOOL_LABEL="0000" \
    bash "$RUNNER" _ensure_eval_tool_image page_fault_guard example.invalid/pfg:test >/dev/null 2>&1 \
    || fail "a stale evaluation-tool image was not rebuilt"
grep -Fxq "com.amd.agent-kernel-arena.eval-tool-source=$eval_digest" "$EVAL_IMAGE_DIR/build-args" \
    || fail "a rebuilt evaluation-tool image does not carry its source label"
rm -f "$EVAL_IMAGE_DIR/build-args"
stale_warning="$(FAKE_RUNTIME_DIR="$EVAL_IMAGE_DIR" FAKE_EVAL_TOOL_LABEL="0000" \
    AKA_EVAL_TOOL_IMAGE_PAGE_FAULT_GUARD=example.invalid/pfg:mine \
    bash "$RUNNER" _ensure_eval_tool_image page_fault_guard example.invalid/pfg:mine 2>&1 >/dev/null)" \
    || fail "an overridden evaluation-tool image was rejected"
[[ ! -e "$EVAL_IMAGE_DIR/build-args" ]] || fail "an overridden evaluation-tool image was rebuilt"
[[ "$stale_warning" == *"not built from this checkout's tool sources"* ]] \
    || fail "a stale overridden evaluation-tool image gave no warning: $stale_warning"

framework_record="$(
    env -u AKA_EVAL_TOOL_FRAMEWORK_ROOT PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from pathlib import Path

from src.eval_tools.worker import _framework_provenance

root, source, module = _framework_provenance(Path.cwd())
print(f"{root}|{source}|{module}")
PY
)"
[[ "$framework_record" == "$ROOT|local_module_fallback|$ROOT/src/eval_tools/worker.py" ]] \
    || fail "unexpected local worker framework provenance: $framework_record"
AKA_EVAL_TOOL_FRAMEWORK_ROOT="$ROOT" PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from pathlib import Path

from src.eval_tools.worker import _framework_provenance

try:
    _framework_provenance(Path.cwd())
except RuntimeError as error:
    assert "must resolve to image-owned" in str(error)
else:
    raise AssertionError("worker accepted a checkout as its configured framework root")
PY
EVAL_SOCKET_PARENT="$TEST_HOME/eval-sockets"
EVAL_SOCKET_DIR="$EVAL_SOCKET_PARENT/gpu_asan"
EVAL_SCRATCH_DIR="$TEST_HOME/eval-scratch"
EVAL_ARTIFACT_DIR="$TEST_HOME/eval-artifacts"
mkdir -p "$EVAL_SOCKET_DIR" "$EVAL_SCRATCH_DIR" "$EVAL_ARTIFACT_DIR"
mapfile -t args < <(
    HOME="$TEST_HOME" bash "$RUNNER" _print_eval_tool_docker_args \
        gpu_asan sha256:0123456789abcdef aka-eval-test \
        "$EVAL_SOCKET_DIR" "$EVAL_SCRATCH_DIR" "$EVAL_ARTIFACT_DIR" \
        sha256:0123456789abcdef
)
assert_has "--network=none" "${args[@]}"
assert_has "--cap-drop=ALL" "${args[@]}"
assert_has "--security-opt=no-new-privileges" "${args[@]}"
assert_has "--read-only" "${args[@]}"
assert_has "$ROOT:/input:ro" "${args[@]}"
assert_has "PYTHONPATH=$EVAL_FRAMEWORK_ROOT" "${args[@]}"
assert_not_has "PYTHONPATH=$EVAL_FRAMEWORK_ROOT:/input" "${args[@]}"
assert_not_has "PYTHONPATH=/input" "${args[@]}"
assert_has "AKA_EVAL_TOOL_FRAMEWORK_ROOT=$EVAL_FRAMEWORK_ROOT" "${args[@]}"
assert_has "$EVAL_SCRATCH_DIR:/work:rw" "${args[@]}"
assert_has "$EVAL_ARTIFACT_DIR:/artifacts:rw" "${args[@]}"
assert_has "$EVAL_SOCKET_DIR:/run/aka-eval-tools:rw" "${args[@]}"
assert_not_has "$EVAL_SOCKET_PARENT:/run/aka-eval-tools:rw" "${args[@]}"
assert_has "sha256:0123456789abcdef" "${args[@]}"
assert_not_has "example.invalid/gpu-asan:test" "${args[@]}"
assert_has "src.eval_tools.worker" "${args[@]}"
assert_has "AKA_EVAL_TOOL_RUNTIME_REF=sha256:0123456789abcdef" "${args[@]}"
assert_not_has "--privileged" "${args[@]}"
assert_not_has "--network=host" "${args[@]}"
assert_not_has "--cap-add=SYS_ADMIN" "${args[@]}"
assert_not_has "--cap-add=SYS_PTRACE" "${args[@]}"
assert_not_has "ANTHROPIC_AUTH_TOKEN" "${args[@]}"
assert_not_has "ANTHROPIC_API_KEY" "${args[@]}"
assert_not_has "$EVAL_SOCKET_DIR/rocjitsu.passwd:/etc/passwd:ro" "${args[@]}"

# rocJITsu remains non-root. ROCr crashes if the numeric container UID is not
# resolvable, so only this sidecar receives an image-derived passwd override.
EVAL_ROCJITSU_SOCKET_DIR="$EVAL_SOCKET_PARENT/rocjitsu"
EVAL_ROCJITSU_PASSWD="$EVAL_SOCKET_PARENT/rocjitsu.passwd"
mkdir -p "$EVAL_ROCJITSU_SOCKET_DIR"
printf 'root:x:0:0:root:/root:/bin/bash\naka-eval:x:%s:%s::/work/home:/usr/sbin/nologin\n' \
    "$(id -u)" "$(id -g)" > "$EVAL_ROCJITSU_PASSWD"
mapfile -t args < <(
    HOME="$TEST_HOME" bash "$RUNNER" _print_eval_tool_docker_args \
        rocjitsu sha256:fedcba9876543210 aka-eval-rocjitsu-test \
        "$EVAL_ROCJITSU_SOCKET_DIR" "$EVAL_SCRATCH_DIR" "$EVAL_ARTIFACT_DIR" \
        sha256:fedcba9876543210 "$EVAL_ROCJITSU_PASSWD"
)
assert_has "--user" "${args[@]}"
assert_has "$(id -u):$(id -g)" "${args[@]}"
assert_not_has "0:0" "${args[@]}"
assert_has "$EVAL_ROCJITSU_PASSWD:/etc/passwd:ro" "${args[@]}"
assert_has "$EVAL_ROCJITSU_SOCKET_DIR:/run/aka-eval-tools:rw" "${args[@]}"
assert_not_has "$EVAL_SOCKET_PARENT:/run/aka-eval-tools:rw" "${args[@]}"
assert_has "--cap-drop=ALL" "${args[@]}"
assert_has "--security-opt=no-new-privileges" "${args[@]}"

if HOME="$TEST_HOME" bash "$RUNNER" _print_eval_tool_docker_args \
    gpu_asan example.invalid/gpu-asan:mutable aka-eval-mutable \
    "$EVAL_SOCKET_DIR" "$EVAL_SCRATCH_DIR" "$EVAL_ARTIFACT_DIR" \
    sha256:0123456789abcdef >/dev/null 2>&1; then
    fail "mutable sidecar image reference unexpectedly passed launch validation"
fi

# The unchanged scoring container gets the read-only socket mount plus one
# dedicated per-worker artifact mount. The namespace parent shadows the broad
# repository mount read-only, preventing access to sibling worker reports.
EVAL_SCORING_ARTIFACT_NAMESPACE="$TEST_HOME/.eval-tool-artifacts"
EVAL_SCORING_ARTIFACT_DIR="$EVAL_SCORING_ARTIFACT_NAMESPACE/test-worker"
EVAL_QUALITY_ARTIFACT_DIR="$EVAL_SCORING_ARTIFACT_NAMESPACE/quality-test"
mkdir -p "$EVAL_SCORING_ARTIFACT_DIR" "$EVAL_QUALITY_ARTIFACT_DIR"
mapfile -t args < <(run_shell_args \
    AKA_GPU_ARCH=gfx950 \
    AKA_EVAL_TOOL_SOCKET_HOST_DIR="$EVAL_SOCKET_PARENT" \
    AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT="$EVAL_SCORING_ARTIFACT_DIR" \
    AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT=/workspace/.eval-tool-artifacts/test-worker \
    AKA_EVAL_TOOLS_SELECTED=gpu_asan \
    AKA_SCORING_IMAGE_RUNTIME_REF=sha256:scoring0123456789abcdef \
    AKA_SCORING_IMAGE_REFERENCE="$PINNED_GFX950_IMAGE" \
    AKA_EVAL_TOOL_RUNTIME_REF_GPU_ASAN=sha256:0123456789abcdef)
assert_has "$EVAL_SOCKET_PARENT:/run/aka-eval-tools:ro" "${args[@]}"
assert_has "$EVAL_SCORING_ARTIFACT_NAMESPACE:/workspace/.eval-tool-artifacts:ro" "${args[@]}"
assert_has "$EVAL_SCORING_ARTIFACT_DIR:/workspace/.eval-tool-artifacts/test-worker" "${args[@]}"
assert_not_has "$EVAL_SCORING_ARTIFACT_NAMESPACE:/workspace/.eval-tool-artifacts:rw" "${args[@]}"
assert_before \
    "$EVAL_SCORING_ARTIFACT_NAMESPACE:/workspace/.eval-tool-artifacts:ro" \
    "$EVAL_SCORING_ARTIFACT_DIR:/workspace/.eval-tool-artifacts/test-worker" \
    "${args[@]}"
assert_has "AKA_EVAL_TOOL_SOCKET_DIR=/run/aka-eval-tools" "${args[@]}"
assert_has "AKA_EVAL_TOOL_SCORING_ROOT=/workspace" "${args[@]}"
assert_has "AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT=/workspace/.eval-tool-artifacts/test-worker" "${args[@]}"
assert_has "AKA_SCORING_IMAGE_RUNTIME_REF=sha256:scoring0123456789abcdef" "${args[@]}"
assert_has "AKA_SCORING_IMAGE_REFERENCE=$PINNED_GFX950_IMAGE" "${args[@]}"
assert_has "AKA_EVAL_TOOLS_SELECTED=gpu_asan" "${args[@]}"
assert_has "AKA_EVAL_TOOL_RUNTIME_REF_GPU_ASAN=sha256:0123456789abcdef" "${args[@]}"

# The dedicated scoring path is overrideable without broadening sidecar mounts.
mapfile -t args < <(run_shell_args \
    AKA_GPU_ARCH=gfx950 \
    AKA_EVAL_TOOL_SOCKET_HOST_DIR="$EVAL_SOCKET_PARENT" \
    AKA_EVAL_TOOL_ARTIFACT_HOST_ROOT="$EVAL_QUALITY_ARTIFACT_DIR" \
    AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT=/workspace/.eval-tool-artifacts/quality-test \
    AKA_SCORING_IMAGE_RUNTIME_REF=sha256:scoring0123456789abcdef \
    AKA_SCORING_IMAGE_REFERENCE="$PINNED_GFX950_IMAGE")
assert_has \
    "AKA_EVAL_TOOL_ARTIFACT_SCORING_ROOT=/workspace/.eval-tool-artifacts/quality-test" \
    "${args[@]}"
assert_has "$EVAL_SCORING_ARTIFACT_NAMESPACE:/workspace/.eval-tool-artifacts:ro" "${args[@]}"
assert_has "$EVAL_QUALITY_ARTIFACT_DIR:/workspace/.eval-tool-artifacts/quality-test" "${args[@]}"

# SIKL authoring is a pre-task workflow with explicit input/output mounts.
# Argument values named "run" must survive host mount preflight unchanged.
SIKL_TEST_CONFIG="$TEST_HOME/sikl config.yaml"
SIKL_TEST_INPUT="$TEST_HOME/sikl input"
mkdir -p "$SIKL_TEST_INPUT"
"$REAL_PYTHON3" - "$SIKL_TEST_CONFIG" "$SIKL_TEST_INPUT" "${PATH_TEST_PARENT#"$ROOT/"}/sikl" "tasks/.sikl-runner-test-$$" <<'PYTHON'
import sys, yaml
from pathlib import Path
Path(sys.argv[1]).write_text(yaml.safe_dump(dict(input_dir=sys.argv[2], artifact_root=sys.argv[3], output_dir=sys.argv[4], target_gpu_model='MI355X')))
PYTHON
sikl_output="$(env HOME="$QUALITY_HOME" AKA_NODE_PREFIX="$QUALITY_PREFIX" \
    bash "$RUNNER" sikl-task-builder resume --run-id run --config="$SIKL_TEST_CONFIG" 2>/dev/null)"
mapfile -t args <<< "$sikl_output"
sikl_physical_input="$("$REAL_PYTHON3" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$SIKL_TEST_INPUT")"
sikl_physical_config="$("$REAL_PYTHON3" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$SIKL_TEST_CONFIG")"
assert_has "$ROOT:/workspace:ro" "${args[@]}"
assert_has "$sikl_physical_input:/sikl-input:ro" "${args[@]}"
assert_has "$sikl_physical_config:/sikl-config.yaml:ro" "${args[@]}"
assert_has "$ROOT/tasks/.sikl-runner-test-$$:/workspace/tasks/.sikl-runner-test-$$" "${args[@]}"
assert_has "$PATH_TEST_PARENT/sikl:/workspace/${PATH_TEST_PARENT#"$ROOT/"}/sikl" "${args[@]}"
assert_has "agents.sikl_task_builder" "${args[@]}"
assert_has "resume" "${args[@]}"
assert_has "--run-id" "${args[@]}"
assert_has "run" "${args[@]}"
assert_has "/sikl-config.yaml" "${args[@]}"
assert_has "AGENT_KERNEL_ARENA_IMAGE=$DEFAULT_GFX950_IMAGE" "${args[@]}"
assert_not_has "$QUALITY_HOME/.config/gh:$QUALITY_HOME/.config/gh:ro" "${args[@]}"

# GPU sharing: gpu_sharing.agents_per_gpu workers per GPU. The host sampler and
# the shim build are stood in for; everything else is the runner's own logic.
SHARING_CONFIG="$TEST_HOME/gpu-sharing.yaml"
cp "$DEEPSEEK_CONFIG" "$SHARING_CONFIG"
printf 'gpu_sharing:\n  agents_per_gpu: 2\n' >> "$SHARING_CONFIG"
SHARING_LEASE_PARENT="$TEST_HOME/lease-parent"
mkdir -p "$SHARING_LEASE_PARENT"
sharing_run() {  # config output-prefix
(
    eval "$(declare -f docker | sed '1s/^docker /base_docker /')"
    docker() {
        if [[ " $* " == *":/aka-gpu-lease/out "* ]]; then
            local value
            for value in "$@"; do
                [[ "$value" != *:/aka-gpu-lease/out ]] || printf 'shim\n' > "${value%:/aka-gpu-lease/out}/libaka_gpu_lease.so"
            done
            return 0
        fi
        [[ " $* " != *" cat /etc/ld.so.preload "* ]] || return 0
        if [[ "${1:-}" == ps && " $* " == *" label=aka.run="* ]]; then
            printf '%s\n' "${*: -1}" > "$TEST_HOME/sharing-leftover-filter"
            [[ -z "${SHARING_LEFTOVER:-}" ]] || printf '%s\n' $SHARING_LEFTOVER
            return 0
        fi
        if [[ "${1:-} ${2:-}" == "rm -f" ]]; then
            printf 'removed %s\n' "${*:3}" >> "$SHARING_LEASE_PARENT/events"
            return 0
        fi
        base_docker "$@"
    }
    python3() {
        if [[ "${1:-}" == */src/gpu_lease/host_audit.py ]]; then
            [[ "${2:-}" != --check ]] || return 0
            printf '{"t": 1, "gpus": {}}\n' > "$3/samples.jsonl"
            printf 'sampler-started\n' >> "$SHARING_LEASE_PARENT/events"
            exec sleep 300
        fi
        "$REAL_PYTHON3" "$@"
    }
    export -f docker base_docker python3
    export SHARING_LEASE_PARENT TEST_HOME
    env HOME="$IMAGE_TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" \
        GPU_IDS=0,1 AKA_GPU_LEASE_DIR="$SHARING_LEASE_PARENT" \
        bash "$RUNNER" parallel-run --config_name "$1" \
        > "$TEST_HOME/$2.args" 2> "$TEST_HOME/$2.err" || {
        cat "$TEST_HOME/$2.err" >&2
        fail "GPU-sharing parallel run failed ($2)"
    }
)
}
sharing_run "$SHARING_CONFIG" sharing
sharing_count() {
    awk -v line="$1" '$0 == line {n++} END {print n+0}' "$TEST_HOME/sharing.args"
}
# Two GPUs, two agents each: four workers, plus preflight, init and postprocess.
[[ "$(sharing_count "--parallel-worker")" == 4 ]] || fail "GPU sharing did not start two workers per GPU"
[[ "$(sharing_count "AGENT_KERNEL_ARENA_GPU_SHARING=2")" == 7 ]] \
    || fail "not every container of a GPU-sharing run was told the agents per GPU"
[[ "$(sharing_count "AGENT_KERNEL_ARENA_HOST_GPU_ID=0")" == 5 && "$(sharing_count "AGENT_KERNEL_ARENA_HOST_GPU_ID=1")" == 2 ]] \
    || fail "GPU-sharing workers were not spread over the GPUs as worker mod GPU count"
# Only the workers get the shim, the lease directory and the sampler's labels.
[[ "$(grep -c ':/etc/ld.so.preload:ro$' "$TEST_HOME/sharing.args")" == 4 ]] || fail "lease shim preload mount count"
[[ "$(grep -c ':/run/aka-gpu$' "$TEST_HOME/sharing.args")" == 4 ]] || fail "lease directory mount count"
[[ "$(grep -c ':/run/aka-gpu/locks$' "$TEST_HOME/sharing.args")" == 4 ]] || fail "lease lock mount count"
[[ "$(grep -c ':/run/aka-gpu/lib:ro$' "$TEST_HOME/sharing.args")" == 4 ]] || fail "lease shim mount count"
[[ "$(grep -c ':/run/aka-gpu/audit:ro$' "$TEST_HOME/sharing.args")" == 4 ]] || fail "lease audit mount count"
for sharing_worker in 0 1 2 3; do
    [[ "$(sharing_count "aka.worker=${sharing_worker}")" == 1 ]] || fail "worker $sharing_worker is not labelled once"
    [[ "$(grep -c "^AGENT_KERNEL_ARENA_GPU_LEASE_OWNER=.*/${sharing_worker}\$" "$TEST_HOME/sharing.args")" == 1 ]] \
        || fail "worker $sharing_worker has no lease owner name"
done
# The run part of an owner name ends in the lease directory's random suffix, and the label the sampler
# reads carries the same name.
sharing_label="$(sed -n 's|^AGENT_KERNEL_ARENA_GPU_LEASE_OWNER=\(.*\)/0$|\1|p' "$TEST_HOME/sharing.args")"
[[ "$sharing_label" == *.???????? ]] || fail "the lease owner name has no per-run suffix: $sharing_label"
[[ "$(sharing_count "aka.run=${sharing_label}")" == 4 ]] || fail "worker labels do not carry the owner's run name"
# When the run ends it looks for containers that still carry its label; none is left here.
[[ "$(cat "$TEST_HOME/sharing-leftover-filter")" == "label=aka.run=${sharing_label}" ]] \
    || fail "the run did not look for containers it left running"
[[ "$(cat "$SHARING_LEASE_PARENT/events")" == sampler-started ]] || fail "the host sampler was not started once"
[[ -z "$(ls -A "$SHARING_LEASE_PARENT" | grep -v '^events$')" ]] || fail "the GPU lease directory was not removed"
grep -q "GPU sharing: 2 agents per GPU, 4 workers" "$TEST_HOME/sharing.err" || fail "GPU sharing was not announced"
# The section alone turns the leases on: one agent per GPU, with the shim, the broker and the sampler.
SHARING_ONE_CONFIG="$TEST_HOME/gpu-sharing-one.yaml"
cp "$DEEPSEEK_CONFIG" "$SHARING_ONE_CONFIG"
printf 'gpu_sharing:\n  agents_per_gpu: 1\n' >> "$SHARING_ONE_CONFIG"
rm -f "$SHARING_LEASE_PARENT/events"
sharing_run "$SHARING_ONE_CONFIG" sharing-one
[[ "$(awk '$0 == "--parallel-worker" {n++} END {print n+0}' "$TEST_HOME/sharing-one.args")" == 2 ]] \
    || fail "one leased agent per GPU did not start one worker per GPU"
[[ "$(grep -c '^AGENT_KERNEL_ARENA_GPU_SHARING=1$' "$TEST_HOME/sharing-one.args")" == 5 ]] \
    || fail "not every container of a leased run was told one agent per GPU"
[[ "$(grep -c ':/etc/ld.so.preload:ro$' "$TEST_HOME/sharing-one.args")" == 2 ]] || fail "leased workers lack the shim"
[[ "$(cat "$SHARING_LEASE_PARENT/events")" == sampler-started ]] || fail "the host sampler was not started for a leased run"
[[ -z "$(ls -A "$SHARING_LEASE_PARENT" | grep -v '^events$')" ]] || fail "the leased run left its lease directory"
# Containers that still carry the run's label when it ends are removed.
rm -f "$SHARING_LEASE_PARENT/events"
SHARING_LEFTOVER="c0ffee0001 c0ffee0002" sharing_run "$SHARING_ONE_CONFIG" sharing-leftover
[[ "$(cat "$SHARING_LEASE_PARENT/events")" == $'sampler-started\nremoved c0ffee0001 c0ffee0002' ]] \
    || fail "containers a GPU-sharing run left running were not removed: $(cat "$SHARING_LEASE_PARENT/events")"
grep -q "GPU sharing: removing 2 container(s) this run left running" "$TEST_HOME/sharing-leftover.err" \
    || fail "removing leftover containers was not announced"
# No gpu_sharing section: nothing of the above.
! grep -q "GPU_SHARING\|aka-gpu\|ld.so.preload\|aka.worker" "$TEST_HOME/deepseek-parallel-run.args" \
    || fail "a run without gpu_sharing received GPU-sharing arguments"
# Refused before any container starts where sharing cannot apply or cannot be enforced.
SHARING_BAD_CONFIG="$TEST_HOME/gpu-sharing-bad.yaml"
cp "$DEEPSEEK_CONFIG" "$SHARING_BAD_CONFIG"
printf 'gpu_sharing:\n  agents_per_gpu: 2\n  pool: node\n' >> "$SHARING_BAD_CONFIG"
if env HOME="$IMAGE_TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" GPU_IDS=0,1 \
    bash "$RUNNER" parallel-run --config_name "$SHARING_BAD_CONFIG" > "$TEST_HOME/sharing-bad.args" 2>&1; then
    fail "an unknown gpu_sharing key was accepted"
fi
! grep -q -- "--parallel-worker" "$TEST_HOME/sharing-bad.args" || fail "workers started despite a bad gpu_sharing section"
if env HOME="$IMAGE_TEST_HOME" AKA_GPU_ARCH=gfx950 AKA_AGENTS=claude_code AKA_NODE_PREFIX="$IMAGE_TEST_PREFIX" GPU_IDS=0,1 \
    AKA_GPU_LEASE_DIR="$SHARING_LEASE_PARENT" \
    bash "$RUNNER" parallel-run --config_name "$SHARING_CONFIG" > "$TEST_HOME/sharing-nosampler.args" 2>&1; then
    fail "GPU sharing started on a host without the kernel's per-process device memory"
fi
! grep -q -- "--parallel-worker" "$TEST_HOME/sharing-nosampler.args" || fail "workers started without a host sampler"

echo "PASS: docker_benchmark runtime, agent-selection, and eval-tool isolation tests"
