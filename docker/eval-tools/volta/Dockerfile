ARG BASE_IMAGE=lmsysorg/sglang:v0.5.20-rocm10-mi35x@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69
# Keep the native engine build toolchain pinned independently of its runtime.
ARG BUILDER_IMAGE=lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705@sha256:b435b508b5aa696abb25c909341ce73e41574c4271cf716bed72418dcea86b78
FROM ${BUILDER_IMAGE} AS builder
ARG BUILD_JOBS=8

# Volta, the ISA symbolic-execution prover (MIT), built by its own pinned Rust
# toolchain with the lock file of the pinned commit.
ARG VOLTA_REPOSITORY=https://github.com/francois141/revolta
ARG VOLTA_COMMIT=886c9fd117cc2969a8a0709fd2f860dbf8d32f19
ARG RUST_TOOLCHAIN=1.100.0
# The installer is a pinned release checked against its published SHA256;
# rustup then checks every toolchain component against the channel manifest.
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
# Volta's command line prints three witnesses of a failed check and only counts
# the rest; the patch prints every one, so the baseline comparison sees them all.
COPY docker/eval-tools/volta/list-every-witness.patch /build/list-every-witness.patch
RUN curl --proto '=https' --tlsv1.2 -sSf -o /build/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_INIT_SHA256}  /build/rustup-init" | sha256sum -c - \
    && chmod +x /build/rustup-init \
    && /build/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
    && rm /build/rustup-init \
    && git init -q /build/revolta \
    && git -C /build/revolta fetch -q --depth 1 "${VOLTA_REPOSITORY}" "${VOLTA_COMMIT}" \
    && git -C /build/revolta checkout -q FETCH_HEAD \
    && test "$(git -C /build/revolta rev-parse HEAD)" = "${VOLTA_COMMIT}" \
    && git -C /build/revolta apply /build/list-every-witness.patch \
    && ! grep -q "findings.iter().take(3)" /build/revolta/crates/volta_cli/src/output.rs \
    && CARGO_FEATURE_C_NO_TESTS=1 CARGO_BUILD_JOBS="${BUILD_JOBS}" /opt/rust/cargo/bin/cargo install -q --locked \
        --root /opt/volta --path /build/revolta/crates/volta_cli \
    && /opt/volta/bin/volta --help | head -1 | grep -q "^The Volta PTX analysis engine"

FROM ${BASE_IMAGE}

ARG VOLTA_COMMIT=886c9fd117cc2969a8a0709fd2f860dbf8d32f19
LABEL org.opencontainers.image.title="AgentKernelArena Volta ISA verification runtime" \
      org.opencontainers.image.base.digest="sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69" \
      org.opencontainers.image.revision="886c9fd117cc2969a8a0709fd2f860dbf8d32f19"

COPY --from=builder /opt/volta /opt/volta
COPY src/eval_tools /opt/aka-eval-tools/src/eval_tools
COPY src/tools/arena_eval/codeobject.py /opt/aka-eval-tools/src/tools/arena_eval/codeobject.py
RUN /opt/volta/bin/volta --help >/dev/null \
    && test -x /opt/rocm/llvm/bin/llvm-objdump && test -x /opt/rocm/llvm/bin/llvm-readobj \
    && /opt/venv/bin/python -I /opt/aka-eval-tools/src/eval_tools/adapters/aka_v3_entrypoint.py --help >/dev/null

ENV AKA_EVAL_TOOL_FRAMEWORK_ROOT=/opt/aka-eval-tools \
    PYTHONPATH=/opt/aka-eval-tools \
    PATH=/opt/volta/bin:${PATH} \
    AKA_VOLTA_BINARY=/opt/volta/bin/volta \
    AKA_VOLTA_COMMIT=${VOLTA_COMMIT}
