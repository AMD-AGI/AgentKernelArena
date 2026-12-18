ARG BASE_IMAGE=lmsysorg/sglang:v0.5.20-rocm10-mi35x@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69
# Keep the native engine build toolchain pinned independently of its runtime.
ARG BUILDER_IMAGE=lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260705@sha256:b435b508b5aa696abb25c909341ce73e41574c4271cf716bed72418dcea86b78
FROM ${BUILDER_IMAGE} AS builder
ARG BUILD_JOBS=8

ARG ROCJITSU_COMMIT=32557c8c58946a97395922e7b9c69abcb3cff680
ARG GOOGLETEST_COMMIT=b514bdc898e2951020cbdca1304b75f5950d1f59
ARG FLATBUFFERS_COMMIT=595bf0007ab1929570c7671f091313c8fc20644e

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git software-properties-common zlib1g-dev \
    && add-apt-repository -y ppa:ubuntu-toolchain-r/test \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        gcc-13=13.4.0-6ubuntu1~22~ppa2 \
        g++-13=13.4.0-6ubuntu1~22~ppa2 \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN git init /src/rocm-systems \
    && git -C /src/rocm-systems remote add origin https://github.com/ROCm/rocm-systems.git \
    && git -C /src/rocm-systems fetch --depth 1 origin ${ROCJITSU_COMMIT} \
    && git -C /src/rocm-systems checkout --detach FETCH_HEAD \
    && test "$(git -C /src/rocm-systems rev-parse HEAD)" = "${ROCJITSU_COMMIT}" \
    && git init /src/googletest \
    && git -C /src/googletest remote add origin https://github.com/google/googletest.git \
    && git -C /src/googletest fetch --depth 1 origin ${GOOGLETEST_COMMIT} \
    && git -C /src/googletest checkout --detach FETCH_HEAD \
    && git init /src/flatbuffers \
    && git -C /src/flatbuffers remote add origin https://github.com/google/flatbuffers.git \
    && git -C /src/flatbuffers fetch --depth 1 origin ${FLATBUFFERS_COMMIT} \
    && git -C /src/flatbuffers checkout --detach FETCH_HEAD

# The race detector with direct-to-LDS tracking, LDS write-after-write reports
# and register wait checking (configured per run, see AKA_ROCJITSU_CONFIG).
RUN env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH \
    cmake -S /src/rocm-systems/emulation/rocjitsu -B /build/rocjitsu -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=gcc-13 \
        -DCMAKE_CXX_COMPILER=g++-13 \
        -DCMAKE_INSTALL_PREFIX=/opt/rocjitsu \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/src/googletest \
        -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS=/src/flatbuffers \
        -DCMAKE_HIP_ARCHITECTURES=gfx950 \
        -DBUILD_TESTING=OFF \
        -DRJ_INSTALL_TESTS=OFF \
    && env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH \
        cmake --build /build/rocjitsu --parallel "${BUILD_JOBS}" \
    && cmake --install /build/rocjitsu \
    && test -f /opt/rocjitsu/share/rocjitsu/configs/gfx950_mi350x.json \
    && mkdir -p /opt/rocjitsu/runtime \
    && cp -a /usr/lib/x86_64-linux-gnu/libstdc++.so.6* /opt/rocjitsu/runtime/ \
    && cp -a /lib/x86_64-linux-gnu/libgcc_s.so.1 /opt/rocjitsu/runtime/

FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="AgentKernelArena rocJITsu tool runtime" \
      org.opencontainers.image.base.digest="sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69" \
      org.opencontainers.image.revision="32557c8c58946a97395922e7b9c69abcb3cff680"

COPY --from=builder /opt/rocjitsu /opt/rocjitsu
COPY docker/eval-tools/rocjitsu/rocjitsu-wrapper /usr/local/bin/rocjitsu
RUN chmod 0755 /usr/local/bin/rocjitsu \
    && /usr/local/bin/rocjitsu --help >/dev/null

COPY src/eval_tools /opt/aka-eval-tools/src/eval_tools
# The launch-metadata reader the capture lane also uses, for HIP-runtime capsules.
COPY src/tools/arena_eval/codeobject.py /opt/aka-eval-tools/src/tools/arena_eval/codeobject.py
# gfx950 (MI350X) with the race plugin, wait checking and LDS write-after-write
# reports; require_all_plugins fails a run whose detector cannot load. Each
# replay adds its own report directory (aka_v3_entrypoint.race_config).
RUN mkdir -p /opt/rocjitsu/share/aka \
    && /opt/venv/bin/python -I -c "import json, sys; sys.path.insert(0, '/opt/aka-eval-tools'); \
from pathlib import Path; \
from src.eval_tools.adapters.aka_v3_entrypoint import race_config; \
config = race_config(Path('/opt/rocjitsu/share/rocjitsu/configs/gfx950_mi350x.json'), Path('/tmp')); \
config.pop('sinks'); \
Path('/opt/rocjitsu/share/aka/gfx950_race.json').write_text(json.dumps(config, indent=1))" \
    && /opt/venv/bin/python -I \
        /opt/aka-eval-tools/src/eval_tools/adapters/rocjitsu_replay_entrypoint.py \
        --help >/dev/null \
    && /opt/venv/bin/python -I /opt/aka-eval-tools/src/eval_tools/adapters/aka_v3_entrypoint.py --help >/dev/null

ENV AKA_EVAL_TOOL_FRAMEWORK_ROOT=/opt/aka-eval-tools \
    PYTHONPATH=/opt/aka-eval-tools \
    PATH=/opt/rocjitsu/bin:${PATH} \
    AKA_ROCJITSU_BINARY=/usr/local/bin/rocjitsu \
    AKA_ROCJITSU_CONFIG=/opt/rocjitsu/share/aka/gfx950_race.json \
    AKA_ROCJITSU_COMMIT=32557c8c58946a97395922e7b9c69abcb3cff680
