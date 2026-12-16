# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MLA absorbed value projection (latent -> V per head), vendored from ROCm/aiter.

Kernel: aiter/ops/triton/_triton_kernels/gemm/batched/
batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py (the batched FP8 GEMM,
the latent quantized per row in groups of 128). Launch code follows the wrapper in
aiter/ops/triton/gemm/batched/, with the default gfx950 config table (AITER has no N=256, K=512
table), as SGLang's rocm_absorb_v_bmm calls it.
"""
import triton
import triton.language as tl

GROUP = 128
FP8_MAX = 448.0

# configs/gemm/gfx950-BATCHED_GEMM-A8W8-A_PER_TOKEN_GROUP_PREQUANT_W_PER_BATCHED_TENSOR_QUANT.json
_M_LEQ = (
    (16, dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=8, num_stages=2, waves_per_eu=2,
              matrix_instr_nonkdim=16, cache_modifier=".cg")),
    (32, dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=8, num_stages=2, waves_per_eu=2,
              matrix_instr_nonkdim=16, cache_modifier=".cg")),
    (256, dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=256, GROUP_SIZE_M=1, num_warps=8, num_stages=2, waves_per_eu=1,
               matrix_instr_nonkdim=16, cache_modifier=".cg")),
)
_ANY = dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=8, num_stages=2, waves_per_eu=2,
            matrix_instr_nonkdim=16, cache_modifier=".cg")


def _gemm_config(m):
    for bound, config in _M_LEQ:
        if m <= bound:
            return dict(config)
    return dict(_ANY)


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
        "EVEN_MN": lambda args: (args["M"] % args["BLOCK_SIZE_M"] == 0)
        and (args["N"] % args["BLOCK_SIZE_N"] == 0),
    }
)
@triton.jit(do_not_specialize=["M", "N"])
def _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    M,
    N,
    K,
    stride_in_ab,
    stride_in_am,
    stride_in_ak,
    stride_in_bb,
    stride_in_bk,
    stride_in_bn,
    stride_in_cb,
    stride_in_cm,
    stride_in_cn,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    stride_ab = tl.cast(stride_in_ab, tl.int64)
    stride_am = tl.cast(stride_in_am, tl.int64)
    stride_ak = tl.cast(stride_in_ak, tl.int64)
    stride_bb = tl.cast(stride_in_bb, tl.int64)
    stride_bk = tl.cast(stride_in_bk, tl.int64)
    stride_bn = tl.cast(stride_in_bn, tl.int64)
    stride_cb = tl.cast(stride_in_cb, tl.int64)
    stride_cm = tl.cast(stride_in_cm, tl.int64)
    stride_cn = tl.cast(stride_in_cn, tl.int64)

    tl.assume(stride_ab > 0)
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bb > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cb > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    batch_id = tl.program_id(axis=0)
    pid = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    batch_id = tl.cast(batch_id, tl.int64)
    pid_m = tl.cast(pid_m, tl.int64)
    pid_n = tl.cast(pid_n, tl.int64)

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(batch_id >= 0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if EVEN_MN:
        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    else:
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    a_ptrs = a_ptr + (
        batch_id * stride_ab
        + offs_am[:, None] * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (
        batch_id * stride_bb
        + offs_k[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    one_over_DTYPE_MAX = 1.0 / DTYPE_MAX
    b_scale = tl.load(b_scale_ptr)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, cache_modifier=cache_modifier)
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        m = tl.maximum(tl.max(tl.abs(a), axis=-1), 1e-10)[:, None]
        a_scale = m.to(tl.float32) * one_over_DTYPE_MAX
        a_scale_recip = 1.0 / a_scale
        a = tl.clamp(a * a_scale_recip, DTYPE_MIN, DTYPE_MAX).to(b_ptr.dtype.element_ty)

        accumulator += tl.dot(a, b) * a_scale

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    accumulator *= b_scale

    c = accumulator.to(c_ptr.type.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = (
        c_ptr
        + stride_cb * batch_id
        + stride_cm * offs_cm[:, None]
        + stride_cn * offs_cn[None, :]
    )
    if EVEN_MN:
        tl.store(c_ptrs, c)
    else:
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def run(*, latent, w_vc, w_scale, out):
    tokens, heads, rank = latent.shape
    v_dim = w_vc.shape[1]
    # rocm_absorb_v_bmm: X is the latent as (M, B, K) (transpose_bm_in), WQ is w_vc [B, N, K], and the
    # output is written token-major as (M, B, N) (transpose_bm) so flattening heads is free.
    wq = w_vc.transpose(1, 2)
    config = _gemm_config(tokens)
    config["BLOCK_SIZE_K"] = GROUP
    config["kpack"] = 1
    grid = (heads, triton.cdiv(tokens, config["BLOCK_SIZE_M"]) * triton.cdiv(v_dim, config["BLOCK_SIZE_N"]))
    _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kernel[grid](
        latent,
        wq,
        out,
        w_scale,
        tokens,
        v_dim,
        rank,
        latent.stride(1),
        latent.stride(0),
        latent.stride(2),
        wq.stride(0),
        wq.stride(1),
        wq.stride(2),
        out.stride(1),
        out.stride(0),
        out.stride(2),
        DTYPE_MAX=FP8_MAX,
        DTYPE_MIN=-FP8_MAX,
        **config,
    )
