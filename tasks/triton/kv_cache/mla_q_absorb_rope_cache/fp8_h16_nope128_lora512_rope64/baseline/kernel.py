# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MLA query absorption, RoPE, FP8 query and FP8 latent-cache write, vendored from ROCm/aiter.

Kernels: aiter/ops/triton/_triton_kernels/gemm/batched/
batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py (the batched FP8 GEMM,
the query quantized per row in groups of 128), aiter/ops/triton/_triton_kernels/fusions/
fused_kv_cache.py (_fused_qk_rope_cat_and_cache_mla_kernel, _unit_rope), _triton_kernels/kv_cache.py
(_store_mla_kv_cache, non-shuffled path) and _triton_kernels/rope/rope.py (GPT-J rotation). Launch
code follows the matching wrappers in aiter/ops/triton/gemm/batched/ and aiter/ops/triton/fusions/
fused_kv_cache.py, with the gfx950 N=512, K=128 GEMM config table, as SGLang's rocm_absorb_q_bmm and
forward_absorb_rocm_core call them.
"""
import torch
import triton
import triton.language as tl

HEADS, NOPE, ROPE, RANK = 16, 128, 64, 512
GROUP = 128
FP8_MAX = 448.0

# configs/gemm/gfx950-BATCHED_GEMM-A8W8-A_PER_TOKEN_GROUP_PREQUANT_W_PER_BATCHED_TENSOR_QUANT-N=512-K=128.json
_M_LEQ = (
    (16, dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=4, num_stages=2, waves_per_eu=6,
              matrix_instr_nonkdim=16, cache_modifier=".cg")),
    (256, dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=256, GROUP_SIZE_M=1, num_warps=8, num_stages=1, waves_per_eu=1,
               matrix_instr_nonkdim=32, cache_modifier=".cg")),
)
_ANY = dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=4, num_stages=1, waves_per_eu=6,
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


@triton.jit
def _get_gptj_rotated_x_1D(
    x,
    x_rotated_mask,
    BLOCK_D: tl.constexpr,
    BLOCK_D_HALF: tl.constexpr,
):
    x_rotated = tl.where(x_rotated_mask, x, -x)
    x_rotated = tl.reshape(x_rotated, (BLOCK_D_HALF, 2))
    x_rotated = tl.flip(x_rotated, 1)
    x_rotated = tl.reshape(x_rotated, (BLOCK_D,))
    return x_rotated


@triton.jit
def _unit_rope(
    x_ptrs,
    cos,
    sin,
    d_pe_offs,
    BLOCK_D_pe: tl.constexpr,
    BLOCK_D_HALF_pe: tl.constexpr,
):
    x_pe = tl.load(x_ptrs)
    x_rotated_mask = d_pe_offs % 2 == 0
    x_pe_rotated = _get_gptj_rotated_x_1D(
        x_pe, x_rotated_mask, BLOCK_D_pe, BLOCK_D_HALF_pe
    )
    x_pe = x_pe * cos + x_pe_rotated * sin
    return x_pe


@triton.jit
def _store_mla_kv_cache(
    kv_cache_ptr,
    pid_t_slot,
    pid_hk,
    d_nope_offs,
    d_pe_offs,
    kv_cache_stride_b,
    kv_cache_stride_h,
    kv_cache_stride_d,
    k_nope,
    k_pe,
    BLOCK_D_nope: tl.constexpr,
):
    kv_cache_ptrs = (
        kv_cache_ptr + pid_t_slot * kv_cache_stride_b + pid_hk * kv_cache_stride_h
    )
    kv_cache_nope_offs = d_nope_offs * kv_cache_stride_d
    kv_cache_pe_offs = (d_pe_offs + BLOCK_D_nope) * kv_cache_stride_d
    tl.store(
        kv_cache_ptrs + kv_cache_nope_offs, k_nope.to(kv_cache_ptr.dtype.element_ty)
    )
    tl.store(
        kv_cache_ptrs + kv_cache_pe_offs, k_pe.to(kv_cache_ptr.dtype.element_ty)
    )


@triton.jit
def _fused_qk_rope_cat_and_cache_mla_kernel(
    q_nope_ptr,
    q_pe_ptr,
    k_nope_ptr,
    k_pe_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_pe_out_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    B,
    q_nope_stride_b,
    q_nope_stride_h,
    q_nope_stride_d,
    q_pe_stride_b,
    q_pe_stride_h,
    q_pe_stride_d,
    k_nope_stride_b,
    k_nope_stride_h,
    k_nope_stride_d,
    k_pe_stride_b,
    k_pe_stride_h,
    k_pe_stride_d,
    pos_stride_b,
    cos_stride_b,
    cos_stride_d,
    q_out_stride_b,
    q_out_stride_h,
    q_out_stride_d,
    k_pe_out_stride_b,
    k_pe_out_stride_h,
    k_pe_out_stride_d,
    kv_cache_stride_b,
    kv_cache_stride_h,
    kv_cache_stride_d,
    k_scale_ptr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    BLOCK_D_nope: tl.constexpr,
    BLOCK_D_pe: tl.constexpr,
    BLOCK_D_HALF_pe: tl.constexpr,
):
    pid = tl.program_id(0)

    d_nope_offs = tl.arange(0, BLOCK_D_nope).to(tl.int64)
    d_pe_offs = tl.arange(0, BLOCK_D_pe).to(tl.int64)

    if pid < B * QH:
        # This is a new optimization that prioritized heavy workload WGs first
        pid_hq = pid // B
        pid_b = pid % B

        d_cos_offs = d_pe_offs // 2

        pos = tl.load(pos_ptr + pid_b * pos_stride_b)
        cos_offs = pos * cos_stride_b + d_cos_offs * cos_stride_d
        cos = tl.load(cos_ptr + cos_offs)
        sin = tl.load(sin_ptr + cos_offs)

        q_nope_ptrs = (
            q_nope_ptr
            + pid_b * q_nope_stride_b
            + pid_hq * q_nope_stride_h
            + d_nope_offs * q_nope_stride_d
        )
        q_pe_ptrs = (
            q_pe_ptr
            + pid_b * q_pe_stride_b
            + pid_hq * q_pe_stride_h
            + d_pe_offs * q_pe_stride_d
        )
        q_out_ptrs = q_out_ptr + pid_b * q_out_stride_b + pid_hq * q_out_stride_h
        q_nope = tl.load(q_nope_ptrs)
        q_pe = _unit_rope(
            q_pe_ptrs,
            cos,
            sin,
            d_pe_offs,
            BLOCK_D_pe,
            BLOCK_D_HALF_pe,
        )
        tl.store(
            q_out_ptrs + d_nope_offs * q_out_stride_d,
            q_nope.to(q_out_ptr.dtype.element_ty),
        )
        tl.store(
            q_out_ptrs + (d_pe_offs + BLOCK_D_nope) * q_out_stride_d,
            q_pe.to(q_out_ptr.dtype.element_ty),
        )

        pid_hk = pid_hq
        is_kv = pid_hk < KH
        if is_kv:
            pid_slot = tl.load(slot_mapping_ptr + pid_b).to(tl.int64)
            if pid_slot >= 0:
                k_scale = tl.load(k_scale_ptr)

                k_nope_ptrs = (
                    k_nope_ptr
                    + pid_b * k_nope_stride_b
                    + pid_hk * k_nope_stride_h
                    + d_nope_offs * k_nope_stride_d
                )
                k_pe_ptrs = (
                    k_pe_ptr
                    + pid_b * k_pe_stride_b
                    + pid_hk * k_pe_stride_h
                    + d_pe_offs * k_pe_stride_d
                )
                k_pe_out_ptrs = (
                    k_pe_out_ptr
                    + pid_b * k_pe_out_stride_b
                    + pid_hk * k_pe_out_stride_h
                    + d_pe_offs * k_pe_out_stride_d
                )
                k_nope = tl.load(k_nope_ptrs)
                k_pe = _unit_rope(
                    k_pe_ptrs,
                    cos,
                    sin,
                    d_pe_offs,
                    BLOCK_D_pe,
                    BLOCK_D_HALF_pe,
                )
                tl.store(k_pe_out_ptrs, k_pe.to(k_pe_out_ptr.dtype.element_ty))
                k_scale_rcprl = (1 / k_scale).to(tl.float32)
                k_nope = k_nope.to(tl.float32) * k_scale_rcprl
                k_pe = k_pe.to(tl.float32) * k_scale_rcprl

                _store_mla_kv_cache(
                    kv_cache_ptr,
                    pid_slot,
                    pid_hk,
                    d_nope_offs,
                    d_pe_offs,
                    kv_cache_stride_b,
                    kv_cache_stride_h,
                    kv_cache_stride_d,
                    k_nope,
                    k_pe,
                    BLOCK_D_nope,
                )


def run(*, q, kv_latent, k_rope, w_kc, w_scale, cos, sin, positions, slot_mapping, kv_cache, kv_scale, q_out):
    tokens = q.shape[0]
    q_nope, q_pe = q[..., :NOPE], q[..., NOPE:]

    # rocm_absorb_q_bmm: X is q_nope as (M, B, K) (transpose_bm_in), WQ is w_kc [B, N, K], and the
    # output is (B, M, N).
    absorbed = torch.empty((HEADS, tokens, RANK), dtype=torch.bfloat16, device=q.device)
    wq = w_kc.transpose(1, 2)
    config = _gemm_config(tokens)
    config["BLOCK_SIZE_K"] = GROUP
    config["kpack"] = 1
    grid = (HEADS, triton.cdiv(tokens, config["BLOCK_SIZE_M"]) * triton.cdiv(RANK, config["BLOCK_SIZE_N"]))
    _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kernel[grid](
        q_nope,
        wq,
        absorbed,
        w_scale,
        tokens,
        RANK,
        NOPE,
        q_nope.stride(1),
        q_nope.stride(0),
        q_nope.stride(2),
        wq.stride(0),
        wq.stride(1),
        wq.stride(2),
        absorbed.stride(0),
        absorbed.stride(1),
        absorbed.stride(2),
        DTYPE_MAX=FP8_MAX,
        DTYPE_MIN=-FP8_MAX,
        **config,
    )

    # fused_qk_rope_cat_and_cache_mla with q_nope = the absorbed query as (M, B, N), one latent KV
    # head, a non-shuffled FP8 cache, GPT-J rotation and an FP8 q_out.
    q_nope_out = absorbed.transpose(0, 1)
    k_nope = kv_latent.unsqueeze(1)
    k_pe = k_rope.unsqueeze(1)
    cache = kv_cache.unsqueeze(1)
    k_pe_out = torch.empty((tokens, 1, ROPE), dtype=k_rope.dtype, device=k_rope.device)
    _fused_qk_rope_cat_and_cache_mla_kernel[(tokens * HEADS, 1, 1)](
        q_nope_out,
        q_pe,
        k_nope,
        k_pe,
        positions,
        cos,
        sin,
        q_out,
        k_pe_out,
        cache,
        slot_mapping,
        tokens,
        *q_nope_out.stride(),
        *q_pe.stride(),
        *k_nope.stride(),
        *k_pe.stride(),
        positions.stride(0),
        cos.stride(0),
        cos.stride(-1),
        *q_out.stride(),
        *k_pe_out.stride(),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        k_scale_ptr=kv_scale,
        QH=HEADS,
        KH=1,
        BLOCK_D_nope=RANK,
        BLOCK_D_pe=ROPE,
        BLOCK_D_HALF_pe=ROPE // 2,
        num_warps=1,
    )
