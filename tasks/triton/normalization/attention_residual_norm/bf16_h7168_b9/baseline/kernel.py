# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 attention-residual aggregation on ROCm, vendored from SGLang.

Kernel: python/sglang/kernels/ops/kimi_k3/attn_res_hip.py (_agg_kernel), launched as
attn_res_hip does, with the output RMSNorm always applied. Host glue follows
python/sglang/srt/layers/attn_residual.py (_aggregate_hip); the materialized prefix is written
over prefix_sum instead of a separate buffer.
"""
import triton
import triton.language as tl


@triton.jit
def _agg_kernel(
    prefix_ptr,  # [T, H]
    addend_ptr,  # [T, H]; the pending residual, or prefix_ptr when not HAS_ADD
    prefix_out_ptr,  # [T, H]; materialized prefix, written when HAS_ADD
    bank_ptr,  # [T, NB, H]
    cw_ptr,  # [H] fp32; score_norm weight * score_proj weight
    ow_ptr,  # [H]; out RMSNorm weight
    out_ptr,  # [T, H]
    score_eps,
    out_eps,
    stride_pm,
    stride_am,
    stride_om,
    stride_bm,
    stride_bb,
    stride_o,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NVB: tl.constexpr,
    R_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    WRITE_BANK: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # The prefix row is score row NVB, and the only row that needs writing back.
    row = tl.load(prefix_ptr + t * stride_pm + offs, mask=mask, other=0.0)
    if HAS_ADD:
        # Round to the storage dtype before scoring: downstream readers see
        # these bits, so the score has to as well.
        row = (
            row.to(tl.float32)
            + tl.load(addend_ptr + t * stride_am + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        ).to(prefix_out_ptr.dtype.element_ty)
        tl.store(prefix_out_ptr + t * stride_om + offs, row, mask=mask)
    if WRITE_BANK:
        tl.store(bank_ptr + t * stride_bm + NVB * stride_bb + offs, row, mask=mask)
    pv = row.to(tl.float32)

    cw = tl.load(cw_ptr + offs, mask=mask, other=0.0)
    p_score = tl.sum(pv * cw) / tl.sqrt(tl.sum(pv * pv) / H + score_eps)

    # The whole bank, in registers: every row's load is in flight at once, and
    # the mix below reuses it instead of going back to HBM.
    offs_r = tl.arange(0, R_PAD)
    mask_r = offs_r < NVB
    tile = tl.load(
        bank_ptr + t * stride_bm + offs_r[:, None] * stride_bb + offs[None, :],
        mask=mask_r[:, None] & mask[None, :],
        other=0.0,
    ).to(tl.float32)
    b_score = tl.sum(tile * cw[None, :], axis=1) / tl.sqrt(
        tl.sum(tile * tile, axis=1) / H + score_eps
    )

    m = tl.maximum(tl.max(tl.where(mask_r, b_score, -float("inf"))), p_score)
    b_w = tl.where(mask_r, tl.exp(b_score - m), 0.0)
    p_w = tl.exp(p_score - m)
    inv = 1.0 / (tl.sum(b_w) + p_w)

    acc = pv * (p_w * inv) + tl.sum(b_w[:, None] * inv * tile, axis=0)

    scale = 1.0 / tl.sqrt(tl.sum(acc * acc) / H + out_eps)
    ow = tl.load(ow_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = acc * scale * ow
    tl.store(out_ptr + t * stride_o + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def run(*, prefix_sum, addend, bank, score_weight, output_weight, n_valid, has_addend, write_bank, eps, out):
    tokens, hidden = prefix_sum.shape
    # Triton needs a real pointer for every argument; the flags decide whether
    # these are ever dereferenced.
    addend_arg = addend if has_addend else prefix_sum
    _agg_kernel[(tokens,)](
        prefix_sum,
        addend_arg,
        prefix_sum,
        bank,
        score_weight,
        output_weight,
        out,
        eps,
        eps,
        prefix_sum.stride(0),
        addend_arg.stride(0),
        prefix_sum.stride(0),
        bank.stride(0),
        bank.stride(1),
        out.stride(0),
        H=hidden,
        BLOCK_H=triton.next_power_of_2(hidden),
        NVB=n_valid,
        R_PAD=triton.next_power_of_2(n_valid),
        HAS_ADD=has_addend,
        WRITE_BANK=write_bank,
        num_warps=4,
    )
