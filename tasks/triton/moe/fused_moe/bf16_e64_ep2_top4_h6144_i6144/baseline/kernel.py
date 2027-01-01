# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Routed-expert MoE layer from AITER's Triton MoE kernels, in the arena run() interface.

The layer runs the standard two-stage sequence of a Triton fused-MoE runner on one expert-parallel rank, whose
local routing gives a slot routed to another rank the id num_experts (the task's empty_id):

1. moe_align_block_size: sort the (token, slot) pairs by expert, padded to BLOCK_SIZE_M, over num_experts + 1 ids,
   so the off-rank slots form the last run of blocks; a small Triton kernel gives those blocks the expert id -1, the
   kernels' marker of an expert that is not on the rank (vLLM's expert map gives off-rank experts' blocks the same id);
2. fused_moe_silu: grouped gate/up GEMM with silu(gate) * up fused into the epilogue, over the on-rank blocks only
   (its token-count bound is the on-rank experts' padded rows; the off-rank slots' rows are never read);
3. fused_moe: grouped down GEMM, multiplied by the routing weight of each (token, slot); its expert-parallel path
   writes a zero row for each off-rank slot;
4. reduce_grouped: sum of the top-k expert rows of every token in float32.

The tile configuration is AITER's tuned table for gfx950 bfloat16 MoE
(aiter/ops/triton/configs/moe/gfx950-MOE-DEFAULT.json), selected by the number of
tokens as in get_optimal_moe_config (aiter/ops/triton/utils/moe_config_utils.py).
"""
import torch
import triton
import triton.language as tl

from .moe_align_block_size import moe_align_block_size
from .moe_op import fused_moe
from .moe_op_silu_fused import fused_moe_silu
from .reduce import reduce_grouped

# aiter/ops/triton/utils/moe_config_utils.py
M_THRESHOLD_SMALL = 256
M_THRESHOLD_MEDIUM = 1024

# aiter/ops/triton/configs/moe/gfx950-MOE-DEFAULT.json
GFX950_MOE_DEFAULT = {
    "small_M": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 1,
        "matrix_instr_nonkdim": 16,
        "kpack": 1,
    },
    "medium_M": {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 1,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "kpack": 1,
    },
    "large_M": {
        "BLOCK_SIZE_M": 256,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 2,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 16,
        "kpack": 1,
    },
}


def get_optimal_moe_config(M: int):
    """get_optimal_moe_config for unquantized bfloat16 weights on gfx950."""
    configs = GFX950_MOE_DEFAULT
    if M < M_THRESHOLD_SMALL:
        config = configs["small_M"]
    elif M < M_THRESHOLD_MEDIUM:
        config = configs["medium_M"]
    else:
        config = configs["large_M"]
    return config


@triton.jit
def _mark_off_rank_blocks(expert_ids_ptr, num_blocks, off_rank_id, BLOCK: tl.constexpr):
    """expert_ids[i] = -1 where it is the off-rank id."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_blocks
    expert = tl.load(expert_ids_ptr + offs, mask=mask, other=0)
    tl.store(expert_ids_ptr + offs, tl.where(expert == off_rank_id, -1, expert), mask=mask)


def run(*, hidden_states, w13, w2, topk_weights, topk_ids, out):
    num_tokens, hidden_size = hidden_states.shape
    num_experts, gate_up_size, _ = w13.shape
    top_k = topk_ids.shape[1]
    config = get_optimal_moe_config(num_tokens)

    # Off-rank slots carry the id num_experts: sort over num_experts + 1 ids so that they form the last run.
    sorted_token_ids, expert_ids, num_tokens_post_padded, cumsum = moe_align_block_size(
        topk_ids, config["BLOCK_SIZE_M"], num_experts + 1
    )
    on_rank_post_padded = cumsum[num_experts:num_experts + 1]  # padded rows of the rank's experts
    # off-rank blocks: the kernels' expert-parallel marker -1
    _mark_off_rank_blocks[(triton.cdiv(expert_ids.numel(), 1024),)](expert_ids, expert_ids.numel(), num_experts,
                                                                   BLOCK=1024)

    # Stage 1: [num_tokens * top_k, intermediate] = silu(x @ w1.T) * (x @ w3.T) per on-rank slot.
    intermediate = torch.empty(
        (num_tokens * top_k, gate_up_size // 2), dtype=hidden_states.dtype, device=hidden_states.device
    )
    fused_moe_silu(
        hidden_states, w13, intermediate, None, None, None, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, on_rank_post_padded, False, top_k, tl.bfloat16,
        False, False, False, None, config,
    )

    # Stage 2: [num_tokens, top_k, hidden] = (intermediate @ w2.T) * topk_weights per on-rank slot, zero per
    # off-rank slot.
    expert_out = torch.empty(
        (num_tokens, top_k, hidden_size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    fused_moe(
        intermediate, w2, expert_out, None, None, None, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded, True, 1, tl.bfloat16,
        False, False, False, None, config,
    )

    # Combine: out[t] = sum over the top_k slots, accumulated in float32. The slot axis is the
    # reduction's split axis: x[b, t, :] = expert_out[t, b, :].
    reduce_grouped(expert_out.permute(1, 0, 2), None, out)
