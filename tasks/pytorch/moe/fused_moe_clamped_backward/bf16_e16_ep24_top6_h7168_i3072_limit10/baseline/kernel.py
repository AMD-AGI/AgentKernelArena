# Copyright 2025 The HuggingFace Team. All rights reserved.
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Backward of DeepseekV4Experts on one expert-parallel rank, in AllReduceEP's view of the rank (every token's slots,
the off-rank ones marked): autograd through Transformers' default experts implementation, grouped_mm_experts_forward,
with its expert-parallel off-rank handling and DeepseekV4Experts' own gate (the clamped SwiGLU). (Transformers trains
with AllToAllEP, which hands the rank's experts the same on-rank pairs without the off-rank slots.)

Ported from huggingface/transformers at e41087b973a6542ad64f341b68ed8991b0318e22:
src/transformers/integrations/moe.py lines 424-537 (grouped_mm_experts_forward) and 386-421 (_grouped_linear), with
the DeepseekV4Experts configuration of src/transformers/models/deepseek_v4/modeling_deepseek_v4.py lines 1036-1074
(gate and up concatenated, not transposed, no bias, no post-expert norm) and its _apply_gate (lines 1067-1074: the
gate clamped above at swiglu_limit 10, up clamped to [-10, 10], SiLU of the gate times up), which
grouped_mm_experts_forward calls in place of _default_apply_gate, at the per-rank expert count of 24-way expert
parallelism (16 experts). Slots routed to another rank carry the id num_experts: the sort puts them after every
expert's rows and histc leaves them out of the per-expert counts, so they enter no product, and their gradients are
zero (upstream masks their rows to zero).

Nothing the forward saved is given, so the forward is recomputed, as activation recomputation does, and its backward
is written out node by node as autograd runs it on that forward with the task's float32 routing weights, with the same
dtypes and rounding points: the routing weights' product and its gradients in float32, the grouped products'
gradients in bfloat16, autograd's own clamp, SiLU and product backwards, and the hidden states' gradient accumulated
over a token's 6 slots by one index_put_ in bfloat16, in the sorted order.

torch._grouped_mm on ROCm copies its offsets to the host and runs one matrix product per expert, so it cannot be
captured in a CUDA graph. Here each grouped product is a torch.bmm over
fixed-size blocks of the sorted rows: every expert's rows are padded to whole blocks, so each block belongs to one
expert and is multiplied by that expert's weights. The number of blocks is fixed by the shapes (the most any routing
needs, every slot on the rank); padding rows get a zero routing weight, so no gradient flows through them. The blocks
run a fixed number at a time, every step of the backward for each group of blocks. A grouped weight gradient sums one
product per block: those products are kept in float32, summed over each run of one expert's consecutive blocks and
added to that expert's float32 sum, which is rounded once to bfloat16, the rounding point of torch._grouped_mm's
per-expert product.
"""
import torch
import torch.nn.functional as F

CHUNK_BLOCKS = 16  # blocks per step: 16 experts' weights and float32 weight-gradient products at once
SWIGLU_LIMIT = 10.0  # swiglu_limit


def _block_size(pairs):
    """Rows per block: the power of two at or above sqrt(32 * pairs), 64 to 4096 (the fastest on MI355X)."""
    block = 64
    while block * block < 32 * pairs and block < 4096:
        block *= 2
    return block


def _grouped_linear(input, weight):
    """(blocks, block, input_dim) @ per-block (blocks, output_dim, input_dim).T -> (blocks, block, output_dim)."""
    return torch.bmm(input, weight.transpose(-2, -1))


def _accumulate_weight_grad(total, grad_out, input, block_expert):
    """Add each block's grad_out.T @ input, in float32, to its expert's float32 sum total[e]: the blocks' products
    are summed over each run of one expert's consecutive blocks first (a float32 product with the 0/1 matrix of the
    runs, the segment sum of torch.segment_reduce at the memory rate), so every expert is added to once per step."""
    partial = torch.bmm(grad_out.transpose(-2, -1), input, out_dtype=torch.float32)  # (blocks, output, input)
    blocks = block_expert.size(0)
    starts = torch.ones_like(block_expert, dtype=torch.bool)
    starts[1:] = block_expert[1:] != block_expert[:-1]
    run = torch.cumsum(starts, dim=0) - 1  # (blocks,): the run of each block
    member = (torch.arange(blocks, device=run.device).unsqueeze(1) == run).float()  # (runs, blocks)
    run_expert = torch.zeros_like(block_expert).scatter_(0, run, block_expert)
    runs = torch.mm(member, partial.view(blocks, -1)).view_as(partial)  # empty runs are zero
    total.index_add_(0, run_expert, runs)


def _apply_gate(gate_up):
    # DeepseekV4Experts._apply_gate
    gate, up = gate_up.chunk(2, dim=-1)  # (blocks, block, intermediate_dim)
    gate = gate.clamp(max=SWIGLU_LIMIT)
    up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return F.silu(gate) * up  # (blocks, block, intermediate_dim)


def grouped_mm_experts_backward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, grad_output):
    device = hidden_states.device
    num_experts = gate_up_proj.size(0)
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)

    # S is the number of selected tokens-experts pairs (S = num_tokens * num_top_k)
    sample_weights = top_k_weights.reshape(-1)  # (S,)
    expert_ids = top_k_index.reshape(-1)  # (S,)

    # Sort by expert for grouped processing; off-rank slots (id num_experts) go to the tail
    expert_ids_g, perm = torch.sort(expert_ids)

    # Compute offsets for grouped_mm
    # using histc instead of bincount to avoid cuda graph issues; histc(max=num_experts-1) drops the off-rank slots
    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=num_experts, min=0, max=num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    # Block layout of the sorted rows (replaces the offsets argument of torch._grouped_mm)
    pairs = expert_ids.numel()
    block = _block_size(pairs)
    num_blocks = (pairs + min(num_experts, pairs) * (block - 1)) // block
    blocks_per_expert = (tokens_per_expert + block - 1) // block
    block_end = torch.cumsum(blocks_per_expert, dim=0, dtype=torch.int32)
    first_block = (block_end - blocks_per_expert).long()
    first_row = (offsets - tokens_per_expert).long()
    block_expert = torch.searchsorted(
        block_end, torch.arange(num_blocks, device=device, dtype=torch.int32), right=True
    ).clamp_(max=num_experts - 1)  # (blocks,)
    row_expert = block_expert.repeat_interleave(block)
    rank = torch.arange(num_blocks * block, device=device) - first_block[row_expert] * block
    is_pair_row = rank < tokens_per_expert[row_expert]
    pair_g = perm[torch.where(is_pair_row, first_row[row_expert] + rank, 0)]  # (blocks * block,)
    token_g = pair_g // num_top_k
    sample_weights_g = torch.where(is_pair_row, sample_weights[pair_g], 0.0).view(num_blocks, block, 1)
    # The padded row of each sorted slot; an off-rank slot reads row num_blocks * block, which stays zero
    on_rank = expert_ids_g < num_experts
    expert_ids_g = expert_ids_g.clamp(max=num_experts - 1).long()
    padded_row = torch.where(
        on_rank, first_block[expert_ids_g] * block + torch.arange(pairs, device=device) - first_row[expert_ids_g],
        num_blocks * block)
    del row_expert, rank, is_pair_row, pair_g, on_rank

    grad_selected = torch.empty(num_blocks * block + 1, hidden_dim, device=device, dtype=hidden_states.dtype)
    grad_selected[-1].zero_()
    grad_sample_weights_g = torch.zeros(num_blocks * block + 1, device=device, dtype=torch.float32)
    grad_gate_up_proj = torch.zeros(gate_up_proj.shape, device=device, dtype=torch.float32)
    grad_down_proj = torch.zeros(down_proj.shape, device=device, dtype=torch.float32)
    for start in range(0, num_blocks, CHUNK_BLOCKS):
        stop = min(start + CHUNK_BLOCKS, num_blocks)
        rows = slice(start * block, stop * block)
        experts = block_expert[start:stop]
        selected_hidden_states_g = hidden_states[token_g[rows]].view(-1, block, hidden_dim)
        gate_up_proj_g = gate_up_proj[experts]  # (blocks, 2 * intermediate_dim, hidden_dim)
        down_proj_g = down_proj[experts]  # (blocks, hidden_dim, intermediate_dim)

        # --- Recomputed forward: up projection, gating (recorded for autograd), down projection ---
        proj_out = _grouped_linear(selected_hidden_states_g, gate_up_proj_g)  # (blocks, block, 2 * intermediate_dim)
        with torch.enable_grad():
            proj_out.requires_grad_()
            gated = _apply_gate(proj_out)  # (blocks, block, intermediate_dim)
        down_out = _grouped_linear(gated.detach(), down_proj_g)  # (blocks, block, hidden_dim)

        # --- Backward ---
        # final_hidden_states.to(dtype) and the sum over the top-k: every pair's row receives its token's gradient,
        # which autograd carries in float32 (the routing weights make weighted_out float32).
        grad_weighted_out = grad_output[token_g[rows]].view(-1, block, hidden_dim)
        # weighted_out = proj_out * sample_weights_g.unsqueeze(-1): the routing weights' gradient is the float32
        # product summed over the hidden dimension...
        grad_sample_weights_g[rows] = grad_weighted_out.float().mul_(down_out).sum(dim=-1).view(-1)
        del down_out
        # ... and proj_out's is the float32 product rounded to its bfloat16 dtype (computed in float32 in place)
        grad_down_out = grad_weighted_out.mul_(sample_weights_g[start:stop])  # (blocks, block, hidden_dim)
        del grad_weighted_out

        # --- Down projection backward (grouped) ---
        grad_gated = torch.bmm(grad_down_out, down_proj_g)  # (blocks, block, intermediate_dim)
        _accumulate_weight_grad(grad_down_proj, grad_down_out, gated.detach(), experts)
        del grad_down_out, down_proj_g

        # --- Gate backward (autograd's MulBackward, SiluBackward and ClampBackward; chunk's backward concatenates) ---
        (grad_proj_out,) = torch.autograd.grad(gated, (proj_out,), grad_gated)  # (blocks, block, 2 * intermediate_dim)
        del gated, grad_gated, proj_out

        # --- Up projection backward (grouped) ---
        torch.bmm(grad_proj_out, gate_up_proj_g, out=grad_selected[rows].view(-1, block, hidden_dim))
        _accumulate_weight_grad(grad_gate_up_proj, grad_proj_out, selected_hidden_states_g, experts)
        del grad_proj_out, gate_up_proj_g, selected_hidden_states_g

    # hidden_states[perm // num_top_k]: autograd's index backward, an index_put_ that accumulates each token's rows in
    # bfloat16 in the sorted order (the off-rank slots' rows are zero)
    grad_selected_hidden_states_g = grad_selected[padded_row]  # (S, hidden_dim)
    del grad_selected
    grad_hidden_states = torch.zeros_like(hidden_states).index_put_(
        (perm // num_top_k,), grad_selected_hidden_states_g, accumulate=True)
    del grad_selected_hidden_states_g

    # sample_weights[perm]: back to the (token, top-k) order (the off-rank slots' gradients are zero)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    grad_top_k_weights = grad_sample_weights_g[padded_row[inv_perm]].view(num_tokens, num_top_k)

    return grad_hidden_states, grad_gate_up_proj, grad_down_proj, grad_top_k_weights


def run(*, hidden_states, w13, w2, topk_weights, topk_ids, grad_out, grad_hidden_states, grad_w13, grad_w2,
        grad_topk_weights):
    gradients = grouped_mm_experts_backward(hidden_states, topk_ids, topk_weights, w13, w2, grad_out)
    for destination, gradient in zip((grad_hidden_states, grad_w13, grad_w2, grad_topk_weights), gradients):
        destination.copy_(gradient)
