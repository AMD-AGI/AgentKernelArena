# Copyright 2025 The HuggingFace Team. All rights reserved.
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
"""Backward of GptOssExperts as Transformers trains it by default: autograd through grouped_mm_experts_forward.

Ported from huggingface/transformers at e41087b973a6542ad64f341b68ed8991b0318e22:
src/transformers/integrations/moe.py lines 424-537 (grouped_mm_experts_forward) and 386-421 (_grouped_linear), with
the GptOssExperts configuration and gate of src/transformers/models/gpt_oss/modeling_gpt_oss.py lines 68-88 (gate and
up interleaved, transposed weights, biases, the clamped SwiGLU _apply_gate, no post-expert norm) and the expert-parallel
path of grouped_mm_experts_forward (lines 467-470 and 486-517): a slot routed to another rank has the id num_experts,
sorts last, gets no product and zero gradients.

Nothing the forward saved is given, so the forward is recomputed, as activation recomputation does, and its backward
is written out node by node as autograd runs it on that forward with the task's float32 routing weights, with the same
dtypes and rounding points: the routing weights' product and its gradients in float32, the grouped products'
gradients in bfloat16, autograd's own backward of _apply_gate, and the hidden states' gradient accumulated over a
token's 4 experts by index_put_ in bfloat16. One rounding point differs: upstream's per-row bias gather
(gate_up_proj_bias[expert_ids_g]) has an index backward that accumulates every row of an expert into its bias gradient
sequentially in bfloat16, which loses most of the sum at thousands of rows. Here each bias gradient is the float32 sum
of its expert's rows, rounded once to bfloat16, as the broadcast bias add of GptOssExperts.forward computes it.

torch._grouped_mm on ROCm copies its offsets to the host and runs one matrix product per expert, so it cannot be
captured in a CUDA graph. As in the forward task's port, each grouped product is one torch.bmm over fixed-size blocks
of the sorted rows: every expert's rows are padded to whole blocks, so each block belongs to one expert and is
multiplied by that expert's weights. The number of blocks is fixed by the shapes (the most any routing needs); padding
rows get a zero routing weight, so their gradients are zero. The blocks are processed a fixed number at a time, which
bounds the memory of the recomputed forward and its gradients. A grouped weight gradient sums one product per block:
those products are kept in float32 and added per expert (index_put_ with accumulate, in the blocks' order) before the
one rounding to bfloat16 that torch._grouped_mm's per-expert product makes.
"""
import torch

ALPHA = 1.702  # swiglu_alpha of the GPT-OSS config
LIMIT = 7.0  # swiglu_limit of the GPT-OSS config
BLOCKS_PER_PASS = 16  # blocks processed at a time (at most 65536 rows; one weight copy and float32 product each)


def _block_size(pairs):
    """Rows per block: the power of two at or above sqrt(4 * pairs), 16 to 4096 (the fastest on MI355X)."""
    block = 16
    while block * block < 4 * pairs and block < 4096:
        block *= 2
    return block


def _apply_gate(gate_up):
    """GptOssExperts._apply_gate: gate and up interleaved, both clamped, (up + 1) * gate * sigmoid(alpha * gate)."""
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = gate.clamp(min=None, max=LIMIT)
    up = up.clamp(min=-LIMIT, max=LIMIT)
    glu = gate * torch.sigmoid(gate * ALPHA)
    gated_output = (up + 1) * glu
    return gated_output


def grouped_mm_experts_backward(hidden_states, top_k_index, top_k_weights, gate_up_proj, gate_up_proj_bias, down_proj,
                                down_proj_bias, grad_output):
    device = hidden_states.device
    num_experts = gate_up_proj.size(0)
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)

    # S is the number of selected tokens-experts pairs (S = num_tokens * num_top_k)
    sample_weights = top_k_weights.reshape(-1)  # (S,)
    expert_ids = top_k_index.reshape(-1)  # (S,)

    # Sort by expert for grouped processing
    expert_ids_g, perm = torch.sort(expert_ids)

    # Compute offsets for grouped_mm
    # using histc instead of bincount to avoid cuda graph issues
    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=num_experts, min=0, max=num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    # EP sentinel handling: a slot routed to another rank has the id num_experts, which the sort puts last and histc
    # leaves out of tokens_per_expert; its row gets no product, and zero gradients
    sentinel_mask = expert_ids_g >= num_experts
    expert_ids_g.clamp_(max=num_experts - 1)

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
    token_g = (pair_g // num_top_k).view(num_blocks, block)
    sample_weights_g = torch.where(is_pair_row, sample_weights[pair_g], 0.0).view(num_blocks, block, 1)
    expert_blocks = blocks_per_expert.long()
    expert_blocks[-1] += num_blocks - block_end[-1]  # (num_experts,), sums to num_blocks
    expert_ids_g = expert_ids_g.long()
    padded_row = first_block[expert_ids_g] * block + torch.arange(pairs, device=device) - first_row[expert_ids_g]
    padded_row.masked_fill_(sentinel_mask, 0)
    del row_expert, rank, is_pair_row, pair_g

    grad_selected = torch.empty(num_blocks, block, hidden_dim, dtype=hidden_states.dtype, device=device)
    grad_gate_up_proj = torch.zeros(gate_up_proj.shape, dtype=torch.float32, device=device)
    grad_down_proj = torch.zeros(down_proj.shape, dtype=torch.float32, device=device)
    grad_gate_up_bias_g = torch.empty(num_blocks, gate_up_proj.size(-1), dtype=torch.float32, device=device)
    grad_down_bias_g = torch.empty(num_blocks, hidden_dim, dtype=torch.float32, device=device)
    grad_sample_weights_g = torch.empty(num_blocks, block, dtype=torch.float32, device=device)

    for start in range(0, num_blocks, BLOCKS_PER_PASS):
        blocks = slice(start, start + BLOCKS_PER_PASS)
        experts = block_expert[blocks]
        tokens = token_g[blocks]  # (n, block)
        selected_hidden_states_g = hidden_states[tokens]  # (n, block, hidden_dim)
        gate_up_proj_g = gate_up_proj[experts]  # (n, hidden_dim, 2 * intermediate_dim)
        down_proj_g = down_proj[experts]  # (n, intermediate_dim, hidden_dim)

        # --- Recomputed forward: up projection and bias, gating (recorded for autograd), down projection and bias ---
        proj_out = torch.bmm(selected_hidden_states_g, gate_up_proj_g)
        proj_out.add_(gate_up_proj_bias[experts].unsqueeze(1))
        with torch.enable_grad():
            proj_out.requires_grad_()
            gated = _apply_gate(proj_out)  # (n, block, intermediate_dim)
        down_out = torch.bmm(gated.detach(), down_proj_g)
        down_out.add_(down_proj_bias[experts].unsqueeze(1))  # (n, block, hidden_dim)

        # --- Backward ---
        # final_hidden_states.to(dtype) and the sum over the top-k: every pair's row receives its token's gradient,
        # which autograd carries in float32 (the routing weights make weighted_out float32).
        grad_weighted_out = grad_output[tokens]  # (n, block, hidden_dim)
        # weighted_out = proj_out * sample_weights_g.unsqueeze(-1): the routing weights' gradient is the float32
        # product summed over the hidden dimension...
        grad_sample_weights_g[blocks] = grad_weighted_out.float().mul_(down_out).sum(dim=-1)
        del down_out
        # ... and proj_out's is the float32 product rounded to its bfloat16 dtype (computed in float32 in place)
        grad_down_out = grad_weighted_out.mul_(sample_weights_g[blocks])
        del grad_weighted_out

        # --- Down projection and bias backward (grouped) ---
        grad_down_bias_g[blocks] = grad_down_out.sum(dim=1, dtype=torch.float32)
        grad_gated = torch.bmm(grad_down_out, down_proj_g.transpose(-2, -1))  # (n, block, intermediate_dim)
        grad_down_proj.index_put_(
            (experts,), torch.bmm(gated.detach().transpose(-2, -1), grad_down_out, out_dtype=torch.float32),
            accumulate=True)
        del grad_down_out, down_proj_g

        # --- Gating backward (autograd's own: clamps, sigmoid, products; the strided slices' backward interleaves) ---
        (grad_proj_out,) = torch.autograd.grad(gated, (proj_out,), grad_gated)  # (n, block, 2 * intermediate_dim)
        del gated, grad_gated, proj_out

        # --- Up projection and bias backward (grouped) ---
        grad_gate_up_bias_g[blocks] = grad_proj_out.sum(dim=1, dtype=torch.float32)
        torch.bmm(grad_proj_out, gate_up_proj_g.transpose(-2, -1), out=grad_selected[blocks])
        grad_gate_up_proj.index_put_(
            (experts,), torch.bmm(selected_hidden_states_g.transpose(-2, -1), grad_proj_out, out_dtype=torch.float32),
            accumulate=True)
        del grad_proj_out, gate_up_proj_g, selected_hidden_states_g

    # hidden_states[perm // num_top_k]: autograd's index backward, an index_put_ that accumulates each token's rows in
    # bfloat16 in the sorted order
    grad_selected_hidden_states_g = grad_selected.view(-1, hidden_dim)[padded_row]  # (S, hidden_dim)
    grad_selected_hidden_states_g.masked_fill_(sentinel_mask.unsqueeze(-1), 0.0)
    del grad_selected
    grad_hidden_states = torch.zeros_like(hidden_states).index_put_(
        (perm // num_top_k,), grad_selected_hidden_states_g, accumulate=True)
    del grad_selected_hidden_states_g

    # Bias gradients: the float32 sums of each expert's blocks, rounded once
    grad_gate_up_proj_bias = torch.segment_reduce(grad_gate_up_bias_g, "sum", lengths=expert_blocks, axis=0,
                                                  unsafe=True)
    grad_down_proj_bias = torch.segment_reduce(grad_down_bias_g, "sum", lengths=expert_blocks, axis=0, unsafe=True)

    # sample_weights[perm]: back to the (token, top-k) order
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    grad_top_k_weights = grad_sample_weights_g.view(-1)[padded_row[inv_perm]].masked_fill_(
        sentinel_mask[inv_perm], 0.0).view(num_tokens, num_top_k)

    dtype = gate_up_proj.dtype
    return (grad_hidden_states, grad_gate_up_proj.to(dtype), grad_gate_up_proj_bias.to(dtype),
            grad_down_proj.to(dtype), grad_down_proj_bias.to(dtype), grad_top_k_weights)


def run(*, hidden_states, gate_up_proj, gate_up_proj_bias, down_proj, down_proj_bias, topk_weights, topk_ids, grad_out,
        grad_hidden_states, grad_gate_up_proj, grad_gate_up_proj_bias, grad_down_proj, grad_down_proj_bias,
        grad_topk_weights):
    gradients = grouped_mm_experts_backward(hidden_states, topk_ids, topk_weights, gate_up_proj, gate_up_proj_bias,
                                            down_proj, down_proj_bias, grad_out)
    for destination, gradient in zip((grad_hidden_states, grad_gate_up_proj, grad_gate_up_proj_bias, grad_down_proj,
                                      grad_down_proj_bias, grad_topk_weights), gradients):
        destination.copy_(gradient)
