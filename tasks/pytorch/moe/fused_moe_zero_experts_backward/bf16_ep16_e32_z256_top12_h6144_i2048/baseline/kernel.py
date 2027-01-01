# Copyright 2025 Meituan and the HuggingFace Inc. team. All rights reserved.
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
"""Backward of LongcatFlashExperts, the experts of LongcatFlashMoE, as autograd takes it, with fixed shapes.

Ported from huggingface/transformers at e41087b973a6542ad64f341b68ed8991b0318e22:
src/transformers/models/longcat_flash/modeling_longcat_flash.py lines 158-204 (LongcatFlashExperts). Upstream's forward
loops over the experts that received a row (ascending ids): a routed expert (id < num_experts) computes
down_proj(silu(gate) * up) of its rows in bfloat16, a zero-computation expert (num_experts <= id < num_experts + 256)
passes its rows through, and each expert's rows, multiplied by their float32 routing weights and rounded to bfloat16,
are index_add_-ed into a bfloat16 output. This is one expert-parallel rank's view: a slot whose routed expert is on
another rank has the id num_experts + 256 and belongs to no expert of the rank: it adds nothing and gets zero
gradients.

Nothing the forward saved is given, so the forward is recomputed, as activation recomputation does, and the backward
autograd takes through that loop is written out node by node with its dtypes and rounding points:
- index_add_ and the cast to bfloat16 hand each pair's row its token's grad_out, carried in float32; the routing
  weight's gradient is the float32 product with the row (the down product's bfloat16 output, or the hidden state for a
  zero-computation expert) summed over the hidden dimension, and the row's gradient is the float32 product with the
  routing weight rounded to bfloat16;
- each product's input gradient is a bfloat16 matrix product, and its weight gradient one per-expert product over all
  of the expert's rows, rounded once to bfloat16;
- SiLU-and-mul's backward is taken by torch.autograd.grad (PyTorch's own mul and silu_backward);
- the hidden states' gradient sums the per-expert gradients of hidden_states[token_idx] in bfloat16 in the order
  autograd runs the experts' backward: decreasing expert id (the last expert of the loop first).

The loop synchronizes with the host (nonzero, .item(), torch.where per expert), so it cannot be captured in a CUDA
graph. As in the forward task's port, the routed experts' (token, expert) pairs are sorted by expert and padded to
whole blocks of a fixed size, so each block belongs to one expert, and each product is a torch.bmm of the blocks
against their experts' gathered weights. The number of blocks is fixed by the shapes (the most any routing needs:
every slot of every token on one of the rank's routed experts);
padding rows get a zero routing weight, so no gradient flows through them, and blocks past the last expert's compute
values that are never read. The blocks run a fixed number at a time. A weight gradient is one float32 torch.bmm per
block, added into a float32 accumulator per expert, one block at a time in block order, and rounded once to bfloat16:
the rounding point of upstream's per-expert product. Each token's 12 row gradients are then added in bfloat16 in
decreasing expert id, a fixed number of tokens at a time.
"""
import torch
import torch.nn.functional as F

NUM_ZERO_EXPERTS = 256  # zero_expert_num: ids num_experts to num_experts + 255; num_experts + 256 is off-rank
CHUNK_BLOCKS = 16  # blocks per step
COMBINE_TOKENS = 2048  # tokens per chunk of the hidden states' gradient


def _block_size(pairs):
    """Rows per block from the number of (token, expert) pairs: the power of two nearest 6 sqrt(pairs), 64 to 4096
    (256 at 128 tokens, 1024 at 4093, 4096 from 32768). On MI355X it was the fastest of the powers of two from 64 to
    4096, or within 1% of it, at every timed size (128 to 32768 tokens)."""
    block = 64
    while block < 4096 and 2 * block * block < 36 * pairs:
        block *= 2
    return block


def experts_backward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, grad_output,
                     grad_hidden_states, grad_gate_up_proj, grad_down_proj, grad_top_k_weights):
    device = hidden_states.device
    num_routed_experts = gate_up_proj.size(0)
    num_tokens, num_top_k = top_k_index.shape
    hidden_dim = hidden_states.size(-1)

    # Each token's experts in decreasing id, the order in which autograd adds their gradients for hidden_states
    order = top_k_index.argsort(dim=1, descending=True)
    expert_ids = top_k_index.gather(1, order).reshape(-1)  # (S,), S = num_tokens * num_top_k
    sample_weights = top_k_weights.gather(1, order).reshape(-1)  # (S,)
    routed = expert_ids < num_routed_experts  # zero-computation experts have the ids from num_routed_experts up
    identity = (expert_ids >= num_routed_experts) & (expert_ids < num_routed_experts + NUM_ZERO_EXPERTS)

    # The pairs sorted by expert: the routed experts' first, then the zero-computation experts'
    expert_ids_g, perm = torch.sort(expert_ids)
    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=num_routed_experts, min=0, max=num_routed_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    # Block layout of the routed experts' sorted rows
    pairs = expert_ids.numel()
    block = _block_size(pairs)
    num_blocks = (pairs + min(num_routed_experts, pairs) * (block - 1)) // block
    blocks_per_expert = (tokens_per_expert + block - 1) // block
    block_end = torch.cumsum(blocks_per_expert, dim=0, dtype=torch.int32)
    first_block = (block_end - blocks_per_expert).long()
    first_row = (offsets - tokens_per_expert).long()
    block_expert = torch.searchsorted(
        block_end, torch.arange(num_blocks, device=device, dtype=torch.int32), right=True
    ).clamp_(max=num_routed_experts - 1)  # (blocks,)
    row_expert = block_expert.repeat_interleave(block)
    rank = torch.arange(num_blocks * block, device=device) - first_block[row_expert] * block
    is_pair_row = rank < tokens_per_expert[row_expert]
    pair_g = perm[torch.where(is_pair_row, first_row[row_expert] + rank, 0)]  # (blocks * block,)
    selected_token = pair_g // num_top_k
    sample_weights_g = torch.where(is_pair_row, sample_weights[pair_g], 0.0).view(num_blocks, block, 1)
    expert_g = expert_ids_g.long().clamp(max=num_routed_experts - 1)
    padded_row = first_block[expert_g] * block + torch.arange(pairs, device=device) - first_row[expert_g]
    del row_expert, rank, is_pair_row, pair_g

    grad_gate_up_proj_acc = torch.zeros(grad_gate_up_proj.shape, device=device, dtype=torch.float32)
    grad_down_proj_acc = torch.zeros(grad_down_proj.shape, device=device, dtype=torch.float32)
    grad_selected = torch.empty(num_blocks, block, hidden_dim, device=device, dtype=hidden_states.dtype)
    grad_sample_weights_g = torch.empty(num_blocks, block, device=device, dtype=torch.float32)
    for start in range(0, num_blocks, CHUNK_BLOCKS):
        stop = min(start + CHUNK_BLOCKS, num_blocks)
        experts = block_expert[start:stop]
        tokens = selected_token[start * block:stop * block]
        current_state = hidden_states[tokens].view(-1, block, hidden_dim)
        gate_up_proj_g = gate_up_proj[experts]  # (chunk, 2 * intermediate_dim, hidden_dim)
        down_proj_g = down_proj[experts]  # (chunk, hidden_dim, intermediate_dim)

        # --- Recomputed forward: gate/up product, act_fn(gate) * up (recorded for autograd), down product ---
        gate_up = torch.bmm(current_state, gate_up_proj_g.transpose(-2, -1))
        with torch.enable_grad():
            gate_up.requires_grad_()
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = F.silu(gate) * up
        down = torch.bmm(current_hidden_states.detach(), down_proj_g.transpose(-2, -1))

        # --- Backward ---
        # index_add_ and .to(bfloat16): the row receives its token's gradient, in float32 (the routing weights make
        # current_hidden_states * top_k_weights float32)
        grad_weighted = grad_output[tokens].view(-1, block, hidden_dim).float()
        # * top_k_weights: the routing weight's gradient is the float32 product summed over the hidden dimension...
        grad_sample_weights_g[start:stop] = (grad_weighted * down).sum(dim=-1)
        del down
        # ... and the down product's output gradient the float32 product rounded to bfloat16
        grad_down = grad_weighted.mul_(sample_weights_g[start:stop]).to(hidden_states.dtype)
        del grad_weighted

        # F.linear(current_hidden_states, down_proj[e]): input and (per-block, float32) weight gradients
        grad_current_hidden_states = torch.bmm(grad_down, down_proj_g)
        partial = torch.bmm(grad_down.transpose(-2, -1), current_hidden_states.detach(), out_dtype=torch.float32)
        for index in range(stop - start):
            grad_down_proj_acc.index_add_(0, experts[index:index + 1], partial[index:index + 1])
        del grad_down, down_proj_g, partial

        # act_fn(gate) * up: autograd's MulBackward and SiluBackward; chunk's backward concatenates
        (grad_gate_up,) = torch.autograd.grad(current_hidden_states, (gate_up,), grad_current_hidden_states)
        del current_hidden_states, grad_current_hidden_states, gate, up, gate_up

        # F.linear(current_state, gate_up_proj[e]): input and (per-block, float32) weight gradients
        torch.bmm(grad_gate_up, gate_up_proj_g, out=grad_selected[start:stop])
        partial = torch.bmm(grad_gate_up.transpose(-2, -1), current_state, out_dtype=torch.float32)
        for index in range(stop - start):
            grad_gate_up_proj_acc.index_add_(0, experts[index:index + 1], partial[index:index + 1])
        del grad_gate_up, gate_up_proj_g, current_state, partial

    # Each expert's weight gradient, rounded once to bfloat16 (zero for experts without rows)
    grad_gate_up_proj.copy_(grad_gate_up_proj_acc)
    grad_down_proj.copy_(grad_down_proj_acc)
    del grad_gate_up_proj_acc, grad_down_proj_acc

    # Back to token order
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(pairs, device=device)
    token_row = padded_row[inv_perm]  # (S,): each pair's padded row (meaningless for zero experts)
    grad_selected = grad_selected.view(num_blocks * block, hidden_dim)
    grad_sample_weights_g = grad_sample_weights_g.view(-1)

    for start in range(0, num_tokens, COMBINE_TOKENS):
        stop = min(start + COMBINE_TOKENS, num_tokens)
        pair = slice(start * num_top_k, stop * num_top_k)
        is_routed = routed[pair].view(stop - start, num_top_k)
        is_identity = identity[pair].view(stop - start, num_top_k)
        grad_weighted = grad_output[start:stop].float().unsqueeze(1)  # (tokens, 1, hidden_dim)
        # A zero-computation expert's row is hidden_states[token_idx] (identity_expert): its gradient is the
        # weighted row gradient, and its routing weight's gradient the product with the hidden state
        identity_grad = (grad_weighted * sample_weights[pair].view(stop - start, num_top_k, 1)).to(hidden_states.dtype)
        expert_grad = grad_selected[token_row[pair]].view(stop - start, num_top_k, hidden_dim)
        # an off-rank slot belongs to no expert of the rank: its row gradient is zero
        current_grad = torch.where(is_routed.unsqueeze(-1), expert_grad,
                                   torch.where(is_identity.unsqueeze(-1), identity_grad, 0.0))
        del identity_grad, expert_grad
        identity_weight_grad = (grad_weighted * hidden_states[start:stop].unsqueeze(1)).sum(dim=-1)
        weight_grad = torch.where(is_routed, grad_sample_weights_g[token_row[pair]].view(stop - start, num_top_k),
                                  torch.where(is_identity, identity_weight_grad, 0.0))
        grad_top_k_weights[start:stop].scatter_(1, order[start:stop], weight_grad)
        del grad_weighted

        # hidden_states[token_idx] per expert: autograd adds the experts' gradients in bfloat16, the highest id first
        final_grad = grad_hidden_states[start:stop]
        final_grad.copy_(current_grad[:, 0])
        for k in range(1, num_top_k):
            final_grad.add_(current_grad[:, k])
    return grad_hidden_states, grad_gate_up_proj, grad_down_proj, grad_top_k_weights


def run(*, hidden_states, w13, w2, topk_weights, topk_ids, grad_out, grad_hidden_states, grad_w13, grad_w2,
        grad_topk_weights):
    experts_backward(hidden_states, topk_ids, topk_weights, w13, w2, grad_out, grad_hidden_states, grad_w13, grad_w2,
                     grad_topk_weights)
