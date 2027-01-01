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
"""LongcatFlashExperts.forward, the experts of LongcatFlashMoE, with fixed shapes.

Ported from huggingface/transformers at e41087b973a6542ad64f341b68ed8991b0318e22:
src/transformers/models/longcat_flash/modeling_longcat_flash.py lines 158-204 (LongcatFlashExperts). Upstream loops
over the experts that received a row (ascending ids): a routed expert (id < num_experts) computes
down_proj(silu(gate) * up) of its rows in bfloat16, a zero-computation expert (num_experts <= id < num_experts + 256)
passes its rows through, and each expert's rows, multiplied by their float32 routing weights and rounded to bfloat16,
are index_add_-ed into a bfloat16 output. This is one expert-parallel rank's view: a slot whose routed expert is on
another rank has the id num_experts + 256 and belongs to no expert of the rank, so it adds nothing.

The loop synchronizes with the host (nonzero, .item(), torch.where), so it cannot be captured in a CUDA graph. Here
the routed experts' rows are sorted by expert and padded to whole blocks of a fixed size, so each block belongs to one
expert, and each product is a torch.bmm of the blocks against their experts' gathered weights. The number of blocks
is fixed by the shapes (the most any routing needs: every slot of every token on one of the rank's routed experts);
blocks past the last expert's and the padding rows of a partial block compute values that are never read. The blocks run a fixed number at a time. Each token's 12 weighted rows (a
routed expert's output or the token's own hidden state, zero for an off-rank slot) are then rounded to bfloat16 and
added in bfloat16 in increasing id, as upstream's index_add_ adds them, a fixed number of tokens at a time.
"""
import torch
import torch.nn.functional as F

NUM_ZERO_EXPERTS = 256  # zero_expert_num: ids num_experts to num_experts + 255; num_experts + 256 is off-rank
CHUNK_BLOCKS = 16  # blocks per step: 16 experts' weights gathered at once (16 x 50.3 MB for gate_up_proj)
COMBINE_TOKENS = 4096  # tokens per chunk of the weighted sum


def _block_size(pairs):
    """Rows per block from the number of (token, expert) pairs: 64 up to 4096 pairs (341 tokens), 256 up to 160000
    (13333 tokens), then 512. Of the powers of two from 32 to 1024, these were the fastest on MI355X at every size
    measured (128 to 20465 tokens)."""
    if pairs <= 4096:
        return 64
    if pairs <= 160000:
        return 256
    return 512


def experts_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, out):
    device = hidden_states.device
    num_routed_experts = gate_up_proj.size(0)
    num_tokens, num_top_k = top_k_index.shape
    hidden_dim = hidden_states.size(-1)

    # Each token's experts in increasing id, the order in which upstream's loop adds their rows
    order = top_k_index.argsort(dim=1)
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
    sorted_row = torch.where(rank < tokens_per_expert[row_expert], first_row[row_expert] + rank, 0)
    selected_token = perm[sorted_row] // num_top_k  # (blocks * block,)
    expert_g = expert_ids_g.long().clamp(max=num_routed_experts - 1)
    padded_row = first_block[expert_g] * block + torch.arange(pairs, device=device) - first_row[expert_g]

    proj_out = torch.empty(num_blocks, block, hidden_dim, device=device, dtype=hidden_states.dtype)
    for start in range(0, num_blocks, CHUNK_BLOCKS):
        stop = min(start + CHUNK_BLOCKS, num_blocks)
        current_state = hidden_states[selected_token[start * block:stop * block]].view(-1, block, hidden_dim)
        gate, up = torch.bmm(current_state, gate_up_proj[block_expert[start:stop]].transpose(-2, -1)).chunk(2, dim=-1)
        del current_state
        current_hidden_states = F.silu(gate) * up
        del gate, up
        torch.bmm(current_hidden_states, down_proj[block_expert[start:stop]].transpose(-2, -1),
                  out=proj_out[start:stop])
        del current_hidden_states
    proj_out = proj_out.view(num_blocks * block, hidden_dim)

    # Back to token order
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(pairs, device=device)
    token_row = padded_row[inv_perm]  # (S,): each pair's row of proj_out (meaningless for zero experts)

    for start in range(0, num_tokens, COMBINE_TOKENS):
        stop = min(start + COMBINE_TOKENS, num_tokens)
        pair = slice(start * num_top_k, stop * num_top_k)
        expert_out = proj_out[token_row[pair]].view(stop - start, num_top_k, hidden_dim)
        identity_out = hidden_states[start:stop].unsqueeze(1)  # identity_expert
        current_hidden_states = torch.where(routed[pair].view(stop - start, num_top_k, 1), expert_out, identity_out)
        # an off-rank slot belongs to no expert of the rank: it adds a zero row (x + 0 = x in bfloat16)
        current_hidden_states = current_hidden_states.masked_fill(
            ~(routed | identity)[pair].view(stop - start, num_top_k, 1), 0.0)
        del expert_out
        current_hidden_states = current_hidden_states * sample_weights[pair].view(stop - start, num_top_k, 1)
        current_hidden_states = current_hidden_states.to(hidden_states.dtype)

        # final_hidden_states = zeros_like(hidden_states), then one bfloat16 index_add_ per expert
        final_hidden_states = out[start:stop]
        final_hidden_states.zero_()
        for k in range(num_top_k):
            final_hidden_states.add_(current_hidden_states[:, k])
    return out


def run(*, hidden_states, w13, w2, topk_weights, topk_ids, out):
    experts_forward(hidden_states, topk_ids, topk_weights, w13, w2, out)
