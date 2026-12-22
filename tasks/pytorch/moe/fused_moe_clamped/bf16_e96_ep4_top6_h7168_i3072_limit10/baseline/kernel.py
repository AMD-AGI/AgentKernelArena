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
"""DeepseekV4Experts.forward on one expert-parallel rank as Transformers runs it by default: grouped_mm_experts_forward
with the class's own clamped SwiGLU gate and its expert-parallel off-rank handling.

Ported from huggingface/transformers at e41087b973a6542ad64f341b68ed8991b0318e22:
src/transformers/integrations/moe.py lines 424-537 (grouped_mm_experts_forward) and 386-421 (_grouped_linear), with
the DeepseekV4Experts configuration of src/transformers/models/deepseek_v4/modeling_deepseek_v4.py lines 1036-1074 (gate
and up concatenated, not transposed, no bias, no post-expert norm) and its _apply_gate (lines 1067-1074: SiLU after the
clamp at swiglu_limit 10), at the per-rank expert count of 4-way expert parallelism (96 experts). Slots routed to other
ranks carry the id num_experts: the sort puts them after every expert's rows and histc leaves them out of the
per-expert counts, so they enter no product, and their rows are zero (upstream masks them to zero).

torch._grouped_mm on ROCm copies its offsets to the host and runs one matrix product per expert, so it cannot be
captured in a CUDA graph. Here each grouped product is a torch.bmm over fixed-size blocks of the sorted rows: every
expert's rows are padded to whole blocks, so each block belongs to one expert and is multiplied by that expert's
weights. The number of blocks is fixed by the shapes (the most any routing needs, every slot on the rank); blocks past
the last expert's and the padding rows of a partial block compute values that are never read, and an off-rank slot
reads a zero row. The blocks run a fixed number at a time and the weighted sum a fixed number of tokens at a time, so
the gathered weights and float32 rows stay a few GB.
"""
import torch
import torch.nn.functional as F

SWIGLU_LIMIT = 10.0  # DeepseekV4Experts.limit (config.swiglu_limit)
CHUNK_BLOCKS = 16  # blocks per step: 16 experts' weights gathered at once (16 x 88.1 MB for gate_up_proj)
COMBINE_TOKENS = 16384  # tokens per chunk of the weighted sum


def _block_size(pairs):
    """Rows per block: the power of two nearest sqrt(2 * pairs) on a log scale, 16 to 4096; of two equally near, the
    larger below 256 rows and the smaller from 256."""
    block = 16
    while block < 4096 and (block * block < pairs or (block * block == pairs and block < 256)):
        block *= 2
    return block


def _grouped_linear(input, weight, block_expert, out=None):
    """(blocks, block, input_dim) @ grouped (num_experts, output_dim, input_dim).T -> (blocks, block, output_dim)."""
    return torch.bmm(input, weight[block_expert].transpose(-2, -1), out=out)


def _apply_gate(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)  # (blocks, block, intermediate_dim)
    gate = gate.clamp(max=SWIGLU_LIMIT)
    up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return F.silu(gate) * up  # (blocks, block, intermediate_dim)


def grouped_mm_experts_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, out):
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
    sorted_row = torch.where(rank < tokens_per_expert[row_expert], first_row[row_expert] + rank, 0)
    selected_token = perm[sorted_row] // num_top_k  # (blocks * block,)
    # The padded row of each sorted slot; an off-rank slot reads row num_blocks * block, which stays zero
    on_rank = expert_ids_g < num_experts
    expert_ids_g = expert_ids_g.clamp(max=num_experts - 1).long()
    padded_row = torch.where(
        on_rank, first_block[expert_ids_g] * block + torch.arange(pairs, device=device) - first_row[expert_ids_g],
        num_blocks * block)
    del row_expert, rank, sorted_row, on_rank

    proj_out = torch.empty(num_blocks * block + 1, hidden_dim, device=device, dtype=hidden_states.dtype)
    proj_out[-1].zero_()
    for start in range(0, num_blocks, CHUNK_BLOCKS):
        stop = min(start + CHUNK_BLOCKS, num_blocks)
        selected_hidden_states_g = hidden_states[selected_token[start * block:stop * block]].view(-1, block, hidden_dim)

        # --- Up projection per expert (grouped) ---
        gate_up_out = _grouped_linear(selected_hidden_states_g, gate_up_proj, block_expert[start:stop])
        del selected_hidden_states_g

        # Apply gating
        gate_up_out = _apply_gate(gate_up_out)  # (blocks, block, intermediate_dim)

        # --- Down projection per expert (grouped) ---
        _grouped_linear(gate_up_out, down_proj, block_expert[start:stop],
                        out=proj_out[start * block:stop * block].view(-1, block, hidden_dim))
        del gate_up_out

    # Restore original order
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    token_row = padded_row[inv_perm]  # (S,): the padded row of each slot, in token order

    for start in range(0, num_tokens, COMBINE_TOKENS):
        stop = min(start + COMBINE_TOKENS, num_tokens)
        pair = slice(start * num_top_k, stop * num_top_k)

        # Apply routing weights (an off-rank slot's row is zero)
        weighted_out = proj_out[token_row[pair]] * sample_weights[pair].unsqueeze(-1)  # (pairs, hidden_dim)

        # Accumulate results using deterministic reshape+sum instead of index_add_
        out[start:stop] = weighted_out.view(stop - start, num_top_k, hidden_dim).sum(dim=1)
    return out


def run(*, hidden_states, w13, w2, topk_weights, topk_ids, out):
    grouped_mm_experts_forward(hidden_states, topk_ids, topk_weights, w13, w2, out)
