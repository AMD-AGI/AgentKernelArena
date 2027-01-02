# Copyright 2025 the HuggingFace Team. All rights reserved.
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
#
# DeepseekV32Indexer.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/deepseek_v32/modeling_deepseek_v32.py lines 178-242, with rotate_half (114-118) and
# apply_rotary_pos_emb (121-144), on its training path (no cache) with DeepSeek-V3.2's configuration (64 heads of 128,
# 64 rotated channels, index_topk 2048) as constants and the module's parameters as arguments (nn.Linear is F.linear,
# nn.LayerNorm(eps=1e-6) is F.layer_norm). The attention mask is the boolean causal mask that create_causal_mask passes
# in training with the default sdpa attention. run() calls the module one sequence at a time, which bounds its [batch,
# seq_len, 64, seq_len] float32 score tensor to one sequence, sets the rows of queries below position 2048 to 0 ..
# min(2048, seq_len) - 1 (the task's filler; the module's top-k completes them with masked keys, any of them when
# seq_len > 2048), and writes the indices into the preallocated output.
import torch
import torch.nn.functional as F

N_HEADS = 64
HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
INDEX_TOPK = 2048
SOFTMAX_SCALE = HEAD_DIM ** -0.5


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


@torch.no_grad()
def indexer_forward(hidden_states, q_resid, position_embeddings, attention_mask, wq_b_weight, wk_weight,
                    k_norm_weight, k_norm_bias, weights_proj_weight):
    batch_size, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    q = F.linear(q_resid, wq_b_weight)  # [B, S, H*D]
    q = q.view(batch_size, seq_len, N_HEADS, HEAD_DIM)  # [B, S, H, D]
    q_rot, q_pass = torch.split(q, [QK_ROPE_HEAD_DIM, HEAD_DIM - QK_ROPE_HEAD_DIM], dim=-1)

    k = F.layer_norm(F.linear(hidden_states, wk_weight), (HEAD_DIM,), k_norm_weight, k_norm_bias, 1e-6).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [QK_ROPE_HEAD_DIM, HEAD_DIM - QK_ROPE_HEAD_DIM], dim=-1)

    # The indexer uses NON-interleaved (half-split) RoPE — unlike the main MLA attention
    q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
    q = torch.cat([q_rot, q_pass], dim=-1)  # [B, S, H, D]
    k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)  # [B, S, D]

    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * SOFTMAX_SCALE
    scores = F.relu(scores)

    # Weight per head and sum across heads: [B, S, 1, H] @ [B, S, H, T] → [B, S, T]
    weights = F.linear(hidden_states.to(weights_proj_weight.dtype), weights_proj_weight).float() * (N_HEADS**-0.5)
    index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

    # Causality needs to be taken into account when computing scores so padding tokens don't affect computation
    if attention_mask.dtype == torch.bool:
        index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
    else:
        index_scores = index_scores + attention_mask

    topk = min(INDEX_TOPK, index_scores.shape[-1])
    return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]


def run(*, hidden_states, q_resid, cos, sin, wq_b_weight, wk_weight, k_norm_weight, k_norm_bias,
        weights_proj_weight, topk_indices):
    batch, seq_len, _ = hidden_states.shape
    position_embeddings = (cos.unsqueeze(0), sin.unsqueeze(0))
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device).tril_().unsqueeze(0)
    topk = topk_indices.shape[-1]
    short = torch.arange(seq_len, device=hidden_states.device)[:, None] < topk
    keep_all = torch.arange(topk, dtype=torch.int32, device=hidden_states.device).expand(seq_len, topk)
    for b in range(batch):
        indices = indexer_forward(hidden_states[b:b + 1], q_resid[b:b + 1], position_embeddings, causal,
                                  wq_b_weight, wk_weight, k_norm_weight, k_norm_bias, weights_proj_weight)
        topk_indices[b].copy_(torch.where(short, keep_all, indices[0]))
