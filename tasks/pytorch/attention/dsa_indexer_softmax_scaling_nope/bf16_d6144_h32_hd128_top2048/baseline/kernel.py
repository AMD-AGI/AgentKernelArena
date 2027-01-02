# Copyright 2026 HuggingFace Inc. team. All rights reserved.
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
# MistralLarge4TextIndexer.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/mistral_large4/modeling_mistral_large4.py lines 211-275, with
# MistralLarge4TextSoftmaxScaling.forward (134-141), for a NoPE layer (use_rope 0: the rotation, lines 250-255, does not
# run, and the position_embeddings the layer receives are not read) on its training path (no cache) with Mistral Large
# 4's configuration (32 heads of 128, index_topk 2048) as constants and the module's parameters as arguments (nn.Linear
# is F.linear, nn.LayerNorm(eps=1e-6) is F.layer_norm). The attention mask is the boolean causal mask that
# create_causal_mask passes in training with the default sdpa attention (MistralLarge4TextAttention hands the indexer
# attention_mask[:, 0]). run() calls the module one sequence at a time, which bounds its [batch, seq_len, 32, seq_len]
# float32 score tensor to one sequence, sets the rows of queries below position 2048 to 0 .. min(2048, seq_len) - 1 (the
# task's filler; the module's top-k completes them with masked keys, any of them when seq_len > 2048), and writes the
# indices into the preallocated output.
import torch
import torch.nn.functional as F

N_HEADS = 32
HEAD_DIM = 128
INDEX_TOPK = 2048
SOFTMAX_SCALE = HEAD_DIM ** -0.5


def softmax_scaling(query_states, position_ids, scale, bias, head_dim_first):
    """MistralLarge4TextSoftmaxScaling.forward."""
    log_pos = (position_ids + 1).float().log()  # convert to float to avoid overflow
    log_pos, scale, bias = (x.to(query_states.dtype) for x in (log_pos, scale, bias))
    if head_dim_first:
        scale = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
    else:
        scale = scale[None, None, :] * log_pos[:, :, None] + bias[None, None, :]
    return query_states * scale.unsqueeze(-1)


@torch.no_grad()
def indexer_forward(hidden_states, attention_mask, position_ids, q_input_norm_weight,
                    q_input_norm_bias, wq_b_weight, softmax_scaling_scale, softmax_scaling_bias, wk_weight,
                    k_norm_weight, k_norm_bias, weights_proj_weight):
    batch_size, seq_len, _ = hidden_states.shape

    # The indexer queries are derived directly from the hidden states
    q = F.layer_norm(hidden_states, (hidden_states.shape[-1],), q_input_norm_weight, q_input_norm_bias, 1e-6)
    q = F.linear(q, wq_b_weight)  # [B, S, H*D]
    q = q.view(batch_size, seq_len, N_HEADS, HEAD_DIM)  # [B, S, H, D]
    q = softmax_scaling(q, position_ids, softmax_scaling_scale, softmax_scaling_bias, head_dim_first=False)

    # Same for the keys
    k = F.layer_norm(F.linear(hidden_states, wk_weight), (HEAD_DIM,), k_norm_weight, k_norm_bias, 1e-6).unsqueeze(2)

    # No RoPE on this layer
    k = k.squeeze(2)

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


def run(*, hidden_states, q_input_norm_weight, q_input_norm_bias, wq_b_weight, softmax_scaling_scale,
        softmax_scaling_bias, wk_weight, k_norm_weight, k_norm_bias, weights_proj_weight, topk_indices):
    batch, seq_len, _ = hidden_states.shape
    position_ids = torch.arange(seq_len, device=hidden_states.device)[None]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device).tril_().unsqueeze(0)
    topk = topk_indices.shape[-1]
    short = torch.arange(seq_len, device=hidden_states.device)[:, None] < topk
    keep_all = torch.arange(topk, dtype=torch.int32, device=hidden_states.device).expand(seq_len, topk)
    for b in range(batch):
        indices = indexer_forward(hidden_states[b:b + 1], causal, position_ids,
                                  q_input_norm_weight, q_input_norm_bias, wq_b_weight, softmax_scaling_scale,
                                  softmax_scaling_bias, wk_weight, k_norm_weight, k_norm_bias, weights_proj_weight)
        topk_indices[b].copy_(torch.where(short, keep_all, indices[0]))
