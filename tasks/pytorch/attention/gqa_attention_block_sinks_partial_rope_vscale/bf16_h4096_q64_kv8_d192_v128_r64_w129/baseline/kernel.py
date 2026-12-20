# Copyright 2026 Xiaomi Corporation and the HuggingFace Inc. team. All rights reserved.
# Copyright 2025 HuggingFace Inc. team. All rights reserved. (src/transformers/masking_utils.py)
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
# MiMoV2FlashAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py lines 363-406 (with its decorator; the class at
# 334-406), in a sliding-attention layer as a training step runs it (no cache, no padding, dropout 0, the model's
# default "eager" attention implementation: MiMoV2FlashPreTrainedModel supports neither "sdpa" nor "flex_attention"),
# with the helpers it calls: rotate_half (lines 245-249), apply_rotary_pos_emb (252-285), repeat_kv (288-297) and
# eager_attention_forward (300-331). The attention mask is the one MiMoV2FlashModel builds for sliding-attention layers
# with create_sliding_window_causal_mask for the eager implementation, without padding: eager_mask of
# src/transformers/masking_utils.py (lines 552-618) over sliding_window_causal_mask_function (lines 132-136:
# causal_mask_function, lines 74-78, and sliding_window_overlay, lines 90-99), 0 where a key is visible and the dtype's
# minimum elsewhere. The module's parameters are passed in, its configuration (MiMo-V2-Flash, sliding-attention layer)
# is written as constants, nn.Linear calls are F.linear, and run() writes the result into the preallocated output. To
# bound memory, the attention runs on groups of sequences, or on blocks of queries of one sequence, whose logits hold at
# most 2^30 elements; every query row still spans all keys of its sequence and the sink, as upstream.
import torch
import torch.nn.functional as F

HEAD_DIM = 192  # query and key channels per head
V_HEAD_DIM = 128  # value channels per head
NUM_KEY_VALUE_GROUPS = 8  # num_attention_heads // (2 * num_key_value_heads) in a sliding-attention layer
SCALING = HEAD_DIM ** -0.5
SLIDING_WINDOW = 129  # config.sliding_window_size + 1
V_SCALE = 0.707  # attention_value_scale
LOGIT_ELEMENTS = 2 ** 30  # attention logits per chunk


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(query, key, value, attention_mask, sinks, scaling):
    """eager_attention_forward with dropout 0 (the identity), the module's sinks passed in."""
    key_states = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
    value_states = repeat_kv(value, NUM_KEY_VALUE_GROUPS)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # Key difference from `eager_attention_forward`: optional attention sinks.
    sinks = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
    attn_weights = torch.cat([attn_weights, sinks], dim=-1)

    # Subtract max for BF16/FP16 numerical stability
    attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
    probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)

    probs = probs[..., :-1]  # drop the sink

    attn_weights = probs.to(value_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def sliding_window_causal_mask(length, dtype, device):
    """The eager sliding-window causal mask without padding, [1, 1, length, length]: key kv is visible to query q when
    q - SLIDING_WINDOW < kv <= q."""
    q_idx = torch.arange(length, device=device)[:, None]
    kv_idx = torch.arange(length, device=device)[None, :]
    mask = (kv_idx > q_idx - SLIDING_WINDOW) & (kv_idx <= q_idx)
    min_dtype = torch.finfo(dtype).min
    mask = torch.where(mask, torch.zeros((), device=device, dtype=dtype), min_dtype)
    return mask[None, None]


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, sinks, out):
    input_shape = hidden_states.shape[:-1]
    # Different head dims compared to other attentions
    qk_hidden_shape = (*input_shape, -1, HEAD_DIM)
    v_hidden_shape = (*input_shape, -1, V_HEAD_DIM)
    batch, length = input_shape

    query_states = F.linear(hidden_states, q_proj_weight).view(qk_hidden_shape).transpose(1, 2)
    key_states = F.linear(hidden_states, k_proj_weight).view(qk_hidden_shape).transpose(1, 2)
    # Additional scaling on values.
    value_states = F.linear(hidden_states, v_proj_weight).view(v_hidden_shape).transpose(1, 2) * V_SCALE

    # position_embeddings as MiMoV2FlashModel passes them: [1, seq_len, 64], shared by the batch.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    attention_mask = sliding_window_causal_mask(length, hidden_states.dtype, hidden_states.device)
    heads = query_states.shape[1]
    attn_output = torch.empty(batch, length, heads, V_HEAD_DIM, dtype=hidden_states.dtype,
                              device=hidden_states.device)
    per_sequence = heads * length * (length + 1)
    sequences = max(1, min(batch, LOGIT_ELEMENTS // per_sequence))
    queries = length if sequences > 1 or per_sequence <= LOGIT_ELEMENTS else max(1, LOGIT_ELEMENTS // (heads * (length + 1)))
    for b0 in range(0, batch, sequences):
        b1 = min(b0 + sequences, batch)
        for q0 in range(0, length, queries):
            q1 = min(q0 + queries, length)
            attn_output[b0:b1, q0:q1] = eager_attention_forward(
                query_states[b0:b1, :, q0:q1], key_states[b0:b1], value_states[b0:b1],
                attention_mask[:, :, q0:q1], sinks, SCALING)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    out.copy_(F.linear(attn_output, o_proj_weight))
