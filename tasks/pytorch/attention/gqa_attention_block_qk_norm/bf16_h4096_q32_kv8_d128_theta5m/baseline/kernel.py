# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
# Qwen3VLTextAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3_vl/modeling_qwen3_vl.py lines 496-535 (with its decorator), as a training step runs it
# (no cache, no attention mask, dropout 0, the default "sdpa" attention implementation), with the helpers it calls:
# rotate_half (lines 182-186), apply_rotary_pos_emb (lines 438-461 with its decorator; the Hub-kernel decorator falls
# back to this function), Qwen3VLTextRMSNorm.forward (lines 427-432) as a function, and sdpa_attention_forward of
# src/transformers/integrations/sdpa_attention.py (lines 94-197) on its path for this call: GQA inside SDPA
# (use_gqa_in_sdpa, lines 42-51: no mask and head_dim <= 256), causal for more than one query. The module's parameters
# are passed in, its configuration (Qwen3-VL-8B's text_config) is written as constants and nn.Linear calls are
# F.linear. run() writes the result into the preallocated output.
import torch
import torch.nn.functional as F

HEAD_DIM = 128
SCALING = HEAD_DIM ** -0.5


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


def rms_norm(hidden_states, weight, variance_epsilon):
    """Qwen3VLTextRMSNorm.forward."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    return weight * hidden_states.to(input_dtype)


def sdpa_attention_forward(query, key, value, scaling):
    """sdpa_attention_forward without a mask, cache or dropout, the key/value groups handled by SDPA."""
    q_length = query.shape[2]
    is_causal = q_length > 1
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        scale=scaling,
        is_causal=is_causal,
        enable_gqa=True,
    )
    attn_output = attn_output.reshape(attn_output.shape[0], -1, q_length, value.shape[-1])
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
        k_norm_weight, epsilon, out):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    query_states = rms_norm(F.linear(hidden_states, q_proj_weight).view(hidden_shape), q_norm_weight,
                            epsilon).transpose(1, 2)
    key_states = rms_norm(F.linear(hidden_states, k_proj_weight).view(hidden_shape), k_norm_weight,
                          epsilon).transpose(1, 2)
    value_states = F.linear(hidden_states, v_proj_weight).view(hidden_shape).transpose(1, 2)

    # position_embeddings: Qwen3VLTextModel passes [batch, seq_len, head_dim] with the same rows for every text
    # sequence; the [seq_len, head_dim] tables with a leading axis of 1 broadcast to it.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, SCALING)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    out.copy_(F.linear(attn_output, o_proj_weight))
