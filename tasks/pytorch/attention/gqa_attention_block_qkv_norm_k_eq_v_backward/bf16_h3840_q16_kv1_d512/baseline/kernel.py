# Copyright 2026 the HuggingFace Team. All rights reserved.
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
# Gemma4UnifiedTextAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma4_unified/modeling_gemma4_unified.py lines 380-440 (without its decorator at 379; the
# class at 330-440), in a full_attention layer with attention_k_eq_v (no v_proj: the values are the key projection's
# output) as a training step runs it (no cache, no padding, dropout 0, no shared key/value states, the default "sdpa"
# attention implementation), with the helpers it calls: Gemma4UnifiedRMSNorm.forward (lines 177-181) with its _norm
# (lines 172-175) as a function, rotate_half (lines 255-259), apply_rotary_pos_emb (lines 262-281), and
# sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py (lines 94-197) on its path for this call,
# with repeat_kv (lines 19-28) and use_gqa_in_sdpa (lines 42-51): the head dim of 512 keeps GQA out of SDPA, so the one
# key/value head is repeated for the 16 query heads (pack_gqa, lines 31-39, for a single query, is not reached from 128
# tokens on). Gemma4UnifiedTextModel passes full-attention layers no mask in this setting (create_causal_mask for
# "sdpa" without padding returns None), so SDPA's is_causal applies. The module's parameters are passed in, its
# configuration (Gemma 4 12B, full_attention) is written as constants and nn.Linear calls are F.linear. run()
# recomputes the forward up to the output projection's input and takes the backward with torch.autograd.grad through
# it; the output projection's two gradients are written out as autograd computes them for F.linear
# (grad_out.matmul(o_proj_weight) and grad_out^T mm its input), without its forward output, which the backward does not
# need. The gradients are written into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 512
NUM_KEY_VALUE_GROUPS = 16  # num_attention_heads // num_global_key_value_heads
RMS_NORM_EPS = 1e-6
SCALING = 1.0


def rms_norm(hidden_states, weight=None, eps=RMS_NORM_EPS):
    """Gemma4UnifiedRMSNorm.forward; weight None is with_scale=False (v_norm)."""

    def _norm(hidden_states):
        mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + eps
        # Use torch.pow() (over torch.sqrt() or torch.rsqrt()) to address compiler differences between Torch and JAX
        return hidden_states * torch.pow(mean_squared, -0.5)

    normed_output = _norm(hidden_states.float())
    if weight is not None:
        normed_output = normed_output * weight.float()
    return normed_output.type_as(hidden_states)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def sdpa_attention_forward(query, key, value, scaling):
    """sdpa_attention_forward without a mask, cache, dropout or position bias, for a module with key/value groups and
    a head dim above 256 (use_gqa_in_sdpa is False), for more than one query (pack_gqa is not reached)."""
    q_length = query.shape[2]
    key = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
    value = repeat_kv(value, NUM_KEY_VALUE_GROUPS)
    is_causal = q_length > 1
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        scale=scaling,
        is_causal=is_causal,
    )
    attn_output = attn_output.reshape(attn_output.shape[0], -1, q_length, value.shape[-1])
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def gemma4_unified_text_attention(hidden_states, cos, sin, q_proj_weight, k_proj_weight, q_norm_weight, k_norm_weight):
    """Gemma4UnifiedTextAttention.forward in a full_attention layer with attention_k_eq_v on the training path, up to
    the input of o_proj."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)
    # position_embeddings as Gemma4UnifiedTextModel passes them: [1, seq_len, head_dim], shared by the batch.
    cos, sin = cos[None], sin[None]

    query_states = F.linear(hidden_states, q_proj_weight).view(hidden_shape)
    query_states = rms_norm(query_states, q_norm_weight)
    query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
    query_states = query_states.transpose(1, 2)

    key_states = F.linear(hidden_states, k_proj_weight).view(hidden_shape)
    value_states = key_states  # attention_k_eq_v: the layer has no v_proj

    key_states = rms_norm(key_states, k_norm_weight)
    key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
    key_states = key_states.transpose(1, 2)

    value_states = rms_norm(value_states)
    value_states = value_states.transpose(1, 2)

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, SCALING)

    return attn_output.reshape(*input_shape, -1).contiguous()


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, o_proj_weight, q_norm_weight, k_norm_weight, grad_out,
        grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_o_proj_weight, grad_q_norm_weight,
        grad_k_norm_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, q_norm_weight, k_norm_weight)]
        attn_output = gemma4_unified_text_attention(leaves[0], cos, sin, *leaves[1:])
        # out = F.linear(attn_output, o_proj_weight): the gradients of its input and weight.
        grad_attn_output = grad_out.matmul(o_proj_weight)
        gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
    grad_o_proj_weight.copy_(grad_out_2d.t().mm(attn_output.detach().reshape(-1, o_proj_weight.shape[1])))
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_q_norm_weight, grad_k_norm_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
