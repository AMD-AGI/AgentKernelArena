# Copyright 2025 the MiniMax AI Team and HuggingFace Team. All rights reserved.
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
# MiniMaxM2Attention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/minimax_m2/modeling_minimax_m2.py lines 295-338 (with its decorator; the class at 276-338), as
# a training step runs it (no cache, no attention mask, dropout 0, the default "sdpa" attention implementation), with
# the helpers it calls: rotate_half (lines 269-273), apply_rotary_pos_emb (lines 233-266), MiniMaxM2RMSNorm.forward
# (lines 137-142) as a function, and sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py (lines
# 94-197) on its path for this call: GQA inside SDPA (use_gqa_in_sdpa, lines 42-51: no mask and head_dim <= 256), causal
# for more than one query. The module's parameters are passed in, its configuration (MiniMax-M2.7) is written as
# constants and nn.Linear calls are F.linear. run() takes the backward with torch.autograd.grad through that forward up
# to the attention output; the output projection's gradients are written out as F.linear's backward computes them (its
# forward output is not computed). The gradients go into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 128
SCALING = HEAD_DIM ** -0.5
RMS_NORM_EPS = 1e-06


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


def rms_norm(hidden_states, weight, variance_epsilon):
    """MiniMaxM2RMSNorm.forward."""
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


def minimax_m2_attention(hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight,
                         k_norm_weight):
    """MiniMaxM2Attention.forward on the training path, up to the output projection's input."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    # The norms span all heads of a token (q_norm over 6144 channels, k_norm over 1024), before the split into heads.
    query_states = rms_norm(F.linear(hidden_states, q_proj_weight), q_norm_weight, RMS_NORM_EPS)
    key_states = rms_norm(F.linear(hidden_states, k_proj_weight), k_norm_weight, RMS_NORM_EPS)
    value_states = F.linear(hidden_states, v_proj_weight)

    query_states = query_states.view(hidden_shape).transpose(1, 2)
    key_states = key_states.view(hidden_shape).transpose(1, 2)
    value_states = value_states.view(hidden_shape).transpose(1, 2)

    # position_embeddings as MiniMaxM2Model passes them: [1, seq_len, rotary_dim], shared by the batch.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, SCALING)

    return attn_output.reshape(*input_shape, -1).contiguous()


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
        k_norm_weight, grad_out, grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
        grad_o_proj_weight, grad_q_norm_weight, grad_k_norm_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight, k_norm_weight)]
        x, w_q, w_k, w_v, g_q, g_k = leaves
        attn_output = minimax_m2_attention(x, cos, sin, w_q, w_k, w_v, g_q, g_k)
    # The output projection's gradients, as F.linear's backward takes them: with respect to its input, the attention
    # output, and over the flattened tokens with respect to its weight.
    grad_attn_output = torch.matmul(grad_out, o_proj_weight)
    attn_2d = attn_output.detach().reshape(-1, attn_output.shape[-1])
    grad_w_o = torch.mm(grad_out.reshape(-1, grad_out.shape[-1]).t(), attn_2d)
    gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
                    grad_q_norm_weight, grad_k_norm_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
    grad_o_proj_weight.copy_(grad_w_o)
