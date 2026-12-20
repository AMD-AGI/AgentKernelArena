# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
# Qwen3Attention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3/modeling_qwen3.py lines 233-273, as a training step runs it (no cache, no attention
# mask, dropout 0, the default "sdpa" attention implementation), with the helpers it calls: rotate_half (lines
# 132-136), apply_rotary_pos_emb (lines 139-162), Qwen3RMSNorm.forward (lines 59-64) as a function, and
# sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py (lines 94-197) on its path for this call:
# GQA inside SDPA (use_gqa_in_sdpa, lines 42-51: no mask and head_dim <= 256), causal for more than one query. The
# module's parameters are passed in, its configuration (Qwen3-32B) is written as constants and nn.Linear calls are
# F.linear. run() recomputes what the module's backward needs and nothing else: it takes torch.autograd.grad through
# the projections, norms and rotary embedding as one graph and through the attention, and writes out the output
# projection's gradients as F.linear's backward computes them, without its forward output.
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
    """Qwen3RMSNorm.forward."""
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
        k_norm_weight, epsilon, grad_out, grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight,
        grad_v_proj_weight, grad_o_proj_weight, grad_q_norm_weight, grad_k_norm_weight):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    # Qwen3Attention.forward up to the attention, as one autograd graph.
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight, k_norm_weight)]
        x, w_q, w_k, w_v, g_q, g_k = leaves
        query_states = rms_norm(F.linear(x, w_q).view(hidden_shape), g_q, epsilon).transpose(1, 2)
        key_states = rms_norm(F.linear(x, w_k).view(hidden_shape), g_k, epsilon).transpose(1, 2)
        value_states = F.linear(x, w_v).view(hidden_shape).transpose(1, 2)

        # position_embeddings as Qwen3Model passes them: [1, seq_len, head_dim], shared by the batch.
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    # The output projection's gradient with respect to its input, the attention output, as F.linear's backward
    # computes it, in the layout sdpa_attention_forward returns.
    heads = query_states.shape[1]
    grad_attn_output = torch.matmul(grad_out, o_proj_weight).view(*input_shape, heads, HEAD_DIM)

    # The attention, differentiated on its own.
    with torch.enable_grad():
        query, key, value = (t.detach().requires_grad_() for t in (query_states, key_states, value_states))
        attn_output = sdpa_attention_forward(query, key, value, SCALING)
    grad_query, grad_key, grad_value = torch.autograd.grad(attn_output, (query, key, value), grad_attn_output)

    # The output projection's weight gradient, written out as autograd takes it through F.linear over the flattened
    # tokens (the forward output itself is not needed).
    attn_2d = attn_output.detach().reshape(-1, heads * HEAD_DIM)
    grad_w_o = torch.mm(grad_out.reshape(-1, grad_out.shape[-1]).t(), attn_2d)

    gradients = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                    (grad_query, grad_key, grad_value))
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
                    grad_q_norm_weight, grad_k_norm_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
    grad_o_proj_weight.copy_(grad_w_o)
