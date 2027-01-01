# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
# LlamaAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/llama/modeling_llama.py lines 233-271, as a training step runs it (no cache, no attention
# mask, dropout 0, the default "sdpa" attention implementation), with the helpers it calls: rotate_half (lines
# 119-123), apply_rotary_pos_emb (lines 126-149; the Hub-kernel decorator falls back to this function), and
# sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py (lines 94-197) on its path for this call:
# GQA inside SDPA (use_gqa_in_sdpa, lines 42-51: no mask and head_dim <= 256), causal for more than one query. The
# module's parameters are passed in, its configuration (Llama 3.1 8B) is written as constants and nn.Linear calls are
# F.linear. run() takes the backward with torch.autograd.grad through the forward up to the attention output; the
# output projection's gradients are written out as autograd computes them through F.linear (its forward output is not
# computed). run() writes the gradients into the preallocated outputs.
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


def llama_attention(hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight):
    """LlamaAttention.forward on the training path, up to the output projection's input."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    query_states = F.linear(hidden_states, q_proj_weight).view(hidden_shape).transpose(1, 2)
    key_states = F.linear(hidden_states, k_proj_weight).view(hidden_shape).transpose(1, 2)
    value_states = F.linear(hidden_states, v_proj_weight).view(hidden_shape).transpose(1, 2)

    # position_embeddings as LlamaModel passes them: [1, seq_len, head_dim], shared by the batch.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, SCALING)

    return attn_output.reshape(*input_shape, -1).contiguous()


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, grad_out,
        grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight, grad_o_proj_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight)]
        x, w_q, w_k, w_v = leaves
        attn_output = llama_attention(x, cos, sin, w_q, w_k, w_v)
    # The output projection's gradients as F.linear's backward takes them over the flattened tokens: its input
    # gradient grad_out @ o_proj_weight and its weight gradient grad_out^T @ attn_output.
    grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
    grad_attn_output = torch.mm(grad_out_2d, o_proj_weight).view(attn_output.shape)
    grad_o_proj_weight.copy_(torch.mm(grad_out_2d.t(), attn_output.detach().reshape(-1, attn_output.shape[-1])))
    gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    for destination, gradient in zip((grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight,
                                      grad_v_proj_weight), gradients):
        destination.copy_(gradient)
