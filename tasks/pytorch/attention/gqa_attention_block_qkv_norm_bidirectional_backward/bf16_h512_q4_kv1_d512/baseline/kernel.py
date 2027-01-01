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
# EmbeddingGemma2Attention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py lines 350-389 (the class at 309-389 with its
# decorator), in a full_attention layer of the text encoder as a training step runs it (no padding, dropout 0) with the
# "eager" attention implementation, with the functions it calls: EmbeddingGemma2RMSNorm.forward (lines 64-68) with its
# _norm (lines 59-62; the class at 50-68) as a function (without its weight for v_norm), rotate_half (lines 230-234),
# apply_rotary_pos_emb (lines 237-260 with its decorator), repeat_kv (lines 263-272) and eager_attention_forward (lines
# 275-306). Without padding, create_bidirectional_mask (src/transformers/masking_utils.py lines 1022-1116 with its
# decorator) gives full-attention layers no mask for "eager", so every query attends to every key of its sequence. The
# module's parameters are passed in, its configuration (EmbeddingGemma 2, full_attention: per_layer_config head_dim
# 512 and one key/value head) is written as constants, nn.Linear calls are F.linear, dropout with p 0 (the identity) is
# dropped and the [seq_len, 512] rotary tables get the leading batch axis of 1 that EmbeddingGemma2TextModel passes.
# run() recomputes the forward up to the output projection's input and takes the backward with torch.autograd.grad
# through it; the output projection's two gradients are written out as autograd computes them for F.linear
# (grad_out.matmul(o_proj_weight) and grad_out^T mm its input), without its forward output, which the backward does not
# need. To bound memory, the attention runs on groups of sequences whose logits hold at most 2^30 elements (every row
# still spans all keys of its sequence), each group's forward and backward one after the other. The gradients are
# written into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 512  # per_layer_config head_dim of the full_attention layers
NUM_KEY_VALUE_GROUPS = 4  # num_attention_heads // num_key_value_heads (one key/value head)
RMS_NORM_EPS = 1e-6
SCALING = 1.0
MAX_LOGITS = 1 << 30  # elements of the attention logits of one group of sequences


def rms_norm(hidden_states, weight=None, eps=RMS_NORM_EPS):
    """EmbeddingGemma2RMSNorm.forward; weight None is with_scale=False (v_norm)."""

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


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(query, key, value, attention_mask, scaling):
    """eager_attention_forward without dropout or softcap."""
    key_states = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
    value_states = repeat_kv(value, NUM_KEY_VALUE_GROUPS)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # upcast attention to fp32
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def attention_inputs(hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight,
                     k_norm_weight):
    """EmbeddingGemma2Attention.forward up to the attention: [batch, heads, seq_len, head_dim] each."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    query_states = F.linear(hidden_states, q_proj_weight).view(hidden_shape).transpose(1, 2)
    key_states = F.linear(hidden_states, k_proj_weight).view(hidden_shape).transpose(1, 2)
    value_states = F.linear(hidden_states, v_proj_weight).view(hidden_shape).transpose(1, 2)

    query_states = rms_norm(query_states, q_norm_weight)
    key_states = rms_norm(key_states, k_norm_weight)
    value_states = rms_norm(value_states)

    # position_embeddings as EmbeddingGemma2TextModel passes them: [1, seq_len, head_dim], shared by the batch.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])
    return query_states, key_states, value_states


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
        k_norm_weight, grad_out, grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
        grad_o_proj_weight, grad_q_norm_weight, grad_k_norm_weight):
    batch, length, _ = hidden_states.shape
    attention_mask = None  # create_bidirectional_mask without padding
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight, k_norm_weight)]
        query_states, key_states, value_states = attention_inputs(leaves[0], cos, sin, *leaves[1:])
    heads = query_states.shape[1]
    # out = F.linear(attn_output, o_proj_weight): the gradient of its input, as autograd computes it.
    grad_attn_output = grad_out.matmul(o_proj_weight).view(batch, length, heads, HEAD_DIM)
    # The attention of each group of sequences: its forward, kept for the output projection's weight gradient, and its
    # backward.
    group = max(1, MAX_LOGITS // (heads * length * length))
    query, key, value = (t.detach() for t in (query_states, key_states, value_states))
    attn_output = torch.empty(batch, length, heads, HEAD_DIM, dtype=hidden_states.dtype, device=hidden_states.device)
    grad_query, grad_key, grad_value = (torch.empty_like(t) for t in (query, key, value))
    for start in range(0, batch, group):
        stop = min(start + group, batch)
        with torch.enable_grad():
            chunk = [t[start:stop].requires_grad_() for t in (query, key, value)]
            output = eager_attention_forward(*chunk, attention_mask, SCALING)
        grads = torch.autograd.grad(output, chunk, grad_attn_output[start:stop])
        attn_output[start:stop] = output.detach()
        for destination, gradient in zip((grad_query, grad_key, grad_value), grads):
            destination[start:stop] = gradient
        del chunk, output, grads
    gradients = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                    (grad_query, grad_key, grad_value))
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
                    grad_q_norm_weight, grad_k_norm_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
    # The output projection's weight gradient, as autograd computes it for F.linear: grad_out^T mm its input.
    grad_o_proj_weight.copy_(grad_out.reshape(-1, grad_out.shape[-1]).t().mm(attn_output.view(batch * length, -1)))
