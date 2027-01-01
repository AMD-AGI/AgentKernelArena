# Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team. All rights reserved.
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
# ModernBertAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/modernbert/modeling_modernbert.py lines 250-289, in a full_attention layer as a training step
# runs it (no padding, dropout 0) with the "eager" attention implementation, with the functions it calls:
# eager_attention_forward (lines 154-173), rotate_half (lines 176-180) and apply_rotary_pos_emb (lines 183-207).
# Without padding, the mask ModernBertModel passes to full-attention layers is None (create_bidirectional_mask of
# src/transformers/masking_utils.py, lines 1023-1116, skips it through _ignore_bidirectional_mask_sdpa, lines
# 332-360), so every query attends to every key of its sequence. The model's default "sdpa" implementation is not
# used: in the scoring image, scaled_dot_product_attention without a mask returns run-to-run different results on
# MI355X at head dim 64 from 4 x 8192 tokens (see README.md). The module's parameters are passed in, its configuration
# (ModernBERT-large, full_attention) is written as constants, nn.Linear calls are F.linear, dropout with p 0 (the
# identity) is dropped and the [seq_len, 64] rotary tables get the leading batch axis of 1 that ModernBertModel passes.
# run() takes the backward with torch.autograd.grad: through the fused projection and the rotary embedding as one
# graph, and through eager_attention_forward one group of sequences at a time (groups whose logits hold at most 2^30
# elements; every row still spans all keys of its sequence). The output projection's input gradient (the attention
# output's gradient) is taken first and its weight gradient last, each as F.linear's backward computes it, without
# the output projection's forward. run() writes the gradients into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 64  # hidden_size // num_attention_heads
SCALING = HEAD_DIM ** -0.5
MAX_LOGITS = 1 << 30  # elements of the attention logits of one group of sequences


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    original_dtype = q.dtype
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q.float() * cos) + (rotate_half(q.float()) * sin)
    k_embed = (k.float() * cos) + (rotate_half(k.float()) * sin)
    return q_embed.to(original_dtype), k_embed.to(original_dtype)


def eager_attention_forward(query, key, value, attention_mask, scaling):
    """eager_attention_forward without dropout."""
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def run(*, hidden_states, cos, sin, wqkv_weight, wo_weight, grad_out, grad_hidden_states, grad_wqkv_weight,
        grad_wo_weight):
    input_shape = hidden_states.shape[:-1]
    batch, length = input_shape

    # ModernBertAttention.forward up to the attention, as one autograd graph.
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (hidden_states, wqkv_weight)]
        x, w_qkv = leaves
        qkv = F.linear(x, w_qkv)
        qkv = qkv.view(*input_shape, 3, -1, HEAD_DIM)
        query_states, key_states, value_states = qkv.unbind(dim=-3)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        # position_embeddings as ModernBertModel passes them: [1, seq_len, head_dim], shared by the batch.
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None],
                                                        unsqueeze_dim=1)

    attention_mask = None  # create_bidirectional_mask without padding
    heads = query_states.shape[1]
    # The output projection's gradient with respect to its input, the attention output, as F.linear's backward
    # computes it: [batch, seq_len, heads, head_dim], eager_attention_forward's output layout.
    grad_attn_output = torch.matmul(grad_out, wo_weight).view(batch, length, heads, HEAD_DIM)

    query, key, value = (t.detach() for t in (query_states, key_states, value_states))
    attn_output = torch.empty(batch, length, heads, HEAD_DIM, dtype=hidden_states.dtype, device=hidden_states.device)
    grad_query, grad_key, grad_value = (torch.empty_like(t) for t in (query, key, value))
    group = max(1, MAX_LOGITS // (heads * length * length))
    for start in range(0, batch, group):
        stop = min(start + group, batch)
        with torch.enable_grad():
            chunk = [t[start:stop].detach().requires_grad_() for t in (query, key, value)]
            output = eager_attention_forward(*chunk, attention_mask, SCALING)
        grads = torch.autograd.grad(output, chunk, grad_attn_output[start:stop])
        attn_output[start:stop] = output.detach()
        for destination, gradient in zip((grad_query, grad_key, grad_value), grads):
            destination[start:stop] = gradient
        del chunk, output, grads

    # The output projection's weight gradient, as F.linear's backward computes it (without the unused forward output).
    hidden = grad_out.shape[-1]
    grad_w_o = grad_out.reshape(-1, hidden).t().mm(attn_output.reshape(-1, hidden))

    grad_x, grad_w_qkv = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                             (grad_query, grad_key, grad_value))
    grad_hidden_states.copy_(grad_x)
    grad_wqkv_weight.copy_(grad_w_qkv)
    grad_wo_weight.copy_(grad_w_o)
