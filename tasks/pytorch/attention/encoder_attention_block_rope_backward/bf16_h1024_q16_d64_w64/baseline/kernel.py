# Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team. All rights reserved.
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
# ModernBertAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/modernbert/modeling_modernbert.py lines 250-289, in a sliding_attention layer as a training
# step runs it (no padding, dropout 0) with the "eager" attention implementation, with the functions it calls:
# eager_attention_forward (lines 154-173), rotate_half (lines 176-180) and apply_rotary_pos_emb (lines 183-207). The
# attention mask ModernBertModel passes to sliding-attention layers is built in run() as
# create_bidirectional_sliding_window_mask builds it for "eager" without padding (eager_mask of
# src/transformers/masking_utils.py, lines 552-618, over sliding_window_bidirectional_mask_function, lines 152-156,
# whose sliding_window_bidirectional_overlay, lines 139-149, sets the window): 0 where |q_idx - kv_idx| <=
# config.sliding_window (64), the dtype's minimum elsewhere, [1, 1, seq_len, seq_len] broadcast over the batch
# (upstream expands the same values to [batch, 1, seq_len, seq_len]). The eager implementation spells out the
# module's bfloat16 roundings; the model's default "sdpa" implementation computes the same function with other
# roundings. The module's parameters are passed in, its configuration
# (ModernBERT-large, sliding_attention) is written as constants, nn.Linear calls are F.linear, dropout with p 0 (the
# identity) is dropped and the [seq_len, 64] rotary tables get the leading batch axis of 1 that ModernBertModel
# passes. run() takes the backward with torch.autograd.grad: through the fused projection and the rotary embedding as
# one graph, through eager_attention_forward one group of sequences at a time (groups whose logits hold at most 2^30
# elements; every row still spans all keys of its sequence, under the mask), and through the output projection, whose
# input gradient (the attention output's gradient) and weight gradient are taken as F.linear's backward computes them,
# without its forward output. run() writes the gradients into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 64  # hidden_size // num_attention_heads
SCALING = HEAD_DIM ** -0.5
SLIDING_WINDOW = 64  # config.sliding_window = local_attention // 2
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


def sliding_window_mask(length, dtype, device):
    """create_bidirectional_sliding_window_mask for "eager" without padding, one copy for the whole batch."""
    q_idx = torch.arange(length, device=device)[None, None, :, None]
    kv_idx = torch.arange(length, device=device)[None, None, None, :]
    mask = (q_idx - kv_idx).abs() <= SLIDING_WINDOW
    min_dtype = torch.finfo(dtype).min
    return torch.where(mask, torch.zeros((), device=device, dtype=dtype), min_dtype)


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

    attention_mask = sliding_window_mask(length, hidden_states.dtype, hidden_states.device)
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

    # The output projection's weight gradient, as F.linear's backward computes it (grad_out^T times its input); the
    # projection's forward output is not needed.
    grad_w_o = torch.matmul(grad_out.reshape(-1, grad_out.shape[-1]).t(),
                            attn_output.reshape(-1, attn_output.shape[-2] * attn_output.shape[-1]))

    grad_x, grad_w_qkv = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                             (grad_query, grad_key, grad_value))
    grad_hidden_states.copy_(grad_x)
    grad_wqkv_weight.copy_(grad_w_qkv)
    grad_wo_weight.copy_(grad_w_o)
