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
# is written as constants and nn.Linear calls are F.linear. run() takes the backward with torch.autograd.grad: through
# the q/k/v projections, the value scale and the rotary embedding as one graph, through eager_attention_forward one
# chunk at a time (groups of sequences, or blocks of queries of one sequence, whose logits hold at most 2^30 elements,
# every query row still spans all keys of its sequence and the sink, as upstream). The chunks' key, value and sink
# gradients add up in float32 and are rounded to bfloat16 once. The output projection's input gradient is computed as
# F.linear's backward computes it, and its weight gradient is written out as autograd takes it (grad_out^T times the
# attention output over the flattened tokens), without the projection's forward output. run() writes the gradients
# into the preallocated outputs.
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


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, sinks, grad_out,
        grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight, grad_o_proj_weight,
        grad_sinks):
    input_shape = hidden_states.shape[:-1]
    # Different head dims compared to other attentions
    qk_hidden_shape = (*input_shape, -1, HEAD_DIM)
    v_hidden_shape = (*input_shape, -1, V_HEAD_DIM)
    batch, length = input_shape

    # MiMoV2FlashAttention.forward up to the attention, as one autograd graph.
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight)]
        x, w_q, w_k, w_v = leaves
        query_states = F.linear(x, w_q).view(qk_hidden_shape).transpose(1, 2)
        key_states = F.linear(x, w_k).view(qk_hidden_shape).transpose(1, 2)
        # Additional scaling on values.
        value_states = F.linear(x, w_v).view(v_hidden_shape).transpose(1, 2) * V_SCALE

        # position_embeddings as MiMoV2FlashModel passes them: [1, seq_len, 64], shared by the batch.
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    # The output projection's gradient with respect to its input, the attention output, as F.linear's backward
    # computes it: [batch, seq_len, heads, V_HEAD_DIM], read by the attention chunks in eager_attention_forward's
    # layout.
    grad_attn_output = torch.matmul(grad_out, o_proj_weight).view(v_hidden_shape)

    attention_mask = sliding_window_causal_mask(length, hidden_states.dtype, hidden_states.device)
    heads = query_states.shape[1]
    query, key, value = (t.detach() for t in (query_states, key_states, value_states))
    attn_output = torch.empty(batch, length, heads, V_HEAD_DIM, dtype=hidden_states.dtype,
                              device=hidden_states.device)
    grad_query = torch.empty_like(query)
    grad_key = torch.zeros(key.shape, dtype=torch.float32, device=key.device)
    grad_value = torch.zeros(value.shape, dtype=torch.float32, device=value.device)
    grad_sinks_sum = torch.zeros(sinks.shape, dtype=torch.float32, device=sinks.device)
    per_sequence = heads * length * (length + 1)
    sequences = max(1, min(batch, LOGIT_ELEMENTS // per_sequence))
    queries = length if sequences > 1 or per_sequence <= LOGIT_ELEMENTS else max(1, LOGIT_ELEMENTS // (heads * (length + 1)))
    for b0 in range(0, batch, sequences):
        b1 = min(b0 + sequences, batch)
        for q0 in range(0, length, queries):
            q1 = min(q0 + queries, length)
            with torch.enable_grad():
                chunk = [t.detach().requires_grad_() for t in (
                    query[b0:b1, :, q0:q1], key[b0:b1], value[b0:b1], sinks)]
                output = eager_attention_forward(chunk[0], chunk[1], chunk[2], attention_mask[:, :, q0:q1], chunk[3],
                                                 SCALING)
            grads = torch.autograd.grad(output, chunk, grad_attn_output[b0:b1, q0:q1])
            attn_output[b0:b1, q0:q1] = output.detach()
            grad_query[b0:b1, :, q0:q1] = grads[0]
            grad_key[b0:b1] += grads[1]
            grad_value[b0:b1] += grads[2]
            grad_sinks_sum += grads[3]
            del chunk, output, grads

    # The output projection's weight gradient, written out as autograd takes it through F.linear over the flattened
    # tokens (the forward output itself is not needed).
    grad_w_o = torch.mm(grad_out.reshape(-1, grad_out.shape[-1]).t(), attn_output.reshape(batch * length, -1))

    gradients = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                    (grad_query, grad_key.to(key.dtype), grad_value.to(value.dtype)))
    for destination, gradient in zip((grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight),
                                     gradients):
        destination.copy_(gradient)
    grad_o_proj_weight.copy_(grad_w_o)
    grad_sinks.copy_(grad_sinks_sum)
