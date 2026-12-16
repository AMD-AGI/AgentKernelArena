# Copyright 2025 The HuggingFace Team. All rights reserved.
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
# GptOssAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gpt_oss/modeling_gpt_oss.py lines 287-328 (with its decorator; the class at 258-328), in a
# sliding-attention layer as a training step runs it (no cache, no padding, dropout 0, the model's default "eager"
# attention implementation: GptOssPreTrainedModel does not support "sdpa"), with the helpers it calls: repeat_kv (lines
# 195-204), _apply_rotary_emb (207-215), apply_rotary_pos_emb (218-224) and eager_attention_forward (227-255). The
# attention mask is the one GptOssModel builds for sliding-attention layers with create_sliding_window_causal_mask for
# the eager implementation, without padding: eager_mask of src/transformers/masking_utils.py (lines 552-618) over
# sliding_window_causal_mask_function (lines 132-136: causal_mask_function, lines 74-78, and sliding_window_overlay,
# lines 90-99), 0 where a key is visible and the dtype's minimum elsewhere. The module's parameters are passed in, its
# configuration (GPT-OSS-120B) is written as constants and nn.Linear calls are F.linear. run() takes the backward with
# torch.autograd.grad: through the q/k/v projections and the rotary embedding as one graph, through
# eager_attention_forward one chunk at a time (groups of sequences, or blocks of queries of one sequence, whose logits
# hold at most 2^30 elements, with several sequences only when seq_len is a multiple of 64; every query row still spans
# all keys of its sequence and the sink, as upstream), and through the output projection. The chunks' key, value and
# sink gradients add up in float32 and are rounded to bfloat16 once. run() writes the gradients into the preallocated
# outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 64
NUM_KEY_VALUE_GROUPS = 8  # num_attention_heads // num_key_value_heads
SCALING = HEAD_DIM ** -0.5
SLIDING_WINDOW = 128
LOGIT_ELEMENTS = 2 ** 30  # attention logits per chunk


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


def _apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    first_half, second_half = torch.chunk(x, 2, dim=-1)
    first_ = first_half * cos - second_half * sin
    second_ = second_half * cos + first_half * sin
    return torch.cat((first_, second_), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = _apply_rotary_emb(q, cos, sin)
    k_embed = _apply_rotary_emb(k, cos, sin)
    return q_embed, k_embed


def eager_attention_forward(query, key, value, attention_mask, sinks, scaling):
    """eager_attention_forward with dropout 0 (the identity), the module's sinks passed in."""
    key_states = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
    value_states = repeat_kv(value, NUM_KEY_VALUE_GROUPS)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    sinks = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
    combined_logits = torch.cat([attn_weights, sinks], dim=-1)

    # This was not in the original implementation and slightly affect results; it prevents overflow in BF16/FP16
    # when training with bsz>1 we clamp max values.

    combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
    probs = F.softmax(combined_logits, dim=-1, dtype=combined_logits.dtype)
    scores = probs[..., :-1]  # we drop the sink here
    attn_weights = scores.to(value_states.dtype)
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


def run(*, hidden_states, cos, sin, q_proj_weight, q_proj_bias, k_proj_weight, k_proj_bias, v_proj_weight,
        v_proj_bias, o_proj_weight, o_proj_bias, sinks, grad_out, grad_hidden_states, grad_q_proj_weight,
        grad_q_proj_bias, grad_k_proj_weight, grad_k_proj_bias, grad_v_proj_weight, grad_v_proj_bias,
        grad_o_proj_weight, grad_o_proj_bias, grad_sinks):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)
    batch, length = input_shape

    # GptOssAttention.forward up to the attention, as one autograd graph.
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, q_proj_bias, k_proj_weight, k_proj_bias, v_proj_weight, v_proj_bias)]
        x, w_q, b_q, w_k, b_k, w_v, b_v = leaves
        query_states = F.linear(x, w_q, b_q).view(hidden_shape).transpose(1, 2)
        key_states = F.linear(x, w_k, b_k).view(hidden_shape).transpose(1, 2)
        value_states = F.linear(x, w_v, b_v).view(hidden_shape).transpose(1, 2)

        # position_embeddings as GptOssModel passes them: [1, seq_len, head_dim // 2], shared by the batch.
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

    # The output projection's gradient with respect to its input, the attention output, as F.linear's backward
    # computes it: [batch, seq_len, heads, head_dim], read by the attention chunks in eager_attention_forward's layout.
    grad_attn_output = torch.matmul(grad_out, o_proj_weight).view(hidden_shape)

    attention_mask = sliding_window_causal_mask(length, hidden_states.dtype, hidden_states.device)
    heads = query_states.shape[1]
    query, key, value = (t.detach() for t in (query_states, key_states, value_states))
    attn_output = torch.empty(batch, length, heads, HEAD_DIM, dtype=hidden_states.dtype, device=hidden_states.device)
    grad_query = torch.empty_like(query)
    grad_key = torch.zeros(key.shape, dtype=torch.float32, device=key.device)
    grad_value = torch.zeros(value.shape, dtype=torch.float32, device=value.device)
    grad_sinks_sum = torch.zeros(sinks.shape, dtype=torch.float32, device=sinks.device)
    per_sequence = heads * length * (length + 1)
    # Several sequences share a chunk only when seq_len is a multiple of 64: in the scoring image, batched bfloat16
    # products of the logits' shape (query @ key^T) over 128 or more batch entries have returned wrong values
    # intermittently at lengths just above a multiple of 64, such as 129, 131, 143, 257 and 259.
    sequences = max(1, min(batch, LOGIT_ELEMENTS // per_sequence)) if length % 64 == 0 else 1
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

    # The output projection: its weight and bias gradients, as autograd takes them.
    with torch.enable_grad():
        w_o, b_o = (tensor.detach().requires_grad_() for tensor in (o_proj_weight, o_proj_bias))
        out = F.linear(attn_output.reshape(*input_shape, -1).contiguous(), w_o, b_o)
    grad_w_o, grad_b_o = torch.autograd.grad(out, (w_o, b_o), grad_out)

    gradients = torch.autograd.grad((query_states, key_states, value_states), leaves,
                                    (grad_query, grad_key.to(key.dtype), grad_value.to(value.dtype)))
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_q_proj_bias, grad_k_proj_weight, grad_k_proj_bias,
                    grad_v_proj_weight, grad_v_proj_bias)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
    grad_o_proj_weight.copy_(grad_w_o)
    grad_o_proj_bias.copy_(grad_b_o)
    grad_sinks.copy_(grad_sinks_sum)
