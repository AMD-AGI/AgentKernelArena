# Copyright 2026 HuggingFace Inc. team. All rights reserved.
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
# MistralLarge4TextAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22 for a RoPE
# layer that computes its own latent KV, as a training step runs it with the default SDPA attention (no cache, dropout
# 0), with the Mistral Large 4 configuration as constants and the top-k selections (MistralLarge4TextIndexer.forward's
# output on a "full" layer, the previous full layer's on a "shared" one) as an input, differentiated by autograd (the
# backward of a training step). The copyright lines are modeling_mistral_large4.py's and masking_utils.py's;
# sdpa_attention.py carries none.
#   src/transformers/models/mistral_large4/modeling_mistral_large4.py
#     MistralLarge4RMSNorm.forward (lines 64-69), MistralLarge4TextSoftmaxScaling.forward (134-141),
#     apply_rotary_pos_emb_interleave (144-184), MistralLarge4TextAttention.expand_kv (379-396) and .forward
#     (398-495), with the top-k selection (448-460) replaced by the topk_indices input
#   src/transformers/integrations/sdpa_attention.py
#     sdpa_attention_forward (94-197) on its path for this call (one query group, a boolean mask, so
#     is_causal=False, no position bias)
#   src/transformers/masking_utils.py
#     sdpa_mask (395-549) with causal_mask_function (74-78), as create_causal_mask builds it for
#     MistralLarge4TextModel (allow_is_causal_skip=False, no padding)
"""Backward of Mistral Large 4's sparse MLA attention block on its RoPE layers (MistralLarge4TextAttention) in
bfloat16, as Transformers trains it."""
import torch
import torch.nn.functional as F

HIDDEN_SIZE = 6144
NUM_HEADS = 64
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 64
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
RMS_NORM_EPS = 1e-5  # MistralLarge4RMSNorm(kv_lora_rank, eps=config.rms_norm_eps)
# yarn_apply_mscale(rope_parameters, qk_head_dim ** -0.5): the YaRN parameters have no mscale_all_dim, so 128 ** -0.5
SCALING = QK_HEAD_DIM ** -0.5


def _rms_norm(hidden_states, weight):
    """MistralLarge4RMSNorm.forward."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + RMS_NORM_EPS)
    return weight * hidden_states.to(input_dtype)


def softmax_scaling(query_states, position_ids, scale, bias, head_dim_first):
    """MistralLarge4TextSoftmaxScaling.forward."""
    log_pos = (position_ids + 1).float().log()  # convert to float to avoid overflow
    log_pos, scale, bias = (x.to(query_states.dtype) for x in (log_pos, scale, bias))
    if head_dim_first:
        scale = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
    else:
        scale = scale[None, None, :] * log_pos[:, :, None] + bias[None, None, :]
    return query_states * scale.unsqueeze(-1)


def apply_rotary_pos_emb_interleave(q, k, cos, sin, unsqueeze_dim=1):
    # `cos`/`sin` are `cat(freqs, freqs)`; the first half holds the per-pair angle.
    cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)

    q1, q2 = q[..., 0::2], q[..., 1::2]
    q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)

    if k is not None:
        k1, k2 = k[..., 0::2], k[..., 1::2]
        k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    else:
        k_embed = None

    return q_embed, k_embed


def expand_kv(kv_nope, k_rot, kv_b_proj_weight):
    batch_size, _, seq_length, _ = kv_nope.shape
    key_shape = (batch_size, seq_length, -1, QK_NOPE_HEAD_DIM + V_HEAD_DIM)

    kv_nope = F.linear(kv_nope, kv_b_proj_weight).view(key_shape).transpose(1, 2)
    k_nope, value_states = torch.split(kv_nope, [QK_NOPE_HEAD_DIM, V_HEAD_DIM], dim=-1)
    k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage

    # Concatenate k_nope and k_rot in a new tensor
    key_states = kv_nope.new_empty(*kv_nope.shape[:-1], QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    key_states[..., :QK_NOPE_HEAD_DIM].copy_(k_nope)
    key_states[..., QK_NOPE_HEAD_DIM:].copy_(k_rot)
    return key_states, value_states


def sdpa_attention_forward(query, key, value, attention_mask, scaling):
    attn_output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=0.0, scale=scaling, is_causal=False)
    attn_output = attn_output.reshape(attn_output.shape[0], -1, query.shape[2], value.shape[-1])
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def mistral_large4_attention(hidden_states, position_embeddings, attention_mask, position_ids, topk_indices,
                             q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_a_proj_with_mqa_weight,
                             kv_a_layernorm_weight, kv_b_proj_weight):
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, QK_HEAD_DIM)

    q_states = F.linear(hidden_states, q_proj_weight).view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)

    compressed_kv = F.linear(hidden_states, kv_a_proj_with_mqa_weight)
    kv_pass, k_rot = torch.split(compressed_kv, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    # Both latents are viewed as single-head, 4D tensors, as expected by `expand_kv`
    k_pass = _rms_norm(kv_pass, kv_a_layernorm_weight).view(batch_size, 1, seq_length, KV_LORA_RANK)
    k_rot = k_rot.view(batch_size, 1, seq_length, QK_ROPE_HEAD_DIM)

    # Apply LeRoPE to the queries and the keys
    cos, sin = position_embeddings
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)

    # Recompose and apply softmax-scaling to the queries
    query_states = torch.cat((q_pass, q_rot), dim=-1)
    query_states = softmax_scaling(query_states, position_ids, softmax_scaling_scale, softmax_scaling_bias,
                                   head_dim_first=True)

    key_states, value_states = expand_kv(k_pass, k_rot, kv_b_proj_weight)

    index_mask = (
        topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        .scatter(-1, topk_indices.long(), False)
        .unsqueeze(1)
    )
    attention_mask = attention_mask & ~index_mask

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, attention_mask, SCALING)

    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    return attn_output  # o_proj's input: the backward needs it, not the block's output F.linear(attn_output, o_proj)


def causal_mask(batch_size, seq_length, device):
    """sdpa_mask with causal_mask_function (kv_idx <= q_idx), expanded to [batch, 1, seq_length, seq_length]."""
    q_arange = torch.arange(seq_length, device=device)
    kv_arange = torch.arange(seq_length, device=device)
    return (kv_arange[None, None, None, :] <= q_arange[None, None, :, None]).expand(
        batch_size, -1, seq_length, seq_length)


def run(*, hidden_states, cos, sin, topk_indices, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias,
        kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight, grad_out,
        grad_hidden_states, grad_q_proj_weight, grad_softmax_scaling_scale, grad_softmax_scaling_bias,
        grad_kv_a_proj_with_mqa_weight, grad_kv_a_layernorm_weight, grad_kv_b_proj_weight, grad_o_proj_weight,
        grad_cos, grad_sin):
    batch_size, seq_length = hidden_states.shape[:-1]
    # The model passes every layer [1, seq_len, 64] rotary tables and position_ids = arange(seq_len)[None].
    position_ids = torch.arange(seq_length, device=hidden_states.device)[None]
    attention_mask = causal_mask(batch_size, seq_length, hidden_states.device)
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_a_proj_with_mqa_weight,
            kv_a_layernorm_weight, kv_b_proj_weight, cos, sin)]
        # MistralLarge4TextRotaryEmbedding scales its frequencies by exp(alpha), a trainable parameter, and computes
        # the tables with autograd on, so they get gradients; the top-k selections are indices and get none.
        attn_output = mistral_large4_attention(leaves[0], (leaves[7][None], leaves[8][None]), attention_mask,
                                               position_ids, topk_indices, *leaves[1:7])
        # o_proj's backward as autograd takes it for F.linear (the two matrix products of mm's backward), without the
        # forward product nothing reads.
        grad_attn_output = grad_out @ o_proj_weight
        grad_o_proj_weight.copy_(grad_out.reshape(-1, HIDDEN_SIZE).T @ attn_output.detach().reshape(
            batch_size * seq_length, -1))
        gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_softmax_scaling_scale, grad_softmax_scaling_bias,
                    grad_kv_a_proj_with_mqa_weight, grad_kv_a_layernorm_weight, grad_kv_b_proj_weight, grad_cos,
                    grad_sin)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
