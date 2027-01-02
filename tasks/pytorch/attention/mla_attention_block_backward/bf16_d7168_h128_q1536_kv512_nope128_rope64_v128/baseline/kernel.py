# Copyright 2018- The Hugging Face team. All rights reserved.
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
# DeepseekV3Attention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22 as a training step
# runs it with the default SDPA attention (no cache, no attention mask, dropout 0), with the DeepSeek-V3
# configuration as constants, differentiated by autograd (the backward of a training step). The copyright line is
# that of the repository's LICENSE: the ported files carry none.
#   src/transformers/models/deepseek_v3/modeling_deepseek_v3.py
#     DeepseekV3RMSNorm.forward (lines 47-52), apply_rotary_pos_emb_interleave (310-346),
#     DeepseekV3Attention.expand_kv (407-424) and .forward (427-483)
#   src/transformers/integrations/sdpa_attention.py
#     sdpa_attention_forward (94-197) on its path for this call (one query group, no mask, q_length > 1, so
#     is_causal=True, no position bias)
"""Backward of DeepSeek-V3's MLA attention block (DeepseekV3Attention) in bfloat16, as Transformers trains it."""
import torch
import torch.nn.functional as F

HIDDEN_SIZE = 7168
NUM_HEADS = 128
Q_LORA_RANK = 1536
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
RMS_NORM_EPS = 1e-6  # DeepseekV3RMSNorm(q_lora_rank) and DeepseekV3RMSNorm(kv_lora_rank) keep the default eps
# yarn_apply_mscale(rope_parameters, qk_head_dim ** -0.5) with factor 40 and mscale_all_dim 1:
# 192 ** -0.5 * (0.1 * log(40) + 1) ** 2
SCALING = 0.1352337788608801


def _rms_norm(hidden_states, weight):
    """DeepseekV3RMSNorm.forward."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + RMS_NORM_EPS)
    return weight * hidden_states.to(input_dtype)


def apply_rotary_pos_emb_interleave(q, k, cos, sin, unsqueeze_dim=1):
    # `cos`/`sin` are `cat(freqs, freqs)`; the first half holds the per-pair angle.
    cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)

    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]

    q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
    k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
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


def sdpa_attention_forward(query, key, value, scaling):
    attn_output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=None, dropout_p=0.0, scale=scaling, is_causal=True)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def deepseek_v3_attention_output(hidden_states, cos, sin, q_a_proj_weight, q_a_layernorm_weight, q_b_proj_weight,
                                 kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight):
    """DeepseekV3Attention.forward up to the attention output that o_proj reads, [batch, seq_len, 128 * 128]."""
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, QK_HEAD_DIM)

    q_states = F.linear(_rms_norm(F.linear(hidden_states, q_a_proj_weight), q_a_layernorm_weight), q_b_proj_weight)
    q_states = q_states.view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)

    compressed_kv = F.linear(hidden_states, kv_a_proj_with_mqa_weight)
    kv_nope, k_rot = torch.split(compressed_kv, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    kv_nope = _rms_norm(kv_nope, kv_a_layernorm_weight)
    # Both latents are viewed as single-head, 4D tensors so all cache layers handle them correctly
    kv_nope = kv_nope.view(batch_size, 1, seq_length, KV_LORA_RANK)
    k_rot = k_rot.view(batch_size, 1, seq_length, QK_ROPE_HEAD_DIM)

    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)

    query_states = torch.cat((q_pass, q_rot), dim=-1)

    key_states, value_states = expand_kv(kv_nope, k_rot, kv_b_proj_weight)

    attn_output = sdpa_attention_forward(query_states, key_states, value_states, SCALING)

    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    return attn_output


def run(*, hidden_states, cos, sin, q_a_proj_weight, q_a_layernorm_weight, q_b_proj_weight,
        kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight, grad_out,
        grad_hidden_states, grad_q_a_proj_weight, grad_q_a_layernorm_weight, grad_q_b_proj_weight,
        grad_kv_a_proj_with_mqa_weight, grad_kv_a_layernorm_weight, grad_kv_b_proj_weight, grad_o_proj_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_a_proj_weight, q_a_layernorm_weight, q_b_proj_weight, kv_a_proj_with_mqa_weight,
            kv_a_layernorm_weight, kv_b_proj_weight)]
        # The model's rotary embedding hands every layer [1, seq_len, 64] tables (position_ids = arange(seq_len)[None]);
        # they are buffers and get no gradient.
        attn_output = deepseek_v3_attention_output(leaves[0], cos[None], sin[None], *leaves[1:])
    # o_proj's two gradients as F.linear's backward computes them over the flattened tokens; its forward output is
    # not needed by any gradient.
    grad_attn_output = torch.matmul(grad_out, o_proj_weight)
    attn_2d = attn_output.detach().reshape(-1, attn_output.shape[-1])
    grad_o_proj_weight.copy_(torch.mm(grad_out.reshape(-1, grad_out.shape[-1]).t(), attn_2d))
    gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    destinations = (grad_hidden_states, grad_q_a_proj_weight, grad_q_a_layernorm_weight, grad_q_b_proj_weight,
                    grad_kv_a_proj_with_mqa_weight, grad_kv_a_layernorm_weight, grad_kv_b_proj_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
