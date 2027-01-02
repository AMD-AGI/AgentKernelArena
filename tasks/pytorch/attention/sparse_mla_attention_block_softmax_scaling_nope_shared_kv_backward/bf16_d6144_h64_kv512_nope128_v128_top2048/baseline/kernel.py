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
# MistralLarge4TextAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22 for a NoPE
# layer that reuses layer 35's latent KV (use_rope 0: qk_rope_head_dim 0, qk_nope_head_dim 128; is_kv_shared_layer:
# no kv_a_proj_with_mqa or kv_a_layernorm, the latent read from shared_kv_states["nope"]), as a training step runs it
# with the default SDPA attention (no cache, dropout 0), with the Mistral Large 4 configuration as constants and the
# top-k selections (MistralLarge4TextIndexer.forward's output; every NoPE layer runs its own indexer) as an input,
# differentiated as a training step differentiates it (o_proj's backward as its two matrix products, the rest by
# autograd). The copyright lines are modeling_mistral_large4.py's and masking_utils.py's; sdpa_attention.py carries
# none.
#   src/transformers/models/mistral_large4/modeling_mistral_large4.py
#     MistralLarge4TextSoftmaxScaling.forward (lines 134-141), MistralLarge4TextAttention.expand_kv (379-396) and
#     .forward (398-495) on its kv-shared branch (line 418) without the rotation (427-433), with the shared latent the
#     kv_latent input and the top-k selection (448-460) replaced by the topk_indices input
#   src/transformers/integrations/sdpa_attention.py
#     sdpa_attention_forward (94-197) on its path for this call (one query group, a boolean mask, so
#     is_causal=False, no position bias)
#   src/transformers/masking_utils.py
#     sdpa_mask (395-549) with causal_mask_function (74-78), as create_causal_mask builds it for
#     MistralLarge4TextModel (allow_is_causal_skip=False, no padding)
"""Backward of Mistral Large 4's sparse MLA attention block on its NoPE layers that reuse an earlier layer's latent
(MistralLarge4TextAttention) in bfloat16, as Transformers trains it."""
import torch
import torch.nn.functional as F

HIDDEN_SIZE = 6144
NUM_HEADS = 64
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 128  # config qk_nope_head_dim + qk_rope_head_dim on a NoPE layer
QK_ROPE_HEAD_DIM = 0
V_HEAD_DIM = 128
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
# yarn_apply_mscale(rope_parameters, qk_head_dim ** -0.5): the YaRN parameters have no mscale_all_dim, so 128 ** -0.5
SCALING = QK_HEAD_DIM ** -0.5


def softmax_scaling(query_states, position_ids, scale, bias, head_dim_first):
    """MistralLarge4TextSoftmaxScaling.forward."""
    log_pos = (position_ids + 1).float().log()  # convert to float to avoid overflow
    log_pos, scale, bias = (x.to(query_states.dtype) for x in (log_pos, scale, bias))
    if head_dim_first:
        scale = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
    else:
        scale = scale[None, None, :] * log_pos[:, :, None] + bias[None, None, :]
    return query_states * scale.unsqueeze(-1)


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


def mistral_large4_attention(hidden_states, shared_kv_states, attention_mask, position_ids, topk_indices,
                             q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_b_proj_weight):
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, QK_HEAD_DIM)

    q_states = F.linear(hidden_states, q_proj_weight).view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)

    # This layer loads its latent from shared_kv_states
    k_pass, k_rot = shared_kv_states["nope"]

    # No LeRoPE on this layer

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


def run(*, hidden_states, kv_latent, topk_indices, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias,
        kv_b_proj_weight, o_proj_weight, grad_out, grad_hidden_states, grad_kv_latent, grad_q_proj_weight,
        grad_softmax_scaling_scale, grad_softmax_scaling_bias, grad_kv_b_proj_weight, grad_o_proj_weight):
    batch_size, seq_length = hidden_states.shape[:-1]
    # The model passes position_ids = arange(seq_len)[None]; this layer does not read the rotary tables. The source
    # layer stores its normalized latent as [batch, 1, seq_len, 512] with an empty rotary part.
    position_ids = torch.arange(seq_length, device=hidden_states.device)[None]
    attention_mask = causal_mask(batch_size, seq_length, hidden_states.device)
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, kv_latent, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_b_proj_weight)]
        # The shared latent flows back to the layer that computed it, so it gets a gradient; the top-k selections
        # are indices and get none.
        k_rot = leaves[1].new_empty(batch_size, 1, seq_length, QK_ROPE_HEAD_DIM)
        shared_kv_states = {"nope": (leaves[1].view(batch_size, 1, seq_length, KV_LORA_RANK), k_rot)}
        attn_output = mistral_large4_attention(leaves[0], shared_kv_states, attention_mask, position_ids,
                                               topk_indices, *leaves[2:])
        # o_proj's backward as autograd takes it for F.linear (the two matrix products of mm's backward), without the
        # forward product nothing reads.
        grad_attn_output = grad_out @ o_proj_weight
        grad_o_proj_weight.copy_(grad_out.reshape(-1, HIDDEN_SIZE).T @ attn_output.detach().reshape(
            batch_size * seq_length, -1))
        gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    destinations = (grad_hidden_states, grad_kv_latent, grad_q_proj_weight, grad_softmax_scaling_scale,
                    grad_softmax_scaling_bias, grad_kv_b_proj_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
