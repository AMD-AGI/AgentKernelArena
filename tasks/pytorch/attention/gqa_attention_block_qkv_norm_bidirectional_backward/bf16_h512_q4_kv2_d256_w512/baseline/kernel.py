# Copyright 2026 the HuggingFace Team. All rights reserved.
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
# EmbeddingGemma2Attention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py lines 350-389, in a sliding_attention layer of
# the text encoder as a training step runs it (no padding, dropout 0) with the model's default "sdpa" attention
# implementation, with the functions it calls: EmbeddingGemma2RMSNorm.forward (lines 64-68) with its _norm (lines
# 59-62; the class at 50-68) as a function (without its weight for v_norm), rotate_half (lines 230-234),
# apply_rotary_pos_emb (lines 237-260), and sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py
# (lines 94-197) on its path for this call, with repeat_kv (lines 19-28) and use_gqa_in_sdpa (lines 42-51; the
# unreached XPU, MPS, NPU, pack_gqa, position-bias and causal branches dropped). The attention mask
# EmbeddingGemma2TextModel passes to sliding-attention layers is built in run() as
# create_bidirectional_sliding_window_mask builds it for "sdpa" without padding (src/transformers/masking_utils.py:
# lines 1258-1351, sdpa_mask, lines 395-549, with _ignore_bidirectional_mask_sdpa, lines 332-360, over
# sliding_window_bidirectional_mask_function, lines 152-156, and sliding_window_bidirectional_overlay, lines 139-149):
# None for sequences shorter than config.sliding_window (512), so that SDPA runs with GQA inside it, and otherwise a
# boolean [1, 1, seq_len, seq_len] mask, True where |q_idx - kv_idx| <= 512, expanded over the batch, with the key/value
# heads repeated. The module's parameters are passed in, its configuration (EmbeddingGemma 2, sliding_attention) is
# written as constants, nn.Linear calls are F.linear, and the [seq_len, 256] rotary tables get the leading batch axis of
# 1 that EmbeddingGemma2TextModel passes. run() takes the backward with torch.autograd.grad through this forward up to
# the attention output and writes the output projection's gradients out as F.linear's backward computes them (the
# block's output itself is not computed).
import torch
import torch.nn.functional as F

HEAD_DIM = 256
NUM_KEY_VALUE_GROUPS = 2  # num_attention_heads // num_key_value_heads
SLIDING_WINDOW = 512  # config.sliding_window
RMS_NORM_EPS = 1e-6
SCALING = 1.0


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


def bidirectional_sliding_window_mask(batch_size, length, device):
    """create_bidirectional_sliding_window_mask for "sdpa" without padding: None below the window (no key is masked),
    else True where |q_idx - kv_idx| <= sliding_window, broadcast over the batch."""
    if length < SLIDING_WINDOW:
        return None
    q_idx = torch.arange(length, device=device)[None, None, :, None]
    kv_idx = torch.arange(length, device=device)[None, None, None, :]
    mask = (q_idx - kv_idx).abs() <= SLIDING_WINDOW
    return mask.expand(batch_size, -1, length, length)


def sdpa_attention_forward(query, key, value, attention_mask, scaling):
    """sdpa_attention_forward without dropout, cache or position bias, for a non-causal module with key/value
    groups."""
    sdpa_kwargs = {}
    q_length = query.shape[2]
    if attention_mask is None and key.shape[-1] == value.shape[-1] <= 256:  # use_gqa_in_sdpa on CUDA/ROCm
        sdpa_kwargs["enable_gqa"] = True
    else:
        key = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
        value = repeat_kv(value, NUM_KEY_VALUE_GROUPS)
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        scale=scaling,
        is_causal=False,
        **sdpa_kwargs,
    )
    attn_output = attn_output.reshape(attn_output.shape[0], -1, q_length, value.shape[-1])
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


def embedding_gemma2_attention(hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight,
                               k_norm_weight):
    """EmbeddingGemma2Attention.forward up to the output projection: the attention output [batch, seq_len, 1024]."""
    input_shape = hidden_states.shape[:-1]
    query_states, key_states, value_states = attention_inputs(hidden_states, cos, sin, q_proj_weight, k_proj_weight,
                                                              v_proj_weight, q_norm_weight, k_norm_weight)
    attention_mask = bidirectional_sliding_window_mask(input_shape[0], input_shape[1], hidden_states.device)
    attn_output = sdpa_attention_forward(query_states, key_states, value_states, attention_mask, SCALING)
    return attn_output.reshape(*input_shape, -1).contiguous()


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
        k_norm_weight, grad_out, grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
        grad_o_proj_weight, grad_q_norm_weight, grad_k_norm_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight, k_norm_weight)]
        attn_output = embedding_gemma2_attention(leaves[0], cos, sin, *leaves[1:])
    # The output projection's gradients, as F.linear's backward takes them: with respect to its input, the attention
    # output, and over the flattened tokens with respect to its weight.
    grad_attn_output = torch.matmul(grad_out, o_proj_weight)
    attn_2d = attn_output.detach().reshape(-1, attn_output.shape[-1])
    grad_w_o = torch.mm(grad_out.reshape(-1, grad_out.shape[-1]).t(), attn_2d)
    gradients = torch.autograd.grad(attn_output, leaves, grad_attn_output)
    destinations = (grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
                    grad_q_norm_weight, grad_k_norm_weight)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
    grad_o_proj_weight.copy_(grad_w_o)
