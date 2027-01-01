# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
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
# Gemma3nTextAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3n/modeling_gemma3n.py lines 1200-1257 (with its decorator), in a sliding_attention layer
# that computes its own keys and values (kv_sharing_modes None or "store") as a training step runs it (no cache, no
# padding, dropout 0, the default "sdpa" attention implementation), with the helpers it calls: Gemma3nRMSNorm.forward
# (lines 144-148) with _norm (lines 139-142; the class at 130-148) as a function, rotate_half (lines 1087-1091),
# apply_rotary_pos_emb (lines 1140-1159), and sdpa_attention_forward of src/transformers/integrations/sdpa_attention.py
# (lines 94-197) on its path for this call, with repeat_kv (lines 19-28) and use_gqa_in_sdpa (lines 42-51). The
# attention mask Gemma3nTextModel passes to sliding-attention layers is built in run() as
# create_sliding_window_causal_mask builds it for the "sdpa" implementation without padding (sdpa_mask of
# src/transformers/masking_utils.py, lines 395-549, over sliding_window_causal_mask_function, lines 132-136, and
# _ignore_causal_mask_sdpa, lines 252-302): None, so that SDPA's is_causal applies, for sequences shorter than the
# window; otherwise a boolean [batch, 1, seq_len, seq_len] mask, True where a key is visible. The module's parameters
# are passed in, its configuration (Gemma 3n E4B, sliding_attention) is written as constants and nn.Linear calls are
# F.linear. Storing the keys and values for the layers that reuse them does not change this layer's output. run() takes
# the backward with torch.autograd.grad through that forward up to the attention output; the output projection's
# gradients are written out as F.linear's backward computes them (its forward output is not computed). The gradients go
# into the preallocated outputs.
import torch
import torch.nn.functional as F

HEAD_DIM = 256
NUM_KEY_VALUE_GROUPS = 4  # num_attention_heads // num_key_value_heads
SLIDING_WINDOW = 512
RMS_NORM_EPS = 1e-6
SCALING = 1.0


def rms_norm(hidden_states, weight=None, eps=RMS_NORM_EPS):
    """Gemma3nRMSNorm.forward; weight None is with_scale=False (v_norm)."""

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


def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def sliding_window_causal_mask(batch_size, length, device):
    """create_sliding_window_causal_mask for "sdpa" without cache or padding: None below the window (SDPA's is_causal
    applies), else True where kv_idx > q_idx - sliding_window and kv_idx <= q_idx, broadcast over the batch."""
    if length < SLIDING_WINDOW:
        return None
    q_idx = torch.arange(length, device=device)[None, None, :, None]
    kv_idx = torch.arange(length, device=device)[None, None, None, :]
    mask = (kv_idx > q_idx - SLIDING_WINDOW) & (kv_idx <= q_idx)
    return mask.expand(batch_size, -1, length, length)


def sdpa_attention_forward(query, key, value, attention_mask, scaling):
    """sdpa_attention_forward without cache, dropout or position bias, for a module with key/value groups."""
    sdpa_kwargs = {}
    q_length = query.shape[2]
    if attention_mask is None and key.shape[-1] == value.shape[-1] <= 256:  # use_gqa_in_sdpa on CUDA/ROCm
        sdpa_kwargs["enable_gqa"] = True
    else:
        key = repeat_kv(key, NUM_KEY_VALUE_GROUPS)
        value = repeat_kv(value, NUM_KEY_VALUE_GROUPS)
    is_causal = q_length > 1 and attention_mask is None
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        scale=scaling,
        is_causal=is_causal,
        **sdpa_kwargs,
    )
    attn_output = attn_output.reshape(attn_output.shape[0], -1, q_length, value.shape[-1])
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


def gemma3n_text_attention(hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight,
                           k_norm_weight):
    """Gemma3nTextAttention.forward in a sliding_attention layer with its own keys and values on the training path,
    up to the output projection's input."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)
    # position_embeddings as Gemma3nTextModel passes them: [1, seq_len, head_dim], shared by the batch.
    cos, sin = cos[None], sin[None]

    query_states = F.linear(hidden_states, q_proj_weight).view(hidden_shape)
    query_states = rms_norm(query_states, q_norm_weight)
    query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
    query_states = query_states.transpose(1, 2)

    key_states = F.linear(hidden_states, k_proj_weight).view(hidden_shape)
    key_states = rms_norm(key_states, k_norm_weight)
    key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
    key_states = key_states.transpose(1, 2)

    value_states = F.linear(hidden_states, v_proj_weight).view(hidden_shape)
    value_states = rms_norm(value_states)
    value_states = value_states.transpose(1, 2)

    attention_mask = sliding_window_causal_mask(input_shape[0], input_shape[1], hidden_states.device)
    attn_output = sdpa_attention_forward(query_states, key_states, value_states, attention_mask, SCALING)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return attn_output


def run(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
        k_norm_weight, grad_out, grad_hidden_states, grad_q_proj_weight, grad_k_proj_weight, grad_v_proj_weight,
        grad_o_proj_weight, grad_q_norm_weight, grad_k_norm_weight):
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, q_proj_weight, k_proj_weight, v_proj_weight, q_norm_weight, k_norm_weight)]
        attn_output = gemma3n_text_attention(leaves[0], cos, sin, *leaves[1:])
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
