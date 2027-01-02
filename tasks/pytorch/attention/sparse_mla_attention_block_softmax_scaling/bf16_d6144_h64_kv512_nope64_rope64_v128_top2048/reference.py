"""Mistral Large 4's sparse MLA attention block in float64: MistralLarge4TextAttention.forward of the pinned
Transformers file for a RoPE layer with its own latent KV, training, over the indexer's given selections.

Query s of a sequence attends to the keys t <= s listed in topk_indices[b, s] (the module's causal mask and the
indexer's mask together). Its query is scaled per head by softmax_scaling_scale[h] * log(s + 1) +
softmax_scaling_bias[h]. One sequence at a time and a few heads at a time, so the float64 scores of an 8192-token
sequence stay small. The softmax is written out as exp(x - max) / sum: torch.softmax in float64 on the MI355X has
errors of about 2e-8 on rows longer than 1024.
"""
import math

import torch

NUM_HEADS = 64
QK_NOPE_HEAD_DIM = 64
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
KV_LORA_RANK = 512
EPSILON = 1e-5  # config.json rms_norm_eps, which kv_a_layernorm reads
# yarn_apply_mscale leaves qk_head_dim ** -0.5 unchanged: the rope parameters have no mscale_all_dim
SOFTMAX_SCALE = (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) ** -0.5
HEAD_CHUNK = 8


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    """apply_rotary_pos_emb_interleave: pairs (x0, x1), (x2, x3), ... rotated by one angle each, evens then odds."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def reference(*, hidden_states, cos, sin, topk_indices, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias,
              kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight):
    f64 = torch.float64
    batch, seq_len, hidden = hidden_states.shape
    device = hidden_states.device
    q_proj, o_proj = q_proj_weight.to(f64), o_proj_weight.to(f64)
    kv_a, kv_norm, kv_b = kv_a_proj_with_mqa_weight.to(f64), kv_a_layernorm_weight.to(f64), kv_b_proj_weight.to(f64)
    half = QK_ROPE_HEAD_DIM // 2
    cos64, sin64 = cos[:, :half].to(f64), sin[:, :half].to(f64)  # the second half repeats the first
    log_pos = torch.arange(1, seq_len + 1, device=device, dtype=f64).log()
    factor = softmax_scaling_scale.to(f64)[:, None] * log_pos + softmax_scaling_bias.to(f64)[:, None]  # [heads, seq]
    future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu_(1)
    out = torch.empty(batch, seq_len, hidden, dtype=f64, device=device)
    for b in range(batch):
        hidden_keys = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
        hidden_keys.scatter_(1, topk_indices[b].long(), False)
        hidden_keys |= future
        x = hidden_states[b].to(f64)
        q = (x @ q_proj.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
        q_pass, q_rot = torch.split(q, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
        kv_nope, k_rot = torch.split(x @ kv_a.T, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
        kv = (_rms_norm(kv_nope, kv_norm) @ kv_b.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
        k_nope, value = torch.split(kv, [QK_NOPE_HEAD_DIM, V_HEAD_DIM], dim=-1)
        query = torch.cat((q_pass, _rotate_interleaved(q_rot, cos64, sin64)), dim=-1) * factor[..., None]
        k_rot = _rotate_interleaved(k_rot, cos64, sin64).expand(NUM_HEADS, seq_len, QK_ROPE_HEAD_DIM)
        key = torch.cat((k_nope, k_rot), dim=-1)
        del q, q_pass, q_rot, kv, k_nope, k_rot
        attn = torch.empty(NUM_HEADS, seq_len, V_HEAD_DIM, dtype=f64, device=device)
        for h in range(0, NUM_HEADS, HEAD_CHUNK):
            scores = query[h:h + HEAD_CHUNK] @ key[h:h + HEAD_CHUNK].transpose(-1, -2) * SOFTMAX_SCALE
            scores.masked_fill_(hidden_keys, -math.inf)
            scores.sub_(scores.amax(-1, keepdim=True)).exp_()
            scores.div_(scores.sum(-1, keepdim=True))
            attn[h:h + HEAD_CHUNK] = scores @ value[h:h + HEAD_CHUNK]
            del scores
        out[b] = attn.transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM) @ o_proj.T
        del hidden_keys
    return out
