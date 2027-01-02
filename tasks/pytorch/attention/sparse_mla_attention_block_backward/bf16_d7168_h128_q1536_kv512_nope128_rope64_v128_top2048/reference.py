"""Float64 reference of DeepSeek-V3.2's sparse MLA attention block backward (its vector-Jacobian product), for
correctness only.

torch.autograd.grad through the float64 forward of DeepseekV32Attention.forward of the pinned Transformers file in
training, over the indexer's given selections: both low-rank projections with their RMS norms, the interleaved
rotation with the given tables, softmax attention of query s over the keys t <= s listed in topk_indices[b, s] (the
module's causal mask and the indexer's mask together) and the output projection. Sequences are independent, so they
are differentiated one at a time: grad_hidden_states is written per sequence and the weight gradients add up over the
sequences in float64. The attention of each few heads is recomputed in the backward (torch.utils.checkpoint), so the
float64 scores of an 8192-token sequence are never all held at once. The softmax is written out as exp(x - max) / sum:
torch.softmax in float64 on the MI355X has errors of about 2e-8 on rows longer than 1024. Nothing is rounded.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint

NUM_HEADS = 128
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
KV_LORA_RANK = 512
EPSILON = 1e-6  # DeepseekV32RMSNorm's default; q_a_layernorm and kv_a_layernorm are built without eps
# yarn_apply_mscale: qk_head_dim ** -0.5 * yarn_get_mscale(factor 40, mscale_all_dim 1) ** 2
SOFTMAX_SCALE = (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) ** -0.5 * (0.1 * math.log(40.0) + 1.0) ** 2
HEAD_CHUNK = 8
WEIGHTS = ("q_a_proj_weight", "q_a_layernorm_weight", "q_b_proj_weight", "kv_a_proj_with_mqa_weight",
           "kv_a_layernorm_weight", "kv_b_proj_weight", "o_proj_weight")


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    """apply_rotary_pos_emb_interleave: pairs (x0, x1), (x2, x3), ... rotated by one angle each, evens then odds."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _attention(query, key, value, hidden_keys):
    """Softmax attention of a few heads over each query's listed causal keys: [h, S, 192] queries and keys,
    [h, S, 128] values; hidden_keys [S, S] is True where key t is not attended by query s."""
    scores = (query @ key.transpose(-1, -2) * SOFTMAX_SCALE).masked_fill(hidden_keys, -math.inf)
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    return (weights / weights.sum(-1, keepdim=True)) @ value


def _forward(x, cos, sin, hidden_keys, q_a, q_norm, q_b, kv_a, kv_norm, kv_b, o_proj):
    """DeepseekV32Attention.forward of one sequence x [S, hidden] over its selections."""
    seq_len = x.shape[0]
    q = (_rms_norm(x @ q_a.T, q_norm) @ q_b.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
    q_pass, q_rot = torch.split(q, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
    kv_nope, k_rot = torch.split(x @ kv_a.T, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    kv = (_rms_norm(kv_nope, kv_norm) @ kv_b.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
    k_nope, value = torch.split(kv, [QK_NOPE_HEAD_DIM, V_HEAD_DIM], dim=-1)
    query = torch.cat((q_pass, _rotate_interleaved(q_rot, cos, sin)), dim=-1)
    k_rot = _rotate_interleaved(k_rot, cos, sin).expand(NUM_HEADS, seq_len, QK_ROPE_HEAD_DIM)  # shared by all heads
    key = torch.cat((k_nope, k_rot), dim=-1)
    attn = torch.cat([checkpoint(_attention, query[h:h + HEAD_CHUNK], key[h:h + HEAD_CHUNK],
                                 value[h:h + HEAD_CHUNK], hidden_keys, use_reentrant=False)
                      for h in range(0, NUM_HEADS, HEAD_CHUNK)])
    return attn.transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM) @ o_proj.T


def reference(*, hidden_states, cos, sin, topk_indices, q_a_proj_weight, q_a_layernorm_weight, q_b_proj_weight,
              kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight, grad_out):
    f64 = torch.float64
    batch, seq_len = hidden_states.shape[:2]
    device = hidden_states.device
    tensors = (q_a_proj_weight, q_a_layernorm_weight, q_b_proj_weight, kv_a_proj_with_mqa_weight,
               kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight)
    weights = [tensor.to(f64).requires_grad_() for tensor in tensors]
    half = QK_ROPE_HEAD_DIM // 2
    cos64, sin64 = cos[:, :half].to(f64), sin[:, :half].to(f64)  # the second half repeats the first
    future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu_(1)
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=f64, device=device)
    grad_weights = [torch.zeros_like(weight) for weight in weights]
    with torch.enable_grad():
        for b in range(batch):
            hidden_keys = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            hidden_keys.scatter_(1, topk_indices[b].long(), False)
            hidden_keys |= future
            x = hidden_states[b].to(f64).requires_grad_()
            out = _forward(x, cos64, sin64, hidden_keys, *weights)
            grads = torch.autograd.grad(out, [x, *weights], grad_out[b].to(f64))
            del out, hidden_keys
            grad_hidden_states[b] = grads[0]
            for total, grad in zip(grad_weights, grads[1:]):
                total += grad
            del grads
    result = {"grad_hidden_states": grad_hidden_states}
    result.update({f"grad_{name}": grad for name, grad in zip(WEIGHTS, grad_weights)})
    return result
