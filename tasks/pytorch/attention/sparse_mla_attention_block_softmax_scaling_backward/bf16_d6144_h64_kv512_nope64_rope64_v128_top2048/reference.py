"""Float64 reference of Mistral Large 4's sparse MLA attention block backward on its RoPE layers (the vector-Jacobian
product of MistralLarge4TextAttention for a layer with RoPE that computes its own latent KV), for correctness only.

torch.autograd.grad through the float64 forward of MistralLarge4TextAttention.forward of the pinned Transformers file
in training, over the indexer's given selections: the query projection, the latent projection with its RMS norm, the
interleaved rotation with the given tables, the softmax scaling of the query of head h at position s by
softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h], softmax attention of query s over the keys t <= s
listed in topk_indices[b, s] (the module's causal mask and the indexer's mask together) and the output projection.
The rotary tables are differentiated too: Mistral Large 4's rotary embedding scales its frequencies by a trainable
exp(alpha), so in training the gradient reaches cos and sin (the module reads only their first 32 columns). Sequences
are independent, so they are differentiated one at a time: grad_hidden_states is written per sequence and the
gradients of the parameters and the tables add up over the sequences in float64. The attention of each few heads is
recomputed in the backward (torch.utils.checkpoint), so the float64 scores of an 8192-token sequence are never all held
at once. The softmax is written out as exp(x - max) / sum: torch.softmax in float64 on the MI355X has errors of about
2e-8 on rows longer than 1024. Nothing is rounded.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint

NUM_HEADS = 64
QK_NOPE_HEAD_DIM = 64
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
KV_LORA_RANK = 512
EPSILON = 1e-5  # config.json rms_norm_eps, which kv_a_layernorm reads
# yarn_apply_mscale leaves qk_head_dim ** -0.5 unchanged: the rope parameters have no mscale_all_dim
SOFTMAX_SCALE = (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) ** -0.5
HEAD_CHUNK = 8
PARAMETERS = ("q_proj_weight", "softmax_scaling_scale", "softmax_scaling_bias", "kv_a_proj_with_mqa_weight",
              "kv_a_layernorm_weight", "kv_b_proj_weight", "o_proj_weight")


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    """apply_rotary_pos_emb_interleave: pairs (x0, x1), (x2, x3), ... rotated by one angle each, evens then odds."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _attention(query, key, value, hidden_keys):
    """Softmax attention of a few heads over each query's listed causal keys: [h, S, 128] queries and keys, [h, S, 128]
    values; hidden_keys [S, S] is True where key t is not attended by query s."""
    scores = (query @ key.transpose(-1, -2) * SOFTMAX_SCALE).masked_fill(hidden_keys, -math.inf)
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    return (weights / weights.sum(-1, keepdim=True)) @ value


def _forward(x, cos, sin, log_pos, hidden_keys, q_proj, scaling_scale, scaling_bias, kv_a, kv_norm, kv_b, o_proj):
    """MistralLarge4TextAttention.forward of one sequence x [S, hidden] over its selections."""
    seq_len = x.shape[0]
    q = (x @ q_proj.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
    q_pass, q_rot = torch.split(q, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
    kv_nope, k_rot = torch.split(x @ kv_a.T, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    kv = (_rms_norm(kv_nope, kv_norm) @ kv_b.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
    k_nope, value = torch.split(kv, [QK_NOPE_HEAD_DIM, V_HEAD_DIM], dim=-1)
    factor = scaling_scale[:, None] * log_pos + scaling_bias[:, None]  # [heads, seq]
    query = torch.cat((q_pass, _rotate_interleaved(q_rot, cos, sin)), dim=-1) * factor[..., None]
    k_rot = _rotate_interleaved(k_rot, cos, sin).expand(NUM_HEADS, seq_len, QK_ROPE_HEAD_DIM)  # shared by all heads
    key = torch.cat((k_nope, k_rot), dim=-1)
    attn = torch.cat([checkpoint(_attention, query[h:h + HEAD_CHUNK], key[h:h + HEAD_CHUNK],
                                 value[h:h + HEAD_CHUNK], hidden_keys, use_reentrant=False)
                      for h in range(0, NUM_HEADS, HEAD_CHUNK)])
    return attn.transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM) @ o_proj.T


def reference(*, hidden_states, cos, sin, topk_indices, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias,
              kv_a_proj_with_mqa_weight, kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight, grad_out):
    f64 = torch.float64
    batch, seq_len = hidden_states.shape[:2]
    device = hidden_states.device
    tensors = (q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_a_proj_with_mqa_weight,
               kv_a_layernorm_weight, kv_b_proj_weight, o_proj_weight)
    parameters = [tensor.to(f64).requires_grad_() for tensor in tensors]
    half = QK_ROPE_HEAD_DIM // 2
    # The tables depend on the rotary embedding's trainable alpha, so they get gradients; the module reads only their
    # first half (the second repeats it), so the second half's gradient is zero.
    tables = [cos.to(f64).requires_grad_(), sin.to(f64).requires_grad_()]
    log_pos = torch.arange(1, seq_len + 1, device=device, dtype=f64).log()
    future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu_(1)
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=f64, device=device)
    grad_parameters = [torch.zeros_like(parameter) for parameter in parameters + tables]
    with torch.enable_grad():
        for b in range(batch):
            hidden_keys = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            hidden_keys.scatter_(1, topk_indices[b].long(), False)
            hidden_keys |= future
            x = hidden_states[b].to(f64).requires_grad_()
            out = _forward(x, tables[0][:, :half], tables[1][:, :half], log_pos, hidden_keys, *parameters)
            grads = torch.autograd.grad(out, [x, *parameters, *tables], grad_out[b].to(f64))
            del out, hidden_keys
            grad_hidden_states[b] = grads[0]
            for total, grad in zip(grad_parameters, grads[1:]):
                total += grad
            del grads
    result = {"grad_hidden_states": grad_hidden_states}
    result.update({f"grad_{name}": grad for name, grad in zip(PARAMETERS + ("cos", "sin"), grad_parameters)})
    return result
