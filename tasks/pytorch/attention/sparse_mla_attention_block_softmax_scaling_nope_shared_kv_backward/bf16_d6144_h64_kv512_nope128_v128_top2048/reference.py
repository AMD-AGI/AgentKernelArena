"""Float64 reference of Mistral Large 4's sparse MLA attention block backward on its NoPE layers that reuse an earlier
layer's normalized latent (the vector-Jacobian product of MistralLarge4TextAttention for a layer without rotary
embedding that reads the kv_latent input), for correctness only.

torch.autograd.grad through the float64 forward of MistralLarge4TextAttention.forward of the pinned Transformers file
in training, over the indexer's given selections: the query projection, the key and value expansion of the given
latent (no rotary part: 128 query/key channels per head), the softmax scaling of the query of head h at position s by
softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h], softmax attention of query s over the keys t <= s
listed in topk_indices[b, s] (the module's causal mask and the indexer's mask together) and the output projection.
The latent is a floating-point input, so it gets a gradient (it flows back to the layer that computed it). Sequences
are independent, so they are differentiated one at a time: grad_hidden_states and grad_kv_latent are written per
sequence and the parameter gradients add up over the sequences in float64. The attention of each few heads is
recomputed in the backward (torch.utils.checkpoint), so the float64 scores of an 8192-token sequence are never all
held at once. The softmax is written out as exp(x - max) / sum: torch.softmax in float64 on the MI355X has errors of
about 2e-8 on rows longer than 1024. Nothing is rounded.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint

NUM_HEADS = 64
QK_NOPE_HEAD_DIM = 128  # 64 + 64: the rotary part is 0 on NoPE layers
V_HEAD_DIM = 128
# qk_head_dim stays 128, and yarn_apply_mscale leaves its ** -0.5 unchanged: the rope parameters have no mscale_all_dim
SOFTMAX_SCALE = QK_NOPE_HEAD_DIM ** -0.5
HEAD_CHUNK = 8
PARAMETERS = ("q_proj_weight", "softmax_scaling_scale", "softmax_scaling_bias", "kv_b_proj_weight", "o_proj_weight")


def _attention(query, key, value, hidden_keys):
    """Softmax attention of a few heads over each query's listed causal keys: [h, S, 128] queries, keys and values;
    hidden_keys [S, S] is True where key t is not attended by query s."""
    scores = (query @ key.transpose(-1, -2) * SOFTMAX_SCALE).masked_fill(hidden_keys, -math.inf)
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    return (weights / weights.sum(-1, keepdim=True)) @ value


def _forward(x, latent, log_pos, hidden_keys, q_proj, scaling_scale, scaling_bias, kv_b, o_proj):
    """MistralLarge4TextAttention.forward of one sequence x [S, hidden] with its latent [S, 512]."""
    seq_len = x.shape[0]
    factor = scaling_scale[:, None] * log_pos + scaling_bias[:, None]  # [heads, seq]
    query = (x @ q_proj.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1) * factor[..., None]
    kv = (latent @ kv_b.T).view(seq_len, NUM_HEADS, -1).transpose(0, 1)
    key, value = torch.split(kv, [QK_NOPE_HEAD_DIM, V_HEAD_DIM], dim=-1)
    attn = torch.cat([checkpoint(_attention, query[h:h + HEAD_CHUNK], key[h:h + HEAD_CHUNK],
                                 value[h:h + HEAD_CHUNK], hidden_keys, use_reentrant=False)
                      for h in range(0, NUM_HEADS, HEAD_CHUNK)])
    return attn.transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM) @ o_proj.T


def reference(*, hidden_states, kv_latent, topk_indices, q_proj_weight, softmax_scaling_scale, softmax_scaling_bias,
              kv_b_proj_weight, o_proj_weight, grad_out):
    f64 = torch.float64
    batch, seq_len = hidden_states.shape[:2]
    device = hidden_states.device
    tensors = (q_proj_weight, softmax_scaling_scale, softmax_scaling_bias, kv_b_proj_weight, o_proj_weight)
    parameters = [tensor.to(f64).requires_grad_() for tensor in tensors]
    log_pos = torch.arange(1, seq_len + 1, device=device, dtype=f64).log()
    future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu_(1)
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=f64, device=device)
    grad_kv_latent = torch.empty(kv_latent.shape, dtype=f64, device=device)
    grad_parameters = [torch.zeros_like(parameter) for parameter in parameters]
    with torch.enable_grad():
        for b in range(batch):
            hidden_keys = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            hidden_keys.scatter_(1, topk_indices[b].long(), False)
            hidden_keys |= future
            x = hidden_states[b].to(f64).requires_grad_()
            latent = kv_latent[b].to(f64).requires_grad_()
            out = _forward(x, latent, log_pos, hidden_keys, *parameters)
            grads = torch.autograd.grad(out, [x, latent, *parameters], grad_out[b].to(f64))
            del out, hidden_keys
            grad_hidden_states[b] = grads[0]
            grad_kv_latent[b] = grads[1]
            for total, grad in zip(grad_parameters, grads[2:]):
                total += grad
            del grads
    result = {"grad_hidden_states": grad_hidden_states, "grad_kv_latent": grad_kv_latent}
    result.update({f"grad_{name}": grad for name, grad in zip(PARAMETERS, grad_parameters)})
    return result
