"""Mistral Large 4's sparse-attention indexer in float64: MistralLarge4TextIndexer.forward of the pinned Transformers
file for a RoPE layer.

The softmax-scaling factor of head h at position s, scale_h L(s) + bias_h with L(s) = log(s + 1), multiplies all 128
channels of the head's query before the rotation (which commutes with it); the factor is exact here (the module rounds
L(s), its product with the scale and the sum with the bias to bfloat16, which the inputs' margin covers).

Training: no cache, the causal mask over each whole sequence. One sequence and a chunk of query rows at a time, so
the float64 per-head scores of an 8192-token sequence stay small. A query at position s < 2048 keeps every causal
key; the module's top-k fills the rest of its row with masked future keys (any of them when seq_len > 2048), which
the attention never reads, and the task fixes those to the next positions, so the row is 0 .. min(2048, seq_len) - 1.
Rows are returned in ascending key order.
"""
import torch

N_HEADS = 32
HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
INDEX_TOPK = 2048
EPSILON = 1e-6          # q_input_norm and k_norm: nn.LayerNorm(..., eps=1e-6)
ROW_CHUNK = 128


def _rotate_interleaved(x, cos, sin):
    """apply_rotary_pos_emb_interleave: pairs (x0, x1), (x2, x3), ... rotated by one angle each, evens then odds."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _rope(x, cos, sin):
    """The interleaved rotation of the first QK_ROPE_HEAD_DIM channels; the others pass."""
    return torch.cat((_rotate_interleaved(x[..., :QK_ROPE_HEAD_DIM], cos, sin), x[..., QK_ROPE_HEAD_DIM:]), dim=-1)


def _layer_norm(x, weight, bias):
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).square().mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + EPSILON) * weight + bias


def reference(*, hidden_states, cos, sin, q_input_norm_weight, q_input_norm_bias, wq_b_weight, softmax_scaling_scale,
              softmax_scaling_bias, wk_weight, k_norm_weight, k_norm_bias, weights_proj_weight):
    f64 = torch.float64
    batch, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    topk = min(INDEX_TOPK, seq_len)
    out = torch.arange(topk, dtype=torch.int32, device=device).expand(batch, seq_len, topk).contiguous()
    if seq_len <= topk:
        return out
    wq, wk, wp = wq_b_weight.to(f64), wk_weight.to(f64), weights_proj_weight.to(f64)
    q_gamma, q_beta = q_input_norm_weight.to(f64), q_input_norm_bias.to(f64)
    gamma, beta = k_norm_weight.to(f64), k_norm_bias.to(f64)
    half = QK_ROPE_HEAD_DIM // 2
    cos64, sin64 = cos[:, :half].to(f64), sin[:, :half].to(f64)  # the second half repeats the first
    log_pos = torch.arange(1, seq_len + 1, device=device, dtype=f64).log()
    factor = log_pos[:, None] * softmax_scaling_scale.to(f64) + softmax_scaling_bias.to(f64)   # [seq_len, heads]
    for b in range(batch):
        x = hidden_states[b].to(f64)
        k = _rope(_layer_norm(x @ wk.T, gamma, beta), cos64, sin64)                       # [seq_len, 128]
        weights = (x @ wp.T) * N_HEADS ** -0.5                                            # [seq_len, 32]
        for start in range(topk, seq_len, ROW_CHUNK):
            rows = torch.arange(start, min(start + ROW_CHUNK, seq_len), device=device)
            keys = int(rows[-1]) + 1
            q = (_layer_norm(x[rows], q_gamma, q_beta) @ wq.T).view(rows.numel(), N_HEADS, HEAD_DIM)
            q = _rope(q * factor[rows, :, None], cos64[rows, None], sin64[rows, None])
            scores = torch.einsum("rhd,td->rht", q, k[:keys]).mul_(HEAD_DIM ** -0.5).relu_()
            index_scores = torch.einsum("rh,rht->rt", weights[rows], scores)
            future = torch.arange(keys, device=device)[None, :] > rows[:, None]
            index_scores.masked_fill_(future, float("-inf"))
            out[b, rows] = index_scores.topk(topk, dim=-1).indices.sort(dim=-1).values.to(torch.int32)
            del q, scores, index_scores
    return out
