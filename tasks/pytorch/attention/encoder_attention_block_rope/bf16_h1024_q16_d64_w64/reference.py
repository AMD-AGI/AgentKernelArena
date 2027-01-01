"""Float64 reference of the ModernBERT-large attention block forward in a sliding_attention (local) layer
(Transformers ModernBertAttention, in training), used only for correctness.

Per sequence: the fused query, key and value projection (no bias), 16 heads of 64 channels; the rotary embedding of
the queries and keys with the given cos and sin tables, pairing channel i with i + 32; softmax attention with scale
1/sqrt(64) of the query at position p over the keys of its sequence at positions p - 64 .. p + 64 (non-causal, a
bidirectional window); and the output projection (no bias). Nothing is rounded.
"""
import torch

HEAD_DIM = 64
SLIDING_WINDOW = 64  # largest |query position - key position| a query attends (config.sliding_window)
SCALING = HEAD_DIM ** -0.5
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference(*, hidden_states, cos, sin, wqkv_weight, wo_weight):
    batch, length, hidden = hidden_states.shape
    heads = hidden // HEAD_DIM
    device = hidden_states.device
    w_qkv, w_o = wqkv_weight.double(), wo_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        q, k, v = (hidden_states[b].double() @ w_qkv.T).view(length, 3, heads, HEAD_DIM).unbind(1)
        q = (q * cos64 + _rotate_half(q) * sin64).transpose(0, 1)  # [heads, seq_len, head_dim]
        k = (k * cos64 + _rotate_half(k) * sin64).transpose(0, 1)
        v = v.transpose(0, 1)
        attention = torch.empty(length, heads, HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            first, last = max(0, start - SLIDING_WINDOW), min(length, stop + SLIDING_WINDOW)  # keys the block sees
            scores = torch.einsum("hqd,hkd->hqk", q[:, start:stop], k[:, first:last]) * SCALING
            distance = positions[start:stop, None] - positions[None, first:last]
            weights = _softmax(scores.masked_fill(distance.abs() > SLIDING_WINDOW, float("-inf")))
            attention[start:stop] = torch.einsum("hqk,hkd->qhd", weights, v[:, first:last])
            del scores, weights
        out[b] = attention.view(length, hidden) @ w_o.T
    return out
