"""Float64 reference of the Gemma 3 27B sliding-window attention block forward (Transformers Gemma3Attention in a
sliding_attention layer, in training), used only for correctness.

Per sequence: the q, k and v projections; the RMS norm of every query and key head over its 128 channels (epsilon
1e-6), times 1 + q_norm_weight and 1 + k_norm_weight; the rotary embedding of the queries and keys with the given cos
and sin tables, pairing channel i with i + 64; softmax attention with scale 168^-0.5 over the keys at positions
p - 1023 .. p of the query at position p, query head h reading key/value head h // 2; and the output projection.
Nothing is rounded.
"""
import torch

HEAD_DIM = 128
SLIDING_WINDOW = 1024  # keys a query attends, its own position included
EPSILON = 1e-6  # rms_norm_eps
SCALING = 168 ** -0.5  # Gemma3Attention.scaling: query_pre_attn_scalar ** -0.5
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight):
    return x * (x.square().mean(-1, keepdim=True) + EPSILON) ** -0.5 * (1 + weight)


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
              k_norm_weight):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    g_q, g_k = q_norm_weight.double(), k_norm_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        q = _rms_norm((x @ w_q.T).view(length, heads, HEAD_DIM), g_q)
        k = _rms_norm((x @ w_k.T).view(length, kv_heads, HEAD_DIM), g_k)
        v = (x @ w_v.T).view(length, kv_heads, HEAD_DIM).transpose(0, 1)  # [kv_heads, seq_len, head_dim]
        q = q * cos64 + _rotate_half(q) * sin64
        k = (k * cos64 + _rotate_half(k) * sin64).transpose(0, 1)
        del x
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim].
        q = q.view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        attention = torch.empty(length, kv_heads, group, HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            first = max(0, start - SLIDING_WINDOW + 1)  # the oldest key any query of the block sees
            scores = torch.einsum("hgqd,hkd->hgqk", q[:, :, start:stop], k[:, first:stop]) * SCALING
            distance = positions[start:stop, None] - positions[None, first:stop]
            hidden_keys = (distance < 0) | (distance >= SLIDING_WINDOW)
            weights = _softmax(scores.masked_fill(hidden_keys, float("-inf")))
            attention[start:stop] = torch.einsum("hgqk,hkd->qhgd", weights, v[:, first:stop])
            del scores, weights
        out[b] = attention.view(length, heads * HEAD_DIM) @ w_o.T
    return out
