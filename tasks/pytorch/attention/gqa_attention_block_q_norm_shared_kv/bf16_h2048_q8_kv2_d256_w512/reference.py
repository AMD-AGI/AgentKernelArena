"""Float64 reference of the Gemma 3n E4B sliding-window attention block forward in a layer that reuses keys and values
(Transformers Gemma3nTextAttention in a sliding_attention layer with kv_sharing_modes "reuse", in training), used only
for correctness.

Per sequence: the q projection; the RMS norm of every query head over its 256 channels (epsilon 1e-6), times
q_norm_weight; the rotary embedding of the queries with the given cos and sin tables, pairing channel i with i + 128;
softmax attention with scale 1 of the query at position p over the given keys and values at positions p - 511 .. p,
query head h reading key/value head h // 4; and the output projection. Nothing is rounded.
"""
import torch

HEAD_DIM = 256
SLIDING_WINDOW = 512  # keys a query attends, its own position included
EPSILON = 1e-6  # rms_norm_eps
SCALING = 1.0  # Gemma3nTextAttention.scaling
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight):
    return x * (x.square().mean(-1, keepdim=True) + EPSILON) ** -0.5 * weight


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference(*, hidden_states, cos, sin, key_states, value_states, q_proj_weight, o_proj_weight, q_norm_weight):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = key_states.shape[1]
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_o, g_q = q_proj_weight.double(), o_proj_weight.double(), q_norm_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        q = _rms_norm((hidden_states[b].double() @ w_q.T).view(length, heads, HEAD_DIM), g_q)
        q = q * cos64 + _rotate_half(q) * sin64
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim]; keys and values
        # [kv_heads, seq_len, head_dim].
        q = q.view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        k, v = key_states[b].double(), value_states[b].double()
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
        del q, k, v, attention
    return out
