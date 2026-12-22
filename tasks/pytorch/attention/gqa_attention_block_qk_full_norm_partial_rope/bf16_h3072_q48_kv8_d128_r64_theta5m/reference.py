"""Float64 reference of the MiniMax-M2.7 attention block forward (Transformers MiniMaxM2Attention in training), used only
for correctness.

Per sequence: the q, k and v projections; one RMS norm over all 6144 query channels of a token and one over all 1024 key
channels (epsilon 1e-6, then the 6144- and 1024-channel norm weights), before the split into heads; the rotary embedding
of the first 64 channels of every query and key head with the given cos and sin tables, pairing channel i with i + 32,
channels 64-127 unchanged; causal softmax attention with scale 1/sqrt(128), query head h reading key/value head h // 6;
and the output projection. Nothing is rounded.
"""
import torch

HEAD_DIM = 128
EPSILON = 1e-6  # config.json rms_norm_eps
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON) * weight


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate(x, cos, sin):
    """Rotary embedding of the leading cos.shape[-1] channels; the others pass unchanged."""
    rotary = cos.shape[-1]
    half = rotary // 2
    x_rot, x_pass = x[..., :rotary], x[..., rotary:]
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    return torch.cat((x_rot * cos + rotated * sin, x_pass), dim=-1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
              k_norm_weight):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    g_q, g_k = q_norm_weight.double(), k_norm_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        # The norms span every head of the token: [seq_len, heads * head_dim], then the split into heads.
        q = _rms_norm(x @ w_q.T, g_q).view(length, heads, HEAD_DIM)
        k = _rms_norm(x @ w_k.T, g_k).view(length, kv_heads, HEAD_DIM)
        v = (x @ w_v.T).view(length, kv_heads, HEAD_DIM).transpose(0, 1)  # [kv_heads, seq_len, head_dim]
        q = _rotate(q, cos64, sin64)
        k = _rotate(k, cos64, sin64).transpose(0, 1)
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim].
        q = q.view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        attention = torch.empty(length, kv_heads, group, HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            scores = torch.einsum("hgqd,hkd->hgqk", q[:, :, start:stop], k[:, :stop]) * HEAD_DIM ** -0.5
            future = positions[start:stop, None] < positions[None, :stop]
            weights = _softmax(scores.masked_fill(future, float("-inf")))
            attention[start:stop] = torch.einsum("hgqk,hkd->qhgd", weights, v[:, :stop])
            del scores, weights
        out[b] = attention.view(length, heads * HEAD_DIM) @ w_o.T
    return out
