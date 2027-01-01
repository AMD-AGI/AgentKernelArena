"""Float64 reference of the Phi-4 attention block forward (Transformers Phi3Attention in training), used only for
correctness.

Per sequence: the q, k and v projections (the row blocks of the module's fused qkv_proj); the rotary embedding with the
given cos and sin tables, pairing channel i with i + 64; causal softmax attention with scale 1/sqrt(128), query head h
reading key/value head h // 4; and the output projection. Nothing is rounded.
"""
import torch

HEAD_DIM = 128
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        q = (x @ w_q.T).view(length, heads, HEAD_DIM)
        k = (x @ w_k.T).view(length, kv_heads, HEAD_DIM)
        v = (x @ w_v.T).view(length, kv_heads, HEAD_DIM).transpose(0, 1)  # [kv_heads, seq_len, head_dim]
        q = q * cos64 + _rotate_half(q) * sin64
        k = (k * cos64 + _rotate_half(k) * sin64).transpose(0, 1)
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
