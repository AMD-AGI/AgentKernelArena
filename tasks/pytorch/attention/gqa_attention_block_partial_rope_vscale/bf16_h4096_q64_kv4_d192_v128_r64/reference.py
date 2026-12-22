"""Float64 reference of the MiMo-V2-Flash full-attention block forward (Transformers MiMoV2FlashAttention in a
full-attention layer, in training), used only for correctness.

Per sequence: the q, k and v projections (no biases), the values times 0.707; the rotary embedding of the first 64 of
the 192 channels of every query and key head with the given cos and sin tables (x * cos + rotate_half(x) * sin over
those channels, rotating channel i with channel i + 32), the other 128 channels unchanged; for each query head h,
causal softmax attention with scale 192^-0.5 over the keys of key/value head h // 16 at positions 0 .. p of a query at
position p; and the output projection of the 64 heads of 128 channels. Nothing is rounded.
"""
import torch

HEAD_DIM = 192
V_HEAD_DIM = 128
ROTARY_DIM = 64
VALUE_SCALE = 0.707
Q_BLOCK = 512  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate(x, cos, sin):
    """apply_rotary_pos_emb on one tensor: the first ROTARY_DIM channels rotated, the rest passed through."""
    rot, rest = x[..., :ROTARY_DIM], x[..., ROTARY_DIM:]
    half = ROTARY_DIM // 2
    rotated = torch.cat((-rot[..., half:], rot[..., :half]), dim=-1)
    return torch.cat((rot * cos + rotated * sin, rest), dim=-1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        q = _rotate((x @ w_q.T).view(length, heads, HEAD_DIM), cos64, sin64)
        k = _rotate((x @ w_k.T).view(length, kv_heads, HEAD_DIM), cos64, sin64).transpose(0, 1)
        v = ((x @ w_v.T) * VALUE_SCALE).view(length, kv_heads, V_HEAD_DIM).transpose(0, 1)  # [kv_heads, seq_len, 128]
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim].
        q = q.view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        attention = torch.empty(length, kv_heads, group, V_HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            scores = torch.einsum("hgqd,hkd->hgqk", q[:, :, start:stop], k[:, :stop]) * HEAD_DIM ** -0.5
            future = positions[start:stop, None] < positions[None, :stop]
            weights = _softmax(scores.masked_fill(future, float("-inf")))
            attention[start:stop] = torch.einsum("hgqk,hkd->qhgd", weights, v[:, :stop])
            del scores, weights
        out[b] = attention.view(length, heads * V_HEAD_DIM) @ w_o.T
    return out
