"""Float64 reference of the MiMo-V2-Flash sliding-window attention block forward (Transformers MiMoV2FlashAttention in a
sliding-attention layer, in training), used only for correctness.

Per sequence: the q, k and v projections (no biases), the values times 0.707; the rotary embedding of the first 64 of
the 192 channels of every query and key head with the given cos and sin tables (x * cos + rotate_half(x) * sin over
those channels, rotating channel i with channel i + 32), the other 128 channels unchanged; for each query head h,
softmax attention with scale 192^-0.5 over the keys of key/value head h // 8 at positions p - 128 .. p (the query's own
position p and the 128 before it) together with the head's sink logit, which takes part in the softmax but has no
value; and the output projection of the 64 heads of 128 channels. Nothing is rounded.
"""
import torch

HEAD_DIM = 192
V_HEAD_DIM = 128
ROTARY_DIM = 64
SLIDING_WINDOW = 129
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


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, sinks):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    sink = sinks.double().view(kv_heads, group, 1, 1)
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
            first = max(0, start - SLIDING_WINDOW + 1)
            scores = torch.einsum("hgqd,hkd->hgqk", q[:, :, start:stop], k[:, first:stop]) * HEAD_DIM ** -0.5
            offset = positions[start:stop, None] - positions[None, first:stop]
            hidden_key = (offset < 0) | (offset >= SLIDING_WINDOW)
            scores = scores.masked_fill(hidden_key, float("-inf"))
            logits = torch.cat((scores, sink.expand(-1, -1, stop - start, 1)), dim=-1)
            weights = _softmax(logits)[..., :-1]
            attention[start:stop] = torch.einsum("hgqk,hkd->qhgd", weights, v[:, first:stop])
            del scores, logits, weights
        out[b] = attention.view(length, heads * V_HEAD_DIM) @ w_o.T
    return out
