"""Float64 reference of the GPT-OSS-120B sliding-window attention block forward (Transformers GptOssAttention in a
sliding-attention layer, in training), used only for correctness.

Per sequence: the q, k and v projections with their biases; the rotary embedding with the given cos and sin tables,
rotating channel i with channel i + 32; for each query head h, softmax attention with scale 1/8 over the keys of key/value
head h // 8 at positions p - 127 .. p (the query's own position p and the 127 before it) together with the head's sink
logit, which takes part in the softmax but has no value; and the output projection with its bias. Nothing is rounded.
"""
import torch

HEAD_DIM = 64
SLIDING_WINDOW = 128
Q_BLOCK = 512  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def reference(*, hidden_states, cos, sin, q_proj_weight, q_proj_bias, k_proj_weight, k_proj_bias, v_proj_weight,
              v_proj_bias, o_proj_weight, o_proj_bias, sinks):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight))
    b_q, b_k, b_v, b_o = (b.double() for b in (q_proj_bias, k_proj_bias, v_proj_bias, o_proj_bias))
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim // 2]
    sink = sinks.double().view(kv_heads, group, 1, 1)
    positions = torch.arange(length, device=device)
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        q = _rotate((x @ w_q.T + b_q).view(length, heads, HEAD_DIM), cos64, sin64)
        k = _rotate((x @ w_k.T + b_k).view(length, kv_heads, HEAD_DIM), cos64, sin64).transpose(0, 1)
        v = (x @ w_v.T + b_v).view(length, kv_heads, HEAD_DIM).transpose(0, 1)  # [kv_heads, seq_len, head_dim]
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim].
        q = q.view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        attention = torch.empty(length, kv_heads, group, HEAD_DIM, dtype=torch.float64, device=device)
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
        out[b] = attention.view(length, heads * HEAD_DIM) @ w_o.T + b_o
    return out
