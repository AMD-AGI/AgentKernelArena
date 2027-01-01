"""Float64 reference of the BGE encoders' attention block forward (Transformers BertAttention and XLMRobertaAttention
in training), used only for correctness.

Per sequence: the query, key and value projections with their biases; softmax attention of every query over every key
of its sequence (no mask) with scale 1/sqrt(64), per head of 64 channels; the output projection with its bias; the
residual input added; and the LayerNorm over the 1024 channels (biased variance, the epsilon input inside the square
root) with its weight and bias. Nothing is rounded.
"""
import torch

HEAD_DIM = 64
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def reference(*, hidden_states, query_weight, query_bias, key_weight, key_bias, value_weight, value_bias,
              dense_weight, dense_bias, layer_norm_weight, layer_norm_bias, epsilon):
    batch, length, hidden = hidden_states.shape
    heads = hidden // HEAD_DIM
    device = hidden_states.device
    w_q, w_k, w_v, w_o = (w.double() for w in (query_weight, key_weight, value_weight, dense_weight))
    b_q, b_k, b_v, b_o = (b.double() for b in (query_bias, key_bias, value_bias, dense_bias))
    gamma, beta = layer_norm_weight.double(), layer_norm_bias.double()
    out = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    for b in range(batch):
        x = hidden_states[b].double()
        q = (x @ w_q.T + b_q).view(length, heads, HEAD_DIM).transpose(0, 1)  # [heads, seq_len, head_dim]
        k = (x @ w_k.T + b_k).view(length, heads, HEAD_DIM).transpose(0, 1)
        v = (x @ w_v.T + b_v).view(length, heads, HEAD_DIM).transpose(0, 1)
        attention = torch.empty(length, heads, HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            scores = torch.einsum("hqd,hkd->hqk", q[:, start:stop], k) * HEAD_DIM ** -0.5
            attention[start:stop] = torch.einsum("hqk,hkd->qhd", _softmax(scores), v)
            del scores
        y = attention.reshape(length, hidden) @ w_o.T + b_o + x
        centered = y - y.mean(-1, keepdim=True)
        variance = centered.square().mean(-1, keepdim=True)
        out[b] = centered * torch.rsqrt(variance + float(epsilon)) * gamma + beta
    return out
