"""Float64 reference of the BGE encoders' attention block backward (the vector-Jacobian product of Transformers
BertAttention and XLMRobertaAttention in training), used only for correctness.

torch.autograd.grad through the float64 forward of the bert_attention_block reference, per sequence: the query, key and
value projections with their biases; softmax attention of every query over every key of its sequence (no mask) with
scale 1/sqrt(64), per head of 64 channels; the output projection with its bias; the residual input added; and the
LayerNorm over the 1024 channels (biased variance, the epsilon input inside the square root) with its weight and
bias. The attention output is computed first, one block of 1024 queries at a time; the output projection, the residual
and the LayerNorm are differentiated as one graph, which gives the attention output's gradient; then the attention is
differentiated one block of queries at a time (its gradients with respect to q, k and v add up over the blocks), and the
projections with those gradients. Sequences are independent: grad_hidden_states is written per sequence and the
parameter gradients add up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 64
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    # The maximum is a constant shift of each row, which the softmax cancels, so it carries no gradient.
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    return weights / weights.sum(-1, keepdim=True)


def _attention(q, k, v):
    """q [heads, n, head_dim] against k and v [heads, seq_len, head_dim]; returns [n, heads, head_dim]."""
    scores = torch.einsum("hqd,hkd->hqk", q, k) * HEAD_DIM ** -0.5
    return torch.einsum("hqk,hkd->qhd", _softmax(scores), v)


def reference(*, hidden_states, query_weight, query_bias, key_weight, key_bias, value_weight, value_bias,
              dense_weight, dense_bias, layer_norm_weight, layer_norm_bias, epsilon, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = hidden // HEAD_DIM
    device = hidden_states.device
    projections = [t.double().requires_grad_() for t in (
        query_weight, query_bias, key_weight, key_bias, value_weight, value_bias)]
    w_q, b_q, w_k, b_k, w_v, b_v = projections
    output = [t.double().requires_grad_() for t in (dense_weight, dense_bias, layer_norm_weight, layer_norm_bias)]
    w_o, b_o, gamma, beta = output
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    totals = [torch.zeros_like(t) for t in projections + output]
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = (x @ w_q.T + b_q).view(length, heads, HEAD_DIM)
            k = (x @ w_k.T + b_k).view(length, heads, HEAD_DIM)
            v = (x @ w_v.T + b_v).view(length, heads, HEAD_DIM)
        q_all, k_all, v_all = (t.detach().transpose(0, 1) for t in (q, k, v))  # [heads, seq_len, head_dim]
        attention = torch.empty(length, heads, HEAD_DIM, dtype=torch.float64, device=device)
        for start in range(0, length, Q_BLOCK):
            attention[start:start + Q_BLOCK] = _attention(q_all[:, start:start + Q_BLOCK], k_all, v_all)
        with torch.enable_grad():
            a = attention.view(length, hidden).requires_grad_()
            y = a @ w_o.T + b_o + x
            centered = y - y.mean(-1, keepdim=True)
            variance = centered.square().mean(-1, keepdim=True)
            out = centered * torch.rsqrt(variance + float(epsilon)) * gamma + beta
        grad_a, grad_x, *grad_output = torch.autograd.grad(out, (a, x, *output), grad_out[b].double())
        grad_a = grad_a.view(length, heads, HEAD_DIM)
        grad_q = torch.empty_like(q_all)
        grad_k, grad_v = torch.zeros_like(k_all), torch.zeros_like(v_all)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (q_all[:, start:stop], k_all, v_all)]
                block = _attention(*leaves)
            block_q, block_k, block_v = torch.autograd.grad(block, leaves, grad_a[start:stop])
            grad_q[:, start:stop] = block_q
            grad_k += block_k
            grad_v += block_v
            del leaves, block, block_q, block_k, block_v
        grad_x_projections, *grad_projections = torch.autograd.grad(
            (q, k, v), (x, *projections), tuple(g.transpose(0, 1) for g in (grad_q, grad_k, grad_v)))
        grad_hidden_states[b] = grad_x + grad_x_projections
        for total, grad in zip(totals, grad_projections + grad_output):
            total += grad
        del x, q, k, v, q_all, k_all, v_all, attention, a, y, out, grad_a, grad_q, grad_k, grad_v
    return (grad_hidden_states, *totals)
