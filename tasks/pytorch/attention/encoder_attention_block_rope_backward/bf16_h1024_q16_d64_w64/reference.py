"""Float64 reference of the ModernBERT-large attention block backward in a sliding_attention (local) layer (the
vector-Jacobian product of Transformers ModernBertAttention in training), used only for correctness.

torch.autograd.grad through the float64 forward of the encoder_attention_block_rope reference, per sequence: the fused
query, key and value projection (no bias), 16 heads of 64 channels; the rotary embedding of the queries and keys with
the given cos and sin tables, pairing channel i with i + 32; softmax attention with scale 1/sqrt(64) of the query at
position p over the keys of its sequence at positions p - 64 .. p + 64 (non-causal, a bidirectional window); and the
output projection (no bias). The attention output is computed first, one block of 1024 queries at a time against the
keys within 64 positions of the block; the output projection's weight gradient and the attention output's gradient
follow from it and grad_out; then the attention is differentiated one block of queries at a time (its gradients with
respect to the rotated queries, the rotated keys and the values add up over the blocks), and the rotary embedding and
the projection with those gradients. Sequences are independent: grad_hidden_states is written per sequence and the
weight gradients add up over the sequences. cos and sin are buffers and get no gradient. Nothing is rounded.
"""
import torch

HEAD_DIM = 64
SLIDING_WINDOW = 64  # largest |query position - key position| a query attends (config.sliding_window)
SCALING = HEAD_DIM ** -0.5
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    # The maximum is a constant shift of each row, which the softmax cancels, so it carries no gradient.
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _attention(q, k, v, outside):
    """q [heads, n, head_dim] against k and v [heads, m, head_dim], with the [n, m] pairs outside the window masked;
    returns [n, heads, head_dim]."""
    scores = torch.einsum("hqd,hkd->hqk", q, k) * SCALING
    return torch.einsum("hqk,hkd->qhd", _softmax(scores.masked_fill(outside, float("-inf"))), v)


def reference(*, hidden_states, cos, sin, wqkv_weight, wo_weight, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = hidden // HEAD_DIM
    device = hidden_states.device
    w_qkv = wqkv_weight.double().requires_grad_()
    w_o = wo_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    positions = torch.arange(length, device=device)
    blocks = []
    for start in range(0, length, Q_BLOCK):
        stop = min(start + Q_BLOCK, length)
        first, last = max(0, start - SLIDING_WINDOW), min(length, stop + SLIDING_WINDOW)  # keys the block sees
        outside = (positions[start:stop, None] - positions[None, first:last]).abs() > SLIDING_WINDOW
        blocks.append((start, stop, first, last, outside))
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    grad_wqkv = torch.zeros_like(w_qkv)
    grad_wo = torch.zeros_like(w_o)
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q, k, v = (x @ w_qkv.T).view(length, 3, heads, HEAD_DIM).unbind(1)
            q = (q * cos64 + _rotate_half(q) * sin64).transpose(0, 1)  # [heads, seq_len, head_dim]
            k = (k * cos64 + _rotate_half(k) * sin64).transpose(0, 1)
            v = v.transpose(0, 1)
        q_all, k_all, v_all = (t.detach() for t in (q, k, v))
        attention = torch.empty(length, heads, HEAD_DIM, dtype=torch.float64, device=device)
        for start, stop, first, last, outside in blocks:
            attention[start:stop] = _attention(q_all[:, start:stop], k_all[:, first:last], v_all[:, first:last],
                                               outside)
        dy = grad_out[b].double()
        grad_wo += dy.T @ attention.view(length, hidden)
        grad_a = (dy @ w_o).view(length, heads, HEAD_DIM)
        grad_q = torch.empty_like(q_all)
        grad_k, grad_v = torch.zeros_like(k_all), torch.zeros_like(v_all)
        for start, stop, first, last, outside in blocks:
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (
                    q_all[:, start:stop], k_all[:, first:last], v_all[:, first:last])]
                block = _attention(*leaves, outside)
            block_q, block_k, block_v = torch.autograd.grad(block, leaves, grad_a[start:stop])
            grad_q[:, start:stop] = block_q
            grad_k[:, first:last] += block_k
            grad_v[:, first:last] += block_v
            del leaves, block, block_q, block_k, block_v
        grad_x, grad_w = torch.autograd.grad((q, k, v), (x, w_qkv), (grad_q, grad_k, grad_v))
        grad_hidden_states[b] = grad_x
        grad_wqkv += grad_w
        del x, q, k, v, q_all, k_all, v_all, attention, grad_a, grad_q, grad_k, grad_v, grad_x, grad_w
    return grad_hidden_states, grad_wqkv, grad_wo
