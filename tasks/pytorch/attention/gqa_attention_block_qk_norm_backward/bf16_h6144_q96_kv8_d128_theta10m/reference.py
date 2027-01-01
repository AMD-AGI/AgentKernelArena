"""Float64 reference of the Qwen3-Coder-480B-A35B attention block backward (the vector-Jacobian product of Transformers
Qwen3MoeAttention in training), used only for correctness.

torch.autograd.grad through the float64 forward of the attention block, per sequence: the q, k and v projections; the
RMS norm of every query and key head over its 128 channels (epsilon, then the head-norm weight); the rotary embedding
with the given cos and sin tables, pairing channel i with i + 64; causal softmax attention with scale 1/sqrt(128),
query head h reading key/value head h // 12; and the output projection. The attention is differentiated one block of
512 queries at a time (its gradients with respect to the normalized, rotated q, k and v add up over the blocks), then
the projections and norms are differentiated with those gradients; the gradients of the output projection, a linear
map, are written out. Sequences are independent: grad_hidden_states is written per sequence and the parameter
gradients add up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 128
Q_BLOCK = 512  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight, epsilon):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _attention(q, k, v, start):
    """Causal attention of the queries start .. start + len(q) - 1 over every key, the future ones masked (so that the
    blocks' buffers keep one size).

    q [n, kv_heads, group, head_dim], k and v [seq_len, kv_heads, head_dim]; returns [n, kv_heads * group * head_dim].
    """
    n, length = q.shape[0], k.shape[0]
    scores = torch.einsum("qhgd,khd->hgqk", q, k) * HEAD_DIM ** -0.5
    future = torch.arange(start, start + n, device=q.device)[:, None] < torch.arange(length, device=q.device)[None, :]
    weights = _softmax(scores.masked_fill(future, float("-inf")))
    return torch.einsum("hgqk,khd->qhgd", weights, v).reshape(n, -1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
              k_norm_weight, epsilon, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    parameters = [w.double().requires_grad_() for w in (
        q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight, k_norm_weight)]
    w_q, w_k, w_v, w_o, g_q, g_k = parameters
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=hidden_states.device)
    grad_parameters = [torch.zeros_like(w) for w in parameters]
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = _rms_norm((x @ w_q.T).view(length, heads, HEAD_DIM), g_q, epsilon)
            k = _rms_norm((x @ w_k.T).view(length, kv_heads, HEAD_DIM), g_k, epsilon)
            v = (x @ w_v.T).view(length, kv_heads, HEAD_DIM)
            q = (q * cos64 + _rotate_half(q) * sin64).view(length, kv_heads, group, HEAD_DIM)
            k = k * cos64 + _rotate_half(k) * sin64
        # The output projection is linear: its gradients are written out. The attention output and its gradient with
        # respect to q, k and v are computed a block of queries at a time.
        grad_attention = grad_out[b].double() @ w_o.detach()
        q_leaf, k_leaf, v_leaf = (t.detach().requires_grad_() for t in (q, k, v))
        attention = torch.empty(length, heads * HEAD_DIM, dtype=torch.float64, device=x.device)
        grad_q, grad_k, grad_v = (torch.zeros_like(t) for t in (q, k, v))
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            with torch.enable_grad():
                block = _attention(q_leaf[start:stop], k_leaf, v_leaf, start)
            block_q, block_k, block_v = torch.autograd.grad(block, (q_leaf, k_leaf, v_leaf),
                                                            grad_attention[start:stop])
            grad_q += block_q
            grad_k += block_k
            grad_v += block_v
            attention[start:stop] = block.detach()
            del block, block_q, block_k, block_v
        grad_w_o = grad_out[b].double().T @ attention
        grads = torch.autograd.grad((q, k, v), (x, w_q, w_k, w_v, g_q, g_k), (grad_q, grad_k, grad_v))
        grad_hidden_states[b] = grads[0]
        for total, grad in zip(grad_parameters, (*grads[1:4], grad_w_o, *grads[4:])):
            total += grad
    return (grad_hidden_states, *grad_parameters)
