"""Float64 reference of the GLM-4.7 attention block backward (the vector-Jacobian product of Transformers
Glm4MoeAttention in training), used only for correctness.

torch.autograd.grad through the float64 forward, per sequence: the q, k and v projections with their biases; the RMS
norm of every query and key head over its 128 channels (epsilon 1e-5, then the head-norm weight); the rotary embedding
of the first 64 channels of every query and key head with the given cos and sin tables, pairing channel i with i + 32,
channels 64-127 unchanged; causal softmax attention with scale 1/sqrt(128), query head h reading key/value head h // 12;
and the output projection. The attention is differentiated one block of 512 queries at a time (its gradients with
respect to the normalized, rotated q, k and v add up over the blocks), then the projections and norms are differentiated
with those gradients; the gradients of the output projection, a linear map, are written out. Sequences are independent:
grad_hidden_states is written per sequence and the parameter gradients add up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 128
EPSILON = 1e-5  # config.json rms_norm_eps
Q_BLOCK = 512  # queries per block of scores; every block size gives the same function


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


def _attention(q, k, v, start):
    """Causal attention of the queries start .. start + len(q) - 1 over every key, the later ones masked (a block's
    tensors keep one shape whatever its position).

    q [n, kv_heads, group, head_dim], k and v [seq_len, kv_heads, head_dim]; returns [n, kv_heads * group * head_dim]."""
    n, keys = q.shape[0], k.shape[0]
    scores = torch.einsum("qhgd,khd->hgqk", q, k) * HEAD_DIM ** -0.5
    future = torch.arange(start, start + n, device=q.device)[:, None] < torch.arange(keys, device=q.device)[None, :]
    weights = _softmax(scores.masked_fill(future, float("-inf")))
    return torch.einsum("hgqk,khd->qhgd", weights, v).reshape(n, -1)


def reference(*, hidden_states, cos, sin, q_proj_weight, q_proj_bias, k_proj_weight, k_proj_bias, v_proj_weight,
              v_proj_bias, o_proj_weight, q_norm_weight, k_norm_weight, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    parameters = [w.double().requires_grad_() for w in (
        q_proj_weight, q_proj_bias, k_proj_weight, k_proj_bias, v_proj_weight, v_proj_bias, o_proj_weight,
        q_norm_weight, k_norm_weight)]
    w_q, b_q, w_k, b_k, w_v, b_v, w_o, g_q, g_k = parameters
    projections = (w_q, b_q, w_k, b_k, w_v, b_v, g_q, g_k)
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=hidden_states.device)
    grad_parameters = [torch.zeros_like(w) for w in parameters]
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = _rms_norm((x @ w_q.T + b_q).view(length, heads, HEAD_DIM), g_q)
            k = _rms_norm((x @ w_k.T + b_k).view(length, kv_heads, HEAD_DIM), g_k)
            v = (x @ w_v.T + b_v).view(length, kv_heads, HEAD_DIM)
            q = _rotate(q, cos64, sin64).view(length, kv_heads, group, HEAD_DIM)
            k = _rotate(k, cos64, sin64)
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
        grads = torch.autograd.grad((q, k, v), (x, *projections), (grad_q, grad_k, grad_v))
        grad_hidden_states[b] = grads[0]
        for total, grad in zip(grad_parameters, (*grads[1:7], grad_w_o, *grads[7:])):
            total += grad
    return (grad_hidden_states, *grad_parameters)
