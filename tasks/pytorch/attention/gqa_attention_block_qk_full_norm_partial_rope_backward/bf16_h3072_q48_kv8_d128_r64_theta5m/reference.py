"""Float64 reference of the MiniMax-M2.7 attention block backward (the vector-Jacobian product of Transformers
MiniMaxM2Attention in training), used only for correctness.

torch.autograd.grad through the float64 forward of the attention block, per sequence: the q, k and v projections; one
RMS norm over all 6144 query channels of a token and one over all 1024 key channels (epsilon 1e-6, then the 6144- and
1024-channel norm weights), before the split into heads; the rotary embedding of the first 64 channels of every query
and key head with the given cos and sin tables, pairing channel i with i + 32, channels 64-127 unchanged; causal softmax
attention with scale 1/sqrt(128), query head h reading key/value head h // 6; and the output projection. The attention
is differentiated one block of 1024 queries at a time (its gradients with respect to the normalized, rotated q, k and v
add up over the blocks), then the projections and norms are differentiated with those gradients; the gradients of the
output projection, a linear map, are written out. Sequences are independent: grad_hidden_states is written per sequence
and the parameter gradients add up over the sequences. Nothing is rounded.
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


def _attention(q, k, v, start):
    """Causal attention of the queries start .. start + len(q) - 1 over keys 0 .. start + len(q) - 1.

    q [n, kv_heads, group, head_dim], k and v [stop, kv_heads, head_dim]; returns [n, kv_heads * group * head_dim]."""
    n, stop = q.shape[0], k.shape[0]
    scores = torch.einsum("qhgd,khd->hgqk", q, k) * HEAD_DIM ** -0.5
    future = torch.arange(start, stop, device=q.device)[:, None] < torch.arange(stop, device=q.device)[None, :]
    weights = _softmax(scores.masked_fill(future, float("-inf")))
    return torch.einsum("hgqk,khd->qhgd", weights, v).reshape(n, -1)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight,
              k_norm_weight, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    parameters = [w.double().requires_grad_() for w in (
        q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, q_norm_weight, k_norm_weight)]
    w_q, w_k, w_v, w_o, g_q, g_k = parameters
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=hidden_states.device)
    grad_parameters = [torch.zeros_like(w) for w in parameters]
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            # The norms span every head of the token: [seq_len, heads * head_dim], then the split into heads.
            q = _rms_norm(x @ w_q.T, g_q).view(length, heads, HEAD_DIM)
            k = _rms_norm(x @ w_k.T, g_k).view(length, kv_heads, HEAD_DIM)
            v = (x @ w_v.T).view(length, kv_heads, HEAD_DIM)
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
                block = _attention(q_leaf[start:stop], k_leaf[:stop], v_leaf[:stop], start)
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
