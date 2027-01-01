"""Float64 reference of the Gemma 4 12B full-attention block backward (the vector-Jacobian product of Transformers
Gemma4UnifiedTextAttention in a full_attention layer with attention_k_eq_v, in training), used only for correctness.

torch.autograd.grad through the float64 forward of the gqa_attention_block_qkv_norm_k_eq_v reference, per sequence:
the q and k projections (there is no v projection); the RMS norm of every query and key head over its 512 channels
(epsilon 1e-6) times q_norm_weight or k_norm_weight; the values are the key projection's output, before the key norm,
RMS-normalized per head without a weight; the rotary embedding of the queries and keys with the given cos and sin
tables, pairing channel i with i + 256; causal softmax attention with scale 1, every query head reading the one
key/value head (query head h reads key/value head h // group); and the output projection. The attention is
differentiated one block of 1024 queries at a time over the keys up to its last query (its gradients with respect to
the rotated q and k and the values add up over the blocks), then the projections, the norms and the rotary embedding
are differentiated with those gradients, the key projection's output receiving both the key's and the value's; the
gradients of the output projection, a linear map, are written out. Sequences are independent: grad_hidden_states is
written per sequence and the parameter gradients add up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 512
EPSILON = 1e-6  # rms_norm_eps
SCALING = 1.0  # Gemma4UnifiedTextAttention.scaling
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight=None):
    x = x * (x.square().mean(-1, keepdim=True) + EPSILON) ** -0.5
    return x if weight is None else x * weight


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _attention(q, k, v, start):
    """Causal attention of the queries start .. start + n - 1 over the keys 0 .. start + n - 1.

    q [kv_heads, group, n, head_dim], k and v [kv_heads, start + n, head_dim]; returns [n, kv_heads, group, head_dim]."""
    n, keys = q.shape[2], k.shape[1]
    scores = torch.einsum("hgqd,hkd->hgqk", q, k) * SCALING
    future = torch.arange(start, start + n, device=q.device)[:, None] < torch.arange(keys, device=q.device)[None, :]
    weights = _softmax(scores.masked_fill(future, float("-inf")))
    return torch.einsum("hgqk,hkd->qhgd", weights, v)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, o_proj_weight, q_norm_weight, k_norm_weight,
              grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    parameters = [t.double().requires_grad_() for t in (q_proj_weight, k_proj_weight, q_norm_weight, k_norm_weight)]
    w_q, w_k, g_q, g_k = parameters
    w_o = o_proj_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    grad_parameters = [torch.zeros_like(t) for t in parameters]
    grad_w_o = torch.zeros_like(w_o)
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = _rms_norm((x @ w_q.T).view(length, heads, HEAD_DIM), g_q)
            k_raw = (x @ w_k.T).view(length, kv_heads, HEAD_DIM)
            k = _rms_norm(k_raw, g_k)
            v = _rms_norm(k_raw)
            q = q * cos64 + _rotate_half(q) * sin64
            k = k * cos64 + _rotate_half(k) * sin64
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim]; keys and values
        # [kv_heads, seq_len, head_dim].
        q_all = q.detach().view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        k_all, v_all = (t.detach().transpose(0, 1) for t in (k, v))
        g_out = grad_out[b].double()
        grad_attention = (g_out @ w_o).view(length, kv_heads, group, HEAD_DIM)
        attention = torch.empty(length, kv_heads, group, HEAD_DIM, dtype=torch.float64, device=device)
        grad_q, grad_k, grad_v = (torch.zeros_like(t) for t in (q_all, k_all, v_all))
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (q_all[:, :, start:stop], k_all[:, :stop],
                                                                v_all[:, :stop])]
                block = _attention(*leaves, start)
            block_q, block_k, block_v = torch.autograd.grad(block, leaves, grad_attention[start:stop])
            grad_q[:, :, start:stop] = block_q
            grad_k[:, :stop] += block_k
            grad_v[:, :stop] += block_v
            attention[start:stop] = block.detach()
            del leaves, block, block_q, block_k, block_v
        grad_w_o += g_out.T @ attention.view(length, heads * HEAD_DIM)
        grads = torch.autograd.grad(
            (q, k, v), (x, *parameters),
            (grad_q.permute(2, 0, 1, 3).reshape(length, heads, HEAD_DIM), grad_k.transpose(0, 1),
             grad_v.transpose(0, 1)))
        grad_hidden_states[b] = grads[0]
        for total, grad in zip(grad_parameters, grads[1:]):
            total += grad
        del x, q, k_raw, k, v, q_all, k_all, v_all, grad_q, grad_k, grad_v, grads, attention, grad_attention
    grad_w_q, grad_w_k, grad_g_q, grad_g_k = grad_parameters
    return grad_hidden_states, grad_w_q, grad_w_k, grad_w_o, grad_g_q, grad_g_k
