"""Float64 reference of the Gemma 3n E4B sliding-window attention block backward in a layer that reuses keys and values
(the vector-Jacobian product of Transformers Gemma3nTextAttention in a sliding_attention layer with kv_sharing_modes
"reuse", in training), used only for correctness.

torch.autograd.grad through the float64 forward, per sequence: the q projection; the RMS norm of every query head over
its 256 channels (epsilon 1e-6), times q_norm_weight; the rotary embedding of the queries with the given cos and sin
tables, pairing channel i with i + 128; softmax attention with scale 1 of the query at position p over the given keys
and values at positions p - 511 .. p, query head h reading key/value head h // 4; and the output projection. The
attention is differentiated one block of 1024 queries at a time over the keys its window reaches (its gradients with
respect to the rotated queries and the given keys and values add up over the blocks), then the projection, the norm and
the rotary embedding with the query gradient; the gradients of the output projection, a linear map, are written out.
Sequences are independent: the input, key and value gradients are written per sequence and the parameter gradients add
up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 256
SLIDING_WINDOW = 512  # keys a query attends, its own position included
EPSILON = 1e-6  # rms_norm_eps
SCALING = 1.0  # Gemma3nTextAttention.scaling
Q_BLOCK = 1024  # queries per block of scores; every block size gives the same function


def _rms_norm(x, weight):
    return x * (x.square().mean(-1, keepdim=True) + EPSILON) ** -0.5 * weight


def _softmax(scores):
    # Written out: torch.softmax on ROCm loses float64 precision (errors about 2e-8) on rows of more than 1024 elements.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return weights / weights.sum(-1, keepdim=True)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _attention(q, k, v, start, first):
    """Attention of the queries start .. start + n - 1 over the keys first .. start + n - 1 they may see.

    q [kv_heads, group, n, head_dim], k and v [kv_heads, start + n - first, head_dim]; returns
    [n, kv_heads, group, head_dim]."""
    n, keys = q.shape[2], k.shape[1]
    scores = torch.einsum("hgqd,hkd->hgqk", q, k) * SCALING
    distance = torch.arange(start, start + n, device=q.device)[:, None] - torch.arange(first, first + keys,
                                                                                        device=q.device)[None, :]
    hidden_keys = (distance < 0) | (distance >= SLIDING_WINDOW)
    weights = _softmax(scores.masked_fill(hidden_keys, float("-inf")))
    return torch.einsum("hgqk,hkd->qhgd", weights, v)


def reference(*, hidden_states, cos, sin, key_states, value_states, q_proj_weight, o_proj_weight, q_norm_weight,
              grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = key_states.shape[1]
    group = heads // kv_heads
    device = hidden_states.device
    parameters = [t.double().requires_grad_() for t in (q_proj_weight, q_norm_weight)]
    w_q, g_q = parameters
    w_o = o_proj_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, head_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    grad_key_states = torch.zeros(key_states.shape, dtype=torch.float64, device=device)
    grad_value_states = torch.zeros(value_states.shape, dtype=torch.float64, device=device)
    grad_parameters = [torch.zeros_like(t) for t in parameters]
    grad_w_o = torch.zeros_like(w_o)
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = _rms_norm((x @ w_q.T).view(length, heads, HEAD_DIM), g_q)
            q = q * cos64 + _rotate_half(q) * sin64
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, head_dim]; keys and values
        # [kv_heads, seq_len, head_dim].
        q_all = q.detach().view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        k_all, v_all = key_states[b].double(), value_states[b].double()
        g_out = grad_out[b].double()
        grad_attention = (g_out @ w_o).view(length, kv_heads, group, HEAD_DIM)
        attention = torch.empty(length, kv_heads, group, HEAD_DIM, dtype=torch.float64, device=device)
        grad_q = torch.zeros_like(q_all)
        for start in range(0, length, Q_BLOCK):
            stop = min(start + Q_BLOCK, length)
            first = max(0, start - SLIDING_WINDOW + 1)  # the oldest key any query of the block sees
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (
                    q_all[:, :, start:stop], k_all[:, first:stop], v_all[:, first:stop])]
                block = _attention(*leaves, start, first)
            block_q, block_k, block_v = torch.autograd.grad(block, leaves, grad_attention[start:stop])
            grad_q[:, :, start:stop] = block_q
            grad_key_states[b, :, first:stop] += block_k
            grad_value_states[b, :, first:stop] += block_v
            attention[start:stop] = block.detach()
            del leaves, block, block_q, block_k, block_v
        grad_w_o += g_out.T @ attention.view(length, heads * HEAD_DIM)
        grads = torch.autograd.grad(q, (x, *parameters), grad_q.permute(2, 0, 1, 3).reshape(length, heads, HEAD_DIM))
        grad_hidden_states[b] = grads[0]
        for total, grad in zip(grad_parameters, grads[1:]):
            total += grad
        del x, q, q_all, k_all, v_all, grad_q, grads, attention, grad_attention
    grad_w_q, grad_g_q = grad_parameters
    return grad_hidden_states, grad_key_states, grad_value_states, grad_w_q, grad_w_o, grad_g_q
