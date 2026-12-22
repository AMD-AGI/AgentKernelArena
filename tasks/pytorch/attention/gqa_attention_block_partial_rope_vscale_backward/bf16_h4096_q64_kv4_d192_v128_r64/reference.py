"""Float64 reference of the MiMo-V2-Flash full-attention block backward (the vector-Jacobian product of Transformers
MiMoV2FlashAttention in a full-attention layer, in training), used only for correctness.

torch.autograd.grad through a float64 forward, per sequence: the q, k and v projections (no biases), the values times
0.707; the rotary embedding of the first 64 of the 192 channels of every query and key head with the given cos and sin
tables (rotating channel i with channel i + 32), the other 128 channels unchanged; for each query head h, causal
softmax attention with scale 192^-0.5 over the keys of key/value head h // 16 at positions 0 .. p of a query at
position p; and the output projection of the 64 heads of 128 channels. The attention is differentiated one block of
512 queries at a time over the keys the block may see (its gradients with respect to the rotated q and k and the scaled
v add up over the blocks), then the projections, the value scale and the rotary embedding are differentiated with
those gradients; the gradients of the output projection, a linear map, are written out. Sequences are independent:
grad_hidden_states is written per sequence and the parameter gradients add up over the sequences. Nothing is rounded.
"""
import torch

HEAD_DIM = 192
V_HEAD_DIM = 128
ROTARY_DIM = 64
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


def _attention(q, k, v, start):
    """Causal attention of the queries start .. start + n - 1 over the keys 0 .. start + n - 1.

    q [kv_heads, group, n, HEAD_DIM], k [kv_heads, start + n, HEAD_DIM], v [kv_heads, start + n, V_HEAD_DIM];
    returns [n, kv_heads, group, V_HEAD_DIM]."""
    n, keys = q.shape[2], k.shape[1]
    scores = torch.einsum("hgqd,hkd->hgqk", q, k) * HEAD_DIM ** -0.5
    future = torch.arange(start, start + n, device=q.device)[:, None] < torch.arange(keys, device=q.device)[None, :]
    weights = _softmax(scores.masked_fill(future, float("-inf")))
    return torch.einsum("hgqk,hkd->qhgd", weights, v)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    projections = [t.double().requires_grad_() for t in (q_proj_weight, k_proj_weight, v_proj_weight)]
    w_q, w_k, w_v = projections
    w_o = o_proj_weight.double()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    grad_projections = [torch.zeros_like(t) for t in projections]
    grad_w_o = torch.zeros_like(w_o)
    for b in range(batch):
        with torch.enable_grad():
            x = hidden_states[b].double().requires_grad_()
            q = _rotate((x @ w_q.T).view(length, heads, HEAD_DIM), cos64, sin64)
            k = _rotate((x @ w_k.T).view(length, kv_heads, HEAD_DIM), cos64, sin64)
            v = ((x @ w_v.T) * VALUE_SCALE).view(length, kv_heads, V_HEAD_DIM)
        # Queries grouped by the key/value head they read: [kv_heads, group, seq_len, HEAD_DIM]; keys and values
        # [kv_heads, seq_len, HEAD_DIM or V_HEAD_DIM].
        q_all = q.detach().view(length, kv_heads, group, HEAD_DIM).permute(1, 2, 0, 3)
        k_all, v_all = (t.detach().transpose(0, 1) for t in (k, v))
        g_out = grad_out[b].double()
        grad_attention = (g_out @ w_o).view(length, kv_heads, group, V_HEAD_DIM)
        attention = torch.empty(length, kv_heads, group, V_HEAD_DIM, dtype=torch.float64, device=device)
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
        grad_w_o += g_out.T @ attention.view(length, heads * V_HEAD_DIM)
        grads = torch.autograd.grad(
            (q, k, v), (x, *projections),
            (grad_q.permute(2, 0, 1, 3).reshape(length, heads, HEAD_DIM), grad_k.transpose(0, 1),
             grad_v.transpose(0, 1)))
        grad_hidden_states[b] = grads[0]
        for total, grad in zip(grad_projections, grads[1:]):
            total += grad
        del x, q, k, v, q_all, k_all, v_all, grad_q, grad_k, grad_v, grads, attention, grad_attention
    grad_q_w, grad_k_w, grad_v_w = grad_projections
    return grad_hidden_states, grad_q_w, grad_k_w, grad_v_w, grad_w_o
