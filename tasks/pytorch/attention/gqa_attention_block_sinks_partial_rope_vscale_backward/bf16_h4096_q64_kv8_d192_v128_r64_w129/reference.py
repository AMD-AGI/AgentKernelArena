"""Float64 reference of the MiMo-V2-Flash sliding-window attention block backward (the vector-Jacobian product of
Transformers MiMoV2FlashAttention in a sliding-attention layer, in training), used only for correctness.

torch.autograd.grad through the float64 forward of the gqa_attention_block_sinks_partial_rope_vscale reference, per
sequence: the q, k and v projections (no biases), the values times 0.707; the rotary embedding of the first 64 of the
192 channels of every query and key head with the given cos and sin tables (rotating channel i with channel i + 32),
the other 128 channels unchanged; for each query head h, softmax attention with scale 192^-0.5 over the keys of
key/value head h // 8 at positions p - 128 .. p together with the head's sink logit, which takes part in the softmax
but has no value; and the output projection of the 64 heads of 128 channels. The attention is differentiated one block
of 512 queries at a time over the keys its window reaches (its gradients with respect to the rotated q and k, the
scaled v and the sinks add up over the blocks), then the projections, the value scale and the rotary embedding are
differentiated with those gradients; the gradients of the output projection, a linear map, are written out. Sequences
are independent: grad_hidden_states is written per sequence and the parameter gradients add up over the sequences.
Nothing is rounded.
"""
import torch

HEAD_DIM = 192
V_HEAD_DIM = 128
ROTARY_DIM = 64
SLIDING_WINDOW = 129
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


def _attention(q, k, v, sink, start, first):
    """Attention of the queries start .. start + n - 1 over the keys first .. start + n - 1 they may see.

    q [kv_heads, group, n, HEAD_DIM], k [kv_heads, stop - first, HEAD_DIM], v [kv_heads, stop - first, V_HEAD_DIM],
    sink [kv_heads, group, 1, 1]; returns [n, kv_heads, group, V_HEAD_DIM]."""
    n, keys = q.shape[2], k.shape[1]
    scores = torch.einsum("hgqd,hkd->hgqk", q, k) * HEAD_DIM ** -0.5
    offset = torch.arange(start, start + n, device=q.device)[:, None] - torch.arange(first, first + keys,
                                                                                      device=q.device)[None, :]
    hidden_key = (offset < 0) | (offset >= SLIDING_WINDOW)
    logits = torch.cat((scores.masked_fill(hidden_key, float("-inf")), sink.expand(-1, -1, n, 1)), dim=-1)
    weights = _softmax(logits)[..., :-1]
    return torch.einsum("hgqk,hkd->qhgd", weights, v)


def reference(*, hidden_states, cos, sin, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, sinks,
              grad_out):
    batch, length, hidden = hidden_states.shape
    heads = q_proj_weight.shape[0] // HEAD_DIM
    kv_heads = k_proj_weight.shape[0] // HEAD_DIM
    group = heads // kv_heads
    device = hidden_states.device
    projections = [t.double().requires_grad_() for t in (q_proj_weight, k_proj_weight, v_proj_weight)]
    w_q, w_k, w_v = projections
    w_o = o_proj_weight.double()
    sink = sinks.double().view(kv_heads, group, 1, 1).requires_grad_()
    cos64, sin64 = cos.double()[:, None], sin.double()[:, None]  # [seq_len, 1, rotary_dim]
    grad_hidden_states = torch.empty(batch, length, hidden, dtype=torch.float64, device=device)
    grad_projections = [torch.zeros_like(t) for t in projections]
    grad_w_o = torch.zeros_like(w_o)
    grad_sink = torch.zeros_like(sink)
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
            first = max(0, start - SLIDING_WINDOW + 1)
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (
                    q_all[:, :, start:stop], k_all[:, first:stop], v_all[:, first:stop])]
                block = _attention(*leaves, sink, start, first)
            block_q, block_k, block_v, block_sink = torch.autograd.grad(block, (*leaves, sink),
                                                                        grad_attention[start:stop])
            grad_q[:, :, start:stop] = block_q
            grad_k[:, first:stop] += block_k
            grad_v[:, first:stop] += block_v
            grad_sink += block_sink
            attention[start:stop] = block.detach()
            del leaves, block, block_q, block_k, block_v, block_sink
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
    return grad_hidden_states, grad_q_w, grad_k_w, grad_v_w, grad_w_o, grad_sink.view(heads)
