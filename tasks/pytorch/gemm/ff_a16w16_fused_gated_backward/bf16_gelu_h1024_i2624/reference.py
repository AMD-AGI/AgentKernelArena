"""Float64 reference of the ModernBERT gated MLP backward (its vector-Jacobian product), used only for correctness.

torch.autograd.grad through the float64 forward (ModernBertMLP.forward), a chunk of tokens at a time: the MLP acts on
each token alone, so grad_x is computed per chunk and the weight gradients add up over the chunks.
"""
import math

import torch

CHUNK_TOKENS = 8192
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _gelu(g):
    # ACT2FN["gelu"] (F.gelu, the exact erf form): g Phi(g) = 0.5 g (1 + erf(g / sqrt(2))), written with erfc so that
    # the negative tail (and its derivative) keeps its relative accuracy.
    return 0.5 * g * torch.erfc(-g * INV_SQRT2)


def _forward(x, w_up, w_down):
    # Wi (gate rows over up rows) and Wo; w_down is stored [intermediate, hidden], the transpose of Wo.weight.
    gate, up = (x @ w_up.T).chunk(2, dim=-1)
    return (_gelu(gate) * up) @ w_down


def reference(*, x, w_up, w_down, grad_out):
    w_up64 = w_up.double().requires_grad_()
    w_down64 = w_down.double().requires_grad_()
    grad_x = torch.empty(x.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_up = torch.zeros(w_up.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_down = torch.zeros(w_down.shape, dtype=w_up64.dtype, device=x.device)
    with torch.enable_grad():
        for start in range(0, x.shape[0], CHUNK_TOKENS):
            rows = slice(start, start + CHUNK_TOKENS)
            x64 = x[rows].double().requires_grad_()
            out = _forward(x64, w_up64, w_down64)
            gx, gw_up, gw_down = torch.autograd.grad(out, (x64, w_up64, w_down64), grad_out[rows].double())
            grad_x[rows] = gx
            grad_w_up += gw_up
            grad_w_down += gw_down
            del x64, out, gx, gw_up, gw_down
    return {"grad_x": grad_x, "grad_w_up": grad_w_up, "grad_w_down": grad_w_down}
