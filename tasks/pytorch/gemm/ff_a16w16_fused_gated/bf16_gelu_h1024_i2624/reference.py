"""Float64 reference of the ModernBERT gated MLP (ModernBertMLP.forward), used only for correctness.

The MLP acts on each token alone, so it runs a chunk of tokens at a time to bound the float64 intermediate.
"""
import math

import torch

CHUNK_TOKENS = 8192
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _gelu(g):
    # ACT2FN["gelu"] (F.gelu, the exact erf form): g Phi(g) = 0.5 g (1 + erf(g / sqrt(2))), written with erfc so that
    # the negative tail keeps its relative accuracy.
    return 0.5 * g * torch.erfc(-g * INV_SQRT2)


def reference(*, x, w_up, w_down):
    intermediate = w_down.shape[0]
    w_gate64 = w_up[:intermediate].double()  # Wi.weight rows of the GELU's input ("input" in Transformers)
    w_up64 = w_up[intermediate:].double()  # Wi.weight rows of its multiplier ("gate" in Transformers)
    w_down64 = w_down.double()  # Wo.weight^T
    out = torch.empty(x.shape, dtype=w_down64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        out[rows] = (_gelu(x64 @ w_gate64.T) * (x64 @ w_up64.T)) @ w_down64
        del x64
    return out
