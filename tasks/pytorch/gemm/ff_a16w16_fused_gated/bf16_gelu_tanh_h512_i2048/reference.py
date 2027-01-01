"""Float64 reference of the EmbeddingGemma 2 gated MLP (EmbeddingGemma2MLP.forward), used only for correctness.

w_up stacks gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed. The MLP acts on each token
alone, so it runs a chunk of tokens at a time to bound the float64 intermediates.
"""
import math

import torch

CHUNK_TOKENS = 8192
GELU_TANH_SCALE = math.sqrt(2.0 / math.pi)
GELU_TANH_CUBIC = 0.044715


def _gelu_tanh(g):
    # ACT2FN["gelu_pytorch_tanh"]: 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
    return 0.5 * g * (1.0 + torch.tanh(GELU_TANH_SCALE * (g + GELU_TANH_CUBIC * g * g * g)))


def reference(*, x, w_up, w_down):
    intermediate = w_down.shape[0]
    w_gate64 = w_up[:intermediate].double()  # gate_proj.weight
    w_up64 = w_up[intermediate:].double()  # up_proj.weight
    w_down64 = w_down.double()  # down_proj.weight^T
    out = torch.empty(x.shape, dtype=w_down64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        out[rows] = (_gelu_tanh(x64 @ w_gate64.T) * (x64 @ w_up64.T)) @ w_down64
        del x64
    return out
