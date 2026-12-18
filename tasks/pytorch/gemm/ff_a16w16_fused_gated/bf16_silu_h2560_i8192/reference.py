"""Float64 reference of the Jamba Reasoning 3B gated MLP (JambaMLP.forward), used only for correctness.

w_up stacks gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed. The MLP acts on each token
alone, so it runs a chunk of tokens at a time to bound the float64 intermediates.
"""
import torch

CHUNK_TOKENS = 8192


def _silu(g):
    # ACT2FN["silu"]: g * sigmoid(g), written so that exp never overflows
    return g * torch.sigmoid(g)


def reference(*, x, w_up, w_down):
    intermediate = w_down.shape[0]
    w_gate64 = w_up[:intermediate].double()  # gate_proj.weight
    w_up64 = w_up[intermediate:].double()  # up_proj.weight
    w_down64 = w_down.double()  # down_proj.weight^T
    out = torch.empty(x.shape, dtype=w_down64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        out[rows] = (_silu(x64 @ w_gate64.T) * (x64 @ w_up64.T)) @ w_down64
        del x64
    return out
