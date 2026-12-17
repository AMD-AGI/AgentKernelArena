"""Float64 reference of GLM-5.3-Flash's dense clamped SwiGLU MLP (Glm5NextTextMLP.forward), used only for
correctness.

w_up stacks gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed. The MLP acts on each token
alone, so it runs a chunk of tokens at a time to bound the float64 intermediates.
"""
import torch

CHUNK_TOKENS = 8192
SWIGLU_LIMIT = 10.0  # text_config.swiglu_limit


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
        gate = (x64 @ w_gate64.T).clamp(max=SWIGLU_LIMIT)
        up = (x64 @ w_up64.T).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        out[rows] = (_silu(gate) * up) @ w_down64
        del x64, gate, up
    return out
