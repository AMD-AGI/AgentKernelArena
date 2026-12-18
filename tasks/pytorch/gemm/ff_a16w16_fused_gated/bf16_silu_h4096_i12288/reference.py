"""Float64 reference of the Qwen3-VL text gated MLP (Qwen3VLTextMLP.forward), used only for correctness.

w_up stacks gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed. The MLP acts on each
token alone, so it runs a chunk of tokens at a time to bound the float64 intermediates.
"""
import torch
from torch.nn import functional as F

CHUNK_TOKENS = 8192


def reference(*, x, w_up, w_down):
    intermediate = w_down.shape[0]
    gate_weight = w_up[:intermediate].double()
    up_weight = w_up[intermediate:].double()
    w_down64 = w_down.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        h = F.silu(x64 @ gate_weight.T) * (x64 @ up_weight.T)  # act_fn(gate_proj(x)) * up_proj(x)
        out[rows] = h @ w_down64  # down_proj; w_down is stored [intermediate, hidden]
        del x64, h
    return out
