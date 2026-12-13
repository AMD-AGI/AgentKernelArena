"""Float64 reference of the Phi-3 gated MLP (Phi3MLP.forward), used only for correctness.

The MLP acts on each token alone, so it runs a chunk of tokens at a time to bound the float64 intermediate.
"""
import torch
from torch.nn import functional as F

CHUNK_TOKENS = 8192


def reference(*, x, w_up, w_down):
    w_up64 = w_up.double()
    w_down64 = w_down.double()
    out = torch.empty(x.shape, dtype=w_up64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        up_states = x[rows].double() @ w_up64.T  # gate_up_proj
        gate, up = up_states.chunk(2, dim=-1)
        out[rows] = (up * F.silu(gate)) @ w_down64  # down_proj; w_down is stored [intermediate, hidden]
        del up_states, gate, up
    return out
