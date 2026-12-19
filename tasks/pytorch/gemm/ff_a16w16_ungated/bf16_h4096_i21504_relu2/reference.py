"""Float64 reference of the Nemotron-H squared-ReLU MLP (NemotronHMLP.forward), used only for correctness.

The MLP acts on each token alone, so it runs a chunk of tokens at a time to bound the float64 intermediate.
"""
import torch

CHUNK_TOKENS = 8192


def reference(*, x, w_up, w_down):
    w_up64 = w_up.double()
    w_down64 = w_down.double()
    out = torch.empty(x.shape, dtype=w_up64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        hidden = torch.relu(x[rows].double() @ w_up64.T).square()  # up_proj, then ReLUSquaredActivation
        out[rows] = hidden @ w_down64.T  # down_proj; w_down is down_proj.weight, [hidden, intermediate]
        del hidden
    return out
