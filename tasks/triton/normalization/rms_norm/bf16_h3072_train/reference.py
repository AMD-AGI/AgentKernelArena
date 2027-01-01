"""Float64 RMSNorm reference, used only for correctness.

out = x * rsqrt(mean(x^2) + epsilon) * weight over the hidden axis. The norm acts on each token alone, so it is
computed a chunk of tokens at a time. Nothing is rounded.
"""
import torch

CHUNK_TOKENS = 16384


def reference(*, x, weight, epsilon):
    w = weight.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        out[rows] = x64 * torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + epsilon) * w
        del x64
    return {"out": out}
