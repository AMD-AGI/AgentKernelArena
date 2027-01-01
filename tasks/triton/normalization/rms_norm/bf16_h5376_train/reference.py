"""Float64 RMSNorm reference, used only for correctness.

out = weight * x * (mean(x^2) + epsilon)^(-1/2) over the hidden axis, in the order Gemma4RMSNorm computes it. The
norm acts on each token alone, so it is computed a chunk of tokens at a time. Nothing is rounded.
"""
import torch

CHUNK_TOKENS = 16384


def reference(*, x, weight, epsilon):
    w = weight.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        out[rows] = x64 * torch.pow(x64.pow(2).mean(dim=-1, keepdim=True) + epsilon, -0.5) * w
        del x64
    return {"out": out}
