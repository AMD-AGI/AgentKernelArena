"""Float64 reference of the Gemma 3 27B RMSNorm forward, used only for correctness.

out = (1 + weight) * x * rsqrt(mean(x^2) + epsilon) over the hidden axis, with epsilon 1e-6 (rms_norm_eps of
Gemma 3 27B). Gemma 1-3 scale by 1 + weight (the weight initializes to zeros). The norm acts on each token alone, so it
is computed a chunk of tokens at a time. Nothing is rounded.
"""
import torch

EPSILON = 1.0e-6
CHUNK_TOKENS = 16384


def reference(*, x, weight):
    n_tokens = x.shape[0]
    scale = 1.0 + weight.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, n_tokens, CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        rsigma = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + EPSILON)
        out[rows] = x64 * rsigma * scale
        del x64, rsigma
    return {"out": out}
