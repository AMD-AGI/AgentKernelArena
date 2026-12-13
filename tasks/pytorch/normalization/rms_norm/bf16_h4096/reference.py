"""Float64 reference of the Qwen3-VL-8B RMSNorm forward, used only for correctness.

out = weight * x * rsqrt(mean(x^2) + epsilon) over the hidden axis, with epsilon 1e-6 (rms_norm_eps of the Qwen3-VL-8B
text model). The norm acts on each token alone, so it is computed a chunk of tokens at a time. Nothing is rounded.
"""
import torch

EPSILON = 1.0e-6
CHUNK_TOKENS = 16384


def reference(*, x, weight):
    n_tokens = x.shape[0]
    w = weight.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, n_tokens, CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        rsigma = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + EPSILON)
        out[rows] = x64 * rsigma * w
        del x64, rsigma
    return {"out": out}
