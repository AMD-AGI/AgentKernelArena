"""Float64 reference of the Gemma 3 27B RMSNorm backward (its vector-Jacobian product), used only for correctness.

out = (1 + weight) * x_hat with x_hat = x * rsigma and rsigma = rsqrt(mean(x^2) + epsilon), epsilon 1e-6
(rms_norm_eps of Gemma 3 27B), so with s = 1 + weight
grad_x = rsigma * (grad_out * s - x_hat * mean(grad_out * s * x_hat)) and grad_weight = sum over tokens of
grad_out * x_hat. rsigma is recomputed from x. The norm acts on each token alone: grad_x is computed a chunk of tokens
at a time and grad_weight adds up in float64 over the chunks. Nothing is rounded.
"""
import torch

EPSILON = 1.0e-6
CHUNK_TOKENS = 16384


def reference(*, x, weight, grad_out):
    n_tokens, hidden_size = x.shape
    scale = 1.0 + weight.double()
    grad_x = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    grad_weight = torch.zeros(hidden_size, dtype=torch.float64, device=x.device)
    for start in range(0, n_tokens, CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        rsigma = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + EPSILON)
        x_hat = x64 * rsigma
        del x64
        g = grad_out[rows].double()
        scaled = g * scale
        mean_dot = (scaled * x_hat).mean(dim=-1, keepdim=True)
        grad_x[rows] = rsigma * (scaled - x_hat * mean_dot)
        grad_weight += (g * x_hat).sum(dim=0)
        del g, scaled, x_hat, rsigma, mean_dot
    return {"grad_x": grad_x, "grad_weight": grad_weight}
