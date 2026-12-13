"""Float64 reference of the RMSNorm backward (its vector-Jacobian product), used only for correctness.

y = gamma * x_hat with x_hat = x * rsigma and rsigma = rsqrt(mean(x^2) + epsilon), so
dx = rsigma * (dy * gamma - x_hat * mean(dy * gamma * x_hat)) and dgamma = sum over tokens of dy * x_hat, with the
rsigma the forward saved. The norm acts on each token alone: dx is computed a chunk of tokens at a time and dgamma
adds up in float64 over the chunks. Nothing is rounded.
"""
import torch

CHUNK_TOKENS = 16384


def reference(*, dy, x, gamma, rsigma):
    n_tokens, hidden_size = x.shape
    g = gamma.double()
    dx = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    dgamma = torch.zeros(hidden_size, dtype=torch.float64, device=x.device)
    for start in range(0, n_tokens, CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        dy64 = dy[rows].double()
        r = rsigma[rows].double()[:, None]
        x_hat = x[rows].double() * r
        mean_dot = (dy64 * g * x_hat).mean(dim=-1, keepdim=True)
        dx[rows] = r * (dy64 * g - x_hat * mean_dot)
        dgamma += (dy64 * x_hat).sum(dim=0)
        del dy64, r, x_hat, mean_dot
    return {"dx": dx, "dgamma": dgamma}
