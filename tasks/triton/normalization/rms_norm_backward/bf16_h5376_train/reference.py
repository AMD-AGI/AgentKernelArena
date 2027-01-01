"""Float64 reference of the RMSNorm backward (its vector-Jacobian product), used only for correctness.

y = gamma * x_hat with x_hat = x * rsigma and rsigma = (mean(x^2) + epsilon)^(-1/2) per token, so
dx = rsigma * (dy * gamma - x_hat * mean(dy * gamma * x_hat)) over the hidden axis and dgamma = sum over tokens of
dy * x_hat, with the rsigma the forward saved. dx is computed a chunk of tokens at a time and dgamma adds up in
float64 over the chunks. Nothing is rounded.
"""
import torch

CHUNK_TOKENS = 16384


def reference(*, dy, x, gamma, rsigma):
    g = gamma.double()
    dx = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    dgamma = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        dy64 = dy[rows].double()
        r = rsigma[rows].double()[:, None]
        x_hat = x[rows].double() * r
        dx[rows] = r * (dy64 * g - x_hat * (dy64 * g * x_hat).mean(dim=-1, keepdim=True))
        dgamma += (dy64 * x_hat).sum(dim=0)
        del dy64, r, x_hat
    return {"dx": dx, "dgamma": dgamma}
