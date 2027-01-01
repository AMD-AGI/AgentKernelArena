"""Float64 reference of the backward of the Llama 3.1 8B language-model head (lm_head, an nn.Linear without a bias).

The forward is out = a @ b^T. Given grad_out, the vector-Jacobian product is grad_a = grad_out @ b and
grad_b = grad_out^T @ a, every product and sum in float64; the results are returned unrounded. The token axis is taken
in chunks so that no float64 copy of the whole [m, n] logit gradient is held.
"""
import torch

CHUNK_TOKENS = 2048


def reference(*, a, b, grad_out):
    a64, b64 = a.double(), b.double()
    grad_a = torch.empty_like(a64)
    grad_b = torch.zeros_like(b64)
    for start in range(0, a64.shape[0], CHUNK_TOKENS):
        g = grad_out[start:start + CHUNK_TOKENS].double()
        torch.mm(g, b64, out=grad_a[start:start + CHUNK_TOKENS])
        grad_b.addmm_(g.T, a64[start:start + CHUNK_TOKENS])
    return grad_a, grad_b
