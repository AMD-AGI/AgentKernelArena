"""Float64 reference of the backward of Qwen3-30B-A3B's language-model head (lm_head, an nn.Linear without a bias).

The forward is out = a @ b^T. Given grad_out, the vector-Jacobian product is grad_a = grad_out @ b and
grad_b = grad_out^T @ a, every product and sum in float64; the results are returned unrounded. The token axis is
taken in chunks so that no float64 copy of the whole [m, n] logit gradient is held.
"""
import torch

CHUNK_TOKENS = 2048


def reference(*, a, b, grad_out):
    a, b = a.double(), b.double()
    grad_a = torch.empty_like(a)
    grad_b = torch.zeros_like(b)
    for start in range(0, a.shape[0], CHUNK_TOKENS):
        g = grad_out[start:start + CHUNK_TOKENS].double()
        torch.mm(g, b, out=grad_a[start:start + CHUNK_TOKENS])
        grad_b.addmm_(g.T, a[start:start + CHUNK_TOKENS])
    return grad_a, grad_b
