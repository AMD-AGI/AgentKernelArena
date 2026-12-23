"""Float64 reference of the backward of Gemma 3n E4B's language-model head (lm_head, an nn.Linear without a bias).

The forward is out = a @ b.T. Given grad_out, the vector-Jacobian product is grad_a = grad_out @ b and
grad_b = grad_out^T @ a, every product and sum in float64 from the bfloat16 inputs; the results are returned
unrounded. The token axis is taken 2048 rows at a time, so that no float64 copy of the whole [m, n] gradient is held.
"""
import torch

_CHUNK_ROWS = 2048


def reference(*, a, b, grad_out):
    a64, b64 = a.double(), b.double()
    grad_a = torch.empty_like(a64)
    grad_b = torch.zeros_like(b64)
    for start in range(0, a64.shape[0], _CHUNK_ROWS):
        g = grad_out[start:start + _CHUNK_ROWS].double()
        torch.mm(g, b64, out=grad_a[start:start + _CHUNK_ROWS])
        grad_b.addmm_(g.T, a64[start:start + _CHUNK_ROWS])
    return grad_a, grad_b
