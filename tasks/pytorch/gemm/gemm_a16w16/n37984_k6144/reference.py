"""out = a @ b.T accumulated in float64 (rounded to bfloat16 by the comparison)."""
import torch


def reference(*, a, b):
    w = b.double()
    return torch.cat([chunk.double() @ w.T for chunk in a.split(64)])
