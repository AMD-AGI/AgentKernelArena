"""Float64 reference of Gemma 3n E4B's language-model head: out = a @ b.T.

Every product and sum is taken in float64 from the bfloat16 inputs, 1024 rows of a at a time, and the result is
returned unrounded.
"""
import torch

_CHUNK_ROWS = 1024


def reference(*, a, b):
    w = b.double()
    out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float64, device=a.device)
    for start in range(0, a.shape[0], _CHUNK_ROWS):
        torch.mm(a[start:start + _CHUNK_ROWS].double(), w.T, out=out[start:start + _CHUNK_ROWS])
    return out
