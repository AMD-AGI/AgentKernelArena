"""Float64 reference of the Phi-4 language-model head (Transformers lm_head, nn.Linear without a bias).

out = a @ b^T with every product and sum in float64; the result is returned unrounded.
"""
import torch


def reference(*, a, b):
    return a.double() @ b.double().T
