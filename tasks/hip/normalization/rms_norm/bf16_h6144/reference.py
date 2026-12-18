"""High-precision RMSNorm reference (float64)."""
import torch


def reference(*, x, weight, epsilon):
    value = x.double()
    return value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + epsilon) * weight.double()
