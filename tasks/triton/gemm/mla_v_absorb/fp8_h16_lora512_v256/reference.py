"""High-precision MLA absorbed value projection reference (float64)."""
import torch


def reference(*, latent, w_vc, w_scale):
    return torch.einsum("mhr,hvr->mhv", latent.double(), w_vc.double()) * w_scale.double()
