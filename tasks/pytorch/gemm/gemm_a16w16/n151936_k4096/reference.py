"""Float64 reference of Qwen3-VL-8B's language-model head (Transformers lm_head, an nn.Linear without a bias).

out = a @ b^T with every product and sum in float64, rows of a in chunks; the result is returned unrounded.
"""
import torch

CHUNK_TOKENS = 2048


def reference(*, a, b):
    b64 = b.double()
    out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float64, device=a.device)
    for start in range(0, a.shape[0], CHUNK_TOKENS):
        torch.mm(a[start:start + CHUNK_TOKENS].double(), b64.T, out=out[start:start + CHUNK_TOKENS])
    return out
