"""MLA query absorption and FP8 latent cache write reference (float64 GEMM, unrounded)."""
import torch

NOPE = 128


def reference(*, query, latent, key_tail, w_kc, cache_locations, kv_cache):
    w = w_kc.double()
    nope = torch.cat([torch.einsum("mhn,hln->mhl", q[..., :NOPE].double(), w) for q in query.split(32768)])
    q_cat = torch.cat([nope, query[..., NOPE:].double()], -1)
    key = torch.cat([latent, key_tail], -1)
    cache = kv_cache.float()
    cache[cache_locations] = key.to(torch.float8_e4m3fn).float()
    return {"q_cat": q_cat, "key": key.float(), "kv_cache": cache}
