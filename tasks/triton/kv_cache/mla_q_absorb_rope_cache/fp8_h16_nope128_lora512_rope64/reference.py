"""High-precision MLA query absorption, RoPE and cache write reference (float64)."""
import torch


def _rope_gptj(x, cos, sin):
    """Interleaved pairs (x[2i], x[2i+1]) rotated by the angle of frequency i."""
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = odd * cos + even * sin
    return out


def reference(*, q, kv_latent, k_rope, w_kc, w_scale, cos, sin, positions, slot_mapping, kv_cache, kv_scale):
    nope = w_kc.shape[-1]
    c, s = cos.double()[positions], sin.double()[positions]
    absorbed = torch.einsum("mhn,hln->mhl", q[..., :nope].double(), w_kc.double()) * w_scale.double()
    q_out = torch.cat([absorbed, _rope_gptj(q[..., nope:].double(), c[:, None], s[:, None])], -1)
    cache = kv_cache.double()
    cache[slot_mapping] = torch.cat([kv_latent.double(), _rope_gptj(k_rope.double(), c, s)], -1) / kv_scale.double()
    return {"q_out": q_out, "kv_cache": cache}
