"""High-precision attention prologue in float64: the q / gate split, per-head Gemma RMSNorm of q and
k, interleaved multimodal NeoX rotary over the first rotary dims, and the FP8 write of k and v to
each token's cache slot.

q and k are returned unrounded (the comparison rounds). The cache holds what the stages store: k
rounded to bfloat16 after the norm and again after the rotation, as SGLang's stages hand it on, then
divided by k_scale and cast to FP8."""
import torch

HEADS, SECTION_H, SECTION_W = 8, 11, 10


def frequency_rows(half, device):
    """Which positions row (0 time, 1 height, 2 width) each rotary frequency reads."""
    i = torch.arange(half, device=device)
    row = torch.zeros(half, dtype=torch.long, device=device)
    row[(i % 3 == 1) & (i <= 3 * SECTION_H)] = 1
    row[(i % 3 == 2) & (i <= 3 * SECTION_W)] = 2
    return row


def reference(*, qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache, cache_locations,
              key_cache, value_cache, k_scale, v_scale, eps, **_):
    kv_heads, d = key_cache.shape[1], key_cache.shape[2]
    m, rot = qkv.shape[0], cos_sin_cache.shape[1]
    half = rot // 2
    q_gate, k, v = qkv.split([2 * HEADS * d, kv_heads * d, kv_heads * d], -1)
    q, gate = q_gate.reshape(m, HEADS, 2 * d).split(d, -1)

    def norm(x, w, n, staged):
        x = x.double().reshape(m, n, d)
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.double())
        return y.to(torch.bfloat16) if staged else y

    frequency = torch.arange(half, device=qkv.device)
    pos = positions.long()[frequency_rows(half, qkv.device)].T  # [m, half]
    table = cos_sin_cache.double()
    cos, sin = table[pos, frequency][:, None, :], table[pos, half + frequency][:, None, :]

    def rope(x, staged):
        x1, x2 = x[..., :rot].double().split(half, -1)
        y = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rot:].double()), -1)
        return y.to(torch.bfloat16) if staged else y

    q_out = rope(norm(q, q_norm_weight, HEADS, False), False)
    k_out = rope(norm(k, k_norm_weight, kv_heads, False), False)
    k_staged = rope(norm(k, k_norm_weight, kv_heads, True), True)
    slots = cache_locations.long()
    keys, values = key_cache.view(torch.uint8).clone(), value_cache.view(torch.uint8).clone()
    keys[slots] = (k_staged.float() / k_scale.float()).to(torch.float8_e4m3fn).view(torch.uint8)
    values[slots] = (v.float().reshape(m, kv_heads, d) / v_scale.float()).to(torch.float8_e4m3fn).view(torch.uint8)
    return {"q": q_out.reshape(m, -1).double(), "gate": gate.reshape(m, -1).double(),
            "k": k_out.reshape(m, -1).double(),
            "key_cache": keys.view(torch.float8_e4m3fn).double(),
            "value_cache": values.view(torch.float8_e4m3fn).double()}
