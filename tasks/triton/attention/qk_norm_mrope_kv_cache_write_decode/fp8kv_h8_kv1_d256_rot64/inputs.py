"""Positions, cache slots and the rotary table of the attention prologue. The pool has one token per
page; slot 0 is SGLang's padding slot and is never written. Every slot holds random FP8 bytes, so a
stray write changes the pool. Decode: each sequence adds one token, written to a free slot scattered
through the pool. Its time position is up to max_context; its height and width positions are drawn
independently, so a candidate that takes a frequency's position from the wrong row fails. SGLang's backend passes
unit FP8 scales; here each scale is 0.5 or 2 (a power of two, so the division is exact), so a kernel
that ignores k_scale or v_scale fails."""
import torch

ROPE_THETA = 10_000_000.0


def layout(axes):
    """Time positions of every token."""
    longest = axes["max_context"]
    span = longest - longest // 4
    return [longest - (i * 2654435761) % span for i in range(axes["batch"])]


def rotary_table(rows, d):
    """SGLang's RotaryEmbedding cos/sin cache (float32 on the host, stored as bfloat16 on ROCm)."""
    inv_freq = 1.0 / ROPE_THETA ** (torch.arange(0, d, 2, dtype=torch.float) / d)
    freqs = torch.einsum("i,j -> ij", torch.arange(rows, dtype=torch.float), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), -1).to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch = axes["batch"]
    pool = (axes["pool_slots"], axes["num_kv_heads"], axes["head_dim"])
    caches = {}
    for name in ("key_cache", "value_cache"):
        noise = torch.randint(0, 256, pool, generator=generator, device=device, dtype=torch.uint8)
        caches[name] = noise.masked_fill_((noise & 0x7F) == 0x7F, 0).view(torch.float8_e4m3fn)
    slots = torch.randperm(axes["pool_slots"] - 1, generator=generator, device=device)
    time = torch.tensor(layout(axes), device=device, dtype=torch.int64)
    spatial = torch.randint(0, axes["max_context"] + 1, (2, batch), generator=generator, device=device)
    scales = 2.0 ** (2 * torch.randint(0, 2, (2,), generator=generator, device=device) - 1).float()
    return {**caches,
            "positions": torch.cat([time[None], spatial.to(torch.int64)]).contiguous(),
            "cache_locations": (slots[:batch] + 1).to(torch.int64),
            "cos_sin_cache": rotary_table(axes["max_position"], axes["rotary_dim"]).to(device),
            "k_scale": scales[:1].clone(), "v_scale": scales[1:].clone()}
