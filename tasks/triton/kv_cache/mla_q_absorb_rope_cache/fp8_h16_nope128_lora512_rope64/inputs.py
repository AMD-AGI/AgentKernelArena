"""Generator for DeepSeek-R1's YaRN rotary tables and the decode batch's cache slots."""
import math

import torch

# DeepSeek-R1's rope_scaling: YaRN, factor 40 over 4096 original positions, beta_fast 32,
# beta_slow 1, mscale = mscale_all_dim = 1 (so the tables are not rescaled).
BASE, FACTOR, ORIGINAL, BETA_FAST, BETA_SLOW = 10000.0, 40, 4096, 32, 1


def _correction_dim(rotations, dim):
    return dim * math.log(ORIGINAL / (rotations * 2 * math.pi)) / (2 * math.log(BASE))


def yarn_tables(rope_dim, positions):
    """cos, sin [positions, rope_dim // 2] in float32, as SGLang's YaRN rotary computes them."""
    pos_freqs = BASE ** (torch.arange(0, rope_dim, 2, dtype=torch.float) / rope_dim)
    extrapolation, interpolation = 1.0 / pos_freqs, 1.0 / (FACTOR * pos_freqs)
    low = max(math.floor(_correction_dim(BETA_FAST, rope_dim)), 0)
    high = min(math.ceil(_correction_dim(BETA_SLOW, rope_dim)), rope_dim - 1)
    ramp = ((torch.arange(rope_dim // 2, dtype=torch.float) - low) / (high - low)).clamp(0, 1)
    mask = 1 - ramp
    inv_freq = interpolation * (1 - mask) + extrapolation * mask
    freqs = torch.outer(torch.arange(positions, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def make_inputs(case, inputs, generator, device):
    a = case["axes"]
    tokens, slots = a["tokens"], a["cache_slots"]
    if tokens > slots:
        raise ValueError(f"{tokens} tokens need as many distinct cache slots; the cache has {slots}")
    cos, sin = yarn_tables(a["rope_dim"], a["max_position"])
    # One new token per sequence, each written to its own slot anywhere in the cache.
    slot_mapping = torch.randperm(slots, generator=generator, device=device)[:tokens].to(torch.int64)
    return {"cos": cos.to(torch.bfloat16).to(device), "sin": sin.to(torch.bfloat16).to(device),
            "slot_mapping": slot_mapping}
