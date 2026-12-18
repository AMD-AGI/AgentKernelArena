"""Hidden states and weights of Qwen3-VL-8B's text MLP: per-channel and per-row scales, outlier channels and large
gate units.

x is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, except 4
random outlier channels at 16 times the median scale, normalized to unit mean square.

w_up stacks gate_proj.weight over up_proj.weight. Its rows are normal with standard deviation 1/sqrt(hidden_size)
times exp(0.12 z) per gate row and exp(0.08 z) per up row, the gate and up rows of one unit sharing their z with
correlation 0.6 (the spreads and the correlation of the row norms of Qwen3-VL-8B's trained gate_proj and up_proj),
so gate and up have about unit variance. A random 1/512 of the gate rows (24 of 12288) are 32 times larger: those
units' pre-activations reach |gate| > 88.7, where exp(|gate|) overflows float32, so SiLU is checked deep in both
saturated tails.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.1 z) per row (the spread of the
column norms of the trained down_proj); the large units' rows are 4 times smaller, so they carry about 15% of the
output's variance instead of most of it.
"""
import math

import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
GATE_SPREAD = 0.12
UP_SPREAD = 0.08
ROW_CORRELATION = 0.6
DOWN_SPREAD = 0.1
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
DOWN_SCALE = 0.25


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[units] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[units] *= DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
