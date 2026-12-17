"""Hidden states and weights of Jamba Reasoning 3B's MLP: a mean direction, per-channel and per-row scales, outlier
channels, and gate units in SiLU's moderate and saturated ranges.

x is the pre-feedforward RMS norm's output (pre_ff_layernorm): normal plus a mean direction shared by all tokens
(MEAN_SCALE times a normal vector), each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier
channels at 16 times the median scale, the channel scales normalized to unit mean square.

w_up stacks gate_proj.weight over up_proj.weight. Its rows are normal with standard deviation 1/sqrt(hidden_size)
times exp(0.1 z) per gate row and exp(0.05 z) per up row, the gate and up rows of one unit sharing their z with
correlation 0.4 (the spreads and the correlation of the row norms of Jamba Reasoning 3B's trained gate_proj and
up_proj), so gate and up have about unit variance. A random 1/512 of the gate rows (16 of 8192) are 32 times larger:
those units' pre-activations pass |gate| = 88.7, where exp(|gate|) overflows float32, so SiLU is checked deep in both
saturated tails. Another random 1/64 (128 rows) are 5 times larger, so SiLU's moderate negative tail and its approach
to the identity (|gate| 3 to 8) carry a share of the output.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.07 z) per row (the spread of the
column norms of the trained down_proj); the 32-times units' rows are 4 times smaller, so they carry a minor share of
the output's variance instead of most of it.
"""
import math

import torch

CHANNEL_SPREAD = 0.5
MEAN_SCALE = 0.3
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
GATE_SPREAD = 0.1
UP_SPREAD = 0.05
ROW_CORRELATION = 0.4
DOWN_SPREAD = 0.07
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
DOWN_SCALE = 0.25
MODERATE_UNIT_FRACTION = 64  # one gate row in MODERATE_UNIT_FRACTION belongs to a moderate unit
MODERATE_GATE_SCALE = 5.0


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean).to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)
    large = units[:intermediate // LARGE_UNIT_FRACTION]
    moderate = units[intermediate // LARGE_UNIT_FRACTION:][:intermediate // MODERATE_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[large] *= GATE_SCALE
    row_scale[moderate] *= MODERATE_GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[large] *= DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
