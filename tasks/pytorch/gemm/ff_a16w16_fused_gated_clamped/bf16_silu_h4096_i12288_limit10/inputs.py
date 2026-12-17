"""Hidden states and weights of GLM-5.3-Flash's dense MLP (layers 0-2): a mean direction, per-channel and per-row
scales, outlier channels, and units whose gate and up pass the clamp limit 10.

x is the post-attention RMS norm's output, normalized here to unit mean square: normal plus a mean direction shared by
all tokens (MEAN_SCALE times a normal vector), each channel scaled by exp(0.5 z), z standard normal, except 4 random
outlier channels at 16 times the median scale.

w_up stacks gate_proj.weight over up_proj.weight. Its rows are normal with standard deviation 1/sqrt(hidden_size)
times exp(0.3 z) per gate row and exp(0.25 z) per up row, the gate and up rows of one unit sharing their z with
correlation -0.6 (the spreads and the correlation of the row norms of GLM-5.3-Flash's trained gate_proj and up_proj in
layers 0-2), so gate and up have about unit variance. Two sets of units reach the clamp:
- a random 1/128 of the units (96 of 12288) have gate and up rows 16 times larger: their gates pass the upper limit 10
  in about a quarter of the elements and their up values pass +-10 in about half, so both clamps act, on both sides
  of up; their rows of w_down (columns of down_proj) are CLAMP_DOWN_SCALE times the others, so those units carry about
  two fifths of the output's variance instead of nearly all of it;
- another random 1/512 (24) have gate rows 32 times larger: their gates pass 10 often and reach about -100 below,
  deep in SiLU's negative tail; their rows of w_down are 4 times smaller.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.09 z) per row (the spread of the
column norms of the trained down_proj).
"""
import math

import torch

CHANNEL_SPREAD = 0.5
MEAN_SCALE = 0.3
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
GATE_SPREAD = 0.3
UP_SPREAD = 0.25
ROW_CORRELATION = -0.6
DOWN_SPREAD = 0.09
CLAMP_UNIT_FRACTION = 128  # one unit in CLAMP_UNIT_FRACTION has gate and up rows CLAMP_SCALE times larger
CLAMP_SCALE = 16.0
CLAMP_DOWN_SCALE = 0.12
LARGE_UNIT_FRACTION = 512  # one unit in LARGE_UNIT_FRACTION has a gate row GATE_SCALE times larger
GATE_SCALE = 32.0
DOWN_SCALE = 0.25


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
    clamped = units[:intermediate // CLAMP_UNIT_FRACTION]
    large = units[intermediate // CLAMP_UNIT_FRACTION:][:intermediate // LARGE_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[clamped] *= CLAMP_SCALE
    row_scale[clamped + intermediate] *= CLAMP_SCALE
    row_scale[large] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[clamped] *= CLAMP_DOWN_SCALE
    down_scale[large] *= DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
