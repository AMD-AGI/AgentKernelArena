"""Hidden states and weights of Nemotron-H 8B's MLP: per-channel and per-row scales, outlier channels and large units.

x is the block's RMS norm output: normal, each channel scaled by exp(0.5 z), z standard normal, except 4 random
outlier channels at 16 times the median scale, normalized to unit mean square.

w_up (up_proj.weight) is normal with standard deviation 1/sqrt(hidden_size), each row scaled by exp(0.2 z), so the
pre-activations have about unit variance. A random 1/512 of the units (42 of 21504) have rows UP_SCALE times
1/sqrt(hidden_size), without the spread: their pre-activations pass 90, where the square passes 8100, so relu^2 is
exercised far along its range. Their columns of w_down (down_proj.weight) are DOWN_SCALE as large, so they carry a
minority of the output's variance instead of nearly all of it.

w_down is normal with standard deviation 1/sqrt(intermediate_size).
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
ROW_SPREAD = 0.2
LARGE_UNIT_FRACTION = 512  # one unit in LARGE_UNIT_FRACTION is a large unit
UP_SCALE = 32.0
DOWN_SCALE = 1.0 / 96


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, intermediate = axes["n_tokens"], axes["hidden_size"], axes["intermediate_size"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    row_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_()
    row_scale[units] = UP_SCALE
    row_scale.mul_(hidden ** -0.5)
    w_up = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    column_scale = torch.full((intermediate,), intermediate ** -0.5, device=device)
    column_scale[units] *= DOWN_SCALE
    w_down = torch.randn(hidden, intermediate, generator=generator, device=device).mul_(column_scale)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
