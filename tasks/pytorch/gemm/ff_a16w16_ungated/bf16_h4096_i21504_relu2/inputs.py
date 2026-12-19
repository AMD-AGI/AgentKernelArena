"""Hidden states and weights of Nemotron-H 8B's MLP: per-channel and per-row scales, outlier channels, large units
and hot tokens.

x stands for the block's RMS norm output: normal, each channel scaled by exp(0.5 z), z standard normal, except 4 random
outlier channels at 16 times the median scale, normalized to unit mean square.

w_up (up_proj.weight) is normal with standard deviation 1/sqrt(hidden_size), each row scaled by exp(0.2 z), so the
pre-activations have about unit variance. A random 1/512 of the units (42 of 21504) have rows UP_SCALE times
1/sqrt(hidden_size), without the spread: their pre-activations pass 90, where the square passes 8100, so relu^2 is
exercised far along its range. Their columns of w_down (down_proj.weight) are DOWN_SCALE as large, so they carry a
minority of the output's variance instead of nearly all of it.

w_down is normal with standard deviation 1/sqrt(intermediate_size).

One token in HOT_TOKEN_FRACTION (at least two) is a hot token, its row of x scaled as a whole by one of HOT_SCALES,
alternately, before the rounding to bfloat16: a synthetic range stress, beyond what a norm's output holds. Its
pre-activations have a standard deviation of about its scale (32 times that in the large units), so every draw with
hot tokens has pre-activations past 256, where h = relu(pre)^2 passes float16's largest value. The hot tokens are
drawn after every other input, so every other element is that of the draw without them.

Cases whose id ends in COLD_SUFFIX skip the hot-token step and have none: there the ordinary tokens carry the output's
whole sum of squares, so its mean error is theirs.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
ROW_SPREAD = 0.2
LARGE_UNIT_FRACTION = 512  # one unit in LARGE_UNIT_FRACTION is a large unit
UP_SCALE = 32.0
DOWN_SCALE = 1.0 / 96
HOT_TOKEN_FRACTION = 512  # one token in HOT_TOKEN_FRACTION is a hot token
HOT_SCALES = (24.0, 80.0)
COLD_SUFFIX = "_cold"  # cases without hot tokens


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, intermediate = axes["n_tokens"], axes["hidden_size"], axes["intermediate_size"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    row_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_()
    row_scale[units] = UP_SCALE
    row_scale.mul_(hidden ** -0.5)
    w_up = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    column_scale = torch.full((intermediate,), intermediate ** -0.5, device=device)
    column_scale[units] *= DOWN_SCALE
    w_down = torch.randn(hidden, intermediate, generator=generator, device=device).mul_(column_scale)

    if not case["id"].endswith(COLD_SUFFIX):
        hot = torch.randperm(tokens, generator=generator, device=device)[:max(2, tokens // HOT_TOKEN_FRACTION)]
        hot_scale = torch.tensor(HOT_SCALES, device=device)[torch.arange(hot.numel(), device=device) % len(HOT_SCALES)]
        x[hot] *= hot_scale[:, None]
    return {"x": x.to(torch.bfloat16), "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
