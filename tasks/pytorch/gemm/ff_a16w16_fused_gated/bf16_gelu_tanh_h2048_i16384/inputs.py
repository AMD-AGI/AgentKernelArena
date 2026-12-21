"""Hidden states and weights of the Gemma 3n E4B MLP in its dense layers: channel scales, a mean direction, outlier
channels, large and near-dead gate units.

x is the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a
normal vector), each channel scaled by exp(0.8 z), z standard normal, except 4 random outlier channels at 32 times the
median scale, the channel scales normalized to unit mean square.

w_up stacks gate_proj.weight over up_proj.weight, w_down is the transpose of down_proj.weight. Both are normal with
the config's initializer_range, 0.02 (the checkpoint's license does not allow reading its statistics), so gate and up
have a standard deviation of about 0.95. A random 1/512 of the gate rows (32 of 16384) are GATE_SCALE times larger:
those units' pre-activations pass |gate| = 90, so GELU is checked deep in both saturated tails and past
|gate| = 10.1, where a tanh written with exp(2 z) overflows float32. Their rows of w_down (columns of down_proj) are
DOWN_SCALE times the others, so they carry about a tenth of the output's variance instead of most of it. DEAD_UNITS
other gate rows, drawn last, are DEAD_SPREAD times the others minus a multiple of the mean direction of x, both
without the outlier channels, so that those near-dead units' gates sit about DEAD_CENTER below zero for every token,
massive-activation tokens included: GELU's near negative tail, -0.0036 at -3, -6.2e-4 at -3.5 and -7.0e-5 at -4.

One token in 1024 (at least one per case) is a massive-activation token: the first outlier channel carries +-3072 to
+-12288 (log-uniform). Its gate and up values reach the hundreds and thousands, and its gated intermediate passes
65504, the float16 maximum. Cases whose id ends in "_plain" draw the same random numbers but write no
massive-activation token, so that the ordinary tokens alone set the output's mean error and energy.
"""
import math

import torch

CHANNEL_SPREAD = 0.8
MEAN_SCALE = 0.3
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 32.0
INIT_STD = 0.02  # text_config.initializer_range
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 40.0
DOWN_SCALE = 0.15
DEAD_UNITS = 256  # near-dead gate units, their gates about -DEAD_CENTER for every token
DEAD_CENTER = 3.5
DEAD_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
SPIKE_EVERY = 1024  # one massive-activation token per SPIKE_EVERY tokens, at least one
SPIKE_LOW, SPIKE_HIGH = 3072.0, 12288.0


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_up[units] *= GATE_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_down[units] *= DOWN_SCALE

    spikes = max(1, tokens // SPIKE_EVERY)
    rows = torch.randperm(tokens, generator=generator, device=device)[:spikes]
    magnitude = torch.rand(spikes, generator=generator, device=device).mul_(math.log(SPIKE_HIGH / SPIKE_LOW)).exp_()
    sign = torch.randint(0, 2, (spikes,), generator=generator, device=device).mul_(2).sub_(1)
    if not case["id"].endswith("_plain"):
        x[rows, outliers[0]] = magnitude * SPIKE_LOW * sign

    # Near-dead units, drawn last: their gate rows point against the mean direction of x.
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[units] = False
    candidates = ordinary.nonzero().flatten()
    dead = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:DEAD_UNITS]]
    direction = mean.clone()
    direction[outliers] = 0.0  # outlier channels and massive-activation tokens move no near-dead gate
    w_dead = w_up[dead] * DEAD_SPREAD
    w_dead[:, outliers] = 0.0
    w_up[dead] = w_dead - direction * (DEAD_CENTER / direction.square().sum())
    return {"x": x.to(torch.bfloat16), "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16)}
