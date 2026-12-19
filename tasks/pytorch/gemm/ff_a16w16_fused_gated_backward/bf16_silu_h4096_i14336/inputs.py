"""Hidden states, weights and output gradient of Llama 3.1 8B's MLP for its backward.

x is the post-attention RMS norm's output: each channel c is scale_c * (mean_c + n), n standard normal per token, with
scale_c = exp(CHANNEL_SPREAD z) and mean_c = MEAN_SPREAD z', z and z' standard normal, normalized to unit mean square.
One token in SPIKE_TOKEN_FRACTION (at least two) is a spike token: its values in SPIKE_CHANNELS random channels, the
same for every spike token, are SPIKE_VALUE with a fixed sign per channel.

w_up stacks gate_proj.weight over up_proj.weight: normal with standard deviation 1/sqrt(hidden_size) times
exp(GATE_SPREAD z) per gate row and exp(UP_SPREAD z) per up row, the gate and up rows of one unit sharing their z with
correlation ROW_CORRELATION. A random 1/LARGE_UNIT_FRACTION of the gate rows (the large units) are GATE_SCALE times
larger, so their pre-activations pass |gate| = 88.7, where exp(|gate|) overflows float32; another
1/MODERATE_UNIT_FRACTION (the moderate units) are MODERATE_GATE_SCALE times larger. Of the other units, as many as
1/OFF_UNIT_FRACTION of all units (the off units) have their gate rows pointed against the mean direction of x by
OFF_UNIT_MARGIN, so their gate is about -7 on every token, in SiLU's negative tail, and as many as 1/ON_UNIT_FRACTION
(the on units) point along it by ON_UNIT_MARGIN, so their gate is about 5.5, where SiLU and its derivative approach but
do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(DOWN_SPREAD z) per row. The rows of the
large units are LARGE_DOWN_SCALE times that and those of the moderate and on units ACTIVE_DOWN_SCALE times, so that
each such unit's share of grad_x (through grad_h = grad_out @ w_down^T) is about an ordinary unit's.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger); a spike token's row is SPIKE_GRAD_SCALE times that. The coin is the
generator's last draw and consumes the same generator state whatever its outcome.
"""
import math

import torch

CHANNEL_SPREAD = 0.15
MEAN_SPREAD = 0.5  # per-channel mean of x, in units of the channel's scale
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_VALUE = 32.0
GATE_SPREAD = 0.12
UP_SPREAD = 0.08
ROW_CORRELATION = 0.6
DOWN_SPREAD = 0.1
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
LARGE_DOWN_SCALE = 1 / 32
MODERATE_UNIT_FRACTION = 64  # one gate row in MODERATE_UNIT_FRACTION belongs to a moderate unit
MODERATE_GATE_SCALE = 5.0
OFF_UNIT_FRACTION = 64  # one unit in OFF_UNIT_FRACTION is an off unit
OFF_UNIT_MARGIN = 7.0
ON_UNIT_FRACTION = 64  # one unit in ON_UNIT_FRACTION is an on unit
ON_UNIT_MARGIN = 5.5
ACTIVE_DOWN_SCALE = 1 / 6  # w_down rows of the moderate and on units
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
SPIKE_GRAD_SCALE = 2.0 ** -5  # 1 / SPIKE_VALUE


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SPREAD)
    scale /= scale.square().mul(mean.square().add(1)).mean().sqrt()
    mean.mul_(scale)  # the mean direction of x
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(2, tokens // SPIKE_TOKEN_FRACTION)]
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1).float()
    x[spikes[:, None], channels] = (SPIKE_VALUE * sign).expand(spikes.numel(), -1)
    x = x.to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)
    large = units[:intermediate // LARGE_UNIT_FRACTION]
    moderate = units[intermediate // LARGE_UNIT_FRACTION:][:intermediate // MODERATE_UNIT_FRACTION]
    first = intermediate // LARGE_UNIT_FRACTION + intermediate // MODERATE_UNIT_FRACTION
    off_units = units[first:first + intermediate // OFF_UNIT_FRACTION]
    on_units = units[first + intermediate // OFF_UNIT_FRACTION:][:intermediate // ON_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[large] *= GATE_SCALE
    row_scale[moderate] *= MODERATE_GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale)
    w_up[off_units] -= mean * (OFF_UNIT_MARGIN / mean.square().sum())
    w_up[on_units] += mean * (ON_UNIT_MARGIN / mean.square().sum())

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[large] *= LARGE_DOWN_SCALE
    down_scale[moderate] *= ACTIVE_DOWN_SCALE
    down_scale[on_units] *= ACTIVE_DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[spikes] *= SPIKE_GRAD_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
