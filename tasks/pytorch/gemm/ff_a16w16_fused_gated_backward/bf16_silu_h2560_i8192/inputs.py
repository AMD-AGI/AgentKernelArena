"""Hidden states, weights and output gradient of Jamba Reasoning 3B's MLP for its backward.

w_up stacks gate_proj.weight over up_proj.weight. Its rows are normal with standard deviation 1/sqrt(hidden_size)
times exp(0.1 z) per gate row and exp(0.05 z) per up row, the gate and up rows of one unit sharing their z with
correlation 0.4 (the spreads and the correlation of the row norms of Jamba Reasoning 3B's trained gate_proj and
up_proj), so gate and up have about unit variance. Four kinds of special units exercise SiLU and its derivative
across their range:

- large units, a random 1/512 of the units (16 of 8192): gate rows 32 times larger, so their gates pass |gate| = 88.7,
  where exp(|gate|) overflows float32, in both saturated tails;
- moderate units, a random 1/64 (128): gate rows 5 times larger, so SiLU's moderate negative tail and its approach to
  the identity (|gate| 3 to 8) carry their rows;
- off units, a random 1/64 of the others (128): gate rows pointed against the mean direction of x, by OFF_UNIT_MARGIN,
  so their gate is about -7 (a standard deviation of about 1.2 over tokens), where SiLU's derivative is small but not
  zero (-0.0055 at -7);
- on units, another 1/64 (128): gate rows pointed along it, by ON_UNIT_MARGIN, so their gate is about 5.5 (likewise
  spread), where SiLU and its derivative approach but do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.07 z) per row (the spread of the column
norms of the trained down_proj). The rows of the large, moderate and on units are divided by their gate scale (32, 5
and ON_UNIT_MARGIN): grad_h of those units shrinks by the factor by which their activation, or their gate row, grows,
so each special unit adds about as much to grad_x as an ordinary unit and the ordinary units carry most of every
grad_x row. The special units' own rows of grad_w_up and grad_w_down still sum every token.

x is the pre-feedforward RMS norm's output (pre_ff_layernorm): normal plus a mean direction shared by all tokens
(MEAN_SCALE times a normal vector), each channel scaled by exp(0.25 z), z standard normal, the channel scales normalized
to unit mean square. One token in SPIKE_EVERY (at least one) is a spike token: its values in 4 random channels, the
same for every spike token, are 16 times the median channel scale, with a fixed sign per channel.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger). One token in CONFIDENT_EVERY (a confidently predicted token) has its row
CONFIDENT_SCALE times smaller still. The power-of-two choice consumes the same generator state whatever its outcome,
so it changes no other value and no rounding. After it, one token in ZERO_EVERY (at least one; never a spike token
or the last token) gets an exactly zero grad_out row, as a token left out of the loss has.
"""
import math

import torch

CHANNEL_SPREAD = 0.25
MEAN_SCALE = 0.3
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256  # one spike token per SPIKE_EVERY tokens, at least one
GATE_SPREAD = 0.1
UP_SPREAD = 0.05
ROW_CORRELATION = 0.4
DOWN_SPREAD = 0.07
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
MODERATE_UNIT_FRACTION = 64  # one gate row in MODERATE_UNIT_FRACTION belongs to a moderate unit
MODERATE_GATE_SCALE = 5.0
OFF_UNIT_FRACTION = 64  # one unit in OFF_UNIT_FRACTION is an off unit
OFF_UNIT_MARGIN = 7.0
ON_UNIT_FRACTION = 64  # one unit in ON_UNIT_FRACTION is an on unit
ON_UNIT_MARGIN = 5.5
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
CONFIDENT_EVERY = 8  # one token in CONFIDENT_EVERY is a confidently predicted token
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 512  # one token in ZERO_EVERY has a zero grad_out row, at least one


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    x[spikes[:, None], channels] = (SPIKE_SCALE * scale.median() * sign).expand(spikes.numel(), -1)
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
    down_scale[large] /= GATE_SCALE
    down_scale[moderate] /= MODERATE_GATE_SCALE
    down_scale[on_units] /= ON_UNIT_MARGIN
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    confident = torch.randperm(tokens, generator=generator, device=device)[:tokens // CONFIDENT_EVERY]
    grad_out[confident] *= CONFIDENT_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    order = torch.randperm(tokens - 1, generator=generator, device=device)
    order = order[~torch.isin(order, spikes)]
    grad_out[order[:max(1, tokens // ZERO_EVERY)]] = 0
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
