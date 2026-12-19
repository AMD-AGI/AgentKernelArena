"""Hidden states, weights and output gradient of Qwen3.8-27B's MLP for its backward.

x is the post-attention RMS norm's output: each channel c is scale_c * n + mean_c, n standard normal per token, with
scale_c = exp(CHANNEL_SPREAD z) normalized to unit mean square and mean_c = MEAN_SCALE scale_c z', z and z' standard
normal (a mean direction shared by every token). One token in SPIKE_TOKEN_FRACTION (at least two) is a spike token: its
values in SPIKE_CHANNELS random channels, the same for every spike token, are SPIKE_VALUE with a fixed sign per channel.

w_up stacks gate_proj.weight over up_proj.weight: normal with standard deviation 1/sqrt(hidden_size) times
exp(0.08 z) per gate row and exp(0.06 z) per up row, the gate and up rows of one unit sharing their z with correlation
0.7. A random 1/512 of the gate rows (the large units) are GATE_SCALE times larger, whose pre-activations pass
|gate| = 88.7, where exp(|gate|) overflows float32; another 1/64 (the moderate units) are MODERATE_GATE_SCALE times
larger. Then a random 1/OFF_UNIT_FRACTION of the other units (the off units) have their gate rows pointed against the
mean direction of x, by OFF_UNIT_MARGIN: their gate is about -7 on every token, in SiLU's negative tail, which then
carries their whole rows of grad_w_up and grad_w_down. Another 1/ON_UNIT_FRACTION (the on units) point along it, by
ON_UNIT_MARGIN: their gate is about 5.5, where SiLU and its derivative approach but do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.06 z) per row. The rows of the large,
moderate and on units are divided by their gate scale (GATE_SCALE, MODERATE_GATE_SCALE) or margin (ON_UNIT_MARGIN):
grad_x sums every unit's gate and up terms, and a unit's terms grow with its gate, so without this a few hundred
units would carry most of grad_x and its per-row error floor; divided, each carries about an ordinary unit's share.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger); a spike token's row is SPIKE_GRAD_SCALE times that, and one other token in
QUIET_TOKEN_FRACTION (a confidently predicted token) has its row QUIET_SCALE times that. The power-of-two choice is
drawn after every other value but the zero rows below and consumes the same generator state whatever its outcome, so
it changes no other value and no rounding.

Cases whose id ends in "_masked" then have exactly zero grad_out rows, as right-padded tokens have at every layer and
tokens left out of the loss at the last layer: those of the ordinary tokens (neither spike nor quiet tokens) among the
last tokens // MASKED_TAIL_EVERY tokens, a trailing run, and of tokens // MASKED_EVERY of the earlier ordinary tokens,
picked by a random permutation, the generator's last call, after the coin. The rows are zeroed after the coin's scale,
so they are zero whichever magnitude the draw takes, and every other value of such a draw is what its seed draws
without the suffix. A kernel that scales each token's row by its own largest magnitude divides 0 by 0 there.
"""
import math

import torch

CHANNEL_SPREAD = 0.15
MEAN_SCALE = 0.3  # the mean direction of x, in units of the channel's scale
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_VALUE = 32.0
GATE_SPREAD = 0.08
UP_SPREAD = 0.06
ROW_CORRELATION = 0.7
DOWN_SPREAD = 0.06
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
SPIKE_GRAD_SCALE = 2.0 ** -5  # 1 / SPIKE_VALUE
QUIET_TOKEN_FRACTION = 8  # one token in QUIET_TOKEN_FRACTION has a much smaller output gradient
QUIET_SCALE = 2.0 ** -20
MASKED_TAIL_EVERY = 32  # _masked cases: the ordinary tokens among the last tokens // 32 have zero grad_out rows
MASKED_EVERY = 64  # and tokens // 64 of the earlier ordinary tokens


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    order = torch.randperm(tokens, generator=generator, device=device)
    spike_count = max(2, tokens // SPIKE_TOKEN_FRACTION)
    spikes = order[:spike_count]
    quiet = order[spike_count:spike_count + tokens // QUIET_TOKEN_FRACTION]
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
    down_scale[large] /= GATE_SCALE
    down_scale[moderate] /= MODERATE_GATE_SCALE
    down_scale[on_units] /= ON_UNIT_MARGIN
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[spikes] *= SPIKE_GRAD_SCALE
    grad_out[quiet] *= QUIET_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    if case["id"].endswith("_masked"):  # drawn last, after the coin: every other value is as drawn without it
        ordinary = torch.ones(tokens, dtype=torch.bool, device=device)
        ordinary[spikes] = False
        ordinary[quiet] = False
        start = tokens - tokens // MASKED_TAIL_EVERY
        masked = ordinary.clone()
        masked[:start] = False  # the trailing run (right padding)
        earlier = ordinary[:start].nonzero().squeeze(1)
        pick = torch.randperm(earlier.numel(), generator=generator, device=device)
        masked[earlier[pick[:tokens // MASKED_EVERY]]] = True  # single tokens left out of the loss
        grad_out[masked] = 0.0
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
