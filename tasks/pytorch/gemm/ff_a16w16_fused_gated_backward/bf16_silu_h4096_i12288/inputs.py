"""Hidden states, weights and output gradient of Qwen3-VL-8B's text MLP for its backward, with even gradient rows.

x is the post-attention RMS norm's output: each channel c is scale_c * n + mean_c, n standard normal per token, with
scale_c = exp(CHANNEL_SPREAD z) normalized to unit mean square and mean_c = MEAN_SCALE scale_c z', z and z' standard
normal. One token in SPIKE_TOKEN_FRACTION (at least two) is a spike token: its values in SPIKE_CHANNELS random
channels, the same for every spike token, are SPIKE_VALUE with a fixed sign per channel. No spike token, quiet token
(below) or zero row (_masked cases) lies among the last CLEAR_TAIL tokens, so that every case's tail is ordinary.

w_up stacks gate_proj.weight over up_proj.weight: normal with standard deviation 1/sqrt(hidden_size) times
exp(0.12 z) per gate row and exp(0.08 z) per up row, the gate and up rows of one unit sharing their z with
correlation 0.6. A random 1/512 of the gate rows (the large units) are GATE_SCALE = 32 times larger, whose
pre-activations pass |gate| = 88.7, where exp(|gate|) overflows float32. Then a random 1/OFF_UNIT_FRACTION of the other
units (the off units) have their gate rows pointed against the mean direction of x, by OFF_UNIT_MARGIN: their gate is
about -7 on every token, in SiLU's negative tail, which then carries their whole rows of grad_w_up and grad_w_down.
Another 1/ON_UNIT_FRACTION (the on units) point along it, by ON_UNIT_MARGIN: their gate is about 5.5, where SiLU and
its derivative approach but do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.1 z) per row. The large units' rows are
DOWN_SCALE = 1/32 of that and the on units' ON_DOWN_SCALE = 1/8, so that each of those units adds to a token's
grad_x about what an ordinary unit adds (their silu(gate) is about 32 and 5.5 times an ordinary unit's): the ordinary
units carry nearly all of every grad_x row, and its per-row bound is not set by a few units.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger); a spike token's row is SPIKE_GRAD_SCALE times that, and one other token in
QUIET_TOKEN_FRACTION (a confidently predicted token) has its row QUIET_SCALE times that. The power-of-two choice is
drawn after every other value but the zero rows below and consumes the same generator state whatever its outcome, so
it changes no other value and no rounding.

Cases whose id ends in "_masked" then have exactly zero grad_out rows, as tokens left out of the loss have at the last
layer: tokens // MASKED_EVERY of the ordinary tokens (neither spike nor quiet tokens) outside the last CLEAR_TAIL
tokens, picked by a random permutation, the generator's last call, after the coin. The rows are zeroed after the
coin's scale, so they are zero whichever magnitude the draw takes, and every other value of such a draw is what its
seed draws without the suffix. A kernel that scales each token's row by its own largest magnitude divides 0 by 0 there.
"""
import math

import torch

CHANNEL_SPREAD = 0.15
MEAN_SCALE = 0.3  # the mean direction of x, in units of the channel's scale
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_VALUE = 32.0
GATE_SPREAD = 0.12
UP_SPREAD = 0.08
ROW_CORRELATION = 0.6
DOWN_SPREAD = 0.1
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
DOWN_SCALE = 2.0 ** -5  # the large units' rows of w_down (1 / GATE_SCALE)
ON_DOWN_SCALE = 2.0 ** -3  # the on units' rows of w_down
OFF_UNIT_FRACTION = 64  # one unit in OFF_UNIT_FRACTION is an off unit
OFF_UNIT_MARGIN = 7.0
ON_UNIT_FRACTION = 64  # one unit in ON_UNIT_FRACTION is an on unit
ON_UNIT_MARGIN = 5.5
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
SPIKE_GRAD_SCALE = 2.0 ** -5  # 1 / SPIKE_VALUE
QUIET_TOKEN_FRACTION = 8  # one token in QUIET_TOKEN_FRACTION has a much smaller output gradient
QUIET_SCALE = 2.0 ** -20
MASKED_EVERY = 32  # _masked cases: tokens // 32 ordinary tokens have zero grad_out rows
CLEAR_TAIL = 64  # the last 64 tokens hold no spike or quiet token and no zero row


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    order = torch.randperm(tokens, generator=generator, device=device)
    order = order[order < tokens - CLEAR_TAIL]  # in permutation order, none of the last CLEAR_TAIL tokens
    spike_count = max(2, tokens // SPIKE_TOKEN_FRACTION)
    spikes = order[:spike_count]
    quiet = order[spike_count:spike_count + tokens // QUIET_TOKEN_FRACTION]
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1).float()
    x[spikes[:, None], channels] = (SPIKE_VALUE * sign).expand(spikes.numel(), -1)
    x = x.to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)
    large = units[:intermediate // LARGE_UNIT_FRACTION]
    first = intermediate // LARGE_UNIT_FRACTION
    off_units = units[first:first + intermediate // OFF_UNIT_FRACTION]
    on_units = units[first + intermediate // OFF_UNIT_FRACTION:][:intermediate // ON_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[large] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale)
    w_up[off_units] -= mean * (OFF_UNIT_MARGIN / mean.square().sum())
    w_up[on_units] += mean * (ON_UNIT_MARGIN / mean.square().sum())

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[large] *= DOWN_SCALE
    down_scale[on_units] *= ON_DOWN_SCALE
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
        ordinary[tokens - CLEAR_TAIL:] = False
        candidates = ordinary.nonzero().squeeze(1)
        pick = torch.randperm(candidates.numel(), generator=generator, device=device)
        grad_out[candidates[pick[:tokens // MASKED_EVERY]]] = 0.0  # tokens left out of the loss
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
