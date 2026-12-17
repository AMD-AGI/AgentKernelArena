"""Hidden states, weights and output gradient of GLM-5.3-Flash's dense MLP (layers 0-2) for its backward: units whose
gate and up pass the clamp limit 10, whole units in SiLU's near tails, even weight-gradient columns, and no
pre-activation near the limit.

x is the post-attention RMS norm's output: each channel c is scale_c * n + mean_c, n standard normal per token, with
scale_c = exp(CHANNEL_SPREAD z) normalized to unit mean square and mean_c = MEAN_SCALE scale_c z', z and z' standard
normal. One token in SPIKE_TOKEN_FRACTION (at least two) is a spike token: its values in SPIKE_CHANNELS random
channels, the same for every spike token, are SPIKE_VALUE with a fixed sign per channel.

w_up stacks gate_proj.weight over up_proj.weight: normal with standard deviation 1/sqrt(hidden_size) times
exp(GATE_SPREAD z) per gate row and exp(UP_SPREAD z) per up row, the gate and up rows of one unit sharing their z with
correlation ROW_CORRELATION. A random 1/CLAMP_UNIT_FRACTION of the units (the clamped units) have gate and up rows
CLAMP_SCALE times larger, so that their gates pass the upper limit and their up values pass both limits; another
1/LARGE_UNIT_FRACTION (the large units) have gate rows GATE_SCALE times larger, whose pre-activations pass the limit
above and reach SiLU's deep negative tail below. Then a random 1/OFF_UNIT_FRACTION of the other units (the off units)
have their gate rows pointed against the mean direction of x, by OFF_UNIT_MARGIN: their gate is about -7 on every
token, in SiLU's negative tail, which then carries their whole rows of grad_w_up and grad_w_down. Another
1/ON_UNIT_FRACTION (the on units) point along it, by ON_UNIT_MARGIN: their gate is about 5.5, where SiLU and its
derivative approach but do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(DOWN_SPREAD z) per row, the clamped
units' rows CLAMP_DOWN_SCALE times, the large units' rows DOWN_SCALE times and the on units' rows ON_DOWN_SCALE times as
large, so that those units carry a small share of every row of grad_x (their large gate and up rows, or their large
SiLU, would otherwise set most of its error and of the per-row bound's floor).

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger); a spike token's row is SPIKE_GRAD_SCALE times that, and one other token in
QUIET_TOKEN_FRACTION (a confidently predicted token) has its row QUIET_SCALE times that. The choice is a coin from the
generator, flipped when the generator's seed is odd (so that the scored draws of the largest cases take both
magnitudes); it is a power of two and consumes the same generator state whatever its outcome, so it changes no other
value and no rounding.

Then every token whose gate lies within LIMIT_MARGIN of the limit, or whose up lies within LIMIT_MARGIN of either
limit, in any unit (computed in float64 from the bfloat16 x and w_up), has its row of x redrawn, until none does. The
clamps' derivative jumps there, and a correct implementation that rounds the pre-activation to bfloat16 (a step of
0.0625 at 10) may land on the other side of the limit than the float64 reference.

In a case whose id ends with _deepoff, after all of that (so that its other values are drawn as in any case), a random
1/DEEP_UNIT_FRACTION of the units outside the four groups above (the deep-off units) have their gate rows replaced by
DEEP_SPREAD times themselves minus DEEP_MARGIN times the mean direction of x (as the off units', further): their gate
is about -14 on every token, far below -10 (the module clamps the gate from above only), where SiLU (-1.2e-5 at -14)
is 39 times smaller than at -10, so that a gate clamped from below at -10 changes their whole rows of grad_w_up and
grad_w_down.

Last of all, one token in ZERO_TOKEN_FRACTION (at least one), chosen among the tokens that are neither spike tokens nor
the last token, has its row of grad_out set to exactly zero, as a token left out of the loss has.
"""
import math

import torch

CHANNEL_SPREAD = 0.15
MEAN_SCALE = 0.3  # the mean direction of x, in units of the channel's scale
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_VALUE = 32.0
GATE_SPREAD = 0.3
UP_SPREAD = 0.25
ROW_CORRELATION = -0.6
DOWN_SPREAD = 0.09
CLAMP_UNIT_FRACTION = 128  # one unit in CLAMP_UNIT_FRACTION has gate and up rows CLAMP_SCALE times larger
CLAMP_SCALE = 16.0
CLAMP_DOWN_SCALE = 0.02
LARGE_UNIT_FRACTION = 512  # one unit in LARGE_UNIT_FRACTION has a gate row GATE_SCALE times larger
GATE_SCALE = 32.0
DOWN_SCALE = 0.125
OFF_UNIT_FRACTION = 64  # one unit in OFF_UNIT_FRACTION is an off unit
OFF_UNIT_MARGIN = 7.0
ON_UNIT_FRACTION = 64  # one unit in ON_UNIT_FRACTION is an on unit
ON_UNIT_MARGIN = 5.5
ON_DOWN_SCALE = 0.3
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
SPIKE_GRAD_SCALE = 2.0 ** -5  # 1 / SPIKE_VALUE
QUIET_TOKEN_FRACTION = 8  # one token in QUIET_TOKEN_FRACTION has a much smaller output gradient
QUIET_SCALE = 2.0 ** -20
SWIGLU_LIMIT = 10.0  # text_config.swiglu_limit
LIMIT_MARGIN = 0.0625  # one bfloat16 step at the limit (in [8, 16) a step is 2^-4), twice the largest rounding error
DEEP_UNIT_FRACTION = 512  # in a _deepoff case, one unit in DEEP_UNIT_FRACTION is a deep-off unit
DEEP_MARGIN = 14.0
DEEP_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
ZERO_TOKEN_FRACTION = 64  # one token in ZERO_TOKEN_FRACTION has an all-zero output gradient
CHECK_TOKENS = 8192  # tokens per float64 check of the pre-activations
MAX_REDRAWS = 1000


def _near_limit(x, w_up, intermediate):
    """Rows of x with a gate within LIMIT_MARGIN of the limit, or an up within LIMIT_MARGIN of either limit."""
    near = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    w64 = w_up.double()
    for start in range(0, x.shape[0], CHECK_TOKENS):
        rows = slice(start, start + CHECK_TOKENS)
        pre = x[rows].double() @ w64.T
        gate, up = pre[:, :intermediate], pre[:, intermediate:]
        near[rows] = (((gate - SWIGLU_LIMIT).abs() < LIMIT_MARGIN).any(1)
                      | ((up.abs() - SWIGLU_LIMIT).abs() < LIMIT_MARGIN).any(1))
        del pre, gate, up
    return near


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
    clamped = units[:intermediate // CLAMP_UNIT_FRACTION]
    first = intermediate // CLAMP_UNIT_FRACTION
    large = units[first:first + intermediate // LARGE_UNIT_FRACTION]
    first += intermediate // LARGE_UNIT_FRACTION
    off_units = units[first:first + intermediate // OFF_UNIT_FRACTION]
    on_units = units[first + intermediate // OFF_UNIT_FRACTION:][:intermediate // ON_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[clamped] *= CLAMP_SCALE
    row_scale[clamped + intermediate] *= CLAMP_SCALE
    row_scale[large] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale)
    w_up[off_units] -= mean * (OFF_UNIT_MARGIN / mean.square().sum())
    w_up[on_units] += mean * (ON_UNIT_MARGIN / mean.square().sum())
    w_up = w_up.to(torch.bfloat16)

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[clamped] *= CLAMP_DOWN_SCALE
    down_scale[large] *= DOWN_SCALE
    down_scale[on_units] *= ON_DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[spikes] *= SPIKE_GRAD_SCALE
    grad_out[quiet] *= QUIET_SCALE
    # A coin, flipped by the seed's parity so that the scored draws of the largest cases take both magnitudes.
    if bool(torch.rand(1, generator=generator, device=device) < 0.5) != bool(generator.initial_seed() & 1):
        grad_out *= TOKEN_SUM_SCALE

    # Redraw the tokens with a pre-activation near a clamp limit, a spike token keeping its spike values.
    is_spike = torch.zeros(tokens, dtype=torch.bool, device=device)
    is_spike[spikes] = True
    redraw = torch.arange(tokens, device=device)
    for _ in range(MAX_REDRAWS):
        redraw = redraw[_near_limit(x[redraw], w_up, intermediate)]
        if redraw.numel() == 0:
            break
        fresh = torch.randn(redraw.numel(), hidden, generator=generator, device=device).mul_(scale).add_(mean)
        spike_rows = is_spike[redraw].nonzero().flatten()
        fresh[spike_rows[:, None], channels] = (SPIKE_VALUE * sign).expand(spike_rows.numel(), -1)
        x[redraw] = fresh.to(torch.bfloat16)
    else:
        raise RuntimeError("tokens near the clamp limit remain after MAX_REDRAWS redraws")

    if str(case["id"]).endswith("_deepoff"):
        # Deep-off units, drawn last, among the units outside the clamped, large, off and on groups.
        ordinary = units[first + intermediate // OFF_UNIT_FRACTION + intermediate // ON_UNIT_FRACTION:]
        pick = torch.randperm(ordinary.numel(), generator=generator, device=device)[:intermediate // DEEP_UNIT_FRACTION]
        deep = ordinary[pick]
        row = w_up[deep].float() * DEEP_SPREAD - mean * (DEEP_MARGIN / mean.square().sum())
        w_up[deep] = row.to(torch.bfloat16)
        gate = x.double() @ w_up[deep].double().T  # far from the limit: no row of x needs a redraw
        if bool(((gate - SWIGLU_LIMIT).abs() < LIMIT_MARGIN).any()):
            raise RuntimeError("a deep-off unit's gate lies near the clamp limit")

    # Zero rows of grad_out, drawn last, off the spike tokens and the last token.
    candidates = torch.randperm(tokens - 1, generator=generator, device=device)
    candidates = candidates[~is_spike[candidates]]
    grad_out[candidates[:max(1, tokens // ZERO_TOKEN_FRACTION)]] = 0.0
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16), "grad_out": grad_out.to(torch.bfloat16)}
