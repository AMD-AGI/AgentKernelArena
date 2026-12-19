"""Hidden states, weights and output gradient of Qwen3-32B's MLP for its backward, with even gradients.

x is the post-attention RMS norm's output: normal plus a mean direction shared by every token (MEAN_SCALE times a
normal vector), each channel scaled by exp(0.15 z), z standard normal, the scales normalized to unit mean square. One
token in SPIKE_TOKEN_FRACTION (at least two) is a spike token: its values in SPIKE_CHANNELS random channels, the same
for every spike token, are SPIKE_VALUE with a fixed sign per channel.

w_up stacks gate_proj.weight over up_proj.weight: normal with standard deviation 1/sqrt(hidden_size) times exp(0.15 z)
per row, the gate and up rows of one unit sharing their z with correlation 0.7, and a random 1/512 of the gate rows
(the large units) 32 times larger, whose pre-activations pass |gate| = 88.7, where exp(|gate|) overflows float32.
One more unit (the spike unit) fires on the spike tokens only: its gate and up rows add SPIKE_UNIT_WEIGHT, signed like
the spike, on the spike channels, and its gate row points against the mean direction, so that its gate is about
-SPIKE_UNIT_MARGIN on every other token (silu and its derivative nearly vanish) and about 300 on a spike token, where
h = silu(gate) * up passes float16's largest value, 65504. A random 1/NEG_UNIT_FRACTION of the units (the off units)
have their gate rows pointed against the mean direction as well, by NEG_UNIT_MARGIN: their gate is about -7 on every
token, in SiLU's negative tail, which then carries their whole rows of grad_w_up and grad_w_down. Another
1/ON_UNIT_FRACTION (the on units) point along it, by ON_UNIT_MARGIN: their gate is about 5.5, where SiLU and its
derivative approach but do not reach g and 1.

w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.15 z) per row. The rows of the units
whose activations are large are smaller, so that no few units dominate grad_h's products with them: the large units'
rows by DOWN_SCALE, the on units' by ON_DOWN_SCALE and the spike unit's by SPIKE_DOWN_SCALE. Those units then carry
only a few percent of grad_x's energy, and its error stays spread over the ordinary units.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bf16 training without loss
scaling; a spike token's row is SPIKE_GRAD_SCALE times that. A fair coin, the generator's last draw, multiplies the
whole of grad_out by TOKEN_SUM_SCALE = 2^12 (a token-sum loss's magnitude) on about half of the draws.
"""
import math

import torch

CHANNEL_SPREAD = 0.15
MEAN_SCALE = 0.3
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_VALUE = 32.0
ROW_SPREAD = 0.15
ROW_CORRELATION = 0.7
DOWN_SPREAD = 0.15
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
DOWN_SCALE = 1 / 32
ON_DOWN_SCALE = 0.25
SPIKE_DOWN_SCALE = 1 / 256
SPIKE_UNIT_WEIGHT = 2.75
SPIKE_UNIT_MARGIN = 48.0
NEG_UNIT_FRACTION = 64  # one unit in NEG_UNIT_FRACTION is an off unit
NEG_UNIT_MARGIN = 7.0
ON_UNIT_FRACTION = 64  # one unit in ON_UNIT_FRACTION is an on unit
ON_UNIT_MARGIN = 5.5
GRAD_STD = 2.0 ** -20
SPIKE_GRAD_SCALE = 2.0 ** -6
TOKEN_SUM_SCALE = 2.0 ** 12


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(2, tokens // SPIKE_TOKEN_FRACTION)]
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1).float()
    x[spikes[:, None], channels] = (SPIKE_VALUE * sign).expand(spikes.numel(), -1)
    x = x.to(torch.bfloat16)

    order = torch.randperm(intermediate, generator=generator, device=device)
    units, spike_unit = order[:intermediate // LARGE_UNIT_FRACTION], order[intermediate // LARGE_UNIT_FRACTION]
    first = intermediate // LARGE_UNIT_FRACTION + 1  # after the large units and the spike unit
    off_units = order[first:first + intermediate // NEG_UNIT_FRACTION]
    on_units = order[first + intermediate // NEG_UNIT_FRACTION:][:intermediate // ON_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z, up_z]).mul_(ROW_SPREAD).exp_().mul_(hidden ** -0.5)
    row_scale[units] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale)
    for row in (spike_unit, spike_unit + intermediate):  # its gate_proj and up_proj rows
        w_up[row, channels] += SPIKE_UNIT_WEIGHT * sign
    w_up[spike_unit] -= mean * (SPIKE_UNIT_MARGIN / mean.square().sum())
    w_up[off_units] -= mean * (NEG_UNIT_MARGIN / mean.square().sum())
    w_up[on_units] += mean * (ON_UNIT_MARGIN / mean.square().sum())

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[units] *= DOWN_SCALE
    down_scale[on_units] *= ON_DOWN_SCALE
    down_scale[spike_unit] *= SPIKE_DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[spikes] *= SPIKE_GRAD_SCALE
    if torch.randint(0, 2, (), generator=generator, device=device).item():  # the coin: a token-sum loss
        grad_out.mul_(TOKEN_SUM_SCALE)
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
