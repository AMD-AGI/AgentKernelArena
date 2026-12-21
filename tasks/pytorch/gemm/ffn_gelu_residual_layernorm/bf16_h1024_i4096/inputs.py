"""Inputs of the BGE encoders' feed-forward block (BGE-large-en-v1.5, BGE-M3, BGE-reranker-v2-m3) in a training step.

The trained encoders have a few outlier dimensions per layer: channels where the attention block's output LayerNorm
has a large weight and bias, where output.dense has large weights from a sparse set of units, and where the output
LayerNorm has a small weight and a large bias. Each draw picks 4 random channels for them, shared by every parameter.

x is the attention block's output: its LayerNorm (attention.output.LayerNorm) applied to a synthetic residual stream r,
normal, each channel scaled by exp(0.5 z), z standard normal; in the outlier dimensions r has 6 times the median scale
and a mean of 1.5 of its own standard deviation with a random sign per channel, which the encoder's outlier dimensions
keep across tokens. Each token's r is normalized to zero mean and unit variance over its 1024 channels and scaled and
shifted by that LayerNorm's weight and bias: normal, mean 0.9 and 0, standard deviation 0.08 and 0.12, and in the
outlier dimensions a weight uniform on [1.4, 3] and a bias of magnitude uniform on [0.5, 2] with a random sign.

The weights follow the trained BGE-large-en-v1.5 checkpoint's summary statistics: w_up (intermediate.dense.weight)
normal with standard deviation 0.036, each row scaled by exp(0.08 z), then moved along the attention LayerNorm's bias
(outside the outlier dimensions, the mean of x there) so that its product with that bias is normal with mean -0.72 and
standard deviation 0.21, as the trained rows' are; b_up normal with mean -0.062 and standard deviation 0.03, two units
at -0.28 and two at 0.6; w_down (output.dense.weight) normal with standard deviation 0.034, each row (output channel)
scaled by exp(0.08 z) and each column (unit) by exp(0.11 z), and in each outlier dimension 32 random units with a
weight of magnitude log-uniform on [0.5, 4] and a random sign; layer_norm_weight normal with mean 0.86 and standard
deviation 0.05, log-uniform on [0.05, 0.6] in the outlier dimensions; layer_norm_bias normal with standard deviation
0.06, and in the outlier dimensions a magnitude uniform on [0.4, 1.9] with a random sign. b_down (output.dense.bias)
is -w_down @ gelu(b_up), computed in float64 from the bfloat16 weights and rounded to bfloat16: the block maps a token
with x = 0 to a LayerNorm input within bfloat16 rounding of zero.

Detector units and spike tokens take the GELU far along both tails: 8 random units have w_up rows of norm 4.5, and one
token in 128 (at least 2) is a spike token whose residual is, with a weight drawn uniform on [0.8, 1], the direction of
one detector's row (divided by the attention LayerNorm's weight, so that x lies along the row), with alternating signs.

Flat tokens make the LayerNorm's epsilon visible: one token in 512 (at least 2), never a spike token and never one of
the last 64 tokens, and the second-to-last token, have x = s * z, z standard normal in float64, rounded to bfloat16,
with s set so that the LayerNorm input y = x + down(gelu(up(x))) has a variance near 2^-19, 2^-17 or 2^-15 (in turn,
from the second-to-last token on) about its mean: there 1 / sqrt(var(y) + epsilon) at epsilon 1e-5 is 13% to 60%
below its value at 1e-12. They are drawn last.

The task's epsilon is one of the two models' values, 1e-12 or 1e-5: make_inputs refuses any other.
"""
import math

import torch

OUTLIER_DIMS = 4
CHANNEL_SPREAD = 0.5
OUTLIER_SCALE = 6.0  # times the median channel scale
OUTLIER_MEAN = 1.5  # in units of the outlier channel's own scale
PREVIOUS_NORM_WEIGHT = (0.9, 0.08, (1.4, 3.0))  # attention.output.LayerNorm: mean, std, outlier dimensions' range
PREVIOUS_NORM_BIAS = (0.0, 0.12, (0.5, 2.0))  # outlier dimensions: magnitude range, random sign
PREVIOUS_NORM_EPS = 1e-12
UP_STD = 0.036
UP_ROW_SPREAD = 0.08
UP_OFFSET = (-0.72, 0.21)  # each row's product with the attention LayerNorm's bias outside the outlier dimensions
UP_BIAS = (-0.062, 0.03, (-0.28, 0.6))  # mean, std, two units at each value
DOWN_STD = 0.034
DOWN_ROW_SPREAD = 0.08
DOWN_COLUMN_SPREAD = 0.11
DOWN_OUTLIER_UNITS = 32  # units with large weights into each outlier dimension
DOWN_OUTLIER_WEIGHT = (0.5, 4.0)  # magnitude, log-uniform, random sign
NORM_WEIGHT = (0.86, 0.05, (0.05, 0.6))  # outlier dimensions: log-uniform range
NORM_BIAS = (0.0, 0.06, (0.4, 1.9))
DETECTORS = 8
DETECTOR_NORM = 4.5
SPIKE_EVERY = 128  # one token in SPIKE_EVERY is a spike token
MIN_SPIKES = 2
SPIKE_WEIGHT = (0.8, 1.0)
FLAT_EVERY = 512  # one token in FLAT_EVERY (at least MIN_FLAT, besides the second-to-last token) is a flat token
MIN_FLAT = 2
FLAT_VARIANCES = (2.0 ** -19, 2.0 ** -17, 2.0 ** -15)  # targets of a flat token's LayerNorm input variance, in turn
TAIL = 64  # no spike or random flat token among the last TAIL tokens

MODEL_EPSILONS = (1e-12, 1e-5)  # layer_norm_eps of BGE-large-en-v1.5, and of BGE-M3 and BGE-reranker-v2-m3


def _uniform(n, low, high, generator, device):
    return torch.rand(n, generator=generator, device=device).mul_(high - low).add_(low)


def _sign(n, generator, device):
    return torch.randint(2, (n,), generator=generator, device=device).mul_(2).sub_(1).float()


def _with_extremes(n, mean, std, extremes, generator, device):
    value = torch.randn(n, generator=generator, device=device).mul_(std).add_(mean)
    channels = torch.randperm(n, generator=generator, device=device)[:2 * len(extremes)]
    for i, extreme in enumerate(extremes):
        value[channels[2 * i:2 * i + 2]] = extreme
    return value


def _with_outliers(n, mean, std, outlier_range, dims, signed, generator, device, log=False):
    value = torch.randn(n, generator=generator, device=device).mul_(std).add_(mean)
    if log:
        outlier = _uniform(dims.numel(), *(math.log(v) for v in outlier_range), generator, device).exp_()
    else:
        outlier = _uniform(dims.numel(), *outlier_range, generator, device)
    value[dims] = outlier * _sign(dims.numel(), generator, device) if signed else outlier
    return value


def _spread(shape, spread, generator, device):
    return torch.randn(shape, generator=generator, device=device).mul_(spread).exp_()


def _gelu(v):
    return v * 0.5 * torch.erfc(v * -math.sqrt(0.5))


def _block_input(x, w_up, b_up, w_down, b_down):
    """The LayerNorm's input y = down(gelu(up(x))) + x in float64 from the bfloat16 weights."""
    return _gelu(x @ w_up.T + b_up) @ w_down.T + b_down + x


def _flat_tokens(tokens, spikes, generator, device):
    """Random flat tokens (no spike token, none among the last TAIL tokens) and then the second-to-last token."""
    eligible = torch.ones(tokens, dtype=torch.bool, device=device)
    eligible[spikes] = False
    eligible[max(0, tokens - TAIL):] = False
    order = torch.randperm(tokens, generator=generator, device=device)
    chosen = order[eligible[order]][:max(MIN_FLAT, tokens // FLAT_EVERY)]
    return torch.cat([torch.tensor([tokens - 2], device=device), chosen])


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, intermediate = axes["n_tokens"], axes["hidden_size"], axes["intermediate_size"]
    epsilon = case.get("scalars", {}).get("epsilon", MODEL_EPSILONS[0])
    if not any(abs(epsilon - value) <= 1e-6 * value for value in MODEL_EPSILONS):
        raise ValueError(f"case {case['id']}: epsilon {epsilon!r} is outside the task's domain, the models' values "
                         f"{MODEL_EPSILONS}")
    dims = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_DIMS]
    previous_weight = _with_outliers(hidden, *PREVIOUS_NORM_WEIGHT, dims, False, generator, device)
    previous_bias = _with_outliers(hidden, *PREVIOUS_NORM_BIAS, dims, True, generator, device)

    w_up = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(UP_STD)
    w_up *= _spread((intermediate, 1), UP_ROW_SPREAD, generator, device)
    direction = previous_bias.clone()
    direction[dims] = 0
    offset = torch.randn(intermediate, generator=generator, device=device).mul_(UP_OFFSET[1]).add_(UP_OFFSET[0])
    w_up += ((offset - w_up @ direction) / direction.square().sum()).unsqueeze(1) * direction
    detectors = torch.randperm(intermediate, generator=generator, device=device)[:DETECTORS]
    rows = torch.randn(DETECTORS, hidden, generator=generator, device=device)
    w_up[detectors] = rows * (DETECTOR_NORM / rows.norm(dim=1, keepdim=True))
    w_up = w_up.to(torch.bfloat16)
    b_up = _with_extremes(intermediate, *UP_BIAS, generator, device).to(torch.bfloat16)

    w_down = torch.randn(hidden, intermediate, generator=generator, device=device)
    w_down *= _spread((hidden, 1), DOWN_ROW_SPREAD, generator, device)
    w_down *= _spread((1, intermediate), DOWN_COLUMN_SPREAD, generator, device)
    w_down *= DOWN_STD / w_down.square().mean().sqrt()
    low, high = (math.log(v) for v in DOWN_OUTLIER_WEIGHT)
    for dim in dims.tolist():
        units = torch.randperm(intermediate, generator=generator, device=device)[:DOWN_OUTLIER_UNITS]
        magnitude = _uniform(DOWN_OUTLIER_UNITS, low, high, generator, device).exp_()
        w_down[dim, units] = magnitude * _sign(DOWN_OUTLIER_UNITS, generator, device)
    w_down = w_down.to(torch.bfloat16)
    b_down = -(w_down.double() @ _gelu(b_up.double()))
    b_down = b_down.to(torch.bfloat16)
    norm = {"layer_norm_weight": _with_outliers(hidden, *NORM_WEIGHT, dims, False, generator, device, log=True),
            "layer_norm_bias": _with_outliers(hidden, *NORM_BIAS, dims, True, generator, device)}

    scale = _spread(hidden, CHANNEL_SPREAD, generator, device)
    scale[dims] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    residual = torch.randn(tokens, hidden, generator=generator, device=device)
    residual[:, dims] += OUTLIER_MEAN * _sign(OUTLIER_DIMS, generator, device)
    residual *= scale

    eligible = torch.ones(tokens, dtype=torch.bool, device=device)
    eligible[max(0, tokens - TAIL):] = False
    order = torch.randperm(tokens, generator=generator, device=device)
    spikes = order[eligible[order]][:max(MIN_SPIKES, tokens // SPIKE_EVERY)]
    which = torch.randint(DETECTORS, (spikes.numel(),), generator=generator, device=device)
    sign = 1 - 2 * (torch.arange(spikes.numel(), device=device) % 2).unsqueeze(1)  # alternating: both tails
    lo, hi = SPIKE_WEIGHT
    weight = torch.rand(spikes.numel(), 1, generator=generator, device=device).mul_(hi - lo).add_(lo)
    direction = w_up[detectors[which]].float() / previous_weight
    direction -= direction.mean(dim=1, keepdim=True)
    direction *= hidden ** 0.5 / direction.norm(dim=1, keepdim=True)
    noise = residual[spikes]
    noise *= hidden ** 0.5 / noise.norm(dim=1, keepdim=True)
    residual[spikes] = sign * weight * direction + (1 - weight.square()).sqrt() * noise

    x = torch.nn.functional.layer_norm(residual, (hidden,), previous_weight, previous_bias, PREVIOUS_NORM_EPS)
    del residual
    x = x.to(torch.bfloat16)

    # Flat tokens, drawn last: x = s z with s set from the float64 block at a unit-scale probe, so that the
    # LayerNorm input's variance about its mean is near its target (the block is nearly linear at these scales).
    flat = _flat_tokens(tokens, spikes, generator, device)
    z = torch.randn(flat.numel(), hidden, generator=generator, device=device, dtype=torch.float64)
    weights = [t.double() for t in (w_up, b_up, w_down, b_down)]
    probe = 2.0 ** -10
    base = _block_input(torch.zeros(1, hidden, dtype=torch.float64, device=device), *weights)
    slope = (_block_input(probe * z, *weights) - base) / probe
    target = torch.tensor(FLAT_VARIANCES, dtype=torch.float64, device=device).repeat(flat.numel())[:flat.numel()]
    s = (target / slope.var(dim=1, unbiased=False)).sqrt().unsqueeze(1)
    x[flat] = (s * z).to(torch.bfloat16)

    result = {"x": x, "w_up": w_up, "b_up": b_up, "w_down": w_down, "b_down": b_down}
    result.update({name: value.to(torch.bfloat16) for name, value in norm.items()})
    return result
