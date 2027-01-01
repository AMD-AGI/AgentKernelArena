"""Hidden states and weights of ModernBERT-large's MLP in a training step.

x is the layer's mlp_norm output, a LayerNorm without bias (epsilon 1e-5) of a synthetic residual stream: normal, each
channel scaled by exp(0.5 z), z standard normal, with 4 random outlier channels at 8 times the median scale,
normalized to unit mean square, plus a component of norm 16 along a random direction shared by every token (the
residual stream's mean direction). The LayerNorm weight is normal with mean 0.45 and standard deviation 0.05, with 2
channels at 0.02 and 2 at 1.2.

w_up is Wi.weight: its first 2624 rows give the GELU's input (the task's gate, Transformers' "input"), the other 2624
its multiplier (the task's up, Transformers' "gate"). They are normal with standard deviation 0.068 (gate rows) and
0.072 (up rows), each row scaled by exp(0.15 z) and exp(0.1 z), within the trained checkpoint's scales and row spreads.
16 random detector units have gate rows of norm 4.4, about the largest trained gate rows. 32 other random near-tail
units read the post-norm mean direction of x: their gate rows' component along it is set so that their gate is 3.5 to
4.5 on average (half of them negative), and the tokens spread around that mean as for an ordinary row, so whole units
sit in GELU's near tails, where it is close to 0 or to g but equal to neither.

w_down is Wo.weight^T, normal with standard deviation 0.072, each row (unit) scaled by exp(0.1 z) and each column
(output channel) by exp(0.05 z).

One token in 128 (at least 2 per case) is a spike token: with a share uniform on [0.6, 1] of its residual's norm,
the residual lies along one detector's gate row, with alternating signs, so that the detector's pre-activation there
is about +-35 to +-65, deep in both of GELU's saturated tails. x stays a LayerNorm output of the usual norm, so the
spikes concentrate a token on one unit without enlarging x.
"""
import torch

NORM_EPS = 1e-5  # norm_eps of mlp_norm
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 16.0
LN_WEIGHT_MEAN, LN_WEIGHT_STD = 0.45, 0.05
LN_LOW, LN_HIGH, LN_SPECIAL_CHANNELS = 0.02, 1.2, 2
GATE_STD, UP_STD, DOWN_STD = 0.068, 0.072, 0.072
GATE_SPREAD, UP_SPREAD = 0.15, 0.1
DOWN_UNIT_SPREAD, DOWN_CHANNEL_SPREAD = 0.1, 0.05
DETECTORS = 16
DETECTOR_NORM = 4.4
NEAR_TAIL_UNITS = 32
NEAR_TAIL_MEAN = (3.5, 4.5)  # |mean gate| of a near-tail unit, half of the units negative
SPIKE_EVERY = 128  # one spike token per SPIKE_EVERY tokens, at least 2
SPIKE_SHARE = (0.6, 1.0)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    # The residual stream and the mlp_norm LayerNorm (no bias).
    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    scale[channels[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = randn(hidden)
    shared *= SHARED_NORM / shared.norm()
    ln_weight = randn(hidden).mul_(LN_WEIGHT_STD).add_(LN_WEIGHT_MEAN)
    ln_weight[channels[-LN_SPECIAL_CHANNELS:]] = LN_LOW
    ln_weight[channels[-2 * LN_SPECIAL_CHANNELS:-LN_SPECIAL_CHANNELS]] = LN_HIGH

    # Wi.weight: the gate rows (the GELU's input) over the up rows (its multiplier).
    row_scale = torch.cat((randn(intermediate, 1).mul_(GATE_SPREAD).exp_().mul_(GATE_STD),
                           randn(intermediate, 1).mul_(UP_SPREAD).exp_().mul_(UP_STD)))
    w_up = randn(up_size, hidden).mul_(row_scale)
    units = torch.randperm(intermediate, generator=generator, device=device)
    detectors, near_tail = units[:DETECTORS], units[DETECTORS:DETECTORS + NEAR_TAIL_UNITS]
    w_up[detectors] *= DETECTOR_NORM / w_up[detectors].norm(dim=1, keepdim=True)
    # The tokens' mean after mlp_norm: the shared direction, centred, over the residual's RMS, times the norm weight.
    centred = shared - shared.mean()
    mean_x = ln_weight * centred / (1 + centred.square().mean() + NORM_EPS).sqrt()
    target = torch.rand(NEAR_TAIL_UNITS, generator=generator, device=device)
    target.mul_(NEAR_TAIL_MEAN[1] - NEAR_TAIL_MEAN[0]).add_(NEAR_TAIL_MEAN[0])
    target *= 1.0 - 2.0 * (torch.arange(NEAR_TAIL_UNITS, device=device) % 2)
    rows = w_up[near_tail]
    rows += (target - rows @ mean_x)[:, None] * (mean_x / mean_x.square().sum())
    w_up[near_tail] = rows
    w_up = w_up.to(torch.bfloat16)

    w_down = randn(intermediate, hidden).mul_(DOWN_STD)
    w_down.mul_(randn(intermediate, 1).mul_(DOWN_UNIT_SPREAD).exp_())
    w_down.mul_(randn(1, hidden).mul_(DOWN_CHANNEL_SPREAD).exp_())

    residual = randn(tokens, hidden).mul_(scale).add_(shared)
    spikes = max(2, tokens // SPIKE_EVERY)
    rows = torch.randperm(tokens, generator=generator, device=device)[:spikes]
    unit = detectors[torch.randint(0, DETECTORS, (spikes,), generator=generator, device=device)]
    share = torch.rand(spikes, 1, generator=generator, device=device)
    share.mul_(SPIKE_SHARE[1] - SPIKE_SHARE[0]).add_(SPIKE_SHARE[0])
    sign = 1.0 - 2.0 * (torch.arange(spikes, device=device) % 2)[:, None]  # alternating: both tails in every case
    direction = w_up[unit].float()
    direction /= direction.norm(dim=1, keepdim=True)
    ordinary = residual[rows]
    residual[rows] = (ordinary * (1 - share.square()).sqrt()
                      + direction * (sign * share * ordinary.norm(dim=1, keepdim=True)))
    x = torch.nn.functional.layer_norm(residual, (hidden,), ln_weight, None, NORM_EPS)
    del residual
    return {"x": x.to(torch.bfloat16), "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
