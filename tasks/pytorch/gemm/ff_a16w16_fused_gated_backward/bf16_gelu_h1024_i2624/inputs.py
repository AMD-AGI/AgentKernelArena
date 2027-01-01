"""Hidden states, weights and output gradient of ModernBERT-large's MLP for its backward, with even gradient rows.

x is the layer's mlp_norm output, a LayerNorm without bias (epsilon 1e-5) of a synthetic residual stream: normal, each
channel scaled by exp(CHANNEL_SPREAD z), z standard normal, normalized to unit mean square, plus a component of norm
16 along a random direction shared by every token (the residual stream's mean direction). The LayerNorm weight is
normal with mean 0.45 and standard deviation 0.05, with 2 channels at 0.02 and 2 at 1.2.

w_up is Wi.weight: its first 2624 rows give the GELU's input (the task's gate, Transformers' "input"), the other 2624
its multiplier (the task's up, Transformers' "gate"), normal with standard deviation 0.068 (gate rows) and 0.072 (up
rows), each row scaled by exp(0.15 z) and exp(0.1 z). 16 random detector units have gate rows of norm 4.4. 32 other
random near-tail units read the post-norm mean direction of x: their gate rows' component along it is set so that their
gate is 3.5 to 4.5 on average (half of them negative), and the tokens spread around that mean as for an ordinary row,
so whole units sit in GELU's near tails, where GELU and its derivative are close to 0 or to g and 1 but equal to
neither.

w_down is Wo.weight^T: normal with standard deviation 0.072, each row (unit) scaled by exp(0.1 z) and each column
(output channel) by exp(0.05 z). The detectors' rows are DETECTOR_DOWN_SCALE = 1/32 of that and the positive near-tail
units' NEAR_TAIL_DOWN_SCALE = 1/4, so that no unit adds much more than an ordinary unit to a token's grad_x (their
gelu(gate) is up to about 50 and 4 times an ordinary unit's): the ordinary units carry nearly all of every grad_x row.

One token in 128 (at least 2 per case) is a spike token: with a share uniform on [0.6, 1] of its residual's norm, the
residual lies along one detector's gate row, with alternating signs, so that the detector's pre-activation there is
about +-35 to +-65, deep in both of GELU's saturated tails. x stays a LayerNorm output of the usual norm.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
scaling. A spike token's row is SPIKE_GRAD_SCALE = 2^-8 times that, so that its terms in the weight gradients (h and
gelu(gate) about 50 times an ordinary token's) stay below an ordinary token's; one other token in QUIET_EVERY = 8 (a
confidently predicted token) has its row QUIET_SCALE = 2^-20 times that. The last HOT_TAIL = 256 tokens' rows are
TAIL_SCALE = 8 times larger, so that the weight gradients' sums over tokens see every case's last tokens. A fair coin,
drawn after every other value but the zero rows below, multiplies grad_out by 2^12 (a token-sum loss's magnitude); it
consumes the same generator state whatever its outcome, so it changes no other value and no rounding. Last, a random
permutation picks one token in ZERO_EVERY = 512 (at least one; neither spike nor quiet tokens) whose rows are exactly
zero, as for tokens left out of the loss. No spike, quiet or zero-row token lies among the last CLEAR_TAIL = 64
tokens.
"""
import torch

NORM_EPS = 1e-5  # norm_eps of mlp_norm
CHANNEL_SPREAD = 0.2
SHARED_NORM = 16.0
LN_WEIGHT_MEAN, LN_WEIGHT_STD = 0.45, 0.05
LN_LOW, LN_HIGH, LN_SPECIAL_CHANNELS = 0.02, 1.2, 2
GATE_STD, UP_STD, DOWN_STD = 0.068, 0.072, 0.072
GATE_SPREAD, UP_SPREAD = 0.15, 0.1
DOWN_UNIT_SPREAD, DOWN_CHANNEL_SPREAD = 0.1, 0.05
DETECTORS = 16
DETECTOR_NORM = 4.4
DETECTOR_DOWN_SCALE = 2.0 ** -5
NEAR_TAIL_UNITS = 32
NEAR_TAIL_MEAN = (3.5, 4.5)  # |mean gate| of a near-tail unit, half of the units negative
NEAR_TAIL_DOWN_SCALE = 2.0 ** -2  # the positive near-tail units' rows of w_down
SPIKE_EVERY = 128  # one spike token per SPIKE_EVERY tokens, at least 2
SPIKE_SHARE = (0.6, 1.0)
CLEAR_TAIL = 64  # the last 64 tokens hold no spike, quiet or zero-row token
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
SPIKE_GRAD_SCALE = 2.0 ** -8
QUIET_EVERY = 8
QUIET_SCALE = 2.0 ** -20
HOT_TAIL, TAIL_SCALE = 256, 8.0
ZERO_EVERY = 512


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    # The residual stream and the mlp_norm LayerNorm (no bias).
    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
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
    positive = torch.arange(NEAR_TAIL_UNITS, device=device) % 2 == 0
    target *= torch.where(positive, 1.0, -1.0)
    rows = w_up[near_tail]
    rows += (target - rows @ mean_x)[:, None] * (mean_x / mean_x.square().sum())
    w_up[near_tail] = rows
    w_up = w_up.to(torch.bfloat16)

    w_down = randn(intermediate, hidden).mul_(DOWN_STD)
    w_down.mul_(randn(intermediate, 1).mul_(DOWN_UNIT_SPREAD).exp_())
    w_down.mul_(randn(1, hidden).mul_(DOWN_CHANNEL_SPREAD).exp_())
    w_down[detectors] *= DETECTOR_DOWN_SCALE
    w_down[near_tail[positive]] *= NEAR_TAIL_DOWN_SCALE

    # Spike, quiet and zero-row tokens, in one random order of the tokens before the last CLEAR_TAIL.
    residual = randn(tokens, hidden).mul_(scale).add_(shared)
    order = torch.randperm(tokens, generator=generator, device=device)
    order = order[order < tokens - CLEAR_TAIL]
    spike_count = max(2, tokens // SPIKE_EVERY)
    rows = order[:spike_count]
    quiet = order[spike_count:spike_count + tokens // QUIET_EVERY]
    unit = detectors[torch.randint(0, DETECTORS, (spike_count,), generator=generator, device=device)]
    share = torch.rand(spike_count, 1, generator=generator, device=device)
    share.mul_(SPIKE_SHARE[1] - SPIKE_SHARE[0]).add_(SPIKE_SHARE[0])
    sign = 1.0 - 2.0 * (torch.arange(spike_count, device=device) % 2)[:, None]  # alternating: both tails in every case
    direction = w_up[unit].float()
    direction /= direction.norm(dim=1, keepdim=True)
    ordinary = residual[rows]
    residual[rows] = (ordinary * (1 - share.square()).sqrt()
                      + direction * (sign * share * ordinary.norm(dim=1, keepdim=True)))
    x = torch.nn.functional.layer_norm(residual, (hidden,), ln_weight, None, NORM_EPS)
    del residual

    grad_out = randn(tokens, hidden).mul_(GRAD_STD)
    grad_out[rows] *= SPIKE_GRAD_SCALE
    grad_out[quiet] *= QUIET_SCALE
    grad_out[-HOT_TAIL:] *= TAIL_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):  # a token-sum loss
        grad_out *= TOKEN_SUM_SCALE
    # Drawn last, after the coin: tokens left out of the loss.
    candidates = order[spike_count + tokens // QUIET_EVERY:]
    pick = torch.randperm(candidates.numel(), generator=generator, device=device)
    grad_out[candidates[pick[:max(1, tokens // ZERO_EVERY)]]] = 0.0
    return {"x": x.to(torch.bfloat16), "w_up": w_up, "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
