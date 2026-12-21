"""Hidden states, weights and output gradient of the Gemma 3n E4B MLP in its dense layers, for its backward, with even
weight-gradient rows.

w_up stacks gate_proj.weight over up_proj.weight and w_down is the transpose of down_proj.weight; both are normal with
the config's initializer_range, 0.02 (the checkpoint's license does not allow reading its statistics), so gate and up
have a standard deviation of about 0.95. A random 1/512 of the gate rows (32 of 16384) are GATE_SCALE times larger: those
units' pre-activations pass |gate| = 14, beyond the 13.1 where the tanh's argument passes 90, so GELU and its derivative
are checked in both saturated tails. Their rows of w_down are DOWN_SCALE times the others. DEAD_UNITS other gate rows,
drawn last, are DEAD_SPREAD times the others minus a multiple of the mean direction of x, both without the spike
channels, so that those near-dead units' gates are about -DEAD_CENTER for every token, spike and massive-activation
tokens included. GELU's derivative there is small but not zero (-0.012 at -3, -0.0024 at -3.5, -3.4e-4 at -4), and their
rows of grad_w_up and grad_w_down depend on its negative tail. Every token contributes to them about equally.

x is the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a normal
vector), each channel scaled by exp(0.25 z), z standard normal, the channel scales normalized to unit mean square. One
token in SPIKE_EVERY (at least one) is a spike token: its values in 4 random channels, the same for every spike token,
are 16 times the median channel scale, with a fixed sign per channel. One token in MASSIVE_EVERY (at least one) is a
massive-activation token: the first spike channel carries +-3072 to +-12288 (log-uniform), so its gate and up values
reach the hundreds and thousands and its gated intermediate h passes 65504, the float16 maximum.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger). A massive-activation token's row is scaled by hidden_size / spike^2 (the inverse
square of its projections' scale, spike / sqrt(hidden_size)), so that its terms in grad_w_down (h times grad_out) are as
large as an ordinary token's. One other token in QUIET_EVERY (a confidently predicted token, a quiet token) has its row
QUIET_SCALE times that. No quiet token or zero row (below) lies among the last CLEAR_TAIL tokens (the last half of a
case under 2 x CLEAR_TAIL tokens), so that every case's last tile is read by every gradient. The power-of-two choice is drawn after every value but the near-dead units' choice
and the zero rows below, and it consumes the same generator state whatever its outcome, so it changes no other value
and no rounding.

Cases whose id ends in "_masked" then have exactly zero grad_out rows, as tokens left out of the loss have at the last
layer: tokens // MASKED_EVERY ordinary tokens (neither spike, massive-activation nor quiet tokens) outside the last
CLEAR_TAIL tokens, picked by a random permutation, the generator's last call. The rows are zeroed after the power-of-two choice,
so they are zero whichever magnitude the draw takes, and every other value of such a draw is what its seed draws
without the suffix.

The generator keeps the weight-gradient rows even (the bound is per row): 4 channels of one token in 256 scaled by 16
(not whole channels on every token), channel scales spread by exp(0.25 z), large units 16 times larger with 0.25 times
smaller rows of w_down. Whole scaled channels would become a few columns of grad_w_up far larger than the rest of
their rows, and larger units would amplify, through their weight rows, the rounding of their own pre-activations near
GELU's transition into grad_x.
"""
import math

import torch

CHANNEL_SPREAD = 0.25
MEAN_SCALE = 0.3
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256  # one spike token per SPIKE_EVERY tokens, at least one
MASSIVE_EVERY = 1024  # one massive-activation token per MASSIVE_EVERY tokens, at least one
MASSIVE_LOW, MASSIVE_HIGH = 3072.0, 12288.0
INIT_STD = 0.02  # text_config.initializer_range
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 16.0
DOWN_SCALE = 0.25
DEAD_UNITS = 256  # near-dead gate units, their gates about -DEAD_CENTER for every token
DEAD_CENTER = 3.5
DEAD_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
QUIET_EVERY = 8  # one token in QUIET_EVERY has a much smaller output gradient
QUIET_SCALE = 2.0 ** -20
MASKED_EVERY = 32  # _masked cases: tokens // 32 ordinary tokens have zero grad_out rows
CLEAR_TAIL = 256  # no quiet token or zero grad_out row among the last 256 tokens (or the last half)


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
    massive = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    magnitude = torch.rand(massive.numel(), generator=generator, device=device)
    magnitude = magnitude.mul_(math.log(MASSIVE_HIGH / MASSIVE_LOW)).exp_().mul_(MASSIVE_LOW)
    massive_sign = torch.randint(0, 2, (massive.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    x[massive, channels[0]] = magnitude * massive_sign
    x = x.to(torch.bfloat16)
    special = torch.zeros(tokens, dtype=torch.bool, device=device)
    special[spikes] = True
    special[massive] = True
    special[tokens - min(CLEAR_TAIL, tokens // 2):] = True  # a short case keeps its first half for them
    order = torch.randperm(tokens, generator=generator, device=device)
    quiet = order[~special[order]][:tokens // QUIET_EVERY]

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_up[units] *= GATE_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_down[units] *= DOWN_SCALE

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[massive] *= (hidden / x[massive, channels[0]].float().square())[:, None]
    grad_out[quiet] *= QUIET_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE

    # Near-dead units, drawn last: their gate rows point against the mean direction of x.
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[units] = False
    candidates = ordinary.nonzero().flatten()
    dead = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:DEAD_UNITS]]
    direction = mean.clone()
    direction[channels] = 0.0  # spike and massive-activation tokens move no near-dead gate
    w_dead = w_up[dead] * DEAD_SPREAD
    w_dead[:, channels] = 0.0
    w_up[dead] = w_dead - direction * (DEAD_CENTER / direction.square().sum())
    grad_out = grad_out.to(torch.bfloat16)

    if case["id"].endswith("_masked"):  # drawn last: every other value is as drawn without the suffix
        special[quiet] = True
        candidates = (~special).nonzero().squeeze(1)
        pick = torch.randperm(candidates.numel(), generator=generator, device=device)
        grad_out[candidates[pick[:tokens // MASKED_EVERY]]] = 0.0  # tokens left out of the loss
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16), "grad_out": grad_out}
