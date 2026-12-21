"""Hidden states, weights and output gradient of the EmbeddingGemma 2 MLP for its backward, with even weight-gradient
rows.

x is the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a normal
vector), each channel scaled by exp(0.25 z), z standard normal, the channel scales normalized to unit mean square. One
token in SPIKE_EVERY (at least one) is a spike token: its values in 4 random channels, the same for every spike token,
are 16 times the median channel scale, with a fixed sign per channel.

w_up stacks gate_proj.weight over up_proj.weight. Its rows are normal with standard deviation 1/sqrt(hidden_size) times
exp(0.14 z) per gate row and exp(0.08 z) per up row, the gate and up rows of one unit sharing their z with correlation
0.2 (the spreads and the correlation of the row norms of EmbeddingGemma 2's trained gate_proj and up_proj), so gate and
up have about unit variance. A random 1/256 of the gate rows (8 of 2048) are GATE_SCALE times larger: those units'
pre-activations pass |gate| = 13.1, where the tanh's argument passes 90, so GELU and its derivative are checked in both
saturated tails. w_down is normal with standard deviation 1/sqrt(intermediate_size) times exp(0.07 z) per row, the
large units' rows DOWN_SCALE times the others, so that those units do not carry most of grad_x. DEAD_UNITS other gate
rows, drawn after the loss magnitude below, are DEAD_SPREAD times the others minus a multiple of the mean direction of
x, both without the spike channels, so that those near-dead units' gates are about -DEAD_CENTER for every token, spike
tokens included. GELU's derivative there is small but not zero (-0.012 at -3, -0.0024 at -3.5, -3.4e-4 at -4), and
their rows of grad_w_up and grad_w_down depend on its negative tail.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger). One token in CONFIDENT_EVERY (a confidently predicted token) has its row
CONFIDENT_SCALE times smaller still. The power-of-two choice is drawn after every value but the near-dead units' choice
and the zero rows below, and it consumes the same generator state whatever its outcome, so it changes no other value
and no rounding. Spike and quiet tokens are drawn from all but the last min(CLEAR_TAIL, tokens // 2) tokens, so that
every case's last partial tile of up to 255 rows is ordinary.

Cases whose id ends in "_masked" then have exactly zero grad_out rows, as tokens left out of the loss have at the last
layer: tokens // MASKED_EVERY of the ordinary tokens (neither spike nor quiet tokens) outside that tail, picked by a
random permutation, the generator's last call; every other value of such a draw is what its seed draws without the
suffix. Cases whose id ends in "_hardtail" have the last HARD_TAIL tokens' grad_out rows HARD_SCALE times larger (a
power of two, no random call), so that a tail left out of a weight gradient's sum over tokens carries a visible share
of it.
"""
import math

import torch

CHANNEL_SPREAD = 0.25
MEAN_SCALE = 0.3
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256  # one spike token per SPIKE_EVERY tokens, at least one
GATE_SPREAD = 0.14
UP_SPREAD = 0.08
ROW_CORRELATION = 0.2
DOWN_SPREAD = 0.07
LARGE_UNIT_FRACTION = 256  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 16.0
DOWN_SCALE = 0.25
DEAD_UNITS = 32  # near-dead gate units, their gates about -DEAD_CENTER for every token
DEAD_CENTER = 3.5
DEAD_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
CONFIDENT_EVERY = 8  # one token in CONFIDENT_EVERY is a confidently predicted token
CONFIDENT_SCALE = 2.0 ** -20
CLEAR_TAIL = 256  # the last min(CLEAR_TAIL, tokens // 2) tokens hold no spike or quiet token and no zero row
MASKED_EVERY = 32  # _masked cases: tokens // MASKED_EVERY ordinary tokens have zero grad_out rows
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0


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
    clear = min(CLEAR_TAIL, tokens // 2)
    order = torch.randperm(tokens, generator=generator, device=device)
    spikes = order[order < tokens - clear][:max(1, tokens // SPIKE_EVERY)]  # none in the last `clear` tokens
    x[spikes[:, None], channels] = (SPIKE_SCALE * scale.median() * sign).expand(spikes.numel(), -1)
    x = x.to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    gate_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z = torch.randn(intermediate, 1, generator=generator, device=device)
    up_z.mul_(math.sqrt(1 - ROW_CORRELATION ** 2)).add_(gate_z, alpha=ROW_CORRELATION)
    row_scale = torch.cat([gate_z.mul_(GATE_SPREAD), up_z.mul_(UP_SPREAD)]).exp_().mul_(hidden ** -0.5)
    row_scale[units] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale)

    down_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(DOWN_SPREAD).exp_()
    down_scale.mul_(intermediate ** -0.5)
    down_scale[units] *= DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    order = torch.randperm(tokens, generator=generator, device=device)
    confident = order[order < tokens - clear][:tokens // CONFIDENT_EVERY]  # none in the last `clear` tokens
    grad_out[confident] *= CONFIDENT_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE

    # Near-dead units, drawn last: their gate rows point against the mean direction of x.
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[units] = False
    candidates = ordinary.nonzero().flatten()
    dead = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:DEAD_UNITS]]
    direction = mean.clone()
    direction[channels] = 0.0  # spike tokens move no near-dead gate
    w_dead = w_up[dead] * DEAD_SPREAD
    w_dead[:, channels] = 0.0
    w_up[dead] = w_dead - direction * (DEAD_CENTER / direction.square().sum())

    if case["id"].endswith("_masked"):  # the generator's last random call: every other value is as drawn without it
        ordinary = torch.ones(tokens, dtype=torch.bool, device=device)
        ordinary[spikes] = False
        ordinary[confident] = False
        ordinary[tokens - clear:] = False
        candidates = ordinary.nonzero().squeeze(1)
        pick = torch.randperm(candidates.numel(), generator=generator, device=device)
        grad_out[candidates[pick[:tokens // MASKED_EVERY]]] = 0.0  # tokens left out of the loss
    if case["id"].endswith("_hardtail"):
        grad_out[tokens - HARD_TAIL:] *= HARD_SCALE  # no random call: every other value is as drawn without it
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "w_down": w_down.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
