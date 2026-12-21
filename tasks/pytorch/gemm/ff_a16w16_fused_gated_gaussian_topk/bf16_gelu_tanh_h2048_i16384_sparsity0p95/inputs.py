"""Hidden states and weights of the Gemma 3n E4B MLP in its activation-sparse layers: channel scales, a mean
direction, outlier channels, a per-token gate mean and large gate units.

x is the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a
normal vector), each channel scaled by exp(0.8 z), z standard normal, except 4 random outlier channels at 32 times the
median scale, the channel scales normalized to unit mean square.

w_up stacks gate_proj.weight over up_proj.weight, w_down is the transpose of down_proj.weight. Both are normal with
the config's initializer_range, 0.02 (the checkpoint's license does not allow reading its statistics), so gate and up
have a standard deviation of about 0.95 over a token's units. Every gate row also gets GATE_SHIFT times one random
unit direction outside the outlier channels: the gates of a token then share a mean that varies from token to token,
which the cutoff must subtract. A random 1/1024 of the gate rows (16 of 16384) are GATE_SCALE times larger: those
units clear the cutoff in about half the tokens and reach GELU inputs past 10.1, where a tanh written with exp(2 z)
overflows float32. Their rows of w_down (columns of down_proj) are DOWN_SCALE times the others, so they carry about a
tenth of the output's variance instead of most of it.

One token in 1024 (at least one per case) is a massive-activation token: the first outlier channel carries +-3072 to
+-12288 (log-uniform). Its gates reach the thousands, its GELU inputs pass 90 and its gated intermediate passes 65504,
the float16 maximum.

Cases whose id ends in _skewed add skewed tokens, drawn after every other input so that the other cases' draws stay as
they are: three disjoint groups of SKEWED_GROUPS of the units (not the large ones) whose gate rows each get SKEWED_SHIFT
times their own unit direction (orthonormal, outside the outlier channels, orthogonal to the shared gate direction),
and one token in SKEWED_EVERY of the others, taken by the groups in turn, made SKEWED_ALIGN of its norm along its
group's direction, the rest of the token scaled to keep its norm. Every other token loses its components along the
three directions. A skewed token's group then sits above its other gates and its cutoff falls between them, so it
keeps about its whole group: 10, 15 or 20% of its units, where the other tokens keep about 4%.

Last, the module's cutoff is made unambiguous: it rounds the gates' mean and standard deviation to bfloat16, then their
product with the multiplier and the sum, so a token whose statistics lie near a bfloat16 rounding boundary gets a cutoff
one bfloat16 step away in an implementation that sums the statistics in another order or rounds the gates elsewhere,
moving all of that token's active units at once. A token whose module cutoff changes when its gates' mean or standard
deviation moves by up to TIE_MARGIN of its gates' standard deviation (computed in float64 from the bfloat16 gates) is
scaled by 1 + u, u uniform in [-TIE_STEP, TIE_STEP], and checked again, as top-k selections redraw near-ties.
"""
import math

import torch

CHANNEL_SPREAD = 0.8
MEAN_SCALE = 0.3
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 32.0
INIT_STD = 0.02  # text_config.initializer_range
GATE_SHIFT = 0.4  # norm of the direction every gate row shares
LARGE_UNIT_FRACTION = 1024  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 12.0
DOWN_SCALE = 0.1
SPIKE_EVERY = 1024  # one massive-activation token per SPIKE_EVERY tokens, at least one
SPIKE_LOW, SPIKE_HIGH = 3072.0, 12288.0
SKEWED_EVERY = 16  # in a _skewed case, one token in SKEWED_EVERY (at least one per group) is a skewed token
SKEWED_GROUPS = (0.10, 0.15, 0.20)  # each co-firing group's share of the units
SKEWED_SHIFT = 0.5  # norm of the direction added to a group's gate rows
SKEWED_ALIGN = (0.4, 0.56, 0.88)  # share of a skewed token's norm along its group's direction
STD_MULTIPLIER = 1.6484375  # the module's Normal(0, 1).icdf(0.95), cast to bfloat16
TIE_MARGIN = 1e-4  # a cutoff stable under moves of its mean and standard deviation by this many standard deviations
TIE_STEP = 0.02  # a token near a tie is scaled by 1 + u, u uniform in [-TIE_STEP, TIE_STEP]
TIE_ROUNDS = 32
CHUNK_TOKENS = 4096


def _skew(x, w_up, large, frozen, special, shared, generator, device):
    """A _skewed case's co-firing unit groups and skewed tokens, drawn after every other input."""
    tokens, hidden = x.shape
    intermediate = w_up.shape[0] // 2
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[large] = False
    pool = ordinary.nonzero().flatten()
    pool = pool[torch.randperm(pool.numel(), generator=generator, device=device)]
    eligible = torch.ones(tokens, dtype=torch.bool, device=device)
    eligible[special] = False
    eligible = eligible.nonzero().flatten()
    count = max(len(SKEWED_GROUPS), tokens // SKEWED_EVERY)
    skewed = eligible[torch.randperm(eligible.numel(), generator=generator, device=device)[:count]]
    raw = torch.randn(len(SKEWED_GROUPS), hidden, generator=generator, device=device, dtype=torch.float64)
    # Orthonormal directions outside the frozen channels and orthogonal to the shared gate direction.
    basis = [shared.double() / shared.double().norm()]
    directions = []
    for row in raw:
        row[frozen] = 0.0
        for b in basis:
            row -= (row @ b) * b
        row /= row.norm()
        basis.append(row)
        directions.append(row)
    directions = torch.stack(directions)
    x = x.double()
    x -= (x @ directions.T) @ directions  # no other token reads the groups' directions
    start = 0
    for j, (share, align) in enumerate(zip(SKEWED_GROUPS, SKEWED_ALIGN)):
        size = round(share * intermediate)
        group = pool[start:start + size]
        start += size
        w_up[group] = (w_up[group].double() + SKEWED_SHIFT * directions[j]).to(w_up.dtype)
        rows = skewed[j::len(SKEWED_GROUPS)]
        norm = x[rows].norm(dim=1, keepdim=True)
        x[rows] = x[rows] * math.sqrt(1.0 - align * align) + align * norm * directions[j]
    return x, w_up, skewed


def _module_cutoff(mean, std):
    """The module's bfloat16 cutoff from float64 statistics: mean and std rounded, the product and the sum rounded."""
    multiplier = torch.full_like(mean, STD_MULTIPLIER, dtype=torch.bfloat16)
    return mean.float().to(torch.bfloat16) + std.float().to(torch.bfloat16) * multiplier


def _cutoff_ties(x, w_gate):
    """Tokens of bfloat16 x whose module cutoff changes when the mean or the standard deviation of their bfloat16
    gates moves by up to TIE_MARGIN standard deviations."""
    w = w_gate.double()
    ties = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        gate = (x[rows].double() @ w.T).float().to(torch.bfloat16).double()
        mean = gate.mean(1)
        std = (gate - mean[:, None]).square().mean(1).sqrt()
        del gate
        cut = _module_cutoff(mean, std)
        for dm in (-1.0, 0.0, 1.0):
            for ds in (-1.0, 0.0, 1.0):
                moved = _module_cutoff(mean + dm * TIE_MARGIN * std, std + ds * TIE_MARGIN * std)
                ties[rows] |= moved != cut
    return ties


def _clear_ties(x, w_gate, generator, device):
    """x (float) with the tokens near a cutoff tie scaled until none is left; returned in bfloat16."""
    for _ in range(TIE_ROUNDS):
        rounded = x.to(torch.bfloat16)
        ties = _cutoff_ties(rounded, w_gate).nonzero().flatten()
        if ties.numel() == 0:
            return rounded
        u = torch.rand(ties.numel(), generator=generator, device=device, dtype=torch.float64)
        x[ties] = (x[ties].double() * (1.0 + TIE_STEP * (2.0 * u - 1.0))[:, None]).to(x.dtype)
    raise RuntimeError("tokens near a cutoff tie remain")


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_up[units] *= GATE_SCALE
    shared = torch.randn(hidden, generator=generator, device=device)
    shared[outliers] = 0.0
    w_up[:intermediate] += shared * (GATE_SHIFT / shared.norm())
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(INIT_STD)
    w_down[units] *= DOWN_SCALE

    spikes = max(1, tokens // SPIKE_EVERY)
    rows = torch.randperm(tokens, generator=generator, device=device)[:spikes]
    magnitude = torch.rand(spikes, generator=generator, device=device).mul_(math.log(SPIKE_HIGH / SPIKE_LOW)).exp_()
    sign = torch.randint(0, 2, (spikes,), generator=generator, device=device).mul_(2).sub_(1)
    x[rows, outliers[0]] = magnitude * SPIKE_LOW * sign
    if case["id"].endswith("_skewed"):
        x, w_up, _ = _skew(x, w_up, units, outliers, rows, shared, generator, device)
    w_up = w_up.to(torch.bfloat16)
    x = _clear_ties(x, w_up[:intermediate], generator, device)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
