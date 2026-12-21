"""Hidden states, weights and output gradient of the Gemma 3n E4B MLP in its activation-sparse layers, for its
backward: cutoffs just below zero with no gate near them, near-dead units, even weight-gradient rows.

w_up stacks gate_proj.weight over up_proj.weight and w_down is the transpose of down_proj.weight; both are normal with
the config's initializer_range, 0.02 (the checkpoint's license does not allow reading its statistics), so gate and up
have a standard deviation of about 0.95 over a token's units. Every gate row also gets GATE_SHIFT times one random unit
direction outside the spike channels, along which each token's gates share a mean. A random 1/1024 of the gate rows
(16 of 16384) are GATE_SCALE times larger: those units clear the cutoff in about half the tokens and reach GELU inputs
past 10.1, where a tanh written with exp(2 z) overflows float32. Their rows of w_down are DOWN_SCALE times the others.
DEAD_UNITS other gate rows, drawn last, are DEAD_SPREAD times an ordinary row's random part minus a multiple of the
mean direction of x (both without the spike channels), so that those near-dead units' gates sit about DEAD_CENTER below
the other gates' mean in every token, far below every cutoff: their gradient flows only through the cutoff's mean and
standard deviation.

x is the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a normal
vector), each channel scaled by exp(0.25 z), z standard normal, the channel scales normalized to unit mean square. One
token in SPIKE_EVERY (at least one) is a spike token: its values in 4 random channels, the same for every spike token,
are 16 times the median channel scale, with a fixed sign per channel. One token in MASSIVE_EVERY (at least one) is a
massive-activation token: the first spike channel carries +-3072 to +-12288 (log-uniform), so its gates reach the
thousands, its GELU inputs pass 90 and its gated intermediate passes 65504, the float16 maximum.

The cutoff, mean(gate) + 1.6484375 std(gate) over a token's 16384 gates, is a threshold the gradient jumps at: relu
passes the gradient above it and none below, and GELU's slope there is 0.5. A bfloat16 implementation rounds the gates
and the cutoff, so it decides the gates within a few bfloat16 roundings of the cutoff differently from the exact math,
and differently from another bfloat16 implementation; and just above the cutoff, a = gate - cutoff is small beside the
rounding of the gate and of the cutoff, so a unit active in one token only puts that rounding into its whole row of the
weight gradients. Last, all computed in float64 from the bfloat16 values, each token is therefore moved outside the
spike channels: first along the shared direction, which moves all its gates and so its cutoff, until the cutoff lies
at a uniformly drawn PLACE_LOW to PLACE_HIGH times the token's gate standard deviation, so that a gate just above it is
small and rounds by little; then until no gate lies within MARGIN_BELOW standard deviations below the cutoff or
MARGIN_ABOVE above it. Each pass moves x, without the shared direction, along the gate rows of the units inside that
band, so that each moves PUSH times the band's edge beyond it on its nearer side. The band is first cleared INNER times
wider without rounding, then x is rounded to bfloat16 once and checked; a token still not clear after BULK_PASSES
passes is moved by the smallest step that clears it while the gates near the band, the gates' mean and their standard
deviation stay where they are.

Then the module's cutoff is made unambiguous: it rounds the gates' mean and standard deviation to bfloat16, then their
product with the multiplier and the sum, so a token whose statistics lie near a bfloat16 rounding boundary gets a cutoff
one bfloat16 step away in an implementation that sums the statistics in another order or rounds the gates elsewhere,
moving all of that token's active units at once. A token whose module cutoff changes when its gates' mean or standard
deviation moves by up to TIE_MARGIN of its gates' standard deviation (computed in float64 from the bfloat16 gates), or
that the rounding leaves inside the band, is scaled by 1 + u, u uniform in [-TIE_STEP, TIE_STEP] (which keeps its
cutoff's place and its band, both in standard deviations), and checked again, as top-k selections redraw near-ties.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or with probability 1/2 per draw 2^-8,
a token-sum loss's (2^12 times larger). A massive-activation token's row is scaled by hidden_size / spike^2 (the inverse
square of its projections' scale, spike / sqrt(hidden_size)), so that its terms in grad_w_down (h times grad_out) are as
large as an ordinary token's. The power-of-two choice consumes the same generator state whatever its outcome, so it
changes no other value and no rounding.

Cases whose id ends in _skewed add skewed tokens, drawn after every other input (the loss magnitude's coin and the
cutoffs' places included): three disjoint groups of SKEWED_GROUPS of the units (neither large nor near-dead) whose gate
rows each get SKEWED_SHIFT times their own unit direction (orthonormal, outside the spike channels, orthogonal to the
shared direction), and one token in SKEWED_EVERY of the others (not a spike or massive-activation token), taken by the
groups in turn, made SKEWED_ALIGN of its norm along its group's direction, the rest of the token scaled to keep its
norm. Every other token loses its components along the three directions, and the band clearing moves no token along
them. A skewed token's group then sits above its other gates and its cutoff falls between them, so it keeps its whole
group: 10, 15 or 20% of its units. Its cutoff is not placed (its place is its own cutoff), its band is cleared as every
token's, and its grad_out row is SKEWED_GRAD times the others, so that its larger outputs, whose module error is
larger, do not set the weight gradients' error.

Cases whose id ends in _steady add steady units, drawn after every other input (the loss magnitude's coin and the
cutoffs' places included): STEADY_UNITS of the units (neither large nor near-dead), whose gate rows become STEADY_SPREAD
times their row less the shared direction, without the spike channels, plus a multiple of the mean direction of x
(without the spike channels) and the shared direction, so that their gates sit about STEADY_CENTER above the other
gates' mean in every token and, once the cutoffs are placed, about 1 to 3 above nearly every ordinary token's cutoff,
where the cubic term of GELU's derivative matters most (its chain rule's factor 3 x 0.044715 a^2). Their up rows are
STEADY_UP times the others, so that their gate path carries most of grad_w_up's energy.

Cases whose id ends in _cold have neither large units nor massive-activation tokens: the large units' gate rows and
w_down rows keep the ordinary scale and no token is made massive (the generator draws the same numbers), so that the
ordinary units carry the weight gradients' energy, which the large units otherwise dominate in grad_w_down. Their
grad_out rows of max(1, n_tokens // ZERO_EVERY) tokens, drawn last among all but the last TAIL_FREE tokens, are exactly
zero (tokens left out of the loss).

Cases whose id ends in _coherent give every up row and every w_down row COHERENT times an ordinary row's norm along
one shared unit direction each (outside the spike channels), drawn last: within a token, up and grad_h then share a
component across the units, so the sum of the active units' gradients that flows through the cutoff's mean and
standard deviation into every gate is coherent, and its share of grad_w_up (the whole share of the rows of units that
are never active) is measurable. The gate rows, and so the cutoffs and the bands, are as in the other cases.

Cases whose id ends in _hardtail scale the grad_out rows of their last HARDTAIL_TOKENS tokens by HARDTAIL_SCALE, after
every other input, so that those tokens' terms in the weight gradients' sums over tokens stand out: a sum that leaves
out a partial last tile of tokens then misses a measurable share of each weight gradient.

The weight gradients are compared by their error energy over the whole tensor (sqnr) and grad_x per row, so the
channel and token structure is kept even: 4 channels of one token in 256 are spiked (by 16), not whole channels, and
the channel scales spread by exp(0.25 z); whole scaled channels would make a few columns of grad_w_up far larger than
the rest of their rows.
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
GATE_SHIFT = 0.4  # norm of the direction every gate row shares
LARGE_UNIT_FRACTION = 1024  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 12.0
DOWN_SCALE = 0.1
DEAD_UNITS = 256  # near-dead gate units, their gates about DEAD_CENTER below the others' mean in every token
DEAD_CENTER = 3.5
DEAD_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
STD_MULTIPLIER = 1.6484375  # the module's Normal(0, 1).icdf(0.95), cast to bfloat16
PLACE_LOW, PLACE_HIGH = -0.3, -0.1  # each token's cutoff, in its gates' standard deviations from 0
MARGIN_BELOW, MARGIN_ABOVE = 0.05, 0.15  # no gate this many standard deviations below or above its token's cutoff
PUSH = 1.25  # a gate leaves the band to PUSH times its edge
PLACE_PASSES = 3
CHUNK_TOKENS = 8192
INNER = 1.5  # the band cleared before rounding, in band widths
ATTEMPTS = 4
BULK_PASSES = 24
TOKEN_PASSES = 16
HOLD = 0.1  # gates within HOLD standard deviations of the band stay put when a single token is cleared
MAX_HELD = 1536
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
SKEWED_EVERY = 16  # in a _skewed case, one token in SKEWED_EVERY (at least one per group) is a skewed token
SKEWED_GROUPS = (0.10, 0.15, 0.20)  # each co-firing group's share of the units
SKEWED_SHIFT = 0.65  # norm of the direction added to a group's gate rows
SKEWED_ALIGN = (0.4, 0.56, 0.92)  # share of a skewed token's norm along its group's direction
SKEWED_GRAD = 2.0 ** -6  # a skewed token's grad_out row, relative to the others
STEADY_UNITS = 192  # in a _steady case, units above nearly every ordinary token's cutoff
STEADY_CENTER = 4.0  # their gates, above the other gates' mean
STEADY_SPREAD = 0.3  # their gate rows' random part, relative to the other rows'
STEADY_UP = 3.0  # their up rows, relative to the other rows
TIE_MARGIN = 1e-4  # a cutoff stable under moves of its mean and standard deviation by this many standard deviations
TIE_STEP = 0.02  # a token near a tie is scaled by 1 + u, u uniform in [-TIE_STEP, TIE_STEP]
TIE_ROUNDS = 32
HARDTAIL_TOKENS = 256  # in a _hardtail case, the last HARDTAIL_TOKENS tokens' grad_out rows are HARDTAIL_SCALE times
HARDTAIL_SCALE = 8.0
COHERENT = 1.0  # in a _coherent case, the shared directions' norm in up and w_down rows, relative to a row's
ZERO_EVERY = 32  # in a _cold case, one token in ZERO_EVERY has an exactly zero grad_out row
TAIL_FREE = 64  # ... none of them among the last TAIL_FREE tokens


def _distances(xs, w):
    """Each gate's distance from its token's cutoff, and the token's gate standard deviation, in float64."""
    gate = xs @ w.T
    mean = gate.mean(1, keepdim=True)
    std = (gate - mean).square().mean(1, keepdim=True).sqrt()
    return gate.sub_(mean + STD_MULTIPLIER * std), std


def _band(distance, std, scale):
    """The gates inside the band around the cutoff (MARGIN_BELOW below it, MARGIN_ABOVE above it, times scale),
    and where each must go to leave it: PUSH times the band's edge on the nearer side."""
    below, above = MARGIN_BELOW * scale * std, MARGIN_ABOVE * scale * std
    inside = (distance > -below) & (distance < above)
    target = torch.where(distance < (above - below) / 2, -PUSH * below, PUSH * above)
    return inside, target


def _place_and_clear(x, w_gate, frozen, direction, place, fixed=None):
    """x [tokens, hidden] bfloat16, moved outside the frozen channels so that each token's cutoff lies at place
    (in its gates' standard deviations) and no gate lies within the band around it."""
    w = w_gate.double()
    free = torch.ones(w.shape[1], dtype=torch.bool, device=w.device)
    free[frozen] = False
    direction = direction.double() / direction.norm()
    slope = (w @ direction).mean()  # every gate, and so the cutoff, moves by about this much per unit along direction
    # A gate moves along its own row without the shared direction, which would move every gate and so the cutoff.
    step = w - (w @ direction)[:, None] * direction
    if fixed is not None:
        step -= (step @ fixed.T) @ fixed  # nor along a _skewed case's group directions, which move whole groups
    step[:, frozen] = 0.0
    step /= (step * w).sum(1, keepdim=True)
    out = x.clone()
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = torch.arange(start, min(start + CHUNK_TOKENS, x.shape[0]), device=x.device)
        xs = out[rows].double()
        for _ in range(PLACE_PASSES):
            gate = xs @ w.T
            mean = gate.mean(1, keepdim=True)
            std = (gate - mean).square().mean(1, keepdim=True).sqrt()
            xs += (place[rows, None] * std - (mean + STD_MULTIPLIER * std)) / slope * direction
            del gate, mean, std
        out[rows] = xs.to(torch.bfloat16)
        for attempt in range(ATTEMPTS):
            # Clear a wider band in float64, where the moves land exactly, then round once: rounding x to bfloat16
            # moves the gates by far less than the extra width. A token the rounding leaves inside the band is
            # cleared again with a wider one.
            scale = INNER + attempt
            xs = out[rows].double()
            pending = torch.arange(rows.numel(), device=x.device)
            for _ in range(BULK_PASSES):
                distance, std = _distances(xs[pending], w)
                inside, target = _band(distance, std, scale)
                moved = inside.any(1)
                if not bool(moved.any()):
                    break
                # Each gate inside the band moves along its own row to its target.
                xs[pending] += torch.where(inside, target - distance, 0.0) @ step
                pending = pending[moved]
                del distance, std, inside, target
            for token in pending.tolist():
                xs[token, free] = _clear_token(xs[token], w, free, scale, fixed)
            out[rows] = xs.to(torch.bfloat16)
            distance, std = _distances(out[rows].double(), w)
            left = _band(distance, std, 1.0)[0].any(1)
            del xs, distance, std
            if not bool(left.any()):
                break
            rows = rows[left]
        else:
            raise RuntimeError("gates within the cutoff band remain")
    return out


def _clear_token(x, w, free, scale, fixed=None):
    """One token's free channels, moved by the smallest step that takes its gates inside the band out of it while
    the gates near the band, the gates' mean and, to first order, their standard deviation stay where they are;
    repeated, since the standard deviation still moves a little."""
    xf = x[free]
    wf = w[:, free]
    w_mean = wf.mean(0, keepdim=True)
    for _ in range(TOKEN_PASSES):
        gate = w @ x
        centred = gate - gate.mean()
        std = centred.square().mean().sqrt()
        distance = centred - STD_MULTIPLIER * std
        inside, target = _band(distance[None], std, scale)
        inside, target = inside[0], target[0]
        if not bool(inside.any()):
            return xf
        # Held: the gates within HOLD standard deviations of the band, at most MAX_HELD of them (nearest first), so
        # that the free channels outnumber the constraints.
        middle = (MARGIN_ABOVE - MARGIN_BELOW) / 2 * scale * std
        key = (distance - middle).abs()
        near = key < ((MARGIN_ABOVE + MARGIN_BELOW) / 2 * scale + HOLD) * std
        if int(near.sum()) > MAX_HELD:
            near = key <= key.kthvalue(MAX_HELD).values
        shift = torch.where(inside, target - distance, 0.0)[near]
        # The standard deviation's gradient with respect to x, over the free channels (the centred gates sum to 0).
        std_row = (centred @ wf / (centred.numel() * std))[None]
        if fixed is None:
            rows = torch.cat([wf[near], w_mean, std_row])
            shift = torch.cat([shift, shift.new_zeros(2)])
        else:  # a _skewed case's group directions stay where they are too
            rows = torch.cat([wf[near], w_mean, std_row, fixed[:, free]])
            shift = torch.cat([shift, shift.new_zeros(2 + fixed.shape[0])])
        delta = rows.T @ torch.linalg.solve(rows @ rows.T, shift)
        xf = xf + delta
        x = x.clone()
        x[free] = xf
    raise RuntimeError("gates within the cutoff band remain")


def _module_cutoff(mean, std):
    """The module's bfloat16 cutoff from float64 statistics: mean and std rounded, the product and the sum rounded."""
    multiplier = torch.full_like(mean, STD_MULTIPLIER, dtype=torch.bfloat16)
    return mean.float().to(torch.bfloat16) + std.float().to(torch.bfloat16) * multiplier


def _unsettled(x, w_gate):
    """Tokens of bfloat16 x whose module cutoff changes when the mean or the standard deviation of their bfloat16
    gates moves by up to TIE_MARGIN standard deviations, or with a gate inside the band around the cutoff."""
    w = w_gate.double()
    out = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        exact = x[rows].double() @ w.T
        gate = exact.float().to(torch.bfloat16).double()
        mean = gate.mean(1)
        std = (gate - mean[:, None]).square().mean(1).sqrt()
        del gate
        cut = _module_cutoff(mean, std)
        for dm in (-1.0, 0.0, 1.0):
            for ds in (-1.0, 0.0, 1.0):
                moved = _module_cutoff(mean + dm * TIE_MARGIN * std, std + ds * TIE_MARGIN * std)
                out[rows] |= moved != cut
        mean = exact.mean(1, keepdim=True)
        std = (exact - mean).square().mean(1, keepdim=True).sqrt()
        out[rows] |= _band(exact - (mean + STD_MULTIPLIER * std), std, 1.0)[0].any(1)
        del exact
    return out


def _settle(x, w_gate, generator, device):
    """Bfloat16 x with every unsettled token scaled until none is left, each new scale applied to the token as it was
    (rounding after repeated scales would walk its gates into the band)."""
    start = x.clone()
    for _ in range(TIE_ROUNDS):
        tokens = _unsettled(x, w_gate).nonzero().flatten()
        if tokens.numel() == 0:
            return x
        u = torch.rand(tokens.numel(), generator=generator, device=device, dtype=torch.float64)
        x[tokens] = (start[tokens].double() * (1.0 + TIE_STEP * (2.0 * u - 1.0))[:, None]).to(x.dtype)
    raise RuntimeError("tokens near a cutoff tie remain")


def _skew(x, w_up, excluded, frozen, special, shared, generator, device):
    """A _skewed case's co-firing unit groups and skewed tokens, drawn after every other input."""
    tokens, hidden = x.shape
    intermediate = w_up.shape[0] // 2
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[excluded] = False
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
    return x, w_up, skewed, directions


def _steady(w_up, excluded, frozen, direction, shared, generator, device):
    """A _steady case's steady units, drawn after every other input."""
    intermediate = w_up.shape[0] // 2
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[excluded] = False
    pool = ordinary.nonzero().flatten()
    steady = pool[torch.randperm(pool.numel(), generator=generator, device=device)[:STEADY_UNITS]]
    direction = direction.double()
    rows = (w_up[steady].double() - shared.double()) * STEADY_SPREAD
    rows[:, frozen] = 0.0
    rows += direction * (STEADY_CENTER / direction.square().sum()) + shared.double()
    w_up[steady] = rows.to(w_up.dtype)
    w_up[intermediate + steady] = (w_up[intermediate + steady].double() * STEADY_UP).to(w_up.dtype)
    return w_up, steady


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2
    cold = case["id"].endswith("_cold")  # no large units and no massive-activation tokens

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
    if not cold:
        x[massive, channels[0]] = magnitude * massive_sign
    x = x.to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(INIT_STD)
    if not cold:
        w_up[units] *= GATE_SCALE
    shared = torch.randn(hidden, generator=generator, device=device)
    shared[channels] = 0.0
    shared *= GATE_SHIFT / shared.norm()
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(INIT_STD)
    if not cold:
        w_down[units] *= DOWN_SCALE

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if not cold:
        grad_out[massive] *= (hidden / x[massive, channels[0]].float().square())[:, None]
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE

    # Near-dead units: their gate rows point against the mean direction of x.
    ordinary = torch.ones(intermediate, dtype=torch.bool, device=device)
    ordinary[units] = False
    candidates = ordinary.nonzero().flatten()
    dead = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:DEAD_UNITS]]
    direction = mean.clone()
    direction[channels] = 0.0  # spike and massive-activation tokens move no near-dead gate
    w_dead = w_up[dead] * DEAD_SPREAD
    w_dead[:, channels] = 0.0
    w_up[dead] = w_dead - direction * (DEAD_CENTER / direction.square().sum())
    w_up[:intermediate] += shared
    w_up = w_up.to(torch.bfloat16)

    place = torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
    place = place.mul_(PLACE_HIGH - PLACE_LOW).add_(PLACE_LOW)
    fixed = None
    if case["id"].endswith("_skewed"):
        x, w_up, skewed, fixed = _skew(x, w_up, torch.cat([units, dead]), channels, torch.cat([spikes, massive]),
                                       shared, generator, device)
        x = x.to(torch.bfloat16)
        # A skewed token's cutoff stays where its group puts it: its place is its own cutoff.
        gate = x[skewed].double() @ w_up[:intermediate].double().T
        mean = gate.mean(1)
        std = (gate - mean[:, None]).square().mean(1).sqrt()
        place[skewed] = (mean + STD_MULTIPLIER * std) / std
        del gate
        grad_out[skewed] *= SKEWED_GRAD
    if case["id"].endswith("_steady"):
        w_up, _ = _steady(w_up, torch.cat([units, dead]), channels, direction, shared, generator, device)
    x = _place_and_clear(x, w_up[:intermediate], channels, shared, place, fixed)
    x = _settle(x, w_up[:intermediate], generator, device)
    if case["id"].endswith("_hardtail"):
        grad_out[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    if cold:
        quiet = torch.randperm(tokens - TAIL_FREE, generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]
        grad_out[quiet] = 0.0
    if case["id"].endswith("_coherent"):
        shared_dirs = torch.randn(2, hidden, generator=generator, device=device, dtype=torch.float64)
        shared_dirs[:, channels] = 0.0
        shared_dirs /= shared_dirs.norm(dim=1, keepdim=True)
        row = COHERENT * INIT_STD * math.sqrt(hidden)
        w_up[intermediate:] = (w_up[intermediate:].double() + row * shared_dirs[0]).to(torch.bfloat16)
        w_down = w_down.double() + row * shared_dirs[1]
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16), "grad_out": grad_out.to(torch.bfloat16)}
