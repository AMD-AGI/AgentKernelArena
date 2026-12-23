"""Hidden states and gate weight of Qwen3.5-397B-A17B's MoE router (Qwen3_5MoeTopKRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.086 z), z standard normal
(the spread of the trained norms' scales 1 + weight), except 8 random outlier channels at 8 times the median scale,
normalized to unit mean square, plus a component shared by every token, of norm 0.35 sqrt(hidden_size) (11% of the
power), along a random direction with the same channel profile: the residual stream's mean direction after the norm.
The experts' own rows (below) are orthogonal to it, so it moves all of a token's logits alike.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part r_e.
r_e is normal, each column scaled by exp(0.1 z), except one column in 5 (chosen at random) scaled by 2.5 exp(0.65 z),
and each row by exp(0.167 z). It is scaled so that a token's logits have a standard deviation of about 2.0 across the
experts. m has the same column profile and a norm of 0.736 times the median row norm: it adds one value to all of a
token's logits, which leaves the softmax unchanged but sets the logits' magnitude, and so their bfloat16 rounding.

Rows of hidden_states are redrawn wherever a correct implementation could choose other experts or round a chosen logit
to another bfloat16 value than the reference's, since the module rounds the logits to bfloat16, a kernel may not, and
topk_ids is compared exactly. A logit's accumulation tolerance is ACCUMULATION times the sum of |hidden_states x
weight| over the channels (more than three times the largest float32 accumulation error measured in any order); its
rounding tolerance adds half the bfloat16 unit in the last place at its magnitude. A row is kept only if each chosen
expert's logit minus its rounding tolerance exceeds each other expert's logit plus its rounding tolerance, if no
chosen logit lies within its accumulation tolerance of a bfloat16 rounding midpoint, and if its 10th logit lies at
most MAX_SPAN below its largest (so that the chosen probabilities stay normal float32 numbers).

Cases whose id ends in "_saturated" move one token in 32 (at least 1) toward 10 random experts' rows (a combination of
them less the common row's direction), so that, before the bfloat16 rounding of the hidden state, those experts'
logits lie up to a largest one between 96 and 127, keeping their own spread, and another token in 32 likewise before
moving it along the combination of the experts' rows that lowers every logit alike, so that its largest logit lies
between -127 and -96. The rows' largest logits so span more than 192: exp overflows float32 past 88.7 and underflows
about 103 below zero, so neither an unshifted softmax nor one shifted by any single constant keeps every row in range.
Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: those experts' rows also read
the residual stream's mean direction, which every token carries, so their logits are raised by about HOT_BOOSTS for
every token. Cases whose id ends in "_chunks" give every token t with t % PATTERN_EVERY == PATTERN_EVERY - 1 a set of
10 experts from PATTERNS, by (t // PATTERN_EVERY) % len(PATTERNS): the row gains the combination of every expert's row
that raises those 10 experts' logits to between PATTERN_LIFT and PATTERN_LIFT + PATTERN_SPREAD above the row's former
largest logit and holds every other expert's logit, so that they are the token's top 10.
"""
import torch

TOP_K = 10
CHANNEL_SPREAD = 0.086
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
MEAN_RATIO = 0.35  # norm of the shared component over the norm of a token's own part
COLUMN_SPREAD = 0.1
WIDE_COLUMN_EVERY = 5
WIDE_COLUMN_SCALE = 2.5
WIDE_COLUMN_SPREAD = 0.65
ROW_SPREAD = 0.167
LOGIT_STD = 2.0
COMMON_RATIO = 0.736  # norm of the common row over the median row norm
ACCUMULATION = 2.0 ** -17
MAX_SPAN = 80.0
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
HOT_BOOSTS = (8.0, 9.0, 10.0, 11.0)
PATTERN_EVERY = 4
PATTERN_LIFT = 1.0
PATTERN_SPREAD = 3.0
# Expert sets of the "_chunks" cases: the last 10 ids, the first 10, 10 consecutive ids across 256, across a random
# multiple of 64 (64 to 448) and of 128 (128 to 384), 10 random ids of one random 64-aligned block, of one random
# 32-aligned block and of the last 64 ids.
PATTERNS = ("last", "first", "across256", "across64", "across128", "block64", "block32", "last64")
CHUNK = 32768
MAX_REDRAWS = 100


def _round_bf16(x):
    """x (float64) rounded to the nearest bfloat16 value, ties to even, without an intermediate float32 rounding."""
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.round(mantissa * 256), exponent - 8)


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _redraw(rows, weight, expected):
    """Whether each row (float64) must be redrawn: an ambiguous top-k choice, a chosen logit near a bfloat16
    rounding midpoint, a k-th logit too far below its largest, or a top 10 other than expected (where >= 0)."""
    logits = rows @ weight.T
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    tolerance = _half_ulp(logits.abs() + accumulation) + accumulation
    order = logits.argsort(dim=-1, descending=True, stable=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    top = logits.gather(1, chosen)
    margin = accumulation.gather(1, chosen)
    midpoint = (_round_bf16(top - margin) != _round_bf16(top + margin)).any(dim=-1)
    span = top[:, 0] - top[:, -1]
    bad = (low <= high) | midpoint | (span > MAX_SPAN)
    patterned = expected[:, 0] >= 0
    if bool(patterned.any()):
        same = (chosen.sort(dim=-1).values == expected.sort(dim=-1).values).all(dim=-1)
        bad |= patterned & ~same
    return bad


def _redraw_rows(states, weight, expected):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        bad.append(_redraw(rows, weight, expected[start:start + CHUNK]).nonzero().flatten() + start)
    return torch.cat(bad)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    def uniform(*shape):
        return torch.rand(*shape, generator=generator, device=device, dtype=torch.float64)

    def integers(low, high, count):
        return torch.randint(low, high, (count,), generator=generator, device=device)

    def sample(count, population):
        """count rows of TOP_K distinct values of range(population), at random."""
        return uniform(count, population).argsort(dim=-1, stable=True)[:, :TOP_K]

    scale = normal(hidden).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = (
        OUTLIER_SCALE * scale.median())
    scale /= scale.square().mean().sqrt()
    mean = normal(hidden).mul_(scale)
    mean *= MEAN_RATIO * hidden ** 0.5 / mean.norm()

    columns = normal(hidden, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    wide = torch.randperm(hidden, generator=generator, device=device)[:hidden // WIDE_COLUMN_EVERY]
    columns[wide] = WIDE_COLUMN_SCALE * normal(wide.numel(), dtype=torch.float64).mul_(WIDE_COLUMN_SPREAD).exp_()
    own = normal(experts, hidden, dtype=torch.float64) * columns
    own *= normal(experts, 1, dtype=torch.float64).mul_(ROW_SPREAD).exp_()
    # The experts' own rows are orthogonal to the mean direction, which so moves every expert's logit alike.
    unit = mean.double() / mean.double().norm()
    own -= (own @ unit).unsqueeze(-1) * unit
    # A token's logits across the experts have variance sum_c h_c^2 own_ec^2 averaged over e: about LOGIT_STD^2.
    own *= LOGIT_STD / (scale.double().square() * own.square().mean(dim=0)).sum().sqrt()
    common = normal(hidden, dtype=torch.float64) * columns
    # |m| = COMMON_RATIO |row| with |row|^2 = |m|^2 + |r_e|^2.
    median_own = own.norm(dim=1).median()
    common *= COMMON_RATIO / (1 - COMMON_RATIO ** 2) ** 0.5 * median_own / common.norm()
    weight = own + common
    common_unit = common / common.norm()

    if case["id"].endswith("_collapsed"):
        # The hot experts' rows read the hidden states' mean direction, which every token carries.
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_BOOSTS)]
        boosts = torch.tensor(HOT_BOOSTS, dtype=torch.float64, device=device)
        weight[hot] += (boosts / mean.double().norm()).unsqueeze(-1) * unit
    weight = weight.to(torch.bfloat16)
    weight64 = weight.double()

    def draw(count):
        return normal(count, hidden).mul_(scale).add_(mean)

    # 1: the row's largest logit is lifted into SATURATED_LOGIT; -1: then all its logits are shifted below -96.
    saturated = torch.zeros(tokens, dtype=torch.int8, device=device)
    shift = None
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        picked = torch.randperm(tokens, generator=generator, device=device)[:count]
        saturated[picked[:(count + 1) // 2]] = 1
        saturated[picked[(count + 1) // 2:]] = -1
        # The combination of the experts' rows that moves every expert's logit by one: weight @ shift = 1.
        ones = torch.ones(experts, 1, dtype=torch.float64)
        shift = (weight64.T @ torch.linalg.solve((weight64 @ weight64.T).cpu(), ones).to(device)).squeeze(-1)

    # The expert set each "_chunks" token is moved to (-1: none).
    expected = torch.full((tokens, TOP_K), -1, dtype=torch.long, device=device)
    patterned = torch.zeros(tokens, dtype=torch.bool, device=device)
    gram_inverse = None
    if case["id"].endswith("_chunks"):
        patterned[PATTERN_EVERY - 1::PATTERN_EVERY] = True
        gram_inverse = torch.linalg.inv((weight64 @ weight64.T).cpu()).to(device)

    def saturate(rows, lowered):
        """Move each row (float32) so that TOP_K random experts' logits lie up to SATURATED_LOGIT.

        The row gains a combination of those experts' rows, less the common row's direction, solved (in float64,
        on the CPU) so that their logits become a target in SATURATED_LOGIT plus their own spread below their
        largest; the other experts' logits move only by the rows' cross terms. Rows where lowered is set are then
        moved along shift, which lowers every logit alike, so that their largest lies in -SATURATED_LOGIT.
        """
        logits = rows.double() @ weight64.T
        count = rows.shape[0]
        chosen = sample(count, experts)
        own = logits.gather(1, chosen)
        low, high = SATURATED_LOGIT
        top = low + (high - low) * uniform(count, 1)
        lift = top + own - own.amax(dim=-1, keepdim=True) - own
        basis = weight64[chosen]
        basis = basis - (basis @ common_unit).unsqueeze(-1) * common_unit
        gram = (basis @ basis.transpose(1, 2)).cpu()
        coefficients = torch.linalg.solve(gram, lift.cpu().unsqueeze(-1)).to(device)
        moved = rows.double() + (coefficients.transpose(1, 2) @ basis).squeeze(1)
        bottom = low + (high - low) * uniform(count, 1)
        largest = (moved @ weight64.T).amax(dim=-1, keepdim=True)
        moved += torch.where(lowered.unsqueeze(-1), -(largest + bottom), 0.0) * shift
        return moved.float()

    def pattern_sets(index):
        """The PATTERNS expert set of each token in index (a 1-D tensor of token positions), [count, TOP_K]."""
        count = index.numel()
        kind = (index // PATTERN_EVERY) % len(PATTERNS)
        steps = torch.arange(TOP_K, device=device)
        across64 = (integers(1, experts // 64, count) * 64 - TOP_K // 2).unsqueeze(-1) + steps
        across128 = (integers(1, experts // 128, count) * 128 - TOP_K // 2).unsqueeze(-1) + steps
        block64 = integers(0, experts // 64, count).unsqueeze(-1) * 64 + sample(count, 64)
        block32 = integers(0, experts // 32, count).unsqueeze(-1) * 32 + sample(count, 32)
        last64 = experts - 64 + sample(count, 64)
        fixed = torch.stack([experts - TOP_K + steps, steps, 256 - TOP_K // 2 + steps])
        sets = torch.where((kind == 0).unsqueeze(-1), fixed[0], fixed[1])
        for number, chosen in ((2, fixed[2].expand(count, -1)), (3, across64), (4, across128), (5, block64),
                               (6, block32), (7, last64)):
            sets = torch.where((kind == number).unsqueeze(-1), chosen, sets)
        return sets

    def lift(rows, sets):
        """Move each row (float32) so that the experts in sets lead its logits, holding every other expert's."""
        rows = rows.double()
        logits = rows @ weight64.T
        target = (logits.amax(dim=-1, keepdim=True) + PATTERN_LIFT
                  + PATTERN_SPREAD * uniform(rows.shape[0], TOP_K))
        change = torch.zeros_like(logits).scatter_(1, sets, target - logits.gather(1, sets))
        # weight @ (weight.T @ y) = change with y = (weight @ weight.T)^-1 change.
        return (rows + (change @ gram_inverse) @ weight64).float()

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index] != 0
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot], saturated[index][hot] < 0)
        moved = patterned[index]
        if bool(moved.any()):
            sets = pattern_sets(index[moved])
            rows[moved] = lift(rows[moved], sets)
            expected[index[moved]] = sets
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _redraw_rows(hidden_states, weight64, expected)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64, expected[bad])]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep an ambiguous top-{TOP_K} choice after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight}
