"""Hidden states, gate weight and routing-weight gradient of Qwen3-Next-80B-A3B's MoE router (Qwen3NextTopKRouter).

hidden_states and weight are drawn as in the forward task (topk_softmax_router), except where the backward changes
them: token-sparse spikes instead of persistent outlier channels, the redraw of nearly one-hot rows and the collapsed
router's construction (below).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.145 z), z standard normal
(the spread of the trained norms' scales 1 + weight), normalized to unit mean square, plus a component shared by every
token, of norm 0.35 sqrt(hidden_size) (11% of the power), along a random direction with the same channel profile: the
residual stream's mean direction after the norm. The experts' own rows (below) are orthogonal to it, so it moves all
of a token's logits alike (but the hot experts' of the "_collapsed" cases, below). One token in 32 on average is a
spike token: its values in 8 random channels, the same for every spike token, are 8 times the median channel scale
with a fixed sign per channel, so that the columns of grad_weight stay even. Cases whose id ends in "_outliers" keep
the forward task's persistent outlier channels instead: those 8 channels at 8 times the median scale on every token
(before the normalization), and no spike tokens.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part r_e.
r_e is normal, each column scaled by exp(0.1 z), except one column in 7 (chosen at random) scaled by 2.0 exp(0.5
z) (the trained weights' column norms: 5th, 95th, 99th and 99.9th percentiles 0.83, 2.2, 4.1 and 6.8 times their
median), and each row by exp(0.154 z). It is scaled so that a token's logits have a standard deviation of about 2.0
across the experts. m has the same column profile and a norm of 0.713 times the median row norm, as in the trained
weights: it adds one value to all of a token's logits, which leaves the softmax unchanged but sets the logits'
magnitude, and so their bfloat16 rounding.

In every case, 16 random tokens are steered onto fixed sets of 10 experts (_steered_sets), placed where a top-k that
works over chunks of the 512 experts goes wrong: all 10 in one aligned block of 64 experts (one token per block,
the last block of ids 448-511 included), all 10 among ids 480-511, the first 10 and the last 10 ids, runs of 10
across the boundaries at 64, 128, 256 and 384, and ids on both sides of several block edges. The token moves along
the combination of the experts' rows that lifts those experts' logits to 1 to 4 above every other expert's and
leaves the others' logits as they are.

Rows of hidden_states whose top-10 choice is ambiguous are redrawn, because the module rounds the logits to bfloat16,
a kernel may not, and the backward's choice of experts must be the reference's. A logit's tolerance is the half
bfloat16 unit in the last place at its magnitude plus its accumulation tolerance, 2^-16 times the sum of
|hidden_states x weight| over the channels; a row is ambiguous unless each chosen expert's logit minus its
tolerance exceeds each other expert's logit plus its tolerance. Rows whose 10th logit lies more than 80 below their
largest are redrawn too, so that the chosen probabilities stay normal float32 numbers, rows with a logit outside
[-400, 128] (the input domain), rows whose largest weight lies within 2^-16 of 1, rows with a chosen logit within
2^-18 times the sum of |hidden_states x weight| of a midpoint between two bfloat16 values (where the module's
rounding of the logit, which every weight of the row depends on, would follow the accumulation order), and steered
tokens whose 10 experts are not their top 10. Near a largest weight of 1 the gradient
at the largest weight, sum over the others of w_j (g_1 - g_j), is so much smaller than g_1 that w * (g - sum(g w))
evaluated in float32 cancels to an error of about the module's own bfloat16 rounding of the gradient, growing as
1 / (1 - largest weight).

Cases whose id ends in "_saturated" move one token in 32 (at least 1) toward 10 random experts' rows (a combination of
them less the common row's direction), so that those experts' logits lie up to a largest one between 96 and 127,
keeping their own spread, and another token in 32 likewise before moving it along the combination of the experts' rows
that lowers every logit alike, so that its largest logit lies between -127 and -96. The rows' largest logits so span
more than 192: exp overflows float32 past 88.7 and underflows about 103 below zero, so neither an unshifted softmax
nor one shifted by any single constant keeps every row in range; a shift per row by its maximum does, and so does one
by any other of its chosen logits (a row's 10th logit lies at most 80 below its largest, above), while the tokens'
weights (and so their gradients) stay spread over their experts. Cases whose id ends in "_collapsed" model a
router that has collapsed onto 4 experts: 4 random experts' rows also carry HOT_BOOSTS / |s| times the unit vector
along the shared component s, the residual stream's mean direction that every token carries, so those experts' logits
are raised by HOT_BOOSTS (1 + x / |s|) for every token, x the token's own part along s (about standard normal). The
forward task collapses it through an added component instead (16 v along a random unit vector v, read by the hot
rows); the backward concentrates the routing through the existing mean direction, without adding a shared component.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights) is what the routed
experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the residual-stream gradient at about 2^-20
per element (bfloat16 training without loss scaling, a token-mean loss) and expert outputs of order 0.5 over the
hidden channels, a root mean square of 2^-21 sqrt(hidden_size). Each draw takes a token-sum loss's magnitude instead,
2^12 times larger, with probability one half, decided by the seeded generator. Each token's row is scaled by exp(0.5
z) (tokens weigh differently in the loss) and its 10 values share a component (correlation 1/3 between two of them),
which the softmax's backward removes: only the differences between a token's 10 values reach the logits. One token in
8 on average is a confidently predicted token, whose row is a further 2^-20 smaller, so that no fixed float16 prescale
keeps both magnitudes in range. A saturated token's row is divided by 32 times its hidden state's root mean square, so
that its terms in grad_weight stay small beside the other tokens': the module's bfloat16 logits there (the chosen ones
of magnitude about 80 to 140) err by up to 0.25 (0.5 above 128), which moves those tokens' weights and gradients by
tens of percent. In cases whose id ends in "_hardtail" the last 256 tokens' rows are 16 times larger, so that
grad_weight's SQNR sees a reduction over the tokens that leaves out a short last block. Last, one token in 64 on
average (at least one) gets an exactly zero row, as tokens left out of the loss do."""
import torch

TOP_K = 10
CHANNEL_SPREAD = 0.145
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
SPIKE_EVERY = 32  # one token in SPIKE_EVERY, on average, is a spike token
MEAN_RATIO = 0.35  # norm of the shared component over the norm of a token's own part
COLUMN_SPREAD = 0.1
WIDE_COLUMN_EVERY = 7
WIDE_COLUMN_SCALE = 2.0
WIDE_COLUMN_SPREAD = 0.5
ROW_SPREAD = 0.154
LOGIT_STD = 2.0
COMMON_RATIO = 0.713  # norm of the common row over the median row norm
ACCUMULATION = 2.0 ** -16
MIDPOINT = 2.0 ** -18  # a chosen logit stays this many times sum |hidden_states x weight| from a bfloat16 midpoint
MAX_SPAN = 80.0
LOGIT_RANGE = (-400.0, 128.0)  # every logit of every row stays inside
ONE_HOT_MARGIN = 2.0 ** -16  # the largest weight stays at most 1 - ONE_HOT_MARGIN
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
SATURATED_GRAD = 32.0  # a saturated token's gradient row is divided by this times its hidden state's RMS
HOT_BOOSTS = (8.0, 9.0, 10.0, 11.0)
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_ELEMENT = 2.0 ** -21  # grad_out per element (2^-20) times an expert output's element (0.5)
TOKEN_SUM_SCALE = 2.0 ** 12
TOKEN_SUM_SHARE = 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
TINY_EVERY = 8  # one token in TINY_EVERY, on average, is confidently predicted
TINY_SCALE = 2.0 ** -20
STEER_LIFT = (1.0, 4.0)  # a steered token's 10 logits lie this far above its other experts' largest
ZERO_EVERY = 64  # one token in ZERO_EVERY, on average, gets an exactly zero gradient row
HARDTAIL_TOKENS = 256
HARDTAIL_SCALE = 16.0


def _steered_sets(experts, generator, device):
    """The 16 sets of TOP_K expert ids the steered tokens are moved onto (ascending ids in each row)."""
    blocks = [64 * block + torch.randperm(64, generator=generator, device=device)[:TOP_K]
              for block in range(experts // 64)]
    tail = [experts - 32 + torch.randperm(32, generator=generator, device=device)[:TOP_K]]
    runs = [torch.arange(start, start + TOP_K, device=device)
            for start in (0, experts - TOP_K, 59, 123, 251, 379)]
    edges = [torch.tensor([0, 63, 64, 127, 128, 255, 256, 447, 448, experts - 1], device=device)]
    return torch.stack(blocks + tail + runs + edges).sort(dim=-1).values


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _ambiguous(rows, weight, targets):
    """Whether each row (float64) has an ambiguous top-k choice, a k-th logit too far below its largest, a largest
    weight within ONE_HOT_MARGIN of 1, a chosen logit within MIDPOINT of a bfloat16 rounding midpoint, a logit outside
    LOGIT_RANGE or (rows whose targets are not -1) a top-k choice other than its targets."""
    logits = rows @ weight.T
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    tolerance = _half_ulp(logits.abs() + accumulation) + accumulation
    order = logits.argsort(dim=-1, descending=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    top = logits.gather(1, chosen)
    span = top[:, 0] - top[:, -1]
    # 1 - (largest weight) = rest / (1 + rest), rest = sum of exp(l_j - l_1) over the 2nd to k-th chosen logits.
    rest = (top[:, 1:] - top[:, :1]).exp().sum(dim=-1)
    # The distance of each chosen logit from the nearest midpoint between two bfloat16 values.
    magnitude = top.abs()
    unit = 2 * _half_ulp(magnitude)
    midpoint = ((magnitude / unit).frac() - 0.5).abs() * unit
    rounding = (midpoint <= accumulation.gather(1, chosen) * (MIDPOINT / ACCUMULATION)).any(dim=-1)
    missed = (targets[:, 0] >= 0) & (chosen.sort(dim=-1).values != targets).any(dim=-1)
    outside = (logits.amin(dim=-1) < LOGIT_RANGE[0]) | (logits.amax(dim=-1) > LOGIT_RANGE[1])
    return ((low <= high) | (span > MAX_SPAN) | (rest < ONE_HOT_MARGIN / (1 - ONE_HOT_MARGIN)) | rounding | missed
            | outside)


def _redraw_rows(states, weight, targets):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        bad.append(_ambiguous(rows, weight, targets[start:start + CHUNK]).nonzero().flatten() + start)
    return torch.cat(bad)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    scale = normal(hidden).mul_(CHANNEL_SPREAD).exp_()
    spike_channels = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    outliers = case["id"].endswith("_outliers")
    if outliers:  # the forward task's outlier channels, on every token
        scale[spike_channels] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    spike_values = (OUTLIER_SCALE * scale.median()
                    * torch.randint(0, 2, (OUTLIER_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1))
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
        rows = normal(count, hidden).mul_(scale)
        if not outliers:
            spikes = torch.rand(count, generator=generator, device=device) < 1 / SPIKE_EVERY
            rows[spikes.nonzero()[:, :1], spike_channels] = spike_values
        return rows.add_(mean)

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

    # The steered tokens and the experts each is moved onto (-1: not steered).
    rows_gram = (weight64 @ weight64.T).cpu()  # for the steered tokens
    sets = _steered_sets(experts, generator, device)
    free = (saturated == 0).nonzero().flatten()
    steered = free[torch.randperm(free.numel(), generator=generator, device=device)[:sets.shape[0]]]
    targets = torch.full((tokens, TOP_K), -1, dtype=torch.long, device=device)
    targets[steered] = sets[:steered.numel()]

    def lift(rows, chosen, target):
        """Move each row (float64) along its chosen experts' rows, less the common row's direction, so that their
        logits become target (solved in float64 on the CPU); the other logits move only by the cross terms."""
        logits = rows @ weight64.T
        basis = weight64[chosen]
        basis = basis - (basis @ common_unit).unsqueeze(-1) * common_unit
        gram = (basis @ basis.transpose(1, 2)).cpu()
        coefficients = torch.linalg.solve(gram, (target - logits.gather(1, chosen)).cpu().unsqueeze(-1))
        return rows + (coefficients.to(device).transpose(1, 2) @ basis).squeeze(1)

    def saturate(rows, lowered):
        """Move each row (float32) so that TOP_K random experts' logits lie up to SATURATED_LOGIT, keeping their own
        spread below their largest. Rows where lowered is set are then moved along shift, which lowers every logit
        alike, so that their largest lies in -SATURATED_LOGIT."""
        count = rows.shape[0]
        chosen = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)[:, :TOP_K]
        own = (rows.double() @ weight64.T).gather(1, chosen)
        low, high = SATURATED_LOGIT
        top = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        moved = lift(rows.double(), chosen, top + own - own.amax(dim=-1, keepdim=True))
        bottom = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        largest = (moved @ weight64.T).amax(dim=-1, keepdim=True)
        moved += torch.where(lowered.unsqueeze(-1), -(largest + bottom), 0.0) * shift
        return moved.float()

    def steer(rows, chosen):
        """Move each row (float32) so that its chosen experts' logits lie STEER_LIFT above its other experts'
        largest, leaving the other experts' logits as they are: the move is weight.T @ solve(weight @ weight.T, t),
        t the chosen experts' lifts and 0 elsewhere (solved in float64 on the CPU)."""
        logits = rows.double() @ weight64.T
        others = logits.scatter(1, chosen, -torch.inf).amax(dim=-1, keepdim=True)
        low, high = STEER_LIFT
        lift_by = low + (high - low) * torch.rand(chosen.shape, generator=generator, device=device,
                                                  dtype=torch.float64)
        lifts = torch.zeros_like(logits).scatter_(1, chosen, others + lift_by - logits.gather(1, chosen))
        moves = torch.linalg.solve(rows_gram, lifts.T.cpu()).to(device).T @ weight64
        return (rows.double() + moves).float()

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index] != 0
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot], saturated[index][hot] < 0)
        aimed = targets[index, 0] >= 0
        if bool(aimed.any()):
            rows[aimed] = steer(rows[aimed], targets[index][aimed])
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _redraw_rows(hidden_states, weight64, targets)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64, targets[bad])]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep an ambiguous top-{TOP_K} choice after {MAX_REDRAWS} redraws")

    # Root mean square GRAD_ELEMENT sqrt(hidden): E[exp(0.5 z)^2] = exp(0.5) and the shared and own parts add
    # variances.
    grad_rms = GRAD_ELEMENT * hidden ** 0.5
    if bool(torch.rand((), generator=generator, device=device) < TOKEN_SUM_SHARE):
        grad_rms *= TOKEN_SUM_SCALE
    token_scale = normal(tokens, 1).mul_(GRAD_TOKEN_SPREAD).exp_()
    tiny = torch.rand(tokens, 1, generator=generator, device=device) < 1 / TINY_EVERY
    token_scale = torch.where(tiny, token_scale * TINY_SCALE, token_scale)
    grad = normal(tokens, TOP_K).add_(normal(tokens, 1).mul_(GRAD_SHARED)).mul_(token_scale)
    grad *= grad_rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5
    lifted = saturated != 0
    if bool(lifted.any()):
        # A saturated token's terms in grad_weight small beside the other tokens'.
        grad[lifted] /= SATURATED_GRAD * hidden_states[lifted].float().square().mean(dim=-1, keepdim=True).sqrt()
    if case["id"].endswith("_hardtail"):
        # The last HARDTAIL_TOKENS tokens' rows HARDTAIL_SCALE times larger (a power of two: no rounding changes).
        grad[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    # Tokens left out of the loss: exactly zero rows, drawn after everything else.
    zero = torch.rand(tokens, generator=generator, device=device) < 1 / ZERO_EVERY
    zero[torch.randint(0, tokens, (1,), generator=generator, device=device)] = True
    grad[zero] = 0
    return {"hidden_states": hidden_states, "weight": weight, "grad_topk_weights": grad.to(torch.bfloat16)}
