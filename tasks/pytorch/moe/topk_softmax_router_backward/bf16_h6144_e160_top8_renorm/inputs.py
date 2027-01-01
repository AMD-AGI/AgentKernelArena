"""Hidden states, gate weight and routing-weight gradient of Qwen3-Coder-480B-A35B's MoE router (Qwen3MoeTopKRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.06 z), z standard normal
(the spread of the trained norm weights), normalized to unit mean square, plus a component shared by every token, of
norm 0.35 sqrt(hidden_size) (11% of the power), along a random direction with the same channel profile: the residual
stream's mean direction after the norm. The experts' own rows (below) are orthogonal to it, so it moves all of a
token's logits alike (but the hot experts' of the "_collapsed" cases, below). One token in 32 on average is a spike
token: its values in 8 random channels, the same for every spike token, are 8 times the median channel scale with a
fixed sign per channel, so that the columns of grad_weight stay even. Cases whose id ends in "_outliers" have those 8
channels at 8 times the median scale on every token instead (before the normalization), and no spike tokens.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part r_e.
r_e is normal, each column scaled by exp(0.1 z), except one column in 14 (chosen at random) scaled by 2.5 exp(0.65
z) (the trained weights' column norms: 5th, 95th, 99th and 99.9th percentiles 0.85, 1.85, 5.1 and 9.5 times their
median), and each row by exp(0.134 z). It is scaled so that a token's logits have a standard deviation of about 1.5
across the experts. m has the same column profile and a norm of 0.754 times the median row norm, as in the trained
weights: it adds one value to all of a token's logits, which leaves the softmax unchanged but sets the logits'
magnitude, and so their bfloat16 rounding.

Rows of hidden_states whose top-8 choice is ambiguous are redrawn, because the module rounds the logits to bfloat16,
a kernel may not, and the backward's choice of experts must be the reference's. A logit's tolerance is the half
bfloat16 unit in the last place at its magnitude plus its accumulation tolerance, 2^-16 times the sum of
|hidden_states x weight| over the channels; a row is ambiguous unless each chosen expert's logit minus its
tolerance exceeds each other expert's logit plus its tolerance. Rows whose 8th logit lies more than 80 below their
largest are redrawn too, so that the chosen probabilities stay normal float32 numbers, and so are rows whose largest
weight lies within 2^-16 of 1: there the gradient at the largest weight, sum over the others of w_j (g_1 - g_j), is
so much smaller than g_1 that w * (g - sum(g w)) evaluated in float32 cancels to an error of about the module's own
bfloat16 rounding of the gradient, growing as 1 / (1 - largest weight).

Cases whose id ends in "_saturated" move one token in 32 (at least 1; never one of the last TAIL tokens) toward 8
random experts' rows (a combination of them less the common row's direction), so that those experts' logits lie up
to a largest one between 96 and 127, keeping their own spread, and another token in 32 likewise before moving it
along the combination of the experts' rows that lowers every logit alike, so that its largest logit lies between
-127 and -96. The rows' largest logits so span more than 192: exp overflows float32 past 88.7 and underflows about
103 below zero, so neither an unshifted softmax nor one shifted by any single constant keeps every row in range; a
shift per row by its maximum does, and so does one by any other of its chosen logits (a row's 8th logit lies at
most MAX_SPAN below its largest, above), while the tokens' weights (and so their gradients) stay spread over their
experts. Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: 4 random experts' rows
also carry HOT_BOOSTS / |s| times the unit vector along the shared component s, the residual stream's mean direction
that every token carries, so those experts' logits are raised by HOT_BOOSTS (1 + x / |s|) for every token, x the
token's own part along s (about standard normal).

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights) is what the routed
experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the residual-stream gradient at about 2^-20
per element (bfloat16 training without loss scaling, a token-mean loss) and expert outputs of order 0.5 over the
hidden channels, a root mean square of 2^-21 sqrt(hidden_size). Each draw takes a token-sum loss's magnitude instead,
2^12 times larger, with probability one half, decided by the seeded generator. Each token's row is scaled by exp(0.5
z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two of them),
which the softmax's backward removes: only the differences between a token's 8 values reach the logits. One token in 8
on average is a confidently predicted token, whose row is a further 2^-20 smaller. A saturated token's row is divided
by SATURATED_GRAD times its hidden state's root mean square: the module's bfloat16 logits there (the chosen ones of
magnitude about 80 to 140) err by up to 0.25 (0.5 above 128), which moves those tokens' weights and gradients by tens
of percent, so their terms are kept small beside the other tokens' while still carrying a measurable share of each
output. The last TAIL tokens' rows are constructed (drawn after the others, from the final hidden states):
g = a (-1)^slot / w over a token's 8 experts in ascending id, w its float64 weights, so that its gradient of the
chosen logits is +-a whatever its weights, a being TAIL_SCALE times a typical w g; in "_hardtail" cases the last
HARDTAIL tokens' rows, with HARDTAIL_SCALE. A defect confined to a case's last tokens so shows in every draw. Cases
whose id ends in "_global" take a token-mean loss's magnitude whatever the coin, times GLOBAL_SCALE (the loss averaged
over a global batch 64 times the micro-batch's tokens, as under data parallelism or gradient accumulation).
"""
import torch

TOP_K = 8
CHANNEL_SPREAD = 0.06
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
SPIKE_EVERY = 32  # one token in SPIKE_EVERY, on average, is a spike token
MEAN_RATIO = 0.35  # norm of the shared component over the norm of a token's own part
COLUMN_SPREAD = 0.1
WIDE_COLUMN_EVERY = 14
WIDE_COLUMN_SCALE = 2.5
WIDE_COLUMN_SPREAD = 0.65
ROW_SPREAD = 0.134
LOGIT_STD = 1.5
COMMON_RATIO = 0.754  # norm of the common row over the median row norm
ACCUMULATION = 2.0 ** -16
MAX_SPAN = 80.0
ONE_HOT_MARGIN = 2.0 ** -16  # the largest weight stays at most 1 - ONE_HOT_MARGIN
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
SATURATED_GRAD = 5.0  # a saturated token's gradient row is divided by this times its hidden state's RMS
HOT_BOOSTS = (4.5, 5.0, 5.5, 6.0)
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_ELEMENT = 2.0 ** -21  # grad_out per element (2^-20) times an expert output's element (0.5)
TOKEN_SUM_SCALE = 2.0 ** 12
TOKEN_SUM_SHARE = 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
TINY_EVERY = 8  # one token in TINY_EVERY, on average, is confidently predicted
TINY_SCALE = 2.0 ** -20
TAIL = 4  # the last TAIL tokens of every case carry constructed gradient rows (below), TAIL_SCALE times a typical one
TAIL_SCALE = 2.0
HARDTAIL = 256  # "_hardtail" cases: the last HARDTAIL tokens, HARDTAIL_SCALE times a typical one
HARDTAIL_SCALE = 16.0
GLOBAL_SCALE = 2.0 ** -6  # "_global" cases: a token-mean gradient over a global batch 64 times the micro-batch


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _ambiguous(rows, weight):
    """Whether each row (float64) has an ambiguous top-k choice, a k-th logit too far below its largest or a
    largest weight within ONE_HOT_MARGIN of 1."""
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
    return (low <= high) | (span > MAX_SPAN) | (rest < ONE_HOT_MARGIN / (1 - ONE_HOT_MARGIN))


def _redraw_rows(states, weight):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        bad.append(_ambiguous(states[start:start + CHUNK].double(), weight).nonzero().flatten() + start)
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
        saturated[-TAIL:] = 0  # the last tokens stay ordinary (their gradient rows are scaled up, below)
        # The combination of the experts' rows that moves every expert's logit by one: weight @ shift = 1.
        ones = torch.ones(experts, 1, dtype=torch.float64)
        shift = (weight64.T @ torch.linalg.solve((weight64 @ weight64.T).cpu(), ones).to(device)).squeeze(-1)

    def saturate(rows, lowered):
        """Move each row (float32) so that TOP_K random experts' logits lie up to SATURATED_LOGIT.

        The row gains a combination of those experts' rows, less the common row's direction, solved (in float64,
        on the CPU) so that their logits become a target in SATURATED_LOGIT plus their own spread below their
        largest; the other experts' logits move only by the rows' cross terms. Rows where lowered is set are then
        moved along shift, which lowers every logit alike, so that their largest lies in -SATURATED_LOGIT.
        """
        logits = rows.double() @ weight64.T
        count = rows.shape[0]
        chosen = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)[:, :TOP_K]
        own = logits.gather(1, chosen)
        low, high = SATURATED_LOGIT
        top = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        lift = top + own - own.amax(dim=-1, keepdim=True) - own
        unit = common_unit
        basis = weight64[chosen]
        basis = basis - (basis @ unit).unsqueeze(-1) * unit
        gram = (basis @ basis.transpose(1, 2)).cpu()
        coefficients = torch.linalg.solve(gram, lift.cpu().unsqueeze(-1)).to(device)
        moved = rows.double() + (coefficients.transpose(1, 2) @ basis).squeeze(1)
        bottom = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        largest = (moved @ weight64.T).amax(dim=-1, keepdim=True)
        moved += torch.where(lowered.unsqueeze(-1), -(largest + bottom), 0.0) * shift
        return moved.float()

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index] != 0
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot], saturated[index][hot] < 0)
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _redraw_rows(hidden_states, weight64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep an ambiguous top-{TOP_K} choice after {MAX_REDRAWS} redraws")

    # Root mean square GRAD_ELEMENT sqrt(hidden): E[exp(0.5 z)^2] = exp(0.5) and the shared and own parts add
    # variances.
    grad_rms = GRAD_ELEMENT * hidden ** 0.5
    token_sum = bool(torch.rand((), generator=generator, device=device) < TOKEN_SUM_SHARE)
    if token_sum:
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
    # The last tokens' rows are set so that each token's gradient of its 8 chosen logits is +-a, alternating in
    # ascending expert id, whatever its weights w (float64, as the reference's): g = a (-1)^slot / w. A defect confined
    # to the last tokens then shows in every draw. a is TAIL_SCALE times a typical w g (grad_rms / TOP_K) for the
    # last TAIL tokens, HARDTAIL_SCALE times it for the last HARDTAIL tokens of "_hardtail" cases.
    hardtail = case["id"].endswith("_hardtail")
    tail = min(tokens, HARDTAIL if hardtail else TAIL)
    logits = hidden_states[-tail:].double() @ weight64.T
    chosen = logits.gather(1, logits.topk(TOP_K, dim=-1).indices.sort(dim=-1).values)
    w = (chosen - chosen.amax(dim=-1, keepdim=True)).exp()
    w /= w.sum(dim=-1, keepdim=True)
    signs = torch.tensor([(-1.0) ** slot for slot in range(TOP_K)], dtype=torch.float64, device=device)
    grad[-tail:] = ((HARDTAIL_SCALE if hardtail else TAIL_SCALE) * grad_rms / TOP_K * signs / w).float()
    if case["id"].endswith("_global"):
        # A token-mean loss normalized over a global batch GLOBAL_SCALE^-1 times the micro-batch's tokens, whatever the
        # draw's coin: a power-of-two scale, so no rounding of a normal value changes.
        grad *= GLOBAL_SCALE / (TOKEN_SUM_SCALE if token_sum else 1.0)
    return {"hidden_states": hidden_states, "weight": weight, "grad_topk_weights": grad.to(torch.bfloat16)}
