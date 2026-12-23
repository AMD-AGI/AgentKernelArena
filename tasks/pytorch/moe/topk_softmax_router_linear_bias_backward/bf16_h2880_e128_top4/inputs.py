"""Hidden states, gate weight, gate bias and routing-weight gradient of GPT-OSS-120B's MoE router (GptOssTopKRouter).

hidden_states, weight and bias follow the forward operator's inputs, except that token-sparse spikes take the place of
persistent outlier channels, nearly one-hot rows are redrawn and the collapsed router has 2 hot experts (below).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.15 z), z standard normal
(the trained norm weights' log spread, (ln P90 - ln P10 of |w|) / 2.563, is 0.13 to 0.43 in layers 5, 10, ..., 30),
normalized to unit mean square, plus a component shared by every token, of norm 0.35 sqrt(hidden_size) (11% of the
power), along a random direction with the same channel profile: the residual stream's mean direction after the norm. The
experts' own rows (below) are orthogonal to it (but the hot experts' of the "_collapsed" cases, below). One token in 32
on average is a spike token: its values in 8 random channels, the same for every spike token, are 5 times the median
channel scale (the trained norm weights' largest value is 1.67 to 6.83 times their median in layers 5, 10, ..., 30) with
a fixed sign per channel, so that the columns of grad_weight stay even. Cases whose id ends in "_outliers" keep the
forward task's persistent outlier channels instead: those 8 channels at 5 times the median scale on every token (before
the normalization), and no spike tokens.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part r_e.
r_e is normal, each column scaled by exp(0.18 z), except one column in 7 (chosen at random) scaled by 1.5 exp(0.5 z)
(the trained weights' column norms in layers 5, 10, ..., 30: 5th, 95th, 99th and 99.9th percentiles 0.62 to 0.77, 1.48
to 2.51, 2.02 to 4.47 and 2.72 to 6.74 times their median), and each row by exp(0.17 z). It is scaled so that a token's
logits have a standard deviation of about 1.5 across the experts. m has the same column profile and a norm of 0.045
times the median row norm, so that the mean row (m and the own rows' sample mean) is about 0.1 times it (0.06 to 0.12 in
the trained weights' layers 5, 10, ..., 30). bias is normal with mean -0.03 and standard deviation 0.3, a fifth of the
logits' spread across the experts, as the trained biases are beside the trained weights' logits on synthetic hidden
states.

Rows of hidden_states whose top-4 choice is ambiguous are redrawn, because the module rounds the logits to bfloat16
(the product, and the bias added in its epilogue or after a second rounding), a kernel may not, and the backward's
choice of experts must be the reference's. A logit's tolerance is the half bfloat16 unit in the last place at the
product's magnitude, the half unit at the logit's, and its accumulation tolerance, 2^-16 times the sum of
|hidden_states x weight| over the channels; a row is ambiguous unless each chosen expert's logit minus its tolerance
exceeds each other expert's logit plus its tolerance. Rows are also redrawn while a chosen logit lies within its
accumulation tolerance of the midpoint between two bfloat16 values (so that a kernel that accumulates the product in
another order and rounds the logits to bfloat16 rounds them as the module does), while a row's 4th logit lies more
than 80 below its largest, so that the chosen weights stay normal float32 numbers, and while a row's largest weight
lies within 2^-16 of 1: there the gradient at the largest weight, sum over the others of w_j (g_1 - g_j), is so much
smaller than g_1 that w * (g - sum(g w)) evaluated in float32 cancels to an error of about a bfloat16 rounding of the
gradient, growing as 1 / (1 - largest weight).

Cases whose id ends in "_saturated" move one token in 32 (at least 1) toward 4 random experts' rows (a combination of
them less the common row's direction), so that those experts' logits lie up to a largest one between 96 and 127,
keeping their own spread, and another token in 32 likewise before moving it along the combination of the experts' rows
that lowers every logit alike, so that its largest logit lies between -127 and -96. The rows' largest logits so span
more than 192: exp overflows float32 past 88.7 and underflows about 103 below zero, so neither an unshifted softmax
nor one shifted by any single constant keeps every row in range; a shift per row by its maximum does, and so does one
by any other of its chosen logits (a row's 4th logit lies at most 80 below its largest, above). The tokens' weights
(and so their gradients) stay spread over their experts. Cases whose id ends in "_collapsed" model a router that has
collapsed onto 2 experts: 2 random experts' rows also carry HOT_BOOSTS / |s| times the unit vector along the shared
component s, the residual stream's mean direction that every token carries, so those experts' logits are raised by
HOT_BOOSTS (1 + x / |s|) for every token, x the token's own part along s (about standard normal).

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights) is what the routed
experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the residual-stream gradient at about 2^-20
per element (bfloat16 training without loss scaling, a token-mean loss) and expert outputs of order 0.5 over the
hidden channels, a root mean square of 2^-21 sqrt(hidden_size). Each draw takes a token-sum loss's magnitude instead,
2^12 times larger, with probability one half, decided by the seeded generator. Each token's row is scaled by exp(0.5
z) (tokens weigh differently in the loss) and its 4 values share a component (correlation 1/3 between two of them),
which the softmax's backward removes: only the differences between a token's 4 values reach the logits. One token in 8
on average is a confidently predicted token, whose row is a further 2^-20 smaller (such rows carry a negligible share of
every output's energy). A saturated token's row is divided by 8 times its hidden state's root mean square, so
that its terms in grad_weight stay small beside the other tokens': the module's bfloat16 logits there (the chosen ones
of magnitude about 80 to 140) err by up to 0.25 (0.5 above 128), which moves those tokens' weights and gradients by
tens of percent. The last TAIL tokens' rows are a fixed pattern, (+1, -1, +1, -1) times TAIL_SCALE times the root mean
square times sqrt(max(1, tokens / TAIL_UNIT)), never confidently predicted nor saturated, so that each holds about the
same share of grad_weight and grad_bias at every size and a wrong or missing end of the token axis shows in every
output's SQNR. One token in ZERO_EVERY (at least one, off the saturated and the last TAIL tokens) is left out of the
loss: its row is exactly zero. Last, a draw with the token-mean magnitude is scaled by 2^-j, j drawn uniformly from 0 to
MEAN_SCALE_STEPS - 1, as the global batch and gradient accumulation shrink a token-mean loss's gradient: a power of two
changes no rounding of a normal bfloat16 or float32 value, while float16 intermediates lose bits at the smaller
scales."""
import torch

TOP_K = 4
CHANNEL_SPREAD = 0.15
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 5.0
SPIKE_EVERY = 32  # one token in SPIKE_EVERY, on average, is a spike token
MEAN_RATIO = 0.35  # norm of the shared component over the norm of a token's own part
COLUMN_SPREAD = 0.18
WIDE_COLUMN_EVERY = 7
WIDE_COLUMN_SCALE = 1.5
WIDE_COLUMN_SPREAD = 0.5
ROW_SPREAD = 0.17
LOGIT_STD = 1.5
COMMON_RATIO = 0.045  # norm of the common row over the median row norm
ACCUMULATION = 2.0 ** -16
MAX_SPAN = 80.0
ONE_HOT_MARGIN = 2.0 ** -16  # the largest weight stays at most 1 - ONE_HOT_MARGIN
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
SATURATED_GRAD = 8.0  # a saturated token's gradient row is divided by this times its hidden state's RMS
HOT_BOOSTS = (3.5, 4.0)
BIAS_MEAN = -0.03
BIAS_STD = 0.3
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_ELEMENT = 2.0 ** -21  # grad_out per element (2^-20) times an expert output's element (0.5)
TOKEN_SUM_SCALE = 2.0 ** 12
TOKEN_SUM_SHARE = 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
TINY_EVERY = 8  # one token in TINY_EVERY, on average, is confidently predicted
TINY_SCALE = 2.0 ** -20
TAIL = 4  # the last TAIL tokens' rows: a fixed pattern, TAIL_SCALE x sqrt(max(1, tokens / TAIL_UNIT)) x the RMS
TAIL_SCALE = 2.0
TAIL_UNIT = 128
ZERO_EVERY = 1024  # one token in ZERO_EVERY (at least one) is left out of the loss: an exactly zero row
MEAN_SCALE_STEPS = 7  # a token-mean draw's gradient is further scaled by 2^-j, j uniform in 0 .. MEAN_SCALE_STEPS - 1


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _near_midpoint(logits, accumulation):
    """Whether each logit (float64, nonzero) lies within accumulation of the midpoint between two bfloat16 values."""
    unit = 2 * _half_ulp(logits.abs())
    return (torch.remainder(logits.abs() / unit, 1.0) - 0.5).abs() * unit < accumulation


def _ambiguous(rows, weight, bias):
    """Whether each row (float64) has an ambiguous top-k choice, a k-th logit too far below its largest, a largest
    weight within ONE_HOT_MARGIN of 1 or a chosen logit whose bfloat16 rounding depends on the accumulation order."""
    product = rows @ weight.T
    logits = product + bias
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    first = _half_ulp(product.abs() + accumulation)
    tolerance = first + _half_ulp(logits.abs() + accumulation + first) + accumulation
    order = logits.argsort(dim=-1, descending=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    top = logits.gather(1, chosen)
    span = top[:, 0] - top[:, -1]
    # 1 - (largest weight) = rest / (1 + rest), rest = sum of exp(l_j - l_1) over the 2nd to k-th chosen logits.
    rest = (top[:, 1:] - top[:, :1]).exp().sum(dim=-1)
    midpoint = _near_midpoint(top, accumulation.gather(1, chosen)).any(dim=-1)
    return (low <= high) | (span > MAX_SPAN) | (rest < ONE_HOT_MARGIN / (1 - ONE_HOT_MARGIN)) | midpoint


def _redraw_rows(states, weight, bias):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        bad.append(_ambiguous(states[start:start + CHUNK].double(), weight, bias).nonzero().flatten() + start)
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
    bias = normal(experts).mul_(BIAS_STD).add_(BIAS_MEAN).to(torch.bfloat16)
    bias64 = bias.double()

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
        picked = torch.randperm(tokens - TAIL, generator=generator, device=device)[:count]
        saturated[picked[:(count + 1) // 2]] = 1
        saturated[picked[(count + 1) // 2:]] = -1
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
        logits = rows.double() @ weight64.T + bias64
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
        largest = (moved @ weight64.T + bias64).amax(dim=-1, keepdim=True)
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
    bad = _redraw_rows(hidden_states, weight64, bias64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64, bias64)]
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
    # The last TAIL tokens: a fixed alternating row of TAIL_SCALE times the root mean square times sqrt(tokens /
    # TAIL_UNIT) (never below it), so that each holds about the same share of the weight gradients at every size.
    pattern = torch.tensor([1.0, -1.0] * (TOP_K // 2), device=device)
    grad[-TAIL:] = pattern * (TAIL_SCALE * grad_rms * max(1.0, tokens / TAIL_UNIT) ** 0.5)
    lifted = saturated != 0
    if bool(lifted.any()):
        # A saturated token's terms in grad_weight small beside the other tokens'.
        grad[lifted] /= SATURATED_GRAD * hidden_states[lifted].float().square().mean(dim=-1, keepdim=True).sqrt()
    # Tokens left out of the loss: exactly zero rows, drawn last, off the saturated and the last TAIL tokens.
    candidates = (~lifted[:-TAIL]).nonzero().flatten()
    zero = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]]
    grad[zero] = 0.0
    if not token_sum:
        # A token-mean loss's gradient shrinks with the global batch and the accumulation steps: a power of two per
        # draw, drawn last, so that every other value is the one a draw without it has, times that exact factor.
        grad *= 2.0 ** -int(torch.randint(0, MEAN_SCALE_STEPS, (), generator=generator, device=device))
    return {"hidden_states": hidden_states, "weight": weight, "bias": bias,
            "grad_topk_weights": grad.to(torch.bfloat16)}
