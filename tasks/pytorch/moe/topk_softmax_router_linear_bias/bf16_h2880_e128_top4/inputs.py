"""Hidden states, gate weight and gate bias of GPT-OSS-120B's MoE router (GptOssTopKRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.15 z), z standard normal
(the spread of the trained norm weights), except 8 random outlier channels at 5 times the median scale (the trained
norm weights' largest value is 1.67 to 6.83 times their median in layers 5, 10, ..., 30), normalized to unit mean
square, plus a component shared by every token, of norm 0.35 sqrt(hidden_size) (11% of the power), along a random
direction with the same channel profile: the residual stream's mean direction after the norm. The experts' own rows
(below) are orthogonal to it.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part r_e.
r_e is normal, each column scaled by exp(0.18 z), except one column in 7 (chosen at random) scaled by 1.5 exp(0.5 z)
(the column norms of the trained mlp.router.weight in layers 5, 10, ..., 30: 5th, 95th, 99th and 99.9th percentiles
0.62 to 0.77, 1.48 to 2.51, 2.02 to 4.47 and 2.72 to 6.74 times their median), and each row by exp(0.17 z). It is scaled
so that a token's logits have a standard deviation of about 1.5 across the experts. m has the same column profile and a
norm of 0.045 times the median row norm, so that the mean row (m and the own rows' sample mean) is 0.1 times it, as in
the trained weights. bias is normal with mean -0.03 and standard deviation 0.3, a fifth of the logits' spread across the
experts, as the trained biases are beside the trained weights' logits on synthetic hidden states.

Rows of hidden_states whose top-4 choice is ambiguous are redrawn, because the module rounds the logits to bfloat16
(the product, and the bias added in its epilogue or after a second rounding), a kernel may not, and topk_ids is
compared exactly. A logit's tolerance is the half bfloat16 unit in the last place at the product's magnitude, the
half unit at the logit's, and its accumulation tolerance, 2^-16 times the sum of |hidden_states x weight| over the
channels; a row is ambiguous unless each chosen expert's logit minus its tolerance exceeds each other expert's logit
plus its tolerance. Rows are also redrawn while a chosen logit lies within its accumulation tolerance of the midpoint
between two bfloat16 values, so that a kernel that accumulates the product in float32 in another order and rounds the
logits to bfloat16 rounds the chosen ones as the module does, and while a row's 4th logit lies more than 80 below its
largest, so that the chosen weights stay normal float32 numbers.

Cases whose id ends in "_saturated" move one token in 32 (at least 1) toward 4 random experts' rows (a combination
of them less the common row's direction), so that those experts' logits lie up to a largest one between 96 and 127,
keeping their own spread, and another token in 32 likewise before moving it along the combination of the experts'
rows that lowers every logit alike, so that its largest logit lies between -127 and -96. The rows' largest logits so
span more than 192: exp overflows float32 past 88.7 and underflows about 103 below zero, so neither an unshifted
softmax nor one shifted by any single constant keeps every row in range; a shift per row by its maximum does, and so
does one by any other of its chosen logits (a row's 4th logit lies at most 80 below its largest, above), while the
tokens' weights stay spread over their experts. Cases whose id ends in "_collapsed" model a router that has
collapsed onto 4 experts: 4 random experts' rows also carry HOT_BOOSTS / |mean| times the unit vector along the
shared component, the residual stream's mean direction that every token carries, so those experts' logits are raised
by HOT_BOOSTS (1 + x / |mean|) for every token, x the token's own part along that direction (about standard normal).
"""
import torch

TOP_K = 4
CHANNEL_SPREAD = 0.15
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 5.0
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
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
HOT_BOOSTS = (3.5, 4.0, 4.5, 5.0)
BIAS_MEAN = -0.03
BIAS_STD = 0.3
CHUNK = 32768
MAX_REDRAWS = 100


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _near_midpoint(logits, accumulation):
    """Whether each logit (float64, nonzero) lies within accumulation of the midpoint between two bfloat16 values."""
    unit = 2 * _half_ulp(logits.abs())
    return (torch.remainder(logits.abs() / unit, 1.0) - 0.5).abs() * unit < accumulation


def _ambiguous(rows, weight, bias):
    """Whether each row (float64) has an ambiguous top-k choice, a k-th logit too far below its largest or a chosen
    logit whose bfloat16 rounding depends on the accumulation order."""
    product = rows @ weight.T
    logits = product + bias
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    first = _half_ulp(product.abs() + accumulation)
    tolerance = first + _half_ulp(logits.abs() + accumulation + first) + accumulation
    order = logits.argsort(dim=-1, descending=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    span = logits.gather(1, order[:, :1]) - logits.gather(1, order[:, TOP_K - 1:TOP_K])
    midpoint = _near_midpoint(logits.gather(1, chosen), accumulation.gather(1, chosen)).any(dim=-1)
    return (low <= high) | (span.squeeze(-1) > MAX_SPAN) | midpoint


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
    bias = normal(experts).mul_(BIAS_STD).add_(BIAS_MEAN).to(torch.bfloat16)
    bias64 = bias.double()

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
    return {"hidden_states": hidden_states, "weight": weight, "bias": bias}
