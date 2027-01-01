"""Hidden states, gate weight, correction bias and routing-weight gradient of DeepSeek-V4-Pro's MoE router
(DeepseekV4TopKRouter), for its backward.

hidden_states is the post-attention RMS norm's output (DeepseekV4RMSNorm, bfloat16 output): a synthetic residual-stream
row (normal, each channel scaled by exp(0.3 z), z standard normal, 8 random outlier channels at 8 times the median
scale, plus a mean shared by every token of 0.25 times the rows' RMS) normalized to unit mean square and multiplied by a
norm weight 0.30 exp(0.024 z) (the medians over the checkpoint's sampled top-k layers of the trained
post_attention_layernorm weights' medians and of their standard deviations of ln w).

weight has the trained gates' shape: each expert's row is its own part (normal, columns scaled by exp(0.027 z), rows by
exp(0.17 z)) plus a common row of 0.35 times the median own-row norm with the same column profile, both orthogonal to
the hidden states' mean, and each expert's mean logit is set along that mean: -6 plus a popularity offset (normal with
standard deviation 0.03, and one expert in 20 more popular by 0.2 to 1.5). The own parts are scaled so that a token's
logits have a standard deviation of about 2 across the experts.

e_score_correction_bias is what DeepSeek's auxiliary-loss-free balancing learns for this router: from zero, 800 updates
bias += 0.001 sign(mean load - load) on the float64 routing of 65536 tokens drawn as above, then 7.5 (the median over
the top-k layers of the trained biases' median), added in float32. Cases whose id ends in "_early" add instead the
negative of a median token's 6th largest selection score, so that each row's selection scores take both signs; cases
whose id ends in "_highbias" add 48.5, the median of the last top-k layer's trained bias; cases whose id ends in
"_deepbias" map the learned values to -2^127 (1 + (max - value) / 2), from -2^127 (about -1.70e38) down, below every
finite top-k sentinel but float32's lowest values: every selection score equals its bias in float32, so the bias alone
chooses the same 6 experts for every token, experts 0 and n_experts - 1 taking the two largest learned values there.

In the _saturated and _deepbias cases the 6th and 7th largest biases are one float32 unit apart (the 6th rounded down to
an odd unit for a positive value, an even one for a negative value, so that clearing any low bit of either the raw or
the order-preserving bit pattern ties them), the 6th going to the higher expert id of the two in _saturated cases and to
the lower one in _deepbias cases; every smaller bias is lowered below the 7th where it is not already. Rows whose choice
the bias alone makes (the deep-tail and subnormal rows below, every _deepbias row) then tell the 6th from the 7th by
that unit alone.

Rows of hidden_states whose routing has a near tie between a chosen and an unchosen expert are redrawn: the module
rounds the logits, the softplus and the score to bfloat16, a kernel may round at none of these points, and topk_ids is
compared exactly. A score's tolerance is its largest change over the logit's interval (half a bfloat16 unit in the last
place of the logit + 2^-16 times the sum of |hidden_states x weight| over the channels, float32 accumulation in any
order), plus half a bfloat16 unit of the softplus carried through the square root, plus half a bfloat16 unit of the
score. A row is kept only if, for each chosen expert and each other expert, the chosen one's score minus its tolerance
plus its bias, rounded to float32, exceeds the other's score plus its tolerance plus its bias, rounded to float32:
rounding is monotone, so every implementation that adds the bias to a score within the tolerance in float32 or exactly
makes the same choice.

The first and the last token are pinned in every draw but the _deepbias ones, with no random numbers of their own: the
first token's row (else the next unsaturated row, in order, that routes without a near tie once moved) is moved so that
expert 0's logit is 12 and its other logits stay, the last token's likewise (rows taken from the end) for the last
expert, so those experts are chosen in every draw.

A post-norm token's norm is fixed by the norm weight, so the rows built here keep the norm of the token they start from:
their component in the gate's row space is solved for the target logits, and their component in the gate's null space is
shrunk to make room (where the target logits need more than that norm, the row is the solved component alone). Cases
whose id ends in "_saturated" give one token in 16 (at least 2, never the first or the last) two experts (two of the
half with the longest rows) a large logit each, the other logits unchanged: one between 92 and 108, where the softplus
is linear (exp overflows float32 past 88.7), and one between 14 and 90, across PyTorch's softplus threshold (it returns
x above 20); two share the token's weight, so that neither takes nearly all of it. Two further tokens of these cases
have their logits spread uniformly over -24 to -16 (before rounding to bfloat16), the score's exponential tail, and one
token in 64 more (at least 16), drawn after the other hidden-state rows, gets all its logits from the bfloat16 values
between -63 and -59 (steps of 0.25, uniformly): its scores are far below the float32 resolution of a selection score, so
the bias alone chooses its experts (the 6 largest biases). Drawn after every other input, one token in 256 more (at
least 4; tokens whose gradient row is neither zero nor 2^-20 smaller) gets all its logits from the bfloat16 values
-88.5, -88 and -87.5, where softplus and sigmoid (about exp(x)) are subnormal in bfloat16 and float32 while the scores
(about exp(x / 2)) are not. Cases whose id ends in "_collapsed" model a router that has collapsed onto four experts:
after the bias is learned, four random experts' mean logits rise by 6, 6.5, 7 and 7.5, so that most tokens choose them.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; bfloat16 like the
module's topk_weights) is what the routed experts' backward returns: with the residual-stream gradient at about 2^-20
per element (bfloat16 training without loss scaling, a token-mean loss) and expert outputs of order 0.5, a root mean
square of 2^-21 sqrt(hidden_size). Each token's row is scaled by exp(0.5 z) and its 6 values share a component. The
saturated tokens' rows are 16 times larger and the two exponential-tail rows' 2 times. The pinned tokens' rows are 0 but
at two slots, with no random numbers: 0.5 sqrt(n_tokens) times that root mean square at the pinned expert's slot and
-0.25 sqrt(n_tokens) times it at the other end of the row (slot 5 for the first token, slot 0 for the last). One token
in 8 on average is 2^-20 smaller (a confidently predicted token). Each draw takes, with probability one half (a coin
drawn after the gradient's other random numbers), a token-sum loss's magnitude instead, 2^12 times larger. Then one
token in 64 (at least one) gets an exactly zero row (a token left out of the loss). Neither the 2^-20 nor the zero rows
fall on a pinned, saturated, exponential-tail, deep-tail or subnormal token (the subnormal rows, drawn after them, take
tokens whose row is neither).
"""
import numpy as np
import torch
import torch.nn.functional as F

TOP_K = 6
CHANNEL_SPREAD = 0.3
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
MEAN_RATIO = 0.25
NORM_MEDIAN = 0.30
NORM_SPREAD = 0.024
COLUMN_SPREAD = 0.027
ROW_SPREAD = 0.17
COMMON_RATIO = 0.35
LOGIT_STD = 2.0
LOGIT_MEAN = -6.0
POPULARITY_STD = 0.03
POPULAR_EVERY = 20
POPULAR_OFFSETS = (0.2, 1.5)
BALANCE_TOKENS = 65536
BALANCE_STEPS = 800
BALANCE_RATE = 1.0e-3
BIAS_OFFSET = 7.5
HIGH_BIAS_OFFSET = 48.5
DEEP_BIAS = -(2.0 ** 127)
ACCUMULATION = 2.0 ** -16
PIN_LOGIT = 12.0
SATURATED_EVERY = 16
SATURATED_LOGIT = (92.0, 108.0)
LARGE_LOGIT = (14.0, 90.0)
SMALL_SCORE_TOKENS = 2
TAIL_LOGITS = (-24.0, -16.0)
DEEP_TAIL_LOGITS = (-63.0, -59.0)
DEEP_TAIL_STEP = 0.25  # the bfloat16 spacing from 32 to 64 in magnitude
DEEP_TAIL_EVERY = 64
DEEP_TAIL_MIN = 16
SUBNORMAL_LOGITS = (-88.5, -87.5)
SUBNORMAL_STEP = 0.5  # the bfloat16 spacing from 64 to 128 in magnitude
SUBNORMAL_EVERY = 256
SUBNORMAL_MIN = 4
HOT_LOGITS = (6.0, 6.5, 7.0, 7.5)
CHUNK = 32768
MAX_REDRAWS = 100
SATURATED_GRAD_SCALE = 16.0
TAIL_GRAD_SCALE = 2.0
PIN_GRADS = (0.5, -0.25)  # times sqrt(n_tokens) and the gradient's root mean square
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64


def _half_ulp(values):
    """Half a bfloat16 unit in the last place at |values|, taken one binade up within 1.6% of the next one."""
    magnitude = (values.abs() * (1 + 2.0 ** -6)).clamp(min=2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(magnitude)) - 8)


def _tolerance(logits, accumulation):
    """How far a correct implementation's score may lie from the exact one, and the exact score: the score's largest
    change over the logit's interval, plus the softplus's and the score's own roundings (module docstring)."""
    softplus = F.softplus(logits)
    scores = softplus.sqrt()
    reach = _half_ulp(logits) + accumulation
    moved = torch.maximum(F.softplus(logits + reach).sqrt() - scores, scores - F.softplus(logits - reach).sqrt())
    positive = scores > 0
    safe = torch.where(positive, scores, torch.ones_like(scores))
    carried = torch.where(positive, _half_ulp(softplus) / (2 * safe), torch.zeros_like(scores))
    return moved + carried + _half_ulp(scores), scores


def _tied(logits, accumulation, bias):
    """Whether, in each row, some chosen expert's lowest selection score fails to exceed some other expert's highest,
    both rounded to float32 (module docstring)."""
    tolerance, scores = _tolerance(logits, accumulation)
    order = (scores + bias).argsort(dim=-1, descending=True)
    low = ((scores - tolerance) + bias).float().gather(1, order[:, :TOP_K]).amin(dim=-1)
    high = ((scores + tolerance) + bias).float().gather(1, order[:, TOP_K:]).amax(dim=-1)
    return low <= high


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        logits = rows @ weight.T
        accumulation = ACCUMULATION * (rows.abs().float() @ weight.abs().float().T).double()
        bad.append(_tied(logits, accumulation, bias).nonzero().flatten() + start)
    return torch.cat(bad)


def _one_unit_boundary(bias, higher_id_sixth):
    """bias (float32) with its 6th and 7th largest values one float32 unit apart and every smaller one below them
    (module docstring)."""
    values = bias.cpu().numpy().astype(np.float32)
    order = sorted(range(values.size), key=lambda e: (-float(values[e]), e))
    pair = sorted(order[TOP_K - 1:TOP_K + 1])
    sixth, seventh = (pair[1], pair[0]) if higher_id_sixth else (pair[0], pair[1])
    bits = values[order[TOP_K - 1]:order[TOP_K - 1] + 1].copy().view(np.int32)
    value = bits.view(np.float32)[0]
    if (value > 0) == (bits[0] % 2 == 0):
        bits += -1 if value > 0 else 1  # one unit down, to an odd unit above zero or an even one below it
    while bits.view(np.float32)[0] >= values[order[TOP_K - 2]]:
        bits += -2 if value > 0 else 2  # strictly below the 5th largest
    value = bits.view(np.float32)[0]
    below = bits + (-1 if value > 0 else 1)
    lower = below.view(np.float32)[0]
    values[sixth], values[seventh] = value, lower
    rest = np.array(order[TOP_K + 1:])
    values[rest] = np.minimum(values[rest], np.nextafter(lower, np.float32(-np.inf)))
    return torch.from_numpy(values).to(bias.device)


def make_inputs(case, inputs, generator, device):
    return _draw(case, generator, device)


def _draw(case, generator, device):
    """Every input (module docstring)."""
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    def uniform(count, low, high):
        return low + (high - low) * torch.rand(count, generator=generator, device=device, dtype=torch.float64)

    scale = normal(hidden).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = (
        OUTLIER_SCALE * scale.median())
    scale /= scale.square().mean().sqrt()
    mean = normal(hidden)
    mean *= MEAN_RATIO * hidden ** 0.5 / mean.norm()
    norm_weight = NORM_MEDIAN * normal(hidden).mul_(NORM_SPREAD).exp_()

    def draw(count):
        """Post-norm hidden states (float32): residual rows normalized to unit mean square, times the norm weight."""
        rows = normal(count, hidden).mul_(scale).add_(mean)
        rows *= torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + 1e-6)
        return rows * norm_weight

    calibration = torch.cat([draw(CHUNK) for _ in range(BALANCE_TOKENS // CHUNK)]).to(torch.bfloat16).double()
    center = calibration.mean(dim=0)
    along = center / center.square().sum()  # a row component along it adds its coefficient to every logit

    columns = normal(hidden, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    own = normal(experts, hidden, dtype=torch.float64) * columns
    own *= normal(experts, 1, dtype=torch.float64).mul_(ROW_SPREAD).exp_()
    own -= (own @ center).unsqueeze(-1) * along
    own *= LOGIT_STD / (calibration @ own.T).std(dim=-1).mean()
    common = normal(hidden, dtype=torch.float64) * columns
    common -= (common @ center) * along
    common *= COMMON_RATIO * own.norm(dim=1).median() / common.norm()
    offsets = POPULARITY_STD * normal(experts, dtype=torch.float64)
    popular = torch.randperm(experts, generator=generator, device=device)[:max(1, experts // POPULAR_EVERY)]
    offsets[popular] += uniform(popular.numel(), *POPULAR_OFFSETS)
    weight64 = own + common + (LOGIT_MEAN + offsets).unsqueeze(-1) * along
    weight = weight64.to(torch.bfloat16)

    # Auxiliary-loss-free balancing (DeepSeek-V3, kept by V4): nudge each expert's bias against its load.
    # In float64: a float32 choice has exact ties, which the GPU top-k breaks in no fixed order.
    scores = F.softplus(calibration @ weight.double().T).sqrt()
    bias = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        chosen = (scores + bias).topk(TOP_K, dim=-1).indices
        load = torch.bincount(chosen.flatten(), minlength=experts).double()
        bias += BALANCE_RATE * torch.sign(load.mean() - load)
    # A median token's 6th largest selection score with the learned bias: _early cases take it as the offset's negative.
    sixth = float((scores + bias).topk(TOP_K, dim=-1).values[:, -1].median())
    del calibration, scores
    learned = bias
    if case["id"].endswith("_early"):
        offset = -sixth
    elif case["id"].endswith("_highbias"):
        offset = HIGH_BIAS_OFFSET
    else:
        offset = BIAS_OFFSET

    if case["id"].endswith("_collapsed"):
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        raised = torch.tensor(HOT_LOGITS, dtype=torch.float64, device=device).unsqueeze(-1) * along
        weight = (weight64 + torch.zeros_like(weight64).index_add_(0, hot, raised)).to(torch.bfloat16)
    weight64 = weight.double()
    solve = weight64.T @ torch.linalg.inv(weight64 @ weight64.T)  # the least-norm row with given logits: solve @ logits

    def with_logits(rows, logits):
        """rows (float32) moved to the given logits (float64), keeping each row's norm."""
        rows = rows.double()
        norm = rows.norm(dim=-1, keepdim=True)
        part = logits @ solve.T
        null = rows - (rows @ weight64.T) @ solve.T
        room = (norm.square() - part.square().sum(dim=-1, keepdim=True)).clamp(min=0).sqrt()
        return (part + null * room / null.norm(dim=-1, keepdim=True)).float()

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)  # never the pinned tokens
        saturated[order[:count]] = True
        small_scores = order[count:count + SMALL_SCORE_TOKENS]
    # The learned biases repeat values across experts (multiples of BALANCE_RATE), as the trained ones do.
    if case["id"].endswith("_deepbias"):
        # The learned values, experts 0 and experts - 1 given the two largest, mapped below -2^127.
        ranked = sorted(range(experts), key=lambda e: (-float(learned[e]), e))
        ranked = [0, experts - 1] + [e for e in ranked if e not in (0, experts - 1)]
        values = learned.sort(descending=True).values
        placed = torch.empty_like(learned)
        placed[torch.tensor(ranked, device=device)] = values
        bias = _one_unit_boundary((DEEP_BIAS * (1 + (values[0] - placed) / 2)).float(), higher_id_sixth=False)
    else:
        bias = (learned + offset).float()
        if small_scores is not None:
            bias = _one_unit_boundary(bias, higher_id_sixth=True)
    bias64 = bias.double()

    # Experts whose rows are long enough to reach SATURATED_LOGIT within a post-norm token's norm.
    reach = (weight64.norm(dim=1) >= weight64.norm(dim=1).median()).nonzero().flatten()

    bounds = torch.tensor([SATURATED_LOGIT, LARGE_LOGIT], dtype=torch.float64, device=device)

    def saturate(rows):
        """Give each row (float32) two random experts of reach, the first with a logit in SATURATED_LOGIT and the
        second in LARGE_LOGIT."""
        logits = rows.double() @ weight64.T
        keys = torch.rand(rows.shape[0], reach.numel(), generator=generator, device=device, dtype=torch.float64)
        expert = reach[keys.argsort(dim=-1)[:, :2]]
        low, high = bounds[:, 0], bounds[:, 1]
        logits.scatter_(1, expert, low + (high - low) * uniform(2 * rows.shape[0], 0.0, 1.0).view(-1, 2))
        return with_logits(rows, logits)

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index]
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot])
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _near_ties(hidden_states, weight64, bias64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")

    # The pinned tokens: no random numbers, so that every other element of the draw stays as drawn.
    # The deep bias puts experts 0 and experts - 1 among its 6 largest, so _deepbias cases need no pinned token.
    pins = () if case["id"].endswith("_deepbias") else (
        (0, 0, range(tokens)), (tokens - 1, experts - 1, range(tokens - 1, -1, -1)))
    for token, expert, candidates in pins:
        for source in candidates:
            if bool(saturated[source]):
                continue
            row = hidden_states[source:source + 1].float()
            logits = row.double() @ weight64.T
            logits[0, expert] = PIN_LOGIT
            pinned = with_logits(row, logits).to(torch.bfloat16)
            if not _near_ties(pinned, weight64, bias64).numel():
                hidden_states[token] = pinned[0]
                break
        else:
            raise RuntimeError(f"no row routes without a near tie once pinned to expert {expert}")

    constructed = saturated.clone()
    constructed[0] = constructed[-1] = True
    if small_scores is not None:
        # The exponential-tail rows: logits spread over TAIL_LOGITS, so that the chosen experts' weights follow the
        # ratios of their tail scores (equal logits would give equal weights whatever the scores).
        for _ in range(MAX_REDRAWS):
            logits = uniform(SMALL_SCORE_TOKENS * experts, *TAIL_LOGITS).view(SMALL_SCORE_TOKENS, experts)
            tail_rows = with_logits(draw(SMALL_SCORE_TOKENS), logits).to(torch.bfloat16)
            if not _near_ties(tail_rows, weight64, bias64).numel():
                break
        else:
            raise RuntimeError(f"the exponential-tail rows keep a near tie after {MAX_REDRAWS} draws")
        hidden_states[small_scores] = tail_rows
        # The deep-tail rows, drawn after the other hidden-state rows: one token in DEEP_TAIL_EVERY (at least
        # DEEP_TAIL_MIN) gets all its logits drawn from the bfloat16 values in DEEP_TAIL_LOGITS.
        start = count + SMALL_SCORE_TOKENS
        deep = order[start:start + max(DEEP_TAIL_MIN, tokens // DEEP_TAIL_EVERY)]
        steps = round((DEEP_TAIL_LOGITS[1] - DEEP_TAIL_LOGITS[0]) / DEEP_TAIL_STEP) + 1
        logits = DEEP_TAIL_LOGITS[0] + DEEP_TAIL_STEP * torch.randint(
            steps, (deep.numel(), experts), generator=generator, device=device, dtype=torch.float64)
        deep_rows = with_logits(draw(deep.numel()), logits).to(torch.bfloat16)
        if _near_ties(deep_rows, weight64, bias64).numel():
            raise RuntimeError("a deep-tail row has a near tie")
        hidden_states[deep] = deep_rows
        constructed[small_scores] = True
        constructed[deep] = True

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = normal(tokens, 1).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = normal(tokens, TOP_K) + GRAD_SHARED * normal(tokens, 1)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    grad[saturated] *= SATURATED_GRAD_SCALE
    if small_scores is not None:
        grad[small_scores] *= TAIL_GRAD_SCALE
    confident = (torch.rand(tokens, generator=generator, device=device, dtype=torch.float64) < 1 / CONFIDENT_EVERY)
    grad[confident & ~constructed] *= CONFIDENT_SCALE
    # The pinned tokens' rows: their pinned expert's slot and the other end of the row, no random numbers.
    pin = tokens ** 0.5 * rms
    grad[0] = 0
    grad[0, 0], grad[0, TOP_K - 1] = PIN_GRADS[0] * pin, PIN_GRADS[1] * pin
    grad[-1] = 0
    grad[-1, TOP_K - 1], grad[-1, 0] = PIN_GRADS[0] * pin, PIN_GRADS[1] * pin
    # The loss's reduction, a fair coin: a token-sum loss's magnitude or a token-mean's.
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad *= TOKEN_SUM_SCALE
    # Tokens left out of the loss, drawn after the coin: exactly zero rows.
    free = (~constructed).nonzero().flatten()
    zero = free[torch.randperm(free.numel(), generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]]
    grad[zero] = 0
    if small_scores is not None:
        # The subnormal rows, drawn after everything else: one token in SUBNORMAL_EVERY (at least SUBNORMAL_MIN), the
        # next in the saturated cases' order after the deep-tail rows whose gradient row is neither zero nor 2^-20
        # smaller, gets all its logits from the bfloat16 values in SUBNORMAL_LOGITS (softplus and sigmoid subnormal).
        quiet = torch.zeros(tokens, dtype=torch.bool, device=device)
        quiet[zero] = True
        quiet |= confident
        rest = order[start + deep.numel():]
        sub = rest[~quiet[rest]][:max(SUBNORMAL_MIN, tokens // SUBNORMAL_EVERY)]
        steps = round((SUBNORMAL_LOGITS[1] - SUBNORMAL_LOGITS[0]) / SUBNORMAL_STEP) + 1
        logits = SUBNORMAL_LOGITS[0] + SUBNORMAL_STEP * torch.randint(
            steps, (sub.numel(), experts), generator=generator, device=device, dtype=torch.float64)
        sub_rows = with_logits(draw(sub.numel()), logits).to(torch.bfloat16)
        if _near_ties(sub_rows, weight64, bias64).numel():
            raise RuntimeError("a subnormal row has a near tie")
        hidden_states[sub] = sub_rows
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad.to(torch.bfloat16)}
