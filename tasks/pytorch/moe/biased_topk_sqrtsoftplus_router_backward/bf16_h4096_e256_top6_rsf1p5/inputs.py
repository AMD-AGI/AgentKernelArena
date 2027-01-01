"""Hidden states, gate weight, correction bias and routing-weight gradient of DeepSeek-V4-Flash's MoE router
(DeepseekV4TopKRouter), for its backward. The hidden states, weight and bias are drawn as for the router's forward,
except that a saturated token raises two experts and that the built tokens sit before the edge tokens (below).

hidden_states is the post-attention RMS norm's output (DeepseekV4RMSNorm, bfloat16 output): a synthetic residual-stream
row (normal, each channel scaled by exp(0.3 z), z standard normal, 8 random outlier channels at 8 times the median
scale, plus a mean shared by every token of 0.25 times the rows' RMS) normalized to unit mean square and multiplied by
a norm weight 0.43 exp(0.031 z) (the medians over the checkpoint's sampled top-k layers of the trained
post_attention_layernorm weights' medians and of their standard deviations of ln w).

weight has the trained gates' shape: each expert's row is its own part (normal, columns scaled by exp(0.03 z), rows by
exp(0.14 z)) plus a common row of 0.40 times the median own-row norm with the same column profile, both orthogonal to
the hidden states' mean, and each expert's mean logit is set along that mean: -6 plus a popularity offset (normal with
standard deviation 0.03, and one expert in 20 more popular by 0.2 to 1.5). The own parts are scaled so that a token's
logits have a standard deviation of about 2 across the experts.

e_score_correction_bias is what DeepSeek's auxiliary-loss-free balancing learns for this router: from zero, 800 updates
bias += 0.001 sign(mean load - load) on the float64 routing of 65536 tokens drawn as above, then 11.1 (the median over
the top-k layers of the trained biases' median), added in float32. The learned values repeat across experts
(multiples of 0.001), so rows have exact ties among their chosen experts. The case id's suffix selects the offset:
"_early" adds the negative of a median token's 6th largest selection score instead, so that the selection scores take
both signs (a stress of sign handling, not a training regime: the trained biases are positive); "_highbias" adds 27.5,
the median of the last top-k layer's trained bias, one float32 binade higher; "_deepbias" maps the learned values to
-2^127 (1 + (max - value) / 2), from -2^127 (about -1.70e38) down, below every finite top-k sentinel but float32's
lowest values: every selection score equals its bias in float32, so the bias alone chooses the same 6 experts for every
token, and experts 0 and n_experts - 1 take the two largest learned values there.

In the _saturated and _deepbias cases the 6th and 7th largest biases are one float32 unit apart (the 6th rounded down
to an odd unit for a positive value, an even one for a negative value, so that clearing any low bit of either the raw
or the order-preserving bit pattern ties them), the 6th going to the higher expert id of the two in _saturated cases
and to the lower one in _deepbias cases; every smaller bias is lowered below the 7th where it is not already. Rows
whose choice the bias alone makes (the deep-tail rows below, every _deepbias row) then tell the 6th from the 7th by
that unit alone.

Rows of hidden_states whose routing has a near tie between a chosen and an unchosen expert are redrawn: the module
rounds the logits, the softplus and the score to bfloat16, a kernel may round at none of these points, and the backward
recomputes the choice. A score's tolerance is its largest change over the logit's interval (half a bfloat16 unit in the
last place of the logit + 2^-16 times the sum of |hidden_states x weight| over the channels, float32 accumulation in
any order), plus half a bfloat16 unit of the softplus carried through the square root, plus half a bfloat16 unit of
the score. A row is kept only if, for each chosen expert and each other expert, the chosen one's score minus its
tolerance plus its bias, rounded to float32, exceeds the other's score plus its tolerance plus its bias, rounded to
float32: rounding is monotone, so every implementation that adds the bias to a score within the tolerance in float32
or exactly makes the same choice.

The first token is moved to a logit of 8 at expert 0, the last token to a logit of 8 at expert n_experts - 1 (their
other logits unchanged), so that those experts are chosen in every draw (_deepbias cases choose them by the bias). A
_deepbias row is also redrawn while its largest chosen score exceeds 0.6 of the 6 chosen scores' sum: the bias alone
chooses there, whatever the scores, and a dominant score makes the renormalization's backward cancel. A post-norm
token's norm is fixed by the norm weight, so every moved or built row keeps the norm of the token it starts from: its
component in the gate's row space is solved for the target logits, and its component in the gate's null space is
shrunk to make room. Cases whose id ends in "_saturated" give one token in 16 (at least 2) two experts (two of the half
with the longest rows) a large logit each (the other logits unchanged): one between 92 and 108, where the softplus is
linear (exp overflows float32 past 88.7) and the score is about 10, and one between 14 and 90, across PyTorch's
softplus threshold (it returns x above 20), where exp is large (and finite in float32 below 88.7); the two share the
token's weight, so that neither gradient is a small difference of bfloat16 terms. A token whose two large logits need
a component in the gate's row space longer than the token itself draws its two experts and logits again. Two further
tokens of these cases have their 256 logits drawn from the bfloat16 values between -24 and -16, the score's
exponential tail (scores 6e-6 to 3.4e-4). After the loss's coin below, one token in 64 more (at least 16) gets
deep-tail logits: the 6 experts with the largest biases get logits from the bfloat16 values between -63 and -59 (steps
of 0.25, uniformly), and the other experts those of the least-norm row with them; their scores, 2e-14 to 1.6e-13, lie
far below the float32 resolution of a selection score, so the bias alone chooses them. On these bfloat16 grids the
rounded hidden states move the logits by less than half a bfloat16 unit from the values drawn. Cases whose id ends in
"_collapsed" model a router that has collapsed onto four experts: after the bias is learned, four random experts' mean
logits rise by 6, 6.5, 7 and 7.5.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; bfloat16 like the
module's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the
residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss) and
expert outputs of order 0.5, a root mean square of 2^-21 sqrt(hidden_size). Each token's row is scaled by exp(0.5 z)
(tokens weigh differently in the loss) and its 6 values share a component (correlation 1/3 between two of them), which
the renormalization's backward removes. The saturated tokens' rows are 16 times larger, so that the large logits'
derivative, 1/(2 sqrt(x)) (about 0.05 at 100), carries a visible share of the gradients' energy, and the two
exponential-tail rows' 2 times larger. Each draw takes, with probability one half (a coin drawn from the seeded
generator after the rows above), a token-sum loss's magnitude instead, 2^12 times larger. Then, of the tokens that are
neither edge tokens (the first token and the last min(127, n_tokens // 4) + 1 tokens) nor built, one in 8 on average
(a confidently predicted token) has its row scaled by a further 2^-20 and one in 64 (at least one) has an exactly zero
row (a token left out of the loss). A nonzero row is then drawn again, its scale kept, while for some chosen expert
g_i - sum_j g_j s_j / (sum_j s_j + 1e-20), the difference the renormalization's backward passes to that expert's
score, lies within 1e-3 of the row's root mean square. Last, the edge tokens' rows are raised where they fall short, so
that the first and the last token's row each give grad_hidden_states at least 2^-6 of the energy the other rows give
it, and every other edge token's row at least 2^-12 of it (a row's energy is |grad_logits[t] @ weight|^2, in float64):
a defect confined to the first row or to any tail of the last tile shows in a whole-output comparison at every size.
The built tokens (saturated, exponential-tail and deep-tail) are drawn among the tokens before the edge tokens.
"""
import numpy as np
import torch
import torch.nn.functional as F

TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
CHANNEL_SPREAD = 0.3
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
MEAN_RATIO = 0.25
NORM_MEDIAN = 0.43
NORM_SPREAD = 0.031
COLUMN_SPREAD = 0.03
ROW_SPREAD = 0.14
COMMON_RATIO = 0.40
LOGIT_STD = 2.0
LOGIT_MEAN = -6.0
POPULARITY_STD = 0.03
POPULAR_EVERY = 20
POPULAR_OFFSETS = (0.2, 1.5)
BALANCE_TOKENS = 65536
BALANCE_STEPS = 800
BALANCE_RATE = 1.0e-3
BIAS_OFFSET = 11.1
HIGH_BIAS_OFFSET = 27.5
DEEP_BIAS = -(2.0 ** 127)
ACCUMULATION = 2.0 ** -16
PIN_LOGIT = 8.0
SATURATED_EVERY = 16
SATURATED_LOGIT = (92.0, 108.0)
LARGE_LOGIT = (14.0, 90.0)
SMALL_SCORE_TOKENS = 2
TAIL_LOGITS = (-24.0, -16.0)
TAIL_STEP = 0.125  # the bfloat16 spacing from 16 to 32 in magnitude
DEEP_TAIL_LOGITS = (-63.0, -59.0)
DEEP_TAIL_STEP = 0.25  # the bfloat16 spacing from 32 to 64 in magnitude
DEEP_TAIL_EVERY = 64
DEEP_TAIL_MIN = 16
HOT_LOGITS = (6.0, 6.5, 7.0, 7.5)
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
SATURATED_GRAD_SCALE = 16.0
TAIL_GRAD_SCALE = 2.0
TOKEN_SUM_SCALE = 2.0 ** 12
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64
CANCEL_MARGIN = 1.0e-3
EDGE_SHARE = 2.0 ** -6  # the first and the last token's share of grad_hidden_states' energy, at least (see below)
TAIL_SHARE = 2.0 ** -12  # each other last-tile token's, at least
TAIL_TOKENS = 127
DEEP_DOMINANCE = 0.6
CHUNK = 32768
MAX_REDRAWS = 100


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


def _tied(logits, accumulation, bias, dominance=None):
    """Whether, in each row, some chosen expert's lowest selection score fails to exceed some other expert's highest,
    both rounded to float32 (module docstring), or, given dominance, the largest chosen score exceeds that share of
    the chosen scores' sum."""
    tolerance, scores = _tolerance(logits, accumulation)
    order = (scores + bias).argsort(dim=-1, descending=True)
    low = ((scores - tolerance) + bias).float().gather(1, order[:, :TOP_K]).amin(dim=-1)
    high = ((scores + tolerance) + bias).float().gather(1, order[:, TOP_K:]).amax(dim=-1)
    tied = low <= high
    if dominance is not None:
        chosen = scores.gather(1, order[:, :TOP_K])
        tied |= chosen.amax(dim=-1) > dominance * chosen.sum(dim=-1)
    return tied


def _near_ties(states, weight, bias, dominance=None):
    """Indices of the rows of states (bfloat16) whose routing has a near tie (or, given dominance, one chosen score
    dominating)."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        logits = rows @ weight.T
        accumulation = ACCUMULATION * (rows.abs().float() @ weight.abs().float().T).double()
        bad.append(_tied(logits, accumulation, bias, dominance).nonzero().flatten() + start)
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
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]
    case_id = case["id"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    def uniform(count, low, high):
        return low + (high - low) * torch.rand(count, generator=generator, device=device, dtype=torch.float64)

    def grid(shape, bounds, step):
        steps = round((bounds[1] - bounds[0]) / step) + 1
        return bounds[0] + step * torch.randint(steps, shape, generator=generator, device=device, dtype=torch.float64)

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
    learned = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        chosen = (scores + learned).topk(TOP_K, dim=-1).indices
        load = torch.bincount(chosen.flatten(), minlength=experts).double()
        learned += BALANCE_RATE * torch.sign(load.mean() - load)
    # A median token's 6th largest selection score with the learned bias: _early cases take it as the offset's negative.
    sixth = float((scores + learned).topk(TOP_K, dim=-1).values[:, -1].median())
    del calibration, scores
    if case_id.endswith("_deepbias"):
        # The learned values, experts 0 and experts - 1 given the two largest, mapped below -2^127.
        ranked = sorted(range(experts), key=lambda e: (-float(learned[e]), e))
        ranked = [0, experts - 1] + [e for e in ranked if e not in (0, experts - 1)]
        values = learned.sort(descending=True).values
        placed = torch.empty_like(learned)
        placed[torch.tensor(ranked, device=device)] = values
        bias = (DEEP_BIAS * (1 + (values[0] - placed) / 2)).float()
        bias = _one_unit_boundary(bias, higher_id_sixth=False)
    else:
        offset = -sixth if case_id.endswith("_early") else (
            HIGH_BIAS_OFFSET if case_id.endswith("_highbias") else BIAS_OFFSET)
        bias = (learned + offset).float()
        if case_id.endswith("_saturated"):
            bias = _one_unit_boundary(bias, higher_id_sixth=True)
    bias64 = bias.double()

    if case_id.endswith("_collapsed"):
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

    def with_chosen_logits(rows, chosen, logits):
        """rows (float32) moved to the given logits (float64) of the experts chosen alone, the other experts' logits
        those of the least-norm row with them, keeping each row's norm."""
        rows = rows.double()
        norm = rows.norm(dim=-1, keepdim=True)
        chosen_rows = weight64[chosen]
        part = logits @ torch.linalg.solve(chosen_rows @ chosen_rows.T, chosen_rows)
        null = rows - (rows @ weight64.T) @ solve.T
        room = (norm.square() - part.square().sum(dim=-1, keepdim=True)).clamp(min=0).sqrt()
        return (part + null * room / null.norm(dim=-1, keepdim=True)).float()

    tail = min(TAIL_TOKENS, tokens // 4)  # the last tokens before the last one whose rows carry TAIL_SHARE
    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case_id.endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        # Never the first token or the last tile's tokens (their gradient rows carry the edge shares below).
        order = 1 + torch.randperm(tokens - 2 - tail, generator=generator, device=device)
        saturated[order[:count]] = True
        small_scores = order[count:count + SMALL_SCORE_TOKENS]

    # Experts whose rows are long enough to reach SATURATED_LOGIT within a post-norm token's norm.
    reach = (weight64.norm(dim=1) >= weight64.norm(dim=1).median()).nonzero().flatten()
    bounds = torch.tensor([SATURATED_LOGIT, LARGE_LOGIT], dtype=torch.float64, device=device)
    # The deep bias puts experts 0 and experts - 1 among its 6 largest, so _deepbias cases need no pinned token.
    pins = {} if case_id.endswith("_deepbias") else {0: 0, tokens - 1: experts - 1}

    def saturate(rows):
        """Give each row (float32) two random experts of reach, the first with a logit in SATURATED_LOGIT and the
        second in LARGE_LOGIT. A row whose component in the gate's row space would then be longer than the row itself
        (with_logits could not keep its norm) draws its two experts and their logits again."""
        drawn = rows.double() @ weight64.T
        logits = drawn.clone()
        norm = rows.double().square().sum(dim=-1)
        low, high = bounds[:, 0], bounds[:, 1]
        pending = torch.arange(rows.shape[0], device=device)
        for _ in range(MAX_REDRAWS):
            count = pending.numel()
            pick = torch.rand(count, reach.numel(), generator=generator, device=device).argsort(dim=-1)[:, :2]
            values = low + (high - low) * uniform(2 * count, 0.0, 1.0).view(-1, 2)
            raised = drawn[pending].scatter(1, reach[pick], values)
            fits = (raised @ solve.T).square().sum(dim=-1) <= norm[pending]
            logits[pending] = raised
            pending = pending[~fits]
            if not pending.numel():
                return with_logits(rows, logits)
        raise RuntimeError(f"{pending.numel()} saturated rows exceed their norm after {MAX_REDRAWS} draws")

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index]
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot])
        for token, expert in pins.items():
            at = (index == token).nonzero().flatten()
            if at.numel():
                logits = rows[at].double() @ weight64.T
                logits[:, expert] = PIN_LOGIT
                rows[at] = with_logits(rows[at], logits)
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    # Every choice of a _deepbias case is the bias's, whatever the scores: its rows are also redrawn while one chosen
    # score dominates the others (DEEP_DOMINANCE of their sum), where the renormalization's backward cancels.
    dominance = DEEP_DOMINANCE if case_id.endswith("_deepbias") else None
    bad = _near_ties(hidden_states, weight64, bias64, dominance)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64, dominance)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")
    if small_scores is not None:
        # The exponential-tail rows: logits spread over TAIL_LOGITS on bfloat16's grid, so that the chosen experts'
        # weights follow the ratios of their tail scores (equal logits would give equal weights whatever the scores).
        for _ in range(MAX_REDRAWS):
            logits = grid((SMALL_SCORE_TOKENS, experts), TAIL_LOGITS, TAIL_STEP)
            tail_rows = with_logits(draw(SMALL_SCORE_TOKENS), logits).to(torch.bfloat16)
            if not _near_ties(tail_rows, weight64, bias64).numel():
                break
        else:
            raise RuntimeError(f"the exponential-tail rows keep a near tie after {MAX_REDRAWS} draws")
        hidden_states[small_scores] = tail_rows

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    unit = rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5
    row_scale = normal(tokens, 1).mul_(GRAD_TOKEN_SPREAD).exp_() * unit
    row_scale[saturated] *= SATURATED_GRAD_SCALE
    if small_scores is not None:
        row_scale[small_scores] *= TAIL_GRAD_SCALE
    grad = (normal(tokens, TOP_K) + GRAD_SHARED * normal(tokens, 1)) * row_scale
    # The loss's reduction, a fair coin: a token-sum loss's magnitude or a token-mean's.
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        row_scale *= TOKEN_SUM_SCALE
        grad *= TOKEN_SUM_SCALE
    built = saturated.clone()
    edge = torch.zeros(tokens, dtype=torch.bool, device=device)
    edge[0] = True
    edge[tokens - 1 - tail:] = True
    if small_scores is not None:
        built[small_scores] = True
        # The deep-tail rows: one token in DEEP_TAIL_EVERY (at least DEEP_TAIL_MIN) gets the logits of the TOP_K experts
        # with the largest biases, which alone choose its experts, drawn from the bfloat16 values in DEEP_TAIL_LOGITS.
        start = count + SMALL_SCORE_TOKENS
        deep = order[start:start + max(DEEP_TAIL_MIN, tokens // DEEP_TAIL_EVERY)]
        chosen = bias64.topk(TOP_K).indices.sort().values
        logits = grid((deep.numel(), TOP_K), DEEP_TAIL_LOGITS, DEEP_TAIL_STEP)
        deep_rows = with_chosen_logits(draw(deep.numel()), chosen, logits).to(torch.bfloat16)
        if _near_ties(deep_rows, weight64, bias64).numel():
            raise RuntimeError("a deep-tail row has a near tie")
        hidden_states[deep] = deep_rows
        built[deep] = True
    # Confidently predicted tokens and tokens left out of the loss, never a pinned or built one.
    free = (~built & ~edge).nonzero().flatten()
    confident = free[torch.rand(free.numel(), generator=generator, device=device) < 1 / CONFIDENT_EVERY]
    zero = free[torch.randperm(free.numel(), generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]]
    row_scale[confident] *= CONFIDENT_SCALE
    grad[confident] *= CONFIDENT_SCALE
    row_scale[zero] = 0
    grad[zero] = 0
    # Last, rows where the renormalization's backward cancels at some chosen expert are drawn again, their scale kept.
    scores = torch.empty(tokens, TOP_K, dtype=torch.float64, device=device)
    for start in range(0, tokens, CHUNK):
        rows = hidden_states[start:start + CHUNK].double()
        all_scores = F.softplus(rows @ weight64.T).sqrt()
        chosen = (all_scores + bias64).topk(TOP_K, dim=-1).indices.sort(dim=-1).values
        scores[start:start + CHUNK] = all_scores.gather(1, chosen)
    share = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)

    def cancels(rows):
        g = grad[rows].double()
        passed = g - (g * share[rows]).sum(dim=-1, keepdim=True)
        level = g.square().mean(dim=-1, keepdim=True).sqrt()
        return ((passed.abs() <= CANCEL_MARGIN * level).any(dim=-1) & (level > 0).squeeze(-1))

    pending = cancels(torch.arange(tokens, device=device)).nonzero().flatten()
    for _ in range(MAX_REDRAWS):
        if not pending.numel():
            break
        grad[pending] = (normal(pending.numel(), TOP_K) + GRAD_SHARED * normal(pending.numel(), 1)) * row_scale[pending]
        pending = pending[cancels(pending)]
    if pending.numel():
        raise RuntimeError(f"{pending.numel()} gradient rows keep cancelling after {MAX_REDRAWS} redraws")
    # Edge rows: the first and the last token's gradient rows are raised, where they fall short, so that each carries
    # at least EDGE_SHARE of the energy the other rows give grad_hidden_states, and the other last-tile tokens' rows
    # at least TAIL_SHARE each (the energy of a row is |grad_logits[t] @ weight|^2, in float64).
    gram = weight64 @ weight64.T
    energy = torch.empty(tokens, dtype=torch.float64, device=device)
    for start in range(0, tokens, CHUNK):
        rows = hidden_states[start:start + CHUNK].double()
        logits = rows @ weight64.T
        all_scores = F.softplus(logits).sqrt()
        chosen = (all_scores + bias64).topk(TOP_K, dim=-1).indices.sort(dim=-1).values
        s_chosen = all_scores.gather(1, chosen)
        x_chosen = logits.gather(1, chosen)
        g = grad[start:start + CHUNK].double()
        denominator = s_chosen.sum(dim=-1, keepdim=True) + 1e-20
        grad_scores = ROUTED_SCALING_FACTOR / denominator * (g - (g * s_chosen).sum(dim=-1, keepdim=True) / denominator)
        slope = torch.where(x_chosen > 20, torch.ones_like(x_chosen), torch.sigmoid(x_chosen)) / (2 * s_chosen)
        grad_logits = grad_scores * slope
        pair = gram[chosen.unsqueeze(-1), chosen.unsqueeze(-2)]
        energy[start:start + CHUNK] = torch.einsum("ti,tij,tj->t", grad_logits, pair, grad_logits)
    reference_energy = energy[~edge].sum()
    target = torch.full((tokens,), TAIL_SHARE, dtype=torch.float64, device=device)
    target[0] = target[-1] = EDGE_SHARE
    target = torch.where(edge, target * reference_energy, torch.zeros_like(target))
    raise_rows = edge & (energy < target)
    grad[raise_rows] *= (target[raise_rows] / energy[raise_rows]).sqrt().unsqueeze(-1).float()
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad.to(torch.bfloat16)}
