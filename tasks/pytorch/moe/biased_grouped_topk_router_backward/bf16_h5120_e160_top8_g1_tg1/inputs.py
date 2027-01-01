"""Hidden states, router weight, correction bias and routing-weight gradient of GLM-4.7's MoE router
(Glm4MoeTopkRouter), for its backward.

hidden_states, weight and e_score_correction_bias are drawn as for the forward operator, except in the saturated and
collapsed cases (below). hidden_states is the post-attention RMS norm's output: normal, each channel scaled by
exp(0.5 z), z standard normal, except 8 random outlier channels at 16 times the median scale, normalized to unit mean
square, plus a mean m shared by every token, of norm 30 along a random direction. weight follows the per-tensor
statistics of GLM-4.7's trained router weights (MIT checkpoint, 602d01efcdd332c5238ca4bcede555defbe83eb7): each
expert's row is its own part r_e, normal with standard deviation 1.5/sqrt(5120) and each row scaled by exp(0.15 z),
plus a common row c of 0.43 times the median r_e's norm, made of -3 m/|m|^2 and a random direction orthogonal to m.
e_score_correction_bias is what the auxiliary-loss-free balancing learns for this router (400 updates
bias += 0.002 sign(mean load - load) on the routing of 4096 tokens, then noise of 0.002), centred and given a
common offset: -0.88 by default and 11.64 in cases whose id ends in "_biashi"; in cases ending in "_biaslo" it is
shifted instead so that its 8th-largest value is -8.10, which makes every selection score negative. Rounded to
float32 and redrawn until it alone (every score 0, or every score 1) routes without a near tie.

Near ties: a row is redrawn unless every chosen expert's selection score clears every unchosen one's by the sum of
their tolerances. A selection score's tolerance is sigmoid'(logit) times 2^-16 sum_c |hidden_states[c] weight[e, c]|
(a statistical margin for the logit's float32 accumulation error in any order or split, about 2^8 unit roundings of
the absolute products' sum; not a worst-case bound), plus 2e-6 and 2^-22 of the selection score's magnitude (the
float32 rounding of the sigmoid, through exp or exp2, and of its sum with the bias).

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its hidden
state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90, the
other logits as drawn, so that exp overflows float32 on both sides of the sigmoid. Two further tokens are the
least-norm hidden states whose logits all equal -60 and -120 (before the rounding to bfloat16), which the bias alone
routes; in float32 the second's scores are 0, where the 1e-20 of the weights' denominator turns 0 / 0 into 0.
max(1, n_tokens // 4096) more ("faint") are drawn tokens moved along the direction that shifts all their logits alike
until the largest is -20. After the gradient's coin (below), max(5, n_tokens // 1024) more drawn tokens are moved
along that direction until the 8 scores the bias alone chooses sum to 1e-20 times 1, 2, 1/2, 4 and 1/4 in turn, and
max(1, n_tokens // 4096) more are the least-norm hidden state whose logits all equal -88, where the float32 sigmoid
is subnormal.
Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: 4 random experts' rows are
(3, 3.5, 4, 4.5) / 30 times the unit mean direction m/|m| (set after the bias is learned), so that their logits are
about 3 to 4.5 for every token; such a case of fewer than 256 tokens is drawn again, whole, until some expert
receives no token. None of these tokens is the first or one of the last 4.

grad_topk_weights (one value per chosen expert, in ascending expert id; float32 like the forward's topk_weights) is
what the routed experts' backward returns: with the residual-stream gradient at about 2^-20 per element (a token-mean
loss) and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(5120). Each token's row is scaled by
exp(0.5 z) and its 8 values share a component (correlation 1/3 between two of them). One token in eight (a
confidently predicted token) is scaled by a further 2^-20. A fair coin per draw gives the whole draw a token-sum
loss's magnitude instead, 2^12 times larger. The rows of the first and the last 4 tokens are then scaled so that
their gradient of the 8 chosen logits has 4 times the root mean square of the median token's, the rows of the
faint and -88 tokens 1 times and those of the near-epsilon tokens 1/2 times; the rows of the saturated, -60 and -120
tokens are divided by their hidden state's root mean square. Before that scaling, a row is drawn again (its factor
kept) while some chosen expert's g_i - sum(g s) / D, the renormalization's backward with D = sum(s) + 1e-20 over the
chosen experts, lies within 1e-3 of the row's root mean square: there a float32 rounding of the scores moves that
expert's gradient by up to |g| / |g_i - sum(g s) / D| times itself, which a token alone on an expert carries into a
whole row of grad_weight. Drawn last, one token in 64 (at least one, never the first, one of the last 4 or a built
one) gets a zero row, as tokens left out of the loss have.

Every draw is made again, whole, until the first and the last expert (ids 0 and 159) are each chosen by some token
whose gradient row is neither zero nor a confident token's (the check draws no random numbers).
"""
import torch

N_GROUP = 1
TOPK_GROUP = 1
TOP_K = 8
ROUTED_SCALING_FACTOR = 2.5
EPSILON = 1e-20
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 30.0
LOGIT_MEAN = -3.0
COMMON_ROW = 0.43
LOGIT_STD = 1.5
EXPERT_SPREAD = 0.15
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
BIAS_OFFSET = -0.88
BIAS_OFFSETS = {"_biashi": 11.64}
BIAS_DEPTHS = {"_biaslo": -8.10}  # the bias's TOP_K-th largest value
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_PEAK = -20.0
FAINT_EVERY = 4096
NEAR_EPSILON_EVERY = 1024
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (0, 1, -1, 2, -2))  # chosen-score sums around the 1e-20
SUBNORMAL_LOGIT = -88.0  # the float32 sigmoid is subnormal from -87.34 to -88.72 and 0 below
SUBNORMAL_EVERY = 4096
HOT_LOGITS = (3.0, 3.5, 4.0, 4.5)
EMPTY_EXPERT_TOKENS = 256  # _collapsed cases below this size are redrawn until some expert receives no token
EDGE_TOKENS = (0, -4, -3, -2, -1)  # the first and the last 4 tokens
EDGE_GRADIENT = 4.0  # their chosen logits' gradient, in root mean squares of the median token's
FAINT_GRADIENT = 1.0
NEAR_EPSILON_GRADIENT = 0.5
SUBNORMAL_GRADIENT = 1.0
SUM_TOLERANCE = 2.0 ** -16  # times sum |h w|: a margin for a float32 logit's accumulation error
SCORE_TOLERANCE = 2.0e-6  # a float32 sigmoid through exp or exp2
CHOICE_ROUNDING = 2.0 ** -22  # times the selection score's magnitude: the float32 sum of a score and the bias
CHUNK = 16384
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
TOKEN_SUM_SCALE = 2.0 ** 12
ZERO_EVERY = 64
CANCEL_MARGIN = 1.0e-3  # least |g_i - sum(g s) / D| over the row's root mean square of g


def _route(logits, bias):
    return (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, bias, abs_products):
    """Whether some chosen and some unchosen selection score of a row lie closer than their summed tolerances."""
    scores = logits.sigmoid()
    choice = scores + bias
    tolerance = scores * (1 - scores) * SUM_TOLERANCE * abs_products + SCORE_TOLERANCE + CHOICE_ROUNDING * choice.abs()
    chosen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest < highest


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        logits = rows @ weight.T
        bad.append(_tied(logits, bias, rows.abs() @ weight.abs().T).nonzero().flatten() + start)
    return torch.cat(bad)


def _logit_gradients(states, weight, bias, grad):
    """The float64 gradient of each row's 8 chosen logits (ascending expert id) given grad (float64)."""
    out = []
    for start in range(0, states.shape[0], CHUNK):
        logits = states[start:start + CHUNK].double() @ weight.T
        ids = _route(logits, bias).sort(dim=-1).values
        scores = logits.sigmoid().gather(1, ids)
        denominator = scores.sum(dim=-1, keepdim=True) + EPSILON
        g = grad[start:start + CHUNK]
        grad_scores = ROUTED_SCALING_FACTOR / denominator * (g - (g * scores).sum(-1, keepdim=True) / denominator)
        out.append(grad_scores * scores * (1 - scores))
    return torch.cat(out)


def _cancelling(states, weight64, bias64, grad):
    """Indices of the rows where some chosen expert's g_i - sum(g s) / D lies within CANCEL_MARGIN of the row's root
    mean square of g, D = sum(s) + 1e-20 over the chosen experts."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        scores = (states[start:start + CHUNK].double() @ weight64.T).sigmoid()
        chosen = (scores + bias64).topk(TOP_K, dim=-1).indices.sort(dim=-1).values
        s = scores.gather(1, chosen)
        g = grad[start:start + CHUNK].double()
        diff = g - (g * s).sum(dim=-1, keepdim=True) / (s.sum(dim=-1, keepdim=True) + EPSILON)
        rms = g.square().mean(dim=-1, keepdim=True).sqrt()
        bad.append((diff.abs() < CANCEL_MARGIN * rms).any(dim=-1).nonzero().flatten() + start)
    return torch.cat(bad)


def _shift_direction(weight64):
    """The least-norm change of a hidden state that moves every logit by one."""
    ones = torch.ones(weight64.shape[0], dtype=torch.float64, device=weight64.device)
    return weight64.T @ torch.linalg.solve(weight64 @ weight64.T, ones)


def _pick(eligible, count, generator):
    candidates = eligible.nonzero().flatten()
    return candidates[torch.randperm(candidates.numel(), generator=generator, device=eligible.device)[:count]]


def _near_epsilon(hidden_states, weight64, bias64, rows):
    """Moves rows along the least-norm direction that shifts every logit alike until the TOP_K scores the bias alone
    chooses sum to NEAR_EPSILON_SUMS in turn."""
    device = hidden_states.device
    count = rows.numel()
    drawn = hidden_states[rows].double()
    targets = torch.tensor(NEAR_EPSILON_SUMS, dtype=torch.float64, device=device).repeat(
        (count + len(NEAR_EPSILON_SUMS) - 1) // len(NEAR_EPSILON_SUMS))[:count]
    # Their scores lie near exp(logit), far below the float32 unit of the bias, so the bias alone chooses the experts.
    shift = targets.log() - (drawn @ weight64[bias64.topk(TOP_K).indices].T).logsumexp(dim=-1)
    hidden_states[rows] = (drawn + shift.unsqueeze(-1) * _shift_direction(weight64)).to(torch.bfloat16)
    if _near_ties(hidden_states[rows], weight64, bias64).numel():
        raise RuntimeError("a constructed near-epsilon row has a near tie")


def _subnormal(hidden_states, weight64, bias64, row):
    """Sets row to the least-norm hidden state whose logits all equal SUBNORMAL_LOGIT."""
    target = torch.full((weight64.shape[0], 1), SUBNORMAL_LOGIT, dtype=torch.float64, device=hidden_states.device)
    hidden_states[row] = (weight64.T @ torch.linalg.solve(weight64 @ weight64.T, target)).T.to(torch.bfloat16)
    if _near_ties(hidden_states[row], weight64, bias64).numel():
        raise RuntimeError("the constructed subnormal-score row has a near tie")


def _draw(case, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]
    case_id = case["id"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= MEAN_NORM / mean.norm()

    f64 = dict(generator=generator, device=device, dtype=torch.float64)
    weight = torch.randn(experts, hidden, **f64).mul_(LOGIT_STD * hidden ** -0.5)
    weight *= torch.randn(experts, 1, **f64).mul_(EXPERT_SPREAD).exp_()
    direction = mean.double() / MEAN_NORM
    common = torch.randn(hidden, **f64)
    common -= (common @ direction) * direction
    mean_part = LOGIT_MEAN / MEAN_NORM
    common *= ((COMMON_ROW * weight.norm(dim=1).median()) ** 2 - mean_part ** 2).sqrt() / common.norm()
    weight += common + mean_part * direction
    weight = weight.to(torch.bfloat16)

    # Auxiliary-loss-free balancing: nudge each expert's bias against its load.
    calibration = torch.randn(BALANCE_TOKENS, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    logits = calibration.to(torch.bfloat16).double() @ weight.double().T
    bias = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        load = torch.bincount(_route(logits, bias).flatten(), minlength=experts).double()
        bias += BALANCE_RATE * torch.sign(load.mean() - load)
    del calibration, logits
    offset = next((value for suffix, value in BIAS_OFFSETS.items() if case_id.endswith(suffix)), BIAS_OFFSET)
    depth = next((value for suffix, value in BIAS_DEPTHS.items() if case_id.endswith(suffix)), None)
    learned = bias - bias.mean() + offset
    # Every score 0 (or 1): the bias alone chooses.
    zero_scores = torch.tensor([-1.0e4, 1.0e4], dtype=torch.float64, device=device).unsqueeze(-1).expand(-1, experts)
    no_products = torch.zeros_like(zero_scores)
    for _ in range(MAX_REDRAWS):
        bias = learned + BIAS_NOISE * torch.randn(experts, **f64)
        if depth is not None:
            bias += depth - bias.topk(TOP_K).values[-1]
        bias = bias.float()
        if not bool(_tied(zero_scores, bias.double(), no_products).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")

    edge = torch.zeros(tokens, dtype=torch.bool, device=device)
    edge[list(EDGE_TOKENS)] = True
    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case_id.endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        faint = max(1, tokens // FAINT_EVERY)
        order = _pick(~edge, count + len(SMALL_SCORE_LOGITS) + faint, generator)
        saturated[order[:count]] = True
        small_scores = order[count:]
    if case_id.endswith("_collapsed"):
        # The hot experts' rows read the hidden states' mean direction, which every token carries with norm MEAN_NORM.
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        for expert, logit in zip(hot.tolist(), HOT_LOGITS):
            weight[expert] = (logit / MEAN_NORM ** 2 * mean).to(torch.bfloat16)
    weight64, bias64 = weight.double(), bias.double()
    gram = weight64 @ weight64.T

    def draw(count):
        return torch.randn(count, hidden, generator=generator, device=device).mul_(scale).add_(mean)

    def saturate(rows):
        """The least-norm change of each row (float32) that moves 1 or 2 random experts' logits into
        SATURATED_HIGH and SATURATED_LOWERED others' into SATURATED_LOW, the other logits unchanged."""
        count = rows.shape[0]
        logits = rows.double() @ weight64.T
        picked = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)
        raised = 1 + torch.randint(0, 2, (count, 1), generator=generator, device=device)
        rank = torch.arange(experts, device=device).expand(count, -1)
        uniform = torch.rand(count, experts, generator=generator, device=device, dtype=torch.float64)
        target = torch.zeros(count, experts, dtype=torch.float64, device=device)
        high = SATURATED_HIGH[0] + (SATURATED_HIGH[1] - SATURATED_HIGH[0]) * uniform
        low = SATURATED_LOW[0] + (SATURATED_LOW[1] - SATURATED_LOW[0]) * uniform
        up = rank < raised
        down = (rank >= raised) & (rank < raised + SATURATED_LOWERED)
        target.scatter_(1, picked, torch.where(up, high, torch.where(down, low, 0.0)))
        moved = torch.zeros_like(target, dtype=torch.bool).scatter_(1, picked, up | down)
        delta = torch.where(moved, target - logits, 0.0)
        return rows + (torch.linalg.solve(gram, delta.T).T @ weight64).float()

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
    if small_scores is not None:
        # The least-norm rows whose logits all equal the targets, then drawn rows moved along the least-norm
        # direction that shifts every logit alike until their largest logit is FAINT_PEAK.
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device)
        built_rows = (weight64.T @ torch.linalg.solve(gram, targets.expand(experts, -1))).T
        drawn = hidden_states[small_scores[len(SMALL_SCORE_LOGITS):]].double()
        moved = drawn + (FAINT_PEAK - (drawn @ weight64.T).amax(dim=-1, keepdim=True)) * _shift_direction(weight64)
        hidden_states[small_scores] = torch.cat([built_rows, moved]).to(torch.bfloat16)
    bad = _near_ties(hidden_states, weight64, bias64)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie")
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    # Each row's factor over its N(0, 1) parts, kept for the cancellation redraw.
    row_factor = token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    grad *= row_factor
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    confident &= ~edge
    grad[confident] *= CONFIDENT_SCALE
    row_factor[confident] *= CONFIDENT_SCALE
    built = saturated.clone()
    if small_scores is not None:
        built[small_scores] = True
    hidden_rms = hidden_states[built].float().square().mean(dim=-1, keepdim=True).sqrt()
    grad[built] /= hidden_rms
    row_factor[built] /= hidden_rms
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad *= TOKEN_SUM_SCALE
        row_factor *= TOKEN_SUM_SCALE
    # The gradients of the chosen logits, in root mean squares of the median token's, that some rows are scaled to.
    target = torch.where(edge, EDGE_GRADIENT, 0.0)
    if small_scores is not None:
        target[small_scores[len(SMALL_SCORE_LOGITS):]] = FAINT_GRADIENT
        # Drawn after every other input but the zero rows, which stays as it was.
        near = _pick(~built & ~edge, max(len(NEAR_EPSILON_SUMS), tokens // NEAR_EPSILON_EVERY), generator)
        _near_epsilon(hidden_states, weight64, bias64, near)
        built[near] = True
        target[near] = NEAR_EPSILON_GRADIENT
        subnormal = _pick(~built & ~edge, max(1, tokens // SUBNORMAL_EVERY), generator)
        _subnormal(hidden_states, weight64, bias64, subnormal)
        built[subnormal] = True
        target[subnormal] = SUBNORMAL_GRADIENT
    flagged = _cancelling(hidden_states, weight64, bias64, grad)
    for _ in range(MAX_REDRAWS):
        if flagged.numel() == 0:
            break
        fresh = torch.randn(flagged.numel(), TOP_K, generator=generator, device=device)
        fresh += GRAD_SHARED * torch.randn(flagged.numel(), 1, generator=generator, device=device)
        grad[flagged] = fresh * row_factor[flagged]
        flagged = flagged[_cancelling(hidden_states[flagged], weight64, bias64, grad[flagged])]
    if flagged.numel():
        raise RuntimeError(f"{flagged.numel()} gradient rows keep cancelling after {MAX_REDRAWS} redraws")
    grad64 = grad.double()
    logit_grad = _logit_gradients(hidden_states, weight64, bias64, grad64).square().mean(dim=-1).sqrt()
    median = logit_grad[~built & ~confident & ~edge].median()
    scaled = target > 0
    grad64[scaled] *= (target[scaled] * median / logit_grad[scaled]).unsqueeze(-1)
    grad = grad64.float()
    # Drawn last.
    zero = _pick(~built & ~edge, max(1, tokens // ZERO_EVERY), generator)
    grad[zero] = 0
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}


def _expert_tokens(drawn):
    """Per expert, the number of tokens that choose it and the number of those whose gradient row is neither zero nor
    a confident token's (it consumes no random numbers)."""
    weight = drawn["weight"].double()
    bias = drawn["e_score_correction_bias"].double()
    grad = drawn["grad_topk_weights"]
    peak = grad.abs().amax(dim=-1)
    loud = peak > peak.median() * 2.0 ** -10
    count = torch.zeros(weight.shape[0], dtype=torch.long, device=weight.device)
    heard = torch.zeros_like(count)
    for start in range(0, grad.shape[0], CHUNK):
        rows = drawn["hidden_states"][start:start + CHUNK].double()
        chosen = _route(rows @ weight.T, bias)
        count += torch.bincount(chosen.flatten(), minlength=weight.shape[0])
        heard += torch.bincount(chosen[loud[start:start + CHUNK]].flatten(), minlength=weight.shape[0])
    return count, heard


def make_inputs(case, inputs, generator, device):
    needs_empty = case["id"].endswith("_collapsed") and case["axes"]["n_tokens"] < EMPTY_EXPERT_TOKENS
    for _ in range(MAX_REDRAWS):
        drawn = _draw(case, generator, device)
        count, heard = _expert_tokens(drawn)
        if heard[0] > 0 and heard[-1] > 0 and (not needs_empty or bool((count == 0).any())):
            return drawn
    raise RuntimeError(f"no draw of {case['id']} met its routing checks in {MAX_REDRAWS} draws")
