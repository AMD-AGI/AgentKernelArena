"""Hidden states, classifier weight, correction bias and routing-weight gradient of LongCat-Flash's MoE router
(LongcatFlashTopkRouter), for its backward.

hidden_states, weight and e_score_correction_bias are drawn as in the forward task (biased_topk_softmax_router),
except the saturated cases, which the backward tempers (below).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 28 along a random direction.

weight (float32, as the checkpoint stores it) follows the per-tensor shape statistics of the trained classifier
weights (medians over five layers), taken apart for the two kinds of expert the config defines: ids 0-511 are the
routed experts, 512-767 the zero-computation experts. Every expert's own part is normal and orthogonal to m, its
columns scaled by exp(0.19 z), and 1.4% of the columns by 5 more. A routed expert's own part has norm
1.69 exp(0.149 z). The trained zero-computation experts' rows are nearly identical (their own parts have about 2%
of a routed expert's norm), which would leave their order a near tie; here each has an own part of norm
1.04 exp(0.08 z) (the distance of a trained zero-computation row from the mean of all 768 rows), and they share one
vector of norm 1.54 (the trained zero-computation rows' mean less the routed rows' mean) along a unit vector d
orthogonal to m, so a token's projection on d moves all their logits together. Every row also carries one common
row of norm 1.5 along a random direction orthogonal to m and d (it adds one logit to all of a token's experts,
which the softmax ignores), and a component along m that gives the expert a logit offset (normal, standard
deviation 0.15).

e_score_correction_bias (float32, as the checkpoint stores it) is what an auxiliary-loss-free balancing over all
768 experts learns for this router: from zero, 400 updates bias += 1e-4 sign(mean load - load) on the routing of
4096 tokens drawn as above, so that a token chooses 8 routed and 4 zero-computation experts on average. It is
shifted so that the zero-computation experts' biases average 0 (the checkpoints hold them at exactly 0; here they
keep the spread the balancing gives, so a kernel must read them), normal noise of standard deviation 1e-5 is added,
and 2 random routed experts' biases are set to -0.97 (the trained checkpoints hold 1 to 3 routed experts per layer
near -1, which are never chosen). In the cases with saturated tokens, whose other experts the bias alone chooses,
the noise and the two experts are redrawn until the bias values ranked 8 to 13 lie apart by more than BIAS_MARGIN
times their summed tolerances (below).

Rows of hidden_states whose float64 routing has a near tie are redrawn: rounding may flip such a choice, and the
backward's choice of experts must be the reference's. A probability's tolerance is the
probability times (2 x 4e-4 x the row's root mean square, the logits' accumulation error entering through the
expert's own logit and the softmax's sum, + 2^-20 for the exponential and the division); a selection score's adds
2^-22 of its magnitude (its sum with the bias) and 1e-12. A row is near a tie when some chosen expert's selection
score, less its tolerance, is not above some other expert's plus its tolerance (an expert whose large probability
carries a large tolerance can pass several others).

Cases whose id ends in "_saturated" make one token in 16 (at least 2, never the first or the last) saturated: the least-norm change of its hidden
state that sets 2 to 4 random experts' logits to the row's new largest logit, between 160 and 250, and up to 3
below it, leaving the other logits as drawn, so that exp overflows float32 unless the softmax subtracts the row
maximum, while the softmax shares the token's mass among those experts and their gradients stay ordinary. (The
forward task scales such tokens until one expert holds all but 2e-9 of the mass, where the gradient vanishes.) A
saturated token's probabilities carry the float32 error of logits near 200, about a hundred times an ordinary
token's, so its gradient row is 2^-8 smaller, which keeps it from setting grad_weight's error while grad_weight still
sees it, and is divided by its hidden state's root mean square, so that its terms in grad_weight are as large as
other tokens' (times 2^-8). Two further tokens of these cases are lowered, as in the forward task: moved
along the common row's direction, which lowers all their logits by about 60 together (the largest to between -60
and -50; the experts' own parts move them apart by about 1). The rows' maxima then span more than 192, so no
constant shift in place of the row maximum keeps every row's exponentials within float32 (one that keeps the raised
rows finite underflows the lowered ones to 0 / 0). Cases whose id ends in "_collapsed" model a router that has
collapsed onto 4 routed experts: every token also carries a shared component 16 v along a random unit vector v
orthogonal to m and d, and 4 random routed experts' rows also carry (5, 5.5, 6, 6.5) / 16 v (set after the bias is
learned), raising their logits by 5 to 6.5 for every token. Cases whose id ends in "_negbias" subtract 1.5 from the
bias before its noise is added: every selection score is negative.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the
residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss) and
routed expert outputs of order 0.5, a root mean square of 2^-21 sqrt(6144) (2^-14.7); a zero-computation expert's
output is the token's hidden state itself, of unit root mean square, so its slots take twice that. Each token's row
is scaled by exp(0.5 z) (tokens weigh differently in the loss) and its 12 values share a component (correlation 1/3
between two of them). One token in 8 is a confidently predicted one, whose loss gradient, and so its row, is 2^-20
smaller. A fair coin, drawn after every other input, gives the whole draw a token-sum loss's magnitude instead,
2^12 times larger (a power of two). Last, one token in 64 (at least one) is left out of the loss: its row is exactly
zero. The first and the last token are never saturated, lowered, confident or left out, and their rows keep the
plain scale (no exp(0.5 z) factor), so both carry an ordinary gradient in every draw.
"""
import torch

TOP_K = 12
ROUTED_EXPERTS = 512
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 28.0
COLUMN_SPREAD = 0.19
WIDE_COLUMNS = 0.014
WIDE_COLUMN_SCALE = 5.0
ROUTED_NORM = 1.69
ROUTED_SPREAD = 0.149
ZERO_NORM = 1.04
ZERO_SPREAD = 0.08
ZERO_SHARED = 1.54
COMMON_ROW = 1.5
EXPERT_OFFSET = 0.15
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 1.0e-4
BIAS_NOISE = 1.0e-5
DEAD_EXPERTS = 2
DEAD_BIAS = -0.97
NEGATIVE_BIAS = -1.5
SATURATED_EVERY = 16
SATURATED_MAX = (160.0, 250.0)  # the largest logit of a saturated token
SATURATED_TOP = (2, 4)  # experts a saturated token's softmax shares its mass among (inclusive)
SATURATED_SPREAD = 3.0  # their logits lie up to this far below the largest
LOWERED_ROWS = 2
LOWERED_MAX = (-60.0, -50.0)
LOGIT_TOLERANCE = 4.0e-4
PROB_TOLERANCE = 2.0 ** -20
SUM_TOLERANCE = 2.0 ** -22
SCORE_TOLERANCE = 1.0e-12
BIAS_MARGIN = 4.0  # the bias's gaps at the top-k boundary, in units of their summed tolerances
SHARED_NORM = 16.0
HOT_LOGITS = (5.0, 5.5, 6.0, 6.5)
CHUNK = 16384
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times routed expert outputs of order 0.5
ZERO_EXPERT_GRAD = 2.0  # an identity expert's output is the token itself, of unit RMS: twice a routed expert's
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8  # one token in 8 is predicted confidently: its loss gradient is CONFIDENT_SCALE smaller
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64  # one token in 64 is left out of the loss (a zero row)
STRESS_SCALE = 2.0 ** -8  # the saturated tokens' gradient scale (before dividing by their hidden state's RMS)


def _softmax(logits):
    shifted = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    return shifted / shifted.sum(dim=-1, keepdim=True)


def _route(logits, bias):
    return (_softmax(logits) + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, bias, rms):
    """Whether some chosen and some other expert's selection scores lie closer than their summed tolerances."""
    probs = _softmax(logits)
    choice = probs + bias
    tolerance = (probs * (2 * LOGIT_TOLERANCE * rms + PROB_TOLERANCE) + SUM_TOLERANCE * choice.abs()
                 + SCORE_TOLERANCE)
    chosen = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest <= highest


def _bias_clear(bias):
    """Whether the bias alone ranks the experts clearly around the top-k boundary: a saturated token, whose
    probabilities vanish outside its 2 to 4 raised experts, takes its other experts by the bias alone, so the gaps
    between consecutive bias values ranked TOP_K - SATURATED_TOP[1] to TOP_K + 1 (the boundary for any count of
    raised experts among the top or not) must exceed BIAS_MARGIN times their summed tolerances, or every such token
    would share one near tie. Checked in the cases with saturated tokens only."""
    top = bias.double().topk(TOP_K + 1).values
    tolerance = SUM_TOLERANCE * top.abs() + SCORE_TOLERANCE
    first = TOP_K - 1 - SATURATED_TOP[1]
    gaps = (top[:-1] - top[1:])[first:]
    return bool((gaps > BIAS_MARGIN * (tolerance[:-1] + tolerance[1:])[first:]).all())


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        rms = rows.square().mean(dim=-1, keepdim=True).sqrt()
        bad.append(_tied(rows @ weight.T, bias, rms).nonzero().flatten() + start)
    return torch.cat(bad)


def _unit_orthogonal(hidden, against, generator, device):
    vector = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    for other in against:
        vector -= (vector @ other) / (other @ other) * other
    return vector / vector.norm()


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    mean *= MEAN_NORM / mean.norm()

    # Each expert's row: its own part orthogonal to the mean (columns log-normally scaled, rows normalized per
    # kind of expert), the zero-computation experts' shared vector, one common row, and a component along the
    # mean that gives the expert its logit offset.
    columns = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    columns[torch.randperm(hidden, generator=generator, device=device)[:round(WIDE_COLUMNS * hidden)]] *= \
        WIDE_COLUMN_SCALE
    own = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64) * columns
    own -= (own @ mean).unsqueeze(-1) * mean / (mean @ mean)
    norm = torch.full((experts, 1), ROUTED_NORM, dtype=torch.float64, device=device)
    spread = torch.full((experts, 1), ROUTED_SPREAD, dtype=torch.float64, device=device)
    norm[ROUTED_EXPERTS:] = ZERO_NORM
    spread[ROUTED_EXPERTS:] = ZERO_SPREAD
    own *= (norm / own.norm(dim=-1, keepdim=True)) * (
        spread * torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64)).exp()
    zero_direction = _unit_orthogonal(hidden, [mean], generator, device)
    own[ROUTED_EXPERTS:] += ZERO_SHARED * zero_direction
    common_direction = _unit_orthogonal(hidden, [mean, zero_direction], generator, device)
    common = common_direction * COMMON_ROW
    offset = EXPERT_OFFSET * torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64)
    weight64 = own + common + offset * mean / (mean @ mean)
    del own

    # Auxiliary-loss-free balancing over all experts: nudge each expert's bias against its load.
    calibration = torch.randn(BALANCE_TOKENS, hidden, generator=generator, device=device).mul_(scale)
    calibration = (calibration.double() + mean).to(torch.bfloat16).double()
    logits = calibration @ weight64.float().double().T
    learned = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        load = torch.bincount(_route(logits, learned).flatten(), minlength=experts).double()
        learned += BALANCE_RATE * torch.sign(load.mean() - load)
    del calibration, logits
    learned -= learned[ROUTED_EXPERTS:].mean()
    if case["id"].endswith("_negbias"):
        learned += NEGATIVE_BIAS
    balanced = learned
    for _ in range(MAX_REDRAWS):
        learned = balanced + BIAS_NOISE * torch.randn(experts, generator=generator, device=device,
                                                      dtype=torch.float64)
        dead = torch.randperm(ROUTED_EXPERTS, generator=generator, device=device)[:DEAD_EXPERTS]
        learned[dead] = DEAD_BIAS + (NEGATIVE_BIAS if case["id"].endswith("_negbias") else 0.0) + BIAS_NOISE * \
            torch.randn(DEAD_EXPERTS, generator=generator, device=device, dtype=torch.float64)
        bias = learned.float()
        if not case["id"].endswith("_saturated") or _bias_clear(bias):
            break
    else:
        raise RuntimeError(f"the bias keeps a near tie at the top-{TOP_K} boundary after {MAX_REDRAWS} redraws")
    if case["id"].endswith("_negbias") and float(bias.max()) >= -1.0:
        raise RuntimeError("a shifted bias leaves a selection score that may be positive")

    shared = None
    if case["id"].endswith("_collapsed"):
        shared = _unit_orthogonal(hidden, [mean, zero_direction], generator, device)
        hot = torch.randperm(ROUTED_EXPERTS, generator=generator, device=device)[:len(HOT_LOGITS)]
        weight64[hot] += torch.tensor(HOT_LOGITS, dtype=torch.float64, device=device).unsqueeze(-1) * (
            shared / SHARED_NORM)
    weight = weight64.float()
    weight64 = weight.double()
    mean = mean.float()
    if shared is not None:
        shared = (SHARED_NORM * shared).float()

    def draw(count):
        rows = torch.randn(count, hidden, generator=generator, device=device).mul_(scale).add_(mean)
        if shared is not None:
            rows += shared
        return rows.to(torch.bfloat16)

    def draw_lowered(count):
        """Ordinary rows moved along the common row's direction, which lowers all their logits together (the
        largest into LOWERED_MAX) and leaves their softmax almost unchanged."""
        rows = draw(count).double()
        largest = (rows @ weight64.T).amax(dim=-1, keepdim=True)
        target = torch.empty(count, 1, dtype=torch.float64, device=device).uniform_(*LOWERED_MAX, generator=generator)
        rows += (target - largest) / COMMON_ROW * common_direction
        return rows.to(torch.bfloat16)

    def saturate(rows):
        """The least-norm change of each row (float32) that sets 2 to 4 random experts' logits to the row's new
        largest logit, in SATURATED_MAX, and up to SATURATED_SPREAD below it, the other logits unchanged."""
        count = rows.shape[0]
        logits = rows.double() @ weight64.T
        picked = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)
        raised = torch.randint(SATURATED_TOP[0], SATURATED_TOP[1] + 1, (count, 1), generator=generator,
                               device=device)
        rank = torch.arange(experts, device=device).expand(count, -1)
        top = torch.empty(count, 1, dtype=torch.float64, device=device).uniform_(*SATURATED_MAX, generator=generator)
        below = torch.rand(count, experts, generator=generator, device=device, dtype=torch.float64)
        below[:, 0] = 0.0
        up = rank < raised
        target = torch.zeros(count, experts, dtype=torch.float64, device=device)
        target.scatter_(1, picked, torch.where(up, top - SATURATED_SPREAD * below, 0.0))
        moved = torch.zeros_like(target, dtype=torch.bool).scatter_(1, picked, up)
        delta = torch.where(moved, target - logits, 0.0)
        return rows + (torch.linalg.solve(gram, delta.T).T @ weight64).float()

    def fill(index):
        rows = draw(index.numel()).float()
        hot = saturated[index]
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot])
        return rows.to(torch.bfloat16)

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    lowered = torch.zeros(tokens, dtype=torch.bool, device=device)
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = torch.randperm(tokens, generator=generator, device=device)
        order = order[(order != 0) & (order != tokens - 1)]  # the first and the last token stay ordinary
        saturated[order[:count]] = True
        lowered[order[count:count + LOWERED_ROWS]] = True
    gram = weight64 @ weight64.T
    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        hidden_states[start:start + CHUNK] = fill(torch.arange(start, min(start + CHUNK, tokens), device=device))
    if bool(lowered.any()):
        hidden_states[lowered] = draw_lowered(LOWERED_ROWS)
    bias64 = bias.double()
    bad = _near_ties(hidden_states, weight64, bias64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        plain = bad[~lowered[bad]]
        hidden_states[plain] = fill(plain)
        weak = bad[lowered[bad]]
        if weak.numel():
            hidden_states[weak] = draw_lowered(weak.numel())
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances. A slot holding a
    # zero-computation expert (id ROUTED_EXPERTS or more) takes ZERO_EXPERT_GRAD times the routed slots' scale.
    chosen = torch.cat([_route(rows.double() @ weight64.T, bias64) for rows in hidden_states.split(CHUNK)])
    chosen = chosen.sort(dim=-1).values
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    token_scale[[0, -1]] = 1.0  # the first and the last token's rows keep the plain scale
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    grad = torch.where(chosen >= ROUTED_EXPERTS, ZERO_EXPERT_GRAD * grad, grad)
    row_scale = torch.ones(tokens, 1, device=device)
    row_scale[torch.randperm(tokens, generator=generator, device=device)[:tokens // CONFIDENT_EVERY]] = CONFIDENT_SCALE
    row_scale[[0, -1]] = 1.0
    if bool(saturated.any()):
        # The saturated tokens' probabilities carry the float32 error of logits near 200, a hundred times an
        # ordinary token's, which at full size would set grad_weight's error; their rows are also divided by the
        # hidden state's root mean square, so that their terms in grad_weight are as large as any other token's.
        rms = hidden_states[saturated].float().square().mean(dim=-1, keepdim=True).sqrt()
        row_scale[saturated] = STRESS_SCALE / rms
    grad *= row_scale
    # A fair coin, drawn after every other input, gives the draw a token-sum loss's magnitude (a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad *= TOKEN_SUM_SCALE
    # Last, one token in ZERO_EVERY (at least one) is left out of the loss: its row is exactly zero. Never the first
    # or the last token, nor a saturated or lowered one.
    order = torch.randperm(tokens, generator=generator, device=device)
    order = order[(order != 0) & (order != tokens - 1) & ~saturated[order] & ~lowered[order]]
    grad[order[:max(1, tokens // ZERO_EVERY)]] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
