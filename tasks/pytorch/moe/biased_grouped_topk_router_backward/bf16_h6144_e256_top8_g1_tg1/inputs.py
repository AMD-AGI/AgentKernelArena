"""Hidden states, router weight, correction bias and routing-weight gradient of GLM-5.2's MoE router
(GlmMoeDsaTopkRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal
(the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to unit
mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic).

weight follows the per-tensor statistics of GLM-5.2's trained router weights (MIT checkpoint,
cf457fa734ab149ffef225f80893eb38c6ff5cdc): each expert's row is its own part r_e plus a common row c. r_e is normal
with standard deviation 1.5/sqrt(6144), each row scaled by exp(0.165 z) (the trained rows' log-norm spread; their
columns are even). c has 0.41 times the norm of the median r_e (the trained mean row's norm against the median
row's) and two parts: -3 m/|m|^2 (every logit's mean of -3) and the rest, a random direction orthogonal to m (a
common shift of a token's logits that varies from token to token). The logit scale is a design choice, since the
activations are synthetic: a token's own logits have a standard deviation of about 1.5 across the experts.

e_score_correction_bias is what the auxiliary-loss-free balancing learns for this router: from zero, 400 updates
bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal noise of standard
deviation 0.002 so that no two experts share a value. It is centred and given a common offset, as trained biases
have (the balancing update does not keep the mean): 8.26 by default (the median of the trained layers' mean bias)
and 34.46 in cases whose id ends in "_biashi" (the largest); cases ending in "_biaslo" take -1.5, below every
trained layer's offset (3.98 at the smallest), where every selection score is negative, and cases ending in
"_biaszero" take 0, the bias early in training, where a row's selection scores take both signs. The offset leaves
the routing unchanged (every selection score moves alike) but sets the float32 rounding of the selection scores.
The bias, rounded to float32, is redrawn until it alone (every score zero) routes without a near tie (below).

With n_group = topk_group = 1 the module's group step keeps every expert. Rows of hidden_states whose float64
routing has a near tie are redrawn: float32 rounding may flip such a choice, and the backward's choice of experts
must be the reference's. A selection score's tolerance is sigmoid'(logit) x 4e-4 x the row's root mean square (the
logit's accumulation error) + 2e-6 (rounding of the score) + 2^-23 x its magnitude (rounding of the sum with the
bias); a row has a near tie when some chosen and some unchosen score lie closer than their summed tolerances (every
pair is compared, since the tolerance varies from score to score).

Tokens 1 and n_tokens - 2 are steered, without random numbers, after the redraws: the least-norm change of each
moves 8 fixed experts' logits to +4 and lowers its other 248 logits alike until the largest is -4, so that it
chooses those experts whatever their bias: token 1 the edges of the 64-id blocks (0, 63, 64, 127, 128, 191, 192,
255), token n_tokens - 2 the first and last four ids (0-3, 252-255). Every draw so gives the first and the last
expert's rows of grad_weight a token.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its hidden
state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90, leaving
the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid while the token's other chosen
experts keep ordinary scores and gradients. Three further tokens are built: the least-norm hidden states whose 256
logits all equal -60 and -120 (before rounding to bfloat16), which the bias alone routes (the first's 8 chosen scores
sum to about 7e-26, which the 1e-20 in the weights' denominator outweighs; the second's to about 6e-52, 0 in float32,
where the 1e-20 turns 0 / 0 into 0), and a drawn token moved along the direction that shifts all its logits alike
until the largest is -20: its 8 chosen scores, still chosen by the bias, set its weights and gradients, which a
sigmoid without relative precision for negative logits (0.5 tanh(x/2) + 0.5) turns into 0. Five more tokens, chosen
after every other input but the tokens below, among the drawn tokens that are neither saturated nor built, are moved
along that direction until the 8 scores the bias alone chooses sum to 1e-20 times 1/4, 1/2, 1, 2 and 4: there the
1e-20 is as large as the sum, so a denominator max(sum, 1e-20) scales their weights by about 1.25 to 2, and an
epsilon of another size moves them too. One more, chosen next, is the least-norm hidden state whose 256 logits all
equal -88 (before rounding to bfloat16): the float32 sigmoid returns subnormal scores from about -87.34 down to
-88.72 (and 0 below, where exp(-x) overflows), so its scores, about 6e-39, keep their gradient (2.5e20 g times the
score, through the 1e-20), and a backward that flushes subnormal results to zero writes a zero gradient row there.
The gradient row of each of these saturated and built tokens is divided by its hidden state's root mean square, so
that its hidden state's size does not scale up its terms in grad_weight. Saturated and built tokens are drawn from
tokens 8 to n_tokens - 9 (never the steered ones), so the first and last 8 tokens stay ordinary.

Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: 4 random experts' rows are
(3, 3.5, 4, 4.5) / 30 times the unit mean direction m/|m| (set after the bias is learned), which every token's hidden
state carries with norm 30, so their logits are about 3 to 4.5 for every token.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with
the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss)
and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(6144) (2^-14.7). Each token's row is scaled by
exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two of
them), which the renormalization's backward removes: only the differences between a token's 8 values reach the
scores. One token in eight among tokens 8 to n_tokens - 9 (a confidently predicted token) is scaled by a further
2^-20. A fair coin, drawn after every other input but the choice of the near-epsilon, subnormal-score and zero rows,
gives the whole draw a token-sum loss's magnitude instead, 2^12 times larger. Last of all, one token in 64 (at least
one) among tokens 8 to n_tokens - 9 that are neither saturated, built nor steered is left out of the loss: its row is
set to exactly zero. After that, a row (not a zero one) is redrawn, its factors kept, while some chosen expert's
g_i - sum(g s) / D (D = sum(s) + 1e-20 over the chosen experts, the renormalization's backward) lies within 1e-3 of
the row's root mean square of g: there a float32 rounding of the scores moves that expert's gradient by up to the
inverse of that ratio times itself, and a token alone on an expert carries it into a whole row of grad_weight.
"""
import torch

N_GROUP = 1
TOPK_GROUP = 1
TOP_K = 8
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 30.0
LOGIT_MEAN = -3.0
COMMON_ROW = 0.41
LOGIT_STD = 1.5
EXPERT_SPREAD = 0.165
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
BIAS_OFFSET = 8.26
BIAS_OFFSETS = {"_biashi": 34.46, "_biaslo": -1.5, "_biaszero": 0.0}
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_PEAK = -20.0
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (-2, -1, 0, 1, 2))  # chosen-score sums around the 1e-20
SUBNORMAL_LOGIT = -88.0  # the float32 sigmoid is subnormal from -87.34 to -88.72 and 0 below
HOT_LOGITS = (3.0, 3.5, 4.0, 4.5)
LOGIT_TOLERANCE = 4.0e-4
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -23
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64  # tokens left out of the loss: exactly zero gradient rows
EDGE_TOKENS = 8  # the first and last tokens kept ordinary (never saturated, built, confident or zero)
STEERED = ((1, (0, 63, 64, 127, 128, 191, 192, 255)), (-2, (0, 1, 2, 3, 252, 253, 254, 255)))
STEER_HIGH = 4.0
STEER_LOW = -4.0
TOKEN_SUM_SCALE = 2.0 ** 12
CANCEL_MARGIN = 1.0e-3  # least |g_i - sum(g s) / D| over the row's RMS of g


def _route(logits, bias):
    return (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, bias, rms):
    """Whether some chosen and some unchosen selection score of a row lie closer than their summed tolerances."""
    scores = logits.sigmoid()
    choice = scores + bias
    tolerance = scores * (1 - scores) * LOGIT_TOLERANCE * rms + SCORE_TOLERANCE + SUM_TOLERANCE * choice.abs()
    chosen = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest < highest


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        rms = rows.square().mean(dim=-1, keepdim=True).sqrt()
        bad.append(_tied(rows @ weight.T, bias, rms).nonzero().flatten() + start)
    return torch.cat(bad)


def _near_epsilon(hidden_states, weight64, bias64, eligible, generator):
    """Indices of NEAR_EPSILON_SUMS-many rows, picked among the eligible ones and moved along the least-norm direction
    that shifts every logit alike until the TOP_K scores the bias alone chooses sum to NEAR_EPSILON_SUMS."""
    device = hidden_states.device
    candidates = eligible.nonzero().flatten()
    rows = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:len(NEAR_EPSILON_SUMS)]]
    ones = torch.ones(weight64.shape[0], dtype=torch.float64, device=device)
    unit = weight64.T @ torch.linalg.solve(weight64 @ weight64.T, ones)
    drawn = hidden_states[rows].double()
    targets = torch.tensor(NEAR_EPSILON_SUMS, dtype=torch.float64, device=device)
    # Their scores lie near exp(logit), far below the float32 unit of the bias, so the bias alone chooses the experts.
    shift = targets.log() - (drawn @ weight64[bias64.topk(TOP_K).indices].T).logsumexp(dim=-1)
    hidden_states[rows] = (drawn + shift.unsqueeze(-1) * unit).to(torch.bfloat16)
    if _near_ties(hidden_states[rows], weight64, bias64).numel():
        raise RuntimeError("a constructed near-epsilon row has a near tie")
    return rows


def _subnormal(hidden_states, weight64, bias64, eligible, generator):
    """Index of one row, picked among the eligible ones and set to the least-norm row whose logits all equal
    SUBNORMAL_LOGIT."""
    device = hidden_states.device
    candidates = eligible.nonzero().flatten()
    row = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:1]]
    target = torch.full((weight64.shape[0], 1), SUBNORMAL_LOGIT, dtype=torch.float64, device=device)
    hidden_states[row] = (weight64.T @ torch.linalg.solve(weight64 @ weight64.T, target)).T.to(torch.bfloat16)
    if _near_ties(hidden_states[row], weight64, bias64).numel():
        raise RuntimeError("the constructed subnormal-score row has a near tie")
    return row


def _cancelling(states, weight64, bias64, grad, row_factor):
    """Indices of the rows (with a nonzero factor) where some chosen expert's g_i - sum(g s) / D lies within
    CANCEL_MARGIN of the row's root mean square of g, D = sum(s) + 1e-20 over the chosen experts."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        scores = (states[start:start + CHUNK].double() @ weight64.T).sigmoid()
        chosen = (scores + bias64).topk(TOP_K, dim=-1).indices.sort(dim=-1).values
        s = scores.gather(1, chosen)
        g = grad[start:start + CHUNK].double()
        diff = g - (g * s).sum(dim=-1, keepdim=True) / (s.sum(dim=-1, keepdim=True) + 1.0e-20)
        rms = g.square().mean(dim=-1, keepdim=True).sqrt()
        tight = (diff.abs() < CANCEL_MARGIN * rms).any(dim=-1) & (row_factor[start:start + CHUNK, 0] != 0)
        bad.append(tight.nonzero().flatten() + start)
    return torch.cat(bad)


def _steer(hidden_states, weight64, bias64):
    """Move each STEERED token by the least-norm change that sets its lifted experts' logits to STEER_HIGH and lowers
    its other logits alike until their largest is STEER_LOW (no random numbers)."""
    tokens, experts = hidden_states.shape[0], weight64.shape[0]
    device = hidden_states.device
    rows = torch.tensor([index % tokens for index, _ in STEERED], device=device)
    drawn = hidden_states[rows].double()
    logits = drawn @ weight64.T
    lifted = torch.zeros(len(STEERED), experts, dtype=torch.bool, device=device)
    for i, (_, ids) in enumerate(STEERED):
        lifted[i, list(ids)] = True
    shift = (logits.masked_fill(lifted, float("-inf")).amax(dim=-1, keepdim=True) - STEER_LOW).clamp(min=0)
    target = torch.where(lifted, STEER_HIGH, logits - shift)
    delta = torch.linalg.solve(weight64 @ weight64.T, (target - logits).T).T
    hidden_states[rows] = (drawn + delta @ weight64).to(torch.bfloat16)
    chosen = _route(hidden_states[rows].double() @ weight64.T, bias64)
    if not bool(torch.zeros_like(lifted).scatter_(1, chosen, True).eq(lifted).all()):
        raise RuntimeError("a steered token does not choose its lifted experts")
    if _near_ties(hidden_states[rows], weight64, bias64).numel():
        raise RuntimeError("a steered token has a near tie")


def make_inputs(case, inputs, generator, device):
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
    learned = bias - bias.mean() + offset
    zero_scores = torch.full((1, experts), -1.0e4, dtype=torch.float64, device=device)
    for _ in range(MAX_REDRAWS):
        bias = (learned + BIAS_NOISE * torch.randn(experts, **f64)).float()
        if not bool(_tied(zero_scores, bias.double(), 1.0).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")

    interior = torch.zeros(tokens, dtype=torch.bool, device=device)
    interior[EDGE_TOKENS:tokens - EDGE_TOKENS] = True
    for index, _ in STEERED:
        interior[index % tokens] = False
    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case_id.endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        candidates = interior.nonzero().flatten()
        order = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)]
        saturated[order[:count]] = True
        small_scores = order[count:count + len(SMALL_SCORE_LOGITS) + 1]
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
        # The least-norm rows whose logits all equal the targets, and a drawn row moved along the least-norm direction
        # that shifts every logit alike until its largest logit is FAINT_PEAK.
        targets = torch.tensor(SMALL_SCORE_LOGITS + (1.0,), dtype=torch.float64, device=device)
        rows = (weight64.T @ torch.linalg.solve(gram, targets.expand(experts, -1))).T
        drawn = hidden_states[small_scores[-1]].double()
        rows[-1] = drawn + (FAINT_PEAK - (weight64 @ drawn).max()) * rows[-1]
        hidden_states[small_scores] = rows.to(torch.bfloat16)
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
    _steer(hidden_states, weight64, bias64)

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    # Each row's factor over its N(0, 1) parts, kept for the cancellation redraw at the end.
    row_factor = token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    confident[:EDGE_TOKENS] = False
    confident[tokens - EDGE_TOKENS:] = False
    grad[confident] *= CONFIDENT_SCALE
    row_factor[confident] *= CONFIDENT_SCALE
    built = saturated.clone()
    if small_scores is not None:
        built[small_scores] = True
    grad[built] /= hidden_states[built].float().square().mean(dim=-1, keepdim=True).sqrt()
    row_factor[built] /= hidden_states[built].float().square().mean(dim=-1, keepdim=True).sqrt()
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad *= TOKEN_SUM_SCALE
        row_factor *= TOKEN_SUM_SCALE
    if small_scores is not None:
        # Drawn after every other input.
        near = _near_epsilon(hidden_states, weight64, bias64, interior & ~built, generator)
        grad[near] /= hidden_states[near].float().square().mean(dim=-1, keepdim=True).sqrt()
        row_factor[near] /= hidden_states[near].float().square().mean(dim=-1, keepdim=True).sqrt()
        built[near] = True
        subnormal = _subnormal(hidden_states, weight64, bias64, interior & ~built, generator)
        grad[subnormal] /= hidden_states[subnormal].float().square().mean(dim=-1, keepdim=True).sqrt()
        row_factor[subnormal] /= hidden_states[subnormal].float().square().mean(dim=-1, keepdim=True).sqrt()
        built[subnormal] = True
    # Tokens left out of the loss, drawn last of all among the interior tokens that are neither saturated nor built
    # and zeroed after everything else.
    candidates = (interior & ~built).nonzero().flatten()
    zero = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]]
    grad[zero] = 0.0
    row_factor[zero] = 0.0
    # Rows where some chosen expert's g_i - sum(g s) / D (the renormalization's backward) nearly cancels are redrawn
    # last: there a float32 rounding of the scores moves that expert's gradient by up to |g| / |g_i - sum(g s) / D|
    # times itself, which a token alone on an expert carries into a whole row of grad_weight.
    flagged = _cancelling(hidden_states, weight64, bias64, grad, row_factor)
    for _ in range(MAX_REDRAWS):
        if flagged.numel() == 0:
            break
        fresh = torch.randn(flagged.numel(), TOP_K, generator=generator, device=device)
        fresh += GRAD_SHARED * torch.randn(flagged.numel(), 1, generator=generator, device=device)
        grad[flagged] = fresh * row_factor[flagged]
        flagged = flagged[_cancelling(hidden_states[flagged], weight64, bias64, grad[flagged], row_factor[flagged])]
    if flagged.numel():
        raise RuntimeError(f"{flagged.numel()} gradient rows keep cancelling after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
