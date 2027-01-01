"""Hidden states, router weight, correction bias and routing-weight gradient of MiMo-V2-Flash's MoE router
(MiMoV2FlashTopkRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 22 along a random direction.

weight (float32, as the checkpoint stores it and the model keeps it) follows the per-tensor shape statistics of the
trained router weights (medians over five layers): each expert's own part is normal, orthogonal to m, its columns
scaled by exp(0.167 z), of norm 1.74 exp(0.185 z); every row also carries one common row of norm 0.57 x 1.74 along
a random direction orthogonal to m, and a component along m that gives every token a logit of -3 plus the expert's
offset (normal, standard deviation 0.15).

e_score_correction_bias (float32, as the checkpoint stores it and the model keeps it) is what DeepSeek-V3's
auxiliary-loss-free balancing learns for this router: from zero, 400 updates bias += 0.002 sign(mean load - load)
on the routing of 4096 tokens drawn as above, plus a common offset of 9 (the median, 9.1, of trained layers 1, 12,
24, 36 and 47) and normal noise of standard deviation 0.002 (in "_saturated" cases redrawn until the bias alone,
every score zero, routes without a near tie, below).

Eight pinned tokens, at fixed positions spread over the token axis (never among the first and last 8), are moved
so that their top 8 is a fixed set of experts: the least-norm change of the token's hidden state that sets those 8
experts' logits to 2.0, 2.25, ..., 3.75 and every other expert's logit x to min(x, 0) - 6. The sets are ids 0-7,
248-255, the block edges 0, 63, 64, 127, 128, 191, 192 and 255, the runs 60-67, 124-131, 188-195 and 28-35, and
every eighth id from 64 to 120 (all 8 in one aligned block of 64 ids). So the first and last expert are chosen, by a
token with an ordinary gradient, in every draw.

Rows of hidden_states whose float64 routing has a near tie are redrawn: rounding may flip such a choice, and the
backward's choice of experts must be the reference's. A logit's tolerance is 2^-16 times the sum over the channels
of |hidden_states x weight| (the product's float32 accumulation error, in any order or split), a selection score's
is sigmoid'(logit) times that plus 2e-6 plus 2^-22 of the selection score's magnitude (the float32 rounding of the
score and of its sum with the bias); a row is near a tie when some chosen expert's selection score, less its
tolerance, is not above some other expert's plus its tolerance.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its
hidden state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90,
leaving the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid while the token's
other chosen experts keep ordinary scores and gradients. A saturated token's gradient row is divided by its hidden
state's root mean square, so that its terms in grad_weight are as large as any other token's. Three further tokens
of these cases are the least-norm hidden states whose 256 logits all equal -25, -60 and -120 (before rounding to
bfloat16): the bias alone routes them. The first's 8 chosen scores (about 1e-11) sum to far more than 1e-20, so its
weights and their gradient are a softmax's of its 8 logits; those of the second sum to about 7e-26, which the 1e-20
in the weights' denominator outweighs, and those of the third, in float32, to 0, where the 1e-20 turns 0 / 0 into
0. Neither kind is placed on a pinned token or among the first and last 8. Cases whose id ends in "_collapsed"
model a router that has collapsed onto 4 experts: every token also carries a shared component 16 v along a random
unit vector v orthogonal to m, and 4 random experts' rows also carry (6, 7, 8, 9) / 16 v (set after the bias is
learned), raising their logits by 6 to 9 for every token. Cases whose id ends in "_negbias" subtract 11 from the
bias before its noise is drawn and rounded: every selection score is negative. Cases whose id ends in "_mixedbias"
leave out the offset of 9, as near the start of training: every row's selection scores take both signs.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]):
with the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean
loss) and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(4096) (2^-15). Each token's row is scaled by
exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two
of them), which the renormalization's backward removes: only the differences between a token's 8 values reach the
scores. One token in 8 is a confidently predicted one, whose loss gradient, and so its row, is 2^-20 smaller. The
constructed small-score rows' gradients are 2^-8 smaller: their logits' float32 error passes whole into their
gradient (their weights are a softmax of their 8 logits) and at full size would set grad_weight's error. A fair
coin then gives the whole draw a token-sum loss's magnitude instead, 2^12 times larger (a power of two: no rounding
changes). Last, one token in 64 (at least one) is left out of the loss: its row is exactly zero. Confident and
left-out tokens are never pinned tokens or among the first and last 8.
"""
import torch

TOP_K = 8
WEIGHT_DTYPE = torch.float32
BIAS_DTYPE = torch.float32
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 22.0
OWN_NORM = 1.74
ROW_SPREAD = 0.185
COLUMN_SPREAD = 0.167
COMMON_ROW = 0.57
LOGIT_MEAN = -3.0
EXPERT_OFFSET = 0.15
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_OFFSET = 9.0
BIAS_NOISE = 2.0e-3
NEGATIVE_BIAS = -11.0
LOGIT_TOLERANCE = 2.0 ** -16
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -22
SMALL_SCORE_LOGITS = (-25.0, -60.0, -120.0)
SHARED_NORM = 16.0
HOT_LOGITS = (6.0, 7.0, 8.0, 9.0)
EDGE = 8  # the first and last EDGE tokens are ordinary ones
PINNED_SETS = (
    tuple(range(0, 8)),
    tuple(range(248, 256)),
    (0, 63, 64, 127, 128, 191, 192, 255),
    tuple(range(60, 68)),
    tuple(range(124, 132)),
    tuple(range(188, 196)),
    tuple(range(28, 36)),
    tuple(range(64, 128, 8)),
)
PINNED_LOGITS = tuple(2.0 + 0.25 * j for j in range(TOP_K))
PINNED_DROP = 6.0
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8  # one token in 8 is predicted confidently: its loss gradient is CONFIDENT_SCALE smaller
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64  # one token in 64 (at least one) is left out of the loss: its gradient row is exactly zero
STRESS_SCALE = 2.0 ** -8  # the constructed small-score rows' gradient scale


def _tolerance(logits, magnitude, bias):
    """How far a correct implementation's selection score may lie from the float64 one."""
    scores = logits.sigmoid()
    return (scores * (1 - scores) * LOGIT_TOLERANCE * magnitude + SCORE_TOLERANCE
            + SUM_TOLERANCE * (scores + bias).abs())


def _route(logits, bias):
    return (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, magnitude, bias):
    """Whether some chosen and some other expert's selection scores lie closer than their summed tolerances."""
    choice = logits.sigmoid() + bias
    tolerance = _tolerance(logits, magnitude, bias)
    chosen = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest <= highest


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        tied = _tied(rows @ weight.T, rows.abs() @ weight.abs().T, bias)
        bad.append(tied.nonzero().flatten() + start)
    return torch.cat(bad)


def _unit_orthogonal(hidden, against, generator, device):
    vector = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    vector -= (vector @ against) / (against @ against) * against
    return vector / vector.norm()


def pinned_positions(tokens):
    """The pinned tokens' positions: spread over the token axis, never among the first and last EDGE."""
    return [EDGE + (2 * j + 1) * (tokens - 2 * EDGE) // (2 * len(PINNED_SETS)) for j in range(len(PINNED_SETS))]


def pin(rows, weight64, gram):
    """The least-norm change of each row (float32, one per pinned set) that gives that set's experts the logits
    PINNED_LOGITS and lowers every other expert's logit x to min(x, 0) - PINNED_DROP."""
    logits = rows.double() @ weight64.T
    target = logits.clamp(max=0.0) - PINNED_DROP
    for row, experts in enumerate(PINNED_SETS):
        target[row, list(experts)] = torch.tensor(PINNED_LOGITS, dtype=torch.float64, device=rows.device)
    return rows + (torch.linalg.solve(gram, (target - logits).T).T @ weight64).float()


def pinned_choice_holds(hidden_states, positions, weight64, bias64):
    """Whether every pinned token's top 8 is its set."""
    logits = hidden_states[positions].double() @ weight64.T
    chosen = _route(logits, bias64).sort(dim=-1).values
    expected = torch.tensor([sorted(s) for s in PINNED_SETS], device=chosen.device)
    return bool((chosen == expected).all())


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    mean *= MEAN_NORM / mean.norm()

    # Each expert's row: its own part orthogonal to the mean (columns and rows log-normally scaled), one common
    # row along a random direction orthogonal to the mean, and a component along the mean that gives every
    # token a logit of LOGIT_MEAN plus the expert's offset.
    own = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
    own *= torch.randn(hidden, generator=generator, device=device, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    own -= (own @ mean).unsqueeze(-1) * mean / (mean @ mean)
    own *= (OWN_NORM / own.norm(dim=-1, keepdim=True)) * torch.randn(
        experts, 1, generator=generator, device=device, dtype=torch.float64).mul_(ROW_SPREAD).exp_()
    common = _unit_orthogonal(hidden, mean, generator, device) * (COMMON_ROW * OWN_NORM)
    offset = LOGIT_MEAN + EXPERT_OFFSET * torch.randn(experts, 1, generator=generator, device=device,
                                                      dtype=torch.float64)
    weight64 = own + common + offset * mean / (mean @ mean)
    del own

    # Auxiliary-loss-free balancing (DeepSeek-V3's): nudge each expert's bias against its load.
    calibration = torch.randn(BALANCE_TOKENS, hidden, generator=generator, device=device).mul_(scale)
    calibration = (calibration.double() + mean).to(torch.bfloat16).double()
    logits = calibration @ weight64.to(WEIGHT_DTYPE).double().T
    learned = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        load = torch.bincount(_route(logits, learned).flatten(), minlength=experts).double()
        learned += BALANCE_RATE * torch.sign(load.mean() - load)
    del calibration, logits
    shift = (0.0 if case["id"].endswith("_mixedbias") else BIAS_OFFSET) + (
        NEGATIVE_BIAS if case["id"].endswith("_negbias") else 0.0)
    zero_scores = torch.full((1, experts), -1.0e4, dtype=torch.float64, device=device)
    for _ in range(MAX_REDRAWS):
        noise = BIAS_NOISE * torch.randn(experts, generator=generator, device=device, dtype=torch.float64)
        bias = (shift + learned + noise).to(BIAS_DTYPE)
        # Only the constructed small-score rows of "_saturated" cases are routed by the bias alone.
        if not case["id"].endswith("_saturated") or not bool(
                _tied(zero_scores, torch.zeros_like(zero_scores), bias.double()).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")
    if case["id"].endswith("_negbias") and float(bias.max()) >= -1.0:
        raise RuntimeError("a shifted bias leaves a selection score that may be positive")

    positions = pinned_positions(tokens)
    ordinary = torch.ones(tokens, dtype=torch.bool, device=device)
    ordinary[:EDGE] = False
    ordinary[tokens - EDGE:] = False
    ordinary[positions] = False
    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case["id"].endswith("_saturated"):
        order = torch.randperm(tokens, generator=generator, device=device)
        order = order[ordinary[order]]
        count = max(2, tokens // SATURATED_EVERY)
        saturated[order[:count]] = True
        small_scores = order[count:count + len(SMALL_SCORE_LOGITS)]
    shared = None
    if case["id"].endswith("_collapsed"):
        shared = _unit_orthogonal(hidden, mean, generator, device)
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        weight64[hot] += torch.tensor(HOT_LOGITS, dtype=torch.float64, device=device).unsqueeze(-1) * (
            shared / SHARED_NORM)
    weight = weight64.to(WEIGHT_DTYPE)
    weight64 = weight.double()
    gram = weight64 @ weight64.T
    mean = mean.float()
    if shared is not None:
        shared = (SHARED_NORM * shared).float()

    def draw(count):
        rows = torch.randn(count, hidden, generator=generator, device=device).mul_(scale).add_(mean)
        if shared is not None:
            rows += shared
        return rows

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
    hidden_states[positions] = pin(hidden_states[positions].float(), weight64, gram).to(torch.bfloat16)
    bias64 = bias.double()
    if small_scores is not None:
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        hidden_states[small_scores] = (weight64.T @ torch.linalg.solve(gram, targets)).T.to(torch.bfloat16)
    bad = _near_ties(hidden_states, weight64, bias64)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie although the bias alone has none")
    if not pinned_choice_holds(hidden_states, positions, weight64, bias64) or bool(
            torch.isin(torch.tensor(positions, device=device), bad).any()):
        raise RuntimeError("a pinned token does not choose its set by the margin")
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
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    row_scale = torch.ones(tokens, 1, device=device)
    order = torch.randperm(tokens, generator=generator, device=device)
    row_scale[order[ordinary[order]][:tokens // CONFIDENT_EVERY]] = CONFIDENT_SCALE
    if small_scores is not None:
        # The constructed small-score rows carry their logits' float32 error whole into their gradient (their
        # weights are a softmax of their 8 logits), which at full size would set grad_weight's error.
        row_scale[small_scores] = STRESS_SCALE
    grad *= row_scale
    if bool(saturated.any()):
        grad[saturated] /= hidden_states[saturated].float().square().mean(dim=-1, keepdim=True).sqrt()
    # A fair coin gives the draw a token-sum loss's magnitude (a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad *= TOKEN_SUM_SCALE
    # Tokens left out of the loss, drawn last: exactly zero rows.
    order = torch.randperm(tokens, generator=generator, device=device)
    grad[order[ordinary[order]][:max(1, tokens // ZERO_EVERY)]] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
