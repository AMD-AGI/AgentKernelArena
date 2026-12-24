"""Hidden states, router weight, correction bias and routing-weight gradient of Kimi-Linear-48B-A3B's MoE router
(KimiLinearTopkRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 17 along a random direction.

weight (bfloat16, as the checkpoint stores it) follows the per-tensor shape statistics of the trained router
weights (medians over five layers): each expert's own part is normal, orthogonal to m, its columns scaled by
exp(0.073 z), of norm 2.67 exp(0.187 z); every row also carries one common row of norm 0.44 x 2.67 along a random
direction orthogonal to m, and a component along m that gives every token a logit of -5 plus the expert's offset
(normal, standard deviation 0.15).

e_score_correction_bias (bfloat16, as the checkpoint stores it and the model runs it) is what DeepSeek-V3's
auxiliary-loss-free balancing learns for this router: from zero, 400 updates bias += 0.002 sign(mean load - load)
on the routing of 4096 tokens drawn as above, centred to zero mean (as the trained biases are), plus normal noise of
standard deviation 0.002, rounded to bfloat16 (in "_saturated" cases redrawn until the bias alone, every score
zero, routes without a near tie, below).

Rows of hidden_states whose float64 routing has a near tie are redrawn: rounding may flip such a choice, and the
backward's choice of experts must be the reference's. A selection score's tolerance is sigmoid'(logit) x 4e-4 x the
row's root mean square (the logit's accumulation error) + 2e-6 + 2^-22 of the selection score's magnitude (rounding
of the score and of its sum with the bias); a row is near a tie when some chosen expert's selection score, less its
tolerance, is not above some other expert's plus its tolerance. An ordinary row (not a saturated or constructed one)
is also redrawn when its largest chosen logit leads its second-largest chosen logit by more than 5: there one expert
holds nearly all of the renormalized weight, and the renormalization's backward, g - sum(g s) / D, cancels to a few
float32 units, so that correct float32 implementations differ by about a bfloat16 rounding of that expert's gradient.

The first and the last expert (ids 0 and 255) are chosen by some token of every draw: where the float64 routing
gives one of them to no token, the ordinary token (not the first or the last) with the lowest 8th-largest selection
score gets the least-norm change of its hidden state that sets the expert's selection score 0.05 above that 8th-
largest score, holding the other 255 logits. This draws no random numbers.

Cases whose id ends in "_saturated" make one token in 16 (at least 2, never the first or the last token, always the
third-to-last) saturated: the least-norm change of its
hidden state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90,
leaving the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid while the token's
other chosen experts keep ordinary scores and gradients. A saturated token's gradient row is
divided by its hidden state's root mean square, so that its terms in grad_weight are as large as any other token's.
Three further tokens of these cases (the -120 one the second-to-last) are the least-norm hidden states whose 256
logits all equal -25, -60 and -120 (before rounding to bfloat16): the bias alone routes them. The
first's 8 chosen scores (about 1e-11) sum to far more than 1e-20, so its weights and their gradient are a softmax's
of its 8 logits; those of the second sum to about 7e-26, which the 1e-20 in the weights' denominator outweighs, and
those of the third, in float32, to 0, where the 1e-20 turns 0 / 0 into 0. Cases whose id ends in "_collapsed"
model a router that has collapsed onto 4 experts: every token also carries a shared component 16 v along a random
unit vector v orthogonal to m, and 4 random experts' rows also carry (6, 7, 8, 9) / 16 v (set after the bias is
learned), raising their logits by 6 to 9 for every token. Cases whose id ends in "_negbias" subtract 1.5 from the
bias before it is rounded to bfloat16 (whose spacing there, 2^-7, merges many of the experts' values): every
selection score is negative.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]):
with the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean
loss) and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(2304) (2^-15.4). Each token's row is scaled
by exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two
of them), which the renormalization's backward removes: only the differences between a token's 8 values reach the
scores. One token in 8, never one of the last 8, is a confidently predicted one, whose loss gradient, and so its
row, is 2^-20 smaller.
The constructed small-score rows' gradients are 2^-8 smaller: their logits' float32 error passes whole into their
gradient (their weights are a softmax of their 8 logits) and at full size would set grad_weight's error. A
fair coin gives the whole draw a token-sum loss's magnitude instead, 2^12 times larger (a power of two: no rounding
changes). Last, one token in 64 (at least 1; never the first, one of the last 8 or a constructed row) is left out of
the loss: its gradient row is exactly zero.
"""
import torch

TOP_K = 8
WEIGHT_DTYPE = torch.bfloat16
BIAS_DTYPE = torch.bfloat16
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 17.0
OWN_NORM = 2.67
ROW_SPREAD = 0.187
COLUMN_SPREAD = 0.073
COMMON_ROW = 0.44
LOGIT_MEAN = -5.0
EXPERT_OFFSET = 0.15
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_OFFSET = 0.0
BIAS_NOISE = 2.0e-3
NEGATIVE_BIAS = -1.5
LOGIT_TOLERANCE = 4.0e-4
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -22
SMALL_SCORE_LOGITS = (-25.0, -60.0, -120.0)
SHARED_NORM = 16.0
HOT_LOGITS = (6.0, 7.0, 8.0, 9.0)
CHUNK = 32768
PIN_MARGIN = 0.05
LEAD_GAP = 5.0
PIN_SCORE_CAP = 0.9999
LEFT_OUT_EVERY = 64
TAIL_ORDINARY = 8
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8  # one token in 8 is predicted confidently: its loss gradient is CONFIDENT_SCALE smaller
CONFIDENT_SCALE = 2.0 ** -20
STRESS_SCALE = 2.0 ** -8  # the constructed small-score rows' gradient scale


def _tolerance(logits, bias, rms):
    """How far a correct implementation's selection score may lie from the float64 one."""
    scores = logits.sigmoid()
    return scores * (1 - scores) * LOGIT_TOLERANCE * rms + SCORE_TOLERANCE + SUM_TOLERANCE * (scores + bias).abs()


def _route(logits, bias):
    return (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, bias, rms):
    """Whether some chosen and some other expert's selection scores lie closer than their summed tolerances."""
    choice = logits.sigmoid() + bias
    tolerance = _tolerance(logits, bias, rms)
    chosen = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest <= highest


def _one_hot(logits, bias):
    """Whether a row's largest chosen logit leads its second-largest chosen logit by more than LEAD_GAP."""
    chosen = logits.gather(1, (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices)
    top = chosen.topk(2, dim=-1).values
    return top[:, 0] - top[:, 1] > LEAD_GAP


def _near_ties(states, weight, bias, ordinary=None):
    """Indices of the rows of states (bfloat16) whose routing has a near tie, or, among the rows marked ordinary,
    whose chosen weights are nearly one-hot."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        rms = rows.square().mean(dim=-1, keepdim=True).sqrt()
        logits = rows @ weight.T
        flag = _tied(logits, bias, rms)
        if ordinary is not None:
            flag |= _one_hot(logits, bias) & ordinary[start:start + CHUNK]
        bad.append(flag.nonzero().flatten() + start)
    return torch.cat(bad)


def _unit_orthogonal(hidden, against, generator, device):
    vector = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    vector -= (vector @ against) / (against @ against) * against
    return vector / vector.norm()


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
    learned -= learned.mean()
    shift = BIAS_OFFSET + (NEGATIVE_BIAS if case["id"].endswith("_negbias") else 0.0)
    zero_scores = torch.full((1, experts), -1.0e4, dtype=torch.float64, device=device)
    for _ in range(MAX_REDRAWS):
        noise = BIAS_NOISE * torch.randn(experts, generator=generator, device=device, dtype=torch.float64)
        bias = (shift + learned + noise).to(BIAS_DTYPE)
        # Only the constructed small-score rows of "_saturated" cases are routed by the bias alone.
        if not case["id"].endswith("_saturated") or not bool(_tied(zero_scores, bias.double(), 1.0).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")
    if case["id"].endswith("_negbias") and float(bias.max()) >= -1.0:
        raise RuntimeError("a shifted bias leaves a selection score that may be positive")

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    special = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case["id"].endswith("_saturated"):
        # The third-to-last token is saturated and the second-to-last is the -120 row; the first and the last
        # tokens stay ordinary.
        count = max(2, tokens // SATURATED_EVERY)
        order = torch.randperm(tokens - 4, generator=generator, device=device) + 1
        saturated[order[:count - 1]] = True
        saturated[tokens - 3] = True
        small_scores = torch.cat([order[count - 1:count + 1], torch.tensor([tokens - 2], device=device)])
        special[saturated] = True
        special[small_scores] = True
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
    bias64 = bias.double()
    if small_scores is not None:
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        hidden_states[small_scores] = (weight64.T @ torch.linalg.solve(gram, targets)).T.to(torch.bfloat16)
    ordinary = ~special
    bad = _near_ties(hidden_states, weight64, bias64, ordinary)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie although the bias alone has none")
    for _ in range(MAX_REDRAWS):
        if bad.numel():
            hidden_states[bad] = fill(bad)
            bad = bad[_near_ties(hidden_states[bad], weight64, bias64, ordinary[bad])]
            if bad.numel():
                continue
        pinned = _pin_edge_experts(hidden_states, weight64, bias64, gram, special)
        if pinned.numel() == 0:
            break
        bad = pinned[_near_ties(hidden_states[pinned], weight64, bias64, ordinary[pinned])]
    else:
        raise RuntimeError(f"rows keep a near tie or an edge expert stays unchosen after {MAX_REDRAWS} rounds")

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    row_scale = torch.ones(tokens, 1, device=device)
    confident = torch.randperm(tokens - TAIL_ORDINARY, generator=generator, device=device)[:tokens // CONFIDENT_EVERY]
    row_scale[confident] = CONFIDENT_SCALE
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
    # Last, tokens left out of the loss: exactly zero gradient rows, away from the first token, the last
    # TAIL_ORDINARY tokens and the constructed rows.
    candidates = (~special[1:tokens - TAIL_ORDINARY]).nonzero().flatten() + 1
    left_out = max(1, tokens // LEFT_OUT_EVERY)
    grad[candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:left_out]]] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}


def _selection(states, weight64, bias64):
    rows = states.double()
    return (rows @ weight64.T).sigmoid() + bias64


def _pin_edge_experts(hidden_states, weight64, bias64, gram, special):
    """Give experts 0 and the last one a token each where no token chooses them; returns the changed rows."""
    tokens, experts = hidden_states.shape[0], weight64.shape[0]
    changed = []
    for expert in (0, experts - 1):
        lowest = torch.empty(tokens, dtype=torch.float64, device=hidden_states.device)
        chosen_any = False
        for start in range(0, tokens, CHUNK):
            choice = _selection(hidden_states[start:start + CHUNK], weight64, bias64)
            top = choice.topk(TOP_K, dim=-1)
            chosen_any |= bool((top.indices == expert).any())
            lowest[start:start + CHUNK] = top.values[:, -1]
        if chosen_any:
            continue
        need = (lowest + PIN_MARGIN - bias64[expert]).masked_fill(special, float("inf"))
        need[0] = need[-1] = float("inf")
        row = int(need.argmin())
        if float(need[row]) > PIN_SCORE_CAP:
            raise RuntimeError(f"no token can choose expert {expert} below a score of {PIN_SCORE_CAP}")
        state = hidden_states[row].double()
        score = max(float(need[row]), 1.0 - PIN_SCORE_CAP)
        target = torch.logit(torch.tensor(score, dtype=torch.float64))
        delta = torch.zeros(experts, dtype=torch.float64, device=hidden_states.device)
        delta[expert] = target - state @ weight64[expert]
        hidden_states[row] = (state + weight64.T @ torch.linalg.solve(gram, delta)).to(torch.bfloat16)
        changed.append(row)
    return torch.tensor(changed, dtype=torch.long, device=hidden_states.device)
