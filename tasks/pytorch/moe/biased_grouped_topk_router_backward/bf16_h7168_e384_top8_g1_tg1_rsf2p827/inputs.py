"""Hidden states, router weight, correction bias and routing-weight gradient of Kimi K2's and Kimi K2.5's MoE router
(DeepseekV3TopkRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal
(the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to unit
mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic).

weight is normal with the config's initializer_range, 0.02 (the checkpoint's license gives no trained statistics),
each expert's row scaled by exp(0.2 z), plus -3 m/|m|^2: a token's logits have a mean of about -3 and a standard
deviation of about 1.9 across the experts.

e_score_correction_bias is what the auxiliary-loss-free balancing learns for this router: from zero, 400 updates
bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal noise of standard
deviation 0.002 so that no two experts share a value. It is centred and given a common offset, as trained biases
have (the balancing update does not keep the mean): 0 by default, 32 in cases whose id ends in "_biashi", -1.5 in
cases ending in "_biaslo", where every selection score is negative, and -9.34 in cases ending in "_biasdeep". The
offset leaves the routing unchanged (every selection score moves alike) but sets the float32 rounding of the
selection scores. The bias is redrawn until it alone (every score zero) routes without a near tie (below).

With n_group = topk_group = 1 the module's group step keeps every expert. A row of hidden_states is redrawn unless
each of its 8 chosen selection scores (sigmoid(logit) + bias, float64 from the bfloat16 inputs) minus its tolerance
exceeds each unchosen one plus its own. A score's tolerance is the most its sigmoid moves when its logit moves by
2^-16 times the sum over the channels of |hidden_states x weight| (float32 logits accumulated in any order, split
over the channels or summed one product at a time), plus 2e-6 (the score's own rounding) and 2^-23 times the
selection score's magnitude (the sum with the bias), so the choice is the same for every such implementation.

The first and the last token of every case are pinned (drawing no random numbers): the least-norm change of the
drawn token's hidden state (float64, before its rounding to bfloat16) that moves the logit of expert 0 (the first
token) or of the last expert (the last token) to the token's largest chosen logit plus 0.5 (1, 2 or 3, then 3 with
every other logit 1 or 2 lower, where the bias leaves that expert out of the token's 8), so that each draw routes a
token to both edge experts. Their gradient rows are 16 times larger, so that both edge experts' rows of grad_weight
and both edge tokens carry a visible share of the outputs in every draw.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its hidden
state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90, leaving
the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid while the token's other chosen
experts keep ordinary scores and gradients. Eight further tokens are built, all least-norm hidden states whose 384
logits are given (the states rounded to bfloat16),
and the bias alone chooses their experts (their scores lie far below its gaps): two with every logit at -60 and -120
(the first's 8 chosen scores sum to about 7e-26, which the 1e-20 in the weights' denominator outweighs; in float32
the second's are 0, where without the 1e-20 the weights are 0 / 0); a faint token whose 8 chosen logits are -20,
-20.5, ..., -23.5 and the other logits -28, so that a sigmoid without relative precision for negative logits
(0.5 tanh(x/2) + 0.5) turns its weights and gradients into 0; and five near-epsilon tokens whose 8 chosen logits are
L, L + 0.25, ..., L + 1.75 with L chosen so that their scores sum to about 1/4, 1/2, 1, 2 and 4 times 1e-20 (the
other logits L - 4): there the 1e-20 is as large as the sum, so a denominator max(sum, 1e-20) scales their weights by
about 1.25 to 2, and an epsilon of another size moves them too. The saturated and built tokens are never the first
or the last token, and their gradient rows are divided by their hidden state's root mean square.

Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts through the hidden states' mean
direction: 4 random experts' rows gain (6, 6.5, 7, 7.5) / 30 times its unit vector m/|m| (after the bias is learned),
which every token carries with norm 30, so their logits are about 3, 3.5, 4 and 4.5 plus their own spread for every
token, where the sigmoid's derivative stays large enough for their terms to reach grad_hidden_states.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with
the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss)
and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(7168) (2^-14.6). Each token's row is scaled by
exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two of
them), which the renormalization's backward removes: only the differences between a token's 8 values reach the
scores. One token in eight (a confidently predicted token; never the first or last) is scaled by a further 2^-20. A
fair coin gives the whole draw a token-sum loss's magnitude instead, 2^12 times larger. A token's row whose
renormalization gradient g - sum(g s) / D (s its 8 chosen scores and D = sum(s) + 1e-20, in float64 from the bfloat16
inputs) lies within 1% of the root mean square of its 8 values at some chosen expert is drawn again, with the row's
own scale factors, until none does: where that difference nearly cancels, each implementation's rounding of the
scores becomes an error far above the outputs' rounding. Then one token in 64 on average (at least one; never the
first, the last or a built one) is left out of the loss: its row is exactly zero. Last, where some expert's row of
grad_weight (float64) has a norm below a quarter of the root sum of squares of its tokens' terms (grad_logits times
the hidden state; the built tokens' hidden states are nearly parallel, so a row of few such tokens can cancel), the
nonzero gradient rows of that expert's tokens are drawn again in the same way, until no expert's row and no token's
renormalization gradient cancels: there each implementation's rounding of the scores would be amplified as well.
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
INITIALIZER_RANGE = 0.02
EXPERT_SPREAD = 0.2
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
BIAS_OFFSET = 0.0
BIAS_OFFSETS = {"_biashi": 32.0, "_biaslo": -1.5, "_biasdeep": -9.34}
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_CHOSEN = tuple(-20.0 - 0.5 * k for k in range(TOP_K))
FAINT_OTHER = -28.0
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (-2, -1, 0, 1, 2))  # chosen-score sums around the 1e-20
NEAR_EPSILON_STEP = 0.25  # the spacing of a near-epsilon token's 8 chosen logits
NEAR_EPSILON_GAP = 4.0
HOT_LOGITS = (3.0, 3.5, 4.0, 4.5)
ACCUMULATION = 2.0 ** -16  # logit tolerance per unit of sum |hidden_states x weight|
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -23
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
TOKEN_SUM_SCALE = 2.0 ** 12
CANCEL_MARGIN = 0.01  # least |g - sum(g s) / D| at a chosen expert, over the RMS of the token's 8 such values
ROW_CANCEL_MARGIN = 0.25  # least norm of an expert's grad_weight row over the root sum of squares of its terms' norms
ZERO_EVERY = 64
EDGE_TARGETS = ((0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (3.0, -1.0), (3.0, -2.0))  # (rise, others' shift)
EDGE_GRAD_SCALE = 16.0


def _route(logits, bias):
    return (logits.sigmoid() + bias).topk(TOP_K, dim=-1).indices


def _tied(logits, absolute, bias):
    """Whether some chosen selection score minus its tolerance fails to exceed some unchosen one plus its own."""
    scores = logits.sigmoid()
    choice = scores + bias
    reach = ACCUMULATION * absolute
    moved = torch.maximum((logits + reach).sigmoid() - scores, scores - (logits - reach).sigmoid())
    tolerance = moved + SCORE_TOLERANCE + SUM_TOLERANCE * choice.abs()
    chosen = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, choice.topk(TOP_K, dim=-1).indices, True)
    lowest = (choice - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (choice + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    return lowest <= highest


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    magnitude = weight.abs()
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        bad.append(_tied(rows @ weight.T, rows.abs() @ magnitude.T, bias).nonzero().flatten() + start)
    return torch.cat(bad)


def _built(weight64, gram, bias64, device):
    """Logits of the built tokens: -60 and -120 everywhere, the faint token and the five near-epsilon tokens."""
    experts = weight64.shape[0]
    chosen = bias64.topk(TOP_K).indices.sort().values  # their scores lie far below the bias's gaps
    rows = [torch.full((experts,), value, dtype=torch.float64, device=device) for value in SMALL_SCORE_LOGITS]
    faint = torch.full((experts,), FAINT_OTHER, dtype=torch.float64, device=device)
    faint[chosen] = torch.tensor(FAINT_CHOSEN, dtype=torch.float64, device=device)
    rows.append(faint)
    steps = NEAR_EPSILON_STEP * torch.arange(TOP_K, dtype=torch.float64, device=device)
    for target in NEAR_EPSILON_SUMS:
        start = float(torch.log(torch.tensor(target, dtype=torch.float64)) - steps.exp().sum().log().cpu())
        row = torch.full((experts,), start - NEAR_EPSILON_GAP, dtype=torch.float64, device=device)
        row[chosen] = start + steps
        rows.append(row)
    logits = torch.stack(rows)
    return ((weight64.T @ torch.linalg.solve(gram, logits.T)).T).to(torch.bfloat16)


def _pin(row, expert, weight64, gram, bias64):
    """The least-norm change of row (float64) that moves expert's logit to the token's largest chosen logit plus a rise
    and every other logit by a shift, the first pair of EDGE_TARGETS that puts expert among the token's TOP_K."""
    logits = weight64 @ row
    top = logits[_route(logits.unsqueeze(0), bias64)[0]].max()
    for rise, shift in EDGE_TARGETS:
        delta = torch.full_like(logits, shift)
        delta[expert] = top + rise - logits[expert]
        moved = row + weight64.T @ torch.linalg.solve(gram, delta)
        if expert in _route((weight64 @ moved).unsqueeze(0), bias64)[0].tolist():
            return moved
    raise RuntimeError(f"expert {expert} cannot be pinned")

def _cancelling(states, weight64, bias64, grad):
    """Indices of the rows whose renormalization gradient g - sum(g s) / D (float64 routing and scores of the bfloat16
    states, D the chosen scores' sum + 1e-20) lies, at some chosen expert, within CANCEL_MARGIN of the root mean square
    of its 8 values."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        logits = states[start:start + CHUNK].double() @ weight64.T
        chosen = logits.sigmoid().gather(1, _route(logits, bias64).sort(dim=-1).values)  # grad's order
        g = grad[start:start + CHUNK].double()
        difference = g - (g * chosen).sum(dim=-1, keepdim=True) / (chosen.sum(dim=-1, keepdim=True) + 1e-20)
        rms = difference.square().mean(dim=-1, keepdim=True).sqrt()
        bad.append((difference.abs() < CANCEL_MARGIN * rms).any(dim=-1).nonzero().flatten() + start)
    return torch.cat(bad)


def _cancelling_experts(states, weight64, bias64, grad):
    """Experts whose grad_weight row (float64, the sum over their tokens of grad_logits x hidden state) has a norm below
    ROW_CANCEL_MARGIN times the root sum of squares of its terms' norms, among experts some token's nonzero gradient
    reaches."""
    experts = weight64.shape[0]
    rows = torch.zeros(experts, states.shape[1], dtype=torch.float64, device=states.device)
    squares = torch.zeros(experts, dtype=torch.float64, device=states.device)
    for start in range(0, states.shape[0], CHUNK):
        x = states[start:start + CHUNK].double()
        logits = x @ weight64.T
        ids = _route(logits, bias64).sort(dim=-1).values
        chosen = logits.sigmoid().gather(1, ids)
        denominator = chosen.sum(dim=-1, keepdim=True) + 1e-20
        g = grad[start:start + CHUNK].double()
        grad_logits = (g - (g * chosen).sum(dim=-1, keepdim=True) / denominator) / denominator * chosen * (1 - chosen)
        dense = torch.zeros(x.shape[0], experts, dtype=torch.float64, device=x.device).scatter_(1, ids, grad_logits)
        rows += dense.T @ x
        squares += dense.square().T @ x.square().sum(dim=-1)
    return ((rows.norm(dim=-1) < ROW_CANCEL_MARGIN * squares.sqrt()) & (squares > 0)).nonzero().flatten()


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
    weight = torch.randn(experts, hidden, **f64).mul_(INITIALIZER_RANGE)
    weight *= torch.randn(experts, 1, **f64).mul_(EXPERT_SPREAD).exp_()
    weight += (LOGIT_MEAN / MEAN_NORM ** 2) * mean.double()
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
    zero_absolute = torch.zeros_like(zero_scores)
    for _ in range(MAX_REDRAWS):
        bias = learned + BIAS_NOISE * torch.randn(experts, **f64)
        if not bool(_tied(zero_scores, zero_absolute, bias.float().double()).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")
    bias = bias.float()

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    built = None
    if case_id.endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)  # never the first or last token
        saturated[order[:count]] = True
        built = order[count:count + len(SMALL_SCORE_LOGITS) + 1 + len(NEAR_EPSILON_SUMS)]
    if case_id.endswith("_collapsed"):
        # The hot experts' rows read the hidden states' mean direction, which every token carries with norm MEAN_NORM.
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        for expert, logit in zip(hot.tolist(), HOT_LOGITS):
            weight[expert] = (weight[expert].double() + (logit - LOGIT_MEAN) / MEAN_NORM ** 2 * mean.double()).to(
                torch.bfloat16)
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
        rows = rows.to(torch.bfloat16)
        # Drawing no random numbers: the first token routed to expert 0 and the last to the last expert.
        for position in ((index == 0) | (index == tokens - 1)).nonzero().flatten().tolist():
            expert = 0 if int(index[position]) == 0 else experts - 1
            rows[position] = _pin(rows[position].double(), expert, weight64, gram, bias64).to(torch.bfloat16)
        return rows

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    if built is not None:
        hidden_states[built] = _built(weight64, gram, bias64, device).to(device)
    bad = _near_ties(hidden_states, weight64, bias64)
    if built is not None and bool(torch.isin(built, bad).any()):
        raise RuntimeError("a built row has a near tie")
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
    row_scale = token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    row_scale[[0, tokens - 1]] *= EDGE_GRAD_SCALE  # the edge tokens' rows carry a visible share of grad_weight
    grad *= row_scale
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    confident[[0, tokens - 1]] = False  # the first and last tokens keep an ordinary gradient
    grad[confident] *= CONFIDENT_SCALE
    divided = saturated.clone()
    if built is not None:
        divided[built] = True
    divisor = torch.ones(tokens, 1, device=device)
    divisor[divided] = hidden_states[divided].float().square().mean(dim=-1, keepdim=True).sqrt()
    grad[divided] /= divisor[divided]
    token_sum = bool(torch.randint(0, 2, (1,), generator=generator, device=device))
    if token_sum:
        grad *= TOKEN_SUM_SCALE
    # A token's gradient row whose renormalization gradient nearly cancels at a chosen expert is drawn again, with the
    # row's own scale factors, until it does not.
    bad = _cancelling(hidden_states, weight64, bias64, grad)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        rows = torch.randn(bad.numel(), TOP_K, generator=generator, device=device)
        rows += GRAD_SHARED * torch.randn(bad.numel(), 1, generator=generator, device=device)
        rows *= row_scale[bad]
        rows[confident[bad]] *= CONFIDENT_SCALE
        rows /= divisor[bad]
        if token_sum:
            rows *= TOKEN_SUM_SCALE
        grad[bad] = rows
        bad = bad[_cancelling(hidden_states[bad], weight64, bias64, grad[bad])]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} gradient rows keep a near cancellation after {MAX_REDRAWS} redraws")
    # Drawn last: exactly zero rows (tokens left out of the loss), never the first or last token nor a built one.
    allowed = torch.ones(tokens, dtype=torch.bool, device=device)
    allowed[[0, tokens - 1]] = False
    if built is not None:
        allowed[built] = False
    zero = (torch.rand(tokens, generator=generator, device=device) < 1 / ZERO_EVERY) & allowed
    if not bool(zero.any()):
        candidates = allowed.nonzero().flatten()
        zero[candidates[candidates.numel() // 2]] = True
    grad[zero] = 0.0
    # Last: where an expert's grad_weight row nearly cancels (its tokens' hidden states nearly parallel, as the built
    # tokens' are), the nonzero gradient rows of its tokens are drawn again, with their own scale factors, until no
    # expert's row and no token's renormalization gradient does.
    for _ in range(MAX_REDRAWS):
        flagged = _cancelling_experts(hidden_states, weight64, bias64, grad)
        if flagged.numel() == 0:
            break
        experts_of = _route(hidden_states.double() @ weight64.T, bias64)
        bad = (torch.isin(experts_of, flagged).any(dim=-1) & (grad.abs().amax(dim=-1) > 0)).nonzero().flatten()
        for _ in range(MAX_REDRAWS):
            if bad.numel() == 0:
                break
            rows = torch.randn(bad.numel(), TOP_K, generator=generator, device=device)
            rows += GRAD_SHARED * torch.randn(bad.numel(), 1, generator=generator, device=device)
            rows *= row_scale[bad]
            rows[confident[bad]] *= CONFIDENT_SCALE
            rows /= divisor[bad]
            if token_sum:
                rows *= TOKEN_SUM_SCALE
            grad[bad] = rows
            bad = bad[_cancelling(hidden_states[bad], weight64, bias64, grad[bad])]
        if bad.numel():
            raise RuntimeError(f"{bad.numel()} gradient rows keep a near cancellation after {MAX_REDRAWS} redraws")
    else:
        raise RuntimeError(f"an expert's grad_weight row keeps cancelling after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
