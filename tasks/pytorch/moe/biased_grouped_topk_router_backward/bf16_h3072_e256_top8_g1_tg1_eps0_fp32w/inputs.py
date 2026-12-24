"""Hidden states, router weight, correction bias and routing-weight gradient of MiniMax-M2.7's MoE router
(MiniMaxM2TopKRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 20 along a random direction.

weight (float32, as the checkpoint stores it) takes the config's initializer_range, as no trained statistics are
used (the checkpoint's license is not Apache-2.0 or MIT): normal with standard deviation 0.02, except that its
component along m gives every token a logit of -3 plus the expert's offset (normal, standard deviation 0.02 |m|,
what the initializer's own component along m gives), so that the chosen experts' sigmoid scores spread rather
than sit near 1.

e_score_correction_bias (float32, as the checkpoint stores it) is what DeepSeek-V3's auxiliary-loss-free
balancing learns for this router: from zero, 400 updates bias += 0.002 sign(mean load - load) on the routing of
4096 tokens drawn as above, plus normal noise of standard deviation 0.002 (in "_saturated" cases redrawn until the
bias alone, every score zero, routes without a near tie, below).

Rows of hidden_states whose float64 routing has a near tie are redrawn, up to 100 times: rounding may flip such a
choice, and the backward's choice of experts must be the reference's. A selection score's tolerance is
sigmoid'(logit) x 4e-4 x the row's root mean square (the logit's accumulation error) + 2e-6 + 2^-22 of the selection
score's magnitude (rounding of the score and of its sum with the bias); a row is near a tie when some chosen
expert's selection score, less its tolerance, is not above some other expert's plus its tolerance.

The first token's 8 experts always include expert 0 and the last token's expert 255 (the first and last of the
expert axis): where the draw leaves one out, the token is swapped with the nearest ordinary token whose choice
holds it (a row drawn anew, until it does, where no token's does). Stress rows never sit first or last.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its
hidden state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and
-90, leaving the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid; the raised
experts are chosen with a float32 score of exactly 1. Three further tokens are the least-norm hidden states whose
256 logits all equal -25, -50 and -88 (before rounding to bfloat16), so the bias alone routes them: their chosen
scores (about 1e-11, 2e-22 and, subnormal in float32, 6e-39) keep a float32 sigmoid finite and nonzero, and their
weights are about 1/8 each; a sigmoid that loses small values, an epsilon added to the sum, or a flush of
subnormal results to zero changes them. Cases whose id ends in "_collapsed" model a router that has collapsed onto
4 experts: every token also carries a shared component 16 v along a random unit vector v orthogonal to m, and 4
random experts' rows also carry (6, 7, 8, 9) / 16 v (set after the bias is learned), raising their logits by 6 to
9 for every token. Cases whose id ends in "_negbias" subtract 2 from the bias before it is rounded to float32:
every selection score is negative. Cases whose id ends in "_posbias" add 8 to the bias, a common offset such as
auxiliary-loss-free biases drift to: the selection scores lie near 8 to 9, where float32 holds them only to about
1e-6.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]):
with the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean
loss) and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(3072) (2^-15.2). Each token's row is scaled
by exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two
of them), which the renormalization's backward removes: only the differences between a token's 8 values reach the
scores. One token in 8 is a confidently predicted one, whose row is 2^-20 smaller. A saturated token's row is
divided by its hidden state's root mean square, and the constructed small-score rows' rows are 2^-8 smaller (their
logits' float32 error passes whole into their gradient). A fair coin, drawn after every other input, gives the whole
draw a token-sum loss's magnitude instead, 2^12 times larger (a power of two). max(2, n_tokens // 1024) tokens,
drawn after the coin, are left out of the loss: their rows are exactly zero. Neither the confident nor the zero
tokens are the first token or among the last 256 (the last half below 512 tokens).
"""
import torch

TOP_K = 8
WEIGHT_DTYPE = torch.float32
BIAS_DTYPE = torch.float32
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 20.0
INITIALIZER_RANGE = 0.02
LOGIT_MEAN = -3.0
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
NEGATIVE_BIAS = -2.0
POSITIVE_BIAS = 8.0
LOGIT_TOLERANCE = 4.0e-4
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -22
SMALL_SCORE_LOGITS = (-25.0, -50.0, -88.0)
SHARED_NORM = 16.0
HOT_LOGITS = (6.0, 7.0, 8.0, 9.0)
CHUNK = 32768
MAX_REDRAWS = 100
MAX_PIN_DRAWS = 10000
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8  # one token in 8 is predicted confidently: its loss gradient is CONFIDENT_SCALE smaller
CONFIDENT_SCALE = 2.0 ** -20
STRESS_SCALE = 2.0 ** -8  # the constructed small-score rows' gradient scale
ZERO_EVERY = 1024  # max(2, n_tokens // ZERO_EVERY) tokens are left out of the loss
QUIET_TAIL = 256  # no confident or zero token among the last 256 (the last half below 512 tokens)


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


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        rms = rows.square().mean(dim=-1, keepdim=True).sqrt()
        bad.append(_tied(rows @ weight.T, bias, rms).nonzero().flatten() + start)
    return torch.cat(bad)


def _holds(states, weight, bias, expert):
    """Whether each row of states (bfloat16) has expert among its float64 choice."""
    held = []
    for start in range(0, states.shape[0], CHUNK):
        held.append((_route(states[start:start + CHUNK].double() @ weight.T, bias) == expert).any(dim=-1))
    return torch.cat(held)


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

    # The initializer's rows, their component along the mean replaced by one that gives every token a logit of
    # LOGIT_MEAN plus the expert's offset (of the initializer's own spread along the mean).
    weight64 = INITIALIZER_RANGE * torch.randn(experts, hidden, generator=generator, device=device,
                                               dtype=torch.float64)
    weight64 -= (weight64 @ mean).unsqueeze(-1) * mean / (mean @ mean)
    offset = LOGIT_MEAN + INITIALIZER_RANGE * MEAN_NORM * torch.randn(experts, 1, generator=generator,
                                                                      device=device, dtype=torch.float64)
    weight64 += offset * mean / (mean @ mean)

    # Auxiliary-loss-free balancing (DeepSeek-V3's): nudge each expert's bias against its load.
    calibration = torch.randn(BALANCE_TOKENS, hidden, generator=generator, device=device).mul_(scale)
    calibration = (calibration.double() + mean).to(torch.bfloat16).double()
    logits = calibration @ weight64.to(WEIGHT_DTYPE).double().T
    learned = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        load = torch.bincount(_route(logits, learned).flatten(), minlength=experts).double()
        learned += BALANCE_RATE * torch.sign(load.mean() - load)
    del calibration, logits
    shift = (NEGATIVE_BIAS if case["id"].endswith("_negbias") else 0.0) + (
        POSITIVE_BIAS if case["id"].endswith("_posbias") else 0.0)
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

    # Stress rows sit between the first and the last token.
    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)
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
    bias64 = bias.double()
    if small_scores is not None:
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        hidden_states[small_scores] = (weight64.T @ torch.linalg.solve(gram, targets)).T.to(torch.bfloat16)
    bad = _near_ties(hidden_states, weight64, bias64)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie although the bias alone has none")
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")

    # The first token's choice holds expert 0 and the last token's expert experts - 1.
    ordinary = ~saturated
    if small_scores is not None:
        ordinary[small_scores] = False
    for position, expert in ((0, 0), (tokens - 1, experts - 1)):
        if bool(_holds(hidden_states[position:position + 1], weight64, bias64, expert)):
            continue
        holders = (_holds(hidden_states, weight64, bias64, expert) & ordinary).nonzero().flatten()
        holders = holders[(holders != 0) & (holders != tokens - 1)]
        if holders.numel():
            other = int(holders[0] if position == 0 else holders[-1])
            hidden_states[[position, other]] = hidden_states[[other, position]]
            continue
        index = torch.tensor([position], device=device)
        for _ in range(MAX_PIN_DRAWS):
            row = fill(index)
            if bool(_holds(row, weight64, bias64, expert)) and not bool(_near_ties(row, weight64, bias64).numel()):
                hidden_states[position] = row[0]
                break
        else:
            raise RuntimeError(f"no row choosing expert {expert} after {MAX_PIN_DRAWS} draws")

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    # Confident and zero tokens come from the tokens between the first and the quiet tail.
    eligible = tokens - min(QUIET_TAIL, tokens // 2) - 1
    row_scale = torch.ones(tokens, 1, device=device)
    confident = 1 + torch.randperm(eligible, generator=generator, device=device)[:tokens // CONFIDENT_EVERY]
    row_scale[confident] = CONFIDENT_SCALE
    if small_scores is not None:
        row_scale[small_scores] = STRESS_SCALE
    grad *= row_scale
    if bool(saturated.any()):
        grad[saturated] /= hidden_states[saturated].float().square().mean(dim=-1, keepdim=True).sqrt()
    # A fair coin, drawn after every other input, gives the draw a token-sum loss's magnitude (a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad *= TOKEN_SUM_SCALE
    # Tokens left out of the loss, drawn after the coin.
    grad[1 + torch.randperm(eligible, generator=generator, device=device)[:max(2, tokens // ZERO_EVERY)]] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
