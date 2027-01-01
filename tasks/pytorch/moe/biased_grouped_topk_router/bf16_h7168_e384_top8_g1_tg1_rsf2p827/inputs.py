"""Hidden states, router weight and correction bias of Kimi K2's and Kimi K2.5's MoE router (DeepseekV3TopkRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal
(the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to unit
mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic).

weight is normal with the config's initializer_range, 0.02 (the checkpoint's license gives no trained statistics),
each expert's row scaled by exp(0.2 z), plus -3 m/|m|^2: a token's logits have a mean of about -3 and a standard
deviation of about 1.8 across the experts.

e_score_correction_bias is what the auxiliary-loss-free balancing learns for this router: from zero, 400 updates
bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal noise of standard
deviation 0.002 so that no two experts share a value. It is centred and given a common offset, as trained biases
have (the balancing update does not keep the mean): 0 by default, 32 in cases whose id ends in "_biashi", -1.5 in
cases ending in "_biaslo", where the selection scores are negative, and -9.34 in cases ending in "_biasdeep", where
they lie below about -8. The offset leaves the routing unchanged (every selection score moves alike) but
sets the float32 rounding of the selection scores. The bias is redrawn until it alone (every score zero) routes
without a near tie (below).

With n_group = topk_group = 1 the module's group step keeps every expert. A row of hidden_states is redrawn unless
each of its 8 chosen selection scores (sigmoid(logit) + bias, float64 from the bfloat16 inputs) minus its tolerance
exceeds each unchosen one plus its own. A score's tolerance is the most its sigmoid moves when its logit moves by
2^-16 times the sum over the channels of |hidden_states x weight| (float32 logits accumulated in any order, split
over the channels or summed one product at a time), plus 2e-6 (the score's own rounding) and 2^-23 times the
selection score's magnitude (the sum with the bias), so the choice is the same for every such implementation.

The first and the last token of every case are pinned (drawing no random numbers): the least-norm change of the
drawn token's hidden state (float64, before its rounding to bfloat16) that moves the logit of expert 0 (the first
token) or of the last expert (the last token) to 6 and every other logit by -4 (8 and -8 where the bias leaves that
expert out of the token's 8), so that each draw routes a token to both edge experts and the edge tokens' weights are
peaked: one expert holds most of the 2.827, and the row carries several times an ordinary row's squared weights.

Cases whose id ends in "_saturated" scale one token in 256 (at least 2) by +-32, so its router logits pass +-90: the
sigmoid saturates to 1 and underflows below the float32 normal range. Eight further tokens are built, all least-norm
hidden states (rounded to bfloat16) whose 384 logits are given, and the bias alone chooses their experts (their scores
lie far below its gaps): two with every logit at -60 and -120 (the first's 8 chosen scores sum to about 7e-26, which
the 1e-20 in the weights' denominator outweighs; in float32 the second's are 0, where without the 1e-20 the weights
are 0 / 0); a faint token whose 8 chosen logits are -20, -20.5, ..., -23.5 and the other logits -28, so that a sigmoid
without relative precision for negative logits (0.5 tanh(x/2) + 0.5) turns its weights into 0; and five near-epsilon
tokens whose 8 chosen logits are L, L + 0.25, ..., L + 1.75 with L chosen so that their scores sum to about 1e-20
times 1/4, 1/2, 1, 2 and 4 (the other logits L - 4): there the 1e-20 is as large as the sum, so a denominator max(sum,
1e-20) scales their weights by about 1.25 to 2, and an epsilon of another size moves them too. The built and scaled
tokens are never the first or the last token.

Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts through the hidden states' mean
direction: 4 random experts' rows gain (8, 9, 10, 11) / 30 times its unit vector m/|m| (after the bias is learned),
which every token carries with norm 30, so their logits are about 5, 6, 7 and 8 plus their own spread for every
token.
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
SATURATED_EVERY = 256
SATURATED_SCALE = 32.0
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_CHOSEN = tuple(-20.0 - 0.5 * k for k in range(TOP_K))
FAINT_OTHER = -28.0
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (-2, -1, 0, 1, 2))  # chosen-score sums around the 1e-20
NEAR_EPSILON_STEP = 0.25  # the spacing of a near-epsilon token's 8 chosen logits
NEAR_EPSILON_GAP = 4.0
HOT_LOGITS = (5.0, 6.0, 7.0, 8.0)
PINNED_TARGETS = ((6.0, -4.0), (8.0, -8.0))  # (the pinned expert's logit, the shift of every other logit)
ACCUMULATION = 2.0 ** -16  # logit tolerance per unit of sum |hidden_states x weight|
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -23
CHUNK = 32768
MAX_REDRAWS = 100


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
    """The least-norm change of row (float64) that moves expert's logit to the first PINNED_TARGETS logit, and every
    other logit by its shift, that puts expert among the token's TOP_K: its weights are peaked on that expert."""
    logits = weight64 @ row
    for target, shift in PINNED_TARGETS:
        delta = torch.full_like(logits, shift)
        delta[expert] = target - logits[expert]
        moved = row + weight64.T @ torch.linalg.solve(gram, delta)
        if expert in _route((weight64 @ moved).unsqueeze(0), bias64)[0].tolist():
            return moved
    raise RuntimeError(f"expert {expert} cannot be pinned")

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

    if case_id.endswith("_collapsed"):
        # The hot experts' rows read the hidden states' mean direction, which every token carries with norm MEAN_NORM.
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        for expert, logit in zip(hot.tolist(), HOT_LOGITS):
            weight[expert] = (weight[expert].double() + (logit - LOGIT_MEAN) / MEAN_NORM ** 2 * mean.double()).to(
                torch.bfloat16)
    weight64, bias64 = weight.double(), bias.double()
    gram = weight64 @ weight64.T

    row_scale = torch.ones(tokens, device=device)
    built = None
    if case_id.endswith("_saturated"):
        saturated = max(2, tokens // SATURATED_EVERY)
        signs = 1 - 2 * torch.randint(0, 2, (saturated,), generator=generator, device=device)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)  # never the first or last token
        row_scale[order[:saturated]] = SATURATED_SCALE * signs
        built = order[saturated:saturated + len(SMALL_SCORE_LOGITS) + 1 + len(NEAR_EPSILON_SUMS)]

    def draw(index):
        rows = torch.randn(index.numel(), hidden, generator=generator, device=device).mul_(scale).add_(mean)
        rows *= row_scale[index].unsqueeze(-1)
        rows = rows.to(torch.bfloat16)
        # Drawing no random numbers: the first token peaked on expert 0, the last on the last expert.
        for position in ((index == 0) | (index == tokens - 1)).nonzero().flatten().tolist():
            expert = 0 if int(index[position]) == 0 else experts - 1
            rows[position] = _pin(rows[position].double(), expert, weight64, gram, bias64).to(torch.bfloat16)
        return rows

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        hidden_states[start:start + CHUNK] = draw(torch.arange(start, min(start + CHUNK, tokens), device=device))
    if built is not None:
        hidden_states[built] = _built(weight64, gram, bias64, device).to(device)
    bad = _near_ties(hidden_states, weight64, bias64)
    if built is not None and bool(torch.isin(built, bad).any()):
        raise RuntimeError("a built row has a near tie")
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = draw(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias}
