"""Hidden states, router weight and correction bias of GLM-5.2's MoE router (GlmMoeDsaTopkRouter).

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
routing has a near tie are redrawn: float32 rounding may flip such a choice, and topk_ids is compared exactly. A
selection score's tolerance is sigmoid'(logit) x 4e-4 x the row's root mean square (the logit's accumulation error)
+ 2e-6 (rounding of the score) + 2^-23 x its magnitude (rounding of the sum with the bias); a row has a near tie
when some chosen and some unchosen score lie closer than their summed tolerances (every pair is compared, since the
tolerance varies from score to score).

Tokens 1 and n_tokens - 2 are steered, without random numbers, after the redraws: the least-norm change of each
moves 8 fixed experts' logits to +4 and lowers its other 248 logits alike until the largest is -4, so that it
chooses those experts whatever their bias: token 1 the edges of the 64-id blocks (0, 63, 64, 127, 128, 191, 192,
255), token n_tokens - 2 the first and last four ids (0-3, 252-255). Every draw so routes some token to the first and
the last expert.

Cases whose id ends in "_saturated" scale one token in 256 (at least 2) by +32 and -32 alternately, so its router
logits pass +-90: the sigmoid saturates to 1 and underflows below the float32 normal range. Three further tokens are built: the least-norm
hidden states whose logits all equal -60 and -120 (before rounding to bfloat16), which the bias alone routes (the
first's 8 chosen scores sum to about 7e-26, which the 1e-20 in the weights' denominator outweighs; in float32 the
second's are 0, where without the 1e-20 the weights are 0 / 0), and a drawn token moved along the direction that
shifts all its logits alike until the largest is -20: its 8 chosen scores, still chosen by the bias, set its weights,
which a sigmoid without relative precision for negative logits (0.5 tanh(x/2) + 0.5) turns into 0. Five more tokens,
chosen last (after every other input) among the tokens neither scaled nor built, are moved along that direction
until the 8 scores the bias alone chooses sum to 1e-20 times 1/4, 1/2, 1, 2 and 4: there the 1e-20 is as large as
the sum, so a denominator max(sum, 1e-20) scales their weights by about 1.25 to 2, and an epsilon of another size
moves them too. The scaled and built tokens are drawn from tokens 8 to n_tokens - 9, so the first and last 8 tokens
stay ordinary. Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: every token also
carries a component 16 v along a random unit vector v, and 4 random experts' rows are (5, 6, 7, 8) / 16 v (set after
the bias is learned), so their logits are about 5 to 8 for every token (the token's other components move them).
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
LOGIT_STD = 1.5
EXPERT_SPREAD = 0.165
COMMON_ROW = 0.41
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
BIAS_OFFSET = 8.26
BIAS_OFFSETS = {"_biashi": 34.46, "_biaslo": -1.5, "_biaszero": 0.0}
SATURATED_EVERY = 256
SATURATED_SCALE = 32.0
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_PEAK = -20.0
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (-2, -1, 0, 1, 2))  # chosen-score sums around the 1e-20
EDGE_TOKENS = 8  # the first and last tokens kept ordinary (never scaled or built)
STEERED = ((1, (0, 63, 64, 127, 128, 191, 192, 255)), (-2, (0, 1, 2, 3, 252, 253, 254, 255)))
STEER_HIGH = 4.0
STEER_LOW = -4.0
SHARED_NORM = 16.0
HOT_LOGITS = (5.0, 6.0, 7.0, 8.0)
LOGIT_TOLERANCE = 4.0e-4
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -23
CHUNK = 32768
MAX_REDRAWS = 100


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

    row_scale = torch.ones(tokens, device=device)
    interior = torch.zeros(tokens, dtype=torch.bool, device=device)
    interior[EDGE_TOKENS:tokens - EDGE_TOKENS] = True
    for index, _ in STEERED:
        interior[index % tokens] = False
    small_scores = None
    if case_id.endswith("_saturated"):
        saturated = max(2, tokens // SATURATED_EVERY)
        signs = 1 - 2 * (torch.arange(saturated, device=device) % 2)  # +32 and -32 alternately
        candidates = interior.nonzero().flatten()
        order = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)]
        row_scale[order[:saturated]] = SATURATED_SCALE * signs
        small_scores = order[saturated:saturated + len(SMALL_SCORE_LOGITS) + 1]
    shared = None
    if case_id.endswith("_collapsed"):
        shared = torch.randn(hidden, generator=generator, device=device)
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        for expert, logit in zip(hot.tolist(), HOT_LOGITS):
            weight[expert] = (logit / SHARED_NORM * shared).to(torch.bfloat16)

    def draw(row_scale):
        rows = torch.randn(row_scale.numel(), hidden, generator=generator, device=device).mul_(scale).add_(mean)
        rows *= row_scale.unsqueeze(-1)
        if shared is not None:
            rows += SHARED_NORM * shared
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        hidden_states[start:start + CHUNK] = draw(row_scale[start:start + CHUNK])
    weight64, bias64 = weight.double(), bias.double()
    if small_scores is not None:
        # The least-norm rows whose logits all equal the targets, and a drawn row moved along the least-norm direction
        # that shifts every logit alike until its largest logit is FAINT_PEAK.
        targets = torch.tensor(SMALL_SCORE_LOGITS + (1.0,), dtype=torch.float64, device=device)
        rows = (weight64.T @ torch.linalg.solve(weight64 @ weight64.T, targets.expand(experts, -1))).T
        drawn = hidden_states[small_scores[-1]].double()
        rows[-1] = drawn + (FAINT_PEAK - (weight64 @ drawn).max()) * rows[-1]
        hidden_states[small_scores] = rows.to(torch.bfloat16)
    bad = _near_ties(hidden_states, weight64, bias64)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie")
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = draw(row_scale[bad])
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")
    _steer(hidden_states, weight64, bias64)
    if small_scores is not None:
        # Drawn after every other input.
        eligible = interior & (row_scale == 1)
        eligible[small_scores] = False
        _near_epsilon(hidden_states, weight64, bias64, eligible, generator)
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias}
