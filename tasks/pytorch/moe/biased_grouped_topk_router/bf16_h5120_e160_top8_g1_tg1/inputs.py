"""Hidden states, router weight and correction bias of GLM-4.7's MoE router (Glm4MoeTopkRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal
(the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to unit
mean square, plus a mean m shared by every token, of norm 30 along a random direction.

weight follows the per-tensor statistics of GLM-4.7's trained router weights (MIT checkpoint,
602d01efcdd332c5238ca4bcede555defbe83eb7): each expert's row is its own part r_e plus a common row c. r_e is normal
with standard deviation 1.5/sqrt(5120), each row scaled by exp(0.15 z) (the trained rows' log-norm spread). c has
0.43 times the norm of the median r_e (the trained mean row's norm against the median row's) and two parts:
-3 m/|m|^2 (every logit's mean of -3) and a random direction orthogonal to m. The logit scale is a design choice,
since the activations are synthetic.

e_score_correction_bias is what the auxiliary-loss-free balancing learns for this router: from zero, 400 updates
bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal noise of standard
deviation 0.002. It is centred and given a common offset: -0.88 by default (the median of the trained layers' mean
bias) and 11.64 (the largest) in cases whose id ends in "_biashi". In cases ending in "_biaslo" it is shifted
instead so that its 8th-largest value is -8.10, a little below the deepest 8th-largest bias of the trained layers
(-8.08), which makes every selection score negative. Rounded to float32 and redrawn until it alone (every score 0,
or every score 1) routes without a near tie.

Near ties: a row is redrawn unless every chosen expert's selection score clears every unchosen one's by the sum of
their tolerances. A selection score's tolerance is sigmoid'(logit) times 2^-16 sum_c |hidden_states[c] weight[e, c]|
(a statistical margin for the logit's float32 accumulation error in any order or split, about 2^8 unit roundings of
the absolute products' sum; not a worst-case bound), plus 2e-6 and 2^-22 of the selection score's magnitude (the
float32 rounding of the sigmoid, through exp or exp2, and of its sum with the bias).

Cases whose id ends in "_saturated" scale one token in 256 (at least 2) by +32 and -32 in turn, so its logits pass
+-90 and exp overflows float32 on both sides of the sigmoid in every draw. Two further tokens are the least-norm
hidden states whose logits all equal -60 and -120 (before the rounding to bfloat16), which the bias alone routes;
in float32 the second's scores are 0, where the 1e-20 of the weights' denominator turns 0 / 0 into 0.
max(1, n_tokens // 4096) more ("faint") are drawn tokens moved along the direction that shifts all their logits
alike until the largest is -20, and max(5, n_tokens // 1024) more, chosen after every other input among the tokens
neither scaled nor built, are moved along it until the 8 scores the bias alone chooses sum to 1e-20 times 1, 2,
1/2, 4 and 1/4 in turn. Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: every
token also carries a component 16 v along a random unit vector v, and 4 random experts' rows are (5, 6, 7, 8) / 16 v
(set after the bias is learned).

Every draw is made again, whole, until the first and the last expert (ids 0 and 159) are each chosen by some token
(the check draws no random numbers).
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
EXPERT_SPREAD = 0.15
COMMON_ROW = 0.43
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
BIAS_OFFSET = -0.88
BIAS_OFFSETS = {"_biashi": 11.64}
BIAS_DEPTHS = {"_biaslo": -8.10}  # the bias's TOP_K-th largest value
SATURATED_EVERY = 256
SATURATED_SCALE = 32.0
SMALL_SCORE_LOGITS = (-60.0, -120.0)
FAINT_PEAK = -20.0
FAINT_EVERY = 4096
NEAR_EPSILON_EVERY = 1024
NEAR_EPSILON_SUMS = tuple(1.0e-20 * 2.0 ** p for p in (0, 1, -1, 2, -2))  # chosen-score sums around the 1e-20
SHARED_NORM = 16.0
HOT_LOGITS = (5.0, 6.0, 7.0, 8.0)
SUM_TOLERANCE = 2.0 ** -16  # times sum |h w|: a margin for a float32 logit's accumulation error
SCORE_TOLERANCE = 2.0e-6  # a float32 sigmoid through exp or exp2
CHOICE_ROUNDING = 2.0 ** -22  # times the selection score's magnitude: the float32 sum of a score and the bias
CHUNK = 16384
MAX_REDRAWS = 100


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


def _shift_direction(weight64):
    """The least-norm change of a hidden state that moves every logit by one."""
    ones = torch.ones(weight64.shape[0], dtype=torch.float64, device=weight64.device)
    return weight64.T @ torch.linalg.solve(weight64 @ weight64.T, ones)


def _near_epsilon(hidden_states, weight64, bias64, eligible, count, generator):
    """Indices of count rows, picked among the eligible ones and moved along the least-norm direction that shifts
    every logit alike until the TOP_K scores the bias alone chooses sum to NEAR_EPSILON_SUMS in turn."""
    device = hidden_states.device
    candidates = eligible.nonzero().flatten()
    rows = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:count]]
    drawn = hidden_states[rows].double()
    targets = torch.tensor(NEAR_EPSILON_SUMS, dtype=torch.float64, device=device).repeat(
        (count + len(NEAR_EPSILON_SUMS) - 1) // len(NEAR_EPSILON_SUMS))[:count]
    # Their scores lie near exp(logit), far below the float32 unit of the bias, so the bias alone chooses the experts.
    shift = targets.log() - (drawn @ weight64[bias64.topk(TOP_K).indices].T).logsumexp(dim=-1)
    hidden_states[rows] = (drawn + shift.unsqueeze(-1) * _shift_direction(weight64)).to(torch.bfloat16)
    if _near_ties(hidden_states[rows], weight64, bias64).numel():
        raise RuntimeError("a constructed near-epsilon row has a near tie")
    return rows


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

    row_scale = torch.ones(tokens, device=device)
    small_scores, faint = None, 0
    if case_id.endswith("_saturated"):
        saturated = max(2, tokens // SATURATED_EVERY)
        signs = 1 - 2 * (torch.arange(saturated, device=device) % 2)
        order = torch.randperm(tokens, generator=generator, device=device)
        row_scale[order[:saturated]] = SATURATED_SCALE * signs
        faint = max(1, tokens // FAINT_EVERY)
        small_scores = order[saturated:saturated + len(SMALL_SCORE_LOGITS) + faint]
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
        # The least-norm rows whose logits all equal the targets, then drawn rows moved along the least-norm
        # direction that shifts every logit alike until their largest logit is FAINT_PEAK.
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device)
        built = (weight64.T @ torch.linalg.solve(weight64 @ weight64.T, targets.expand(experts, -1))).T
        drawn = hidden_states[small_scores[len(SMALL_SCORE_LOGITS):]].double()
        moved = drawn + (FAINT_PEAK - (drawn @ weight64.T).amax(dim=-1, keepdim=True)) * _shift_direction(weight64)
        hidden_states[small_scores] = torch.cat([built, moved]).to(torch.bfloat16)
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
    if small_scores is not None:
        # Drawn after every other input, which stays as it was.
        eligible = row_scale == 1
        eligible[small_scores] = False
        count = max(len(NEAR_EPSILON_SUMS), tokens // NEAR_EPSILON_EVERY)
        _near_epsilon(hidden_states, weight64, bias64, eligible, count, generator)
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias}


def _edge_experts_chosen(drawn):
    """Whether the first and the last expert are each chosen by some token (it consumes no random numbers)."""
    weight = drawn["weight"].double()
    bias = drawn["e_score_correction_bias"].double()
    chosen = torch.zeros(weight.shape[0], dtype=torch.bool, device=weight.device)
    for rows in drawn["hidden_states"].split(CHUNK):
        chosen[_route(rows.double() @ weight.T, bias).flatten()] = True
    return bool(chosen[0]) and bool(chosen[-1])


def make_inputs(case, inputs, generator, device):
    for _ in range(MAX_REDRAWS):
        drawn = _draw(case, generator, device)
        if _edge_experts_chosen(drawn):
            return drawn
    raise RuntimeError(f"no draw of {case['id']} chose both edge experts in {MAX_REDRAWS} draws")
