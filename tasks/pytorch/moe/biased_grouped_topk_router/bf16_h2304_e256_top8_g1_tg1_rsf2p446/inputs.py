"""Hidden states, router weight and correction bias of Kimi-Linear-48B-A3B's MoE router (KimiLinearTopkRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 17 along a random direction.

weight (bfloat16, as the checkpoint stores it) follows the per-tensor shape statistics of the trained router
weights (medians over five layers): each expert's own part is normal, orthogonal to m, its columns scaled by
exp(0.073 z), of norm 2.67 exp(0.187 z); every row also carries one common row of norm 0.44 x 2.67 along a random
direction orthogonal to m, and a component along m that gives every token a logit of -5 plus the expert's offset
(normal, standard deviation 0.15): with the trained rows' large norm (a token's logits spread by about 2.7), most
of the 8 chosen experts' sigmoid scores lie between 0.06 and 0.98 rather than all near 1, where the renormalized
weights would be nearly uniform, and the correction bias can balance the load (a lower mean leaves most scores
near 0, and the bias alone then picks some experts for every token).

e_score_correction_bias (bfloat16, as the checkpoint stores it and the model runs it) is what DeepSeek-V3's
auxiliary-loss-free balancing learns for this router: from zero, 400 updates bias += 0.002 sign(mean load - load)
on the routing of 4096 tokens drawn as above, centred to zero mean (as the trained biases are), plus normal noise of
standard deviation 0.002, rounded to bfloat16 (in "_saturated" cases redrawn until the bias alone, every score
zero, routes without a near tie, below).

Rows of hidden_states whose float64 routing has a near tie are redrawn: rounding may flip such a choice, and
topk_ids is compared exactly. A selection score's tolerance is sigmoid'(logit) x 4e-4 x the row's root mean
square (the logit's accumulation error) + 2e-6 + 2^-22 of the selection score's magnitude (rounding of the score and
of its sum with the bias); a row is near a tie when some chosen expert's selection score, less its tolerance, is not
above some other expert's plus its tolerance.

The first and the last expert (ids 0 and 255) are chosen by some token of every draw: where the float64 routing
gives one of them to no token, the ordinary token (not the first or the last) with the lowest 8th-largest selection
score gets the least-norm change of its hidden state that sets the expert's selection score 0.05 above that 8th-
largest score, holding the other 255 logits. This draws no random numbers.

Cases whose id ends in "_saturated" scale one token in 16 (at least 2, never the first or the last token, always
the third-to-last) by -32, so most of its router logits pass +90 (the sigmoid is 1 in float32, and exp(x)
overflows) and some pass -90 (the sigmoid underflows below the float32 normal range); the experts it chooses have
scores of 1 or nearly 1. They are kept out of the other cases, so that the other cases test ordinary tokens alone.
Three further tokens of these cases (one of them the second-to-last) are the least-norm hidden states whose 256
logits all equal -25, -48 and -120 (before rounding to bfloat16), so the bias alone routes them. The first's 8
chosen scores (about 1e-11) sum to far more than 1e-20, so its weights are about 1/8 each, which a sigmoid that
loses small values (0.5 tanh(x/2) + 0.5) turns into 0; those of the second sum to about 1.1e-20, as large as the
1e-20 in the weights' denominator, so that the weights depend on that constant's value; and those of the third, in
float32, to 0, where without the 1e-20 the weights are 0 / 0. Cases whose id ends in "_collapsed" model a
router that has collapsed onto 4 experts: every token also carries a shared component 16 v along a random unit
vector v orthogonal to m, and 4 random experts' rows also carry (6, 7, 8, 9) / 16 v (set after the bias is
learned), raising their logits by 6 to 9 for every token. Cases whose id ends in "_negbias" subtract 1.5 from the
bias before it is rounded to bfloat16 (whose spacing there, 2^-7, merges many of the experts' values): every
selection score is negative.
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
SATURATED_SCALE = -32.0
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_OFFSET = 0.0
BIAS_NOISE = 2.0e-3
NEGATIVE_BIAS = -1.5
LOGIT_TOLERANCE = 4.0e-4
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -22
SMALL_SCORE_LOGITS = (-25.0, -48.0, -120.0)
PIN_MARGIN = 0.05
PIN_SCORE_CAP = 0.9999
SHARED_NORM = 16.0
HOT_LOGITS = (6.0, 7.0, 8.0, 9.0)
CHUNK = 32768
MAX_REDRAWS = 100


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

    row_scale = torch.ones(tokens, device=device)
    small_scores = None
    special = torch.zeros(tokens, dtype=torch.bool, device=device)
    if case["id"].endswith("_saturated"):
        saturated = max(2, tokens // SATURATED_EVERY)
        # The third-to-last token is saturated and the second-to-last is the -120 row; the first and the last
        # tokens stay ordinary.
        order = torch.randperm(tokens - 4, generator=generator, device=device) + 1
        chosen = torch.cat([torch.tensor([tokens - 3], device=device), order[:saturated - 1]])
        row_scale[chosen] = SATURATED_SCALE
        small_scores = torch.cat([order[saturated - 1:saturated + 1],
                                  torch.tensor([tokens - 2], device=device)])
        special[chosen] = True
        special[small_scores] = True
    shared = None
    if case["id"].endswith("_collapsed"):
        shared = _unit_orthogonal(hidden, mean, generator, device)
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_LOGITS)]
        weight64[hot] += torch.tensor(HOT_LOGITS, dtype=torch.float64, device=device).unsqueeze(-1) * (
            shared / SHARED_NORM)
    weight = weight64.to(WEIGHT_DTYPE)
    weight64 = weight.double()
    mean = mean.float()
    if shared is not None:
        shared = (SHARED_NORM * shared).float()

    def draw(row_scale):
        rows = torch.randn(row_scale.numel(), hidden, generator=generator, device=device).mul_(scale).add_(mean)
        rows *= row_scale.unsqueeze(-1)
        if shared is not None:
            rows += shared
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        hidden_states[start:start + CHUNK] = draw(row_scale[start:start + CHUNK])
    bias64 = bias.double()
    # Least-norm changes of a hidden state that move given logits and hold every other: x += W^T (W W^T)^-1 d.
    gram = weight64 @ weight64.T
    if small_scores is not None:
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        hidden_states[small_scores] = (weight64.T @ torch.linalg.solve(gram, targets)).T.to(torch.bfloat16)
    bad = _near_ties(hidden_states, weight64, bias64)
    if small_scores is not None and bool(torch.isin(small_scores, bad).any()):
        raise RuntimeError("a constructed small-score row has a near tie although the bias alone has none")
    for _ in range(MAX_REDRAWS):
        if bad.numel():
            hidden_states[bad] = draw(row_scale[bad])
            bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
            if bad.numel():
                continue
        pinned = _pin_edge_experts(hidden_states, weight64, bias64, gram, special)
        if pinned.numel() == 0:
            break
        bad = pinned[_near_ties(hidden_states[pinned], weight64, bias64)]
    else:
        raise RuntimeError(f"rows keep a near tie or an edge expert stays unchosen after {MAX_REDRAWS} rounds")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias}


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
