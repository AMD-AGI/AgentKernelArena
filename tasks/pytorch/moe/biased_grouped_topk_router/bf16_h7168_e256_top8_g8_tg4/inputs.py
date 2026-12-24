"""Hidden states, router weight and correction bias of DeepSeek-V3's MoE router (DeepseekV3TopkRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic).

weight is normal with standard deviation 1.5/sqrt(7168), each expert's row scaled by exp(0.2 z), plus
-3 m/|m|^2: the logits of a token have a standard deviation of about 1.7 around -3 (a token's 8 chosen experts
have sigmoid scores of about 0.2 to 0.9), and the experts' mean logits have a standard deviation of about 0.6.

e_score_correction_bias is what DeepSeek-V3's auxiliary-loss-free balancing learns for this router: starting from
zero, 400 updates bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal
noise of standard deviation 0.002 so that no two experts share a value, redrawn until the bias alone (every score
zero) routes without a near tie (below).

Exact ids: a row of hidden_states is redrawn when its float64 routing has a near tie. A logit's tolerance is 2^-16
times the sum of |hidden_states x weight| over the channels (the module's float32 product, accumulated in any
order); a selection score's tolerance is the largest change of the sigmoid over the logit's tolerance interval plus
2e-6 plus 2^-22 of the score's magnitude (the float32 sigmoid, in any form, and the float32 additions of the bias and
of a group's two scores), and a group score's the sum of its group's two largest score tolerances. A row is near a tie when some kept group's score minus its
tolerance does not exceed some dropped group's plus its own, or when some chosen expert's selection score minus its
tolerance does not exceed some unchosen kept-group expert's plus its own, pair by pair.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its
hidden state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90,
leaving the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid. Three further tokens
of these cases are the least-norm hidden states whose 256 logits all equal -25, -48 and -120 (before rounding to
bfloat16), so the bias alone routes them: the 8 chosen scores of the first (about 1.4e-11 each) sum to far more than
1e-20, so its weights are about 2.5/8 each; the second's sum to about 1.1e-20, about the 1e-20 in the weights'
denominator, so its weights (about 0.17 each) depend on that constant's value; in float32 the third's are 0, and the
1e-20 turns 0 / 0 into weights of 0.
The first and the last token are pinned in every case: the least-norm hidden states whose logits are all -12
except two at 3, expert 0 (first token) or 255 (last token) and the expert of its group with the largest bias,
so that these experts are chosen and their groups kept whatever the bias; no other constructed token is the
first or the last.
Cases whose id ends in "_collapsed" model a router that has collapsed onto one expert: a random expert's row reads
the hidden states' mean direction (its -3 m/|m|^2 becomes +8 m/|m|^2, set after the bias is learned), so its logit is
about 8 for every token. Cases whose id ends in "_negbias" subtract 1.5 from the bias: the routing is unchanged
(every selection score moves alike), but every selection score is negative. Cases whose id ends in "_posbias" add 11
to the bias, a common offset such as trained correction biases carry (the balancing update does not keep the bias's
mean): the routing is the same function, but the selection scores lie near 11 and the group scores near 23, where
float32 holds them only to about 1e-6.
"""
import torch

N_GROUP = 8
TOPK_GROUP = 4
TOP_K = 8
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 30.0
LOGIT_STD = 1.5
LOGIT_MEAN = -3.0
EXPERT_SPREAD = 0.2
SATURATED_EVERY = 16
SATURATED_HIGH = (90.0, 120.0)  # logits of the 1 or 2 raised experts of a saturated token
SATURATED_LOW = (-120.0, -90.0)  # logits of its 2 lowered experts
SATURATED_LOWERED = 2
BALANCE_TOKENS = 4096
BALANCE_STEPS = 400
BALANCE_RATE = 2.0e-3
BIAS_NOISE = 2.0e-3
LOGIT_ACCUMULATION = 2.0 ** -16  # times the sum of |hidden_states x weight| over the channels
SCORE_TOLERANCE = 2.0e-6
SUM_TOLERANCE = 2.0 ** -22  # times the selection score's magnitude
SMALL_SCORE_LOGITS = (-25.0, -48.0, -120.0)
HOT_LOGIT = 8.0
PIN_HIGH = 3.0  # the two raised logits of the first and the last token
PIN_LOW = -12.0  # their other 254 logits
NEGATIVE_BIAS = -1.5
POSITIVE_BIAS = 11.0
CHUNK = 16384
MAX_REDRAWS = 100


def _choice(logits, bias):
    """Selection scores, group scores and the kept-group mask of the module's routing, in float64."""
    choice = logits.sigmoid() + bias
    tokens, experts = choice.shape
    group_scores = choice.view(tokens, N_GROUP, -1).topk(2, dim=-1).values.sum(dim=-1)
    group_idx = group_scores.topk(TOPK_GROUP, dim=-1).indices
    kept = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_idx, True)
    mask = kept.unsqueeze(-1).expand(tokens, N_GROUP, experts // N_GROUP).reshape(tokens, experts)
    return choice, group_scores, kept, mask


def _route(logits, bias):
    choice, _, _, mask = _choice(logits, bias)
    return choice.masked_fill(~mask, float("-inf")).topk(TOP_K, dim=-1).indices


def _tied(logits, abs_sum, bias):
    """Whether each row's routing has a chosen and an unchosen score (or group) closer than their tolerances."""
    logit_tolerance = LOGIT_ACCUMULATION * abs_sum
    nearest = logits.sign() * (logits.abs() - logit_tolerance).clamp(min=0)
    slope = nearest.sigmoid() * (1 - nearest.sigmoid())
    choice, group_scores, kept, mask = _choice(logits, bias)
    tolerance = slope * logit_tolerance + SCORE_TOLERANCE + SUM_TOLERANCE * choice.abs()
    tokens, experts = choice.shape
    group_tolerance = tolerance.view(tokens, N_GROUP, -1).topk(2, dim=-1).values.sum(dim=-1)
    lowest_kept = torch.where(kept, group_scores - group_tolerance, float("inf")).min(dim=-1).values
    highest_dropped = torch.where(kept, float("-inf"), group_scores + group_tolerance).max(dim=-1).values
    chosen = torch.zeros_like(mask).scatter_(1, choice.masked_fill(~mask, float("-inf")).topk(TOP_K, dim=-1).indices,
                                             True)
    lowest_chosen = torch.where(chosen, choice - tolerance, float("inf")).min(dim=-1).values
    highest_other = torch.where(mask & ~chosen, choice + tolerance, float("-inf")).max(dim=-1).values
    return (lowest_kept <= highest_dropped) | (lowest_chosen <= highest_other)


def _near_ties(states, weight, bias):
    """Indices of the rows of states (bfloat16) whose routing has a near tie."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        rows = states[start:start + CHUNK].double()
        tied = _tied(rows @ weight.T, rows.abs() @ weight.abs().T, bias)
        bad.append(tied.nonzero().flatten() + start)
    return torch.cat(bad)


def _pinned(bias, experts, device):
    """Logits of the first and the last token: PIN_LOW everywhere except expert 0 (the first) or expert 255 (the
    last) and the expert of the same group with the largest bias, at PIN_HIGH. The pinned expert is then chosen and
    its group kept whatever the bias, so both ends of the token and expert axes carry weight in every draw."""
    size = experts // N_GROUP
    logits = torch.full((2, experts), PIN_LOW, dtype=torch.float64, device=device)
    for row, (edge, start) in enumerate(((0, 0), (experts - 1, experts - size))):
        group = bias[start:start + size].clone()
        group[edge - start] = float("-inf")
        logits[row, [edge, start + int(group.argmax())]] = PIN_HIGH
    return logits


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= MEAN_NORM / mean.norm()

    weight = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
    weight *= LOGIT_STD * hidden ** -0.5
    weight *= torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64).mul_(
        EXPERT_SPREAD).exp_()
    weight += (LOGIT_MEAN / MEAN_NORM ** 2) * mean.double()
    weight = weight.to(torch.bfloat16)

    # Auxiliary-loss-free balancing (DeepSeek-V3): nudge each expert's bias against its load.
    calibration = torch.randn(BALANCE_TOKENS, hidden, generator=generator, device=device).mul_(scale).add_(mean)
    logits = calibration.to(torch.bfloat16).double() @ weight.double().T
    bias = torch.zeros(experts, dtype=torch.float64, device=device)
    for _ in range(BALANCE_STEPS):
        load = torch.bincount(_route(logits, bias).flatten(), minlength=experts).double()
        bias += BALANCE_RATE * torch.sign(load.mean() - load)
    del calibration, logits
    learned = bias
    zero_scores = torch.full((1, experts), -1.0e4, dtype=torch.float64, device=device)
    for _ in range(MAX_REDRAWS):
        bias = learned + BIAS_NOISE * torch.randn(experts, generator=generator, device=device, dtype=torch.float64)
        if case["id"].endswith("_negbias"):
            bias += NEGATIVE_BIAS
        if case["id"].endswith("_posbias"):
            bias += POSITIVE_BIAS
        # The check runs on the float32 bias the task gives, for the bias alone and for the two pinned tokens.
        patterns = torch.cat([zero_scores, _pinned(bias.float().double(), experts, device)])
        if not bool(_tied(patterns, torch.zeros_like(patterns), bias.float().double()).any()):
            break
    else:
        raise RuntimeError(f"the bias alone keeps a near tie after {MAX_REDRAWS} draws")
    bias = bias.float()

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = None
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)
        saturated[order[:count]] = True
        small_scores = order[count:count + len(SMALL_SCORE_LOGITS)]
    if case["id"].endswith("_collapsed"):
        hot = int(torch.randint(0, experts, (1,), generator=generator, device=device))
        weight[hot] = (weight[hot].double() + ((HOT_LOGIT - LOGIT_MEAN) / MEAN_NORM ** 2) * mean.double()).to(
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
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    if small_scores is not None:
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        hidden_states[small_scores] = (weight64.T @ torch.linalg.solve(gram, targets)).T.to(torch.bfloat16)
    pins = torch.tensor([0, tokens - 1], device=device)
    hidden_states[pins] = (weight64.T @ torch.linalg.solve(gram, _pinned(bias64, experts, device).T)).T.to(
        torch.bfloat16)
    constructed = pins if small_scores is None else torch.cat([pins, small_scores])
    bad = _near_ties(hidden_states, weight64, bias64)
    if bool(torch.isin(constructed, bad).any()):
        raise RuntimeError("a constructed row has a near tie although the bias alone has none")
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_near_ties(hidden_states[bad], weight64, bias64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias}
