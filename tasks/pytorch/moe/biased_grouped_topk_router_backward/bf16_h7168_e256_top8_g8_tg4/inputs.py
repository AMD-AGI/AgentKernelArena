"""Hidden states, router weight, correction bias and routing-weight gradient of DeepSeek-V3's MoE router
(DeepseekV3TopkRouter), for its backward.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic).

weight is normal with standard deviation 1.5/sqrt(7168), each expert's row scaled by exp(0.2 z), plus
-3 m/|m|^2: the logits of a token have a standard deviation of about 1.7 around -3.

e_score_correction_bias is what DeepSeek-V3's auxiliary-loss-free balancing learns for this router: starting from
zero, 400 updates bias += 0.002 sign(mean load - load) on the routing of 4096 tokens drawn as above, then normal
noise of standard deviation 0.002 so that no two experts share a value, redrawn until the bias alone (every score
zero) routes without a near tie (below).

Exact choice: a row of hidden_states is redrawn when its float64 routing has a near tie. A logit's tolerance is
2^-16 times the sum of |hidden_states x weight| over the channels (the module's float32 product, accumulated in any
order); a selection score's tolerance is the largest change of the sigmoid over the logit's tolerance interval plus
2e-6 plus 2^-22 of the score's magnitude, and a group score's the sum of its group's two largest score tolerances. A row is near a tie when some kept group's score minus
its tolerance does not exceed some dropped group's plus its own, or when some chosen expert's selection score minus
its tolerance does not exceed some unchosen kept-group expert's plus its own, pair by pair.

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated: the least-norm change of its hidden
state that moves 1 or 2 random experts' logits to between 90 and 120 and 2 others' to between -120 and -90, leaving
the other logits as drawn, so that exp overflows float32 on both sides of the sigmoid while the token's other chosen
experts keep ordinary scores and gradients. A saturated token's gradient row, and a constructed token's (below), is
divided by its hidden state's root mean square, so that its terms in grad_weight are as large as any other token's.
Four further tokens of these cases are moved by the least-norm change of their drawn hidden states that sets all 256
logits to -25, -48, -88 and -120 (before rounding to bfloat16; a change of a drawn state, so that their hidden
states are not parallel and their terms do not cancel in the grad_weight rows of the experts they share), so the
bias alone routes them: the first's weights and gradients are those of a softmax over its 8 chosen logits; the
second's chosen scores sum to about 1.1e-20, about the 1e-20 in the weights' denominator, so its weights and
gradients depend on that constant's value; the third's (float32 subnormals) sum to about 5e-38, which the 1e-20
outweighs; in float32 the fourth's are 0.
The first and the last token are pinned in every case: the least-norm hidden states whose logits are all -12
except two at 3, expert 0 (first token) or 255 (last token) and the expert of its group with the largest bias,
so that these experts are chosen and their groups kept whatever the bias; no other constructed token is the
first or the last. Their gradient rows are 0.5 and -0.25 times sqrt(n_tokens) times the root mean square below at
their two raised experts (the lower id first) and 0 at the others, so that each keeps a share of the gradient at
every size; the two values differ so that the renormalization's backward cancels at none of the 8 experts (with
+-0.5, g_i - sum(g s) / D would be the difference of the two raised scores at the 6 others).
Cases whose id ends in "_collapsed" model a router that has collapsed onto one expert: a random expert's row reads
the hidden states' mean direction (its -3 m/|m|^2 becomes +4 m/|m|^2, set after the bias is learned), so its logit is
about 4 for every token. Cases whose id ends in "_negbias" subtract 1.5 from the bias: the routing is unchanged, but
every selection score is negative. Cases whose id ends in "_posbias" add 11 to the bias, a common offset such as
trained correction biases carry: the routing is the same function, but the selection scores lie near 11 and the
group scores near 23, where float32 holds them only to about 1e-6.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with
the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss)
and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(7168) (2^-14.6). Each token's row is scaled by
exp(0.5 z) (tokens weigh differently in the loss) and its 8 values share a component (correlation 1/3 between two of
them), which the renormalization's backward removes. One token in 8 on average is a confidently predicted token
whose row is 2^-20 smaller. A fair coin drawn after every other input gives the whole draw a token-sum loss's
magnitude instead, 2^12 times larger. Then one token in 64 (at least one) is left out of the loss: its row is
exactly zero. Neither kind is ever a pinned or a constructed token. Last, a drawn nonzero row is redrawn (its scale
kept) while some chosen expert's g_i - sum(g s) / D, D = sum(s) + 1e-20 over the 8 chosen experts' float64 scores,
lies within 1e-3 of the row's root mean square: there the renormalization's backward cancels, so float32 roundings
of the scores would move that expert's gradient by up to the inverse of that ratio times themselves, and a token
alone on an expert carries it into a whole row of grad_weight.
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
SMALL_SCORE_LOGITS = (-25.0, -48.0, -88.0, -120.0)
HOT_LOGIT = 4.0
PIN_HIGH = 3.0  # the two raised logits of the first and the last token
PIN_LOW = -12.0  # their other 254 logits
NEGATIVE_BIAS = -1.5
POSITIVE_BIAS = 11.0
CHUNK = 16384
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64
PIN_GRAD = (0.5, -0.25)  # the first and the last token's rows at their two raised experts, times rms sqrt(n_tokens)
CANCEL_MARGIN = 1.0e-3  # least |g_i - sum(g s) / D| over the row's root mean square of g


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


def _cancelling(states, weight64, bias64, grad, redraw):
    """Indices of the rows marked in redraw where some chosen expert's g_i - sum(g s) / D lies within CANCEL_MARGIN of
    the row's root mean square of g, D = sum(s) + 1e-20 over the chosen experts (float64 scores and choice)."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        logits = states[start:start + CHUNK].double() @ weight64.T
        chosen = _route(logits, bias64).sort(dim=-1).values
        s = logits.sigmoid().gather(1, chosen)
        g = grad[start:start + CHUNK].double()
        diff = g - (g * s).sum(dim=-1, keepdim=True) / (s.sum(dim=-1, keepdim=True) + 1.0e-20)
        rms = g.square().mean(dim=-1, keepdim=True).sqrt()
        tight = (diff.abs() < CANCEL_MARGIN * rms).any(dim=-1) & redraw[start:start + CHUNK]
        bad.append(tight.nonzero().flatten() + start)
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
        # The least-norm change of each drawn row that sets all its logits to its SMALL_SCORE_LOGITS value.
        targets = torch.tensor(SMALL_SCORE_LOGITS, dtype=torch.float64, device=device).expand(experts, -1)
        rows = hidden_states[small_scores].double()
        delta = targets - weight64 @ rows.T
        hidden_states[small_scores] = (rows + (weight64.T @ torch.linalg.solve(gram, delta)).T).to(torch.bfloat16)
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

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    # Each row's factor over its N(0, 1) parts, kept for the cancellation redraw at the end.
    row_factor = token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    grad *= row_factor
    # The pinned first and last tokens: PIN_GRAD times rms sqrt(n_tokens) at their two raised experts' slots (the
    # slots of those ids among the row's 8 in ascending order), 0 at the others, so each keeps a share of the gradient.
    pinned_logits = _pinned(bias64, experts, device)
    for row, token in enumerate((0, tokens - 1)):
        chosen = _route(pinned_logits[row:row + 1], bias64)[0].sort().values
        raised = (pinned_logits[row, chosen] == PIN_HIGH).nonzero().flatten()
        grad[token] = 0.0
        grad[token, raised[0]] = PIN_GRAD[0] * rms * tokens ** 0.5
        grad[token, raised[1]] = PIN_GRAD[1] * rms * tokens ** 0.5
    built = saturated.clone()
    if small_scores is not None:
        built[small_scores] = True
    if bool(built.any()):
        root_mean_square = hidden_states[built].float().square().mean(dim=-1, keepdim=True).sqrt()
        grad[built] /= root_mean_square
        row_factor[built] /= root_mean_square
    # Neither the pinned nor the constructed tokens are confident or left out of the loss.
    eligible = torch.ones(tokens, dtype=torch.bool, device=device)
    eligible[[0, -1]] = False
    if small_scores is not None:
        eligible[small_scores] = False
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    grad[confident & eligible] *= CONFIDENT_SCALE
    row_factor[confident & eligible] *= CONFIDENT_SCALE
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad *= TOKEN_SUM_SCALE
        row_factor *= TOKEN_SUM_SCALE
    redraw = eligible.clone()
    if small_scores is not None:
        redraw[small_scores] = True
    eligible = eligible.nonzero().flatten()
    order = torch.randperm(eligible.numel(), generator=generator, device=device)
    left_out = eligible[order[:max(1, tokens // ZERO_EVERY)]]
    grad[left_out] = 0.0
    redraw[left_out] = False
    # Rows where some chosen expert's g_i - sum(g s) / D (the renormalization's backward) nearly cancels are redrawn
    # last, from new normal parts at the row's factor; the pinned rows are fixed and never redrawn.
    flagged = _cancelling(hidden_states, weight64, bias64, grad, redraw)
    for _ in range(MAX_REDRAWS):
        if flagged.numel() == 0:
            break
        fresh = torch.randn(flagged.numel(), TOP_K, generator=generator, device=device)
        fresh += GRAD_SHARED * torch.randn(flagged.numel(), 1, generator=generator, device=device)
        grad[flagged] = fresh * row_factor[flagged]
        flagged = flagged[_cancelling(hidden_states[flagged], weight64, bias64, grad[flagged], redraw[flagged])]
    if flagged.numel():
        raise RuntimeError(f"{flagged.numel()} gradient rows keep cancelling after {MAX_REDRAWS} redraws")
    return {"hidden_states": hidden_states, "weight": weight, "e_score_correction_bias": bias,
            "grad_topk_weights": grad}
