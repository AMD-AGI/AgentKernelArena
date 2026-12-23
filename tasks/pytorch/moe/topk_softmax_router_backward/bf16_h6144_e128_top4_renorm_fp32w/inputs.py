"""Hidden states, float32 gate weight and routing-weight gradient of Mistral Large 4's MoE router
(MistralLarge4TextTopkRouter), for its backward.

Every pair of a chosen and an unchosen logit is checked for a near tie, and the collapsed cases concentrate the
routing through the hidden states' mean direction (below). The saturated rows need no tempering: the lifted rows keep
their chosen experts' spread, so their weights are not one-hot.

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard
normal (the spread of a norm weight), except 8 random outlier channels at 16 times the median scale, normalized to
unit mean square, plus a mean m shared by every token, of norm 30 along a random direction (hidden states are
anisotropic): it gives each expert's logits an offset of its own, so loads are uneven.

weight is float32, as the model keeps it (_keep_in_fp32_modules_strict) and training updates it: normal with the
config's initializer_range, 0.02 (the checkpoint's license gives no trained statistics), each expert's row scaled by
exp(0.15 z), so a token's logits have a standard deviation of about 1.6 to 1.8 across the 128 experts.

Rows of hidden_states whose top-4 choice is ambiguous are redrawn, because rounding may flip such a choice and the
backward's choice of experts must be the reference's. A logit's tolerance is 2^-14 times the sum of
|hidden_states x weight| over the channels (four times a float32 accumulation tolerance of 2^-16), plus 2e-6 (the
rounding of the probabilities, in logit units); a row is ambiguous when some chosen and some unchosen logit lie closer
than their summed tolerances (every pair is compared, since the tolerance varies from expert to expert), so that
logits erring by less than a tolerance choose the same experts. Rows whose 4th logit lies more than 80 below their
largest are redrawn too, so that the chosen probabilities stay normal float32 numbers, and, as the backward's
tempering, rows whose largest logit lies more than 5 above their second: their largest weight would come within 0.02 of
1 (above 1/(1+3e^-5), 0.980; within e^-5/(1+e^-5), 6.7e-3, only where the 3rd and 4th logits lie far
lower), where the row's gradient is small and the float32 rounding of the renormalization's backward (the cancelling
difference g - sum(g * w)) grows to a bfloat16 rounding of it.

Cases whose id ends in "_saturated" move one token in 2048 (at least 1) toward 4 random experts' rows (a combination
of them), so that those experts' logits lie up to a largest one between 96 and 127, keeping their own spread, and
another token in 2048 likewise before moving it along the combination of the experts' rows that lowers every logit
alike, so that its largest logit lies between -127 and -96. The rows' largest logits so span more than 192: exp
overflows float32 past 88.7 and underflows about 103 below zero, so neither an unshifted softmax nor one shifted by
any single constant keeps every row in range; a shift per row by its maximum does, and so does one by any other of its
chosen logits (a row's 4th logit lies at most MAX_SPAN below its largest, above), while the tokens' weights stay spread
over their experts.

Cases whose id ends in "_collapsed" model a router that has collapsed onto 2 experts: 2 random experts' rows also
carry (5, 6) / 30 times the unit mean direction m/|m|, which every token's hidden state carries with norm 30, so those
experts' logits are raised by about 5 and 6 for every token.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights; float32 like the
forward's topk_weights) is what the routed experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with
the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss scaling, a token-mean loss)
and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(6144) (2^-14.7). Each token's row is scaled by
exp(0.5 z) (tokens weigh differently in the loss) and its 4 values share a component (correlation 1/3 between two of
them), which the renormalization's backward removes: only the differences between a token's 4 values reach the
logits. The gradient rows of the lifted and lowered tokens are divided by their hidden state's root mean square, so
that their terms in grad_weight are as large as any other token's. One token in eight (a confidently predicted
token), drawn at random but never among the last 8 tokens, is scaled by a further 2^-20, so that a draw's last tokens
always carry an ordinary token's share of grad_weight. A fair coin, drawn after every other input, gives the whole
draw a token-sum loss's magnitude instead, 2^12 times larger.
"""
import torch

TOP_K = 4
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
MEAN_NORM = 30.0
INITIALIZER_RANGE = 0.02
EXPERT_SPREAD = 0.15
ACCUMULATION = 2.0 ** -14
PROBABILITY_TOLERANCE = 2.0e-6
MAX_SPAN = 80.0
MAX_TOP_GAP = 5.0  # the backward's tempering of nearly one-hot rows
SATURATED_EVERY = 1024  # one row in 2048 lifted, one in 2048 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
HOT_BOOSTS = (5.0, 6.0)
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
ORDINARY_TAIL = 8  # the last tokens are never confident
TOKEN_SUM_SCALE = 2.0 ** 12


def _ambiguous(rows, weight):
    """Whether each row (float64) has a near tie at its top-4 choice, a 4th logit too far below its largest or a
    largest logit too far above its second."""
    logits = rows @ weight.T
    tolerance = ACCUMULATION * (rows.abs() @ weight.abs().T) + PROBABILITY_TOLERANCE
    top = logits.topk(TOP_K, dim=-1)
    chosen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, top.indices, True)
    lowest = (logits - tolerance).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest = (logits + tolerance).masked_fill(chosen, float("-inf")).amax(dim=-1)
    span = top.values[:, 0] - top.values[:, TOP_K - 1]
    gap = top.values[:, 0] - top.values[:, 1]
    return (lowest < highest) | (span > MAX_SPAN) | (gap > MAX_TOP_GAP)


def _redraw_rows(states, weight):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        bad.append(_ambiguous(states[start:start + CHUNK].double(), weight).nonzero().flatten() + start)
    return torch.cat(bad)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]
    case_id = case["id"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    scale /= scale.square().mean().sqrt()
    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= MEAN_NORM / mean.norm()

    weight = torch.randn(experts, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE)
    weight *= torch.randn(experts, 1, generator=generator, device=device).mul_(EXPERT_SPREAD).exp_()

    if case_id.endswith("_collapsed"):
        # The hot experts' rows read the hidden states' mean direction, which every token carries with norm MEAN_NORM.
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_BOOSTS)]
        for expert, boost in zip(hot.tolist(), HOT_BOOSTS):
            weight[expert] += boost / MEAN_NORM ** 2 * mean
    weight64 = weight.double()

    def draw(count):
        return torch.randn(count, hidden, generator=generator, device=device).mul_(scale).add_(mean)

    # 1: the row's largest logit is lifted into SATURATED_LOGIT; -1: then all its logits are shifted below -96.
    saturated = torch.zeros(tokens, dtype=torch.int8, device=device)
    shift = None
    if case_id.endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        picked = torch.randperm(tokens, generator=generator, device=device)[:count]
        saturated[picked[:(count + 1) // 2]] = 1
        saturated[picked[(count + 1) // 2:]] = -1
        # The combination of the experts' rows that moves every expert's logit by one: weight @ shift = 1.
        ones = torch.ones(experts, 1, dtype=torch.float64)
        shift = (weight64.T @ torch.linalg.solve((weight64 @ weight64.T).cpu(), ones).to(device)).squeeze(-1)

    def saturate(rows, lowered):
        """Move each row (float32) so that TOP_K random experts' logits lie up to SATURATED_LOGIT.

        The row gains a combination of those experts' rows, solved (in float64, on the CPU) so that their logits
        become a target in SATURATED_LOGIT plus their own spread below their largest; the other experts' logits
        move only by the rows' cross terms. Rows where lowered is set are then moved along shift, which lowers
        every logit alike, so that their largest lies in -SATURATED_LOGIT.
        """
        logits = rows.double() @ weight64.T
        count = rows.shape[0]
        chosen = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)[:, :TOP_K]
        own = logits.gather(1, chosen)
        low, high = SATURATED_LOGIT
        top = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        lift = top + own - own.amax(dim=-1, keepdim=True) - own
        basis = weight64[chosen]
        gram = (basis @ basis.transpose(1, 2)).cpu()
        coefficients = torch.linalg.solve(gram, lift.cpu().unsqueeze(-1)).to(device)
        moved = rows.double() + (coefficients.transpose(1, 2) @ basis).squeeze(1)
        bottom = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        largest = (moved @ weight64.T).amax(dim=-1, keepdim=True)
        moved += torch.where(lowered.unsqueeze(-1), -(largest + bottom), 0.0) * shift
        return moved.float()

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index] != 0
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot], saturated[index][hot] < 0)
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _redraw_rows(hidden_states, weight64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep an ambiguous top-{TOP_K} choice after {MAX_REDRAWS} redraws")

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = torch.randn(tokens, TOP_K, generator=generator, device=device)
    grad += GRAD_SHARED * torch.randn(tokens, 1, generator=generator, device=device)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    confident[-ORDINARY_TAIL:] = False
    grad[confident] *= CONFIDENT_SCALE
    built = saturated != 0
    grad[built] /= hidden_states[built].float().square().mean(dim=-1, keepdim=True).sqrt()
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad *= TOKEN_SUM_SCALE
    return {"hidden_states": hidden_states, "weight": weight, "grad_topk_weights": grad}
