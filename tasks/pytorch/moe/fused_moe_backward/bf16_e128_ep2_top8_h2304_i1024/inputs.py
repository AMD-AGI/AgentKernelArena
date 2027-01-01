"""Hidden states, expert weights, local routing and output gradient of one rank of 2-way expert parallelism of
Kimi-Linear-48B-A3B's MoE layer: 128 of the 256 routed experts (the rank's experts are the layer's experts 0 to 127).

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, except for these intermediate
units of each expert. 4 random units have gate rows 32 times larger, so their pre-activations pass |gate| = 88.7,
where exp(|gate|) overflows float32, and SiLU is exercised deep in both tails; their up rows and their columns of w2
are 32 times smaller. 8 other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's
near tails, its moderate negative tail and its approach to the identity at |gate| 4 to 7; their up rows are 5 times
smaller. Each expert also has one unit (a "super weight" pair) whose gate and up rows hold +-6.5 in the
massive-activation channel (below), its w2 column 1024 times smaller. The weights are drawn 32 experts at a time, so
no float32 copy of a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 17 along a random unit vector m, as hidden
states share a mean direction (the sigmoid router reads it: below). One token in 256 (at least one) is a spike token:
its values in 4 random channels, the same for every spike token, are 16 times the median channel scale, with a fixed
sign per channel. One token in 1024 (at least one) is a massive-activation token: one random channel, a sixteenth of
the median scale in the other tokens, holds +-sqrt(2304) = +-48 in it, so where it meets a positive super gate its
activation silu(gate) * up reaches about 0.98e5, past the float16 maximum 65504. The mean direction m has no component
in that channel, so the super units see it on the massive tokens only.

The routing is KimiLinearTopkRouter's, in float64, on the generated hidden states, over all 256 experts of the layer:
sigmoid of the experts' logits hidden_states @ router.T; the correction bias added for the choice only; with n_group =
topk_group = 1 the group step keeps every expert, so the choice is the top 8 biased scores; their unbiased scores
renormalized to sum to one (moe_renormalize) and multiplied by routed_scaling_factor 2.446. Each router row is normal
with standard deviation 2/sqrt(2304) orthogonal to m, scaled by exp(0.1 z) per expert, plus -(4/17) m, so the logits
have a mean of about -4 and a standard deviation of about 2. The correction bias is normal with standard deviation
0.01. The router reads no value of the massive channel (its column is zero), so the massive tokens are chosen after
the routing: the first among the tokens with a slot on the rank, the others among all tokens, and the first massive
token's first on-rank expert gets a super gate of the token's sign, so that some activation passes the float16 range
in every draw. The rank's local routing keeps every token's 8 slots and weights: a slot whose expert is on the rank
(ids 0 to 127) keeps its id, and a slot whose expert is on the other rank gets id 128 (num_experts), the off-rank id
that Transformers' expert-parallel routing gives it.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random
experts of the rank have router row (5/17) m, along the hidden states' mean direction, plus a quarter of their random
row, so their logits average about 5 and each of the 4 is in every token's top 8. Their expert weights are drawn like
every other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -11.5 and standard deviation
about 5 (router rows 5/sqrt(2304) orthogonal to m, plus -(11.5/17) m), so a token's largest weight is several times
its 8th and the smallest weights go far below 0.01.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their correction bias is -1, which puts their biased
scores below every token's 8th largest biased score among the other experts, so they receive no row.

Cases whose id ends in "_onrank" have every token's 8 slots on the rank, as when the tokens of a micro-batch all prefer
one rank's experts: the other rank's 128 experts have a correction bias of -1, so the rank receives 8 pairs per token.

Cases whose id ends in "_tails" restrict every expert of the rank right after the local routing, so that per-expert
row counts end in short partial blocks of every power-of-two size from 16 to 256: in a random permutation drawn right
after the routing, the i-th expert keeps TAIL_COUNTS[i % 14] = 0 (no row), 1, 2, 3, 7, 15, 17, 31, 33, 63, 65, 127, 129
or 255 rows past a multiple of 256 (the largest such count not above its routed count), so that each of those counts
is held by 9 or 10 experts. An expert keeps its pairs of the latest tokens; each pair it gives up becomes an off-rank
slot (id 128, its weight kept).
The last 256 tokens' grad_out rows are then 16 times larger (after the coin below), so that the latest rows of every
expert, and the last tokens of the batch, carry a measurable share of each weight gradient.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20: the size of the residual-stream gradient that reaches an MoE
layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in the
loss. One token in 8 (at least one) is a confidently predicted token, whose row is a further 2^-20 times smaller. A
massive-activation token's row is 2^-17 times smaller, about the inverse of its super unit's activation, so its terms
in grad_w2 (the activation times grad_out) are of an ordinary token's size. Then a fair coin from the generator makes
the whole gradient 2^12 times larger (a token-sum loss's) in about half of the draws.

Cases whose id ends in "_exposed" give a measurable share of the weight gradients to what holds almost none of it in
the other cases: the massive tokens' terms and SiLU's near tails. The first massive token is the first, in the same
random order, among the tokens with an on-rank slot of routing weight 0.05 or more, and its largest-weight on-rank
expert's super gate takes its sign (a hot token: its super activation passes the float16 range); a second, cold
massive token is added, the first other token in that order with an on-rank slot whose on-rank experts' super gates
all have one sign, which the token takes the opposite of (no positive super gate on the rank); the drawn others
follow, with the drawn signs. After the coin, a massive token that meets a positive super gate on the rank gets its
normal grad_out row scaled to a root mean square of 2^-30 / w (w the token's largest on-rank routing weight, at least
0.05), the other massive tokens their normal rows at 2^-20, an ordinary token's (both 2^12 times larger with the
coin), without the per-token spread or the confident-token factor. Each expert's 8 near-tail units get gate rows
c (m / 17) + 0.08 times their drawn rows and up rows u (m / 17) plus their drawn rows (hidden_states @ m / 17 is about
1 for every token), so that a unit's gate stays in a band around c and its up value near u: c = 4.25, 4.25, 4.75,
4.75, -4.5, -5.5, -6.5 and -7.5, u = 4.4 for the four positive bands and 11, 24, 56 and 134 for the negative ones; the
positive bands' w2 columns are 2.5 times larger.

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: those of the last floor(tokens / 32) tokens (at least 16), a trailing run, and
of floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank that are not massive
tokens. A massive token in the trailing run keeps its row, so no massive token's row is zero. The earlier tokens are
chosen by the draw's last random call, and the rows are zeroed after every other value is drawn.
"""
import torch

EP_SIZE = 2
INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 17.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 1.0 / 16.0
LARGE_UNITS = 4
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 8
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
SUPER_WEIGHT = 6.5
SUPER_DOWN_SCALE = 1.0 / 1024.0
WEIGHT_CHUNK = 32
LOGIT_MEAN = -4.0
ROUTER_SCALE = 2.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 2.446
HOT_EXPERTS = 4
HOT_LOGIT = 5.0
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
DEAD_BIAS = -1.0
PEAKED_LOGIT_MEAN = -11.5
PEAKED_ROUTER_SCALE = 5.0
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
QUIET_EVERY = 8
QUIET_SCALE = 2.0 ** -20
MASSIVE_GRAD_SCALE = 2.0 ** -17
TOKEN_SUM_SCALE = 2.0 ** 12
EXPOSED_MASSIVE_GRAD = 2.0 ** 9
EXPOSED_WEIGHT_REF = 0.25
EXPOSED_MIN_WEIGHT = 0.05
EXPOSED_SPREAD = 0.08
EXPOSED_CENTRES = (4.25, 4.25, 4.75, 4.75, -4.5, -5.5, -6.5, -7.5)
EXPOSED_UP = (4.4, 4.4, 4.4, 4.4, 11.0, 24.0, 56.0, 134.0)
EXPOSED_DOWN = (2.5, 2.5, 2.5, 2.5, 1.0, 1.0, 1.0, 1.0)
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot, not massive tokens
MASKED_MIN = 8
TAIL_BLOCK = 256
TAIL_COUNTS = (0, 1, 2, 3, 7, 15, 17, 31, 33, 63, 65, 127, 129, 255)  # _tails: rows past a multiple of TAIL_BLOCK
TAIL_TOKENS = 256  # _tails: the last tokens' grad_out rows
TAIL_GRAD_SCALE = 16.0


def _stack(experts, rows, cols, groups, unit_dim, generator, device):
    """[experts, rows, cols] bfloat16, normal with std INIT_STD; each group's units' rows (dim 1) or columns (dim 2)
    scaled by the group's factor."""
    out = torch.empty(experts, rows, cols, device=device, dtype=torch.bfloat16)
    for start in range(0, experts, WEIGHT_CHUNK):
        stop = min(start + WEIGHT_CHUNK, experts)
        chunk = torch.randn(stop - start, rows, cols, generator=generator, device=device, dtype=torch.float32)
        shape = (stop - start, rows, 1) if unit_dim == 1 else (stop - start, 1, cols)
        scale = torch.full(shape, INIT_STD, device=device)
        for units, unit_scale in groups:
            scale.scatter_(unit_dim, units[start:stop].unsqueeze(3 - unit_dim), unit_scale * INIT_STD)
        out[start:stop] = chunk.mul_(scale)
        del chunk
    return out


def route(hidden_states, router, bias, top_k):
    """KimiLinearTopkRouter in float64 (one group): (topk_weights, topk_ids) over every expert of the layer, the
    weights scaled by routed_scaling_factor."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = torch.sigmoid(hidden_states[start:start + ROUTER_CHUNK].double() @ router.T)
        chosen = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False)[1]
        value = scores.gather(1, chosen)
        value = value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def _exposed_cold(w13, ids, order, massive_tokens, sign, massive, super_unit, experts):
    """An _exposed case's second massive token: the first other token in the drawn order with an on-rank slot whose
    on-rank experts' super gates all have one sign, which it takes the opposite of (a cold token: no positive super
    gate on the rank); the drawn others follow it, in that order, with the drawn signs."""
    first = massive_tokens[0]
    super_sign = w13[torch.arange(experts, device=ids.device), super_unit, massive].float().sign()
    slot_sign = torch.where(ids < experts, super_sign[ids.clamp(max=experts - 1)], 0.0)
    positive, negative = (slot_sign > 0).any(dim=1), (slot_sign < 0).any(dim=1)
    agree = positive ^ negative
    agree[first] = False
    second = order[int(agree[order].int().argmax())]
    others = order[(order != first) & (order != second)][:sign.numel() - 1]
    massive_tokens = torch.cat([first.view(1), second.view(1), others])
    sign = torch.cat([sign[:1], torch.where(positive[second], -1, 1).view(1).to(sign.dtype), sign[1:]])
    return massive_tokens, sign


def _expose(w13, w2, ids, values, grad_out, token_scale, massive_tokens, sign, massive, super_unit, near, common,
            experts, inter):
    """An _exposed case's gradient rows of the massive tokens and its near-tail units' bands (see the docstring)."""
    rows = torch.arange(experts, device=ids.device)
    super_sign = w13[rows, super_unit, massive].float().sign()
    on = ids[massive_tokens] < experts
    hot = (on & (super_sign[ids[massive_tokens].clamp(max=experts - 1)] * sign.float().unsqueeze(1) > 0)).any(dim=1)
    weight = torch.where(on, values[massive_tokens], 0.0).amax(dim=1).clamp(min=EXPOSED_MIN_WEIGHT).float()
    target = torch.where(hot, GRAD_RMS * MASSIVE_GRAD_SCALE * EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF / weight,
                         GRAD_RMS)
    grad_out[massive_tokens] *= (target.unsqueeze(1) / token_scale[massive_tokens])
    mean = common.float() / COMMON_NORM  # hidden_states @ mean is about 1 for every token
    rows = rows[:, None]
    bands = near[:, :len(EXPOSED_CENTRES)]
    centre = torch.tensor(EXPOSED_CENTRES, device=ids.device)[None, :, None]
    w13[rows, bands] = (centre * mean + EXPOSED_SPREAD * w13[rows, bands].float()).to(torch.bfloat16)
    up = torch.tensor(EXPOSED_UP, device=ids.device)[None, :, None]
    w13[rows, inter + bands] = (up * mean + w13[rows, inter + bands].float()).to(torch.bfloat16)
    down = torch.tensor(EXPOSED_DOWN, device=ids.device)[None, :, None]
    w2[rows, :, bands] = (down * w2[rows, :, bands].float()).to(torch.bfloat16)


def _mask(grad_out, ids, massive_tokens, generator, tokens, experts):
    """A _masked case's zero grad_out rows (see the docstring): a trailing run (right padding) and single earlier tokens
    with an on-rank slot (loss-masked labels, whose rows are zero at the last MoE layer), none of them a massive
    token."""
    device = grad_out.device
    run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
    massive = torch.zeros(tokens, dtype=torch.bool, device=device)
    massive[massive_tokens] = True
    zero = ~massive
    zero[:tokens - run] = False
    eligible = (ids[:tokens - run] < experts).any(dim=1) & ~massive[:tokens - run]
    pool = eligible.nonzero().squeeze(1)
    order = torch.randperm(pool.numel(), generator=generator, device=device)
    zero[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = True
    grad_out[zero] = 0.0


def restrict_tails(ids, targets, experts):
    """A _tails case's local routing (see the docstring): the i-th target expert keeps the largest count of its latest
    pairs that is TAIL_COUNTS[i % len(TAIL_COUNTS)] past a multiple of TAIL_BLOCK; the pairs it gives up become
    off-rank slots."""
    for i, target in enumerate(targets.tolist()):
        rest = TAIL_COUNTS[i % len(TAIL_COUNTS)]
        token, slot = (ids == target).nonzero(as_tuple=True)  # ascending token order
        count = token.numel()
        keep = 0 if rest == 0 else (count - rest) // TAIL_BLOCK * TAIL_BLOCK + rest if count >= rest else count
        ids[token[:count - keep], slot[:count - keep]] = experts
    return ids


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    onrank = case["id"].endswith("_onrank")
    peaked = case["id"].endswith("_peaked")
    exposed = case["id"].endswith("_exposed")
    masked = case["id"].endswith("_masked")
    tails = case["id"].endswith("_tails")
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    spike_channels = channels[:SPIKE_CHANNELS]
    massive = channels[SPIKE_CHANNELS]
    scale[massive] = MASSIVE_CHANNEL_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common[massive] = 0.0  # the super units read the massive channel: no token reaches them through the mean
    common /= common.norm()
    states += COMMON_NORM * common.float()
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    states[spikes[:, None], spike_channels] = (SPIKE_SCALE * scale.median() * spike_sign).expand(spikes.numel(), -1)
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    super_unit = units[:, LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (inter + large, UP_SCALE), (near, NEAR_GATE_SCALE),
                                              (inter + near, NEAR_UP_SCALE)], 1, generator, device)
    w2 = _stack(experts, hidden, inter, [(large, LARGE_DOWN_SCALE)], 2, generator, device)
    rows = torch.arange(experts, device=device)
    sign = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign[1]
    w2[rows, :, super_unit] *= SUPER_DOWN_SCALE

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    means = torch.full((layer_experts, 1), logit_mean, device=device, dtype=torch.float64)
    if collapsed:
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        router[hot] *= HOT_ROW_SPREAD
        means[hot] = HOT_LOGIT
    router += (means / COMMON_NORM) * common
    router[:, massive] = 0.0  # the routing does not depend on the massive tokens
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other rank's experts are never chosen: every slot is on this rank
    values, ids = route(hidden_states, router, bias, top_k)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: the other rank's experts are off-rank
    if tails:
        ids = restrict_tails(ids, torch.randperm(experts, generator=generator, device=device), experts)

    # The massive tokens, the first among the tokens with a slot on the rank; its first on-rank expert gets a super
    # gate of the token's sign, so that some activation passes the float16 range in every draw.
    order = torch.randperm(tokens, generator=generator, device=device)
    on_rank = (ids < experts).any(dim=1)[order]
    on_weight = torch.where(ids < experts, values, 0.0)
    if exposed:  # the first among the tokens with an on-rank slot of routing weight EXPOSED_MIN_WEIGHT or more
        on_rank = (on_weight.amax(dim=1) >= EXPOSED_MIN_WEIGHT)[order]
    first = order[int(on_rank.int().argmax())]
    massive_tokens = torch.cat([first.view(1), order[order != first][:max(1, tokens // MASSIVE_EVERY) - 1]])
    sign_token = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    expert = ids[first][ids[first] < experts][:1]
    if exposed:  # the first massive token's largest-weight on-rank expert
        expert = ids[first, on_weight[first].argmax()].view(1)
    w13[expert, super_unit[expert], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    if exposed:  # no random number is drawn for it
        massive_tokens, sign_token = _exposed_cold(w13, ids, order, massive_tokens, sign_token, massive, super_unit,
                                                   experts)
    hidden_states[massive_tokens, massive] = (sign_token * hidden ** 0.5).to(torch.bfloat16)

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // QUIET_EVERY)]] *= QUIET_SCALE
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):  # the coin (_masked zero rows come after it)
        grad_out *= TOKEN_SUM_SCALE
    if tails:  # no random number is drawn for it
        grad_out[tokens - TAIL_TOKENS:] *= TAIL_GRAD_SCALE
    if exposed:  # no random number is drawn for it
        _expose(w13, w2, ids, values, grad_out, token_scale, massive_tokens, sign_token, massive, super_unit, near,
                common, experts, inter)
    if masked:  # drawn last: every other value of the draw is as drawn without it
        _mask(grad_out, ids, massive_tokens, generator, tokens, experts)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
