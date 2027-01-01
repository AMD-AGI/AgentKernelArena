"""Hidden states, expert weights and router decisions of Kimi-Linear-48B-A3B's MoE layer.

hidden_states is normal with each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier channels
at 16 times the median scale, normalized to unit mean square: the post-attention RMS norm's output, with the spread
of a norm weight and a few large channels. Every token also carries a common component of norm 17 along a random
unit vector m, as hidden states share a mean direction.

One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the median scale in
the other tokens, holds +-sqrt(2304) = +-48 in it, the value a channel that dominates a token's residual stream takes
after the RMS norm. Each expert has one unit (a "super weight" pair) whose gate and up rows hold +-6.5 in that
channel, so where a massive token meets a super gate of its own sign its activation silu(gate) * up reaches about
0.98e5, past the float16 maximum 65504 (bfloat16 and float32 hold it); its w2 column is 1024 times smaller. The first
massive token's first expert gets a super gate of that token's sign, so every draw has such an activation.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range (KimiLinearPreTrainedModel's
initialization), except for two groups of intermediate units of each expert. 4 random units have gate rows 32 times
larger, so their pre-activations pass |gate| = 88.7, where exp(|gate|) overflows float32, and SiLU is exercised deep in
both tails; their columns of w2 are 8 times smaller. 8 other random units have gate rows 5 times larger, so their
pre-activations spread over SiLU's near tails and its approach to the identity at |gate| 4 to 7; their columns of w2
are 2 times smaller. The weights are drawn 32 experts at a time, so no float32 copy of a whole stack exists.

The routing is KimiLinearTopkRouter's, in float64, on the generated hidden states: sigmoid of the 256 experts'
logits hidden_states @ router.T; the correction bias added for the choice only; with n_group = topk_group = 1 the
group step keeps every expert, so the choice is the top 8 biased scores; their unbiased scores renormalized to sum to
one (moe_renormalize) and multiplied by routed_scaling_factor 2.446, so a token's 8 weights sum to 2.446. Each router
row is normal with standard deviation 2/sqrt(2304) orthogonal to m, scaled by exp(0.1 z) per expert, plus -(4/17) m,
so the logits have a mean of about -4 and a standard deviation of about 2. The correction bias is normal with standard
deviation 0.01.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 4 random experts have
router row (5/17) m, along the hidden states' mean direction, plus a quarter of their random row, so their logits
average about 5 and each of the 4 is in the top 8 of nearly every token. Their expert weights are drawn like every
other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -11.5 and standard deviation
about 5 (router rows 5/sqrt(2304) orthogonal to m, plus -(11.5/17) m), so a token's top weight is several times its
8th and the smallest weights go far below 0.01.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their correction bias is -1, which puts their biased scores below every
token's 8th largest biased score among the other experts, so they receive no row.

Cases whose id ends in "_tails" restrict 70 experts' rows after the routing, so that per-expert row counts end in
short partial blocks of every power-of-two size from 16 to 256: the experts are the first 70 of a random permutation,
drawn after every other value, and the i-th keeps TAIL_COUNTS[i % 14] = 0 (no row), 1, 2, 3, 7, 15, 17, 31, 33, 63, 65,
127, 129 or 255 rows past a multiple of 256 (the largest such count not above its routed count), so that each of those
counts is held by 5 experts. An expert keeps its pairs of the latest tokens; each pair it gives up goes to the
token's best other expert by biased score outside the 70 and outside the token's choice, and the token's 8 weights are
renormalized over its new experts' scores.
"""
import torch

INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 4
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
NEAR_UNITS = 8
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
SUPER_WEIGHT = 6.5
SUPER_DOWN_SCALE = 1.0 / 1024.0
WEIGHT_CHUNK = 32
COMMON_NORM = 17.0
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
TAIL_BLOCK = 256
TAIL_COUNTS = (0, 1, 2, 3, 7, 15, 17, 31, 33, 63, 65, 127, 129, 255)  # _tails: rows past a multiple of TAIL_BLOCK
TAIL_EXPERTS = 70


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
    """KimiLinearTopkRouter in float64 (one group): (topk_weights, topk_ids), the weights scaled by
    routed_scaling_factor."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = torch.sigmoid(hidden_states[start:start + ROUTER_CHUNK].double() @ router.T)
        chosen = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False)[1]
        value = scores.gather(1, chosen)
        value = value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def restrict_tails(hidden_states, router, bias, values, ids, targets):
    """A _tails case's routing (see the docstring): the i-th target expert keeps the largest count of its latest
    pairs that is TAIL_COUNTS[i % len(TAIL_COUNTS)] past a multiple of TAIL_BLOCK; every pair given up goes to the
    token's best other expert by biased score outside the targets and the token's choice; the changed tokens' weights
    are renormalized over their new experts' scores."""
    tokens, top_k = ids.shape
    move = torch.zeros_like(ids, dtype=torch.bool)
    for i, target in enumerate(targets.tolist()):
        rest = TAIL_COUNTS[i % len(TAIL_COUNTS)]
        token, slot = (ids == target).nonzero(as_tuple=True)  # ascending token order
        count = token.numel()
        keep = 0 if rest == 0 else (count - rest) // TAIL_BLOCK * TAIL_BLOCK + rest if count >= rest else count
        move[token[:count - keep], slot[:count - keep]] = True
    changed = move.any(dim=1).nonzero().squeeze(1)
    states = hidden_states[changed].double()
    scores = torch.sigmoid(states @ router.T)
    ranked = (scores + bias).scatter(1, ids[changed], float("-inf"))
    ranked[:, targets] = float("-inf")
    candidates = torch.topk(ranked, k=top_k, dim=-1).indices  # descending: the j-th moved slot takes the j-th
    order = torch.cumsum(move[changed].long(), dim=1) - 1
    new_ids = torch.where(move[changed], candidates.gather(1, order.clamp(min=0)), ids[changed])
    value = scores.gather(1, new_ids)
    ids[changed] = new_ids
    values[changed] = value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
    return values, ids


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    peaked = case["id"].endswith("_peaked")
    tails = case["id"].endswith("_tails")
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    scale[channels[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    massive = channels[OUTLIER_CHANNELS]
    scale[massive] = MASSIVE_CHANNEL_SCALE
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common /= common.norm()
    states += COMMON_NORM * common.float()
    if collapsed:
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign_token = torch.randint(0, 2, (spikes.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[spikes, massive] = sign_token.float() * hidden ** 0.5
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    super_unit = units[:, LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (near, NEAR_GATE_SCALE)], 1, generator, device)
    w2 = _stack(experts, hidden, inter, [(large, DOWN_SCALE), (near, NEAR_DOWN_SCALE)], 2, generator, device)
    rows = torch.arange(experts, device=device)
    sign = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign[1]
    w2[rows, :, super_unit] *= SUPER_DOWN_SCALE

    router = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    if collapsed:
        router[hot] *= HOT_ROW_SPREAD
    means = torch.full((experts, 1), logit_mean, device=device, dtype=torch.float64)
    if collapsed:
        means[hot] = HOT_LOGIT
    router += (means / COMMON_NORM) * common
    bias = torch.randn(experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
    values, ids = route(hidden_states, router, bias, top_k)
    if tails:
        targets = torch.randperm(experts, generator=generator, device=device)[:TAIL_EXPERTS]
        values, ids = restrict_tails(hidden_states, router, bias, values, ids, targets)
    del router
    # The first massive token's first expert gets a super gate of the token's sign, so that some activation
    # passes the float16 range in every draw, not only where a random sign happens to match.
    first = ids[spikes[0], 0]
    w13[first, super_unit[first], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
