"""Hidden states, expert weights and router decisions of DeepSeek-V3's MoE layer.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale, normalized to unit mean square. Every token
also carries a common component of norm 28 along a random unit vector m (about 10% of its power), as hidden states
share a mean direction. One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter
of the median scale in the other tokens, holds +-sqrt(7168) = +-84.7 in it, about the value a channel that dominates a
token's residual stream takes after the RMS norm. The token's other channels keep their drawn values, so its mean
square is about 2.1 rather than the 1 a norm would leave.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, except for three groups of
intermediate units of each expert. 10 random units have gate rows 32 times larger, so their pre-activations pass
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is checked deep in both tails; their w2 columns are 8
times smaller. 20 other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's near
tails, its moderate negative tail and its approach to the identity at |gate| 4 to 7; their w2 columns are 2 times
smaller. One more unit (a "super weight" pair) has gate and up rows holding +-4 in the massive channel, so where a
massive token meets a super gate of its own sign its activation silu(gate) * up is about 1.1e5, past the float16
maximum 65504; its w2 column is 256 times smaller. The first massive token's first expert gets a super gate of that
token's sign, so every draw has such an activation. The weights are drawn 16 experts at a time, so no float32 copy
of a whole stack exists.

The routing is DeepseekV3TopkRouter's, in float64, on the generated hidden states: the sigmoid of the 256 experts'
logits hidden_states @ router.T; the correction bias added for the choice only; the 4 of 8 groups of 32 experts whose
two best biased scores sum highest; the 8 best biased scores within them; their unbiased scores renormalized to sum
to one (norm_topk_prob) and multiplied by routed_scaling_factor 2.5, so a token's 8 weights sum to 2.5. They are
listed largest weight first. Each router row is normal with standard deviation 2/sqrt(7168) orthogonal to m, scaled
by exp(0.2 z) per expert, plus (-4/28) m, so the logits have a mean of about -4 and a standard deviation of about 2,
and the experts' loads differ as a trained router's do. The correction bias is normal with standard deviation 0.01.

Up to four "tail experts" get row counts just past a multiple of a GEMM tile, so that experts' last, partial tiles are
checked: the four experts with the most pairs of routing weight 0.25 or more (a collapsed router's hot experts excepted)
keep only such pairs, and the fewest of those are moved away until their counts are 1, 3, 31 and -1 modulo 256 (at least
257, 259, 287 and 511 rows); where too few pairs remain, the same residues modulo 128 or 64 (at least 129, 131, 159 and
255, or 65, 67, 95 and 127 rows). An expert with too few such pairs even for that is left as drawn, so small cases have
fewer tail experts or none. A moved pair goes to the expert with the best biased score in the token's 4 groups outside
its 8, the tail experts and dead experts, and the token's 8 weights are its experts' scores renormalized again (times
2.5), largest first. Every pair of a tail expert keeps a weight of 0.25 or more, so leaving out any of its rows changes
the token's output by much more than rounding does.

Cases whose id ends in "_hardtail" scale the tail experts' w2 by 8 (a power of two, after every random draw), so
that each of their rows carries several times a whole ordinary token's output power.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 2 random experts in each
of 2 random groups have router row (5/28) m, along the hidden states' mean direction, plus a quarter of their random
row, so their logits average about 5, far above every other expert's: their groups are always chosen and each of the
4 is in nearly every token's top 8. Their expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(7168) and
a mean of (-12/28) m, so the logits have a mean of about -12 and a standard deviation of about 4. Every chosen score
then lies on the sigmoid's exponential tail, where the renormalized weights fall off as a softmax's do: a token's
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between.
"""
import torch

INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 28.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 10
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
NEAR_UNITS = 20
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
SUPER_WEIGHT = 4.0
SUPER_DOWN_SCALE = 1.0 / 256.0
WEIGHT_CHUNK = 16
LOGIT_MEAN = -4.0
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
PEAKED_LOGIT_MEAN = -12.0
EXPERT_SPREAD = 0.2
BIAS_STD = 0.01
N_GROUP = 8
TOPK_GROUP = 4
ROUTED_SCALING_FACTOR = 2.5
HOT_GROUPS = 2
HOT_PER_GROUP = 2
HOT_LOGIT = 5.0
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 8192
DEAD_EDGE = 4
DEAD_RUN = 8
TAIL_MIN_WEIGHT = 0.25
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
HARD_TAIL_SCALE = 8.0  # _hardtail cases: the tail experts' w2 times 8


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


def _scores(hidden_states, router):
    """DeepseekV3TopkRouter's sigmoid scores of every expert, in float64."""
    return torch.sigmoid(hidden_states.double() @ router.T)


def _group_mask(choice, experts):
    """The token's TOPK_GROUP groups whose two best biased scores sum highest, as an [n, experts] mask."""
    group_scores = choice.view(-1, N_GROUP, experts // N_GROUP).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=TOPK_GROUP, dim=-1)[1]
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_idx, True)
    return group_mask.unsqueeze(-1).expand(-1, N_GROUP, experts // N_GROUP).reshape(-1, experts)


def _weights(scores, ids):
    """The chosen experts' scores renormalized and scaled, largest first (ties by the smaller id)."""
    value = scores.gather(1, ids)
    order = torch.sort(ids, dim=1).indices
    ids, value = ids.gather(1, order), value.gather(1, order)
    value, position = torch.sort(value, dim=1, descending=True, stable=True)
    ids = ids.gather(1, position)
    return value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR, ids


def route(hidden_states, router, bias, allowed, top_k):
    """DeepseekV3TopkRouter in float64: (topk_weights, topk_ids), largest weight first, the weights renormalized and
    scaled by routed_scaling_factor; experts not `allowed` are never chosen."""
    experts = router.shape[0]
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        choice = (scores + bias).masked_fill(~allowed, float("-inf"))
        choice = choice.masked_fill(~_group_mask(choice, experts), float("-inf"))
        chosen = torch.topk(choice, k=top_k, dim=-1)[1]
        value, chosen = _weights(scores, chosen)
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def _tail_count(available, residue):
    """The largest row count <= available that is `residue` rows past a multiple of a tile (one row short of a whole
    tile for -1), with at least one whole tile before it; the largest tile of TAIL_TILES that allows one."""
    for tile in TAIL_TILES:
        rest = residue % tile
        least = tile + rest if residue > 0 else 2 * tile - 1
        if available >= least:
            return least + (available - least) // tile * tile
    return None


def tail_experts(hidden_states, router, bias, weights, ids, allowed, hot):
    """Set up to four experts' row counts just past a multiple of a tile (see the module docstring); a collapsed
    router's hot experts are not among them, and one with too few pairs (_tail_count gives None) is left as drawn. Draws
    no random numbers. Returns the new (weights, ids) and the tail experts set, with their counts."""
    experts = router.shape[0]
    candidate = allowed.clone()
    candidate[hot] = False
    eligible = (weights >= TAIL_MIN_WEIGHT) & candidate[ids]
    counts = torch.zeros(experts, dtype=torch.long, device=ids.device).index_add_(
        0, ids[eligible], torch.ones_like(ids[eligible]))
    # the most eligible pairs first; ties by the smaller id (a stable sort of the negated counts)
    order = torch.sort(-counts, stable=True).indices[:len(TAIL_RESIDUES)]
    targets = []
    for expert, residue in zip(order.tolist(), TAIL_RESIDUES):
        keep = _tail_count(int(counts[expert]), residue)
        if keep is not None:
            targets.append((expert, keep))
    if not targets:
        return weights, ids, targets
    is_target = torch.zeros(experts, dtype=torch.bool, device=ids.device)
    is_target[[expert for expert, _ in targets]] = True
    move = torch.zeros_like(ids, dtype=torch.bool)
    for expert, keep in targets:
        token, slot = torch.nonzero(ids == expert, as_tuple=True)
        weight = weights[token, slot]
        # keep the `keep` largest weights of 0.25 or more (ties by the earlier token), move the rest
        rank = torch.sort(-weight.double() * (weight >= TAIL_MIN_WEIGHT), stable=True).indices
        moved = rank[keep:]
        move[token[moved], slot[moved]] = True
    rows = torch.nonzero(move.any(dim=1)).squeeze(1)
    scores = _scores(hidden_states[rows], router)
    choice = (scores + bias).masked_fill(~allowed, float("-inf"))
    in_groups = _group_mask(choice, experts)
    blocked = (~in_groups | is_target.unsqueeze(0)).clone()
    blocked.scatter_(1, ids[rows], True)
    candidates = torch.where(blocked, float("-inf"), choice)
    order = torch.sort(candidates, dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1  # the j-th moved slot of a row takes its j-th candidate
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    value, new_ids = _weights(scores, new_ids)
    ids = ids.clone()
    weights = weights.clone()
    ids[rows] = new_ids
    weights[rows] = value
    return weights, ids, targets


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    peaked = case["id"].endswith("_peaked")
    router_scale = PEAKED_ROUTER_SCALE if peaked else ROUTER_SCALE
    logit_mean = PEAKED_LOGIT_MEAN if peaked else LOGIT_MEAN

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
        group_size = experts // N_GROUP
        groups = torch.randperm(N_GROUP, generator=generator, device=device)[:HOT_GROUPS]
        members = torch.rand(HOT_GROUPS, group_size, generator=generator, device=device).argsort(dim=1)
        hot = (groups.unsqueeze(1) * group_size + members[:, :HOT_PER_GROUP]).reshape(-1)
    else:
        hot = []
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
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * (router[hot] - (LOGIT_MEAN / COMMON_NORM)
                                                                             * common)
    allowed = torch.ones(experts, dtype=torch.bool, device=device)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        allowed[dead] = False
    values, ids = route(hidden_states, router, bias, allowed, top_k)
    values, ids, tails = tail_experts(hidden_states, router, bias, values, ids, allowed, hot)
    del router
    if case["id"].endswith("_hardtail"):  # a power of two, drawing no random numbers
        for expert, _ in tails:
            w2[expert] *= HARD_TAIL_SCALE
    # The first massive token's first expert gets a super gate of the token's sign, so that some activation
    # passes the float16 range in every draw, not only where a random sign happens to match.
    first = ids[spikes[0], 0]
    w13[first, super_unit[first], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
