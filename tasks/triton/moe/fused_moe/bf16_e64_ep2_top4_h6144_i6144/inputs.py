"""Hidden states, expert weights and local routing of one rank of 2-way expert parallelism of Mistral Large 4's MoE
layer: 64 of the 128 routed experts (the rank's experts are the layer's experts 0 to 63).

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale, normalized to unit mean square. Every token
also carries a common component of norm 24 along a random unit vector m (about 9% of its power), as hidden states
share a mean direction. One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter
of the median scale in the other tokens, holds +-sqrt(6144) = +-78.4 in it, the value a channel that dominates a
token's residual stream takes after the RMS norm.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, except for three groups of
intermediate units of each expert. 24 random units (1/256) have gate rows 32 times larger, so their pre-activations
pass |gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is checked deep in both tails; their w2 columns are
8 times smaller. 48 other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's
near tails, its moderate negative tail and its approach to the identity at |gate| 4 to 7; their w2 columns are 2
times smaller. One more unit (a "super weight" pair) has gate and up rows holding +-4 in the massive channel, so
where a massive token meets a super gate of its own sign its activation silu(gate) * up is about 9.8e4, past the
float16 maximum 65504; its w2 column is 256 times smaller. The first massive token with a slot on the rank gets, in
its first such slot's expert, a super gate of the token's sign, so every draw has such an activation; a draw in which
no massive token has a slot on the rank is drawn again, whole, from where the generator stands (a check that draws no
random numbers, so every other draw is as drawn the first time). The weights are drawn 8 experts at a time, so no
float32 copy of a whole stack exists.

The routing is MistralLarge4TextTopkRouter's, in float64, on the generated hidden states, over all 128 experts of the
layer: the softmax of the experts' logits hidden_states @ router.T; with n_group = topk_group = 1 its group mask keeps
every expert, so the choice is the top 4 probabilities; their probabilities renormalized to sum to one (times
routed_scaling_factor 1.0). Each router row is normal with standard deviation 2/sqrt(6144) orthogonal to m, scaled by
exp(0.15 z) per expert, so the logits have a standard deviation of about 2 and the experts' loads differ as a trained
router's do. The rank's local routing keeps every token's 4 slots and weights: a slot whose expert is on the rank (ids
0 to 63) keeps its id, and a slot whose expert is on the other rank gets id 64 (num_experts), the off-rank id of
Transformers' expert-parallel routing.

Up to four "tail experts" of the rank get row counts just past a multiple of a GEMM tile, so that experts' last, partial
tiles are checked: the four of the rank's experts with the most pairs of routing weight 0.25 or more (a collapsed
router's hot experts excepted) keep only such pairs, and the fewest of those are moved away until their counts are 1, 3,
31 and -1 modulo 256 (at least 257, 259, 287 and 511 rows); where too few pairs remain, the same residues modulo 128 or
64 (at least 129, 131, 159 and 255, or 65, 67, 95 and 127 rows). An expert with too few such pairs even for that is left
as drawn, so small cases have fewer tail experts or none. A moved pair goes to the token's next expert of the layer by
probability outside its 4, the tail experts and dead experts, and the token's 4 weights are its experts' probabilities
renormalized again. No random numbers are drawn there.

The last 4 tokens always have a slot on the rank and, outside the _onrank and _collapsed cases, a slot off the rank:
where one of them lacks either, it trades places with the last earlier token that has both (every per-token input
moves with it; no random numbers are drawn), so that an error confined to the last rows of the output is visible in
every draw and the last rows hold off-rank slots.

Each token's 4 slots (ids with their weights) are then put in a random order of their own, drawn last, as
MistralLarge4TextTopkRouter takes its top 4 with sorted=False, which promises no order.

Cases whose id ends in "_hardtail" scale the tail experts' w2 by 8 (a power of two, after every random draw), so
that each of their rows carries several times a whole ordinary token's output power.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 2 random
experts of the rank have router row (7/24) m, along the hidden states' mean direction, plus a quarter of their random
row, so their logits average about 7, above nearly every other expert's: each is in nearly every token's top 4. Their
expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(6144), so
the logits have a standard deviation of about 4 and the smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their router rows are -(30/24) m, so their logits are
about -30, below every other expert's.

Cases whose id ends in "_onrank" have every token's 4 slots on the rank, as when the tokens of a micro-batch all
prefer one rank's experts: the other rank's 64 experts have router rows -(30/24) m, so their logits are about -30,
below every expert's of this rank.
"""
import torch

EP_SIZE = 2
INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 24.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 24
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
NEAR_UNITS = 48
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
SUPER_WEIGHT = 4.0
SUPER_DOWN_SCALE = 1.0 / 256.0
WEIGHT_CHUNK = 8
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.15
ROUTED_SCALING_FACTOR = 1.0
HOT_EXPERTS = 2
HOT_LOGIT = 7.0
HOT_ROW_SPREAD = 0.25
AWAY_LOGIT = -30.0  # router rows of experts never chosen (_sparse dead experts, the other rank in _onrank)
ROUTER_CHUNK = 8192
DEAD_EDGE = 4
DEAD_RUN = 8
TAIL_MIN_WEIGHT = 0.25
TAIL_RESIDUES = (1, 3, 31, 255)  # rows past a multiple of the tile, modulo the tile (255: one row short of a tile)
TAIL_TILES = (256, 128, 64)
HARD_TAIL_SCALE = 8.0  # _hardtail cases: the tail experts' w2 times 8
LAST_ON_RANK = 4  # the last tokens that always have a slot on the rank (and, where the routing allows, one off it)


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


def _probs(hidden_states, router):
    """MistralLarge4TextTopkRouter's softmax probabilities over every expert of the layer, in float64."""
    logits = hidden_states.double() @ router.T
    probs = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
    return probs / probs.sum(dim=-1, keepdim=True)


def _weights(probs):
    """The chosen experts' probabilities renormalized to sum to one, times routed_scaling_factor."""
    return probs / (probs.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR


def route(hidden_states, router, top_k):
    """MistralLarge4TextTopkRouter in float64 (one group): (topk_weights, topk_ids) over every expert of the layer,
    largest probability first."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        probs = _probs(hidden_states[start:start + ROUTER_CHUNK], router)
        chosen = torch.topk(probs, k=top_k, dim=-1, sorted=True)[1]
        weights.append(_weights(probs.gather(1, chosen)))
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def _tail_count(available, residue):
    """The largest row count <= available that is `residue` rows past a multiple of a tile (the residue taken modulo
    the tile), with at least one whole tile before it; the largest tile of TAIL_TILES that allows one."""
    for tile in TAIL_TILES:
        least = tile + residue % tile
        if available >= least:
            return least + (available - least) // tile * tile
    return None


def tail_experts(hidden_states, router, weights, ids, allowed, local, hot):
    """Set up to four of the rank's experts' row counts just past a multiple of a tile (see the module docstring); a
    collapsed router's hot experts are not among them, and one with too few pairs (_tail_count gives None) is left as
    drawn. Returns the new (weights, ids) and the tail experts set, with their counts."""
    experts = router.shape[0]
    candidate = allowed.clone()
    candidate[local:] = False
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
        # keep the `keep` largest weights of TAIL_MIN_WEIGHT or more (ties by the earlier token), move the rest
        rank = torch.sort(-weight.double() * (weight >= TAIL_MIN_WEIGHT), stable=True).indices
        moved = rank[keep:]
        move[token[moved], slot[moved]] = True
    rows = torch.nonzero(move.any(dim=1)).squeeze(1)
    probs = _probs(hidden_states[rows], router)
    blocked = (~allowed | is_target).unsqueeze(0).expand(rows.numel(), -1).clone()
    blocked.scatter_(1, ids[rows], True)
    candidates = torch.where(blocked, -1.0, probs)
    order = torch.sort(candidates, dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1  # the j-th moved slot of a row takes its j-th candidate
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    position = torch.sort(probs.gather(1, new_ids), dim=1, descending=True, stable=True).indices
    new_ids = new_ids.gather(1, position)
    ids = ids.clone()
    weights = weights.clone()
    ids[rows] = new_ids
    weights[rows] = _weights(probs.gather(1, new_ids))
    return weights, ids, targets


def last_on_rank(ids, local, mixed):
    """A token order in which the last LAST_ON_RANK tokens have a slot on the rank (and, if `mixed`, one off it): each
    of them without one trades places with the last earlier token that has one. No random numbers are drawn."""
    tokens = ids.shape[0]
    order = torch.arange(tokens, device=ids.device)
    has = (ids < local).any(dim=1)
    if mixed:
        has &= (ids >= local).any(dim=1)
    donors = torch.nonzero(has[:tokens - LAST_ON_RANK]).squeeze(1).tolist()
    for position in range(tokens - 1, tokens - 1 - LAST_ON_RANK, -1):
        if not bool(has[position]) and donors:
            donor = donors.pop()
            order[position], order[donor] = donor, position
    return order


def make_inputs(case, inputs, generator, device):
    while True:  # a draw without an on-rank massive token is drawn again (see the module docstring)
        drawn = _draw(case, generator, device)
        if drawn is not None:
            return drawn


def _draw(case, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    onrank = case["id"].endswith("_onrank")
    router_scale = PEAKED_ROUTER_SCALE if case["id"].endswith("_peaked") else ROUTER_SCALE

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
    hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS] if collapsed else []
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

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * router[hot]
    allowed = torch.ones(layer_experts, dtype=torch.bool, device=device)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        allowed[dead] = False
    if onrank:
        allowed[experts:] = False  # the other rank's experts are never chosen: every slot is on this rank
    router[~allowed] = (AWAY_LOGIT / COMMON_NORM) * common
    values, ids = route(hidden_states, router, top_k)
    values, ids, tails = tail_experts(hidden_states, router, values, ids, allowed, experts, hot)
    del router
    if case["id"].endswith("_hardtail"):  # a power of two, drawing no random numbers
        for expert, _ in tails:
            w2[expert] *= HARD_TAIL_SCALE
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: the other rank's experts are off-rank
    # The first massive token with a slot on the rank gets, in its first such slot's expert, a super gate of the
    # token's sign, so that some activation passes the float16 range in every draw.
    on_rank = (ids[spikes] < experts).any(dim=1)
    if not bool(on_rank.any()):
        return None
    first = int(torch.nonzero(on_rank)[0, 0])
    slots = ids[spikes[first]]
    expert = slots[slots < experts][0]
    w13[expert, super_unit[expert], massive] = SUPER_WEIGHT * sign_token[first].to(torch.bfloat16)
    order = last_on_rank(ids, experts, not (onrank or collapsed))
    values, ids = values[order], ids[order]
    # Each token's slots in a random order of its own (sorted=False promises none), drawn last.
    slot_order = torch.rand(tokens, top_k, generator=generator, device=device, dtype=torch.float64).argsort(
        dim=1, stable=True)
    return {"hidden_states": hidden_states[order], "w13": w13, "w2": w2,
            "topk_weights": values.gather(1, slot_order).float(),
            "topk_ids": ids.gather(1, slot_order).to(torch.int32)}
