"""Hidden states, expert weights and local routing of one rank of 4-way expert parallelism of DeepSeek-V4-Pro's MoE
layer: 96 of the 384 routed experts (the rank's experts are the layer's experts 0 to 95).

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale, normalized to unit mean square. Every token
also carries a common component of norm 24 along a random unit vector m (7% of its power), as hidden states share a
mean direction. One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the
median scale in the other tokens, holds +-sqrt(7168) = +-84.7 in it, the value a channel that dominates a token's
residual stream takes after the RMS norm.

w13 and w2 are normal with standard deviation 0.02 (initializer_range), so a unit's gate and up pre-activations have a
standard deviation of about 1.8, except for these groups of the 3072 units of each expert, which reach the SwiGLU
clamp (swiglu_limit 10: the gate clamped from above, up from both sides) and SiLU's tails:
- 32 "near-limit" units whose gate and up rows are 4.5 times larger (pre-activations of standard deviation about 8),
  which also cover SiLU's moderate negative tail and its approach to the identity;
- 8 "large gate" units whose gate rows are 24 times larger (standard deviation about 42): their gates pass 10 or fall
  deep into SiLU's negative tail (below -88.7, where exp(-gate) overflows float32);
- 8 "large up" units whose up rows are 24 times larger: their ups pass +-10 four times in five;
- one "super weight" unit whose gate and up rows hold +-4 in the massive channel, so that a massive token's
  pre-activations there reach about +-339, far past the clamp.
These units' w2 columns are 8 times smaller, so they carry a minor part of the output's power.
- 8 "dead" units whose gate rows read the hidden states' common component with weight -30/24 and whose up rows read it
  with 16/24: their gates lie near -30 and their ups near 16 on every token, so their activation silu(min(gate, 10)) *
  clamp(up, -10, 10) is nearly zero. Their w2 columns are positive, INIT_STD * exp(0.25 z): the activation a gate
  clamped from below at -10 as well would give them, silu(-10) * clamp(up, -10, 10), about -4.5e-4 times the up value,
  would add a term of one sign to every pair's output.
The weights are drawn a few experts at a time, so no float32 copy of a whole stack exists.

The routing is DeepseekV4TopKRouter's, in float64, on the generated hidden states, over all 384 experts of the layer:
scores sqrt(softplus(logits)) of the experts' logits hidden_states @ router.T; the correction bias added for the
choice only; the top 6 biased scores (in descending order); their unbiased scores renormalized to sum to one and
multiplied by routed_scaling_factor 2.5. Each router row is normal with standard deviation 4/sqrt(7168) orthogonal to
m, scaled by exp(0.1 z) per expert, plus -(10/24) m, so the logits have a mean of about -10 and a standard deviation
of about 4. The correction bias is normal with standard deviation 0.01. The rank's local routing keeps every token's 6
slots and weights: a slot whose expert is on the rank (ids 0 to 95) keeps its id, and a slot whose expert is on
another rank gets id 96 (num_experts), the off-rank id of Transformers' expert-parallel routing.

Four "tail experts" of the rank get row counts just past a multiple of a GEMM tile: the four of the rank's experts
with the most pairs of routing weight 0.5 or more keep only such pairs, and the fewest of those are moved away until
their counts are 1, 3 and 31 past a multiple of 256 and one short of one (or of 128 or 64 where fewer pairs exist; an
expert with too few is left as drawn). A moved pair goes to the token's next expert of the layer by biased score
outside its 6, the tail experts and the experts the case never chooses, and the token's 6 weights are its experts'
scores renormalized again and scaled, in descending order of the biased score. No random numbers are drawn there.

The last 4 tokens always have a slot on the rank: where one of them has none, it trades places with the last earlier
token that has one (every per-token input moves with it; no random numbers are drawn).

Cases whose id ends in "_hardtail" scale the tail experts' w2 by 8 (a power of two, after every random draw), so that
each of their rows carries several times an ordinary token's output power.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random
experts of the rank have router row (10/24) m, which reads the hidden states' common component, so their logits are
about 10 for every token and each of the 4 is in nearly every token's top 6. Their expert weights are drawn like every
other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -20 and standard deviation about
7 (router rows 7/sqrt(7168) orthogonal to m, plus -(20/24) m): a token's top weight is often ten times its 6th and the
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their correction bias is -10, which puts their biased
scores below every other expert's.

Cases whose id ends in "_onrank" have every token's 6 slots on the rank: the other ranks' 288 experts have a
correction bias of -10, so the rank receives 6 pairs per token, the most possible.
"""
import torch

EP_SIZE = 4
INIT_STD = 0.02  # initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 24.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
SUPER_WEIGHT = 4.0
NEAR_UNITS = 32
NEAR_SCALE = 4.5
LARGE_GATE_UNITS = 8
LARGE_UP_UNITS = 8
LARGE_SCALE = 24.0
DOWN_SCALE = 1.0 / 8.0
DEAD_UNITS = 8
DEAD_GATE = -30.0  # a dead unit's gate pre-activation on every token, through the common component
DEAD_UP = 16.0  # and its up pre-activation, past the clamp
DEAD_DOWN_SPREAD = 0.25
WEIGHT_CHUNK = 16
LOGIT_MEAN = -10.0
ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 2.5
HOT_EXPERTS = 4
HOT_LOGIT = 10.0
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
DEAD_BIAS = -10.0
PEAKED_LOGIT_MEAN = -20.0
PEAKED_ROUTER_SCALE = 7.0
TAIL_MIN_WEIGHT = 0.5
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
HARD_TAIL_SCALE = 8.0  # _hardtail cases: the tail experts' w2 times 8
LAST_ON_RANK = 4  # the last tokens that always have a slot on the rank


def _stack(experts, rows, cols, row_scale, col_scale, generator, device):
    """[experts, rows, cols] bfloat16, normal with std INIT_STD times row_scale[e, row] times col_scale[e, col]."""
    out = torch.empty(experts, rows, cols, device=device, dtype=torch.bfloat16)
    for start in range(0, experts, WEIGHT_CHUNK):
        stop = min(start + WEIGHT_CHUNK, experts)
        chunk = torch.randn(stop - start, rows, cols, generator=generator, device=device, dtype=torch.float32)
        chunk.mul_(row_scale[start:stop].unsqueeze(2) * INIT_STD).mul_(col_scale[start:stop].unsqueeze(1))
        out[start:stop] = chunk
        del chunk
    return out


def _scores(hidden_states, router):
    """DeepseekV4TopKRouter's scores sqrt(softplus(logits)) of every expert of the layer, in float64."""
    return torch.nn.functional.softplus(hidden_states.double() @ router.T).sqrt()


def _weights(scores):
    """The chosen experts' scores renormalized to sum to one and scaled by routed_scaling_factor."""
    return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR


def route(hidden_states, router, bias, top_k):
    """DeepseekV4TopKRouter in float64: (topk_weights, topk_ids) over every expert of the layer, in descending order
    of the biased score."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        # sorted=True: an unsorted top-k over 384 columns returns the ids in run-to-run different orders
        chosen = torch.topk(scores + bias, k=top_k, dim=-1, sorted=True)[1]
        weights.append(_weights(scores.gather(1, chosen)))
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


def tail_experts(hidden_states, router, bias, weights, ids, allowed, local, hot):
    """Set four of the rank's experts' row counts just past a multiple of a tile (see the module docstring); a
    collapsed router's hot experts are not among them. Returns the new (weights, ids) and the tail experts with their
    counts."""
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
    scores = _scores(hidden_states[rows], router)
    blocked = (~allowed | is_target).unsqueeze(0).expand(rows.numel(), -1).clone()
    blocked.scatter_(1, ids[rows], True)
    candidates = torch.where(blocked, float("-inf"), scores + bias)
    order = torch.sort(candidates, dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1  # the j-th moved slot of a row takes its j-th candidate
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    position = torch.sort((scores + bias).gather(1, new_ids), dim=1, descending=True, stable=True).indices
    new_ids = new_ids.gather(1, position)
    ids = ids.clone()
    weights = weights.clone()
    ids[rows] = new_ids
    weights[rows] = _weights(scores.gather(1, new_ids))
    return weights, ids, targets


def last_on_rank(ids, local):
    """A token order in which the last LAST_ON_RANK tokens have a slot on the rank: each of them without one trades
    places with the last earlier token that has one. No random numbers are drawn."""
    tokens = ids.shape[0]
    order = torch.arange(tokens, device=ids.device)
    has = (ids < local).any(dim=1)
    donors = torch.nonzero(has[:tokens - LAST_ON_RANK]).squeeze(1).tolist()
    for position in range(tokens - 1, tokens - 1 - LAST_ON_RANK, -1):
        if not bool(has[position]) and donors:
            donor = donors.pop()
            order[position], order[donor] = donor, position
    return order


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    peaked = case["id"].endswith("_peaked")
    onrank = case["id"].endswith("_onrank")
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
    hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS] if collapsed else []
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign = torch.randint(0, 2, (spikes.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[spikes, massive] = sign.float() * hidden ** 0.5
    hidden_states = states.to(torch.bfloat16)
    del states

    # Units of each expert: the near-limit ones, the large gate, the large up, the super unit and the dead ones.
    special = NEAR_UNITS + LARGE_GATE_UNITS + LARGE_UP_UNITS
    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)[:, :special + 1 + DEAD_UNITS]
    near, large_gate = units[:, :NEAR_UNITS], units[:, NEAR_UNITS:NEAR_UNITS + LARGE_GATE_UNITS]
    large_up, super_unit = units[:, NEAR_UNITS + LARGE_GATE_UNITS:special], units[:, special]
    dead = units[:, special + 1:]
    row_scale = torch.ones(experts, 2 * inter, device=device)
    row_scale.scatter_(1, near, NEAR_SCALE)
    row_scale.scatter_(1, near + inter, NEAR_SCALE)
    row_scale.scatter_(1, large_gate, LARGE_SCALE)
    row_scale.scatter_(1, large_up + inter, LARGE_SCALE)
    w13 = _stack(experts, 2 * inter, hidden, row_scale, torch.ones(experts, hidden, device=device), generator,
                 device)
    col_scale = torch.ones(experts, inter, device=device)
    col_scale.scatter_(1, units[:, :special + 1], DOWN_SCALE)
    w2 = _stack(experts, hidden, inter, torch.ones(experts, hidden, device=device), col_scale, generator, device)
    del row_scale, col_scale
    rows = torch.arange(experts, device=device)
    sign2 = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign2[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign2[1]
    # Dead units: gate rows along -m, up rows along +m (past the clamp on every token), positive w2 columns.
    gate_rows = (rows.unsqueeze(1), dead)
    up_rows = (rows.unsqueeze(1), dead + inter)
    w13[gate_rows] = (w13[gate_rows].float() + (DEAD_GATE / COMMON_NORM) * common.float()).to(torch.bfloat16)
    w13[up_rows] = (w13[up_rows].float() + (DEAD_UP / COMMON_NORM) * common.float()).to(torch.bfloat16)
    dead_down = torch.randn(experts, hidden, DEAD_UNITS, generator=generator, device=device)
    w2[rows.view(-1, 1, 1), torch.arange(hidden, device=device).view(1, -1, 1), dead.unsqueeze(1)] = (
        INIT_STD * dead_down.mul_(DEAD_DOWN_SPREAD).exp_()).to(torch.bfloat16)
    del dead_down

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common  # reads the hidden states' common component: logits about 10
    allowed = torch.ones(layer_experts, dtype=torch.bool, device=device)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        never = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE,
                                                                                            experts))
        bias[never] = DEAD_BIAS
        allowed[never] = False
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other ranks' experts are never chosen: every slot is on this rank
        allowed[experts:] = False
    values, ids = route(hidden_states, router, bias, top_k)
    values, ids, tails = tail_experts(hidden_states, router, bias, values, ids, allowed, experts, hot)
    del router
    if case["id"].endswith("_hardtail"):  # a power of two, drawing no random numbers
        for expert, _ in tails:
            w2[expert] *= HARD_TAIL_SCALE
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank
    order = last_on_rank(ids, experts)
    return {"hidden_states": hidden_states[order], "w13": w13, "w2": w2, "topk_weights": values[order].float(),
            "topk_ids": ids[order].to(torch.int32)}
