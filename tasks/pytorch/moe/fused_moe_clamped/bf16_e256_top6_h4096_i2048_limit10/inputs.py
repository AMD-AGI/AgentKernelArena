"""Hidden states, expert weights and router decisions of DeepSeek-V4-Flash's MoE layer (256 routed experts, top 6).

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale, normalized to unit mean square. Every token
also carries a common component of norm 16 along a random unit vector m (about 6% of its power), as hidden states
share a mean direction. One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter
of the median scale in the other tokens, holds +-sqrt(4096) = +-64 in it.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, so a unit's gate and up
pre-activations have a standard deviation of about 1.3, except for these units of each expert, which reach the
clamped SwiGLU's limits (swiglu_limit 10: the gate clamped from above, up from both sides) and SiLU's tails:
- 32 "near" units whose gate and up rows are 6 times larger (pre-activations of standard deviation about 8): about
  a tenth of their gates pass 10, a fifth of their up values lie outside [-10, 10], and their gates cover SiLU's
  moderate negative tail and its approach to the identity at |gate| 4 to 7;
- 8 "large gate" units whose gate rows are 32 times larger (standard deviation about 42): their gates pass 10 or fall
  deep into SiLU's negative tail, below -88.7, where exp(-gate) overflows float32;
- 8 "large up" units whose up rows are 32 times larger: their up values lie outside [-10, 10] four times in five;
- 4 "off" units whose gate row reads the hidden states' common component with a negative weight, -2.5 m plus a
  random row of standard deviation 0.02, so that every token's gate there lies far below -10 (about -40 on average,
  deep in SiLU's negative tail), and whose up rows are 32 times larger;
- one "super weight" unit whose gate and up rows hold +-4 in the massive channel, so a massive token's
  pre-activations there reach about +-256, far past both limits.
The near, large and super units' w2 columns are 8 times smaller, so they carry a minor part of the output's power; the
off units' w2 columns are 256 times larger: their activations are many orders of magnitude below an ordinary unit's,
but a gate clamped from below at -10 would give them silu(-10) = -4.54e-4 times their up value. The weights are drawn
16 experts at a time, so no float32 copy of a whole stack exists.

The routing is DeepseekV4TopKRouter's, in float64, on the generated hidden states: scores sqrt(softplus(logits)) of
the experts' logits hidden_states @ router.T; the correction bias added for the choice only; the top 6 biased scores;
their unbiased scores renormalized to sum to one and multiplied by routed_scaling_factor 1.5, listed largest weight
first. Each router row is normal with standard deviation 4/sqrt(4096) orthogonal to m, scaled by exp(0.1 z) per
expert, plus (-10/16) m, so the logits have a mean of about -10 and a standard deviation of about 4; the correction
bias is normal with standard deviation 0.01.

Up to four "tail experts" get row counts just past a multiple of a GEMM tile, so that experts' last, partial tiles are
checked: the four experts with the most pairs of routing weight 0.25 or more (a collapsed router's hot experts
excepted) keep only such pairs, and the fewest of those are moved away until their counts are 1, 3, 31 and -1 modulo
256 (at least 257, 259, 287 and 511 rows); where too few pairs remain, the same residues modulo 128 or 64 (at least
129, 131, 159 and 255, or 65, 67, 95 and 127 rows). An expert with too few such pairs even for that is left as drawn,
so small cases have fewer tail experts or none. A moved pair goes to the expert with the best biased score outside
the token's 6, the tail experts and dead experts, and the token's 6 weights are its experts' scores renormalized
again (times 1.5), largest first. Every pair of a tail expert keeps a weight of 0.25 or more. The tail experts are
chosen and moved without random numbers.

Cases whose id ends in "_hardtail" scale the tail experts' w2 by 8 (a power of two, after every random draw), so that
each of their rows carries several times a whole ordinary token's output power.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 4 random experts have router
row (10/16) m, which reads the hidden states' common component, so their logits are about 10 for every token and each
of the 4 is in the top 6 of nearly every token. Their expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -18 and standard deviation about
7 (router rows 7/sqrt(4096) orthogonal to m, plus (-18/16) m), where sqrt(softplus(x)) approaches exp(x / 2): a
token's top weight is often ten times its 6th and the smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between.
"""
import torch

INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
SUPER_WEIGHT = 4.0
NEAR_UNITS = 32
NEAR_SCALE = 6.0
LARGE_GATE_UNITS = 8
LARGE_UP_UNITS = 8
LARGE_SCALE = 32.0
OFF_UNITS = 4
OFF_GATE = -2.5  # the off units' gate row: OFF_GATE m plus the random row, a gate of about -40 on every token
OFF_UP_SCALE = 32.0
OFF_DOWN_SCALE = 256.0
DOWN_SCALE = 1.0 / 8.0
WEIGHT_CHUNK = 16
LOGIT_MEAN = -10.0
ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 1.5
HOT_EXPERTS = 4
HOT_LOGIT = 10.0
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
PEAKED_LOGIT_MEAN = -18.0
PEAKED_ROUTER_SCALE = 7.0
TAIL_MIN_WEIGHT = 0.25
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
HARD_TAIL_SCALE = 8.0  # _hardtail cases: the tail experts' w2 times 8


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
    """DeepseekV4TopKRouter's sqrt(softplus) scores of every expert, in float64."""
    return torch.nn.functional.softplus(hidden_states.double() @ router.T).sqrt()


def _weights(scores, ids):
    """The chosen experts' scores renormalized and scaled, largest first (ties by the smaller id)."""
    order = torch.sort(ids, dim=1).indices
    ids = ids.gather(1, order)
    value = scores.gather(1, ids)
    value, position = torch.sort(value, dim=1, descending=True, stable=True)
    ids = ids.gather(1, position)
    return value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR, ids


def route(hidden_states, router, bias, allowed, top_k):
    """DeepseekV4TopKRouter in float64: (topk_weights, topk_ids), largest weight first, the weights renormalized and
    scaled by routed_scaling_factor; experts not `allowed` are never chosen."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        choice = (scores + bias).masked_fill(~allowed, float("-inf"))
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
    router's hot experts are not among them, and one with too few pairs (_tail_count gives None) is left as drawn.
    Draws no random numbers. Returns the new (weights, ids) and the tail experts set, with their counts."""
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
    blocked = is_target.unsqueeze(0).expand(rows.numel(), -1).clone()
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

    # Units of each expert: the near ones, the large gate, the large up, the off units and the super unit.
    special = NEAR_UNITS + LARGE_GATE_UNITS + LARGE_UP_UNITS
    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)[:, :special + OFF_UNITS + 1]
    near, large_gate = units[:, :NEAR_UNITS], units[:, NEAR_UNITS:NEAR_UNITS + LARGE_GATE_UNITS]
    large_up, off = units[:, NEAR_UNITS + LARGE_GATE_UNITS:special], units[:, special:special + OFF_UNITS]
    super_unit = units[:, special + OFF_UNITS]
    row_scale = torch.ones(experts, 2 * inter, device=device)
    row_scale.scatter_(1, near, NEAR_SCALE)
    row_scale.scatter_(1, near + inter, NEAR_SCALE)
    row_scale.scatter_(1, large_gate, LARGE_SCALE)
    row_scale.scatter_(1, large_up + inter, LARGE_SCALE)
    row_scale.scatter_(1, off + inter, OFF_UP_SCALE)
    w13 = _stack(experts, 2 * inter, hidden, row_scale, torch.ones(experts, hidden, device=device), generator,
                 device)
    col_scale = torch.ones(experts, inter, device=device)
    col_scale.scatter_(1, units, DOWN_SCALE)
    col_scale.scatter_(1, off, OFF_DOWN_SCALE)
    w2 = _stack(experts, hidden, inter, torch.ones(experts, hidden, device=device), col_scale, generator, device)
    del row_scale, col_scale
    rows = torch.arange(experts, device=device)
    sign = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign[1]
    for unit in range(OFF_UNITS):  # the off gates read the common component: about -40 on every token
        gate_rows = w13[rows, off[:, unit]].float() + OFF_GATE * common.float()
        w13[rows, off[:, unit]] = gate_rows.to(torch.bfloat16)
        del gate_rows

    router = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common  # reads the hidden states' common component: logits about 10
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
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
