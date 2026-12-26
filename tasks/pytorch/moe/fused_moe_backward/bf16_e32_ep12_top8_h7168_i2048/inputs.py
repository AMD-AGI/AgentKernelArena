"""Hidden states, expert weights, local routing and output gradient of one rank of 12-way expert parallelism of Kimi
K2's MoE layer: 32 of the 384 routed experts (the rank's experts are the layer's experts 0 to 31).

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, except for two groups of
intermediate units of each expert. 8 random units (1/256 of them) have gate rows 32 times larger, so their
pre-activations reach |gate| > 88.7, where exp(|gate|) overflows float32, and SiLU and its derivative are exercised
deep in both tails; their up rows are 32 times smaller, and so are their columns of w2 outside the _tails cases
(below), so that neither their activations nor their up rows' gradients dominate grad_w2 and grad_w13. 16 other random
units (1/128) have gate rows 5 times larger, so their pre-activations spread over SiLU's near tails, its moderate
negative tail and its approach to the identity at |gate| 4 to 7; their up rows are 5 times smaller. The weights are
drawn a few experts at a time, so no float32 copy of a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 24 along a random unit vector m (7% of a
token's power), as hidden states share a mean direction. One token in 256 (at least one) is a spike token: its values
in 4 random channels, the same for every spike token, are 16 times the median channel scale, with a fixed sign per
channel, so that the large values are token-sparse and no channel dominates a column of grad_w13.

The routing is DeepseekV3TopkRouter's, in float64, on the generated hidden states, over all 384 experts of the layer:
sigmoid of the experts' logits hidden_states @ router.T; the correction bias added for the choice only; with
n_group = topk_group = 1 the choice is the top 8 biased scores (in descending order); their unbiased scores
renormalized to sum to one (norm_topk_prob) and multiplied by routed_scaling_factor 2.827. Each router row is normal
with standard deviation 2/sqrt(7168) orthogonal to m, scaled by exp(0.1 z) per expert, plus -(5/24) m, so the logits
have a mean of about -5 and a standard deviation of about 2 and the experts' loads differ. The correction bias is
normal with standard deviation 0.01. The rank's local routing keeps every token's 8 slots and weights: a slot whose
expert is on the rank (ids 0 to 31) keeps its id, and a slot whose expert is on another rank gets id 32
(num_experts), the off-rank id of Transformers' expert-parallel routing. A token has 2/3 of a slot on the rank on
average.

The last 4 tokens always have a slot on the rank: where one of them has none, it trades places with the last earlier
token that has one (every per-token input moves with it; no random numbers are drawn). Their grad_out rows (below)
take the draw's root mean square without the per-token spread, plus 0.05 of their norm (0.05 sqrt(tokens / 4096) below
4096 tokens) along the sum of the unit forward outputs (a @ w2[e]^T) of the token's on-rank pairs, so that every one
of their routing-weight gradients, a single dot product, is far from zero: an error confined to the last tokens is
visible in every output of every draw.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random
experts of the rank have router row (5/24) m, along the hidden states' mean direction, plus a quarter of their random
row, so their logits average about 5, above every other expert's: each is in nearly every token's top 8. Their
expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -12.5 and standard deviation
about 5 (router rows 5/sqrt(7168) orthogonal to m, plus -(12.5/24) m), so the smallest weights reach a few
thousandths and below.

Cases whose id ends in "_sparse" have 8 dead experts on the rank that the router never selects: the rank's first 2, its
last 2 and a random run of 4 consecutive ones in between. Their correction bias is -1, which puts their biased scores
below every other expert's.

Cases whose id ends in "_onrank" have every token's 8 slots on the rank: the other ranks' 352 experts have a
correction bias of -1, which puts their biased scores below every expert's of this rank.

Cases whose id ends in "_tails" leave the large units' columns of w2 at the ordinary scale (their up rows stay 32 times
smaller): the gradient reaching such a unit is then an ordinary unit's, so its gate gradient, which carries SiLU's
derivative deep in its tails, reaches grad_hidden_states through the 32 times larger gate row at about an ordinary
unit's size.

Cases whose id ends in "_tailexperts" give four of the rank's experts row counts just past a multiple of a GEMM tile
(see tail_experts, which draws no random numbers): the four with the most pairs of routing weight 0.4 or more (a
seventh of the token's weight) keep only such pairs, the fewest of them moved to each token's next expert by biased
score, until their counts are 1, 3 and 31 past a multiple of 256 and one short of one (or of 128 or 64 where fewer
pairs exist); the
grad_out rows of the tokens with a pair on one of them are then 16 times larger, so that each of their rows carries a
visible share of every gradient.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by exp(0.5
z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches an MoE
layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in the loss.
In each draw, with probability one half (a draw of the seeded generator), it is 2^12 times larger (2^-8), a token-sum
loss's. The last 4 tokens' rows are then set as described above (drawing no random numbers). In cases whose id
contains "_hardtail" the last 256 tokens' rows are instead rescaled to 16 times the draw's root mean square, without
their per-token spread (the last 4 then aligned as above): a reduction over the tokens that drops a partial last
block of any size loses that block's large share there.

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last floor(tokens / 32) tokens (at least 16), a trailing run, and
floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank that are not spike
tokens. They are drawn last, after every other value of the draw (a random permutation of those tokens), so a
kernel that scales each token's row of grad_out by its own largest magnitude divides 0 by 0 there.
"""
import torch

EP_SIZE = 12
INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.25
COMMON_NORM = 24.0
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
LARGE_UNITS = 8
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 16
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
WEIGHT_CHUNK = 8
LOGIT_MEAN = -5.0
ROUTER_SCALE = 2.0
PEAKED_LOGIT_MEAN = -12.5
PEAKED_ROUTER_SCALE = 5.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 2.827
HOT_EXPERTS = 4
HOT_LOGIT = 5.0
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 8192
DEAD_EDGE = 2
DEAD_RUN = 4
DEAD_BIAS = -1.0
LAST_ON_RANK = 4  # the last tokens that always have a slot on the rank
ALIGN = 0.05  # their grad_out rows' component along their on-rank pairs' forward outputs, relative to the row norm,
ALIGN_FULL = 4096  # times sqrt(tokens / ALIGN_FULL) below ALIGN_FULL tokens (a few percent of grad_topk_weights' energy)
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot, not spike tokens
MASKED_MIN = 8
TAIL_MIN_WEIGHT = 0.4  # _tailexperts cases: four of the rank's experts keep only pairs of this weight or more
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
TAIL_GRAD_SCALE = 16.0  # and their tokens' grad_out rows are 16 times larger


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
    """DeepseekV3TopkRouter's sigmoid scores of every expert of the layer, in float64."""
    return torch.sigmoid(hidden_states.double() @ router.T)


def _weights(scores):
    """The chosen experts' scores renormalized to sum to one and scaled by routed_scaling_factor."""
    return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR


def route(hidden_states, router, bias, top_k):
    """DeepseekV3TopkRouter in float64 (one group): (topk_weights, topk_ids) over every expert of the layer, in
    descending order of the biased score."""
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


def tail_experts(hidden_states, router, bias, weights, ids, allowed, local):
    """_tailexperts cases: the four of the rank's experts with the most pairs of weight TAIL_MIN_WEIGHT or more keep
    only such pairs, the fewest of them moved away until their row counts are 1, 3 and 31 past a multiple of 256 and
    one short of one (or of 128 or 64 where fewer pairs exist). A moved pair goes to the token's next expert of the layer by biased
    score outside its 8, the tail experts and dead experts, and the token's 8 weights are its experts' scores
    renormalized again and scaled, in descending order of the biased score. No random numbers are drawn. Returns
    (weights, ids, [(expert, rows)])."""
    experts = router.shape[0]
    candidate = allowed.clone()
    candidate[local:] = False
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


def aligned(hidden_states, w13, w2, ids, rows):
    """For the last LAST_ON_RANK tokens: ALIGN (times sqrt(tokens / ALIGN_FULL) below ALIGN_FULL tokens) times each
    grad_out row's norm along the sum of the unit forward outputs (a @ w2[e]^T, float32 from the bfloat16 inputs) of
    the token's on-rank pairs, so that every on-rank slot's routing-weight gradient, one dot product, is far from
    zero. No random numbers are drawn."""
    experts, inter = w13.shape[0], w13.shape[1] // 2
    tokens = hidden_states.shape[0]
    out = torch.zeros_like(rows)
    for i in range(rows.shape[0]):
        t = tokens - rows.shape[0] + i
        direction = torch.zeros(rows.shape[1], device=rows.device)
        for e in ids[t].tolist():
            if e >= experts:
                continue
            gate_up = hidden_states[t].float() @ w13[e].float().T
            y = (torch.nn.functional.silu(gate_up[:inter]) * gate_up[inter:]) @ w2[e].float().T
            direction += y / y.norm()
        out[i] = ALIGN * min(1.0, tokens / ALIGN_FULL) ** 0.5 * rows[i].norm() * direction / direction.norm()
    return out


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    peaked = case["id"].endswith("_peaked")
    onrank = case["id"].endswith("_onrank")
    tails = case["id"].endswith("_tails")
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    spike_channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common /= common.norm()
    states += COMMON_NORM * common.float()
    hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS] if collapsed else []
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    states[spikes[:, None], spike_channels] = (SPIKE_SCALE * scale.median() * spike_sign).expand(spikes.numel(), -1)
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (inter + large, UP_SCALE), (near, NEAR_GATE_SCALE),
                                              (inter + near, NEAR_UP_SCALE)], 1, generator, device)
    # _tails: the large units' w2 columns are left at the ordinary scale, so their gate gradients, which carry SiLU's
    # derivative in its deep tails, reach the input gradient at an ordinary unit's size
    w2 = _stack(experts, hidden, inter, [(large, 1.0 if tails else LARGE_DOWN_SCALE)], 2, generator, device)

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        spread = router[hot] - (router[hot] @ common).unsqueeze(1) * common
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * spread
    allowed = torch.ones(layer_experts, dtype=torch.bool, device=device)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
        allowed[dead] = False
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other ranks' experts are never chosen: every slot is on this rank
        allowed[experts:] = False
    values, ids = route(hidden_states, router, bias, top_k)
    targets = []
    if case["id"].endswith("_tailexperts"):  # draws no random numbers
        values, ids, targets = tail_experts(hidden_states, router, bias, values, ids, allowed, experts)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank
    order = last_on_rank(ids, experts)  # draws no random numbers
    hidden_states, values, ids = hidden_states[order], values[order], ids[order]
    is_spike = torch.zeros(tokens, dtype=torch.bool, device=device)
    is_spike[spikes] = True
    is_spike = is_spike[order]

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad_out *= TOKEN_SUM_SCALE  # a token-sum loss's gradient
    # after the last random draw (no other element changes): the last tokens' rows without the per-token spread, at
    # the draw's root mean square (HARD_SCALE times it for the last HARD_TAIL rows of a _hardtail case)
    tail = HARD_TAIL if "_hardtail" in case["id"] else LAST_ON_RANK
    grad_out[-tail:] *= (HARD_SCALE if "_hardtail" in case["id"] else 1.0) * GRAD_RMS / token_scale[-tail:]
    grad_out[-LAST_ON_RANK:] += aligned(hidden_states, w13, w2, ids, grad_out[-LAST_ON_RANK:])
    if targets:  # _tailexperts: the rows of tokens with a pair on a tail expert, a power of two drawing no random numbers
        on_tail = torch.zeros(tokens, dtype=torch.bool, device=device)
        for expert, _ in targets:
            on_tail |= (ids == expert).any(dim=1)
        grad_out[on_tail] *= TAIL_GRAD_SCALE
    if case["id"].endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank slot,
        # not spike tokens (loss-masked labels, whose rows are zero at the last MoE layer)
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        grad_out[tokens - run:] = 0.0
        eligible = (ids[:tokens - run] < experts).any(dim=1) & ~is_spike[:tokens - run]
        pool = eligible.nonzero().squeeze(1)
        pick = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[pick[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
