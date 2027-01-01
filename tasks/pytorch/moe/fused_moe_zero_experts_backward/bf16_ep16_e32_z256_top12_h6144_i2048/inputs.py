"""Hidden states, expert weights, local routing and output gradient of one rank of 16-way expert parallelism of
LongCat-Flash's MoE layer: 32 of the 512 routed experts and the 256 zero-computation (identity) experts. The rank's
routed experts are the layer's experts 0 to 31.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range, except for two groups of
intermediate units of each expert. 10 random units have gate rows 32 times larger, so their pre-activations reach
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU and its derivative are exercised deep in both tails; their
up rows are 32 times smaller, and so are their columns of w2 outside the _tails cases (below), so that neither their
activations nor their up rows' gradients dominate grad_w2 and grad_w13. 20 other random units have gate rows 5 times
larger, so their pre-activations spread over SiLU's near tails, its moderate negative tail and its approach to the
identity at |gate| 4 to 7; their up rows are 5 times smaller. The weights are drawn a few experts at a time, so no
float32 copy of a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 22 along a random unit vector m (about 7% of
a token's power), as hidden states share a mean direction. One token in 256 (at least one) is a spike token: its
values in 4 random channels, the same for every spike token, are 16 times the median channel scale, with a fixed sign
per channel, so that the large values are token-sparse and no channel dominates a column of grad_w13.

The routing is LongcatFlashTopkRouter's, in float64, on the generated hidden states, over all 768 experts of the layer
(512 routed, 256 zero-computation): the softmax of the logits hidden_states @ router.T; the correction bias added to
the scores for the choice only; the 12 best biased scores; their unbiased scores multiplied by routed_scaling_factor 6
(no renormalization). Each router row is normal with standard deviation 2/sqrt(6144) orthogonal to m, scaled by
exp(0.05 z) per expert, plus a component along m that shifts the expert's logit by a constant normal offset with
standard deviation 0.2 (0.2 lower for the zero-computation experts), so the logits have a standard deviation of about 2
within a token and the experts' loads differ. The zero-computation experts' rows also share a component 1.5 d along
a unit vector d orthogonal to m, so a token's projection on d moves all its zero-computation logits together: a token
chooses about 4 of them on average, from none to all 12. The correction bias is normal with standard deviation 0.001.

The rank's local routing keeps every token's 12 slots and weights: a slot whose routed expert is on the rank keeps its
id (0 to 31), a zero-computation expert z (0 to 255) gets id 32 + z, and a slot whose routed expert is on another rank
gets id 288 (num_experts + num_zero_experts), the off-rank id, which is no pair of the rank. A token's slots are
listed in a random order of its own (the router's top-k promises no order), the argsort of 12 float64 uniform keys,
each weight staying with its id.

Some tokens are routed with a changed correction bias (2 lower for the experts left out, so a softmax score below 1
never reaches them), drawing no random numbers: of the last 32 tokens (all of them below 32 tokens), counted back
from the last one (j = 0, 1, 2, ...), j = 0 mod 4 with the other ranks' routed experts left out (every routed slot on
the rank), j = 1 mod 4 as drawn, j = 2 mod 4 with every routed expert left out (12 zero-computation slots), j = 3 mod 4
with the zero-computation experts and the other ranks' routed experts left out (12 routed slots on the rank); and of
the earlier tokens, every token t with t = 21 mod 64 with every routed expert left out and every token with t = 45
mod 64 with the zero-computation experts left out (12 routed slots, on or off the rank as drawn). So every case has
tokens whose 12 slots are zero-computation experts, tokens with none, and tokens with and without off-rank slots in
its last tile, and the last tokens' rows carry a visible share of every gradient.

Cases whose id ends in "_onrank" route every token with the other ranks' routed experts left out, as the j = 0
mod 4 tokens above, and raise the rank's routed experts' logits by ln(EP_SIZE) (a component along m; their scores
times EP_SIZE), so that they, not the zero-computation experts, take most of the slots the other ranks' experts
leave: every routed slot is on the rank (about 7 of a token's 12), except those of the tokens t = 45 mod 64, which
keep their routed slots as drawn, without zero-computation slots.

Cases whose id ends in "_dense" route every token with the zero-computation experts and the other ranks' routed
experts left out (12 routed slots on the rank, as the j = 3 mod 4 tokens above), except the last 32 tokens' j = 0 and
j = 2 mod 4 ones, which keep their routings; the tokens t = 21 and 45 mod 64 are routed like the others. The rank then
holds from 12 (T - 16) to 12 (T - 8) routed pairs for T tokens.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: every hidden
state also carries a shared component 20 u along a random unit vector u, and 4 random experts of the rank have router
row 0.25 u and a correction bias raised by 1, so their logits are about 5 for every token and all 4 are in nearly
every token's top 12. Their expert weights are drawn like every other expert's.

Cases whose id ends in "_sparse" have 7 dead experts on the rank that the router never selects: the rank's first 2,
its last 2 and a random run of 3 consecutive ones in between.

Cases whose id ends in "_tails" leave the large units' columns of w2 at the ordinary scale (their up rows stay 32 times
smaller): the gradient reaching such a unit is then an ordinary unit's, so its gate gradient, which carries SiLU's
derivative deep in its tails, reaches grad_hidden_states through the 32 times larger gate row at about an ordinary
unit's size.

Every case gives up to four of the rank's experts row counts just past a multiple of a GEMM tile (see tail_experts,
which draws no random numbers): the four with the most pairs of weight TAIL_MIN_WEIGHT or more outside the last 32
tokens keep only such pairs, the fewest of them moved to each token's best other expert, until their counts are 1, 3,
31 and 255 modulo 256 (or modulo 128 or 64 where fewer pairs exist; the last 32 tokens' pairs, of any weight, stay
and count). An expert with too few pairs even for a 64-row tile is left as drawn: on the scored draws all four form
in every case from 8192 tokens up but the 8215-token one (three), two to four from 4093 to 6144 tokens, and at most
two below, but for the 297-token _collapsed and 2053-token _onrank cases (four). In cases whose id ends in
"_tailexperts" the grad_out rows of the tokens with a pair on one of them are then 16 times larger, so that each of
their rows carries a visible share of every gradient.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss. In each draw, with probability one half (the generator's last draw before the _masked rows), it is 2^12
times larger (2^-8), a token-sum loss's. In cases whose id contains "_hardtail" the last 256 tokens' rows are then 16
times larger (a power of two, drawing no random numbers): a reduction over the tokens that drops a partial last block
of any size loses that block's 16 times larger share there.

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last floor(tokens / 32) tokens (at least 16), a trailing run, and
floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a routed slot on the rank that are not
spike tokens, after every other value of the draw, so a kernel that scales each token's row of grad_out by its own
largest magnitude divides 0 by 0 there.
"""
import math

import torch

EP_SIZE = 16
LAYER_EXPERTS = 512  # n_routed_experts; the rank holds experts 0 .. num_experts - 1
INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.25
COMMON_NORM = 22.0
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
LARGE_UNITS = 10
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 20
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
WEIGHT_CHUNK = 4
ROUTER_SCALE = 2.0
EXPERT_SPREAD = 0.05
OFFSET_STD = 0.2
ZERO_OFFSET = -0.2
ZERO_DIRECTION = 1.5
BIAS_STD = 0.001
ROUTED_SCALING_FACTOR = 6.0
ONRANK_OFFSET = math.log(EP_SIZE)  # _onrank cases: the rank's routed experts' logits are this much higher
LEAVE_OUT = 2.0  # correction-bias change that leaves an expert out: scores lie in [0, 1]
HOT_EXPERTS = 4
SHARED_NORM = 20.0
HOT_ROW_NORM = 0.25
HOT_BIAS = 1.0
DEAD_EDGE = 2
DEAD_RUN = 3
ROUTER_CHUNK = 8192
LAST_TOKENS = 32  # the last 32 tokens cycle through four routings
ALL_ZERO_EVERY, ALL_ZERO_AT = 64, 21  # earlier tokens with 12 zero-computation slots
NO_ZERO_EVERY, NO_ZERO_AT = 64, 45  # earlier tokens without one
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank routed slot, not spike tokens
MASKED_MIN = 8
TAIL_MIN_WEIGHT = 0.1  # up to four tail experts keep only pairs of this weight or more, and the last 32 tokens'
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
TAIL_GRAD_SCALE = 16.0  # _tailexperts cases: the tail experts' tokens' grad_out rows are 16 times larger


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
    """LongcatFlashTopkRouter's softmax scores of every expert of the layer, in float64."""
    logits = hidden_states.double() @ router.T
    exp = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    return exp / exp.sum(dim=-1, keepdim=True)


def route(hidden_states, router, bias, top_k):
    """LongcatFlashTopkRouter in float64 over every expert of the layer: (topk_weights, topk_ids), ids ascending,
    the weights the unbiased scores times routed_scaling_factor. `bias` is [experts] or [tokens, experts]."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        row_bias = bias if bias.dim() == 1 else bias[start:start + ROUTER_CHUNK]
        # Ids ascending: an unsorted top-k over these columns returns them in run-to-run different orders
        chosen = torch.topk(scores + row_bias, k=top_k, dim=-1, sorted=False)[1].sort(dim=-1).values
        weights.append(scores.gather(1, chosen) * ROUTED_SCALING_FACTOR)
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


def tail_experts(hidden_states, router, bias, weights, ids, local, frozen):
    """Up to four tail experts: the four of the rank's experts with the most pairs of weight TAIL_MIN_WEIGHT or
    more outside the `frozen` tokens take the residues of TAIL_RESIDUES in that order, and each keeps only such pairs,
    the fewest of them moved away, until its row count is 1, 3, 31 or 255 modulo 256 (or modulo 128 or 64 where fewer
    pairs exist, with at least one whole tile; see _tail_count). An expert with too few pairs even for a 64-row tile
    (_tail_count returns None), or with more pairs of the `frozen` tokens than its row count, is left as drawn, so
    fewer than four or none may form. A moved pair goes to the expert with the best biased score outside the token's
    12 and the tail experts, with that expert's own score times 6 as its weight. The pairs of the `frozen` tokens, of
    any weight, stay where they are and count towards the row counts. No random numbers are drawn. `ids` are the
    layer's ids, ascending per token. Returns (weights, ids, [(expert, rows)]) for the experts that formed."""
    experts = router.shape[0]
    movable = ~frozen.unsqueeze(1)
    eligible = (weights >= TAIL_MIN_WEIGHT) & (ids < local) & movable
    counts = torch.zeros(experts, dtype=torch.long, device=ids.device).index_add_(
        0, ids[eligible], torch.ones_like(ids[eligible]))
    fixed_pairs = ids[(ids < local) & ~movable]
    fixed = torch.zeros(experts, dtype=torch.long, device=ids.device).index_add_(
        0, fixed_pairs, torch.ones_like(fixed_pairs))
    order = torch.sort(-counts[:local], stable=True).indices[:len(TAIL_RESIDUES)]
    targets = []
    for expert, residue in zip(order.tolist(), TAIL_RESIDUES):
        total = _tail_count(int(counts[expert] + fixed[expert]), residue)
        if total is not None and total >= int(fixed[expert]):
            targets.append((expert, total))
    if not targets:
        return weights, ids, targets
    is_target = torch.zeros(experts, dtype=torch.bool, device=ids.device)
    is_target[[expert for expert, _ in targets]] = True
    move = torch.zeros_like(ids, dtype=torch.bool)
    for expert, total in targets:
        token, slot = torch.nonzero((ids == expert) & movable, as_tuple=True)
        weight = weights[token, slot]
        rank = torch.sort(-weight.double() * (weight >= TAIL_MIN_WEIGHT), stable=True).indices
        moved = rank[total - int(fixed[expert]):]
        move[token[moved], slot[moved]] = True
    rows = torch.nonzero(move.any(dim=1)).squeeze(1)
    scores = _scores(hidden_states[rows], router)
    choice = scores + (bias if bias.dim() == 1 else bias[rows])
    blocked = is_target.unsqueeze(0).expand(rows.numel(), -1).clone()
    blocked.scatter_(1, ids[rows], True)
    # the best unblocked experts, ties broken by the smaller id
    order = torch.sort(torch.where(blocked, float("-inf"), choice), dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1  # the j-th moved slot of a row takes its j-th candidate
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    new_ids = new_ids.sort(dim=1).values
    ids, weights = ids.clone(), weights.clone()
    ids[rows] = new_ids
    weights[rows] = scores.gather(1, new_ids) * ROUTED_SCALING_FACTOR
    return weights, ids, targets


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, zero_experts, hidden, inter, top_k = (
        axes[name] for name in ("num_tokens", "num_experts", "num_zero_experts", "hidden_size", "intermediate_size",
                                "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    onrank = case["id"].endswith("_onrank")
    dense = case["id"].endswith("_dense")
    tails = case["id"].endswith("_tails")
    total = LAYER_EXPERTS + zero_experts
    off_rank_id = experts + zero_experts

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    spike_channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common /= common.norm()
    states += COMMON_NORM * common.float()
    if collapsed:
        shared = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        states += SHARED_NORM * shared.float()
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

    router = torch.randn(total, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(ROUTER_SCALE * hidden ** -0.5)
    router.mul_(torch.randn(total, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    offset = torch.randn(total, generator=generator, device=device, dtype=torch.float64).mul_(OFFSET_STD)
    offset[LAYER_EXPERTS:] += ZERO_OFFSET
    router += (offset / COMMON_NORM).unsqueeze(1) * common
    direction = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    direction -= (direction @ common) * common
    direction /= direction.norm()
    router[LAYER_EXPERTS:] += ZERO_DIRECTION * direction
    if onrank:  # the rank's routed experts compete with the zero-computation experts as all routed experts do
        router[:experts] += (ONRANK_OFFSET / COMMON_NORM) * common
    bias = torch.randn(total, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = HOT_ROW_NORM * shared
        bias[hot] += HOT_BIAS
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = float("-inf")

    # The routings by correction bias: other ranks' routed experts left out, every routed expert left out, the
    # zero-computation experts left out, and both of the last
    on_rank_only = bias.clone()
    on_rank_only[experts:LAYER_EXPERTS] -= LEAVE_OUT
    zero_only = bias.clone()
    zero_only[:LAYER_EXPERTS] -= LEAVE_OUT
    no_zero = bias.clone()
    no_zero[LAYER_EXPERTS:] -= LEAVE_OUT
    no_zero_on_rank = on_rank_only.clone()
    no_zero_on_rank[LAYER_EXPERTS:] -= LEAVE_OUT
    kind = torch.zeros(tokens, dtype=torch.long, device=device)  # 0: the case's router, 1 to 4: the changed ones
    position = torch.arange(tokens, device=device)
    if not dense:
        kind[position % ALL_ZERO_EVERY == ALL_ZERO_AT] = 2
        kind[position % NO_ZERO_EVERY == NO_ZERO_AT] = 3
    back = tokens - 1 - position
    last = back < LAST_TOKENS
    kind[last] = torch.tensor([1, 0, 2, 4], device=device)[back[last] % 4]
    first = no_zero_on_rank if dense else on_rank_only if onrank else bias
    table = torch.stack([first, on_rank_only, zero_only, no_zero, no_zero_on_rank])
    values, ids = route(hidden_states, router, table[kind], top_k)
    # up to four tail experts in every case, drawing no random numbers
    values, ids, tail_list = tail_experts(hidden_states, router, table[kind], values, ids, experts, last)
    del router, table
    # The rank's local routing: zero-computation experts after the rank's routed experts, other ranks' experts off-rank
    ids = torch.where(ids < experts, ids, torch.where(ids >= LAYER_EXPERTS, ids - LAYER_EXPERTS + experts, off_rank_id))
    # A random slot order per token (the router's top-k promises none), each weight staying with its id
    keys = torch.rand(tokens, top_k, generator=generator, device=device, dtype=torch.float64)
    order = keys.argsort(dim=1, stable=True)
    values, ids = values.gather(1, order), ids.gather(1, order)

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad_out *= TOKEN_SUM_SCALE  # a token-sum loss's gradient
    if "_hardtail" in case["id"]:
        grad_out[-HARD_TAIL:] *= HARD_SCALE  # a power of two, drawing no random numbers
    if case["id"].endswith("_tailexperts") and tail_list:  # the tail experts' tokens' rows, drawing no random numbers
        on_tail = torch.zeros(tokens, dtype=torch.bool, device=device)
        for expert, _ in tail_list:
            on_tail |= (ids == expert).any(dim=1)
        grad_out[on_tail] *= TAIL_GRAD_SCALE
    if case["id"].endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank routed
        # slot, not spike tokens (loss-masked labels, whose rows are zero at the last MoE layer)
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        grad_out[tokens - run:] = 0.0
        eligible = (ids[:tokens - run] < experts).any(dim=1)
        eligible[spikes[spikes < tokens - run]] = False
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
