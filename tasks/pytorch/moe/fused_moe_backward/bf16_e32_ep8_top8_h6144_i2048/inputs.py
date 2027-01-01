"""Hidden states, expert weights, local routing and output gradient of one rank of 8-way expert parallelism of GLM-5.2's
MoE layer: 32 of the 256 routed experts (the rank's experts are the layer's experts 0 to 31).

w13 is normal with standard deviation 1/sqrt(6144) and w2 with 1/sqrt(2048), except for two groups of intermediate units
of each expert. 8 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU and its derivative are exercised deep in both tails; their
up rows are 32 times smaller, and so are their columns of w2 outside the _tails cases (below), so that neither their
activations nor their up rows' gradients dominate grad_w2 and grad_w13. 16 other random units (1/128) have gate rows 5
times larger, so their pre-activations spread over SiLU's near tails, its moderate negative tail and its approach to the
identity at |gate| 4 to 7; their up rows are 5 times smaller. The weights are drawn a few experts at a time, so no
float32 copy of a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 24 along a random unit vector m, as hidden
states share a mean direction (the sigmoid router reads it: below). One token in 256 (at least one) is a spike token:
its values in 4 random channels, the same for every spike token, are 16 times the median channel scale, with a fixed
sign per channel, so that the large values are token-sparse and no channel dominates a column of grad_w13.

The routing is GlmMoeDsaTopkRouter's, in float64, on the generated hidden states, over all 256 experts of the layer:
sigmoid of the experts' logits hidden_states @ router.T; the correction bias added for the choice only; with n_group =
topk_group = 1 the group step keeps every expert, so the choice is the top 8 biased scores; their unbiased scores
renormalized to sum to one (norm_topk_prob) and multiplied by routed_scaling_factor 2.5. Each router row is normal with
standard deviation 2/sqrt(6144) orthogonal to m, scaled by exp(0.1 z) per expert, plus -(4/24) m, so the logits have a
mean of about -4 and a standard deviation of about 2. The correction bias is normal with standard deviation 0.01. The
rank's local routing keeps every token's 8 slots and weights: a slot whose expert is on the rank (ids 0 to 31) keeps
its id, and a slot whose expert is on another rank gets id 32 (num_experts), the off-rank id that Transformers'
expert-parallel routing gives it. A token has 1 of its 8 experts on the rank on average.

The last 4 tokens of every draw have all 8 slots on the rank: they are routed with the other ranks' experts' (and the
tail experts', below) correction bias at -1, which keeps those experts out of their top 8. Their grad_out rows (below)
take no per-token spread and are never confidently predicted tokens: their root mean square is 2^-20 times about
sqrt(tokens) / 32 rounded down to a power of two, at least 1 (times the token-sum factor below), so that leaving out
the last 1 to 3 tokens' contributions to any one gradient changes it by much more than rounding does at every size.
Nothing here draws a random number.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: every hidden
state also carries a shared component 20 u along a random unit vector u, and 4 random experts of the rank have router
row 0.25 u, so their logits are about 5 and each of the 4 is in every token's top 8. Their expert weights are drawn like
every other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -11.5 and standard deviation about
5 (router rows 5/sqrt(6144) orthogonal to m, plus -(11.5/24) m), so the smallest weights reach a few hundredths and
below.

Cases whose id ends in "_sparse" have 12 dead experts on the rank that the router never selects: the rank's first 4, its
last 4 and a random run of 4 consecutive ones in between. Their correction bias is -1, which keeps them out of every
token's top 8.

Cases whose id ends in "_onrank" have every token's 8 slots on the rank, as when the tokens of a micro-batch all prefer
one rank's experts: the other ranks' 224 experts have a correction bias of -1.

Cases whose id ends in "_tails" leave the large units' columns of w2 at the ordinary scale (their up rows stay 32 times
smaller): the gradient reaching such a unit is then an ordinary unit's, so its gate gradient, which carries SiLU's
derivative deep in its tails, reaches grad_hidden_states through the 32 times larger gate row at about an ordinary
unit's size.

Cases whose id ends in "_tailexperts" give four of the rank's experts row counts just past a multiple of a GEMM tile
(see tail_experts, which draws no random numbers): the four with the most pairs of weight 0.25 or more (a tenth of a
token's 2.5) keep only the largest of such pairs, the others moved to each token's expert with the next largest biased
score, so that their counts are 257, 259, 287 and 511 (one whole 256-row tile and 1, 3, 31 or 255 rows; with 128 or 64
for 256 where fewer pairs exist). The grad_out rows of the tokens with a pair on one of them take no per-token spread
and are never confidently predicted tokens; they and the last 4 tokens' rows are then 16 times larger, so that each of
the tail experts' rows carries a visible share of every gradient.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by exp(0.5
z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches an MoE
layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in the loss.
One token in 8 (at least one) is a confidently predicted token, whose row is a further 2^-20 times smaller. In each
draw, with probability one half (a draw of the seeded generator), the whole gradient is 2^12 times larger (2^-8), a
token-sum loss's.

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last floor(tokens / 32) tokens (at least 16), a trailing run, and
floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank that are not spike
tokens. They are drawn last, after every other value of the draw (a random permutation of those tokens), so a
kernel that scales each token's row of grad_out by its own largest magnitude divides 0 by 0 there.
"""
import torch

EP_SIZE = 8
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 24.0
LARGE_UNITS = 8
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 16
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
WEIGHT_CHUNK = 8
LOGIT_MEAN = -4.0
ROUTER_SCALE = 2.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 2.5
HOT_EXPERTS = 4
SHARED_NORM = 20.0
HOT_ROW_NORM = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 4
DEAD_BIAS = -1.0
PEAKED_LOGIT_MEAN = -11.5
PEAKED_ROUTER_SCALE = 5.0
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
QUIET_EVERY = 8
QUIET_SCALE = 2.0 ** -20
TOKEN_SUM_SCALE = 2.0 ** 12
LAST_TOKENS = 4  # every draw: the last tokens have every slot on the rank and fixed-size grad_out rows
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot, not spike tokens
MASKED_MIN = 8
TAIL_MIN_WEIGHT = 0.25  # _tailexperts cases: four experts keep only pairs of this weight (a tenth of 2.5)
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
TAIL_GRAD_SCALE = 16.0  # and their tokens' grad_out rows are 16 times larger


def _stack(experts, rows, cols, groups, unit_dim, generator, device):
    """[experts, rows, cols] bfloat16, normal with std cols^-1/2; each group's units' rows (dim 1) or columns (dim 2)
    scaled by the group's factor."""
    out = torch.empty(experts, rows, cols, device=device, dtype=torch.bfloat16)
    for start in range(0, experts, WEIGHT_CHUNK):
        stop = min(start + WEIGHT_CHUNK, experts)
        chunk = torch.randn(stop - start, rows, cols, generator=generator, device=device, dtype=torch.float32)
        shape = (stop - start, rows, 1) if unit_dim == 1 else (stop - start, 1, cols)
        scale = torch.full(shape, cols ** -0.5, device=device)
        for units, unit_scale in groups:
            scale.scatter_(unit_dim, units[start:stop].unsqueeze(3 - unit_dim), unit_scale * cols ** -0.5)
        out[start:stop] = chunk.mul_(scale)
        del chunk
    return out


def _scores(hidden_states, router):
    """GlmMoeDsaTopkRouter's sigmoid scores of every expert of the layer, in float64."""
    return torch.sigmoid(hidden_states.double() @ router.T)


def _weights(scores, ids):
    """The chosen experts' scores renormalized to sum to one, times routed_scaling_factor; slots sorted by weight,
    largest first (ties by the earlier slot)."""
    value = scores.gather(1, ids)
    value = value / (value.sum(dim=1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
    value, position = torch.sort(value, dim=1, descending=True, stable=True)
    return value, ids.gather(1, position)


def route(hidden_states, router, bias, top_k):
    """GlmMoeDsaTopkRouter in float64 (one group): (topk_weights, topk_ids) over every expert of the layer, largest
    weight first."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        chosen = torch.topk(scores + bias, top_k, dim=-1, sorted=True)[1]
        value, chosen = _weights(scores, chosen)
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def _tail_count(available, residue):
    """The row count one whole tile and `residue` rows long (two tiles less one row for -1), for the largest tile of
    TAIL_TILES that `available` pairs allow; few rows, so that each of them carries a visible share of every
    gradient."""
    for tile in TAIL_TILES:
        rest = residue % tile
        least = tile + rest if residue > 0 else 2 * tile - 1
        if available >= least:
            return least
    return None


def tail_experts(hidden_states, router, bias, weights, ids, local, allowed):
    """_tailexperts cases: the four of the rank's experts with the most pairs of weight TAIL_MIN_WEIGHT or more (among
    tokens other than the last LAST_TOKENS) keep only the largest such pairs, the others moved away, so that their row
    counts are 257, 259, 287 and 511 (or 129, 131, 159, 255 or 65, 67, 95, 127 where fewer pairs exist). A moved
    pair goes to the token's expert of the layer with the next largest biased score outside its 8, the tail experts
    and dead experts, and the token's 8 weights are its experts' scores renormalized again, largest first. The last
    LAST_TOKENS tokens' pairs on a tail expert are moved too (their routing is replaced afterwards). No random numbers
    are drawn. Returns (weights, ids, [(expert, rows)])."""
    experts = router.shape[0]
    tokens = ids.shape[0]
    early = torch.arange(tokens, device=ids.device).unsqueeze(1) < tokens - LAST_TOKENS
    eligible = (weights >= TAIL_MIN_WEIGHT) & (ids < local) & early & allowed[ids]
    counts = torch.zeros(experts, dtype=torch.long, device=ids.device).index_add_(
        0, ids[eligible], torch.ones_like(ids[eligible]))
    order = torch.sort(-counts[:local], stable=True).indices[:len(TAIL_RESIDUES)]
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
        good = (weight >= TAIL_MIN_WEIGHT) & (token < tokens - LAST_TOKENS)
        # keep the `keep` largest eligible weights (ties by the earlier token), move the rest
        rank = torch.sort(-weight.double() * good, stable=True).indices
        moved = rank[keep:]
        move[token[moved], slot[moved]] = True
    rows = torch.nonzero(move.any(dim=1)).squeeze(1)
    scores = _scores(hidden_states[rows], router)
    blocked = (~allowed | is_target).unsqueeze(0).expand(rows.numel(), -1).clone()
    blocked.scatter_(1, ids[rows], True)
    candidates = torch.where(blocked, -2.0, scores + bias)
    order = torch.sort(candidates, dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1  # the j-th moved slot of a row takes its j-th candidate
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    value, new_ids = _weights(scores, new_ids)
    ids, weights = ids.clone(), weights.clone()
    ids[rows] = new_ids
    weights[rows] = value
    return weights, ids, targets


def last_token_scale(tokens):
    """The last tokens' grad_out row scale relative to GRAD_RMS: about sqrt(tokens) / 32 rounded down to a power of two
    (so their roundings are those of an ordinary row), at least 1: 1 below 4096 tokens, 2 below 16384, 4 below 65536
    and 8 at 65536."""
    return float(2 ** max(0, (tokens.bit_length() - 1) // 2 - 5))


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
    # _tails: the large units' w2 columns are left at the ordinary scale, so their gate gradients reach the input
    # gradient at an ordinary unit's size
    w2 = _stack(experts, hidden, inter, [(large, 1.0 if tails else LARGE_DOWN_SCALE)], 2, generator, device)

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = HOT_ROW_NORM * shared
    allowed = torch.ones(layer_experts, dtype=torch.bool, device=device)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
        allowed[dead] = False
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other ranks' experts are never chosen: every slot is on this rank
    values, ids = route(hidden_states, router, bias, top_k)
    tail_list = []
    if case["id"].endswith("_tailexperts"):  # draws no random numbers
        values, ids, tail_list = tail_experts(hidden_states, router, bias, values, ids, experts, allowed)
    # the last tokens: every slot on the rank (other ranks' experts and the tail experts biased away)
    last_bias = bias.clone()
    last_bias[experts:] = DEAD_BIAS
    last_bias[[expert for expert, _ in tail_list]] = DEAD_BIAS
    values[-LAST_TOKENS:], ids[-LAST_TOKENS:] = route(hidden_states[-LAST_TOKENS:], router, last_bias, top_k)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    quiet = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // QUIET_EVERY)]
    token_scale[quiet] *= QUIET_SCALE  # confidently predicted tokens
    token_scale[-LAST_TOKENS:] = GRAD_RMS * last_token_scale(tokens)  # no spread, never quiet
    on_tail = torch.zeros(tokens, dtype=torch.bool, device=device)
    for expert, _ in tail_list:  # _tailexperts: tokens with a pair on a tail expert, no spread, never quiet
        on_tail |= (ids == expert).any(dim=1)
    token_scale[on_tail] = GRAD_RMS
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.randint(0, 2, (1,), generator=generator, device=device)):
        grad_out *= TOKEN_SUM_SCALE  # a token-sum loss's gradient
    if tail_list:  # _tailexperts: the rows of tokens with a pair on a tail expert, and of the last tokens, 16 times
        # larger (a power of two, drawing no random numbers)
        on_tail[-LAST_TOKENS:] = True
        grad_out[on_tail] *= TAIL_GRAD_SCALE
    if case["id"].endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank slot,
        # not spike tokens (loss-masked labels, whose rows are zero at the last MoE layer)
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        grad_out[tokens - run:] = 0.0
        eligible = (ids[:tokens - run] < experts).any(dim=1)
        eligible[spikes[spikes < tokens - run]] = False
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
