"""Hidden states, expert weights, local routing and output gradient of one rank of 8-way expert parallelism of
DeepSeek-V4-Flash's MoE layer: 32 of the 256 routed experts (the rank's experts are the layer's experts 0 to 31).

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 16 along a random unit vector m (6% of its
power), as hidden states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4
random channels, the same for every spike token, are 16 times the median channel scale, with a fixed sign per
channel, so that the large values are token-sparse and no channel dominates a column of grad_w13. One token in 1024
(at least one) is a massive-activation token: one random channel, a quarter of the median scale in the other tokens,
holds +-sqrt(4096) = +-64 in it.

w13 and w2 are normal with standard deviation 0.02 (initializer_range), so a unit's gate and up pre-activations have a
standard deviation of about 1.3, except for these units of each expert, which reach the SwiGLU clamp (swiglu_limit
10: the gate clamped from above, up from both sides) and SiLU's tails:
- 32 "near" units whose gate rows are 6 times larger and up rows half the ordinary size (gates of standard deviation
  about 8: about a tenth pass 10, and SiLU's moderate negative tail and its approach to the identity at |gate| 4 to 7
  are covered);
- 8 "large gate" units whose gate rows are 32 times larger (standard deviation about 42) and up rows 32 times
  smaller: their gates pass 10 or fall deep into SiLU's negative tail (below -88.7, where exp(-gate) overflows
  float32), while their activations stay small;
- 8 "large up" units whose up rows are 32 times larger and gate rows three quarters of the ordinary size: their up
  values lie outside [-10, 10] four times in five;
- 4 "off" units whose gate row is -2.5 m plus the random row, so that every token's gate there lies far below -10
  (about -40 on average, deep in SiLU's negative tail), whose up rows are 32 times larger and whose w2 columns are 256
  times larger: their activations and gradients are many orders of magnitude below an ordinary unit's, but a gate
  clamped from below at -10 would give them silu(-10) = -4.54e-4 times their up value, which reaches
  grad_topk_weights and grad_hidden_states;
- one "super weight" unit whose gate and up rows hold +-4 in the massive-activation channel, so a massive token's
  pre-activations there reach about +-256, far past the clamp, and its gradients there are zero.
w2 is otherwise ordinary, so the gradient reaching every clamped unit is an ordinary unit's and the gradients the
clamps mask keep a measurable share of grad_w13's energy. The weights are drawn a few experts at a time, so no float32
copy of a whole stack exists.

The clamps make the gradient jump where a gate or up pre-activation crosses a limit, and an implementation decides each
clamp on its own rounding of the pre-activation. So that every correct implementation decides every clamp the same
way, a token any of whose on-rank pairs has a gate within CLAMP_MARGIN (1/16, one bfloat16 step between 8 and 16) of
10, or an up value within it of -10 or 10, in float64 from the bfloat16 inputs, is redrawn (its normal part; a spike or
massive token keeps its spikes or its massive value) and routed again, until no token has one. Every unit is checked.

The routing is DeepseekV4TopKRouter's, in float64, on the generated hidden states, over all 256 experts of the layer:
scores sqrt(softplus(logits)) of the experts' logits hidden_states @ router.T; the correction bias added for the choice
only; the top 6 biased scores; their unbiased scores renormalized to sum to one and multiplied by routed_scaling_factor
1.5, listed largest weight first. Each router row is normal with standard deviation 4/sqrt(4096) orthogonal to m,
scaled by exp(0.1 z) per expert, plus -(10/16) m, so the logits have a mean of about -10 and a standard deviation of
about 4; the correction bias is normal with standard deviation 0.01. The rank's local routing keeps every token's 6
slots and weights: a slot whose expert is on the rank (ids 0 to 31) keeps its id, and a slot whose expert is on another
rank gets id 32 (num_experts), the off-rank id that Transformers' expert-parallel routing gives it. A token's on-rank
ids are distinct; its off-rank slots all carry 32. A token has nominally 0.75 of its 6 experts on the rank.

In every case but the _onrank ones the last 32 tokens (all of them below 32 tokens) hold at least one on-rank and at
least one off-rank slot: where the router gave such a token no on-rank slot, its sixth choice is replaced by the
rank's expert with the best biased score, and where it gave six, by the best expert of another rank (no random
numbers are drawn). The last token rows of every gradient then carry a visible share of it, and the trailing tokens
hold off-rank slots.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random
experts of the rank have router row (10/16) m, which reads the hidden states' common component, so their logits are
about 10 for every token and each of the 4 is in the top 6 of nearly every token. Their expert weights are drawn like
every other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -18 and standard deviation about
7 (router rows 7/sqrt(4096) orthogonal to m, plus -(18/16) m): a token's top weight is often ten times its 6th and
the smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their correction bias is -10.

Cases whose id ends in "_onrank" (or contains "_onrank_") have every token's 6 slots on the rank, as when the tokens of
a micro-batch all prefer one rank's experts: the other ranks' 224 experts have a correction bias of -10, which puts
their biased scores below every expert's of this rank.

Cases whose id ends in "_tailexperts" give up to four of the rank's experts row counts just past a multiple of a GEMM
tile (no random numbers are drawn): the four with the most pairs of weight 0.25 or more outside the last 32 tokens keep
only such pairs, the fewest of them moved to the token's best expert of another rank outside its 6 (so no new pair of
this rank arises and the clamp margin holds), until their counts are 1, 3, 31 and -1 modulo 256 (or modulo 128 or 64
where fewer pairs exist; the last 32 tokens' pairs, of any weight, stay and count), and one with too few pairs even for
a 64-row tile is skipped; the token's 6 weights are its experts' scores renormalized again (times 1.5), largest first.
The grad_out rows of the tokens with a pair on a tail expert are then 16 times larger.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss; a massive-activation token's row is 2^-6 smaller. With probability 1/2 per draw (the generator's last draw
but the _masked rows) grad_out is 2^12 times larger (an RMS of 2^-8), a token-sum loss's. In cases whose id contains
"_hardtail" the last 256 tokens' rows are then 16 times larger (a power of two, drawing no random numbers).

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: those of the last floor(tokens / 32) tokens (at least 16), a trailing run, and
of floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank. Massive-activation
tokens keep their rows. The rows are drawn last, after every other value of the draw.
"""
import torch

EP_SIZE = 8
INIT_STD = 0.02  # initializer_range
SWIGLU_LIMIT = 10.0  # swiglu_limit
CLAMP_MARGIN = 1.0 / 16.0
MAX_REDRAWS = 64
CHECK_ROWS = 32768
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
SUPER_WEIGHT = 4.0
NEAR_UNITS = 32
NEAR_SCALE = 6.0
LARGE_GATE_UNITS = 8
LARGE_UP_UNITS = 8
LARGE_SCALE = 32.0
NEAR_UP_SCALE = 0.5
LARGE_UP_GATE_SCALE = 0.75
OFF_UNITS = 4
OFF_GATE = -2.5  # the off units' gate row: OFF_GATE m plus the random row, a gate of about -40 on every token
OFF_UP_SCALE = 32.0
OFF_DOWN_SCALE = 256.0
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
DEAD_BIAS = -10.0
PEAKED_LOGIT_MEAN = -18.0
PEAKED_ROUTER_SCALE = 7.0
LAST_MIXED = 32  # the last 32 tokens hold at least one on-rank and one off-rank slot (outside _onrank cases)
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
MASSIVE_GRAD_SCALE = 2.0 ** -6
TOKEN_SUM_SCALE = 2.0 ** 12
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens, drawn among those with an on-rank slot
MASKED_MIN = 8
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
# _tailexperts cases: up to four of the rank's experts keep only pairs of this weight or more (and the last 32 tokens')
TAIL_MIN_WEIGHT = 0.25
TAIL_RESIDUES = (1, 3, 31, -1)  # rows past a multiple of the tile; -1: one row short of a whole tile
TAIL_TILES = (256, 128, 64)
TAIL_GRAD_SCALE = 16.0  # and their tokens' grad_out rows are 16 times larger


def _stack(experts, rows, cols, row_scale, generator, device):
    """[experts, rows, cols] bfloat16, normal with std INIT_STD times row_scale[e, row]."""
    out = torch.empty(experts, rows, cols, device=device, dtype=torch.bfloat16)
    for start in range(0, experts, WEIGHT_CHUNK):
        stop = min(start + WEIGHT_CHUNK, experts)
        chunk = torch.randn(stop - start, rows, cols, generator=generator, device=device, dtype=torch.float32)
        out[start:stop] = chunk.mul_(row_scale[start:stop].unsqueeze(2) * INIT_STD)
        del chunk
    return out


def _scores(hidden_states, router):
    """DeepseekV4TopKRouter's sqrt(softplus) scores of every expert of the layer, in float64."""
    return torch.nn.functional.softplus(hidden_states.double() @ router.T).sqrt()


def _weights(scores, ids):
    """The chosen experts' scores renormalized and scaled, largest first (ties by the smaller id)."""
    order = torch.sort(ids, dim=1).indices
    ids = ids.gather(1, order)
    value = scores.gather(1, ids)
    value, position = torch.sort(value, dim=1, descending=True, stable=True)
    ids = ids.gather(1, position)
    return value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR, ids


def route(hidden_states, router, bias, allowed, top_k, local, mixed):
    """DeepseekV4TopKRouter in float64 over every expert of the layer: (topk_weights, topk_ids), largest weight first,
    the weights renormalized and scaled by routed_scaling_factor; experts not `allowed` are never chosen. Rows where
    `mixed` is set keep at least one expert below `local` (the rank's) and one from `local` up: a sixth choice is
    replaced by the best expert of the missing kind."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        choice = (scores + bias).masked_fill(~allowed, float("-inf"))
        chosen = torch.topk(choice, k=top_k, dim=-1).indices  # best first
        force = mixed[start:start + ROUTER_CHUNK]
        if bool(force.any()):
            on = (chosen < local).sum(dim=1)
            best_on = choice[:, :local].argmax(dim=1)
            best_off = choice[:, local:].argmax(dim=1) + local
            last = chosen[:, -1]
            last = torch.where(force & (on == 0), best_on, last)
            last = torch.where(force & (on == top_k), best_off, last)
            chosen = torch.cat([chosen[:, :-1], last[:, None]], dim=1)
        value, chosen = _weights(scores, chosen)
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def near_clamp(hidden_states, ids, w13):
    """Tokens with an on-rank pair whose gate pre-activation (float64, from the bfloat16 inputs) lies within
    CLAMP_MARGIN of SWIGLU_LIMIT, or whose up pre-activation lies within it of -SWIGLU_LIMIT or SWIGLU_LIMIT."""
    experts, inter = w13.shape[0], w13.shape[1] // 2
    near = torch.zeros(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
    for expert in range(experts):
        tokens = (ids == expert).any(dim=1).nonzero().squeeze(1)
        weight = w13[expert].double()
        for start in range(0, tokens.numel(), CHECK_ROWS):
            rows = tokens[start:start + CHECK_ROWS]
            gate, up = (hidden_states[rows].double() @ weight.T).split(inter, dim=1)
            close = ((gate - SWIGLU_LIMIT).abs() < CLAMP_MARGIN).any(dim=1)
            close |= ((up.abs() - SWIGLU_LIMIT).abs() < CLAMP_MARGIN).any(dim=1)
            near[rows[close]] = True
            del gate, up, close
        del weight
    return near


def _tail_count(available, residue):
    """The largest row count <= available that is `residue` rows past a multiple of a tile (one row short of a whole
    tile for -1), with at least one whole tile before it; the largest tile of TAIL_TILES that allows one."""
    for tile in TAIL_TILES:
        rest = residue % tile
        least = tile + rest if residue > 0 else 2 * tile - 1
        if available >= least:
            return least + (available - least) // tile * tile
    return None


def tail_experts(hidden_states, router, bias, allowed, weights, ids, local, frozen):
    """_tailexperts cases (see the module docstring); `ids` are the layer's expert ids. No random numbers are drawn.
    Returns (weights, ids, [(expert, rows)])."""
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
    move = torch.zeros_like(ids, dtype=torch.bool)
    for expert, total in targets:
        token, slot = torch.nonzero((ids == expert) & movable, as_tuple=True)
        weight = weights[token, slot]
        rank = torch.sort(-weight.double() * (weight >= TAIL_MIN_WEIGHT), stable=True).indices
        moved = rank[total - int(fixed[expert]):]
        move[token[moved], slot[moved]] = True
    rows = torch.nonzero(move.any(dim=1)).squeeze(1)
    scores = _scores(hidden_states[rows], router)
    choice = (scores + bias).masked_fill(~allowed, float("-inf"))
    blocked = torch.zeros_like(choice, dtype=torch.bool)
    blocked[:, :local] = True  # moved pairs go to another rank: no new pair of this rank
    blocked.scatter_(1, ids[rows], True)
    order = torch.sort(torch.where(blocked, float("-inf"), choice), dim=1, descending=True, stable=True).indices
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    taken = torch.cumsum(moved_rows.long(), dim=1) - 1
    new_ids[moved_rows] = order.gather(1, taken.clamp(min=0))[moved_rows]
    value, new_ids = _weights(scores, new_ids)
    ids, weights = ids.clone(), weights.clone()
    ids[rows] = new_ids
    weights[rows] = value
    return weights, ids, targets


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    case_id = case["id"]
    collapsed = case_id.endswith("_collapsed")
    sparse = case_id.endswith("_sparse")
    peaked = case_id.endswith("_peaked")
    onrank = case_id.endswith("_onrank") or "_onrank_" in case_id
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    spike_channels = channels[:SPIKE_CHANNELS]
    massive = channels[SPIKE_CHANNELS]
    scale[massive] = MASSIVE_CHANNEL_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common /= common.norm()
    offset = COMMON_NORM * common.float()
    if collapsed:
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spike_values = SPIKE_SCALE * scale.median() * spike_sign
    is_spike = torch.zeros(tokens, dtype=torch.bool, device=device)
    is_spike[torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]] = True
    massive_value = torch.zeros(tokens, device=device)  # the massive channel's value of a massive token, else 0
    massive_tokens = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    massive_value[massive_tokens] = sign.float() * hidden ** 0.5

    def draw_states(rows):
        """The rows' hidden states: normal part, common component, spikes and massive values."""
        states = torch.randn(rows.numel(), hidden, generator=generator, device=device).mul_(scale).add_(offset)
        spiked = is_spike[rows].nonzero().squeeze(1)
        states[spiked[:, None], spike_channels] = spike_values.expand(spiked.numel(), -1)
        heavy = (massive_value[rows] != 0).nonzero().squeeze(1)
        states[heavy, massive] = massive_value[rows][heavy]
        return states.to(torch.bfloat16)

    every = torch.arange(tokens, device=device)
    hidden_states = draw_states(every)

    # Units of each expert: the near ones, the large gate, the large up, the off units and the super unit.
    special = NEAR_UNITS + LARGE_GATE_UNITS + LARGE_UP_UNITS
    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)[:, :special + OFF_UNITS + 1]
    near, large_gate = units[:, :NEAR_UNITS], units[:, NEAR_UNITS:NEAR_UNITS + LARGE_GATE_UNITS]
    large_up, off = units[:, NEAR_UNITS + LARGE_GATE_UNITS:special], units[:, special:special + OFF_UNITS]
    super_unit = units[:, special + OFF_UNITS]
    row_scale = torch.ones(experts, 2 * inter, device=device)
    row_scale.scatter_(1, near, NEAR_SCALE)
    row_scale.scatter_(1, near + inter, NEAR_UP_SCALE)
    row_scale.scatter_(1, large_gate, LARGE_SCALE)
    row_scale.scatter_(1, large_gate + inter, 1.0 / LARGE_SCALE)
    row_scale.scatter_(1, large_up, LARGE_UP_GATE_SCALE)
    row_scale.scatter_(1, large_up + inter, LARGE_SCALE)
    row_scale.scatter_(1, off + inter, OFF_UP_SCALE)
    w13 = _stack(experts, 2 * inter, hidden, row_scale, generator, device)
    w2 = _stack(experts, hidden, inter, torch.ones(experts, hidden, device=device), generator, device)
    del row_scale
    rows = torch.arange(experts, device=device)
    sign = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign[1]
    for unit in range(OFF_UNITS):  # the off gates read the common component: about -40 on every token
        w13[rows, off[:, unit]] = (w13[rows, off[:, unit]].float() + OFF_GATE * common.float()).to(torch.bfloat16)
        w2[rows, :, off[:, unit]] *= OFF_DOWN_SCALE  # a power of two

    router = torch.randn(layer_experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(layer_experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common  # reads the hidden states' common component: logits about 10
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other ranks' experts are never chosen: every slot is on this rank
    allowed = torch.ones(layer_experts, dtype=torch.bool, device=device)
    mixed = torch.zeros(tokens, dtype=torch.bool, device=device)
    if not onrank:
        mixed[max(0, tokens - LAST_MIXED):] = True

    values, ids = route(hidden_states, router, bias, allowed, top_k, experts, mixed)
    local_ids = torch.where(ids < experts, ids, experts)  # other ranks' experts are off-rank
    for _ in range(MAX_REDRAWS):
        redraw = near_clamp(hidden_states, local_ids, w13).nonzero().squeeze(1)
        if redraw.numel() == 0:
            break
        hidden_states[redraw] = draw_states(redraw)
        values[redraw], ids[redraw] = route(hidden_states[redraw], router, bias, allowed, top_k, experts,
                                            mixed[redraw])
        local_ids = torch.where(ids < experts, ids, experts)
    else:
        raise RuntimeError("tokens near a clamp limit remain after redrawing")
    tail_list = []
    if case_id.endswith("_tailexperts"):  # draws no random numbers; moved pairs leave the rank
        values, ids, tail_list = tail_experts(hidden_states, router, bias, allowed, values, ids, experts, mixed)
        local_ids = torch.where(ids < experts, ids, experts)
    del router

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    if "_hardtail" in case_id:
        grad_out[-HARD_TAIL:] *= HARD_SCALE  # a power of two after the last random draw: no other element changes
    if tail_list:  # _tailexperts: the rows of tokens with a pair on a tail expert, a power of two
        on_tail = torch.zeros(tokens, dtype=torch.bool, device=device)
        for expert, _ in tail_list:
            on_tail |= (local_ids == expert).any(dim=1)
        grad_out[on_tail] *= TAIL_GRAD_SCALE
    if case_id.endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank slot
        # (loss-masked labels, whose rows are zero at the last MoE layer); massive tokens keep theirs
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        is_massive = torch.zeros(tokens, dtype=torch.bool, device=device)
        is_massive[massive_tokens] = True
        tail = torch.arange(tokens - run, tokens, device=device)
        grad_out[tail[~is_massive[tail]]] = 0.0
        eligible = (local_ids[:tokens - run] < experts).any(dim=1) & ~is_massive[:tokens - run]
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": local_ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
