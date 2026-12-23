"""Hidden states, expert weights, local routing and output gradient of one rank of 24-way expert parallelism of
DeepSeek-V4-Pro's MoE layer: 16 of the 384 routed experts (the rank's experts are the layer's experts 0 to 15).

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 24 along a random unit vector m (7% of its
power), as hidden states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4
random channels, the same for every spike token, are 16 times the median channel scale, with a fixed sign per
channel. One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the median
scale in the other tokens, holds +-sqrt(7168) = +-84.7 in it.

w13 and w2 are normal with standard deviation 0.02 (initializer_range), so a unit's gate and up pre-activations have a
standard deviation of about 1.8, except for three groups of units of each expert, which reach the SwiGLU clamp
(swiglu_limit 10: the gate clamped from above, up from both sides) and SiLU's tails:
- 32 "near" units whose gate rows are 4.5 times larger (pre-activations of standard deviation about 8: about a tenth
  pass 10, and some lie in SiLU's moderate negative tail and its approach to the identity at |gate| 4 to 7);
- 8 "large gate" units whose gate rows are 24 times larger (standard deviation about 42): their gates pass 10 or fall
  deep into SiLU's negative tail (below -88.7, where exp(-gate) overflows float32);
- 8 "large up" units whose up rows are 24 times larger: their ups pass +-10 four times in five.
The near and large-gate units' up rows are half the ordinary size and the large-up units' gate rows three quarters of
it, so that their activations silu(min(gate, 10)) * clamp(up, -10, 10) stay within a few times an ordinary unit's,
while the gradients each clamp masks keep a measurable share of grad_w13's energy: the gate rows of grad_w13 where a
gate passes 10 (zero for the clamp) and the up rows where an up passes +-10. Each expert has one more unit (a "super
weight" pair) whose gate and up rows hold +-4 in the massive-activation channel, so a massive token's pre-activations
there reach about +-339, far past the clamp, and its gradients there are zero. The weights are drawn a few experts at a
time, so no float32 copy of a whole stack exists.

The clamps make the gradient jump where a gate or up pre-activation crosses a limit, and an implementation decides each
clamp on its own rounding of the pre-activation. So that every correct implementation decides every clamp the same
way, a token any of whose on-rank pairs has a gate within CLAMP_MARGIN (1/16, one bfloat16 step between 8 and 16) of
10, or an up value within it of -10 or 10, in float64 from the bfloat16 inputs, is redrawn (its normal part; a spike or
massive token keeps its spikes or its massive value) and routed again, until no token has one. Every unit is checked.
A draw without an on-rank gate below -88.7 (where exp(-gate) overflows float32) is redrawn whole until it has one, so
every draw reaches SiLU's deep negative tail; no random number is drawn when the first draw has one.

The routing is DeepseekV4TopKRouter's, in float64, on the generated hidden states, over all 384 experts of the layer:
scores sqrt(softplus(logits)) of the experts' logits hidden_states @ router.T; the correction bias added for the choice
only; the top 6 biased scores (in descending order); their unbiased scores renormalized to sum to one and multiplied by
routed_scaling_factor 2.5. Each router row is normal with standard deviation 4/sqrt(7168) orthogonal to m, scaled by
exp(0.1 z) per expert, plus -(10/24) m, so the logits have a mean of about -10 and a standard deviation of about 4. The
correction bias is normal with standard deviation 0.01. The rank's local routing keeps every token's 6 slots and
weights: a slot whose expert is on the rank (ids 0 to 15) keeps its id, and a slot whose expert is on another rank gets
id 16 (num_experts), the off-rank id of Transformers' expert-parallel routing. A token has nominally 0.25 of its 6
experts on the rank (6 x 16 / 384).

In every case the last 32 tokens (all of them below 32 tokens) take the 3 best biased scores among the rank's experts
and the 3 best among the other ranks' (in descending order of the biased score, the weights the 6 experts' scores
renormalized and scaled), so that the last tokens have pairs on the rank and their slots mix on-rank and off-rank
ids; in _onrank cases every slot is on the rank.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random
experts of the rank have router row (10/24) m, which reads the hidden states' common component, so their logits are
about 10 for every token and each of the 4 is in nearly every token's top 6. Their expert weights are drawn like every
other expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -20 and standard deviation about
7 (router rows 7/sqrt(7168) orthogonal to m, plus -(20/24) m): a token's top weight is often ten times its 6th and the
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 8 dead experts on the rank that the router never selects: the rank's first 2,
its last 2 and a random run of 4 consecutive ones in between. Their correction bias is -10.

Cases whose id ends in "_onrank" have every token's 6 slots on the rank: the other ranks' 368 experts have a correction
bias of -10, so the rank receives 6 pairs per token, the most possible.

Cases whose id ends in "_tails" put the near units' gates into SiLU's moderate negative tail on every token: their
gate rows keep a ninth of their random part (a pre-activation spread of about 0.85) and read the common component, so
that the gates of a quarter of them each lie near -4.5, -5.5, -6.5 and -7.5; their w2 columns are 8, 16, 32 and 64
times larger, which roughly evens out SiLU's derivative there (-0.04 to -0.004) and gives it a larger share of
grad_w13's gate rows and of grad_hidden_states than the near units have in other cases.

Cases whose id ends in "_tailexperts" give up to four of the rank's experts row counts just past a multiple of a GEMM
tile: the four with the most pairs of weight 0.5 or more outside the last 32 tokens keep only such pairs, the fewest of
them moved away until their counts are 1, 3, 31 and -1 modulo 256 (or modulo 128 or 64 where fewer pairs exist; the last
32 tokens' pairs, of any weight, stay and count), and one with too few pairs even for a 64-row tile is skipped. A moved
pair goes to the token's next expert by biased score outside its 6 and the tail experts whose pre-activations, if it is
on the rank, clear the clamp margin, and the token's 6 weights are its experts' scores renormalized again (times 2.5),
in descending order of the biased score. No random numbers are drawn there. The grad_out rows of the tokens with a pair
on a tail expert are then 16 times larger.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss; a massive-activation token's row is 2^-6 smaller, the inverse of its super unit's activation (about 100
against about 1 for other units), so its terms in grad_w2 are of an ordinary token's size. With probability 1/2 per
draw (a draw of the seeded generator) grad_out is 2^12 times larger (an RMS of 2^-8), a token-sum loss's. In cases
whose id contains "_hardtail" the last 256 tokens' rows are then 16 times larger (a power of two, drawing no random
numbers).

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: those of the last floor(tokens / 32) tokens (at least 16), a trailing run,
and of floor(tokens / 64) (at least 8) of the earlier tokens with a slot on the rank. Massive-activation tokens keep
their rows. The rows are drawn last, after every other value of the draw (a random permutation of the eligible
tokens).
"""
import torch

EP_SIZE = 24
INIT_STD = 0.02  # initializer_range
SWIGLU_LIMIT = 10.0  # swiglu_limit
CLAMP_MARGIN = 1.0 / 16.0
DEEP_TAIL = -88.7
MAX_REDRAWS = 64
CHECK_ROWS = 32768
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 24.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
SUPER_WEIGHT = 4.0
NEAR_UNITS = 32
NEAR_SCALE = 4.5
LARGE_GATE_UNITS = 8
LARGE_UP_UNITS = 8
LARGE_SCALE = 24.0
OTHER_ROW_SCALE = 0.5  # the near and large-gate units' up rows
LARGE_UP_GATE_SCALE = 0.75
TAILS_SPREAD = 1.0 / 9.0  # _tails cases: the near units' gate rows keep this share of their random part
TAILS_GATES = (-4.5, -5.5, -6.5, -7.5)  # and read the common component so that their gates lie near these values
TAILS_DOWN_SCALES = (8.0, 16.0, 32.0, 64.0)  # with their w2 columns this much larger
WEIGHT_CHUNK = 8
LOGIT_MEAN = -10.0
ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 2.5
HOT_EXPERTS = 4
HOT_LOGIT = 10.0
ROUTER_CHUNK = 16384
DEAD_EDGE = 2
DEAD_RUN = 4
DEAD_BIAS = -10.0
PEAKED_LOGIT_MEAN = -20.0
PEAKED_ROUTER_SCALE = 7.0
LAST_MIXED = 32  # the last tokens take 3 slots on the rank and 3 off it
MIXED_ON_RANK = 3
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
MASSIVE_GRAD_SCALE = 2.0 ** -6
TOKEN_SUM_SCALE = 2.0 ** 12
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
# _tailexperts cases: up to four of the rank's experts keep only pairs of this weight or more (and the last 32 tokens')
TAIL_MIN_WEIGHT = 0.5
TAIL_RESIDUES = (1, 3, 31, 255)  # rows past a multiple of the tile
TAIL_TILES = (256, 128, 64)
TAIL_GRAD_SCALE = 16.0  # and their tokens' grad_out rows are 16 times larger
MOVE_CANDIDATES = 12  # a moved pair's candidate experts checked against the clamp margin
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot
MASKED_MIN = 8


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
    """DeepseekV4TopKRouter's scores sqrt(softplus(logits)) of every expert of the layer, in float64."""
    return torch.nn.functional.softplus(hidden_states.double() @ router.T).sqrt()


def _weights(scores):
    """The chosen experts' scores renormalized to sum to one and scaled by routed_scaling_factor."""
    return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR


def route(hidden_states, router, bias, top_k, mixed=None, local=0):
    """DeepseekV4TopKRouter in float64: (topk_weights, topk_ids) over every expert of the layer, in descending order
    of the biased score. Rows where `mixed` is set take the MIXED_ON_RANK best biased scores among experts
    0 .. local - 1 and the top_k - MIXED_ON_RANK best among the others instead."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = _scores(hidden_states[start:start + ROUTER_CHUNK], router)
        choice = scores + bias
        # sorted=True: an unsorted top-k over 384 columns returns the ids in run-to-run different orders
        chosen = torch.topk(choice, k=top_k, dim=-1, sorted=True)[1]
        if mixed is not None and bool(mixed[start:start + ROUTER_CHUNK].any()):
            rows = mixed[start:start + ROUTER_CHUNK].nonzero().squeeze(1)
            inside = torch.topk(choice[rows, :local], k=MIXED_ON_RANK, dim=-1, sorted=True)[1]
            outside = torch.topk(choice[rows, local:], k=top_k - MIXED_ON_RANK, dim=-1, sorted=True)[1] + local
            both = torch.cat([inside, outside], dim=1)
            order = torch.sort(choice[rows].gather(1, both), dim=1, descending=True, stable=True).indices
            chosen[rows] = both.gather(1, order)
        weights.append(_weights(scores.gather(1, chosen)))
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def _clear(hidden_states, w13, expert):
    """Per row of hidden_states: whether its gate and up pre-activations with the expert (float64, from the bfloat16
    inputs) all clear the clamp margin."""
    inter = w13.shape[1] // 2
    gate, up = (hidden_states.double() @ w13[expert].double().T).split(inter, dim=1)
    close = ((gate - SWIGLU_LIMIT).abs() < CLAMP_MARGIN).any(dim=1)
    close |= ((up.abs() - SWIGLU_LIMIT).abs() < CLAMP_MARGIN).any(dim=1)
    return ~close


def near_clamp(hidden_states, ids, w13):
    """Tokens with an on-rank pair whose gate pre-activation (float64, from the bfloat16 inputs) lies within
    CLAMP_MARGIN of SWIGLU_LIMIT, or whose up pre-activation lies within it of -SWIGLU_LIMIT or SWIGLU_LIMIT."""
    experts = w13.shape[0]
    near = torch.zeros(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
    for expert in range(experts):
        tokens = (ids == expert).any(dim=1).nonzero().squeeze(1)
        for start in range(0, tokens.numel(), CHECK_ROWS):
            rows = tokens[start:start + CHECK_ROWS]
            near[rows[~_clear(hidden_states[rows], w13, expert)]] = True
    return near


def deep_tail(hidden_states, ids, w13):
    """Whether some on-rank pair has a gate pre-activation (float64) below DEEP_TAIL, where exp(-gate) overflows
    float32."""
    experts, inter = w13.shape[0], w13.shape[1] // 2
    for expert in range(experts):
        tokens = (ids == expert).any(dim=1).nonzero().squeeze(1)
        for start in range(0, tokens.numel(), CHECK_ROWS):
            rows = tokens[start:start + CHECK_ROWS]
            if bool((hidden_states[rows].double() @ w13[expert, :inter].double().T < DEEP_TAIL).any()):
                return True
    return False


def _tail_count(available, residue):
    """The largest row count <= available that is `residue` rows past a multiple of a tile, with at least one whole
    tile before it; the largest tile of TAIL_TILES that allows one."""
    for tile in TAIL_TILES:
        rest = residue % tile
        least = tile + rest
        if available >= least:
            return least + (available - least) // tile * tile
    return None


def tail_experts(hidden_states, router, bias, allowed, weights, ids, local, frozen, w13):
    """_tailexperts cases: set up to four of the rank's experts' row counts just past a multiple of a tile (see the
    module docstring); one with too few pairs even for a 64-row tile (_tail_count gives None) is skipped. The pairs of
    the `frozen` tokens, of any weight, stay and count. Returns (weights, ids, [(expert, rows)]) for the experts not
    skipped."""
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
    choice = scores + bias
    blocked = (~allowed | is_target).unsqueeze(0).expand(rows.numel(), -1).clone()
    blocked.scatter_(1, ids[rows], True)
    candidates = torch.sort(torch.where(blocked, float("-inf"), choice), dim=1, descending=True,
                            stable=True).indices[:, :MOVE_CANDIDATES]
    # an on-rank candidate whose pre-activations come within the clamp margin is skipped
    usable = torch.ones_like(candidates, dtype=torch.bool)
    for expert in range(local):
        row, column = torch.nonzero(candidates == expert, as_tuple=True)
        if row.numel():
            usable[row, column] = _clear(hidden_states[rows[row]], w13, expert)
    new_ids = ids[rows].clone()
    moved_rows = move[rows]
    for r in range(rows.numel()):
        pool = candidates[r][usable[r]].tolist()
        for slot in torch.nonzero(moved_rows[r]).squeeze(1).tolist():
            new_ids[r, slot] = pool.pop(0)
    position = torch.sort(choice.gather(1, new_ids), dim=1, descending=True, stable=True).indices
    new_ids = new_ids.gather(1, position)
    ids, weights = ids.clone(), weights.clone()
    ids[rows] = new_ids
    weights[rows] = _weights(scores.gather(1, new_ids))
    return weights, ids, targets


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

    # Units of each expert: the near ones, then the large gate, the large up and the super unit.
    special = NEAR_UNITS + LARGE_GATE_UNITS + LARGE_UP_UNITS
    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)[:, :special + 1]
    near, large_gate = units[:, :NEAR_UNITS], units[:, NEAR_UNITS:NEAR_UNITS + LARGE_GATE_UNITS]
    large_up, super_unit = units[:, NEAR_UNITS + LARGE_GATE_UNITS:special], units[:, special]
    row_scale = torch.ones(experts, 2 * inter, device=device)
    row_scale.scatter_(1, near, NEAR_SCALE)
    row_scale.scatter_(1, near + inter, OTHER_ROW_SCALE)
    row_scale.scatter_(1, large_gate, LARGE_SCALE)
    row_scale.scatter_(1, large_gate + inter, OTHER_ROW_SCALE)
    row_scale.scatter_(1, large_up, LARGE_UP_GATE_SCALE)
    row_scale.scatter_(1, large_up + inter, LARGE_SCALE)
    w13 = _stack(experts, 2 * inter, hidden, row_scale, generator, device)
    w2 = _stack(experts, hidden, inter, torch.ones(experts, hidden, device=device), generator, device)
    del row_scale
    rows = torch.arange(experts, device=device)
    sign2 = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign2[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign2[1]
    if case["id"].endswith("_tails"):  # drawing no random numbers
        band = torch.arange(NEAR_UNITS, device=device) % len(TAILS_GATES)
        down = torch.tensor(TAILS_DOWN_SCALES, device=device)[band]
        tail_offset = torch.tensor(TAILS_GATES, device=device)[band] / COMMON_NORM
        w2[rows.view(-1, 1, 1), torch.arange(hidden, device=device).view(1, -1, 1), near.unsqueeze(1)] *= \
            down.view(1, 1, -1).to(torch.bfloat16)
        gate_rows = (rows.unsqueeze(1), near)
        w13[gate_rows] = (w13[gate_rows].float() * TAILS_SPREAD + tail_offset.view(1, -1, 1) * common.float()
                          ).to(torch.bfloat16)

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
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
        allowed[dead] = False
    if onrank:
        bias[experts:] = DEAD_BIAS  # the other ranks' experts are never chosen: every slot is on this rank
        allowed[experts:] = False
    mixed = torch.zeros(tokens, dtype=torch.bool, device=device)
    if not onrank:
        mixed[max(0, tokens - LAST_MIXED):] = True

    def local_route(rows):
        return route(hidden_states[rows], router, bias, top_k, mixed[rows], experts)

    def settle():
        for _ in range(MAX_REDRAWS):
            redraw = near_clamp(hidden_states, torch.where(ids < experts, ids, experts), w13).nonzero().squeeze(1)
            if redraw.numel() == 0:
                return
            hidden_states[redraw] = draw_states(redraw)
            values[redraw], ids[redraw] = local_route(redraw)
        raise RuntimeError("tokens near a clamp limit remain after redrawing")

    values, ids = local_route(every)
    settle()
    for _ in range(MAX_REDRAWS):
        if deep_tail(hidden_states, torch.where(ids < experts, ids, experts), w13):
            break
        hidden_states = draw_states(every)
        values, ids = local_route(every)
        settle()
    else:
        raise RuntimeError("no on-rank gate below the deep tail after redrawing")
    tail_list = []
    if case["id"].endswith("_tailexperts"):  # draws no random numbers
        values, ids, tail_list = tail_experts(hidden_states, router, bias, allowed, values, ids, experts, mixed, w13)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE  # a token-sum loss's gradient
    if "_hardtail" in case["id"]:
        grad_out[-HARD_TAIL:] *= HARD_SCALE  # a power of two, after the last random draw but the _masked rows
    if tail_list:  # the rows of tokens with a pair on a tail expert, a power of two drawing no random numbers
        on_tail = torch.zeros(tokens, dtype=torch.bool, device=device)
        for expert, _ in tail_list:
            on_tail |= (ids == expert).any(dim=1)
        grad_out[on_tail] *= TAIL_GRAD_SCALE
    if case["id"].endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank slot
        # (loss-masked labels, whose rows are zero at the last MoE layer); massive tokens keep theirs
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        is_massive = torch.zeros(tokens, dtype=torch.bool, device=device)
        is_massive[massive_tokens] = True
        tail = torch.arange(tokens - run, tokens, device=device)
        grad_out[tail[~is_massive[tail]]] = 0.0
        eligible = (ids[:tokens - run] < experts).any(dim=1) & ~is_massive[:tokens - run]
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
