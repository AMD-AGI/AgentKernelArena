"""Hidden states, expert weights, local routing and output gradient of one rank of 2-way expert parallelism of
Qwen3-Next-80B-A3B's MoE layer: 256 of the 512 routed experts (the rank's experts are the layer's experts 0 to 255).

w13 is normal with standard deviation 1/sqrt(2048) and w2 with 1/sqrt(512), except for two groups of intermediate units
of each expert. 2 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach |gate| >
88.7, where exp(|gate|) overflows float32, and SiLU and its derivative are evaluated deep in both tails; their up rows
and their columns of w2 are 32 times smaller, so that neither their activations nor their up rows of grad_w13 dominate a
weight gradient's rows. 4 other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's
near tails, its moderate negative tail and its approach to the identity at |gate| 4 to 7; their up rows are 5 times
smaller. Each expert also has one unit (a "super weight" pair) whose gate and up rows hold +-7 in the massive-activation
channel (below), its w2 column 2048 times smaller. The weights are drawn a few experts at a time, so no float32 copy of
a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 16 along a random unit vector m, as hidden
states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4 random channels, the
same for every spike token, are 16 times the median channel scale, with a fixed sign per channel. One token in 1024
(at least one) is a massive-activation token: one random channel, a sixteenth of the median scale in the other tokens,
holds +-sqrt(2048) = +-45.25 in it, so where it meets a positive super gate its activation silu(gate) * up reaches
about 1.0e5, past the float16 maximum 65504. The mean direction m (and the collapsed router's direction u, below) has
no component in that channel, so the super units see it on the massive tokens only. Spike tokens, a narrow channel
spread and a small massive channel keep any one channel from dominating a column of grad_w13 (one column per channel)
and any one unit a column of grad_w2 (one column per unit).

The routing is Qwen3NextTopKRouter's, in float64, on the generated hidden states, over all 512 experts of the layer:
softmax over the experts' logits hidden_states @ router.T, the top 10, renormalized to sum to one (norm_topk_prob).
Each router row is normal with standard deviation 2/sqrt(2048) orthogonal to m, scaled by exp(0.2 z) per expert, so
the logits have a standard deviation of about 2 and the experts' loads differ as a trained router's do. The rank's
local routing keeps every token's 10 slots and weights: a slot whose expert is on the rank (ids 0 to 255) keeps its id,
and a slot whose expert is on the other rank gets id 256 (num_experts), the off-rank id that Transformers'
expert-parallel routing gives it. A token has 5 of its 10 experts on the rank on average.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: every hidden
state also carries a shared component 14 u along a random unit vector u, and 4 random experts of the rank have router
row 0.5 u plus a quarter of their random row, so their logits average about 7 and are never tied with each other, above
nearly every other expert's: each of the 4 is in nearly every token's top 10.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(2048), so
the logits have a standard deviation of about 4, a token's top weight is often tens of times its 10th and the smallest
weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below
the top 10 of the other experts' logits, and they receive no row.

Cases whose id ends in "_local" favour the rank: the router rows of the rank's 256 experts also carry (LOCAL_SHIFT / 16)
m, which raises their logits by about LOCAL_SHIFT, so most of a token's 10 slots, and every slot of many tokens, are on
the rank.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss. In the cases listed in TOKEN_SUM_CASES (both draws) it is 2^12 times larger (2^-8), a token-sum loss's. A
massive-activation token's row is 2^-17 times smaller, the inverse of its super unit's activation (about 1.0e5
against about 1 for other tokens), so its terms in grad_w2 (the activation times grad_out) are of an ordinary
token's size. In cases whose id ends in "_hardtail" the last 256 tokens' rows are then 16 times larger (a power of two,
drawing no random numbers, so every other draw is unchanged): a reduction over the tokens that drops a partial last
block of any size loses that block's 16 times larger share there, so such a drop gated on size fails at that size.

Cases whose id ends in "_exposed" give units that hold almost none of the weight gradients' energy in the other cases a
measurable share of it, so that the SQNR of grad_w13 and grad_w2 sees SiLU's near tails and the massive tokens'
activations, and the SQNR of grad_w13 and grad_topk_weights the cold massive tokens' terms (below). No random number is
drawn for it. The router reads no massive channel (its column of that channel is zero), so the routing does not depend
on the massive tokens, and of the drawn massive tokens' on-rank pairs the one with the largest routing weight gets a
super gate of its token's sign. Cold massive tokens are added, max(8, floor(tokens / 8192)) of them: the first tokens,
in the drawn order of the massive tokens' permutation after the drawn massive tokens, that have an on-rank slot of
routing weight 0.25 or more and whose on-rank experts' super gates all have one sign; each takes the massive value of
the other sign (its routing stays as it was), so that its super gates on the rank are about -317 and none of its
activations is large, while its massive channel enters its experts' rows of grad_w13. Every massive token that meets a
positive super gate on the rank (a hot one) has its grad_out row, the normal row it was drawn with, scaled to a root
mean square of 2^-31 / w (2^-20 x 2^-17 x 2^8 x 0.25 / w, w the token's largest on-rank routing weight, at least 0.05;
2^12 times larger in TOKEN_SUM_CASES), so that a hot token's super-unit activation (about 1.0e5) enters its column of
grad_w2 with a measurable share of about one size in every draw; every other massive token (a cold one: the added ones
and the drawn ones that meet no positive super gate) has its normal row at a root mean square of 2^-20, an ordinary
token's (2^12 times larger in TOKEN_SUM_CASES), so that its terms in grad_w13 and its slots of grad_topk_weights are an
ordinary token's; both without the per-token spread. Each expert's 4 near-tail units get gate rows c (m / 16) + 0.08
times their drawn rows and up rows u (m / 16) plus their drawn rows (hidden_states @ m / 16 is about 1 for every token),
so that a unit's gate stays in a narrow band around c and its up value near u: c = 4.25, 4.75, -5.5 and -7.5, u = 4.4,
4.4, 24 and 134 (the positive bands' activations are then about 18 and 21; for the negative bands u is about 0.55 /
|silu(c)|, so that their activations are about -0.55, an ordinary unit's size); the positive bands' w2 columns are 2.5
times larger. The other inputs of such a draw are those of a case of the same size without it, drawn with the same seed,
except for the routing (its router's massive column is zero), those rows and columns of w13 and w2, the massive tokens'
rows of grad_out, the cold massive tokens' massive channel and that super gate.

Cases whose id ends in "_blocktail" set the row count of each of the layer's 512 experts instead of drawing it from
the router: 8 random experts of the rank receive no row and every other expert a count of 256 q + r rows, r cycling
over BLOCKTAIL_RESIDUES across a random order of the experts (a quarter of the rank's experts r = 1) and q a random load
(one expert also takes the remainder that makes the counts sum to 10 per token). So the last block of 16 to 256 rows of
an expert of the rank holds 1 row, a few rows or one row less than a full block. The slots are dealt to the tokens in
turn (no token gets an expert twice), the tokens shuffled; each token's weights are the softmax of the router's logits
over its 10 experts, largest first, and slots of the other rank's experts take the off-rank id. These draws come after
every other draw of the routing's inputs.

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last floor(tokens / 32) tokens (at least 16), a trailing run, and
floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank that are not massive
tokens. They are drawn last, after every other value of the draw (a random permutation of those tokens), so a kernel
that scales each token's row of grad_out by its own largest magnitude divides 0 by 0 there.
"""
import torch

EP_SIZE = 2
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 1.0 / 16.0
LARGE_UNITS = 2
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 4
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
SUPER_WEIGHT = 7.0
SUPER_DOWN_SCALE = 1.0 / 2048.0
WEIGHT_CHUNK = 64
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.2
HOT_EXPERTS = 4
SHARED_NORM = 14.0
HOT_ROW_NORM = 0.5
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
LOCAL_SHIFT = 1.5
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
TOKEN_SUM_CASES = ("t65536_collapsed", "t65535_hardtail", "t65283_hardtail", "t65504", "t65280_masked",
                   "t64512_peaked", "t40962", "t16384", "t8193", "t6144", "t4352", "t4160", "t4093",
                   "t2731_collapsed", "t2048", "t1531", "t1040", "t1000", "t997_peaked", "t191", "t143", "t135", "t129",
                   "t4099_exposed")
MASSIVE_GRAD_SCALE = 2.0 ** -17
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
EXPOSED_MASSIVE_GRAD = 2.0 ** 8
EXPOSED_WEIGHT_REF = 0.25
EXPOSED_MIN_WEIGHT = 0.05
EXPOSED_SPREAD = 0.08
EXPOSED_CENTRES = (4.25, 4.75, -5.5, -7.5)
EXPOSED_UP = (4.4, 4.4, 24.0, 134.0)
EXPOSED_DOWN = (2.5, 2.5, 1.0, 1.0)
COLD_EVERY = 8192  # _exposed cases: max(COLD_MIN, tokens // COLD_EVERY) cold massive tokens
COLD_MIN = 8
COLD_MIN_WEIGHT = 0.25  # each with an on-rank slot of at least this routing weight
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot, not massive tokens
MASKED_MIN = 8
BLOCKTAIL_RESIDUES = (1, 255, 1, 127, 1, 63, 1, 31, 2, 3, 7, 15, 129, 65, 33, 17)  # row counts modulo 256
BLOCKTAIL_EMPTY = 8
BLOCKTAIL_SPREAD = 0.5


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


def route(hidden_states, router, top_k):
    """Qwen3NextTopKRouter in float64: (topk_weights, topk_ids) over every expert of the layer, largest weight first,
    renormalized to sum to one."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        logits = hidden_states[start:start + ROUTER_CHUNK].double() @ router.T
        probs = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
        probs /= probs.sum(dim=-1, keepdim=True)
        value, chosen = torch.topk(probs, top_k, dim=-1)
        weights.append(value / value.sum(dim=-1, keepdim=True))
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def blocktail_route(hidden_states, router, top_k, rank_experts, generator):
    """A _blocktail case's routing over the layer's experts, every expert's row count set (see the module docstring)."""
    tokens, device = hidden_states.shape[0], hidden_states.device
    experts = router.shape[0]
    order = torch.randperm(rank_experts, generator=generator, device=device)
    other = rank_experts + torch.randperm(experts - rank_experts, generator=generator, device=device)
    order = torch.cat([order, other])
    residue = torch.tensor(BLOCKTAIL_RESIDUES, device=device).repeat(experts // len(BLOCKTAIL_RESIDUES) + 1)
    counts = torch.zeros(experts, dtype=torch.int64, device=device)
    filled = order[BLOCKTAIL_EMPTY:]
    counts[filled] = residue[:filled.numel()]
    blocks, extra = divmod(tokens * top_k - int(counts.sum()), 256)
    load = torch.randn(filled.numel(), generator=generator, device=device, dtype=torch.float64)
    load = load.mul_(BLOCKTAIL_SPREAD).exp_()
    load *= blocks / load.sum()
    whole = load.floor()
    short = blocks - int(whole.sum())
    whole[torch.sort(load - whole, descending=True, stable=True).indices[:short]] += 1
    counts[filled] += 256 * whole.long()
    counts[order[-1]] += extra  # an expert of the other rank takes the remainder
    assert int(counts.max()) <= tokens and int(counts.sum()) == tokens * top_k
    slots = torch.repeat_interleave(torch.arange(experts, device=device), counts)  # pair p: token p % T, slot p // T
    ids = slots.view(top_k, tokens).T[torch.randperm(tokens, generator=generator, device=device)]
    logits = torch.empty(tokens, top_k, dtype=torch.float64, device=device)
    for start in range(0, tokens, ROUTER_CHUNK):
        chunk = hidden_states[start:start + ROUTER_CHUNK].double() @ router.T
        logits[start:start + ROUTER_CHUNK] = chunk.gather(1, ids[start:start + ROUTER_CHUNK])
    weights = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
    weights /= weights.sum(dim=-1, keepdim=True)
    weights, order = torch.sort(weights, dim=-1, descending=True, stable=True)
    return weights, ids.gather(1, order)


def _exposed_massive(hidden_states, w13, ids, values, order, massive_tokens, massive, super_unit, experts):
    """An _exposed case's massive tokens after the routing (whose router reads no massive channel), without drawing a
    random number. Of the drawn massive tokens' on-rank pairs, the one with the largest routing weight gets a super
    gate of its token's sign. Then cold massive tokens are added: the first max(COLD_MIN, tokens // COLD_EVERY) tokens,
    in the drawn order after the drawn massive tokens, that have an on-rank slot of routing weight COLD_MIN_WEIGHT or
    more and whose on-rank experts' super gates all have one sign; each takes the massive value of the other sign (its
    routing stays as it was). Returns the massive tokens, the cold ones last."""
    tokens, hidden = hidden_states.shape
    candidates = torch.where(ids[massive_tokens] < experts, values[massive_tokens], -1.0)
    if bool((candidates > 0).any()):
        pair = int(candidates.argmax())
        token = massive_tokens[pair // ids.shape[1]]
        expert = ids[token, pair % ids.shape[1]].view(1)
        token_sign = hidden_states[token, massive].float().sign()
        w13[expert, super_unit[expert], massive] = (SUPER_WEIGHT * token_sign).to(torch.bfloat16)
    super_sign = w13[torch.arange(experts, device=ids.device), super_unit, massive].float().sign()
    on = ids < experts
    slot_sign = torch.where(on, super_sign[ids.clamp(max=experts - 1)], 0.0)
    positive, negative = (slot_sign > 0).any(dim=1), (slot_sign < 0).any(dim=1)
    candidate = (positive ^ negative) & (torch.where(on, values, 0.0).amax(dim=1) >= COLD_MIN_WEIGHT)
    rest = order[massive_tokens.numel():]
    cold = rest[candidate[rest]][:max(COLD_MIN, tokens // COLD_EVERY)]
    hidden_states[cold, massive] = (torch.where(positive[cold], -1.0, 1.0) * hidden ** 0.5).to(torch.bfloat16)
    return torch.cat([massive_tokens, cold])


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    local = case["id"].endswith("_local")
    exposed = case["id"].endswith("_exposed")
    router_scale = PEAKED_ROUTER_SCALE if case["id"].endswith("_peaked") else ROUTER_SCALE

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    spike_channels = channels[:SPIKE_CHANNELS]
    massive = channels[SPIKE_CHANNELS]
    scale[massive] = MASSIVE_CHANNEL_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    common = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
    common[massive] = 0.0  # the super units read the massive channel: no token reaches them through the mean
    common /= common.norm()
    states += COMMON_NORM * common.float()
    if collapsed:
        shared = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
        shared[massive] = 0.0  # as for the mean direction
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        states += SHARED_NORM * shared.float()
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    states[spikes[:, None], spike_channels] = (SPIKE_SCALE * scale.median() * spike_sign).expand(spikes.numel(), -1)
    order = torch.randperm(tokens, generator=generator, device=device)
    massive_tokens = order[:max(1, tokens // MASSIVE_EVERY)]
    sign = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[massive_tokens, massive] = sign.float() * hidden ** 0.5
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    super_unit = units[:, LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (inter + large, UP_SCALE), (near, NEAR_GATE_SCALE),
                                              (inter + near, NEAR_UP_SCALE)], 1, generator, device)
    w2 = _stack(experts, hidden, inter, [(large, LARGE_DOWN_SCALE)], 2, generator, device)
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
        router[hot] = HOT_ROW_NORM * shared + HOT_ROW_SPREAD * router[hot]
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        router[dead] = 0.0
    if local:
        router[:experts] += (LOCAL_SHIFT / COMMON_NORM) * common
    if exposed:
        router[:, massive] = 0.0  # the routing does not depend on the massive channel: the cold tokens keep theirs
    if case["id"].endswith("_blocktail"):
        values, ids = blocktail_route(hidden_states, router, top_k, experts, generator)
    else:
        values, ids = route(hidden_states, router, top_k)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: the other rank's experts are off-rank
    drawn_massive = massive_tokens
    if exposed:  # the hot super gate and the cold massive tokens: no random number is drawn for it
        massive_tokens = _exposed_massive(hidden_states, w13, ids, values, order, massive_tokens, massive, super_unit,
                                          experts)

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[drawn_massive] *= MASSIVE_GRAD_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if case["id"] in TOKEN_SUM_CASES:
        grad_out *= TOKEN_SUM_SCALE
    if case["id"].endswith("_hardtail"):
        grad_out[-HARD_TAIL:] *= HARD_SCALE  # after the last random draw: no other element changes
    if exposed:  # no random number is drawn for it: the other values are those of the draw without it
        # the massive tokens that meet a positive super gate on the rank (hot) at RMS 2^-20 * MASSIVE_GRAD_SCALE *
        # EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF / w (times the token-sum factor), w the token's largest on-rank
        # routing weight (at least EXPOSED_MIN_WEIGHT): a hot token's term in its super unit's column of grad_w2 has
        # about one size in every draw; the others (cold) at an ordinary token's RMS 2^-20; both without the per-token
        # spread
        on = ids[massive_tokens] < experts
        weight = torch.where(on, values[massive_tokens], 0.0).amax(dim=1)
        weight = weight.clamp(min=EXPOSED_MIN_WEIGHT).float().unsqueeze(1)
        super_sign = w13[torch.arange(experts, device=device), super_unit, massive].float().sign()
        token_sign = hidden_states[massive_tokens, massive].float().sign().unsqueeze(1)
        hot = (on & (super_sign[ids[massive_tokens].clamp(max=experts - 1)] * token_sign > 0)).any(dim=1, keepdim=True)
        grad_out[massive_tokens] *= torch.where(
            hot, (GRAD_RMS * MASSIVE_GRAD_SCALE * EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF) / weight,
            GRAD_RMS) / token_scale[massive_tokens]
        rows = torch.arange(experts, device=device)[:, None]
        mean = common.float() / COMMON_NORM  # hidden_states @ mean is about 1 for every token
        centre = torch.tensor(EXPOSED_CENTRES, device=device)[None, :, None]
        w13[rows, near] = (centre * mean + EXPOSED_SPREAD * w13[rows, near].float()).to(torch.bfloat16)
        up = torch.tensor(EXPOSED_UP, device=device)[None, :, None]
        w13[rows, inter + near] = (up * mean + w13[rows, inter + near].float()).to(torch.bfloat16)
        down = torch.tensor(EXPOSED_DOWN, device=device)[None, :, None]
        w2[rows, :, near] = (down * w2[rows, :, near].float()).to(torch.bfloat16)
    if case["id"].endswith("_masked"):  # drawn last: every other value of the draw is as drawn without it
        # exactly zero grad_out rows: a trailing run (right padding) and single earlier tokens with an on-rank slot,
        # not massive tokens (loss-masked labels, whose rows are zero at the last MoE layer)
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        grad_out[tokens - run:] = 0.0
        eligible = (ids[:tokens - run] < experts).any(dim=1)
        eligible[massive_tokens[massive_tokens < tokens - run]] = False
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
