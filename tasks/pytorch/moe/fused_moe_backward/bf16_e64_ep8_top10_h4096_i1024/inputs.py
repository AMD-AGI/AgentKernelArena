"""Hidden states, expert weights, local routing and output gradient of one rank of 8-way expert parallelism of
Qwen3.5-397B-A17B's MoE layer: 64 of the 512 routed experts (the rank's experts are the layer's experts 0 to 63).

w13 is normal with standard deviation 1/sqrt(4096) and w2 with 1/sqrt(1024), except for three groups of intermediate
units of each expert. 4 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is exercised deep in both tails (their gradient rows carry
little of grad_w13's energy); their up rows and their columns of w2 are 32 times smaller, so that their activations
silu(gate) * up stay near the other units' and their columns do not dominate the rows of grad_w2. 8 other random units
(1/128) have gate rows 5 times larger, so their pre-activations spread over SiLU's near tails, its moderate negative
tail and its approach to the identity at |gate| 4 to 7; their up rows are 5 times smaller. Each expert also has one
unit (a "super weight" pair) whose gate and up rows hold +-5 in the massive-activation channel (below), its w2 column
2048 times smaller. The weights are drawn a few experts at a time, so no float32 copy of a whole stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 24 along a random unit vector m, as hidden
states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4 random channels, the
same for every spike token, are 16 times the median channel scale, with a fixed sign per channel. One token in 1024 (at
least one) is a massive-activation token: one random channel, a sixteenth of the median scale in the other tokens,
holds +-sqrt(4096) = +-64 in it, so where it meets a positive super gate its activation silu(gate) * up reaches about
1.0e5, past the float16 maximum 65504. The mean direction m has no component in that channel, so the super units see
it on the massive tokens only. The large values are token-sparse (spike and massive tokens) and the channel spread
narrow, so that no channel dominates a column of grad_w13.

The routing is Qwen3_5MoeTopKRouter's, in float64, on the generated hidden states, over all 512 experts of the layer:
softmax over the experts' logits hidden_states @ router.T, the top 10, renormalized to sum to one. Each router row is
normal with standard deviation 2/sqrt(4096) orthogonal to m, scaled by exp(0.2 z) per expert, so the logits have a
standard deviation of about 2 and the experts' loads differ as a trained router's do. The router
reads no value of the massive channel (its column is zero), so the massive tokens are chosen after the routing: the
first among the tokens with a slot on the rank, the others among all tokens, and the first massive token's first
on-rank expert gets a super gate of the token's sign, so that some activation passes the float16 range in every draw.
The rank's local routing keeps every token's 10 slots and weights: a slot whose expert is on the rank (ids 0 to 63)
keeps its id, and a slot whose expert is on another rank gets id 64 (num_experts), the off-rank id that Transformers'
expert-parallel routing gives it. A token has 1.25 of its 10 experts on the rank on average.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: 4 random experts
of the rank have router row (7/24) m, along the hidden states' mean direction, plus a quarter of their random row, so
their logits average about 7 (3.6 to 10.3 over the tokens of the scored draws) and are never tied with each other, above
nearly every other expert's: each of the 4 is in nearly every token's top 10. Their expert weights are drawn like every
other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(4096), so
the logits have a standard deviation of about 4, a token's top weight is often tens of times its 10th and the smallest
weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below
the top 10 of the other experts' logits, and they receive no row.

Cases whose id ends in "_onrank" have every token's 10 slots on the rank, as when the tokens of a micro-batch all prefer
one rank's experts: the router rows of the rank's 64 experts also carry (16/24) m, along the hidden states' mean
direction, which raises their logits by about 16 (12.5 to 19.4 over the tokens of the scored draws), above nearly every
other rank's expert's, so the rank receives 10 pairs per token, the most possible (all but one slot of 2.1 million in
one scored draw). The shift is the same for the rank's experts, so their softmax weights keep the default router's
spread.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by exp(0.5
z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches an MoE
layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in the loss.
One token in 8 (at least one) is a confidently predicted token, whose row is a further 2^-20 times smaller. A
massive-activation token's row is 2^-17 times smaller, about the inverse of its super unit's activation (about 1e5
against about 1 for other tokens), so its terms in grad_w2 (the activation times grad_out) are of an ordinary token's
size. Last, a fair coin from the generator makes the whole gradient 2^12 times larger (a token-sum loss's) in about half
of the draws; a power of two, it leaves the rounding of every normal value unchanged (computed values below the
normal range, under about 1.2e-38, round differently).

Cases whose id ends in "_hardtail" have the last 256 tokens' grad_out rows 16 times larger (before the coin), so that
those tokens carry a large share of the weight gradients (15.8 to 21.9% of each on the scored draws) and a reduction
over the tokens that leaves out the case's partial last block (3 tokens for blocks of 4 to 32, 35 for 64, 99 for 128
and 256) is seen by their SQNR. The scaling draws no random number, so the other inputs of such a draw are those of a
case of the same size without it, drawn with the same seed.

Cases whose id ends in "_exposed" give units that hold almost none of the weight gradients' energy in the other cases a
measurable share of it, so that the SQNR of grad_w13 and grad_w2 sees SiLU's near tails and the massive tokens'
activations, and the SQNR of grad_w13 and grad_topk_weights the cold massive tokens' terms (below). No random number is
drawn for it. The first massive token is the first, in the same random order, among the tokens with an on-rank slot of
routing weight 0.05 or more (its first on-rank expert's super gate takes its sign, as above). Cold massive tokens are
added, max(8, floor(tokens / 8192)) of them: the first tokens, in the same random order, that are not massive tokens,
have an on-rank slot of routing weight 0.25 or more and whose on-rank experts' super gates all have one sign; each takes
the massive value of the other sign (the router reads no massive channel, so its routing stays as it was), so that its
super gates on the rank are about -320 and none of its activations is large, while its massive channel enters its
experts' rows of grad_w13. Every massive token that meets a positive super gate on the rank (a hot one) has its grad_out
row, the normal row it was drawn with, scaled to a root mean square of 2^-31 / w (2^-20 x 2^-17 x 2^8 x 0.25 / w, w the
token's largest on-rank routing weight, at least 0.05; 2^12 times larger with the coin), so that a hot token's
super-unit activation (about 1.0e5) enters its column of grad_w2 with a measurable share of about one size in every
draw; every other massive token (a cold one: the added ones and the drawn ones that meet no positive super gate) has its
normal row at a root mean square of 2^-20, an ordinary token's (2^12 times larger with the coin), so that its terms in
grad_w13 and its slots of grad_topk_weights are an ordinary token's; both without the per-token spread or the
confident-token factor. Each expert's 8 near-tail units get gate rows c (m / 24) + 0.08 times their drawn rows and up
rows u (m / 24) plus their drawn rows (hidden_states @ m / 24 is about 1 for every token), so that a unit's gate stays
in a narrow band around c and its up value near u: c = 4.25, 4.25, 4.75, 4.75, -4.5, -5.5, -6.5 and -7.5 for the 8
units, u = 4.4 for the four positive bands, whose activations are then about 18 (at 4.25) and 21 (at 4.75), and 11, 24,
56 and 134 for the negative ones (about 0.55 / |silu(c)|, so that those bands' activations are about -0.55, an ordinary
unit's size); the positive bands' w2 columns are 2.5 times larger. The other inputs of such a draw are those of a case
of the same size without it, drawn with the same seed, except for those rows and columns of w13 and w2, the massive
tokens' rows of grad_out, the cold massive tokens' massive channel and, where the first massive token differs, the
massive tokens' rows of hidden_states and the first one's expert's super gate.

Cases whose id ends in "_tails" set the rank's per-expert row counts after the routing, without drawing a random
number: experts 0, 1, 30, 31, 62 and 63 receive no row, and every other expert e of the rank keeps r rows past a
multiple of 256, r = 1, 1, 1, 3, 31, 127, 255 for e mod 7 = 0 to 6 (all its rows where it has fewer than r). The slots
an expert gives up, evenly spaced over its slots in token order, take the off-rank id, as if routed to another rank,
with their routing weights; an expert's last slot in token order is never given up. The grad_out rows of the tokens
that hold an expert's last row in token order (where a sort by expert that keeps token order puts its partial last
block) are 16 times larger (before the coin).

Cases whose id ends in "_masked" have exactly zero grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last floor(tokens / 32) tokens (at least 16), a trailing run, and
floor(tokens / 64) (at least 8) of the earlier tokens, drawn among those with a slot on the rank that are not massive
tokens. They are drawn last, after every other value of the draw (a random permutation of those tokens), so a kernel
that scales each token's row of grad_out by its own largest magnitude divides 0 by 0 there.
"""
import torch

EP_SIZE = 8
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 24.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 1.0 / 16.0
LARGE_UNITS = 4
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 8
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
SUPER_WEIGHT = 5.0
SUPER_DOWN_SCALE = 1.0 / 2048.0
WEIGHT_CHUNK = 16
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.2
HOT_EXPERTS = 4
HOT_LOGIT = 7.0
HOT_ROW_SPREAD = 0.25
ONRANK_SHIFT = 16.0
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
QUIET_EVERY = 8
QUIET_SCALE = 2.0 ** -20
MASSIVE_GRAD_SCALE = 2.0 ** -17
TOKEN_SUM_SCALE = 2.0 ** 12
HARDTAIL_TOKENS = 256
HARDTAIL_SCALE = 16.0
EXPOSED_MASSIVE_GRAD = 2.0 ** 8
EXPOSED_WEIGHT_REF = 0.25
EXPOSED_MIN_WEIGHT = 0.05
EXPOSED_SPREAD = 0.08
EXPOSED_CENTRES = (4.25, 4.25, 4.75, 4.75, -4.5, -5.5, -6.5, -7.5)
EXPOSED_UP = (4.4, 4.4, 4.4, 4.4, 11.0, 24.0, 56.0, 134.0)
EXPOSED_DOWN = (2.5, 2.5, 2.5, 2.5, 1.0, 1.0, 1.0, 1.0)
COLD_EVERY = 8192  # _exposed cases: max(COLD_MIN, tokens // COLD_EVERY) cold massive tokens
COLD_MIN = 8
COLD_MIN_WEIGHT = 0.25  # each with an on-rank slot of at least this routing weight
MASKED_TAIL_EVERY = 32  # _masked cases: the last tokens // 32 (at least 16) tokens' grad_out rows are zero
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64  # and tokens // 64 (at least 8) of the earlier tokens with an on-rank slot, not massive tokens
MASKED_MIN = 8
TAIL_BLOCK = 256  # _tails cases: rows past a multiple of TAIL_BLOCK kept by each expert of the rank
TAIL_ROWS = (1, 1, 1, 3, 31, 127, 255)  # by the expert's id modulo 7
TAIL_EMPTY = (0, 1, 30, 31, 62, 63)  # experts left without rows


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
    """Qwen3_5MoeTopKRouter in float64: (topk_weights, topk_ids) over every expert of the layer, largest weight first,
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


def _exposed_cold(hidden_states, w13, ids, values, order, massive_tokens, massive, super_unit, experts):
    """An _exposed case's cold massive tokens, chosen without drawing a random number: the first max(COLD_MIN, tokens //
    COLD_EVERY) tokens, in the drawn order, that are not massive tokens, have an on-rank slot of routing weight
    COLD_MIN_WEIGHT or more and whose on-rank experts' super gates all have one sign; each takes the massive value of the
    other sign (the router reads no massive channel, so its routing stays as it was). Returns the massive tokens, the
    cold ones last."""
    tokens, hidden = hidden_states.shape
    super_sign = w13[torch.arange(experts, device=ids.device), super_unit, massive].float().sign()
    on = ids < experts
    slot_sign = torch.where(on, super_sign[ids.clamp(max=experts - 1)], 0.0)
    positive, negative = (slot_sign > 0).any(dim=1), (slot_sign < 0).any(dim=1)
    candidate = (positive ^ negative) & (torch.where(on, values, 0.0).amax(dim=1) >= COLD_MIN_WEIGHT)
    candidate[massive_tokens] = False
    cold = order[candidate[order]][:max(COLD_MIN, tokens // COLD_EVERY)]
    hidden_states[cold, massive] = (torch.where(positive[cold], -1.0, 1.0) * hidden ** 0.5).to(torch.bfloat16)
    return torch.cat([massive_tokens, cold])


def set_tails(ids, experts):
    """A _tails case's per-expert row counts (no random number is drawn): every slot of experts TAIL_EMPTY goes to
    another rank, and every other expert e of the rank keeps TAIL_ROWS[e % 7] rows past a multiple of TAIL_BLOCK
    (all its rows where it has fewer), the slots it gives up, evenly spaced over its slots in token order, going to
    another rank (the off-rank id). Changes ids in place."""
    for expert in range(experts):
        token, slot = torch.where(ids == expert)  # token order
        count = token.numel()
        if expert in TAIL_EMPTY:
            move = count
        else:
            keep = TAIL_ROWS[expert % len(TAIL_ROWS)]
            move = (count - keep) % TAIL_BLOCK if count >= keep else 0
        if move:
            pick = torch.arange(move, device=ids.device) * count // move
            ids[token[pick], slot[pick]] = experts
    return ids


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts  # the rank holds experts 0 .. experts - 1 of the layer's
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    onrank = case["id"].endswith("_onrank")
    hardtail = case["id"].endswith("_hardtail")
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
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    states[spikes[:, None], spike_channels] = (SPIKE_SCALE * scale.median() * spike_sign).expand(spikes.numel(), -1)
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
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * router[hot]
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        router[dead] = 0.0
    if onrank:
        router[:experts] += (ONRANK_SHIFT / COMMON_NORM) * common  # every slot on this rank
    router[:, massive] = 0.0  # the routing does not depend on the massive tokens
    values, ids = route(hidden_states, router, top_k)
    del router
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank
    if case["id"].endswith("_tails"):  # no random number is drawn for it
        ids = set_tails(ids, experts)

    # The massive tokens, the first among the tokens with a slot on the rank; its first on-rank expert gets a super
    # gate of the token's sign, so that some activation passes the float16 range in every draw.
    order = torch.randperm(tokens, generator=generator, device=device)
    on_rank = (ids < experts).any(dim=1)[order]
    if exposed:  # the first among the tokens with an on-rank slot of routing weight EXPOSED_MIN_WEIGHT or more
        on_rank = (torch.where(ids < experts, values, 0.0).amax(dim=1) >= EXPOSED_MIN_WEIGHT)[order]
    first = order[int(on_rank.int().argmax())]
    massive_tokens = torch.cat([first.view(1), order[order != first][:max(1, tokens // MASSIVE_EVERY) - 1]])
    sign_token = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    hidden_states[massive_tokens, massive] = (sign_token * hidden ** 0.5).to(torch.bfloat16)
    expert = ids[first][ids[first] < experts][:1]
    w13[expert, super_unit[expert], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    if exposed:  # cold massive tokens: no random number is drawn for it
        massive_tokens = _exposed_cold(hidden_states, w13, ids, values, order, massive_tokens, massive, super_unit,
                                       experts)

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // QUIET_EVERY)]] *= QUIET_SCALE
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    if hardtail:  # the last 256 tokens' gradient rows 16 times larger; no random number is drawn for it
        token_scale[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    if case["id"].endswith("_tails"):  # each expert's last row in token order 16 times larger; no random number
        flat = torch.where(ids < experts, ids, experts).flatten()
        last = torch.full((experts + 1,), -1, dtype=torch.int64, device=device)
        last.scatter_reduce_(0, flat, torch.arange(flat.numel(), device=device) // top_k, reduce="amax")
        token_scale[last[:experts][last[:experts] >= 0]] *= HARDTAIL_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):  # the coin, drawn last
        grad_out *= TOKEN_SUM_SCALE
    if exposed:  # no random number is drawn for it: the other values are those of the draw without it
        # the massive tokens that meet a positive super gate on the rank (hot) at RMS 2^-20 * MASSIVE_GRAD_SCALE *
        # EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF / w (times the coin's factor), w the token's largest on-rank routing
        # weight (at least EXPOSED_MIN_WEIGHT): a hot token's term in its super unit's column of grad_w2 has about one
        # size in every draw; the others (cold) at an ordinary token's RMS 2^-20; both without the per-token spread and
        # the confident-token factor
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
