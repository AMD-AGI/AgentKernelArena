"""Hidden states, expert weights, local routing and output gradient of one rank of 8-way expert parallelism of
MiMo-V2-Flash's MoE layer: 32 of the 256 routed experts (the rank's experts are the layer's experts 0 to 31).

w13 is normal with standard deviation 1/sqrt(4096) and w2 with 1/sqrt(2048), except
for two groups of intermediate units of each expert. 8 random units (1/256 of them) have gate rows 32 times larger, so
their pre-activations reach |gate| > 88.7, where exp(|gate|) overflows float32, and SiLU and its derivative are checked
deep in both tails; their up rows are 32 times smaller, so that their activations silu(gate) * up, and their columns
of grad_w2 (one column per unit), stay of an ordinary unit's size. 16 other
random units have gate rows 5 times larger, so their pre-activations spread over SiLU's near tails, its moderate
negative tail and its approach to the identity at |gate| 4 to 7; their columns of w2 are 2 times smaller. Each expert
also has one unit (a "super weight" pair) whose gate and up rows hold +-5 in the massive-activation channel (below),
its w2 column 512 times smaller. The weights are drawn a few experts at a time, so no float32 copy of a whole stack
exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 24 along a random unit vector m, as hidden
states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4 random channels, the
same for every spike token, are 16 times the median channel scale, with a fixed sign per channel. One token in 1024
(at least one) is a massive-activation token: one random channel, a quarter of the median scale in the other tokens,
holds +-sqrt(4096) = +-64 in it, so where it meets a positive super gate its activation silu(gate) * up reaches about
1.0e5, past the float16 maximum 65504. The mean direction m has no component in that channel, so outside the
_collapsed cases (whose direction u keeps a random one, below) the super units see it on the massive tokens only. Large
values are token-sparse (the spike tokens) and the channel spread narrow, so that no channel dominates a column of
grad_w13 (one column per channel) over all tokens.

The routing is MiMoV2FlashTopkRouter's, in float64, on the generated hidden states, over all 256 experts of the layer:
sigmoid of the experts' logits hidden_states @ router.T; the correction bias added for the choice only; with
n_group = topk_group = 1 the group step keeps every expert, so the choice is the top 8 biased scores; their unbiased
scores renormalized to sum to one (norm_topk_prob) and multiplied by routed_scaling_factor 1.0 (the config's null).
Each router row is normal with standard deviation 2/sqrt(4096) orthogonal to m, scaled by exp(0.1 z) per expert, plus
-(4/24) m, so the logits have a mean of about -4 and a standard deviation of about 2. The correction bias is normal
with standard deviation 0.01. The rank's local routing keeps every token's 8 slots and weights: a slot whose expert is
on the rank (ids 0 to 31) keeps its id, and a slot whose expert is on another rank gets id 32 (num_experts), the
off-rank id that Transformers' expert-parallel routing gives it. A token has 1 of its 8 experts on the rank on average.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few of the rank's experts: every hidden
state also carries a shared component 20 u along a random unit vector u, and 4 random experts of the rank have router
row 0.25 u. Their logits average about 5 (from about 3.7 to 6.2 over the tokens), so each of the 4 is in every
token's top 8 (32 times the mean load per expert, the most possible), except where a massive-activation token's large
channel lifts another expert's logit past one of theirs.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -11.5 and standard deviation
about 5 (router rows 5/sqrt(4096) orthogonal to m, plus -(11.5/24) m), so a token's top weight is often 5 to 10 times
its 8th and the smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts on the rank that the router never selects: the rank's first 4,
its last 4 and a random run of 8 consecutive ones in between. Their correction bias is -1, which puts their biased
scores below every token's 8th choice, so they receive no row.

Cases whose id ends in "_local" favour the rank: the correction bias of the other ranks' 224 experts is lowered by
LOCAL_SHIFT, so many tokens have most of their 8 slots, and some every slot, on the rank.

Cases whose id ends in "_tails" set the rank's per-expert row counts after the routing, without drawing a random
number: experts 0, 1, 30 and 31 receive no row, and every other expert e of the rank keeps r rows past a multiple of
256, r = 1, 1, 2, 3, 31, 127, 255 for e mod 7 = 0 to 6 (all its rows where it has fewer than r). The slots an expert
gives up, evenly spaced over its slots in token order, take the off-rank id, as if routed to another rank, with their
routing weights; an expert's last slot in token order is never given up. The grad_out rows of the tokens that hold an
expert's last row in token order (where a sort by expert that keeps token order puts its partial last block) are 16
times larger (before the coin).

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss. With probability 1/2 per draw it is 2^12 times larger (2^-8), a token-sum loss's. The choice is drawn last
and consumes the same generator state whatever its outcome, so it changes no other value and no rounding of values in
the normal range. A massive-activation token's row is 2^-17 times smaller, the inverse of its super unit's activation
(about 1.0e5 against about 1 for other tokens), so its terms in grad_w2 (the activation times grad_out) are of an
ordinary token's size. In cases whose id contains "_hardtail" the last 256 tokens' rows are then 16 times larger (a
power of two, drawing no random numbers, so no other element of any draw changes): a kernel that drops a partial last
block of tokens of any size loses that block's 16 times larger share of grad_w13 and grad_topk_weights there, so such a
drop gated on size fails at that size.

Cases whose id ends in "_exposed" give values that hold almost none of an output's energy in the other cases a
measurable share of it, so that grad_w13's and grad_topk_weights' SQNR and grad_w2's row bound see SiLU's near tails,
the gate half of grad_w13 and the massive tokens' activations, and leave some tokens out of the loss. Such a draw is the
draw of its seed without the suffix but for the following. (1) The other tokens' values in the massive channel are 16
times smaller (exactly), so that the super units stay quiet on those tokens although their w2 columns are ordinary here
(6), and no expert's router row reads that channel (its column is zero, so the routing differs from that of the draw
without the suffix for about 1% of the tokens or fewer, and a token's routing does not depend on its massive-channel
value). (2) Four massive tokens' on-rank pairs on distinct experts are exposed: each the largest-weight on-rank pair of
weight 0.05 or more of its token whose expert no earlier pair took, taken from the massive tokens in the order they were
drawn and, while too few, from the other tokens in that order (no spike token), each such token then given +64 in the
massive channel and made a massive token too; each pair's expert gets a super gate of its token's sign, so that the
pair's activation passes the float16 maximum. Then max(1, floor(tokens / 8192)) cold massive tokens are added: the first
other tokens in that order (no spike or massive token) with an on-rank slot of routing weight 0.05 or more whose on-rank
experts' super gates all have one sign, each given 64 of the other sign in the massive channel, so that every super gate
it meets is -320 and its super units' activations and gradients are zero. (3) A massive token that meets a positive
super gate on the rank has its grad_out row scaled to a root mean square of 2^-31 / w (2^-19 / w in a token-sum draw), w
the token's largest on-rank routing weight, at least 0.05, so that its term in its super unit's column of grad_w2 has
about one size in every draw; every other massive token, the cold ones included, has its row scaled to an ordinary
token's root mean square, 2^-20 (2^-8 in a token-sum draw), so that its terms in grad_w13, the massive channel's column
included, and its slots of grad_topk_weights are an ordinary token's; both without the per-token spread. (4) Each
expert's first 10 near-tail units get gate rows c (m / 24) + 0.08 times their drawn rows and up rows u (m / 24) + 0.2
times their drawn rows (hidden_states @ m / 24 is about 1 for every token), so that a unit's gate stays in a narrow band
around c and its up value near u: c = 4.25, 4.75, -4.5, -4.5, -5.5, -5.5, -6.5, -6.5, -7.5 and -7.5, u = 2.0 for the two
positive bands and 11, 24, 56 and 134 for the negative ones (about 0.55 / |silu(c)|, so that their activations are of an
ordinary size); their w2 columns become 7.5 (positive bands) and 2.5 (negative) times an ordinary unit's. (5) The
large-gate units' w2 columns are scaled by 1/8, so that their up rows no longer hold most of
grad_w13. (6) The super units' w2 columns become an ordinary unit's, so that the massive tokens' pairs whose super gate
is positive carry a measurable share of grad_topk_weights, and their gate and up rows keep only their +-5 in the massive
channel, so that a massive token's gate and up values are exactly +-320 and, where its super gate is positive, its
activation exactly +-102400 in every rounding (a rounding of it that implementations make differently would set their
grad_w2 needs). No random number is drawn for (1) to (6). (7) Last, after the coin, a few tokens get an all-zero
grad_out row: tokens left out of the loss (masked prompt tokens, ignore_index labels), whose output gradient is exactly
zero in the last decoder layer, where a token's MoE output reaches the loss only through its own logits; one token in
1024 (at least 2), drawn by a random permutation of the first max(floor(tokens / 2), tokens - 256) tokens, skipping the
massive tokens and the tokens without an on-rank slot (whose rows no pair reads). A kernel that scales each token's
gradient row by its own maximum gives 0 / 0 there.
"""
import torch

EP_SIZE = 8
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 8
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
NEAR_UNITS = 16
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
SUPER_WEIGHT = 5.0
SUPER_DOWN_SCALE = 1.0 / 512.0
WEIGHT_CHUNK = 16
COMMON_NORM = 24.0
LOGIT_MEAN = -4.0
ROUTER_SCALE = 2.0
EXPERT_SPREAD = 0.1
BIAS_STD = 0.01
ROUTED_SCALING_FACTOR = 1.0
HOT_EXPERTS = 4
SHARED_NORM = 20.0
HOT_ROW_NORM = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
DEAD_BIAS = -1.0
PEAKED_LOGIT_MEAN = -11.5
PEAKED_ROUTER_SCALE = 5.0
LOCAL_SHIFT = 0.6
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
MASSIVE_GRAD_SCALE = 2.0 ** -17
HARD_TAIL = 256  # _hardtail cases: the last HARD_TAIL tokens' grad_out rows are HARD_SCALE times larger
HARD_SCALE = 16.0
EXPOSED_MIN_WEIGHT = 0.05  # _exposed cases (below)
EXPOSED_PAIRS = 4
EXPOSED_MASSIVE_RMS = 2.0 ** -31  # times 1 / w, w the massive token's largest on-rank routing weight
EXPOSED_SPREAD = 0.08
EXPOSED_UP_SPREAD = 0.2
EXPOSED_CENTRES = (4.25, 4.75, -4.5, -4.5, -5.5, -5.5, -6.5, -6.5, -7.5, -7.5)  # the first 10 near-tail units' bands
EXPOSED_UP = (2.0, 2.0, 11.0, 11.0, 24.0, 24.0, 56.0, 56.0, 134.0, 134.0)
EXPOSED_DOWN = (15.0, 15.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0)  # w2 columns drawn at 1/2: 7.5x and 2.5x ordinary
EXPOSED_LARGE_DOWN = 1.0 / 8.0  # the large-gate units' w2 columns in _exposed cases
EXPOSED_QUIET_CHANNEL = 1.0 / 16.0  # the other tokens' massive-channel values, so that the super units stay quiet there
EXPOSED_SUPER_DOWN = 512.0  # the super units' w2 columns, drawn at 1/512, become an ordinary unit's
TAIL_BLOCK = 256  # _tails cases: rows past a multiple of TAIL_BLOCK kept by each expert of the rank
TAIL_ROWS = (1, 1, 2, 3, 31, 127, 255)  # by the expert's id modulo 7
TAIL_EMPTY = (0, 1, 30, 31)  # experts left without rows
TAIL_SCALE = 16.0  # _tails cases: the grad_out rows of the tokens holding an expert's last row
COLD_EVERY = 8192  # _exposed cases: cold massive tokens added (no positive super gate on the rank)
COLD_MIN = 1
ZERO_EVERY = 1024  # _exposed cases: tokens left out of the loss (all-zero grad_out rows)
ZERO_MIN = 2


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


def route(hidden_states, router, bias, top_k):
    """MiMoV2FlashTopkRouter in float64 (one group): (topk_weights, topk_ids) over every expert of the layer, the
    weights scaled by routed_scaling_factor."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = torch.sigmoid(hidden_states[start:start + ROUTER_CHUNK].double() @ router.T)
        chosen = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False)[1]
        value = scores.gather(1, chosen)
        value = value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        weights.append(value)
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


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
    peaked = case["id"].endswith("_peaked")
    local = case["id"].endswith("_local")
    exposed = case["id"].endswith("_exposed")
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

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
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        states += SHARED_NORM * shared.float()
    spike_sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_EVERY)]
    states[spikes[:, None], spike_channels] = (SPIKE_SCALE * scale.median() * spike_sign).expand(spikes.numel(), -1)
    massive_order = torch.randperm(tokens, generator=generator, device=device)
    massive_tokens = massive_order[:max(1, tokens // MASSIVE_EVERY)]
    sign = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[massive_tokens, massive] = sign.float() * hidden ** 0.5
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    super_unit = units[:, LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (inter + large, UP_SCALE), (near, NEAR_GATE_SCALE)],
                 1, generator, device)
    w2 = _stack(experts, hidden, inter, [(near, NEAR_DOWN_SCALE)], 2, generator, device)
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
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(layer_experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = HOT_ROW_NORM * shared
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
    if local:
        bias[experts:] -= LOCAL_SHIFT
    if exposed:  # the other tokens' massive-channel values 16 times smaller (exact); no expert's router row reads it
        quiet = torch.ones(tokens, dtype=torch.bool, device=device)
        quiet[massive_tokens] = False
        hidden_states[quiet, massive] *= EXPOSED_QUIET_CHANNEL
        router[:, massive] = 0.0
    values, ids = route(hidden_states, router, bias, top_k)
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank
    if case["id"].endswith("_tails"):  # no random number is drawn for it
        ids = set_tails(ids, experts)
    if exposed:
        # EXPOSED_PAIRS massive tokens' on-rank pairs on distinct experts, each its token's largest-weight on-rank pair
        # of weight EXPOSED_MIN_WEIGHT or more whose expert no earlier pair took; taken from the massive tokens in the
        # order they were drawn, then, while too few, from the other tokens in that order (no spike token), each then
        # given +64 in the massive channel (the router reads none of it, so its routing stays). Each pair's expert gets
        # a super gate of its token's sign. No random number is drawn.
        spike_set = set(spikes.tolist())
        exposed_pairs, taken = [], set()
        drawn = massive_tokens.numel()
        for position, token in enumerate(massive_order.tolist()):
            if len(exposed_pairs) == EXPOSED_PAIRS:
                break
            if position >= drawn and token in spike_set:
                continue
            weight = torch.where(ids[token] < experts, values[token], 0.0)
            weight = torch.where(torch.isin(ids[token], ids.new_tensor(sorted(taken) or [-1])), 0.0, weight)
            if float(weight.max()) < EXPOSED_MIN_WEIGHT:
                continue
            if position >= drawn:  # an added massive token
                hidden_states[token, massive] = hidden ** 0.5
                massive_tokens = torch.cat([massive_tokens, massive_tokens.new_tensor([token])])
            expert = int(ids[token, int(weight.argmax())])
            taken.add(expert)
            exposed_pairs.append((token, expert))
        if len(exposed_pairs) < EXPOSED_PAIRS:
            raise RuntimeError("too few tokens keep an on-rank slot of routing weight 0.05 or more as massive tokens")
        # the super gates' signs as set below (each exposed pair's expert takes its token's sign)
        gate_sign = w13[rows, super_unit, massive].float().sign()
        for token, expert in exposed_pairs:
            gate_sign[expert] = hidden_states[token, massive].float().sign()
        # max(COLD_MIN, tokens // COLD_EVERY) cold massive tokens added: the first other tokens in the drawn order (no
        # spike token, no massive token) with an on-rank slot of routing weight EXPOSED_MIN_WEIGHT or more whose
        # on-rank experts' super gates all have one sign, each given 64 of the other sign in the massive channel (its
        # routing stays): it meets no positive super gate, so its super units' activations and gradients are zero.
        # No random number is drawn.
        cold_count, cold = max(COLD_MIN, tokens // COLD_EVERY), []
        taken_tokens = set(massive_tokens.tolist())
        for token in massive_order[drawn:].tolist():
            if len(cold) == cold_count:
                break
            if token in spike_set or token in taken_tokens:
                continue
            on_rank = ids[token] < experts
            if float(torch.where(on_rank, values[token], 0.0).max()) < EXPOSED_MIN_WEIGHT:
                continue
            signs = gate_sign[ids[token][on_rank]]
            if bool((signs != signs[0]).any()):
                continue
            hidden_states[token, massive] = -signs[0] * hidden ** 0.5
            cold.append(token)
        if len(cold) < cold_count:
            raise RuntimeError("too few tokens meet no positive super gate on the rank as massive tokens")
        massive_tokens = torch.cat([massive_tokens, massive_tokens.new_tensor(cold)])
    del router

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    if case["id"].endswith("_tails"):  # each expert's last row in token order 16 times larger; no random number
        flat = ids.flatten().long()
        last = torch.full((experts + 1,), -1, dtype=torch.int64, device=device)
        last.scatter_reduce_(0, flat, torch.arange(flat.numel(), device=device) // top_k, reduce="amax")
        token_scale[last[:experts][last[:experts] >= 0]] *= TAIL_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    token_sum = bool(torch.rand(1, generator=generator, device=device) < 0.5)
    if token_sum:
        grad_out *= TOKEN_SUM_SCALE
    if "_hardtail" in case["id"]:
        grad_out[-HARD_TAIL:] *= HARD_SCALE  # after the last random draw: no other element changes
    if exposed:  # after every other draw: the values below change, every other element is as without the suffix
        # each exposed pair's super gate takes its massive token's sign, so that its activation passes float16's range
        for token, expert in exposed_pairs:
            sign_token = hidden_states[token, massive].float().sign()
            w13[expert, super_unit[expert], massive] = (SUPER_WEIGHT * sign_token).to(torch.bfloat16)
        # the massive tokens that meet a positive super gate on the rank (hot) at RMS 2^-31 / w, w the token's largest
        # on-rank routing weight (at least EXPOSED_MIN_WEIGHT), the others (cold) at an ordinary token's RMS 2^-20 (2^12
        # times more in a token-sum draw), without the per-token spread
        on_rank = ids[massive_tokens] < experts
        token_sign = hidden_states[massive_tokens, massive].float().sign().unsqueeze(1)
        hot = (on_rank & (gate_sign[ids[massive_tokens].clamp(max=experts - 1)] * token_sign > 0)).any(dim=1)
        weight = torch.where(on_rank, values[massive_tokens], 0.0).amax(dim=1)
        weight = weight.clamp(min=EXPOSED_MIN_WEIGHT).float()
        target = torch.where(hot, EXPOSED_MASSIVE_RMS / weight, GRAD_RMS).unsqueeze(1)
        target = target * (TOKEN_SUM_SCALE if token_sum else 1.0)
        grad_out[massive_tokens] *= target / grad_out[massive_tokens].square().mean(dim=1, keepdim=True).sqrt()
        rows = torch.arange(experts, device=device)[:, None]
        mean = common.float() / COMMON_NORM  # hidden_states @ mean is about 1 for every token
        band = near[:, :len(EXPOSED_CENTRES)]
        centre = torch.tensor(EXPOSED_CENTRES, device=device)[None, :, None]
        w13[rows, band] = (centre * mean + EXPOSED_SPREAD * w13[rows, band].float()).to(torch.bfloat16)
        up = torch.tensor(EXPOSED_UP, device=device)[None, :, None]
        w13[rows, inter + band] = (up * mean + EXPOSED_UP_SPREAD * w13[rows, inter + band].float()).to(torch.bfloat16)
        down = torch.tensor(EXPOSED_DOWN, device=device)[None, :, None]
        w2[rows, :, band] = (down * w2[rows, :, band].float()).to(torch.bfloat16)
        w2[rows, :, large] = (EXPOSED_LARGE_DOWN * w2[rows, :, large].float()).to(torch.bfloat16)
        w2[rows[:, 0], :, super_unit] = (EXPOSED_SUPER_DOWN * w2[rows[:, 0], :, super_unit].float()).to(torch.bfloat16)
        # the super units' gate and up rows keep only their +-5 in the massive channel, so that a massive token's gate
        # and up are exactly +-320 and its activation exactly +-102400 in every implementation's rounding
        for half in (super_unit, inter + super_unit):
            kept = w13[rows[:, 0], half, massive].clone()
            w13[rows[:, 0], half] = 0.0
            w13[rows[:, 0], half, massive] = kept
        # tokens left out of the loss, drawn last: zero rows among the first max(tokens // 2, tokens - 256) tokens,
        # never a massive token, only tokens with an on-rank slot (whose rows some pair reads)
        pool = torch.randperm(max(tokens // 2, tokens - HARD_TAIL), generator=generator, device=device)
        pool = pool[~torch.isin(pool, massive_tokens) & (ids[pool] < experts).any(dim=1)]  # tokens with an on-rank slot
        grad_out[pool[:max(ZERO_MIN, tokens // ZERO_EVERY)]] = 0.0
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
