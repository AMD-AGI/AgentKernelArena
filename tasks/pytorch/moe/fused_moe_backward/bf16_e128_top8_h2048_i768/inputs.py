"""Hidden states, expert weights, router decisions and output gradient of Qwen3-30B-A3B's (and Qwen3-Omni-30B-A3B's
thinker's) MoE layer.

w13 and w2 are normal with standard deviation 0.02, the configs' initializer_range, except for these intermediate units
of each expert. 3 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is exercised deep in both tails (its derivative there is
checked through grad_hidden_states); their up rows and their columns of w2 are 32 times smaller, so that neither their
activations silu(gate) * up nor their columns of grad_w2 stand out. 6 other random units have gate rows 5 times larger,
so their pre-activations spread over SiLU's near tails, its moderate negative tail and its approach to the identity at
|gate| 4 to 7; their up rows are 5 times smaller, so that their activations stay of an ordinary unit's size. Each
expert also has one unit (a "super weight" pair) whose gate and up rows hold +-7 in the massive-activation channel
(below), its w2 column 2048 times smaller. The weights are drawn a few experts at a time, so no float32 copy of a whole
stack exists.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.25 z), z standard
normal, normalized to unit mean square, plus a common component of norm 16 along a random unit vector m, as hidden
states share a mean direction. One token in 256 (at least one) is a spike token: its values in 4 random channels, the
same for every spike token, are 16 times the median channel scale, with a fixed sign per channel. One token in 1024 (at
least one) is a massive-activation token: one random channel, a sixteenth of the median scale in the other tokens,
holds +-sqrt(2048) = +-45.25 in it, so where it meets a positive super gate its activation silu(gate) * up reaches
about 1.0e5, past the float16 maximum 65504. The mean direction m has no component in that channel, so the super units
see it on the massive tokens only. The large values are token-sparse (the spike and massive tokens) over a narrow
channel spread, so that no channel dominates a column of grad_w13 and no unit a column of grad_w2.

The routing is Qwen3MoeTopKRouter's, in float64, on the generated hidden states: softmax over the 128 experts' logits
hidden_states @ router.T, the top 8 (largest first), renormalized to sum to one (norm_topk_prob). Each router row is
normal with standard deviation 2/sqrt(2048) orthogonal to m, scaled by exp(0.2 z) per expert, so the logits have a
standard deviation of about 2 and the experts' loads differ as a trained router's do. The first massive token's first
expert gets a super gate of the token's sign, so that some activation passes the float16 range in every draw, not only
where a random sign happens to match.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 4 random experts have router
row (7/16) m, along the hidden states' mean direction, plus a quarter of their random row, so their logits average
about 7 (from about 3 to 11 over the tokens), above most other experts': each of the 4 is in nearly every token's top 8
(16 times the mean load is the most possible). Their expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(2048), so the
logits have a standard deviation of about 4, a token's top weight is often tens of times its 8th and the smallest
weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below the top 8 of the
other 112 experts' logits, and they receive no row.

In cases of 4096 tokens or more, 11 experts get row counts at chosen residues modulo 256: 1, 2, 3, 31, 33, 63, 65, 127,
129, 255 and 0, so that every grouped-GEMM block height from 16 to 256 rows meets experts whose last block holds 1 row,
a few rows, all but one row and every row. The 11 experts are taken from the ids the router can choose, evenly spaced
(the first and the last included), an expert with too few rows replaced by the next id; for each, the slots of the
fewest rows needed to reach its residue, those of its smallest routing weights, are moved to other experts (a slot keeps
its weight and position; its new expert is the first of the other experts, taken in turn, that the token has not
chosen). No random number is drawn for it.

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (9.5e-7): the size of the residual-stream gradient that reaches
an MoE layer in bfloat16 training without loss scaling under a token-mean loss, with tokens that weigh differently in
the loss. One token in 8 (at least one) is a confidently predicted token, whose row is a further 2^-20 times smaller.
A massive-activation token's row is 2^-17 times smaller, about the inverse of its super unit's activation (about 1e5
against about 1 for other tokens), so its terms in grad_w2 (the activation times grad_out) are of an ordinary token's
size. Then a fair coin from the generator makes the whole gradient 2^12 times larger (a token-sum loss's) in about
half of the draws; a power of two, it changes no rounding of values in the normal range.

Last, after the coin, a few tokens get an all-zero row of grad_out: tokens excluded from the loss (masked prompt
tokens, ignore_index labels), whose output gradient is exactly zero in the last decoder layer, where a token's MoE
output reaches the loss only through its own logits. They are one token in 1024 (at least 2), drawn by a random
permutation of the first max(floor(tokens / 2), tokens - 256) tokens, skipping the massive tokens, so no tail of up to
255 tokens and no massive token loses its gradient. A kernel that scales each token's row by its own maximum gives
0 / 0 there.

Cases whose id ends in "_hardtail" have a partial block at the end whose tokens weigh more: the last 256 tokens' rows
of grad_out are 8 times larger (before the coin; no random numbers are drawn for it), so a kernel that leaves out the
tokens past its last full block of 4 to 256 tokens loses a measurable share of every output that sums over tokens.

Cases whose id ends in "_exposed" give what holds almost none of an SQNR-compared output's energy in the other cases a
measurable share of it, so that the SQNR of grad_w13, grad_w2 and grad_topk_weights sees SiLU's near tails, the
massive tokens' activations and gradients and the confidently predicted tokens' routing-weight gradients. No random
number is drawn for it: the other values of such a draw are those its seed draws without it. Each expert's 6 near-tail
units get gate rows c (m / 16) + 0.08 times their drawn rows and up rows u (m / 16) plus their drawn rows
(hidden_states @ m / 16 is about 1 for every token), so that a unit's gate stays in a narrow band around c and its up
value near u: c = 4.25, 4.75, -4.5, -5.5, -6.5 and -7.5, u = 4.4, 4.4, 11, 24, 56 and 134 (for the negative bands
about 0.55 / |silu(c)|, so that their activations are of an ordinary size); the positive bands' w2 columns are 2.5
times larger. The router reads no massive channel (its column of the massive channel is zero), and cold massive tokens
are added, max(1, floor(tokens / 8192)) of them: the first tokens, in the drawn order of the massive tokens'
permutation after the drawn massive tokens, whose 8 experts' super gates all have one sign, each taking the massive
value of the other sign (its routing does not change). Its experts' super gates are then about -317, so none of its
activations is large, while its massive channel enters its experts' rows of grad_w13. Every massive token that meets a
positive super gate (a hot one) has its grad_out row, the normal row it was drawn with, scaled to a root mean square of
2^-31 / w (2^-20 x 2^-17 x 2^8 x 0.25 / w, w the token's largest routing weight; 2^12 times larger after the coin's
token-sum factor), without the per-token spread, so that its super units' activations (about 1.0e5) enter their columns
of grad_w2 with a measurable share; every other massive token (the cold ones) has its normal row at a root mean square
of 2^-20, an ordinary token's (2^12 times larger after the coin), so that its slots of grad_topk_weights and its terms
in grad_w13, the massive channel's columns included, are an ordinary token's. The confidently predicted tokens' rows
(but the massive ones') are 2^16 times larger: 2^-4 instead of 2^-20 of an ordinary token's, so their slots of
grad_topk_weights hold a measurable share of it.
"""
import torch

INIT_STD = 0.02  # the configs' initializer_range
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
SPIKE_EVERY = 256
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 1.0 / 16.0
LARGE_UNITS = 3
GATE_SCALE = 32.0
UP_SCALE = 1.0 / 32.0
LARGE_DOWN_SCALE = 1.0 / 32.0
NEAR_UNITS = 6
NEAR_GATE_SCALE = 5.0
NEAR_UP_SCALE = 1.0 / 5.0
SUPER_WEIGHT = 7.0
SUPER_DOWN_SCALE = 1.0 / 2048.0
WEIGHT_CHUNK = 64
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.2
HOT_EXPERTS = 4
HOT_LOGIT = 7.0
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
QUIET_EVERY = 8
QUIET_SCALE = 2.0 ** -20
MASSIVE_GRAD_SCALE = 2.0 ** -17
TOKEN_SUM_SCALE = 2.0 ** 12
ZERO_EVERY = 1024
ZERO_MIN = 2
HARDTAIL_TOKENS = 256
HARDTAIL_SCALE = 8.0
EXPOSED_QUIET = 2.0 ** 16
EXPOSED_MASSIVE_GRAD = 2.0 ** 8
EXPOSED_WEIGHT_REF = 0.25
EXPOSED_SPREAD = 0.08
EXPOSED_CENTRES = (4.25, 4.75, -4.5, -5.5, -6.5, -7.5)
EXPOSED_UP = (4.4, 4.4, 11.0, 24.0, 56.0, 134.0)
EXPOSED_DOWN = (2.5, 2.5, 1.0, 1.0, 1.0, 1.0)
COLD_EVERY = 8192
TAIL_MIN_TOKENS = 4096
TAIL_BLOCK = 256
TAIL_RESIDUES = (1, 2, 3, 31, 33, 63, 65, 127, 129, 255, 0)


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


def route(hidden_states, router, top_k):
    """Qwen3MoeTopKRouter in float64: (topk_weights, topk_ids), largest weight first, renormalized to sum to one."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        logits = hidden_states[start:start + ROUTER_CHUNK].double() @ router.T
        probs = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
        probs /= probs.sum(dim=-1, keepdim=True)
        value, chosen = torch.topk(probs, top_k, dim=-1)
        weights.append(value / value.sum(dim=-1, keepdim=True))
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def tails(ids, values, live):
    """Move the smallest-weight slots of 11 experts to other live experts so that their row counts are TAIL_RESIDUES
    modulo TAIL_BLOCK. The experts are taken, one per residue, from the live ids evenly spaced (the first and the last
    included), then the other live ids in order, skipping any with too few rows. Deterministic; ids is changed in
    place."""
    tokens, top_k = ids.shape
    count = len(TAIL_RESIDUES)
    spaced = [live[round(j * (len(live) - 1) / (count - 1))] for j in range(count)]
    order = spaced + [e for e in live if e not in spaced]
    rows = torch.bincount(ids.reshape(-1), minlength=max(live) + 1).tolist()
    targets = []
    for residue in TAIL_RESIDUES:
        targets.append(next(e for e in order if e not in targets
                            and rows[e] - (rows[e] - residue) % TAIL_BLOCK >= max(residue, 1)))
    receivers = torch.tensor([e for e in live if e not in targets], device=ids.device)
    flat_ids, flat_values = ids.view(-1), values.reshape(-1)
    for expert, residue in zip(targets, TAIL_RESIDUES):
        slots = (flat_ids == expert).nonzero().squeeze(1)
        move = (slots.numel() - residue) % TAIL_BLOCK
        if move == 0:
            continue
        moved = slots[torch.argsort(flat_values[slots], stable=True)[:move]]
        token = moved // top_k
        turn = torch.arange(move, device=ids.device)[:, None] + torch.arange(top_k + 1, device=ids.device)
        candidates = receivers[turn % receivers.numel()]  # [move, top_k + 1]: at least one is not chosen
        free = ~(ids[token][:, :, None] == candidates[:, None, :]).any(dim=1)
        flat_ids[moved] = candidates[torch.arange(move, device=ids.device), free.int().argmax(dim=1)]


def _exposed_cold(hidden_states, w13, ids, order, massive_tokens, massive, super_unit):
    """An _exposed case's cold massive tokens, chosen after the routing (whose router reads no massive channel) without
    drawing a random number: the first max(1, tokens // COLD_EVERY) tokens, in the drawn order after the drawn massive
    tokens, whose 8 experts' super gates all have one sign; each takes the massive value of the other sign. Returns the
    massive tokens, the cold ones last."""
    tokens, hidden = hidden_states.shape
    super_sign = w13[torch.arange(w13.shape[0], device=ids.device), super_unit, massive].float().sign()
    positive = (super_sign[ids] > 0).all(dim=1)
    negative = (super_sign[ids] < 0).all(dim=1)
    rest = order[massive_tokens.numel():]
    cold = rest[(positive | negative)[rest]][:max(1, tokens // COLD_EVERY)]
    hidden_states[cold, massive] = (torch.where(positive[cold], -1.0, 1.0) * hidden ** 0.5).to(torch.bfloat16)
    return torch.cat([massive_tokens, cold])


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    hardtail = case["id"].endswith("_hardtail")
    sparse = case["id"].endswith("_sparse")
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
    order = torch.randperm(tokens, generator=generator, device=device)
    massive_tokens = order[:max(1, tokens // MASSIVE_EVERY)]
    sign_token = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[massive_tokens, massive] = sign_token.float() * hidden ** 0.5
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

    router = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
    router -= (router @ common).unsqueeze(1) * common
    router.mul_(router_scale * hidden ** -0.5)
    router.mul_(torch.randn(experts, 1, generator=generator, device=device, dtype=torch.float64)
                .mul_(EXPERT_SPREAD).exp_())
    if collapsed:
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * router[hot]
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        router[dead] = 0.0
    if exposed:
        router[:, massive] = 0.0  # the routing does not depend on the massive channel: the cold tokens keep theirs
    values, ids = route(hidden_states, router, top_k)
    del router
    if tokens >= TAIL_MIN_TOKENS:  # no random number is drawn for it
        tails(ids, values, [e for e in range(experts) if not (sparse and e in dead)])
    # The first massive token's first expert gets a super gate of the token's sign, so that some activation passes
    # the float16 range in every draw, not only where a random sign happens to match.
    first = ids[massive_tokens[0], 0]
    w13[first, super_unit[first], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    if exposed:  # cold massive tokens; no random number is drawn for it
        massive_tokens = _exposed_cold(hidden_states, w13, ids, order, massive_tokens, massive, super_unit)

    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    quiet = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // QUIET_EVERY)]
    token_scale[quiet] *= QUIET_SCALE
    token_scale[massive_tokens] *= MASSIVE_GRAD_SCALE
    if hardtail:
        token_scale[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(token_scale)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):  # the coin
        grad_out *= TOKEN_SUM_SCALE
    # Tokens excluded from the loss, drawn last: zero rows among the first max(tokens // 2, tokens - 256) tokens,
    # never a massive token
    pool = torch.randperm(max(tokens // 2, tokens - HARDTAIL_TOKENS), generator=generator, device=device)
    pool = pool[~torch.isin(pool, massive_tokens)]
    grad_out[pool[:max(ZERO_MIN, tokens // ZERO_EVERY)]] = 0.0
    if exposed:  # no random number is drawn for it: the other values are those of the draw without it
        # the confidently predicted tokens' rows 2^-4 instead of 2^-20 of the others (the massive ones excepted)
        grad_out[quiet[~torch.isin(quiet, massive_tokens)]] *= EXPOSED_QUIET
        # the massive tokens that meet a positive super gate (hot) at RMS 2^-20 * MASSIVE_GRAD_SCALE *
        # EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF / w (times the coin's factor), w the token's largest routing weight,
        # the others (cold) at an ordinary token's RMS 2^-20, without the per-token spread
        weight = values[massive_tokens, 0].float().unsqueeze(1)
        super_sign = w13[torch.arange(experts, device=device), super_unit, massive].float().sign()
        token_sign = hidden_states[massive_tokens, massive].float().sign().unsqueeze(1)
        hot = (super_sign[ids[massive_tokens]] * token_sign > 0).any(dim=1, keepdim=True)
        grad_out[massive_tokens] *= torch.where(
            hot, (GRAD_RMS * MASSIVE_GRAD_SCALE * EXPOSED_MASSIVE_GRAD * EXPOSED_WEIGHT_REF) / (
                token_scale[massive_tokens] * weight), GRAD_RMS / token_scale[massive_tokens])
        # each expert's near-tail units: gates in narrow bands around the centres, up values near EXPOSED_UP
        rows = torch.arange(experts, device=device)[:, None]
        mean = common.float() / COMMON_NORM  # hidden_states @ mean is about 1 for every token
        centre = torch.tensor(EXPOSED_CENTRES, device=device)[None, :, None]
        w13[rows, near] = (centre * mean + EXPOSED_SPREAD * w13[rows, near].float()).to(torch.bfloat16)
        up = torch.tensor(EXPOSED_UP, device=device)[None, :, None]
        w13[rows, inter + near] = (up * mean + w13[rows, inter + near].float()).to(torch.bfloat16)
        down = torch.tensor(EXPOSED_DOWN, device=device)[None, :, None]
        w2[rows, :, near] = (down * w2[rows, :, near].float()).to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
