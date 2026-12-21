"""Hidden states, expert weights and router decisions of Qwen3-Next-80B-A3B's MoE layer.

hidden_states is normal with each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier channels
at 16 times the median scale, normalized to unit mean square: the post-attention RMS norm's output, with the spread
of a norm weight and a few large channels. Every token also carries a common component of norm 16 along a random
unit vector m (11% of its power), as hidden states share a mean direction.

One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the median scale in
the other tokens, holds +-sqrt(2048) = +-45.25 in it, the value a channel that dominates a token's residual stream
takes after the RMS norm. Each expert has one unit (a "super weight" pair) whose gate and up rows hold +-7 in that
channel, so for a massive token its activation silu(gate) * up reaches about 1.0e5, past the float16 maximum 65504
(bfloat16 and float32 hold it); its w2 column is 2048 times smaller, so that token's output stays O(1).

w13 is normal with standard deviation 1/sqrt(2048) and w2 with 1/sqrt(512), except for two groups of intermediate
units of each expert. 2 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach
|gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is checked deep in both tails; their columns of w2 are
8 times smaller, so they carry a small part of the output's variance instead of most of it. 4 other random units
have gate rows 5 times larger, so their pre-activations spread over SiLU's near tails, its moderate negative tail and
its approach to the identity at |gate| 4 to 7; their columns of w2 are 2 times smaller. The weights are drawn a few
experts at a time, so no float32 copy of a whole stack exists.

The routing is Qwen3NextTopKRouter's, in float64, on the generated hidden states: softmax over the 512 experts'
logits hidden_states @ router.T, the top 10 (largest first), renormalized to sum to one (norm_topk_prob). Each
router row is normal with standard deviation 2/sqrt(2048) orthogonal to m, scaled by exp(0.2 z) per expert, so the
logits have a standard deviation of about 2 and the experts' loads are uneven: on the scored draws without a stress
the busiest expert takes 9% to 20% of the tokens, against a mean of 10 / 512 = 1.95%.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: every hidden state also
carries a shared component 14 u along a random unit vector u, and 4 random experts have router row 0.5 u plus a
quarter of their random row, so their logits are about 7 for every token (and never tied with each other), above
nearly every other expert's: each of the 4 is in nearly every token's top 10 (51.2 times the mean load is the most
possible). Their expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(2048), so
the logits have a standard deviation of about 4, a token's top weight is often tens of times its 10th and the
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below the top 10 of
the other 496 experts' logits, and they receive no row.

Cases whose id ends in "_blocktail" set every expert's row count instead of drawing it from the router: 8 random
experts receive no row and the others a count of 256 q + r rows, r cycling over BLOCKTAIL_RESIDUES across a random
order of the experts (a quarter of them r = 1) and q a random load (one expert also takes the remainder that makes
the counts sum to 10 tokens' worth per token). So an expert's last block of 16 to 256 rows holds 1 row, a few rows or
one row less than a full block. The slots are dealt to the tokens in turn (no token gets an expert twice) and the
tokens shuffled; each token's weights are the softmax of the router's logits over its 10 experts, largest first.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 2
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
NEAR_UNITS = 4
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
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
    """Qwen3NextTopKRouter in float64: (topk_weights, topk_ids), largest weight first, renormalized to sum to one."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        logits = hidden_states[start:start + ROUTER_CHUNK].double() @ router.T
        probs = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
        probs /= probs.sum(dim=-1, keepdim=True)
        value, chosen = torch.topk(probs, top_k, dim=-1)
        weights.append(value / value.sum(dim=-1, keepdim=True))
        ids.append(chosen)
    return torch.cat(weights), torch.cat(ids)


def blocktail_route(hidden_states, router, top_k, generator):
    """A _blocktail case's routing: every expert's row count set to 0 or 256 q + r (see the module docstring)."""
    tokens, device = hidden_states.shape[0], hidden_states.device
    experts = router.shape[0]
    order = torch.randperm(experts, generator=generator, device=device)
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
    counts[filled[0]] += extra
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


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    router_scale = PEAKED_ROUTER_SCALE if case["id"].endswith("_peaked") else ROUTER_SCALE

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
    if collapsed:
        shared = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        states += SHARED_NORM * shared.float()
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign = torch.randint(0, 2, (spikes.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[spikes, massive] = sign.float() * hidden ** 0.5
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large = units[:, :LARGE_UNITS]
    near = units[:, LARGE_UNITS:LARGE_UNITS + NEAR_UNITS]
    super_unit = units[:, LARGE_UNITS + NEAR_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, [(large, GATE_SCALE), (near, NEAR_GATE_SCALE)], 1, generator, device)
    w2 = _stack(experts, hidden, inter, [(large, DOWN_SCALE), (near, NEAR_DOWN_SCALE)], 2, generator, device)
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
        router[hot] = HOT_ROW_NORM * shared + HOT_ROW_SPREAD * router[hot]
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        router[dead] = 0.0
    if case["id"].endswith("_blocktail"):
        values, ids = blocktail_route(hidden_states, router, top_k, generator)
    else:
        values, ids = route(hidden_states, router, top_k)
    del router
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
