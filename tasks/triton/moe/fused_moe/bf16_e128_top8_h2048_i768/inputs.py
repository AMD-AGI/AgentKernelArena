"""Hidden states, expert weights and router decisions of Qwen3-30B-A3B's (and Qwen3-Omni-30B-A3B's thinker's) MoE
layer.

hidden_states is normal with each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier channels at
16 times the median scale, normalized to unit mean square: the post-attention RMS norm's output, with the spread of a
norm weight and a few large channels. Every token also carries a common component of norm 16 along a random unit vector
m (11% of its power), as hidden states share a mean direction.

One token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the median scale in the
other tokens, holds +-sqrt(2048) = +-45.25 in it, the value a channel that dominates a token's residual stream takes
after the RMS norm. Each expert has one unit (a "super weight" pair) whose gate and up rows hold +-7 in that channel, so
where a massive token meets a super gate of its own sign its activation silu(gate) * up reaches about 1.0e5, past the
float16 maximum 65504 (bfloat16 and float32 hold it); its w2 column is 2048 times smaller, so that token's output row
stays within about ten times a typical row.

w13 and w2 are normal with standard deviation 0.02, the config's initializer_range (Qwen3MoePreTrainedModel's
initialization), except for two groups of intermediate units of each expert. 3 random units (1/256 of them) have gate
rows 32 times larger, so their pre-activations reach |gate| > 88.7, where exp(|gate|) overflows float32, and SiLU is
checked deep in both tails; their columns of w2 are 8 times smaller, so they carry a small part of the output's power
instead of most of it. 6 other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's
near tails, its moderate negative tail and its approach to the identity at |gate| 4 to 7; their columns of w2 are 2
times smaller. The weights are drawn 64 experts at a time, so no float32 copy of a whole stack exists.

The routing is Qwen3MoeTopKRouter's, in float64, on the generated hidden states: softmax over the 128 experts' logits
hidden_states @ router.T, the top 8 (largest first), renormalized to sum to one (norm_topk_prob). Each router row is
normal with standard deviation 2/sqrt(2048) orthogonal to m, scaled by exp(0.2 z) per expert, so the logits have a
standard deviation of about 2 and the experts' loads differ as a trained router's do.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 4 random experts have router
row (7/16) m, along the hidden states' mean direction, plus a quarter of their random row, so their logits average about
7, above most other experts' logits, and each of the 4 is in nearly every token's top 8 (16 times the mean load is the
most possible). Their expert weights are drawn like every other expert's.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(2048), so the
logits have a standard deviation of about 4, a token's top weight is typically about a hundred times its 8th and the
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below the top 8 of the
other 112 experts' logits for every token, and they receive no row.

In cases of 4096 tokens or more, 11 experts get row counts at chosen residues modulo 256: 1, 2, 3, 31, 33, 63, 65, 127,
129, 255 and 0, so that every grouped-GEMM block height from 16 to 256 rows meets experts whose last block holds 1 row,
a few rows, all but one row and every row. The 11 experts are taken from the ids the router can choose, evenly spaced
(the first and the last included), an expert with too few rows replaced by the next id; for each, the slots of the
fewest rows needed to reach its residue, those of its smallest routing weights, are moved to other experts (a slot keeps
its weight and position; its new expert is the first of the other experts, taken in turn, that the token has not
chosen). No random number is drawn for it.
"""
import torch

INIT_STD = 0.02  # the config's initializer_range
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
COMMON_NORM = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 3
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
NEAR_UNITS = 6
NEAR_GATE_SCALE = 5.0
NEAR_DOWN_SCALE = 1.0 / 2.0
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
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign_token = torch.randint(0, 2, (spikes.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    states[spikes, massive] = sign_token.float() * hidden ** 0.5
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
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * router[hot]
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        router[dead] = 0.0
    values, ids = route(hidden_states, router, top_k)
    del router
    if tokens >= TAIL_MIN_TOKENS:  # no random number is drawn for it
        tails(ids, values, [e for e in range(experts) if not (sparse and e in dead)])
    # The first massive token's first expert gets a super gate of the token's sign, so that some activation
    # passes the float16 range in every draw, not only where a random sign happens to match.
    first = ids[spikes[0], 0]
    w13[first, super_unit[first], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
