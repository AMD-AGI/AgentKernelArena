"""Hidden states, expert weights and router decisions of MiMo-V2-Flash's MoE layer.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale, normalized to unit mean square. Every token
also carries a common component of norm 24 along a random unit vector m, as hidden states share a mean direction. One
token in 1024 (at least one) is a massive-activation token: one random channel, a quarter of the median scale in the
other tokens, holds +-sqrt(4096) = +-64 in it, the value a channel that dominates a token's residual stream takes
after the RMS norm.

w13 is normal with standard deviation 1/sqrt(4096) and w2 with 1/sqrt(2048), except for three groups of intermediate
units of each expert. 8 random units have gate rows 32 times larger, so their pre-activations pass |gate| > 88.7,
where exp(|gate|) overflows float32, and SiLU is checked deep in both tails; their w2 columns are 8 times smaller. 16
other random units have gate rows 5 times larger, so their pre-activations spread over SiLU's near tails, its
moderate negative tail and its approach to the identity at |gate| 4 to 7; their w2 columns are 2 times smaller. One
more unit (a "super weight" pair) has gate and up rows holding +-5 in the massive channel, so where a massive token
meets a super gate of its own sign its activation silu(gate) * up is about 1.0e5, past the float16 maximum 65504;
its w2 column is 512 times smaller. The first massive token's first expert gets a super gate of that token's sign,
so every draw has such an activation. The weights are drawn 16 experts at a time, so no float32 copy of a whole
stack exists.

The routing is MiMoV2FlashTopkRouter's, in float64, on the generated hidden states: sigmoid of the 256 experts'
logits hidden_states @ router.T; the correction bias added for the choice only; with n_group = topk_group = 1 the
group step keeps every expert, so the choice is the top 8 biased scores; their unbiased scores renormalized to sum to
one (norm_topk_prob) and multiplied by routed_scaling_factor 1.0 (the config's null), listed largest weight first.
Each router row is normal with standard deviation 2/sqrt(4096) orthogonal to m, scaled by exp(0.1 z) per expert,
plus -(4/24) m, so the logits have a mean of about -4 and a standard deviation of about 2: most sigmoid scores are
small, and the experts' loads differ as a trained router's do. The correction bias is normal with standard deviation
0.01.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: 4 random experts have
router row (6/24) m, along the hidden states' mean direction, plus a quarter of their random row, so their logits
are about 6 for every token: each is in nearly every token's top 8. Their expert weights are drawn like every other
expert's.

Cases whose id ends in "_peaked" model a more confident router: logits of mean about -11.5 and standard deviation
about 5 (router rows 5/sqrt(4096) orthogonal to m, plus -(11.5/24) m), so a token's top weight is often several
times its 8th and the smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their correction bias is -1, which keeps their biased scores below
every token's 8th largest among the other experts, so they receive no row.

Cases whose id ends in "_tails" set every expert's row count, after the default router's draw and without drawing a
random number: experts 0, 1, 126-129, 254 and 255 receive no row, 8 sink experts (2-5 and 250-253) take any number,
and every other expert e keeps r rows past a multiple of 256, r = 1, 1, 2, 3, 31, 127, 255 for e mod 7 = 0 to 6 (all
its rows where it has fewer than r). The empty experts go first, then the others in id order; each moves the slots it
gives up, evenly spaced over its slots in token order (never its last one) among those whose token has a sink it does
not use, with their routing weights, to the first such sink. A token's ids stay distinct and its weights unchanged.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 0.25
LARGE_UNITS = 8
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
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
HOT_LOGIT = 6.0
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
DEAD_BIAS = -1.0
PEAKED_LOGIT_MEAN = -11.5
PEAKED_ROUTER_SCALE = 5.0
TAIL_BLOCK = 256
TAIL_ROWS = (1, 1, 2, 3, 31, 127, 255)  # rows past a multiple of TAIL_BLOCK, by expert id modulo 7
TAIL_EMPTY = (0, 1, 126, 127, 128, 129, 254, 255)
TAIL_SINKS = (2, 3, 4, 5, 250, 251, 252, 253)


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
    """MiMoV2FlashTopkRouter in float64 (one group): (topk_weights, topk_ids), the weights scaled by
    routed_scaling_factor, largest weight first."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        scores = torch.sigmoid(hidden_states[start:start + ROUTER_CHUNK].double() @ router.T)
        chosen = torch.topk(scores + bias, k=top_k, dim=-1, sorted=True)[1]
        value = scores.gather(1, chosen)
        value = value / (value.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        value, order = torch.sort(value, dim=-1, descending=True, stable=True)
        weights.append(value)
        ids.append(chosen.gather(1, order))
    return torch.cat(weights), torch.cat(ids)


def set_tails(ids, experts):
    """A _tails case's row counts (no random number is drawn): see the module docstring. Changes ids in place."""
    sinks = torch.tensor(TAIL_SINKS, device=ids.device)
    others = [e for e in range(experts) if e not in TAIL_EMPTY and e not in TAIL_SINKS]
    for expert in list(TAIL_EMPTY) + others:
        token, slot = torch.where(ids == expert)  # token order
        count = token.numel()
        if expert in TAIL_EMPTY:
            move = count
        else:
            keep = TAIL_ROWS[expert % len(TAIL_ROWS)]
            move = (count - keep) % TAIL_BLOCK if count >= keep else 0
        if move == 0:
            continue
        used = (ids[token].unsqueeze(-1) == sinks).any(dim=1)  # [count, sinks]: sinks the token already uses
        free = ~used.all(dim=1)
        token, slot, used = token[free], slot[free], used[free]
        if token.numel() < move:
            raise RuntimeError(f"expert {expert}: {token.numel()} of {move} slots can move to a sink")
        pick = torch.arange(move, device=ids.device) * token.numel() // move  # spread over the expert's tokens
        ids[token[pick], slot[pick]] = sinks[(~used[pick]).int().argmax(dim=1)]
    return ids


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")
    sparse = case["id"].endswith("_sparse")
    peaked = case["id"].endswith("_peaked")
    logit_mean, router_scale = (PEAKED_LOGIT_MEAN, PEAKED_ROUTER_SCALE) if peaked else (LOGIT_MEAN, ROUTER_SCALE)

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
    hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS] if collapsed else None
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
    router += (logit_mean / COMMON_NORM) * common
    bias = torch.randn(experts, generator=generator, device=device, dtype=torch.float64).mul_(BIAS_STD)
    if collapsed:
        router[hot] = (HOT_LOGIT / COMMON_NORM) * common + HOT_ROW_SPREAD * (router[hot] - (logit_mean / COMMON_NORM)
                                                                          * common)
    if sparse:
        start = int(torch.randint(DEAD_EDGE, experts - DEAD_EDGE - DEAD_RUN + 1, (1,), generator=generator,
                                  device=device))
        dead = list(range(DEAD_EDGE)) + list(range(start, start + DEAD_RUN)) + list(range(experts - DEAD_EDGE, experts))
        bias[dead] = DEAD_BIAS
    values, ids = route(hidden_states, router, bias, top_k)
    del router
    if case["id"].endswith("_tails"):  # no random number is drawn for it
        ids = set_tails(ids, experts)
    # The first massive token's first expert gets a super gate of the token's sign, so that some activation passes
    # the float16 range in every draw, not only where a random sign happens to match.
    first = ids[spikes[0], 0]
    w13[first, super_unit[first], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
