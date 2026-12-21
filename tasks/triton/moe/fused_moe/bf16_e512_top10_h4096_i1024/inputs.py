"""Hidden states, expert weights and router decisions of Qwen3.5-397B-A17B's MoE layer.

hidden_states is the post-attention RMS norm's output: normal with each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale and one massive-activation channel, normalized to
unit mean square. The massive channel holds a sixteenth of the median scale in ordinary tokens; one token in 1024 (at
least one) is a massive token whose value there is +-sqrt(4096) = +-64.

w13 is normal with standard deviation 1/sqrt(4096) and w2 with 1/sqrt(1024), except for two groups of intermediate units
of each expert. 4 random units (1/256 of them) have gate rows 32 times larger, so their pre-activations reach |gate| >
88.7, where exp(|gate|) overflows float32, and SiLU is checked deep in both tails; their columns of w2 are 8 times
smaller. One more unit (a "super weight" pair) has +-5 in the massive channel of its gate and up rows and a w2 column
2048 times smaller: where a massive token meets a super gate of its own sign, the unit's activation silu(gate) * up is
about 1.0e5, past the float16 maximum 65504, while its share of the output stays an ordinary row's. The weights are
drawn a few experts at a time, so no float32 copy of a whole stack exists.

The routing is Qwen3_5MoeTopKRouter's, in float64, on the generated hidden states: softmax over the 512 experts'
logits hidden_states @ router.T, the top 10 (largest first), renormalized to sum to one. The router weight is normal
with standard deviation 2/sqrt(4096), each expert's row scaled by exp(0.2 z), so the logits have a standard deviation
of about 2 and the experts' loads differ as a trained router's do. The router reads no value of the massive channel,
so the massive tokens are chosen after the routing; the first massive token's first expert gets a super gate of the
token's sign, so that some activation passes the float16 range in every draw.

Cases whose id ends in "_collapsed" model a router that has collapsed onto a few experts: every hidden state also
carries a shared component 20 u along a random unit vector u (with no component in the massive channel), and 4 random
experts have router row 0.35 u plus a quarter of their random row, so their logits are about 7 for every token (and
never tied with each other), above nearly every other expert's: each of the 4 is in nearly every token's top 10.

Cases whose id ends in "_peaked" model a more confident router: router rows of standard deviation 4/sqrt(4096), so
the logits have a standard deviation of about 4, a token's top weight is often tens of times its 10th and the
smallest weights reach a few thousandths and below.

Cases whose id ends in "_sparse" have 16 dead experts that the router never selects: the first 4, the last 4 and a
random run of 8 consecutive ones in between. Their router rows are zero, so their logit 0 stays below the top 10 of
the other 496 experts' logits, and they receive no row.

Cases whose id ends in "_tails" set every expert's row count, after the default router's draw and without drawing a
random number: experts 0, 1, 252-255, 510 and 511 receive no row, 8 sink experts (2-5 and 506-509) take any number,
and every other expert e keeps r rows past a multiple of 256, r = 1, 1, 1, 3, 31, 127, 255 for e mod 7 = 0 to 6 (all its
rows where it has fewer than r). The empty experts go first, then the others in id order; each moves the slots it gives
up, evenly spaced over
its slots in token order among those whose token has a sink it does not use, with their routing weights, to the first
such sink.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
MASSIVE_EVERY = 1024
MASSIVE_CHANNEL_SCALE = 1.0 / 16.0
LARGE_UNITS = 4
GATE_SCALE = 32.0
DOWN_SCALE = 1.0 / 8.0
SUPER_WEIGHT = 5.0
SUPER_DOWN_SCALE = 1.0 / 2048.0
WEIGHT_CHUNK = 64
ROUTER_SCALE = 2.0
PEAKED_ROUTER_SCALE = 4.0
EXPERT_SPREAD = 0.2
HOT_EXPERTS = 4
SHARED_NORM = 20.0
HOT_ROW_NORM = 0.35
HOT_ROW_SPREAD = 0.25
ROUTER_CHUNK = 16384
DEAD_EDGE = 4
DEAD_RUN = 8
TAIL_BLOCK = 256
TAIL_ROWS = (1, 1, 1, 3, 31, 127, 255)  # rows past a multiple of TAIL_BLOCK, by expert id modulo 7
TAIL_EMPTY = (0, 1, 252, 253, 254, 255, 510, 511)
TAIL_SINKS = (2, 3, 4, 5, 506, 507, 508, 509)


def _stack(experts, rows, cols, units, unit_dim, unit_scale, generator, device):
    """[experts, rows, cols] bfloat16, normal with std cols^-1/2; the units' rows (dim 1) or columns (dim 2) scaled."""
    out = torch.empty(experts, rows, cols, device=device, dtype=torch.bfloat16)
    for start in range(0, experts, WEIGHT_CHUNK):
        stop = min(start + WEIGHT_CHUNK, experts)
        chunk = torch.randn(stop - start, rows, cols, generator=generator, device=device, dtype=torch.float32)
        shape = (stop - start, rows, 1) if unit_dim == 1 else (stop - start, 1, cols)
        scale = torch.full(shape, cols ** -0.5, device=device)
        scale.scatter_(unit_dim, units[start:stop].unsqueeze(3 - unit_dim), unit_scale * cols ** -0.5)
        out[start:stop] = chunk.mul_(scale)
        del chunk
    return out


def route(hidden_states, router, top_k):
    """Qwen3_5MoeTopKRouter in float64: (topk_weights, topk_ids), largest weight first, renormalized to sum to one."""
    weights, ids = [], []
    for start in range(0, hidden_states.shape[0], ROUTER_CHUNK):
        logits = hidden_states[start:start + ROUTER_CHUNK].double() @ router.T
        probs = (logits - logits.amax(dim=-1, keepdim=True)).exp_()
        probs /= probs.sum(dim=-1, keepdim=True)
        value, chosen = torch.topk(probs, top_k, dim=-1)
        weights.append(value / value.sum(dim=-1, keepdim=True))
        ids.append(chosen)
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
    router_scale = PEAKED_ROUTER_SCALE if case["id"].endswith("_peaked") else ROUTER_SCALE

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    scale[channels[:OUTLIER_CHANNELS]] = OUTLIER_SCALE
    massive = channels[OUTLIER_CHANNELS]
    scale[massive] = MASSIVE_CHANNEL_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    states = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    if collapsed:
        shared = torch.randn(hidden, generator=generator, device=device, dtype=torch.float64)
        shared[massive] = 0.0
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:HOT_EXPERTS]
        states += SHARED_NORM * shared.float()
    hidden_states = states.to(torch.bfloat16)
    del states

    units = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)
    large, super_unit = units[:, :LARGE_UNITS], units[:, LARGE_UNITS]
    w13 = _stack(experts, 2 * inter, hidden, large, 1, GATE_SCALE, generator, device)
    w2 = _stack(experts, hidden, inter, large, 2, DOWN_SCALE, generator, device)
    rows = torch.arange(experts, device=device)
    sign = torch.randint(0, 2, (2, experts), generator=generator, device=device).mul_(2).sub_(1).to(torch.bfloat16)
    w13[rows, super_unit, massive] = SUPER_WEIGHT * sign[0]
    w13[rows, inter + super_unit, massive] = SUPER_WEIGHT * sign[1]
    w2[rows, :, super_unit] *= SUPER_DOWN_SCALE

    router = torch.randn(experts, hidden, generator=generator, device=device, dtype=torch.float64)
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
    router[:, massive] = 0.0  # the routing does not depend on the massive tokens
    values, ids = route(hidden_states, router, top_k)
    del router
    if case["id"].endswith("_tails"):  # no random number is drawn for it
        ids = set_tails(ids, experts)

    # The massive tokens; the first one's first expert gets a super gate of the token's sign, so that some activation
    # passes the float16 range in every draw.
    massive_tokens = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // MASSIVE_EVERY)]
    sign_token = torch.randint(0, 2, (massive_tokens.numel(),), generator=generator, device=device).mul_(2).sub_(1)
    hidden_states[massive_tokens, massive] = (sign_token * hidden ** 0.5).to(torch.bfloat16)
    expert = ids[massive_tokens[0], 0]
    w13[expert, super_unit[expert], massive] = SUPER_WEIGHT * sign_token[0].to(torch.bfloat16)
    return {"hidden_states": hidden_states, "w13": w13, "w2": w2, "topk_weights": values.float(),
            "topk_ids": ids.to(torch.int32)}
