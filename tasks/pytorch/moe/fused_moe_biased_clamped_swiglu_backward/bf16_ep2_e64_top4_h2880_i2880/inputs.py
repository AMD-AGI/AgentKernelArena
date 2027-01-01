"""Hidden states, expert weights and biases, local routing and output gradient of one rank of 2-way expert parallelism
of GPT-OSS-120B's MoE layer: 64 of the 128 experts (the rank's experts are the layer's experts 0 to 63).

The weight and bias distributions follow summary statistics of the trained checkpoint (openai/gpt-oss-120b at
b5c939de8f754692c1647ca79fbf85e8c1e70f8a, layers 0, 17 and 35; see README.md). The hidden states and the output
gradient are synthetic.

hidden_states is normal with each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier channels
at 10 times the median scale, normalized to unit mean square: the post-attention RMS norm's output, with the spread
of a norm weight and a few large channels.

gate_up_proj [E, H, 2I] holds the gate (even columns) and up (odd columns) units interleaved. Each column is normal
with standard deviation s / sqrt(H), so a unit's pre-activation has a standard deviation of about s: s = 2.5 exp(0.35
z) for gate units and 4.5 exp(0.25 z) for up units. The biases are normal with mean -0.3 and standard deviation 0.4.

down_proj [E, I, H] is normal with standard deviation 0.03 exp(0.2 z) per intermediate unit; down_proj_bias is normal
with standard deviation 0.16, except 6 random output channels shared by every expert at 6 times that.

The routing is GptOssTopKRouter's over all 128 experts of the layer, in float64, on the generated hidden states:
logits hidden_states @ router.T + bias, the top 4 logits in descending order, softmax over those 4. Each expert's
router row is normal with norm 1.3 exp(0.1 z) and the router bias normal with standard deviation 0.15, so the experts'
loads differ as a trained router's do. The rank's local routing keeps every token's 4 slots and weights: a slot whose
expert is on the rank keeps its id (0 to 63), and a slot whose expert is on the other rank gets id 64 (num_experts),
the off-rank id of Transformers' expert-parallel routing. A token has 2 of its 4 experts on the rank on average.

Cases whose id ends in "_onrank" lower the router bias of the other rank's 64 experts by 1e4, so every slot of every
token is on the rank (4 pairs per token). Cases whose id ends in "_collapsed" model a router that has collapsed onto
one of the rank's experts: every hidden state also carries a shared component 16.7 u along a random unit vector u,
and that expert's router row is 0.18 u, so its logit is about 3 for every token. Cases whose id ends in "_idle" have
three dead experts on the rank (its first, its last and a random one) that no token selects: their router bias is
-1e4.

Spikes reach the saturated tails of the gate: max(4, tokens // 64) tokens with an on-rank slot gain a hidden-state
component, orthogonal to every router row so that the routing does not change, that sets one gate pre-activation of
the token's first on-rank expert to a target value: one of that expert's 16 widest gate units, the target -60 to -150
(log-uniform, 3 in 4 spikes; exp(-1.702 gate) overflows float32 below -52) or 20 to 100 (past the clamp at 7).

Clamp margin: no gate or up pre-activation of an on-rank pair (in float64 from the bfloat16 inputs) lies within 0.0625
(two bfloat16 steps) of its clamp at 7 or -7, so an implementation's rounding of the pre-activations cannot decide a
clamp differently from the exact values. Each round, every token's hidden state moves, orthogonally to every router
row, by the sum over its values within 0.08 of a clamp of the move along that value's weight column that takes it to
0.11 from the clamp; it is rounded to bfloat16 and the tokens re-routed, until no value lies within 0.0625 (the
generator raises if 64 rounds do not reach it).

grad_out, the gradient of the loss with respect to the layer's output, is normal with each token's row scaled by
exp(0.5 z), normalized to a root mean square of 2^-20 (a token-mean loss in bfloat16 training without loss scaling);
a fair coin, drawn after grad_out's normals, multiplies it by 2^12 (a token-sum loss's magnitude).

Cases whose id ends in "_masked" then zero whole grad_out rows, as right-padded tokens have at every layer and
loss-masked tokens at the last MoE layer: the last max(16, tokens // 32) tokens, a trailing run, and max(8, tokens //
64) of the earlier tokens with an on-rank slot that are not spike tokens, taken in the order of a random permutation
drawn last. Cases whose id ends in "_hardtail" draw no further random numbers: each on-rank expert keeps the most of
its rows that leave a set remainder modulo 256 (1, 2, 3, 5, 7, 15, 31, 33, ..., 255, by expert), its earliest other
rows (not spike tokens') moving off-rank, so the last tile of every tile size up to 256 holds a known number of rows;
and the grad_out rows of the last 128 tokens are 32 times larger (a power of two: no rounding changes), so each
expert's last rows carry a measurable share of every output.
"""
import math

import torch

EP_SIZE = 2  # the rank holds experts 0 .. num_experts - 1 of the layer's EP_SIZE * num_experts
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 10.0
GATE_STD = 2.5
GATE_SPREAD = 0.35
UP_STD = 4.5
UP_SPREAD = 0.25
GATE_UP_BIAS_MEAN = -0.3
GATE_UP_BIAS_STD = 0.4
DOWN_STD = 0.03
DOWN_SPREAD = 0.2
DOWN_BIAS_STD = 0.16
BIAS_CHANNELS = 6
BIAS_CHANNEL_SCALE = 6.0
ROUTER_NORM = 1.3
ROUTER_SPREAD = 0.1
ROUTER_BIAS_STD = 0.15
SHARED_NORM = 16.7
HOT_ROW_NORM = 0.18
DEAD_BIAS = -1e4
SPIKE_EVERY = 64  # tokens per spiked token
SPIKE_MIN = 4
SPIKE_UNITS = 16  # spikes go through one of the expert's widest gate units
SPIKE_NEGATIVE = 0.75
SPIKE_LOW, SPIKE_HIGH = 60.0, 150.0  # |target| of the negative spikes, log-uniform
SPIKE_CLAMPED = (20.0, 100.0)  # target of the positive spikes
GRAD_RMS = 2.0 ** -20
TOKEN_SPREAD = 0.5
SUM_LOSS_SCALE = 2.0 ** 12
MASKED_TAIL_EVERY = 32
MASKED_TAIL_MIN = 16
MASKED_EVERY = 64
MASKED_MIN = 8
LIMIT = 7.0  # swiglu_limit
BAND = 0.0625  # no on-rank gate or up pre-activation lies within this of a clamp (two bfloat16 steps at 7)
NUDGE_BAND = 0.08  # values this close to a clamp are moved ...
NUDGE_TARGET = 0.11  # ... this far from it
BAND_ROUNDS = 64
HARDTAIL_TOKENS = 128
HARDTAIL_SCALE = 32.0
TAIL_BLOCK = 256  # _hardtail cases: each on-rank expert's row count leaves the remainder below modulo 256
TAIL_REMAINDERS = (1, 2, 3, 5, 7, 15, 31, 33, 63, 65, 95, 127, 129, 159, 191, 223, 255, 17, 47, 79, 111, 143, 175, 207,
                   239, 9, 25, 41, 57, 73, 89, 105)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    layer_experts = EP_SIZE * experts
    collapsed = case["id"].endswith("_collapsed")
    idle = case["id"].endswith("_idle")
    onrank = case["id"].endswith("_onrank")

    def randn(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    states = randn(tokens, hidden).mul_(scale)
    if collapsed:
        shared = randn(hidden, dtype=torch.float64)
        shared /= shared.norm()
        hot = int(torch.randint(0, experts, (1,), generator=generator, device=device))
        states += SHARED_NORM * shared.float()
    hidden_states = states.to(torch.bfloat16)
    del states

    gate_std = randn(experts, inter).mul_(GATE_SPREAD).exp_().mul_(GATE_STD)
    up_std = randn(experts, inter).mul_(UP_SPREAD).exp_().mul_(UP_STD)
    column_std = torch.stack([gate_std, up_std], dim=-1).reshape(experts, 1, 2 * inter) * hidden ** -0.5
    gate_up_proj = randn(experts, hidden, 2 * inter).mul_(column_std).to(torch.bfloat16)
    gate_up_proj_bias = randn(experts, 2 * inter).mul_(GATE_UP_BIAS_STD).add_(GATE_UP_BIAS_MEAN).to(torch.bfloat16)

    row_std = randn(experts, inter, 1).mul_(DOWN_SPREAD).exp_().mul_(DOWN_STD)
    down_proj = randn(experts, inter, hidden).mul_(row_std).to(torch.bfloat16)
    channel = torch.ones(hidden, device=device)
    channel[torch.randperm(hidden, generator=generator, device=device)[:BIAS_CHANNELS]] = BIAS_CHANNEL_SCALE
    down_proj_bias = randn(experts, hidden).mul_(channel * DOWN_BIAS_STD).to(torch.bfloat16)

    router = randn(layer_experts, hidden, dtype=torch.float64)
    norm = randn(layer_experts, 1, dtype=torch.float64).mul_(ROUTER_SPREAD).exp_().mul_(ROUTER_NORM)
    router *= norm / router.norm(dim=1, keepdim=True)
    router_bias = randn(layer_experts, dtype=torch.float64).mul_(ROUTER_BIAS_STD)
    if collapsed:
        router[hot] = HOT_ROW_NORM * shared
    if idle:
        dead = int(torch.randint(1, experts - 1, (1,), generator=generator, device=device))
        router_bias[[0, dead, experts - 1]] = DEAD_BIAS
    if onrank:
        router_bias[experts:] += DEAD_BIAS

    def route():
        logits = hidden_states.double() @ router.T + router_bias
        return torch.topk(logits, top_k, dim=-1)

    values, ids = route()

    # Spikes: one gate pre-activation of a few tokens' first on-rank expert driven into the saturated tails, along a
    # direction orthogonal to the router rows, so the routing stays as drawn.
    on_rank = ids < experts
    candidates = on_rank.any(dim=1).nonzero().squeeze(1)
    spikes = min(max(SPIKE_MIN, tokens // SPIKE_EVERY), candidates.numel())
    rows = candidates[torch.randperm(candidates.numel(), generator=generator, device=device)[:spikes]]
    pick = torch.randint(0, SPIKE_UNITS, (spikes,), generator=generator, device=device)
    negative = torch.rand(spikes, generator=generator, device=device, dtype=torch.float64) < SPIKE_NEGATIVE
    u = torch.rand(spikes, generator=generator, device=device, dtype=torch.float64)
    target = torch.where(negative, -torch.exp(math.log(SPIKE_LOW) + u * math.log(SPIKE_HIGH / SPIKE_LOW)),
                         SPIKE_CLAMPED[0] + u * (SPIKE_CLAMPED[1] - SPIKE_CLAMPED[0]))
    first = on_rank[rows].int().argmax(dim=1)  # the token's first on-rank slot
    expert = ids[rows, first]
    widest = gate_std.topk(SPIKE_UNITS, dim=1).indices  # (experts, SPIKE_UNITS)
    unit = widest[expert, pick]
    column = gate_up_proj[expert, :, 2 * unit].double()  # (spikes, hidden)
    basis, _ = torch.linalg.qr(router.T)  # orthonormal basis of the router rows
    direction = column - (column @ basis) @ basis.T
    states = hidden_states[rows].double()
    gate = (states * column).sum(-1) + gate_up_proj_bias[expert, 2 * unit].double()
    states += ((target - gate) / (column * direction).sum(-1))[:, None] * direction
    hidden_states[rows] = states.to(torch.bfloat16)
    values, ids = route()

    # Clamp margin: every gate and up pre-activation of an on-rank pair (in float64 from the bfloat16 inputs) is kept
    # at least BAND from its clamp, so that an implementation's rounding of g cannot decide a clamp differently from
    # the exact value. Each round, a token's hidden state moves, orthogonally to the router rows, by the sum over its
    # values within NUDGE_BAND of a clamp of shift * column / |column|^2, the shift taking the value to NUDGE_TARGET
    # past the nearer side; it is rounded to bfloat16 and the tokens re-routed, until no value lies within BAND (a draw
    # that BAND_ROUNDS rounds do not bring there raises).
    for _ in range(BAND_ROUNDS):
        delta = torch.zeros(tokens, hidden, dtype=torch.float64, device=device)
        inside = 0
        for e in range(experts):
            token_idx = (ids == e).any(dim=1).nonzero().squeeze(1)
            if token_idx.numel() == 0:
                continue
            weight = gate_up_proj[e].double()
            g = hidden_states[token_idx].double() @ weight + gate_up_proj_bias[e].double()
            shift = torch.zeros_like(g)
            for limit, columns in ((LIMIT, slice(0, None, 2)), (LIMIT, slice(1, None, 2)), (-LIMIT, slice(1, None, 2))):
                value = g[:, columns]
                inside += int(((value - limit).abs() < BAND).sum())
                near = (value - limit).abs() < NUDGE_BAND
                side = torch.where(value >= limit, limit + NUDGE_TARGET, limit - NUDGE_TARGET)
                shift[:, columns] += torch.where(near, side - value, 0.0)
            delta[token_idx] += (shift / weight.square().sum(0)) @ weight.T
        if inside == 0:
            break
        delta -= (delta @ basis) @ basis.T
        hidden_states = (hidden_states.double() + delta).to(torch.bfloat16)
        values, ids = route()
    else:
        raise RuntimeError(f"clamp margin not reached in {BAND_ROUNDS} rounds")
    weights = torch.exp(values - values[:, :1])
    weights = weights / weights.sum(dim=-1, keepdim=True)
    ids = torch.where(ids < experts, ids, experts)  # the rank's local routing: other ranks' experts are off-rank
    del router
    hardtail = case["id"].endswith("_hardtail")
    if hardtail:  # draws no random numbers
        # each on-rank expert keeps the most rows that leave its remainder modulo TAIL_BLOCK; the earliest of its other
        # rows (not spike tokens') move off-rank, so its last rows stay in the scaled tail
        spiked = torch.zeros(tokens, dtype=torch.bool, device=device)
        spiked[rows] = True
        for e in range(experts):
            token_idx, slot_idx = ((ids == e) & ~spiked[:, None]).nonzero(as_tuple=True)
            total = int((ids == e).sum())
            remainder = TAIL_REMAINDERS[e % len(TAIL_REMAINDERS)]
            excess = min((total - remainder) % TAIL_BLOCK, token_idx.numel()) if total >= remainder else 0
            ids[token_idx[:excess], slot_idx[:excess]] = experts

    token_scale = randn(tokens, 1).mul_(TOKEN_SPREAD).exp_()
    token_scale *= GRAD_RMS / token_scale.square().mean().sqrt()
    grad_out = randn(tokens, hidden).mul_(token_scale)
    if torch.rand(1, generator=generator, device=device).item() < 0.5:  # the loss reduction's coin
        grad_out *= SUM_LOSS_SCALE
    if case["id"].endswith("_masked"):  # drawn after the coin: every other value is as drawn without the suffix
        run = max(MASKED_TAIL_MIN, tokens // MASKED_TAIL_EVERY)
        grad_out[tokens - run:] = 0.0
        eligible = (ids < experts).any(dim=1)
        eligible[rows] = False
        eligible[tokens - run:] = False
        pool = eligible.nonzero().squeeze(1)
        order = torch.randperm(pool.numel(), generator=generator, device=device)
        grad_out[pool[order[:max(MASKED_MIN, tokens // MASKED_EVERY)]]] = 0.0
    if hardtail:
        grad_out[tokens - HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    return {"hidden_states": hidden_states, "gate_up_proj": gate_up_proj, "gate_up_proj_bias": gate_up_proj_bias,
            "down_proj": down_proj, "down_proj_bias": down_proj_bias, "topk_weights": weights.float(),
            "topk_ids": ids.to(torch.int32), "grad_out": grad_out.to(torch.bfloat16)}
