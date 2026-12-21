"""Inputs of Gemma 4 31B's full-attention block (attention_k_eq_v) in a training step, and the output gradient.

The rotary tables are Gemma4TextRotaryEmbedding's for full_attention layers ("proportional" RoPE, theta 1e6, partial
rotary factor 0.25 of the 512 channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16 as
the model passes them to every full-attention layer: the first 64 of the 256 frequencies are 1e6^(-2i / 512), the
other 192 are zero, so channels 64-255 and 320-511 have cos 1 and sin 0 at every position.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, normalized
to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the residual stream's
mean direction); in 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times the median channel
scale (token-sparse, so that the weight gradients' rows stay even); all times 43.7, the median RMS of the trained
input_layernorm weights of the full-attention layers. The q, k and v norms make the block's output independent of that
scale, but every projected head's sum of squares passes float16's range (65504).

The projections are normal with standard deviations near the trained checkpoint's medians (q 0.0154, k 0.0163,
o 0.0115). q_norm_weight and k_norm_weight are 0.25 exp(0.1 z) each: the trained checkpoint's are constant per layer,
about 1.0 and 0.0625, and the split keeps their product while neither lies near 1, where a backward that leaves the
weight out of its norm's mean term passes. z is standard normal limited to [-4, 4], so every logit stays below
512 * R * max(q_norm_weight) * max(k_norm_weight) <= 71.65 (the task's declared domain is at most 72), where
R = 1 + 361/65536 is the largest cos^2 + sin^2 of the bfloat16 rotary tables.

Long-range heads: in one random key/value head, the keys' rotary pairs (i, i + 256) for i = 28, 33, 38, 43, 48, 53, 58
and 63 (periods of 28 to 188 positions) read u (a component of norm 1.0 added to their random entries), and so do those
pairs of 2 of its query heads (norm 2.0), at phases that put every pair's logit term, A cos(d theta + phase_q -
phase_k) at distance d, at its largest at d = 3000 for one query head and d = 6000 for the other, so that these heads
put a share of a query's mass on the keys about 3000 or 6000 positions back.

Self heads: 2 query heads of another random key/value head mix that head's key rows into their own (a share uniform on
[0.3, 0.4]), so that a query puts a large share of its mass on its own key and a sequence's last keys matter to its
last queries.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves at the block's output in a
bfloat16 training run without loss scaling, times 2^12 (a token-sum loss's) on a fair coin per draw, drawn after every
other input; then a random 1/64 of the tokens, none at a sequence's first position or its last 32 and at least one per
draw, get zero rows (tokens left out of the loss).

In the cases whose id ends in _hardtail, the batch's last 256 tokens (counted over the flattened batch) carry 16 times
that gradient and no zero rows, so that a partial block of 1 to 255 tokens left out of the end of the batch shows in the
weight gradients at the largest sizes. In the cases whose id ends in _seqtail (_seqtail32), every sequence's last 4
tokens carry 16 (32) times that gradient, so that each sequence's last queries, and its last keys, weigh more in the
gradients' sums. Neither structure draws a random number.
"""
import math

import torch

ROPE_THETA = 1000000.0  # rope_parameters["full_attention"]["rope_theta"]
PARTIAL_ROTARY_FACTOR = 0.25
CHANNEL_SPREAD = 0.5
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
HIDDEN_RMS = 43.7  # median over the 10 full-attention layers of the trained input_layernorm weights' RMS
WEIGHT_STD = {"q_proj_weight": 0.0154, "k_proj_weight": 0.0163, "o_proj_weight": 0.0115}
Q_NORM = 0.25
K_NORM = 0.25
NORM_SPREAD = 0.1
NORM_Z = 4.0  # the norm weights' z is limited to [-4, 4]: the logit bound stays at most 71.65
LONG_PAIRS = (28, 33, 38, 43, 48, 53, 58, 63)  # rotary pairs (i, i + 256) with periods of 28 to 188 positions
LONG_KEY_STRENGTH = 1.0  # norm of a long-range key row's component along u
LONG_QUERY_STRENGTH = 2.0  # norm of a long-range query row's component along u
LONG_DISTANCES = (3000.0, 6000.0)  # where the two long-range query heads' pair terms all peak
SELF_QUERY_HEADS = 2
SELF_RANGE = (0.3, 0.4)  # share of a self head's query rows taken from its key rows
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
QUIET_FRACTION = 1 / 64  # tokens left out of the loss: zero output-gradient rows
QUIET_GUARD = 32  # no zero rows in each sequence's last QUIET_GUARD tokens
HARD_TAIL = 256  # _hardtail cases: the batch's last HARD_TAIL tokens carry HARD_SCALE times the output gradient
HARD_SCALE = 16.0
SEQ_TAIL = 4  # _seqtail (_seqtail32) cases: every sequence's last SEQ_TAIL tokens carry 16 (32) times the gradient
SEQ_SCALES = {"_seqtail": 16.0, "_seqtail32": 32.0}


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Gemma4TextRotaryEmbedding.forward for full_attention ("proportional" RoPE) at positions 0 .. length - 1:
    [length, dim] cos and sin in bfloat16 (attention scaling 1)."""
    rope_angles = int(PARTIAL_ROTARY_FACTOR * dim // 2)
    inv_freq_rotated = 1.0 / (ROPE_THETA ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).to(
        dtype=torch.float) / dim))
    inv_freq = torch.cat((inv_freq_rotated, torch.zeros(dim // 2 - rope_angles, dtype=torch.float32)))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group, half = heads // kv_heads, dim // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    spiked = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    hits = torch.rand(batch, length, SPIKE_CHANNELS, generator=generator, device=device) < SPIKE_FRACTION
    spikes = torch.randn(batch, length, SPIKE_CHANNELS, generator=generator, device=device)
    states[..., spiked] = torch.where(hits, spikes.mul_(SPIKE_SCALE * scale.median()), states[..., spiked])
    del hits, spikes
    states.add_(SHARED_NORM * shared)
    hidden_states = states.mul_(HIDDEN_RMS).to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    # Long-range heads: in one key/value head, the keys' rotary pairs LONG_PAIRS and those of 2 of its query heads read
    # u at phases that put every pair's logit term, A cos(d theta + phase_q - phase_k) at distance d, at its largest at
    # d = 3000 for one query head and d = 6000 for the other.
    g_long = int(torch.randint(kv_heads, (1,), generator=generator, device=device))
    long_heads = [g_long * group + j for j in torch.randperm(group, generator=generator, device=device)[:2].tolist()]
    for pair in LONG_PAIRS:
        theta = ROPE_THETA ** (-2 * pair / dim)
        phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
        for channel, part in ((pair, math.cos), (pair + half, math.sin)):
            weights["k_proj_weight"][g_long * dim + channel].add_(LONG_KEY_STRENGTH * part(phase_k) * shared)
            for h, distance in zip(long_heads, LONG_DISTANCES):
                phase_q = phase_k - distance * theta
                weights["q_proj_weight"][h * dim + channel].add_(LONG_QUERY_STRENGTH * part(phase_q) * shared)

    # Self heads: 2 query heads of another key/value head mix that head's key rows into their own, so that a query puts
    # a large share of its mass on its own key and every key, a sequence's last ones included, matters.
    others = [g for g in range(kv_heads) if g != g_long]
    g_self = others[int(torch.randint(len(others), (1,), generator=generator, device=device))]
    key_rows = weights["k_proj_weight"][g_self * dim:(g_self + 1) * dim]
    for j in torch.randperm(group, generator=generator, device=device)[:SELF_QUERY_HEADS].tolist():
        c = SELF_RANGE[0] + (SELF_RANGE[1] - SELF_RANGE[0]) * float(torch.rand(1, generator=generator, device=device))
        rows = slice((g_self * group + j) * dim, (g_self * group + j + 1) * dim)
        weights["q_proj_weight"][rows] = ((1 - c * c) ** 0.5 * weights["q_proj_weight"][rows]
                                          + c * key_rows * (WEIGHT_STD["q_proj_weight"] / WEIGHT_STD["k_proj_weight"]))

    q_norm = torch.randn(dim, generator=generator, device=device).clamp_(-NORM_Z, NORM_Z).mul_(NORM_SPREAD).exp_()
    q_norm.mul_(Q_NORM)
    k_norm = torch.randn(dim, generator=generator, device=device).clamp_(-NORM_Z, NORM_Z).mul_(NORM_SPREAD).exp_()
    k_norm.mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)

    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if case["id"].endswith("_hardtail"):
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
    for suffix, seq_scale in SEQ_SCALES.items():
        if case["id"].endswith(suffix):
            grad_out[:, -SEQ_TAIL:] *= seq_scale
    # The loss's reduction, a fair coin per draw, then the tokens left out of the loss.
    if float(torch.rand(1, generator=generator, device=device)) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    quiet = torch.rand(batch, length, generator=generator, device=device) < QUIET_FRACTION
    quiet[:, :1] = False
    quiet[:, -QUIET_GUARD:] = False
    if case["id"].endswith("_hardtail"):
        quiet.view(-1)[-HARD_TAIL:] = False
    if not bool(quiet.any()):
        quiet[0, length // 2] = True
    grad_out[quiet] = 0
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
