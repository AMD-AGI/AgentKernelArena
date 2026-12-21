"""Inputs of Gemma 4 12B's sliding-window attention block in a training step, and the output gradient.

The rotary tables are Gemma4UnifiedTextRotaryEmbedding's for sliding_attention layers (default RoPE, theta 1e4, over all
256 channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16 as the model passes them to
every sliding-attention layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction), all times 41, the median RMS of the trained input_layernorm weights. In 4 random
channels a random 1/32 of the tokens carry spikes, normal with 8 times the median channel scale. The q, k and v norms
make the block's output independent of that scale, but every projected head's sum of squares passes float16's range
(65504). The narrow channel spread and the token-sparse spikes keep the weight gradients' columns even: a weight
gradient's column j sums every token's value of hidden channel j.

The projections are normal with the trained checkpoint's median standard deviations (q 0.0163, k 0.0161, v 0.0165,
o 0.0154). q_norm_weight and k_norm_weight are m exp(0.1 z) with m = sqrt(0.125) for both: the checkpoint holds a
sliding layer's query norm weight near 1.0 and its key norm weight near 0.125; their product, which sets the logits,
is kept and split evenly, since a norm weight near 1 would hide a backward that leaves the weight out of its norm's
mean term. Every logit stays below 256 * R * max(q_norm_weight) * max(k_norm_weight), where R = 1 + 361/65536 is the
largest cos^2 + sin^2 of the bfloat16 rotary tables.

Edge heads: random weights give diffuse attention, which hides the window's edges. In 2 random key/value heads, two
rotary pairs (i, i + 128) of the keys and of their 2 query heads read u at fixed phases (pair 40, period 112
positions, and pair 54, period 306) that put the largest term of their logits at distance 1023.5, between the window's
farthest key and the first key past it, so these heads lean toward the farthest key and would lean as much toward
the next one. In the same heads the slow pair 112, which turns 0.32 rad over the window, reads u a
quarter turn apart, a logit term A sin(d theta) that is first order in the turn. The other rows of these heads are 0.5
times the usual. Each pair's component along u has norm 1.0, where the forward's has 2.5: with 2.5 these heads' rows
carried most of the norm weights' gradient error (their large, near-tied logits), so that the edge heads rather than
the block set those gradients' precision.

Self heads: the 4 query heads of two other key/value heads mix their head's key rows into their own (a share uniform
on [0.25, 0.32]), so that a query puts a large share, not all, of its mass on its own key, and every key, a sequence's
last ones included, takes a share of the key and value gradients.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in the residual stream of a
bfloat16 training run without loss scaling, or, with probability 1/2 per draw, 2^-8, a token-sum loss's (2^12 times
larger). The coin is drawn after every other input; the choice is a power of two and changes no rounding.

A case whose ID ends in _edgekeysall gives 2.5 times the ordinary component along u to the tokens at the window's edge
of the queries that end or start a query tile of 64 to 1024, in three layouts: in its sequences 0, 3, 6, ... the tokens
at positions 1023 and 0 modulo 1024 (a query that ends a tile, and its keys at distance 1023 and 1024), in its
sequences 1, 4, 7, ... those at 1022 and 1023 (the key that ends a 1024-key tile, and its farthest query), and in its
sequences 2, 5, 8, ... those at 0 and 1 (a query that starts a tile, and its keys at distance 1024 and 1023), so the
edge heads put most of those queries' mass at distance 1023; and those queries' grad_out (1023, 1022 and 0 modulo
1024) is 4 times larger. A case whose ID ends in _hardtail gives the batch's last 256 tokens 16 times the ordinary
grad_out. Both scale after the loss magnitude's coin by powers of two and draw no random numbers.
"""
import math

import torch

ROPE_THETA = 10000.0  # rope_parameters["sliding_attention"]["rope_theta"]
SLIDING_WINDOW = 1024
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
HIDDEN_RMS = 41.0  # median over the 48 layers of the trained input_layernorm weights' RMS
WEIGHT_STD = {"q_proj_weight": 0.0163, "k_proj_weight": 0.0161, "v_proj_weight": 0.0165, "o_proj_weight": 0.0154}
Q_NORM = 0.125 ** 0.5  # the checkpoint's query and key norm weights, 1.0 and 0.125, split evenly
K_NORM = 0.125 ** 0.5
NORM_SPREAD = 0.1
EDGE_KV_HEADS = 2
EDGE_PAIRS = (40, 54)  # rotary pairs with periods 112 and 306 positions
EDGE_STRENGTH = 1.0  # norm of an edge pair's component along u (the forward's 2.5, tempered: see the docstring)
EDGE_OTHER_ROWS = 0.5
EDGE_ROW_RANDOM = 0.3
EDGE_DISTANCE = SLIDING_WINDOW - 0.5
SLOW_PAIR = 112  # turns 0.32 rad over the window's 1023 positions
SELF_KV_HEADS = 2
SELF_RANGE = (0.25, 0.32)  # share of a self head's query rows taken from its key rows
EDGE_KEYS_ALL_SUFFIX = "_edgekeysall"  # tokens at the window's edge of tile ends and starts: larger along u
# Positions modulo 1024 of the larger tokens in sequences 0, 1 and 2 modulo 3; the first is the probe query.
EDGE_KEYS_ALL_LAYOUTS = ((SLIDING_WINDOW - 1, 0), (SLIDING_WINDOW - 2, SLIDING_WINDOW - 1), (0, 1))
EDGE_KEY_SHARED = 2.5  # their component along u, in multiples of an ordinary token's
EDGE_PROBE_GRAD = 4.0  # grad_out of the probe queries in an _edgekeysall case
HARD_TAIL_SUFFIX = "_hardtail"  # cases whose batch's last HARD_TAIL tokens carry HARD_SCALE times the gradient
HARD_TAIL, HARD_SCALE = 256, 16.0
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Gemma4UnifiedTextRotaryEmbedding.forward for sliding_attention at positions 0 .. length - 1: [length, dim] cos
    and sin in bfloat16 (attention scaling 1)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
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
    states.add_(SHARED_NORM * shared).mul_(HIDDEN_RMS)
    if case["id"].endswith(EDGE_KEYS_ALL_SUFFIX):
        # Sequences 0 modulo 3: the tokens at positions 1023 and 0 modulo 1024, the query that ends a 1024-query tile,
        # its farthest key (distance 1023) and the key one past its window (distance 1024); 1 modulo 3: 1022 and 1023,
        # the key that ends a 1024-key tile and its farthest query; 2 modulo 3: 0 and 1, the query that starts a tile,
        # the key one past its window and its farthest key. No random numbers are drawn.
        for b in range(batch):
            offsets = EDGE_KEYS_ALL_LAYOUTS[b % 3]
            positions = [p for p in range(length) if p % SLIDING_WINDOW in offsets]
            states[b, positions] += (EDGE_KEY_SHARED - 1) * SHARED_NORM * HIDDEN_RMS * shared
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])

    edge = torch.randperm(kv_heads, generator=generator, device=device)[:EDGE_KV_HEADS].tolist()
    for g in edge:
        rows = {"k_proj_weight": [g], "q_proj_weight": [g * group + j for j in range(group)]}
        for name, row_heads in rows.items():
            for h in row_heads:
                weights[name][h * dim:(h + 1) * dim] *= EDGE_OTHER_ROWS
        for pair in EDGE_PAIRS:
            theta = ROPE_THETA ** (-2 * pair / dim)
            phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
            # q . k over the pair is |z_q| |z_k| cos(d theta + phase_q - phase_k) at distance d: largest at d = 1023.5.
            phases = {"k_proj_weight": phase_k, "q_proj_weight": phase_k - EDGE_DISTANCE * theta}
            for name, row_heads in rows.items():
                for h in row_heads:
                    for channel, part in ((pair, math.cos), (pair + half, math.sin)):
                        row = weights[name][h * dim + channel]
                        row.mul_(EDGE_ROW_RANDOM / EDGE_OTHER_ROWS)
                        row.add_(EDGE_STRENGTH * part(phases[name]) * shared)
        # A slow rotary pair read a quarter turn apart: its logit term is A sin(d theta), first order in the turn.
        theta = ROPE_THETA ** (-2 * SLOW_PAIR / dim)
        phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
        phases = {"k_proj_weight": phase_k, "q_proj_weight": phase_k - math.pi / 2}
        for name, row_heads in rows.items():
            for h in row_heads:
                for channel, part in ((SLOW_PAIR, math.cos), (SLOW_PAIR + half, math.sin)):
                    row = weights[name][h * dim + channel]
                    row.mul_(EDGE_ROW_RANDOM / EDGE_OTHER_ROWS)
                    row.add_(EDGE_STRENGTH * part(phases[name]) * shared)

    # Self heads: the query heads of two other key/value heads mix their head's key rows into their own, so that a
    # query puts a large share of its mass on its own key and every key, a sequence's last ones included, takes a
    # share of the key and value gradients.
    others = [g for g in range(kv_heads) if g not in edge]
    picks = torch.randperm(len(others), generator=generator, device=device)[:SELF_KV_HEADS].tolist()
    for g_self in sorted(others[i] for i in picks):
        for j in range(group):
            c = SELF_RANGE[0] + (SELF_RANGE[1] - SELF_RANGE[0]) * float(torch.rand(1, generator=generator, device=device))
            rows = slice((g_self * group + j) * dim, (g_self * group + j + 1) * dim)
            key_rows = weights["k_proj_weight"][g_self * dim:(g_self + 1) * dim]
            weights["q_proj_weight"][rows] = ((1 - c * c) ** 0.5 * weights["q_proj_weight"][rows]
                                              + c * key_rows * (WEIGHT_STD["q_proj_weight"] / WEIGHT_STD["k_proj_weight"]))

    q_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)

    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    if case["id"].endswith(EDGE_KEYS_ALL_SUFFIX):
        # The first position of each layout: the queries whose farthest key is a larger token.
        for b in range(batch):
            grad_out[b, EDGE_KEYS_ALL_LAYOUTS[b % 3][0]::SLIDING_WINDOW] *= EDGE_PROBE_GRAD
    if case["id"].endswith(HARD_TAIL_SUFFIX):
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
