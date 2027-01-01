"""Inputs of Gemma 3n E4B's sliding-window attention block in a training step (the sliding-attention layers that compute
their own keys and values).

The rotary tables are Gemma3nRotaryEmbedding's for sliding_attention layers (default RoPE, theta 1e4, over all 256
channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16 as the model passes them to every
sliding-attention layer.

hidden_states is the input RMS norm's output, with the norm's weight at its initialization (ones; the checkpoint's
license keeps its statistics out of the task): normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction). In 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times
the median channel scale.

The projections are normal with the config's initializer_range, 0.02. q_norm_weight is exp(0.1 z), about its
initialization 1. k_norm_weight is 0.125 exp(0.1 z): with unit norm weights a random query-key pair's logit has a
standard deviation of 16 and most rows are nearly one-hot; the product 0.125 brings it to about 2.

Edge heads: random weights give diffuse attention, which hides the window's edges. In 1 random key/value head, two
rotary pairs (i, i + 128) of the keys and of 2 of its 4 query heads read u (a component of norm 1 added to their random
entries) at fixed phases (pair 40, period 112 positions, and pair 54, period 306) that put the largest term of their
logits at distance 511.5, between the window's farthest key and the first key past it."""
import math

import torch

ROPE_THETA = 10000.0  # rope_parameters["sliding_attention"]["rope_theta"] (rope_local_base_freq)
SLIDING_WINDOW = 512
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
WEIGHT_STD = 0.02  # initializer_range
Q_NORM = 1.0
K_NORM = 0.125
NORM_SPREAD = 0.1
EDGE_KV_HEADS = 1
EDGE_QUERY_HEADS = 2  # of the edge key/value head's query heads
EDGE_PAIRS = (40, 54)  # rotary pairs with periods 112 and 306 positions
EDGE_STRENGTH = 1.0  # norm of an edge row's component along u, added to its random entries
EDGE_DISTANCE = SLIDING_WINDOW - 0.5


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Gemma3nRotaryEmbedding.forward for sliding_attention at positions 0 .. length - 1: [length, dim] cos and sin
    in bfloat16 (attention scaling 1)."""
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
    hidden_states = states.add_(SHARED_NORM * shared).to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD)

    edge = torch.randperm(kv_heads, generator=generator, device=device)[:EDGE_KV_HEADS].tolist()
    for g in edge:
        readers = torch.randperm(group, generator=generator, device=device)[:EDGE_QUERY_HEADS].tolist()
        rows = {"k_proj_weight": [g], "q_proj_weight": [g * group + j for j in readers]}
        for pair in EDGE_PAIRS:
            theta = ROPE_THETA ** (-2 * pair / dim)
            phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
            # q . k over the pair is |z_q| |z_k| cos(d theta + phase_q - phase_k) at distance d: largest at d = 511.5.
            phases = {"k_proj_weight": phase_k, "q_proj_weight": phase_k - EDGE_DISTANCE * theta}
            for name, row_heads in rows.items():
                for h in row_heads:
                    for channel, part in ((pair, math.cos), (pair + half, math.sin)):
                        weights[name][h * dim + channel].add_(EDGE_STRENGTH * part(phases[name]) * shared)

    q_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)

    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16)}
