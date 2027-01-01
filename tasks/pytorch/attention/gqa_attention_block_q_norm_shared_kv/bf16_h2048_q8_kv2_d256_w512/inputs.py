"""Inputs of Gemma 3n E4B's sliding-window attention block in the layers that reuse keys and values (layers 20-23,
25-28 and 30-33, of type sliding_attention, which read the keys and values layer 18 stores) in a training step.

The rotary tables are Gemma3nRotaryEmbedding's for sliding_attention layers (default RoPE, theta 1e4, over all 256
channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16 as the model passes them to every
sliding-attention layer.

hidden_states is the input RMS norm's output, with the norm's weight at its initialization (ones; the checkpoint's
license keeps its statistics out of the task): normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction). In 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times
the median channel scale.

key_states and value_states are what the storing layer (layer 18) computes from its own input, drawn like hidden_states
with the same channel scales, mean direction and spike channels but independent values: its k and v projections (normal,
std 0.02), rounded to bfloat16; every head RMS-normalized over its 256 channels in float32, the keys times a key norm
weight 0.125 exp(0.1 z), rounded to bfloat16; the keys rotated with the same tables in bfloat16, as Gemma3nTextAttention
computes them. They are given as the module receives them, [batch, 2, seq_len, 256].

The projections are normal with the config's initializer_range, 0.02. q_norm_weight is exp(0.1 z), about its
initialization 1. The storing layer's key norm weight is 0.125 exp(0.1 z): with unit norm weights a random query-key
pair's logit has a standard deviation of 16 and most rows are nearly one-hot; 0.125 brings it to about 2. Every logit
stays below 16 * sqrt(R) * max(q_norm_weight) * max |key|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16
rotary tables.

Edge heads: random weights give diffuse attention, which hides the window's edges. In 1 random key/value head, two
rotary pairs (i, i + 128) of the keys (rows of the storing layer's k projection) and of 2 of its 4 query heads read u (a
component of norm 1 added to their random entries) at fixed phases (pair 40, period 112 positions, and pair 54, period
306) that put the largest term of their logits at distance 511.5, between the window's farthest key and the first key
past it, so these heads favour the window's farthest keys and would favour the first key past it as much."""
import math

import torch

ROPE_THETA = 10000.0  # rope_parameters["sliding_attention"]["rope_theta"] (rope_local_base_freq)
SLIDING_WINDOW = 512
EPSILON = 1e-6  # rms_norm_eps
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
WEIGHT_STD = 0.02  # initializer_range
Q_NORM = 1.0
K_NORM = 0.125  # the storing layer's key norm weight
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


def _states(batch, length, scale, shared, spiked, generator, device):
    states = torch.randn(batch, length, scale.numel(), generator=generator, device=device).mul_(scale)
    hits = torch.rand(batch, length, SPIKE_CHANNELS, generator=generator, device=device) < SPIKE_FRACTION
    spikes = torch.randn(batch, length, SPIKE_CHANNELS, generator=generator, device=device)
    states[..., spiked] = torch.where(hits, spikes.mul_(SPIKE_SCALE * scale.median()), states[..., spiked])
    del hits, spikes
    return states.add_(SHARED_NORM * shared).to(torch.bfloat16)


def _rms_norm(x, weight=None):
    """Gemma3nRMSNorm on a bfloat16 tensor: float32 arithmetic, rounded to bfloat16."""
    x = x.float()
    x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + EPSILON, -0.5)
    return (x if weight is None else x * weight.float()).to(torch.bfloat16)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group, half = heads // kv_heads, dim // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    spiked = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    hidden_states = _states(batch, length, scale, shared, spiked, generator, device)
    stored_states = _states(batch, length, scale, shared, spiked, generator, device)

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim)),
                        ("stored_k_proj", (kv_heads * dim, hidden)), ("stored_v_proj", (kv_heads * dim, hidden))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD)

    edge = torch.randperm(kv_heads, generator=generator, device=device)[:EDGE_KV_HEADS].tolist()
    for g in edge:
        readers = torch.randperm(group, generator=generator, device=device)[:EDGE_QUERY_HEADS].tolist()
        rows = {"stored_k_proj": [g], "q_proj_weight": [g * group + j for j in readers]}
        for pair in EDGE_PAIRS:
            theta = ROPE_THETA ** (-2 * pair / dim)
            phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
            # q . k over the pair is |z_q| |z_k| cos(d theta + phase_q - phase_k) at distance d: largest at d = 511.5.
            phases = {"stored_k_proj": phase_k, "q_proj_weight": phase_k - EDGE_DISTANCE * theta}
            for name, row_heads in rows.items():
                for h in row_heads:
                    for channel, part in ((pair, math.cos), (pair + half, math.sin)):
                        weights[name][h * dim + channel].add_(EDGE_STRENGTH * part(phases[name]) * shared)
    weights = {name: w.to(torch.bfloat16) for name, w in weights.items()}

    q_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)

    # The storing layer's keys and values, rounded where Gemma3nTextAttention rounds them.
    flat = stored_states.view(-1, hidden).float()
    keys = (flat @ weights.pop("stored_k_proj").float().T).to(torch.bfloat16).view(batch, length, kv_heads, dim)
    keys = _rms_norm(keys, k_norm.to(torch.bfloat16))
    c, s = cos[:, None], sin[:, None]
    keys = (keys * c) + (_rotate_half(keys) * s)
    values = (flat @ weights.pop("stored_v_proj").float().T).to(torch.bfloat16).view(batch, length, kv_heads, dim)
    values = _rms_norm(values)
    del flat, stored_states
    key_states = keys.transpose(1, 2).contiguous()
    value_states = values.transpose(1, 2).contiguous()
    del keys, values

    return {"hidden_states": hidden_states, "cos": cos, "sin": sin, "key_states": key_states,
            "value_states": value_states, "q_proj_weight": weights["q_proj_weight"],
            "o_proj_weight": weights["o_proj_weight"], "q_norm_weight": q_norm.to(torch.bfloat16)}
