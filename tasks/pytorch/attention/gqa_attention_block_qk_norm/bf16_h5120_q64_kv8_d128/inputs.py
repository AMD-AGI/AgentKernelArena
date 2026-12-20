"""Inputs of Qwen3-32B's attention block in a training step.

The rotary tables are Qwen3RotaryEmbedding's (default RoPE, theta 1e6) at positions 0 .. seq_len - 1, computed in
float32 and rounded to bfloat16 as the model passes them to every layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along
a random direction u shared by every token (the residual stream's mean direction). The first token of every sequence
is an attention sink, as in trained models: its hidden state lies almost entirely on 3 random "massive" channels
(99.99% of its square norm). In cases whose id ends in _nosink it is an ordinary token instead (no other draw
changes), so that query 0's output is an ordinary row rather than the sink's small value.

The projections are normal with the trained checkpoint's standard deviations (q 0.020, k 0.023, v 0.026, o 0.023).
q_norm_weight and k_norm_weight follow the trained norms: median 1.7 and 1.8, log spread 0.3 and 0.45, 3 and 5
channels near zero. One low-frequency channel c (48 <= c < 64 or 112 <= c < 128; it rotates by at most 0.26 rad
over 8192 positions) carries the sink, as channel 50, 112 or 114 does in the checkpoint, where k_norm_weight is 7.25
to 19.75 in 6 of the 9 layers read:
- k_norm_weight[c] = 10, q_norm_weight[c] = 2;
- every key head's row c of k_proj_weight reads the sink's massive channels (0.5 along them, other entries 0.2 times
  the usual), so the sink's normalized key concentrates on channel c and other keys stay small there;
- every query head's row c of q_proj_weight reads u with a strength drawn uniform on [0, 0.5], except 6 heads with
  1.6 to 2.08 (other entries 0.3 times the usual), so queries carry a head-dependent positive component on c;
- v_proj_weight's columns at the massive channels are 0.01 times the usual and it has no component along u, so
  the sink's value is small and attending to it is close to a no-op, as in trained models.
At 4093 tokens the mean attention weight on the sink ranges over the 64 heads from 0.02 to 0.99; the 6 strong heads
put more than 0.98 on it and their logits pass 88.7, where exp overflows float32, in about 0.9% of all (head,
query) rows (up to 130 to 134). The other logits have a standard deviation of about 3.7.
"""
import torch

ROPE_THETA = 1000000.0  # config.json rope_theta
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
SINK_CHANNELS = 3
SINK_KEY = 0.5
SINK_VALUE = 0.01
SINK_NOISE = 0.01
SINK_QUERY = 0.5
STRONG_SINK_HEADS = 6
STRONG_SINK_QUERY = 1.6
SINK_ROW_RANDOM = {"q_proj_weight": 0.3, "k_proj_weight": 0.2}
WEIGHT_STD = {"q_proj_weight": 0.020, "k_proj_weight": 0.023, "v_proj_weight": 0.026, "o_proj_weight": 0.023}
Q_NORM = (1.7, 0.3, 3)  # median, log spread, channels near zero
K_NORM = (1.8, 0.45, 5)
SINK_Q_NORM = 2.0
SINK_K_NORM = 10.0


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Qwen3RotaryEmbedding.forward at positions 0 .. length - 1: [length, dim] cos and sin in bfloat16."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _norm_weight(dim, median, spread, near_zero, generator, device):
    weight = torch.randn(dim, generator=generator, device=device).mul_(spread).exp_().mul_(median)
    small = torch.randperm(dim, generator=generator, device=device)[:near_zero]
    weight[small] = torch.rand(near_zero, generator=generator, device=device).mul_(0.1).sub_(0.05)
    return weight


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    sink = torch.zeros(hidden, device=device)
    massive = torch.randperm(hidden, generator=generator, device=device)[:SINK_CHANNELS]
    sink[massive] = torch.randn(SINK_CHANNELS, generator=generator, device=device)
    sink /= sink.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    states.add_(SHARED_NORM * shared)
    if not case["id"].endswith("_nosink"):
        states[:, 0] = states[:, 0].mul(SINK_NOISE).add_(hidden ** 0.5 * sink)
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    # One of the 16 lowest-frequency channels of either half: 48-63 or 112-127.
    pick = int(torch.randint(0, 32, (1,), generator=generator, device=device))
    channel = pick // 16 * (dim // 2) + dim // 2 - 16 + pick % 16
    weights["v_proj_weight"][:, massive] *= SINK_VALUE
    weights["v_proj_weight"] -= (weights["v_proj_weight"] @ shared)[:, None] * shared
    for name, factor in SINK_ROW_RANDOM.items():
        weights[name][channel::dim] *= factor
    weights["k_proj_weight"][channel::dim] += SINK_KEY * sink
    strength = torch.rand(heads, generator=generator, device=device).mul_(SINK_QUERY)
    strong = torch.randperm(heads, generator=generator, device=device)[:STRONG_SINK_HEADS]
    strength[strong] = torch.rand(STRONG_SINK_HEADS, generator=generator, device=device).mul_(0.3).add_(1).mul_(
        STRONG_SINK_QUERY)
    weights["q_proj_weight"][channel::dim] += strength[:, None] * shared
    q_norm = _norm_weight(dim, *Q_NORM, generator, device)
    k_norm = _norm_weight(dim, *K_NORM, generator, device)
    q_norm[channel] = SINK_Q_NORM
    k_norm[channel] = SINK_K_NORM
    cos, sin = rotary_tables(length, dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16)}
