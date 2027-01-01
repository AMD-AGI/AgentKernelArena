"""Inputs of Qwen3-Coder-480B-A35B's attention block in a training step.

The rotary tables are Qwen3MoeRotaryEmbedding's (default RoPE, theta 1e7) at positions 0 .. seq_len - 1, computed in
float32 (the inverse frequencies on the CPU, as the model's initialization computes them) and rounded to bfloat16, as
the model passes them to every layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, plus exactly 3 along a random
direction u in every token (the residual stream's mean direction; the random part's own component along u is
removed). Three groups of 3 "massive" channels (0.1 times the median scale for ordinary tokens; u has no component
there) carry special tokens, each lying on its group's channels (99.99% of its square norm): an attention sink at
position 0 of every sequence and, in every sequence of 6 or more tokens, a top marker at a random position p in
[max(ceil(L / 2), B) + 1, L - 1) and a second marker at p - 1, where L is seq_len and B the largest power of two from 64
with B + 3 <= L (0 below 67 tokens), so that both lie in the second half of the sequence and past its first B keys.

The projections are normal with the trained checkpoint's standard deviations (the median over 9 of its 62 layers: q
0.0147, k 0.0198, v 0.0226, o 0.0187); v_proj_weight has no component along u and 0.1 times the usual on the massive
channels, so the special tokens' values are about a tenth of a typical one. q_norm_weight and k_norm_weight are lognormal around 1.5
with the trained norms' log spreads (0.3 and 0.4) and 2 and 6 channels near zero.

Special channels: c, c2 and c3, one channel of each of the rotary pairs 61, 62 and 63 (they rotate by at most 0.002
rad over 8192 positions), carry the sink, the top marker and the second marker. Every key head's rows c, c2 and c3 read
the sink's, the top marker's and the second marker's channels (norm 1; their other entries 0.2 times the usual), and
k_norm_weight is 2.5, 4.3125 and 3.984375 there (q_norm_weight 4.0; the checkpoint's largest norm weights are 4.09 for q
and 4.34 for k), so a special token's normalized key lies on its channel. The query rows c, c2 and c3 and their rotary
partners are 0.3 times the usual. In 4 "sink" heads row c reads u: they put nearly all their mass on the sink. In 4
"marker" heads rows c2 and c3 (the same row) read u and row c reads -u and the sink's direction: they put nearly all
their mass on the top marker, with the second marker about 9 below it (the ratio of their k_norm_weight), and the
sink's own query has a single logit far below zero. The other rows of the sink and marker heads are 0.15 times the
usual. In the other 88 heads row c reads u with a strength uniform on [0, 0.2].
"""
import torch

ROPE_THETA = 10000000.0  # config.json rope_theta
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
WEIGHT_STD = {"q_proj_weight": 0.0147, "k_proj_weight": 0.0198, "v_proj_weight": 0.0226, "o_proj_weight": 0.0187}
Q_NORM = (1.5, 0.3, 2)  # median, log spread, channels near zero
K_NORM = (1.5, 0.4, 6)
LOW_FREQUENCY_PAIRS = (61, 62, 63)  # rotate by at most 0.002 rad over 8192 positions
MASSIVE_CHANNELS = 3
MASSIVE_SCALE = 0.1  # ordinary tokens' scale on the massive channels, relative to the median channel
MASSIVE_NOISE = 0.01
SPECIAL_VALUE = 0.1
MARKER_MIN_LENGTH = 6  # one top marker per sequence from this length; the second marker sits just before it
K_SPECIAL = 1.0  # key rows c, c2, c3 along the sink, top and second directions
KEY_ROW_RANDOM = 0.2
QUERY_ROW_RANDOM = 0.3
G_Q_SPECIAL = 4.0  # q_norm_weight at c, c2 and c3
G_K_SINK, G_K_TOP, G_K_SECOND = 2.5, 4.3125, 3.984375  # k_norm_weight at c, c2 and c3 (exact in bfloat16)
SINK_HEADS, MARKER_HEADS = 4, 4
SINK_QUERY = (0.9, 1.1)  # strong sink heads: strength along u on row c
WEAK_SINK_QUERY = 0.2  # ordinary heads: uniform [0, 0.2]
MARKER_QUERY = 1.26  # marker heads: strength along u on rows c2 and c3 (the same row)
MARKER_ANTI_SINK = 0.88  # marker heads: strength along -u on row c
MARKER_SELF = 0.5  # marker heads: row c along -sink, so the sink's own query points away from its key
SPECIAL_OTHER_ROWS = 0.15


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Qwen3MoeRotaryEmbedding.forward at positions 0 .. length - 1: [length, dim] cos and sin in bfloat16."""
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


def marker_positions(length, batch, generator, device):
    """Per sequence, the top marker's position in [max(ceil(L / 2), B) + 1, L - 1) and the second marker's just before
    it, B the largest power of two from 64 with B + 3 <= L (0 below 67 tokens); empty below MARKER_MIN_LENGTH tokens."""
    if length < MARKER_MIN_LENGTH:
        return [], []
    block = 64
    while 2 * block + 3 <= length:
        block *= 2
    block = block if block + 3 <= length else 0
    low = max((length + 1) // 2, block) + 1
    tops = (low + torch.randint(0, length - 1 - low, (batch,), generator=generator, device=device)).tolist()
    return tops, [p - 1 for p in tops]


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    half = dim // 2

    # Hidden states: per-channel scales, outlier channels, the mean direction u; special tokens on massive channels.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    outliers, massive = channels[:OUTLIER_CHANNELS], channels[OUTLIER_CHANNELS:OUTLIER_CHANNELS + 3 * MASSIVE_CHANNELS]
    massive = massive.view(3, -1)
    median = scale.median()
    scale[outliers] = OUTLIER_SCALE * median
    scale[massive.flatten()] = MASSIVE_SCALE * median
    scale /= scale.square().mean().sqrt()
    directions = []
    for group in massive:
        d = torch.zeros(hidden, device=device)
        d[group] = torch.randn(MASSIVE_CHANNELS, generator=generator, device=device)
        directions.append(d / d.norm())
    sink, top, second = directions
    shared = _unit(hidden, generator, device)
    shared[massive.flatten()] = 0
    shared /= shared.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    # Every token carries exactly SHARED_NORM along u: the random part's own component along u is removed.
    states.sub_((states @ shared - SHARED_NORM)[..., None] * shared)
    rows = torch.arange(batch, device=device)
    tops, seconds = marker_positions(length, batch, generator, device)
    for positions, direction in (([0] * batch, sink), (tops, top), (seconds, second)):
        if positions:
            at = torch.tensor(positions, device=device)
            states[rows, at] = states[rows, at].mul(MASSIVE_NOISE).add_(hidden ** 0.5 * direction)
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    w_q, w_k = weights["q_proj_weight"], weights["k_proj_weight"]

    # Head roles: 4 strong sink heads and 4 marker heads; the rest are ordinary heads with a weak pull to the sink.
    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads, marker_heads = order[:SINK_HEADS], order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    for h in sink_heads + marker_heads:
        w_q[h * dim:(h + 1) * dim] *= SPECIAL_OTHER_ROWS

    # The sink channel c and the marker channels c2 (top) and c3 (second): low-frequency channels of three different
    # rotary pairs.
    pairs = torch.randperm(len(LOW_FREQUENCY_PAIRS), generator=generator, device=device).tolist()
    halves = torch.randint(0, 2, (3,), generator=generator, device=device).tolist()
    c, c2, c3 = (LOW_FREQUENCY_PAIRS[p] + s * half for p, s in zip(pairs, halves))
    for channel, direction in ((c, sink), (c2, top), (c3, second)):
        w_k[channel::dim] *= KEY_ROW_RANDOM
        w_k[channel::dim] += K_SPECIAL * direction
        # The query rows of the channel and of its rotary partner, which the relative rotation mixes in.
        w_q[channel::dim] *= QUERY_ROW_RANDOM
        w_q[(channel + half) % dim::dim] *= QUERY_ROW_RANDOM
    strength = torch.rand(heads, generator=generator, device=device).mul_(WEAK_SINK_QUERY)
    low, high = SINK_QUERY
    strength[sink_heads] = torch.rand(SINK_HEADS, generator=generator, device=device).mul_(high - low).add_(low)
    strength[marker_heads] = -MARKER_ANTI_SINK
    w_q[c::dim] += strength[:, None] * shared
    for h in marker_heads:
        w_q[h * dim + c2] += MARKER_QUERY * shared
        w_q[h * dim + c3] = w_q[h * dim + c2]
        w_q[h * dim + c] -= MARKER_SELF * sink

    v = weights["v_proj_weight"]
    v[:, massive.flatten()] *= SPECIAL_VALUE
    v -= (v @ shared)[:, None] * shared

    g_q = _norm_weight(dim, *Q_NORM, generator, device)
    g_k = _norm_weight(dim, *K_NORM, generator, device)
    g_q[[c, c2, c3]] = G_Q_SPECIAL
    g_k[c], g_k[c2], g_k[c3] = G_K_SINK, G_K_TOP, G_K_SECOND
    cos, sin = rotary_tables(length, dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": g_q.to(torch.bfloat16), "k_norm_weight": g_k.to(torch.bfloat16)}
