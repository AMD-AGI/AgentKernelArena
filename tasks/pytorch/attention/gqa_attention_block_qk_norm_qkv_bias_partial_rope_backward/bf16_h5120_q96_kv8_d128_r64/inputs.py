"""Inputs of GLM-4.7's attention block (Glm4MoeAttention) in a training step, for its backward, and grad_out.

The rotary tables are Glm4MoeRotaryEmbedding's (default RoPE, theta 1e6, partial_rotary_factor 0.5: the first 64 of
the 128 channels) at positions 0 .. seq_len - 1, computed in float32 (the inverse frequencies on the CPU, as the model's
initialization computes them) and rounded to bfloat16.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal, normalized
to unit mean square, with 4 random outlier channels that spike to 8 times the median scale on a random 1 in 32 tokens
each; plus a context part of 0.7 times that norm that drifts along the sequence (three groups of 32 latent channels,
each the causal moving average of normal noise over the last 16, 128 or 1024 tokens, mapped into the hidden space by
random projections); all times 0.8; plus a component of norm 3 along a random direction u in every token (the residual
stream's mean direction). Two groups of 32 "massive" channels (0.1 times the median scale for ordinary tokens; u has no
component there) carry special tokens of half an ordinary token's norm: an attention sink at position 0 of every
sequence, on the first group's channels, and, at two distinct random positions, a top marker on the second group's
channels and a second marker on 0.94 times the top marker's direction plus 0.34 times its own direction w (each
special token plus 0.01 times an ordinary token's random part). The markers of the first sequence lie in
[max(ceil(seq_len / 2), B), seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, those of the others
in [max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)); sequences shorter than 82 tokens have none. Spike tokens
carry a component of norm 8 along one of two directions: f_sink on a random 1 in 16 of the ordinary tokens after the
first, f_marker on a random 1 in 16 of the ordinary tokens after both markers (at least one of each per sequence that
has such tokens). u, f_sink, f_marker and w are orthogonal to each other and to the massive channels, and only the tokens
named carry f_sink, f_marker or w. Everything is then scaled by 0.06 (HIDDEN_SCALE), the size the trained input norm's
weights give the block's input.

The projections are normal with the trained checkpoint's standard deviations (q 0.016, k 0.022, v 0.033, o 0.023);
v_proj_weight has no component along u, f_sink or f_marker and 0.2 times the usual on the massive channels, so the
special tokens' values are small. Each key/value head reads one context group through a random map into its 128
channels (0.2 times a read whose rows have expected square norm 1), and each of its 12 query heads reads the same group
through the same map with a strength drawn uniform on [0, 0.12], a component the keys of recent tokens share. The
biases are normal times exp(0.3 z) per element and exp(0.35 z) per head (heavy-tailed, as the trained biases are), with
root mean squares 0.035 (q), 0.022 (k) and 0.007 (v), about half, a fifth and a twentieth of the root mean square of
an ordinary token's projection. q_norm_weight and k_norm_weight follow the trained norms: lognormal around 1.3 with log
spreads 0.3 and 0.35, and 3 and 4 channels near zero.

Special channels: c and c2, one channel of each of two of the rotary pairs 29-31 (channels i and i + 32 of the 64
rotated ones; they turn by at most 0.03 rad over 8192 positions), carry the sink and the markers. k_proj_weight's
columns on the massive channels are 0.2 times the usual; every key head's rows c and c2 also read the sink's and the top
marker's directions with 0.2 (their other entries, and the k bias there, 0.2 times the usual), and k_norm_weight is 3.0
and 4.1875 there (q_norm_weight 4.0; the checkpoint's largest norm weights are 4.09 for q and 4.22 for k), so the
sink's and the top marker's normalized keys lie mostly on their channel, the rest an ordinary rotary part; the second
marker's key, whose w part every key row reads with its random weights, has less of its square norm there, so its
logit is below the top marker's. The query rows c and c2 and their rotary partners, and the q bias there, are 0.1 times
the usual. In 4 "sink" heads row c reads f_sink (strength uniform on [0.5, 0.6]), so that their f_sink spike tokens'
queries point at the sink's key. In 4 "marker" heads row c2 reads f_marker (0.6) and row c reads -f_marker (0.33) and
the sink's direction (-0.1), so that their f_marker spike tokens' queries point at the top marker's key (the second
marker's less, away from the sink's), and the sink's own query points away from its key. The other rows of the
sink and marker heads, and their q bias, are 0.25 times the usual. In the other 88 heads row c reads u with a strength
uniform on [0, 0.2].

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
scaling, or 2^-8, a token-sum loss's (2^12 times larger), chosen per draw by a fair coin from the generator, drawn after
every other input. In a case whose id ends with _hardtail, the batch's last 16 tokens' grad_out (the last sequence's
last 16) is then multiplied by 64 (a power of two, so no rounding changes), which draws no random numbers.
"""
import torch

ROPE_THETA = 1000000.0  # config.json rope_theta
PARTIAL_ROTARY_FACTOR = 0.5  # config.json partial_rotary_factor
HIDDEN_SCALE = 0.06
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
OUTLIER_EVERY = 32
RANDOM_SCALE = 0.8
CONTEXT_WINDOWS = (16, 128, 1024)
CONTEXT_DIM = 32
CONTEXT_NORM = 0.7
CONTEXT_KEY = 0.2
CONTEXT_QUERY = 0.12
SHARED_NORM = 3.0
SPIKE_EVERY = 16
SPIKE_NORM = 8.0
# The checkpoint's per-tensor standard deviations and bias and norm-weight statistics (README.md, Inputs).
WEIGHT_STD = {"q_proj_weight": 0.016, "k_proj_weight": 0.022, "v_proj_weight": 0.033, "o_proj_weight": 0.023}
BIAS_RMS = {"q_proj_bias": 0.035, "k_proj_bias": 0.022, "v_proj_bias": 0.007}
BIAS_ELEMENT_SPREAD, BIAS_HEAD_SPREAD = 0.3, 0.35
Q_NORM = (1.3, 0.3, 3)  # median, log spread, channels near zero
K_NORM = (1.3, 0.35, 4)
LOW_FREQUENCY_PAIRS = (29, 30, 31)
MASSIVE_CHANNELS = 32
SECOND_TOP = 0.94  # the second marker: SECOND_TOP along the top marker's direction, the rest along w
SPECIAL_NORM = 0.5  # special tokens' norm, relative to an ordinary token's
MASSIVE_SCALE = 0.1  # ordinary tokens' scale on the massive channels, relative to the median channel
MASSIVE_NOISE = 0.01
SPECIAL_VALUE = 0.2
MARKER_LOW, MARKER_FIRST_TILE, MARKER_MIN_SPAN = 64, 256, 80
K_SPECIAL = 0.2  # key rows c and c2 along the sink's and the top marker's directions
KEY_MASSIVE = 0.2  # every key row's weights on the massive channels
KEY_ROW_RANDOM = 0.2
QUERY_ROW_RANDOM = 0.1
G_Q_SPECIAL = 4.0  # q_norm_weight at c and c2
G_K_SINK, G_K_MARKER = 3.0, 4.1875  # k_norm_weight at c and c2 (exact in bfloat16)
SINK_HEADS, MARKER_HEADS = 4, 4
SINK_QUERY = (0.5, 0.6)  # sink heads: strength along f_sink on row c
WEAK_SINK_QUERY = 0.2  # ordinary heads: strength along u on row c, uniform [0, 0.2]
MARKER_QUERY = 0.6  # marker heads: strength along f_marker on row c2
MARKER_ANTI_SINK = 0.33  # marker heads: strength along -f_marker on row c
MARKER_SELF = 0.1  # marker heads: row c along -sink, so the sink's own query points away from its key
SPECIAL_OTHER_ROWS = 0.25
GRAD_STD = 2.0 ** -20  # a token-mean loss
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
HARDTAIL_TOKENS, HARDTAIL_SCALE = 16, 64  # cases whose id ends with _hardtail: the batch's last tokens' grad_out


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, head_dim, device):
    """Glm4MoeRotaryEmbedding.forward at positions 0 .. length - 1: [length, rotary_dim] cos and sin in bfloat16."""
    dim = int(head_dim * PARTIAL_ROTARY_FACTOR)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _moving_average(noise, window):
    """Causal moving average over the last `window` tokens of [batch, seq_len, n], scaled to unit variance."""
    total = noise.double().cumsum(1)
    shifted = torch.zeros_like(total)
    shifted[:, window:] = total[:, :-window]
    count = torch.arange(1, noise.shape[1] + 1, device=noise.device).clamp_max(window)
    return ((total - shifted) / count.double().sqrt()[None, :, None]).float()


def _norm_weight(dim, median, spread, near_zero, generator, device):
    weight = torch.randn(dim, generator=generator, device=device).mul_(spread).exp_().mul_(median)
    small = torch.randperm(dim, generator=generator, device=device)[:near_zero]
    weight[small] = torch.rand(near_zero, generator=generator, device=device).mul_(0.1).sub_(0.05)
    return weight


def _bias(n, heads, rms, generator, device):
    """Normal times exp(0.3 z) per element and exp(0.35 z) per head, scaled to root mean square `rms`."""
    bias = torch.randn(n, generator=generator, device=device)
    bias *= torch.randn(n, generator=generator, device=device).mul_(BIAS_ELEMENT_SPREAD).exp_()
    bias *= torch.randn(heads, generator=generator, device=device).mul_(BIAS_HEAD_SPREAD).exp_().repeat_interleave(
        n // heads)
    return bias.mul_(rms / bias.square().mean().sqrt())


def marker_positions(length, late, generator, device):
    """Two distinct random positions, top and second: in [max(ceil(length / 2), B), length - 1) if late, B the largest
    power of two from 64 with B + 3 <= length, else in [max(64, min(256, length / 4)), max(length / 2, 80)). None
    below MARKER_LOW + 18 tokens."""
    if length < MARKER_LOW + 18:
        return None
    if late:
        block = MARKER_LOW
        while 2 * block + 3 <= length:
            block *= 2
        low, high = max((length + 1) // 2, block), length - 1
    else:
        low = max(MARKER_LOW, min(MARKER_FIRST_TILE, length // 4))
        high = max(length // 2, MARKER_MIN_SPAN)
    top, second = (low + torch.randperm(high - low, generator=generator, device=device)[:2]).tolist()
    return top, second


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    rotary = axes["rotary_dim"]
    half = rotary // 2

    # Hidden states: per-channel scales, token-sparse outlier spikes, the drifting context, the mean direction u;
    # special tokens on massive channels; spike tokens along f_sink and f_marker.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    outliers, massive = channels[:OUTLIER_CHANNELS], channels[OUTLIER_CHANNELS:OUTLIER_CHANNELS + 2 * MASSIVE_CHANNELS]
    massive = massive.view(2, -1)
    scale[massive.flatten()] = MASSIVE_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    directions = []
    for group in massive:
        d = torch.zeros(hidden, device=device)
        d[group] = torch.randn(MASSIVE_CHANNELS, generator=generator, device=device)
        directions.append(d / d.norm())
    sink, top = directions
    ordinary = torch.ones(hidden, device=device)
    ordinary[massive.flatten()] = 0
    shared = _unit(hidden, generator, device).mul_(ordinary)
    shared /= shared.norm()
    # Two spike directions and the second marker's own direction w, orthogonal to u, to each other and to the massive
    # channels; only the spike tokens and the second marker carry them.
    others = []
    for _ in range(3):
        f = _unit(hidden, generator, device).mul_(ordinary)
        for other in [shared] + others:
            f -= (f @ other) * other
        others.append(f / f.norm())
    spike_sink, spike_marker, own = others
    spikes = [spike_sink, spike_marker]
    second = SECOND_TOP * top + (1 - SECOND_TOP ** 2) ** 0.5 * own
    # Context: per window, CONTEXT_DIM latent channels mapped by a [CONTEXT_DIM, hidden] map of unit-norm rows off the
    # massive channels.
    maps = torch.randn(len(CONTEXT_WINDOWS), CONTEXT_DIM, hidden, generator=generator, device=device).mul_(ordinary)
    maps /= maps.norm(dim=-1, keepdim=True)
    context_scale = CONTEXT_NORM * hidden ** 0.5 / (len(CONTEXT_WINDOWS) * CONTEXT_DIM) ** 0.5
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    spiking = torch.rand(batch, length, OUTLIER_CHANNELS, generator=generator, device=device) < 1 / OUTLIER_EVERY
    states[..., outliers] *= torch.where(spiking, OUTLIER_SCALE * scale.median() / scale[outliers], 1.0)
    del spiking
    for index, window in enumerate(CONTEXT_WINDOWS):
        latent = _moving_average(torch.randn(batch, length, CONTEXT_DIM, generator=generator, device=device), window)
        states.add_((latent @ maps[index]).mul_(context_scale))
        del latent
    for direction in [shared] + others:
        states -= (states @ direction)[..., None] * direction
    states *= RANDOM_SCALE
    states.add_(SHARED_NORM * shared)
    positions = torch.arange(length, device=device)
    marks = [marker_positions(length, b == 0, generator, device) for b in range(batch)]
    special = torch.zeros(batch, length, dtype=torch.bool, device=device)
    special[:, 0] = True
    after = torch.full((batch,), length, device=device)
    for b, mark in enumerate(marks):
        if mark is not None:
            special[b, list(mark)] = True
            after[b] = max(mark)
    # Spike tokens: f_sink on ordinary tokens after the first, f_marker on ordinary tokens after both markers; a random
    # 1 in 16 of them, at least one per sequence that has such tokens.
    for f, eligible in ((spike_sink, (positions > 0)[None].expand(batch, -1)),
                        (spike_marker, positions[None] > after[:, None])):
        eligible = eligible & ~special
        draw = torch.rand(batch, length, generator=generator, device=device)
        draw[~eligible] = 2.0
        hit = draw < 1 / SPIKE_EVERY
        hit[torch.arange(batch, device=device), draw.argmin(-1)] = True
        states.add_((hit & eligible)[..., None] * f, alpha=SPIKE_NORM)
        del draw, hit
    for b, mark in enumerate(marks):
        for at, direction in [(0, sink)] + ([] if mark is None else [(mark[0], top), (mark[1], second)]):
            states[b, at] = states[b, at].mul(MASSIVE_NOISE * SPECIAL_NORM).add_(SPECIAL_NORM * hidden ** 0.5 * direction)
    hidden_states = states.mul_(HIDDEN_SCALE).to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    w_q, w_k = weights["q_proj_weight"], weights["k_proj_weight"]
    biases = {"q_proj_bias": _bias(heads * dim, heads, BIAS_RMS["q_proj_bias"], generator, device),
              "k_proj_bias": _bias(kv_heads * dim, kv_heads, BIAS_RMS["k_proj_bias"], generator, device),
              "v_proj_bias": _bias(kv_heads * dim, kv_heads, BIAS_RMS["v_proj_bias"], generator, device)}
    b_q, b_k = biases["q_proj_bias"], biases["k_proj_bias"]
    # Each key/value head reads one context window through a random [dim, CONTEXT_DIM] map; its query heads read the
    # same window through the same map, each with its own strength.
    strength = torch.rand(heads, generator=generator, device=device)
    for group in range(kv_heads):
        index = group % len(CONTEXT_WINDOWS)
        read = torch.randn(dim, CONTEXT_DIM, generator=generator, device=device).div_(CONTEXT_DIM ** 0.5) @ maps[index]
        w_k[group * dim:(group + 1) * dim] += CONTEXT_KEY * read
        for head in range(group * heads // kv_heads, (group + 1) * heads // kv_heads):
            w_q[head * dim:(head + 1) * dim] += CONTEXT_QUERY * strength[head] * read

    # Head roles: 4 sink heads and 4 marker heads; the rest are ordinary heads with a weak pull to the sink.
    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads, marker_heads = order[:SINK_HEADS], order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    for h in sink_heads + marker_heads:
        w_q[h * dim:(h + 1) * dim] *= SPECIAL_OTHER_ROWS
        b_q[h * dim:(h + 1) * dim] *= SPECIAL_OTHER_ROWS

    # The sink channel c and the marker channel c2: low-frequency channels of two different rotary pairs.
    pairs = torch.randperm(len(LOW_FREQUENCY_PAIRS), generator=generator, device=device)[:2].tolist()
    halves = torch.randint(0, 2, (2,), generator=generator, device=device).tolist()
    c, c2 = (LOW_FREQUENCY_PAIRS[p] + s * half for p, s in zip(pairs, halves))
    w_k[:, massive.flatten()] *= KEY_MASSIVE
    for channel, direction in ((c, sink), (c2, top)):
        w_k[channel::dim] *= KEY_ROW_RANDOM
        w_k[channel::dim] += K_SPECIAL * direction
        b_k[channel::dim] *= KEY_ROW_RANDOM
        # The query rows of the channel and of its rotary partner, which the relative rotation mixes in.
        for row in (channel, (channel + half) % rotary):
            w_q[row::dim] *= QUERY_ROW_RANDOM
            b_q[row::dim] *= QUERY_ROW_RANDOM
    weak = torch.rand(heads, generator=generator, device=device).mul_(WEAK_SINK_QUERY)
    weak[sink_heads + marker_heads] = 0
    w_q[c::dim] += weak[:, None] * shared
    low, high = SINK_QUERY
    sink_strength = torch.rand(SINK_HEADS, generator=generator, device=device).mul_(high - low).add_(low)
    for h, s in zip(sink_heads, sink_strength.tolist()):
        w_q[h * dim + c] += s * spike_sink
    for h in marker_heads:
        w_q[h * dim + c2] += MARKER_QUERY * spike_marker
        w_q[h * dim + c] -= MARKER_ANTI_SINK * spike_marker + MARKER_SELF * sink

    v = weights["v_proj_weight"]
    v[:, massive.flatten()] *= SPECIAL_VALUE
    for direction in [shared] + spikes:
        v -= (v @ direction)[:, None] * direction

    q_norm = _norm_weight(dim, *Q_NORM, generator, device)
    k_norm = _norm_weight(dim, *K_NORM, generator, device)
    q_norm[[c, c2]] = G_Q_SPECIAL
    k_norm[c], k_norm[c2] = G_K_SINK, G_K_MARKER
    cos, sin = rotary_tables(length, dim, device)
    # A token-mean loss's output gradient, or a token-sum loss's: a power of two, drawn last.
    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    if case["id"].endswith("_hardtail"):  # the last sequence's last tokens; draws no random numbers
        grad_out[-1, -HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            **{name: b.to(torch.bfloat16) for name, b in biases.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
