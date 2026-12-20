"""Inputs of Phi-4's attention block (Phi3Attention) in a training step, for its backward, and grad_out. The block's
forward task (gqa_attention_block, scenario of the same name) draws the same inputs without grad_out.

The rotary tables are Phi3RotaryEmbedding's (default RoPE, theta 2.5e5, no scaling) at positions 0 .. seq_len - 1,
computed in float32 (inv_freq on the CPU, as the model builds it) and rounded to bfloat16 as the model passes them to
every layer.

The projections are normal with the checkpoint's per-tensor standard deviations (q 0.017, k 0.022, v 0.0175, o 0.018;
the rows of the fused qkv_proj).

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale on a random 1 in
32 tokens each; plus a context part of 0.7 times that norm that drifts along the sequence (three groups of 32 latent
channels, each the causal moving average of normal noise over the last 16, 128 or 1024 tokens, mapped into the hidden
space by random projections); all times 0.8; plus a component of exactly 6 along a random direction u in every token
(the residual stream's mean direction). Each key/value head reads one context group through a random map into its 128
channels (0.25 times a read whose rows have expected square norm 1), and each of its 4 query heads reads the same group
through the same map with a strength drawn uniform on [0, 0.2], so that queries match the keys of recent tokens.

Three distinct channels of the 4 lowest-frequency rotation pairs (60-63 and 124-127, which turn by at most 0.072 rad
over 8192 positions) carry structure (the sink's and the shift's rows of q_proj_weight keep 0.3 and of k_proj_weight
0.2 of their random entries; the marker channel's rows of k_proj_weight keep all of theirs, of q_proj_weight 0.1):
- The shift (channel c3): every key reads u (1.6 along it), and every query head reads u with the opposite sign, so
  that every logit of a row carries the same shift, drawn per head uniform on [-10, -6].
- The sink (channel c): the first token of every sequence, of about 0.6 of an ordinary token's norm, lies on 16
  random channels (97% of its square norm, the rest u); every key head's row c reads them (1.8 along the sink's
  direction), and every query head's row c reads u with a strength drawn uniform on [0, 0.2], except 4 heads with 0.30
  to 0.39, whose sink logit is about 10 to 13 above the other keys. v_proj_weight's columns at the sink's channels are
  0.2 times the usual and it has no component along u, so the sink's value is about a tenth of an ordinary token's.
- The markers (channel c2): in every sequence, two tokens at distinct random positions hold a marker key, in the first
  sequence in [max(ceil(seq_len / 2), B), seq_len - 1) with B the largest power of two from 64 with B + 3 <= seq_len,
  in the others in [max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)). The top marker's hidden state lies on a
  random direction m, the second's on 0.962 m + sqrt(1 - 0.962^2) w, with w another random direction. Every key
  head's row c2 reads m (0.75 along it), the other rows of k_proj_weight read m with 0.2 of their random entries (a
  rotary part of a fifth of an ordinary key's) and are orthogonal to w, so the second marker's key is 0.962 times the
  top one's. v_proj_weight's component along m is 0.1 of its random draw and along w 2.9 times it, so the top
  marker's value is about a tenth of an ordinary token's and the second's about an ordinary one. The rows c2 of 4
  marker query heads read a third direction r (orthogonal to u) with a strength uniform on [1.55, 1.62]; r is removed
  from every token, and the last token of each sequence and a random 1/32 of the tokens after both markers carry r
  with a norm uniform on [30, 31.5]. In those query rows the top marker's logit is far past 88.7 (exp's float32 range)
  and the second marker's about 9 below it.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient, or 2^-8, a token-sum loss's (2^12
times larger), chosen per draw by a fair coin from the generator, drawn after every other input. In cases whose id ends
in _hardtail the rows of the batch's last 16 tokens are 24 times larger, and those tokens carry no r (they read no
marker).
"""
import torch

ROPE_THETA = 250000.0  # config.json rope_theta (rope_scaling null)
# The checkpoint's per-tensor standard deviations (median over 9 of its 40 layers; README.md, Inputs).
WEIGHT_STD = {"q_proj_weight": 0.017, "k_proj_weight": 0.022, "v_proj_weight": 0.0175, "o_proj_weight": 0.018}
HIDDEN_SCALE = 0.8
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
OUTLIER_EVERY = 32
CONTEXT_WINDOWS = (16, 128, 1024)
CONTEXT_DIM = 32
CONTEXT_NORM = 0.7
CONTEXT_KEY = 0.25
CONTEXT_QUERY = 0.2
SHARED_NORM = 6.0
SHIFT_KEY = 1.6
SHIFT = (-10.0, -6.0)  # per-head logit shift that the shared component gives
SINK_CHANNELS = 16
SINK_SCALE = 0.5
SINK_KEY = 1.8
SINK_VALUE = 0.2
SINK_NOISE = 0.01
SINK_QUERY = 0.2
STRONG_SINK_HEADS = 4
STRONG_SINK_QUERY = (0.30, 0.39)
ROW_RANDOM = {"q_proj_weight": 0.3, "k_proj_weight": 0.2}
LOW_PAIRS = 4  # the shift, sink and marker channels come from the lowest-frequency rotation pairs
MARKER_LOW, MARKER_FIRST_TILE, MARKER_MIN_SPAN = 64, 256, 80
MARKER_KEY = 0.75
MARKER_VALUE = 0.1
MARKER_ORDINARY = 0.2
SECOND_MARKER = 0.962
SECOND_MARKER_VALUE = 2.9
MARKER_HEADS = 4
MARKER_QUERY = (1.55, 1.62)
MARKER_TOKEN = (30.0, 31.5)
MARKER_QUERY_FRACTION = 1 / 32
MARKER_QUERY_RANDOM = 0.1
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
HARDTAIL_TOKENS, HARDTAIL_SCALE = 16, 24.0


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def _orthonormal(vectors, generator, n, device):
    """A random unit vector orthogonal to the given orthonormal ones."""
    x = _unit(n, generator, device)
    for v in vectors:
        x -= (x @ v) * v
    return x / x.norm()


def rotary_tables(length, dim, device):
    """Phi3RotaryEmbedding.forward at positions 0 .. length - 1 (default RoPE, theta 2.5e5): [length, dim] cos and sin
    in bfloat16, inv_freq computed on the CPU in float32 when the model is built."""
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


def _uniform(bounds, size, generator, device):
    low, high = bounds
    return torch.rand(size, generator=generator, device=device).mul_(high - low).add_(low)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    hardtail = case["id"].endswith("_hardtail")
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    shared = _unit(hidden, generator, device)
    sink = torch.zeros(hidden, device=device)
    massive = torch.randperm(hidden, generator=generator, device=device)[:SINK_CHANNELS]
    sink[massive] = torch.randn(SINK_CHANNELS, generator=generator, device=device)
    sink /= sink.norm()
    sink -= (sink @ shared) * shared
    sink /= sink.norm()
    marker = _orthonormal((shared, sink), generator, hidden, device)
    marker_value = _orthonormal((shared, sink, marker), generator, hidden, device)
    reader = _orthonormal((shared, sink, marker, marker_value), generator, hidden, device)
    # Context: per window, CONTEXT_DIM latent channels mapped by a [CONTEXT_DIM, hidden] map of unit-norm rows.
    maps = torch.randn(len(CONTEXT_WINDOWS), CONTEXT_DIM, hidden, generator=generator, device=device)
    maps /= maps.norm(dim=-1, keepdim=True)
    context_scale = CONTEXT_NORM * hidden ** 0.5 / (len(CONTEXT_WINDOWS) * CONTEXT_DIM) ** 0.5
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    # Outlier channels spike on a few tokens each: 8 times the median channel scale on a random 1 in 32 tokens.
    spiking = torch.rand(batch, length, OUTLIER_CHANNELS, generator=generator, device=device) < 1 / OUTLIER_EVERY
    states[..., outliers] *= torch.where(spiking, OUTLIER_SCALE * scale.median() / scale[outliers], 1.0)
    del spiking
    for index, window in enumerate(CONTEXT_WINDOWS):
        latent = _moving_average(torch.randn(batch, length, CONTEXT_DIM, generator=generator, device=device), window)
        states.add_((latent @ maps[index]).mul_(context_scale))
        del latent
    # Only the marker tokens and the marker queries carry the marker directions, and every token carries the same
    # component along the shared direction (added last).
    for direction in (shared, marker, marker_value, reader):
        states -= (states @ direction)[..., None] * direction
    states *= HIDDEN_SCALE
    states[:, 0] = states[:, 0].mul(SINK_NOISE * SINK_SCALE).add_(SINK_SCALE * hidden ** 0.5 * sink)
    # Markers at two distinct random positions: in the first sequence in [max(ceil(seq_len / 2), B), seq_len - 1),
    # with B the largest power of two from 64 with B + 3 <= seq_len, in the others in
    # [max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)).
    prefix = MARKER_LOW
    while 2 * prefix + 3 <= length:
        prefix *= 2
    spans = [(max(-(-length // 2), prefix), length - 1)]
    spans += [(max(MARKER_LOW, min(MARKER_FIRST_TILE, length // 4)), max(length // 2, MARKER_MIN_SPAN))] * (batch - 1)
    second = SECOND_MARKER * marker + (1 - SECOND_MARKER ** 2) ** 0.5 * marker_value
    for b, (low, high) in enumerate(spans):
        top_at, second_at = (low + torch.randperm(high - low, generator=generator, device=device)[:2]).tolist()
        states[b, top_at] = states[b, top_at].mul(SINK_NOISE).add_(hidden ** 0.5 * marker)
        states[b, second_at] = states[b, second_at].mul(SINK_NOISE).add_(hidden ** 0.5 * second)
        after = max(top_at, second_at) + 1
        readers = torch.rand(length - after, generator=generator, device=device) < MARKER_QUERY_FRACTION
        readers[-1] = True
        if hardtail and b == batch - 1:
            readers[-HARDTAIL_TOKENS:] = False  # the scaled tokens (below) are ordinary tokens
        norms = _uniform(MARKER_TOKEN, length - after, generator, device) * readers
        states[b, after:] += norms[:, None] * reader
    states += SHARED_NORM * shared
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    # Each key/value head reads one context window through a random [dim, CONTEXT_DIM] map; its query heads read the
    # same window through the same map, each with its own strength.
    strength = torch.rand(heads, generator=generator, device=device)
    for group in range(kv_heads):
        index = group % len(CONTEXT_WINDOWS)
        read = torch.randn(dim, CONTEXT_DIM, generator=generator, device=device).div_(CONTEXT_DIM ** 0.5) @ maps[index]
        rows = slice(group * dim, (group + 1) * dim)
        weights["k_proj_weight"][rows] += CONTEXT_KEY * read
        for head in range(group * heads // kv_heads, (group + 1) * heads // kv_heads):
            weights["q_proj_weight"][head * dim:(head + 1) * dim] += CONTEXT_QUERY * strength[head] * read
    # Three distinct channels of the LOW_PAIRS lowest-frequency rotation pairs: 60-63 or 124-127.
    picks = torch.randperm(LOW_PAIRS, generator=generator, device=device)[:3].tolist()
    halves = torch.randint(0, 2, (3,), generator=generator, device=device).tolist()
    channel, marker_channel, shift_channel = (half * dim // 2 + dim // 2 - LOW_PAIRS + pick
                                              for half, pick in zip(halves, picks))
    # The second marker's own direction reaches no key: its key is SECOND_MARKER times the top marker's.
    weights["k_proj_weight"] -= (weights["k_proj_weight"] @ marker_value)[:, None] * marker_value
    # The markers' keys keep a fifth of an ordinary key's rotary part, and the top marker's value a tenth of an ordinary
    # token's: the backward's error in a row one-hot on a key scales with that key's value.
    weights["k_proj_weight"] -= (1 - MARKER_ORDINARY) * (weights["k_proj_weight"] @ marker)[:, None] * marker
    weights["v_proj_weight"][:, massive] *= SINK_VALUE
    weights["v_proj_weight"] -= (weights["v_proj_weight"] @ shared)[:, None] * shared
    weights["v_proj_weight"] -= (1 - MARKER_VALUE) * (weights["v_proj_weight"] @ marker)[:, None] * marker
    # The second marker's own direction w carries its value: about an ordinary token's.
    second_read = (SECOND_MARKER_VALUE - 1) * (weights["v_proj_weight"] @ marker_value)
    weights["v_proj_weight"] += second_read[:, None] * marker_value
    # The sink and shift channels keep a fraction of their random entries; the marker channel keeps all of them, so its
    # rows carry ordinary gradients beside the marker rows' cancellation.
    for name, factor in ROW_RANDOM.items():
        for row in (channel, shift_channel):
            weights[name][row::dim] *= factor
    weights["k_proj_weight"][channel::dim] += SINK_KEY * sink
    weights["k_proj_weight"][marker_channel::dim] += MARKER_KEY * marker
    sink_strength = torch.rand(heads, generator=generator, device=device).mul_(SINK_QUERY)
    strong = torch.randperm(heads, generator=generator, device=device)[:STRONG_SINK_HEADS]
    sink_strength[strong] = _uniform(STRONG_SINK_QUERY, STRONG_SINK_HEADS, generator, device)
    weights["q_proj_weight"][channel::dim] += sink_strength[:, None] * shared
    # Every key reads the shared component on shift_channel, and every query head reads it with the opposite sign: a
    # shift of every logit of a row, the same for all of the head's queries.
    weights["k_proj_weight"][shift_channel::dim] += SHIFT_KEY * shared
    shift = _uniform(SHIFT, heads, generator, device)
    weights["q_proj_weight"][shift_channel::dim] += (shift * dim ** 0.5 / (SHIFT_KEY * SHARED_NORM ** 2))[:, None] * shared
    marker_heads = torch.randperm(heads, generator=generator, device=device)[:MARKER_HEADS]
    # Query rows c2 keep a small part of their random entries, so that ordinary rows give a marker an ordinary logit.
    weights["q_proj_weight"][marker_channel::dim] *= MARKER_QUERY_RANDOM
    weights["q_proj_weight"][marker_heads * dim + marker_channel] += (
        _uniform(MARKER_QUERY, MARKER_HEADS, generator, device)[:, None] * reader)
    cos, sin = rotary_tables(length, dim, device)
    # A token-mean loss's output gradient, or a token-sum loss's: a power of two, drawn last.
    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad_out *= TOKEN_SUM_SCALE
    # Cases whose id ends in _hardtail: the batch's last HARDTAIL_TOKENS tokens carry HARDTAIL_SCALE times the gradient.
    if hardtail:
        grad_out[-1, -HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()}, "grad_out": grad_out.to(torch.bfloat16)}
