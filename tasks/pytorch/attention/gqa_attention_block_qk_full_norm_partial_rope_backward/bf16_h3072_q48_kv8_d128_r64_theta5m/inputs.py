"""Inputs of MiniMax-M2.7's attention block (MiniMaxM2Attention) in a training step, and the gradient of its output.

The rotary tables are MiniMaxM2RotaryEmbedding's (default RoPE, theta 5e6, rotary_dim 64 of the 128 channels) at
positions 0 .. seq_len - 1, computed in float32 (the inverse frequencies on the CPU, as the model's initialization
computes them) and rounded to bfloat16.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale on a random 1 in
32 tokens each; plus a context part of 0.7 times that norm that drifts along the sequence (three groups of 32 latent
channels, each the causal moving average of normal noise over the last 16, 128 or 1024 tokens, mapped into the hidden
space by random projections); all times 0.8; plus a component of norm 3 along a random direction u in every token (the
residual stream's mean direction). Two groups of 32 "massive" channels (0.1 times the median scale for ordinary tokens;
u has no component there) carry special tokens of half an ordinary token's norm (99.99% of their square norm on their
group): an attention sink at position 0 of every sequence, on the first group's channels, and two markers in every
sequence, a top marker on the second group's channels and a second marker on 0.94 times the top marker's direction
plus 0.34 times its own direction w. The markers sit at two distinct random positions: in the batch's first sequence
in [max(ceil(seq_len / 2), B), seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len; in the other
sequences in [max(64, min(256, seq_len // 4)), max(seq_len // 2, 80)). Spike tokens carry a component of norm 8 along
one of two directions: f_sink on a random 1 in 16 of the ordinary tokens after the first, f_marker on a random 1 in 16
of the ordinary tokens after both markers (at least one of each per sequence). u, f_sink, f_marker and w are
orthogonal to each other and to the massive channels; the random parts have no component along them.

The checkpoint's license is not Apache-2.0 or MIT, so the projections take the configuration's initializer_range:
normal with standard deviation 0.02. v_proj_weight's columns on the massive channels are 0.2 times the usual (a special
token's value is about a tenth of an ordinary one). Each key/value head reads one context group through a random map
into its 128 channels (0.3 times a unit-norm read), and each of its 6 query heads reads the same group through the
same map with a strength drawn uniform on [0, 0.17], so that queries prefer the keys of recent tokens. q_norm_weight
[6144] and k_norm_weight [1024] are lognormal around 1.0 (their initialization value) with log spreads 0.3 and 0.4,
with 3 and 6 channels of every head's 128 uniform on [-0.05, 0.05], drawn independently for every head's slice.

Special channels: c and c2, two of the channels 64-127 that the partial rotary embedding leaves unchanged, carry the
sink and the markers. k_proj_weight's columns on the massive channels are 0.2 times the usual; every key head's rows c
and c2 read the sink's and the top marker's directions with 0.2 (their other entries 0.2 times the usual), and
k_norm_weight is 2.5 and 3.703125 there in every key head, so the sink's and the top marker's normalized keys lie mostly
on their channels; the second marker's key, whose w part every key row reads with its random weights, has less of its
square norm there. The query rows c and c2 are 0.1 times the usual in every head. In 3 "sink" heads row c reads f_sink
(strength uniform on [1.7, 1.9]): their f_sink spike tokens' queries read the sink. In 3 "marker" heads row c2 reads
f_marker (1.5) and row c reads -f_marker (0.9) and the sink's direction (-0.4): their f_marker spike tokens' queries
read the top marker, the second marker some logits below it and the sink far below; the sink's own query there has a
large negative logit on its only key. q_norm_weight is 3.0 on c and c2 of these 6 heads (the other heads keep ordinary
norm weights there), and their other rows are 0.25 times the usual. In the other 42 heads row c reads u with a strength
uniform on [0, 0.2]. The norms span all heads of a token, so the special heads' large rows also set the scale of every
other head's queries on the spike tokens.

grad_out is drawn after every other input: normal with standard deviation 2^-20 (a token-mean loss's residual-stream
gradient in bfloat16 training without loss scaling); in cases whose id ends in _hardtail the batch's last 16 token rows
are 32 times larger (keyed on that suffix; no random number is drawn for it). Then a fair coin multiplies the whole
gradient by 2^12 (a token-sum loss's magnitude). Last, a random 1 in 64 of the tokens that are not special tokens and
not among the last 64 of their sequence get an exactly zero gradient row (tokens left out of the loss).
"""
import torch

ROPE_THETA = 5000000.0  # config.json rope_theta
INITIALIZER_RANGE = 0.02  # MiniMaxM2Config default
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
OUTLIER_EVERY = 32
HIDDEN_SCALE = 0.8
CONTEXT_WINDOWS = (16, 128, 1024)
CONTEXT_DIM = 32
CONTEXT_NORM = 0.7
CONTEXT_KEY = 0.3
CONTEXT_QUERY = 0.17
SHARED_NORM = 3.0
SPIKE_EVERY = 16
SPIKE_NORM = 8.0
Q_NORM = (1.0, 0.3, 3)  # median (the initialization value), log spread, channels near zero per head
K_NORM = (1.0, 0.4, 6)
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
G_Q_SPECIAL = 3.0  # q_norm_weight at c and c2 of the sink and marker heads
G_K_SINK, G_K_MARKER = 2.5, 3.703125  # k_norm_weight at c and c2 of every key head
SINK_HEADS, MARKER_HEADS = 3, 3
SINK_QUERY = (1.7, 1.9)  # sink heads: strength along f_sink on row c
WEAK_SINK_QUERY = 0.2  # ordinary heads: strength along u on row c, uniform [0, 0.2]
MARKER_QUERY = 1.5  # marker heads: strength along f_marker on row c2
MARKER_ANTI_SINK = 0.9  # marker heads: strength along -f_marker on row c
MARKER_SELF = 0.4  # marker heads: row c along -sink, so the sink's own query points away from its key
SPECIAL_OTHER_ROWS = 0.25


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """MiniMaxM2RotaryEmbedding.forward at positions 0 .. length - 1: [length, rotary_dim] cos and sin in bfloat16."""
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


def _norm_weight(n, dim, median, spread, near_zero, generator, device):
    """[n * dim] norm weights: lognormal, with near_zero channels of every head's dim uniform on [-0.05, 0.05]."""
    weight = torch.randn(n, dim, generator=generator, device=device).mul_(spread).exp_().mul_(median)
    small = torch.rand(n, dim, generator=generator, device=device).argsort(-1)[:, :near_zero]
    weight.scatter_(1, small, torch.rand(n, near_zero, generator=generator, device=device).mul_(0.1).sub_(0.05))
    return weight.view(-1)


def marker_positions(length, first, generator, device):
    """Two distinct random positions, the top marker's and the second marker's.

    In the first sequence of the batch (first=True) they lie in [max(ceil(length / 2), B), length - 1), B the largest
    power of two from 64 with B + 3 <= length; in the others in [max(64, min(256, length // 4)), max(length // 2, 80))."""
    if first:
        block = 64
        while 2 * block + 3 <= length:
            block *= 2
        low, high = max(-(-length // 2), block), length - 1
    else:
        low = max(MARKER_LOW, min(MARKER_FIRST_TILE, length // 4))
        high = max(length // 2, MARKER_MIN_SPAN)
    top, second = (low + torch.randperm(high - low, generator=generator, device=device)[:2]).tolist()
    return top, second


def block_inputs(case, generator, device):
    """hidden_states, the rotary tables and the module's parameters, and the special tokens' positions."""
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    rotary = axes["rotary_dim"]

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
    states *= HIDDEN_SCALE
    states.add_(SHARED_NORM * shared)
    positions = torch.arange(length, device=device)
    marks = [marker_positions(length, b == 0, generator, device) for b in range(batch)]
    after = torch.tensor([max(m) for m in marks], device=device)
    rows = torch.arange(batch, device=device)
    special = torch.zeros(batch, length, dtype=torch.bool, device=device)
    special[:, 0] = True
    special[rows, torch.tensor([m[0] for m in marks], device=device)] = True
    special[rows, torch.tensor([m[1] for m in marks], device=device)] = True
    # Spike tokens: f_sink on ordinary tokens after the first, f_marker on ordinary tokens after both markers; a random
    # 1 in 16 of them, at least one per sequence.
    for f, eligible in ((spike_sink, (positions > 0)[None].expand(batch, -1)),
                        (spike_marker, positions[None] > after[:, None])):
        eligible = eligible & ~special
        draw = torch.rand(batch, length, generator=generator, device=device)
        draw[~eligible] = 2.0
        hit = draw < 1 / SPIKE_EVERY
        hit[rows, draw.argmin(-1)] = True
        states.add_((hit & eligible)[..., None] * f, alpha=SPIKE_NORM)
        del draw, hit
    for at, direction in (([0] * batch, sink), ([m[0] for m in marks], top), ([m[1] for m in marks], second)):
        at = torch.tensor(at, device=device)
        states[rows, at] = states[rows, at].mul(MASSIVE_NOISE * SPECIAL_NORM).add_(
            SPECIAL_NORM * hidden ** 0.5 * direction)
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(INITIALIZER_RANGE)
    w_q, w_k = weights["q_proj_weight"], weights["k_proj_weight"]
    # Each key/value head reads one context window through a random [dim, CONTEXT_DIM] map; its query heads read the
    # same window through the same map, each with its own strength.
    strength = torch.rand(heads, generator=generator, device=device)
    for group in range(kv_heads):
        index = group % len(CONTEXT_WINDOWS)
        read = torch.randn(dim, CONTEXT_DIM, generator=generator, device=device).div_(CONTEXT_DIM ** 0.5) @ maps[index]
        w_k[group * dim:(group + 1) * dim] += CONTEXT_KEY * read
        for head in range(group * heads // kv_heads, (group + 1) * heads // kv_heads):
            w_q[head * dim:(head + 1) * dim] += CONTEXT_QUERY * strength[head] * read

    # Head roles: 3 sink heads and 3 marker heads; the rest are ordinary heads with a weak pull to the sink.
    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads, marker_heads = order[:SINK_HEADS], order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    for h in sink_heads + marker_heads:
        w_q[h * dim:(h + 1) * dim] *= SPECIAL_OTHER_ROWS

    # The sink channel c and the marker channel c2: two of the channels the rotary embedding leaves unchanged.
    c, c2 = (rotary + torch.randperm(dim - rotary, generator=generator, device=device)[:2]).tolist()
    w_k[:, massive.flatten()] *= KEY_MASSIVE
    for channel, direction in ((c, sink), (c2, top)):
        w_k[channel::dim] *= KEY_ROW_RANDOM
        w_k[channel::dim] += K_SPECIAL * direction
        w_q[channel::dim] *= QUERY_ROW_RANDOM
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

    weights["v_proj_weight"][:, massive.flatten()] *= SPECIAL_VALUE

    q_norm = _norm_weight(heads, dim, *Q_NORM, generator, device)
    k_norm = _norm_weight(kv_heads, dim, *K_NORM, generator, device)
    for h in sink_heads + marker_heads:  # the other heads keep ordinary norm weights on these channels
        q_norm[h * dim + c], q_norm[h * dim + c2] = G_Q_SPECIAL, G_Q_SPECIAL
    k_norm[c::dim], k_norm[c2::dim] = G_K_SINK, G_K_MARKER
    cos, sin = rotary_tables(length, rotary, device)
    inputs = {"hidden_states": hidden_states, "cos": cos, "sin": sin,
              **{name: w.to(torch.bfloat16) for name, w in weights.items()},
              "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16)}
    return inputs, special


GRAD_STD = 2.0 ** -20  # a token-mean loss
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, with probability 1/2 per draw
HARDTAIL_TOKENS = 16
HARDTAIL_SCALE = 32.0
ZERO_EVERY = 64  # tokens whose grad_out row is exactly zero
ZERO_TAIL = 64  # never among the last ZERO_TAIL tokens of a sequence


def make_inputs(case, inputs, generator, device):
    block, special = block_inputs(case, generator, device)
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    grad = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if str(case["id"]).endswith("_hardtail"):
        grad.view(-1, hidden)[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad *= TOKEN_SUM_SCALE
    zero = torch.rand(batch, length, generator=generator, device=device) < 1 / ZERO_EVERY
    zero[:, max(length - ZERO_TAIL, 0):] = False
    zero &= ~special
    grad[zero] = 0.0
    return {"grad_out": grad.to(torch.bfloat16), **block}
