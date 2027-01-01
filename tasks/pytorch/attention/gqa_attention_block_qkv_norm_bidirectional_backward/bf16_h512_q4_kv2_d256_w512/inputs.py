"""Inputs of EmbeddingGemma 2's sliding-window attention block backward in a training step of its text encoder.

The rotary tables are EmbeddingGemma2RotaryEmbedding's for sliding_attention layers (default RoPE, theta 1e4, over all
256 channels of a head) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16, as
EmbeddingGemma2TextModel passes them to every sliding-attention layer.

hidden_states is the layer's input_layernorm output, an RMS norm (epsilon 1e-6) of a synthetic residual stream: normal,
each channel scaled by exp(0.25 z), z standard normal, normalized to unit mean square, plus a component of norm 3 along
a random direction u shared by every token (the residual stream's mean direction). A random 1/16 of the tokens have a
spike of norm sqrt(512) along a direction spread over 8 channels (token-sparse spikes, so that the weight gradients'
rows stay even). The first and last token of every sequence (<bos> and <eos>) lie almost entirely on 64 random
"massive" channels each, equal magnitudes with random signs (a norm of 60 sqrt(3) before the RMS norm). The spike and
massive channels are quiet (0.05 times the median scale) in every other token, and u is zero on them. The norm's weight
is log-normal with median 5 and log-spread 0.35 (trained input_layernorm weights: medians 3.1 to 7.6 over the sliding
layers).

The projections are normal with the trained checkpoint's median standard deviations (q 0.044, k 0.0445, v 0.0445,
o 0.0317). q_norm_weight and k_norm_weight are 0.5 exp(0.1 z) and 0.25 exp(0.1 z): the checkpoint's product of the two
(trained, every channel of a sliding layer has the same value, q 0.94 to 1.04 and k 0.120 to 0.132, a product of
about 0.125), split so that neither weight's mean is near 1. Every logit stays below 256 * R * max(q_norm_weight) *
max(k_norm_weight), where R = 1 + 361/65536 (about 1.005508) is the largest cos^2 + sin^2 of the bfloat16 rotary
tables (the rotation scales a rotary pair's square norm by it), far below 88.7, where exp overflows float32.

Random weights give nearly uniform attention, which hides window, scale and rotation errors. A logit is the dot product
of two RMS-normalized heads, so the generator sets what share of a head's square norm lies in chosen rotary pairs
(channels i and i + 128) whose rows also read a chosen direction; the rows keep their random draw, so every token
keeps an ordinary value in them. The two key/value heads take two roles, in a random order per
draw:
- edge group: in rotary pairs 4, 6, .., 80 (periods 8 to 1987 positions) the key rows and the rows of both query heads
  read u, the queries at phases that put the largest logit at distance +512.5 in one query head and -512.5 in the
  other (in a random order), between the window's farthest key on that side and the first key past it;
- mixed group: in rotary pairs 100 .. 127 (at most 0.4 radians over 512 positions) the key rows read the massive
  directions of <bos> and <eos> and the rows of one query head (the sink head) read u, so that <bos> and <eos> take
  logits of nominally 12 to 17 and 8 to 12 (SINK_LOGIT) from the queries within
  reach; in rotary pairs 0, 2, .., 46 the key rows and the rows of the other query head (the neighbour head) read u at
  phases that put the largest logit at distance +1 or -1 (drawn per draw).

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
scaling, times 2^12 (a token-sum loss's) on a fair coin drawn after every other input. In the cases whose id ends in
_tails, every sequence's last 16 tokens carry 64 times that gradient, so that a sequence's and the batch's last
queries and keys weigh more in the weight gradients' sums (no other input changes, and no random number is drawn
for it).
"""
import math

import torch

ROPE_THETA = 10000.0  # rope_parameters["sliding_attention"]["rope_theta"]
SLIDING_WINDOW = 512
NORM_EPS = 1e-6  # rms_norm_eps of input_layernorm
CHANNEL_SPREAD = 0.25
SPIKE_FRACTION = 1 / 16  # tokens with a spike component (token-sparse spikes)
SPIKE_CHANNELS = 8
SPIKE_NORM = 1.0  # times sqrt(hidden_size), the norm of the token's normalized residual
SHARED_NORM = 3.0
MASSIVE_CHANNELS = 64
MASSIVE_VALUE = 60.0 * (3 / 64) ** 0.5  # 64 channels whose norm is that of 3 channels at 60
MASSIVE_QUIET = 0.05  # scale of the massive and spike channels in the other tokens, relative to the median channel
LN_WEIGHT_MEDIAN, LN_WEIGHT_SPREAD, LN_WEIGHT_HIGH, LN_HIGH_CHANNELS = 5.0, 0.35, 40.0, 0
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
TAIL = 16  # _tails cases: every sequence's last TAIL tokens carry TAIL_SCALE times the output gradient
TAIL_SCALE = 64.0
WEIGHT_STD = {"q": 0.044, "k": 0.0445, "v": 0.0445, "o": 0.0317}
Q_NORM = 0.5
K_NORM = 0.25
NORM_SPREAD = 0.1
EDGE_PAIRS = range(4, 81, 2)
EDGE_DISTANCE = SLIDING_WINDOW + 0.5
EDGE_SHARE = 0.6  # share of an edge head's (query or key) square norm in EDGE_PAIRS
SINK_PAIRS = range(100, 128)
SINK_Q_SHARE = 0.6
SINK_LOGIT = {"bos": (12.0, 17.0), "eos": (8.0, 12.0)}
NEIGHBOUR_PAIRS = range(0, 47, 2)
NEIGHBOUR_Q_SHARE = 0.35
NEIGHBOUR_K_SHARE = 0.45


def _unit(v):
    return v / v.norm()


def rotary_tables(length, dim, device):
    """EmbeddingGemma2RotaryEmbedding.forward for sliding_attention at positions 0 .. length - 1: [length, dim] cos and
    sin in bfloat16 (attention scaling 1)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _read(rows, pairs, half, direction, size, phases):
    """Rotary pairs (p, p + half) of one head's rows also read ``direction``: size (cos, sin) of the pair's phase,
    added to the rows' random draw, so that every token keeps an ordinary value in them."""
    for pair, phase in zip(pairs, phases):
        rows[pair] += size * math.cos(phase) * direction
        rows[pair + half] += size * math.sin(phase) * direction


def _size(share, pairs, other_square, read_square):
    """Row size that puts ``share`` of a head's expected square norm in ``pairs`` rows reading a direction of mean
    square projection ``read_square``, when its other rows hold ``other_square``."""
    return math.sqrt(share / (1 - share) * other_square / (2 * len(pairs) * read_square))


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group, half = heads // kv_heads, dim // 2

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    def rand():
        return float(torch.rand(1, generator=generator, device=device))

    # The residual stream and its input_layernorm RMS norm.
    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    spike_channels = channels[:SPIKE_CHANNELS]
    massive = {"bos": channels[SPIKE_CHANNELS:SPIKE_CHANNELS + MASSIVE_CHANNELS],
               "eos": channels[SPIKE_CHANNELS + MASSIVE_CHANNELS:SPIKE_CHANNELS + 2 * MASSIVE_CHANNELS]}
    quiet = channels[:SPIKE_CHANNELS + 2 * MASSIVE_CHANNELS]
    median = scale.median()
    scale[quiet] = MASSIVE_QUIET * median
    scale /= scale.square().mean().sqrt()
    signs = {name: torch.randint(0, 2, (MASSIVE_CHANNELS,), generator=generator, device=device) * 2.0 - 1.0
             for name in massive}
    shared = randn(hidden)
    shared[quiet] = 0.0
    shared = _unit(shared)
    spike = torch.zeros(hidden, device=device)
    spike[spike_channels] = randn(SPIKE_CHANNELS)
    spike = _unit(spike)
    ln_weight = randn(hidden).mul_(LN_WEIGHT_SPREAD).exp_().mul_(LN_WEIGHT_MEDIAN)
    if LN_HIGH_CHANNELS:
        ln_weight[channels[-LN_HIGH_CHANNELS:]] = LN_WEIGHT_HIGH

    residual = randn(batch, length, hidden).mul_(scale).add_(SHARED_NORM * shared)
    spiked = torch.rand(batch, length, 1, generator=generator, device=device) < SPIKE_FRACTION
    residual.add_(spiked * (SPIKE_NORM * hidden ** 0.5 * spike))
    del spiked
    for name, position in (("bos", 0), ("eos", length - 1)):
        residual[:, position].mul_(0.1)
        residual[:, position, massive[name]] += MASSIVE_VALUE * signs[name]
    states = residual * (residual.square().mean(-1, keepdim=True) + NORM_EPS).rsqrt() * ln_weight
    del residual
    # Directions the shared component and each sink's massive channels take in hidden_states, and their sizes.
    u_dir = _unit(ln_weight * shared)
    middle = states[:, 1:-1]
    u_square = float((middle @ u_dir).square().mean())
    token_square = float(middle.square().sum(-1).mean())
    sink_dir, sink_square, sink_token_square = {}, {}, {}
    for name, position in (("bos", 0), ("eos", length - 1)):
        sink_dir[name] = _unit(states[:, position].mean(0))
        sink_square[name] = float((states[:, position] @ sink_dir[name]).square().mean())
        sink_token_square[name] = float(states[:, position].square().sum(-1).mean())
    hidden_states = states.to(torch.bfloat16)
    del states, middle

    w = {name: randn(*shape).mul_(WEIGHT_STD[name]) for name, shape in
         (("q", (heads * dim, hidden)), ("k", (kv_heads * dim, hidden)), ("v", (kv_heads * dim, hidden)),
          ("o", (hidden, heads * dim)))}

    def head(name, h):
        return w[name][h * dim:(h + 1) * dim]

    def other_square(name, pairs):
        # Expected square norm of a head's random rows (all of them: the chosen pairs keep their draw) over a token of
        # the sequence's middle.
        return dim * WEIGHT_STD[name] ** 2 * token_square

    edge_group = 0 if rand() < 0.5 else 1
    mixed_group = 1 - edge_group

    # Edge group: largest logit at distance +-512.5 in its two query heads.
    k_phases = [rand() * 2 * math.pi for _ in EDGE_PAIRS]
    k_size = _size(EDGE_SHARE, EDGE_PAIRS, other_square("k", EDGE_PAIRS), u_square)
    _read(head("k", edge_group), EDGE_PAIRS, half, u_dir, k_size, k_phases)
    q_size = _size(EDGE_SHARE, EDGE_PAIRS, other_square("q", EDGE_PAIRS), u_square)
    sign = 1.0 if rand() < 0.5 else -1.0
    for j in range(group):
        distance = sign * EDGE_DISTANCE * (1 if j == 0 else -1)
        # Over a pair, q . k at distance d (key minus query position) is |q| |k| cos(phase_q - phase_k - d theta):
        # largest at d = (phase_q - phase_k) / theta.
        phases = [phase + distance * ROPE_THETA ** (-2 * pair / dim) for pair, phase in zip(EDGE_PAIRS, k_phases)]
        _read(head("q", edge_group * group + j), EDGE_PAIRS, half, u_dir, q_size, phases)

    # Mixed group: a sink head and a neighbour head.
    sink_head = mixed_group * group + (0 if rand() < 0.5 else 1)
    neighbour_head = mixed_group * group + (1 if sink_head % group == 0 else 0)
    k_rows = head("k", mixed_group)
    nb_phases = [rand() * 2 * math.pi for _ in NEIGHBOUR_PAIRS]
    nb_k_size = _size(NEIGHBOUR_K_SHARE, NEIGHBOUR_PAIRS,
                      other_square("k", list(NEIGHBOUR_PAIRS) + list(SINK_PAIRS)), u_square)
    _read(k_rows, NEIGHBOUR_PAIRS, half, u_dir, nb_k_size, nb_phases)
    nb_distance = 1.0 if rand() < 0.5 else -1.0
    _read(head("q", neighbour_head), NEIGHBOUR_PAIRS, half, u_dir,
          _size(NEIGHBOUR_Q_SHARE, NEIGHBOUR_PAIRS, other_square("q", NEIGHBOUR_PAIRS), u_square),
          [phase + nb_distance * ROPE_THETA ** (-2 * pair / dim) for pair, phase in zip(NEIGHBOUR_PAIRS, nb_phases)])
    sink_phases = [rand() * 2 * math.pi for _ in SINK_PAIRS]
    _read(head("q", sink_head), SINK_PAIRS, half, u_dir,
          _size(SINK_Q_SHARE, SINK_PAIRS, other_square("q", SINK_PAIRS), u_square), sink_phases)
    # The sink logit is about 256 * Q_NORM * K_NORM * sqrt(q share * key share) at the sink: the key share it needs.
    reads = torch.zeros(hidden, device=device)
    for name, (low, high) in SINK_LOGIT.items():
        logit = low + rand() * (high - low)
        share = min(0.95, (logit / (dim * Q_NORM * K_NORM)) ** 2 / SINK_Q_SHARE)
        other = dim * WEIGHT_STD["k"] ** 2 * sink_token_square[name]
        reads += _size(share, SINK_PAIRS, other, sink_square[name]) * sink_dir[name]
    _read(k_rows, SINK_PAIRS, half, reads, 1.0, sink_phases)

    q_norm = randn(dim).mul_(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = randn(dim).mul_(NORM_SPREAD).exp_().mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)
    grad_out = randn(batch, length, hidden).mul_(GRAD_STD)
    # The loss's magnitude, a fair coin drawn last: a token-mean loss or a token-sum loss (2^12 times larger).
    if rand() < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    if case["id"].endswith("_tails"):
        grad_out[:, -TAIL:] *= TAIL_SCALE
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{f"{name}_proj_weight": w[name].to(torch.bfloat16) for name in ("q", "k", "v", "o")},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
