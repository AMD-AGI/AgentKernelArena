"""Inputs of GPT-OSS-120B's sliding-window attention block in a training step, for its backward.

grad_out, drawn first, is normal with standard deviation 2^-20 (a token-mean loss's residual-stream gradient in bfloat16
training without loss scaling), independent of the other inputs. In cases whose id ends in _hardtail the batch's last 64
tokens' grad_out rows are 16 times larger.

The rotary tables are GptOssRotaryEmbedding's (YaRN: theta 150000, factor 32, beta_fast 32, beta_slow 1, 4096 original
positions, truncate false) at positions 0 .. seq_len - 1, computed in float32, multiplied by the attention scaling
0.1 ln 32 + 1 and rounded to bfloat16, as the model passes them to every layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along
a random direction u shared by every token (the residual stream's mean direction). Marker tokens, the first at a
random position from 32 to 96 of every sequence and then one every 128 to 255 positions (so a window of 128 keys holds
at most one), lie almost entirely on 3 random "massive" channels. (The marker heads give a window holding a marker a
one-hot softmax row, whose gradients cancel to rounding noise; with a marker at position 0 every query of a sequence of
128 tokens would see one, and those heads' query gradients would be rounding noise throughout.)

The projections are normal with the trained checkpoint's median standard deviations over its sliding-attention layers
(q 0.016, k 0.0065, v 0.07, o 0.3), the biases likewise (q 0.3, v 0.28, o 0.6; k 0.1, where the checkpoint's are zero),
and the sinks normal with mean 1.4 and standard deviation 0.7. The columns of the massive channels are 0.01 times the
usual in the q, k and v projections, v_proj_weight has no component along u, and o_proj_weight's columns keep their
means over the output channels. Structure, through rotary pairs
(channel c with c + 32) that the generator gives a role (the other entries of those rows are 0.3 times the usual):
- every key/value head's other key rows are scaled by a temperature, log-uniform on [1, 6] per head;
- offsets: the four lowest-frequency pairs (28-31, which rotate by under 0.01 rad over 8192 positions) of every key
  read u (4 times a random unit vector over their 8 rows), and each query head's bias there sets a logit offset,
  uniform on [-9, 2], of all its keys against its sink;
- edge heads: in 3 random key/value heads, pair 9 (period 198 positions) of the key reads u along a random angle and
  pair 9 of each of their 8 query heads reads u with a strength uniform on [1, 2] along an angle that makes the term
  A cos((128 - d) theta) of the distance d (A from 4 to 8) largest just past the window's far end;
- marker heads: in one other key/value head, pair 27 of the key reads the massive channels (1 along the marker), and
  the biases of 3 of its query heads read it with a strength that puts the marker's logit at 100 to 120. At this key
  strength the marker pair's rows hold a few percent of the query projection's weight gradient and of the key
  projection's; a larger key puts much of the former into those rows of the marker heads' group, where the other five
  query heads' softmax rows saturate at a marker, and a smaller one does the same to the latter.
"""
import math

import torch

ROPE_THETA = 150000.0  # config.json rope_theta
YARN_FACTOR = 32.0  # rope_scaling
YARN_BETA_FAST = 32.0
YARN_BETA_SLOW = 1.0
YARN_ORIGINAL_MAX_POSITIONS = 4096
ATTENTION_SCALING = 0.1 * math.log(YARN_FACTOR) + 1.0  # get_mscale(factor)

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
WEIGHT_STD = {"q_proj_weight": 0.016, "k_proj_weight": 0.0065, "v_proj_weight": 0.07, "o_proj_weight": 0.3}
BIAS_STD = {"q_proj_bias": 0.3, "k_proj_bias": 0.1, "v_proj_bias": 0.28, "o_proj_bias": 0.6}
SINK_MEAN, SINK_STD = 1.4, 0.7

# Rotary pairs (channel c with c + 32) given a role.
NOPE_PAIRS = (28, 29, 30, 31)  # rotate by under 0.01 rad over 8192 positions
MARKER_PAIR = 27
EDGE_PAIR = 9  # period 198 positions
ROLE_ROW_RANDOM = 0.3  # other entries of a role row, times the usual

TEMPERATURE = (1.0, 6.0)  # content key scale per key/value head, log-uniform
OFFSET = (-9.0, 2.0)  # per query head logit offset through the NoPE pairs, uniform
NOPE_KEY = 4.0
EDGE_GROUPS = 3
EDGE_KEY = 2.0
EDGE_QUERY = (1.0, 2.0)
EDGE_PEAK = 128  # distance at which the edge term peaks
MARKER_HEADS = 3
MARKER_KEY = 1.0
MARKER_LOGIT = (100.0, 120.0)
MARKER_CHANNELS = 3
MARKER_NOISE = 0.01
MARKER_SPACING = (128, 256)
MARKER_FIRST = (32, 97)  # position of the first marker, uniform
MASSIVE_COLUMN = 0.01
GRAD_OUT_STD = 2.0 ** -20  # 9.5e-7
HARDTAIL_TOKENS = 64  # the batch's last tokens whose grad_out rows are scaled in cases whose id ends in _hardtail
HARDTAIL_FACTOR = 16.0


def rotary_inv_freq(dim):
    """_compute_yarn_parameters (truncate false): the inverse frequencies of the dim // 2 rotary pairs, float32."""
    pos_freqs = ROPE_THETA ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (YARN_FACTOR * pos_freqs)

    def correction_dim(rotations):
        return (dim * math.log(YARN_ORIGINAL_MAX_POSITIONS / (rotations * 2 * math.pi))) / (2 * math.log(ROPE_THETA))

    low, high = max(correction_dim(YARN_BETA_FAST), 0), min(correction_dim(YARN_BETA_SLOW), dim - 1)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extrapolation = 1 - ramp
    return inv_freq_interpolation * (1 - extrapolation) + inv_freq_extrapolation * extrapolation


def rotary_tables(length, dim, device):
    """GptOssRotaryEmbedding.forward at positions 0 .. length - 1: [length, dim // 2] cos and sin, times the YaRN
    attention scaling, in bfloat16."""
    inv_freq = rotary_inv_freq(dim)
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    cos = freqs.cos() * ATTENTION_SCALING
    sin = freqs.sin() * ATTENTION_SCALING
    return cos[0].to(torch.bfloat16), sin[0].to(torch.bfloat16)


def _unit(shape, generator, device):
    u = torch.randn(shape, generator=generator, device=device)
    return u / u.norm(dim=-1, keepdim=True)


def _uniform(shape, bounds, generator, device):
    low, high = bounds
    return torch.rand(shape, generator=generator, device=device).mul_(high - low).add_(low)


def _pair_rows(dim, pair):
    half = dim // 2
    return (pair, pair + half)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group = heads // kv_heads
    scaling = ATTENTION_SCALING ** 2 * dim ** -0.5  # logit per unit of q.k before the rotation

    # grad_out first, normal with standard deviation 2^-20 in float32 and rounded to bfloat16.
    grad_out = torch.randn((batch, length, hidden), generator=generator, device=device, dtype=torch.float32)
    grad_out.mul_(GRAD_OUT_STD)
    if case["id"].endswith("_hardtail"):
        # The batch's last HARDTAIL_TOKENS tokens carry HARDTAIL_FACTOR times the gradient (a power of two: their
        # bfloat16 roundings scale with it), so that a dropped remainder of the token axis shows in the sqnr outputs.
        grad_out.view(-1, hidden)[-HARDTAIL_TOKENS:] *= HARDTAIL_FACTOR

    # Hidden states: the input RMS norm's output.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    massive = torch.randperm(hidden, generator=generator, device=device)[:MARKER_CHANNELS]
    marker = torch.zeros(hidden, device=device)
    marker[massive] = torch.randn(MARKER_CHANNELS, generator=generator, device=device)
    marker /= marker.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    states.add_(SHARED_NORM * shared)
    # Marker tokens: the first at position 32 to 96 of every sequence, then one every 128 to 255 positions, so that
    # every window of 128 keys holds at most one.
    first = torch.randint(MARKER_FIRST[0], MARKER_FIRST[1], (batch, 1), generator=generator, device=device)
    gaps = torch.randint(MARKER_SPACING[0], MARKER_SPACING[1], (batch, length // MARKER_SPACING[0] + 1),
                         generator=generator, device=device)
    starts = torch.cat((first, first + gaps.cumsum(1)), dim=1)
    is_marker = torch.zeros(batch, length, dtype=torch.bool, device=device)
    rows = torch.arange(batch, device=device)[:, None].expand_as(starts)
    keep = starts < length
    is_marker[rows[keep], starts[keep]] = True
    states[is_marker] = states[is_marker].mul_(MARKER_NOISE).add_(hidden ** 0.5 * marker)
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    biases = {}
    for name, size in (("q_proj_bias", heads * dim), ("k_proj_bias", kv_heads * dim), ("v_proj_bias", kv_heads * dim),
                       ("o_proj_bias", hidden)):
        biases[name] = torch.randn(size, generator=generator, device=device).mul_(BIAS_STD[name])
    for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight"):
        weights[name][:, massive] *= MASSIVE_COLUMN
    w_q = weights["q_proj_weight"].view(heads, dim, hidden)
    w_k = weights["k_proj_weight"].view(kv_heads, dim, hidden)
    b_q = biases["q_proj_bias"].view(heads, dim)

    # Content: every key/value head's keys scaled by its temperature.
    temperature = _uniform((kv_heads,), [math.log(t) for t in TEMPERATURE], generator, device).exp_()
    w_k.mul_(temperature[:, None, None])
    role_pairs = (*NOPE_PAIRS, MARKER_PAIR, EDGE_PAIR)
    role_rows = [r for p in role_pairs for r in _pair_rows(dim, p)]
    w_q[:, role_rows] *= ROLE_ROW_RANDOM
    w_k[:, role_rows] *= ROLE_ROW_RANDOM / temperature[:, None, None]

    # Offsets: the NoPE pairs of every key read the shared direction, and each query head's bias there sets a logit
    # offset against the sink.
    nope_rows = [r for p in NOPE_PAIRS for r in _pair_rows(dim, p)]
    direction = _unit((kv_heads, len(nope_rows)), generator, device)
    w_k[:, nope_rows] += NOPE_KEY * direction[:, :, None] * shared
    key_nope = SHARED_NORM * NOPE_KEY * direction  # the constant part of every key there
    offset = _uniform((heads,), OFFSET, generator, device)
    kv_of = torch.arange(heads, device=device) // group
    b_q[:, nope_rows] = (offset / (scaling * key_nope.norm(dim=1)[kv_of] ** 2))[:, None] * key_nope[kv_of]

    order = torch.randperm(kv_heads, generator=generator, device=device)
    marker_group, edge_groups = int(order[0]), order[1:1 + EDGE_GROUPS]

    # Edge heads: through EDGE_PAIR, a term A cos((EDGE_PEAK - d) theta) of the distance d, largest at the window's far
    # end.
    theta = rotary_inv_freq(dim)[EDGE_PAIR]
    edge_rows = list(_pair_rows(dim, EDGE_PAIR))
    for g in edge_groups.tolist():
        psi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
        w_k[g, edge_rows] += EDGE_KEY * torch.tensor([math.cos(psi), math.sin(psi)], device=device)[:, None] * shared
        phi = psi - EDGE_PEAK * float(theta)
        strength = _uniform((group,), EDGE_QUERY, generator, device)
        rows = torch.tensor([math.cos(phi), math.sin(phi)], device=device)
        w_q[g * group:(g + 1) * group, edge_rows] += strength[:, None, None] * rows[None, :, None] * shared

    # Marker heads: through MARKER_PAIR, the marker key is large, and a few query heads' biases read it.
    marker_rows = list(_pair_rows(dim, MARKER_PAIR))
    chi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
    along = torch.tensor([math.cos(chi), math.sin(chi)], device=device)
    w_k[marker_group, marker_rows] += MARKER_KEY * along[:, None] * marker
    chosen = marker_group * group + torch.randperm(group, generator=generator, device=device)[:MARKER_HEADS]
    target = _uniform((MARKER_HEADS,), MARKER_LOGIT, generator, device)
    b_q[chosen[:, None], torch.tensor(marker_rows, device=device)[None]] = (
        target / (scaling * MARKER_KEY * hidden ** 0.5))[:, None] * along

    # The values and queries do not read the markers' massive channels (scaled above), nor do the values read the
    # shared direction.
    w_v = weights["v_proj_weight"]
    w_v -= (w_v @ shared)[:, None] * shared

    sinks = torch.randn(heads, generator=generator, device=device).mul_(SINK_STD).add_(SINK_MEAN)
    cos, sin = rotary_tables(length, dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "q_proj_weight": weights["q_proj_weight"].to(torch.bfloat16),
            "q_proj_bias": biases["q_proj_bias"].to(torch.bfloat16),
            "k_proj_weight": weights["k_proj_weight"].to(torch.bfloat16),
            "k_proj_bias": biases["k_proj_bias"].to(torch.bfloat16),
            "v_proj_weight": weights["v_proj_weight"].to(torch.bfloat16),
            "v_proj_bias": biases["v_proj_bias"].to(torch.bfloat16),
            "o_proj_weight": weights["o_proj_weight"].to(torch.bfloat16),
            "o_proj_bias": biases["o_proj_bias"].to(torch.bfloat16),
            "sinks": sinks.to(torch.bfloat16), "grad_out": grad_out.to(torch.bfloat16)}
