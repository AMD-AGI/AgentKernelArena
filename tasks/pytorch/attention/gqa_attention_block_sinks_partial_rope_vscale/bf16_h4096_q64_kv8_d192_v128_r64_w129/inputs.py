"""Inputs of MiMo-V2-Flash's sliding-window attention block in a training step.

The rotary tables are MiMoV2FlashRotaryEmbedding's for sliding-attention layers (default rotary embedding, theta 10000,
over the first int(192 * 0.334) = 64 channels of a head, attention scaling 1) at positions 0 .. seq_len - 1: the
inverse frequencies in float32, freqs = position * inv_freq in float32, the table [freqs, freqs], its cos and sin
rounded to bfloat16, as the model passes them to every sliding-attention layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, and with its component along a
random direction u over 4 random channels (the residual stream's mean direction) replaced by 3 (1 + 0.1 z) per token.
Marker tokens, at position 0 of every sequence and then every 129 to 257 positions (so a window of 129 keys holds at
most one), lie almost entirely on 3 random "massive" channels.

The projections are normal with the trained checkpoint's median standard deviations over its sliding-attention layers
(q 0.02, k 0.02, v 0.0165, o 0.017), and the sinks normal with mean 0.75 and standard deviation 0.55. The columns of
the massive channels are 0.01 times the usual in the q, k and v projections. Structure, through channels of a head
that the generator gives a role (the other entries of those rows are 0.3 times the usual), all read through u, which
every token but the markers carries:
- every key/value head's other key rows are scaled by a temperature, log-uniform on [0.6, 2] per head;
- offsets: 8 channels without rotary embedding (184-191) of every key read u along a random direction, and each query
  head's same channels read u with a strength that sets a logit offset, uniform on [-15, 2], of all its keys
  against its sink;
- edge heads: in 3 random key/value heads, rotary pair 12 (channel 12 with 44, period 199 positions) of the key reads u
  along a random angle and pair 12 of each of their 8 query heads reads u along an angle that makes the term
  A cos((129 - d) theta) of the distance d (A uniform on [4, 8]) largest at the window's far end and just past it;
- marker heads: in one other key/value head, channels 182 and 183 of the key read the massive channels (4 along the
  marker), the same channels of 3 of its query heads read u with a strength that puts the marker's logit at 100
  to 120, and the group's other 5 query heads read channels 182 and 183 at 0.02 of their drawn values.

In cases whose id ends in _peak, drawn after every other input, peak heads: in two more key/value heads, whose keys
keep their content rows unscaled (no temperature), rotary pairs 0-7 (periods 6.3 to 47.1 positions) become rows with
a role; the key's pairs read u along random angles and the same pairs of each of the 8 query heads read u along
angles that make the term sum_p (S / 8) cos((d - d0) theta_p) of the distance d (S uniform on [14, 18] per head)
largest at d0, one key past the query's reach, so that among the keys a query sees it is largest at the nearest one:
d0 = -1 (the key after the query's own; "self-peak heads", whose largest visible term is on the own key) and
d0 = 129 (the key past the window's far end; "edge-peak heads", largest on the window's farthest key). Their logit
offset against the sink is uniform on [-1, 1].

In cases whose id ends in _seqtail, drawn after every other input, every sequence's last query gets a large logit on
its own key in every head: 8 more random channels (none massive, of the mean direction or an outlier) form a direction
w, the columns of those channels are 0.01 times the usual in the q and k projections, channels 180 and 181 (not
rotated) of every key head read w along a random direction (their other entries 0.3 times the usual) and the same
channels of each of its 8 query heads read w along it, and the last token of every sequence takes the component 128
along w (its other components kept, so its row norm is about 2.2 times another token's). Its query then has a logit
term of about 40 to 48 (set uniform per query head; the rows' other entries move it by a few units) on its own key, a
key and value only that query sees, so the last output row of every sequence puts nearly all of each head's weight on
its own value (except where a marker key leads) and carries a large share of the output's sum of squares.
"""
import math

import torch

ROPE_THETA = 10000.0  # rope_parameters["sliding_attention"]["rope_theta"] (config.json swa_rope_theta)
ATTENTION_SCALING = 1.0  # the default rotary embedding's attention_factor

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
SHARED_SPREAD = 0.1
WEIGHT_STD = {"q_proj_weight": 0.02, "k_proj_weight": 0.02, "v_proj_weight": 0.0165, "o_proj_weight": 0.017}
SINK_MEAN, SINK_STD = 0.75, 0.55

# Channels of a query/key head given a role.
NOPE_ROWS = tuple(range(184, 192))  # past the rotary channels: no position dependence
MARKER_ROWS = (182, 183)
EDGE_PAIR = 12  # rotary pair: channel 12 with channel 44, period 199 positions
ROLE_ROW_RANDOM = 0.3  # other entries of a role row, times the usual

TEMPERATURE = (0.6, 2.0)  # content key scale per key/value head, log-uniform
OFFSET = (-15.0, 2.0)  # per query head logit offset through the NoPE rows, uniform
NOPE_KEY = 4.0
EDGE_GROUPS = 3
EDGE_KEY = 2.0
EDGE_AMPLITUDE = (4.0, 8.0)
EDGE_PEAK = 129  # distance at which the edge term peaks: the first key past the window
MARKER_HEADS = 3
MARKER_KEY = 4.0
MARKER_LOGIT = (100.0, 120.0)
MARKER_CHANNELS = 3
MEAN_CHANNELS = 4
MARKER_NOISE = 0.01
MARKER_SPACING = (129, 258)
MASSIVE_COLUMN = 0.01
MARKER_OTHER = 0.02  # the marker rows of the marker group's other query heads, times their drawn values
PEAK_SUFFIX = "_peak"  # cases whose id ends in it add peak heads, drawn after every other input
PEAK_PAIRS = 8  # rotary pairs 0-7 (periods 6.3 to 47.1 positions) of a peak head
PEAK_KEY = 2.0
PEAK_LOGIT = (14.0, 18.0)  # S, a peak head's largest positional logit term (its pairs' amplitudes summed), uniform
PEAK_DISTANCES = (-1, 129)  # where the positional term peaks: the key after the query's own (self-peak heads), the
                            # key past the window's far end (edge-peak heads)
PEAK_OFFSET = (-1.0, 1.0)  # peak heads' logit offset against the sink, uniform
TAIL_SUFFIX = "_seqtail"  # cases whose id ends in it: every sequence's last token attends to itself, drawn last
TAIL_CHANNELS = 8
TAIL_COLUMN = 0.01  # q and k projection columns of the tail channels, times the usual
TAIL_ROWS = (180, 181)  # channels of every query and key head (not rotated) that read the tail direction
TAIL_KEY = 0.2  # the key side of the term small and the query side large, so that the rows' other entries add little
TAIL_NORM = 128.0  # the last token's component along the tail direction
TAIL_LOGIT = (40.0, 48.0)  # the last query's logit term on its own key, uniform per query head


def rotary_inv_freq(dim):
    """compute_default_rope_parameters: the inverse frequencies of the dim // 2 rotary pairs, float32, on the CPU as
    the module computes its buffer."""
    return 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))


def rotary_tables(length, dim, device):
    """MiMoV2FlashRotaryEmbedding.forward at positions 0 .. length - 1: [length, dim] cos and sin in bfloat16."""
    inv_freq = rotary_inv_freq(dim)
    position_ids = torch.arange(length, device=device)[None]
    freqs = position_ids[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * ATTENTION_SCALING
    sin = emb.sin() * ATTENTION_SCALING
    return cos[0].to(torch.bfloat16), sin[0].to(torch.bfloat16)


def _unit(shape, generator, device):
    u = torch.randn(shape, generator=generator, device=device)
    return u / u.norm(dim=-1, keepdim=True)


def _uniform(shape, bounds, generator, device):
    low, high = bounds
    return torch.rand(shape, generator=generator, device=device).mul_(high - low).add_(low)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    v_dim, rotary_dim = axes["v_head_dim"], axes["rotary_dim"]
    group = heads // kv_heads
    scaling = dim ** -0.5  # logit per unit of q.k

    # Hidden states: the input RMS norm's output.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    channels = torch.randperm(hidden, generator=generator, device=device)[:MARKER_CHANNELS + MEAN_CHANNELS]
    massive, mean_channels = channels[:MARKER_CHANNELS], channels[MARKER_CHANNELS:]
    shared = torch.zeros(hidden, device=device)
    shared[mean_channels] = _unit(MEAN_CHANNELS, generator, device)
    marker = torch.zeros(hidden, device=device)
    marker[massive] = torch.randn(MARKER_CHANNELS, generator=generator, device=device)
    marker /= marker.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    along = torch.randn(batch, length, generator=generator, device=device).mul_(SHARED_SPREAD).add_(1).mul_(SHARED_NORM)
    states.add_((along - states @ shared)[..., None] * shared)
    # Marker tokens: position 0 of every sequence, then one every 129 to 257 positions, so that every window of 129
    # keys holds at most one.
    gaps = torch.randint(MARKER_SPACING[0], MARKER_SPACING[1], (batch, length // MARKER_SPACING[0] + 1),
                         generator=generator, device=device)
    starts = torch.cat((torch.zeros(batch, 1, dtype=gaps.dtype, device=device), gaps.cumsum(1)), dim=1)
    is_marker = torch.zeros(batch, length, dtype=torch.bool, device=device)
    rows = torch.arange(batch, device=device)[:, None].expand_as(starts)
    keep = starts < length
    is_marker[rows[keep], starts[keep]] = True
    states[is_marker] = states[is_marker].mul_(MARKER_NOISE).add_(hidden ** 0.5 * marker)
    hidden_states = states.to(torch.bfloat16)
    del states, along

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * v_dim, hidden)), ("o_proj_weight", (hidden, heads * v_dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight"):
        weights[name][:, massive] *= MASSIVE_COLUMN
    w_q = weights["q_proj_weight"].view(heads, dim, hidden)
    w_k = weights["k_proj_weight"].view(kv_heads, dim, hidden)

    # Content: every key/value head's keys scaled by its temperature.
    temperature = _uniform((kv_heads,), [math.log(t) for t in TEMPERATURE], generator, device).exp_()
    w_k.mul_(temperature[:, None, None])
    edge_rows = [EDGE_PAIR, EDGE_PAIR + rotary_dim // 2]
    role_rows = [*NOPE_ROWS, *MARKER_ROWS, *edge_rows]
    w_q[:, role_rows] *= ROLE_ROW_RANDOM
    w_k[:, role_rows] *= ROLE_ROW_RANDOM / temperature[:, None, None]

    # Offsets: the NoPE rows of every key read the shared direction, and each query head's same rows read it with a
    # strength that sets a logit offset against the sink.
    nope_rows = list(NOPE_ROWS)
    direction = _unit((kv_heads, len(nope_rows)), generator, device)
    w_k[:, nope_rows] += NOPE_KEY * direction[:, :, None] * shared
    offset = _uniform((heads,), OFFSET, generator, device)
    kv_of = torch.arange(heads, device=device) // group
    strength = offset / (scaling * NOPE_KEY * SHARED_NORM ** 2)
    w_q[:, nope_rows] += (strength[:, None] * direction[kv_of])[:, :, None] * shared

    order = torch.randperm(kv_heads, generator=generator, device=device)
    marker_group, edge_groups = int(order[0]), order[1:1 + EDGE_GROUPS]

    # Edge heads: through EDGE_PAIR, a term A cos((EDGE_PEAK - d) theta) of the distance d, largest at the window's far
    # end.
    theta = float(rotary_inv_freq(rotary_dim)[EDGE_PAIR])
    for g in edge_groups.tolist():
        psi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
        w_k[g, edge_rows] += EDGE_KEY * torch.tensor([math.cos(psi), math.sin(psi)], device=device)[:, None] * shared
        phi = psi - EDGE_PEAK * theta
        amplitude = _uniform((group,), EDGE_AMPLITUDE, generator, device)
        reads = amplitude / (scaling * EDGE_KEY * SHARED_NORM ** 2)
        angle = torch.tensor([math.cos(phi), math.sin(phi)], device=device)
        w_q[g * group:(g + 1) * group, edge_rows] += reads[:, None, None] * angle[None, :, None] * shared

    # Marker heads: through MARKER_ROWS, the marker key is large, and a few query heads read it through u.
    marker_rows = torch.tensor(MARKER_ROWS, device=device)
    chi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
    unit = torch.tensor([math.cos(chi), math.sin(chi)], device=device)
    w_k[marker_group, list(MARKER_ROWS)] += MARKER_KEY * unit[:, None] * marker
    chosen = marker_group * group + torch.randperm(group, generator=generator, device=device)[:MARKER_HEADS]
    target = _uniform((MARKER_HEADS,), MARKER_LOGIT, generator, device)
    reads = target / (scaling * MARKER_KEY * hidden ** 0.5 * SHARED_NORM)
    w_q[chosen[:, None], marker_rows[None]] += reads[:, None, None] * unit[None, :, None] * shared
    # The group's other query heads read the marker rows only weakly, so that the marker key, large there, takes no
    # large logit from their random query content.
    others = [h for h in range(marker_group * group, (marker_group + 1) * group) if h not in chosen.tolist()]
    w_q[torch.tensor(others, device=device)[:, None], marker_rows[None]] *= MARKER_OTHER

    sinks = torch.randn(heads, generator=generator, device=device).mul_(SINK_STD).add_(SINK_MEAN)

    if case["id"].endswith(PEAK_SUFFIX):
        # Peak heads, drawn after every other input: in two more key/value groups, whose keys keep their content rows
        # unscaled (no temperature), rotary pairs 0-7 become rows with a role; the key's pairs read u along random
        # angles and the same pairs of every query head read u along angles that make the positional term
        # sum_p (S / PEAK_PAIRS) cos((d - d0) theta_p) of the distance d largest at d0, one key past what the query
        # sees: the key after its own (self-peak heads) or the key past the window's far end (edge-peak heads). Each
        # query head's logit offset against the sink is set to PEAK_OFFSET.
        peak_rows = [*range(PEAK_PAIRS), *range(rotary_dim // 2, rotary_dim // 2 + PEAK_PAIRS)]
        content_rows = [r for r in range(dim) if r not in role_rows]
        thetas = rotary_inv_freq(rotary_dim)[:PEAK_PAIRS].tolist()
        for i, d0 in enumerate(PEAK_DISTANCES):
            g = int(order[1 + EDGE_GROUPS + i])
            heads_g = torch.arange(g * group, (g + 1) * group, device=device)
            w_k[g, content_rows] /= temperature[g]
            w_k[g, peak_rows] *= ROLE_ROW_RANDOM
            w_q[g * group:(g + 1) * group, peak_rows] *= ROLE_ROW_RANDOM
            psi = torch.rand(PEAK_PAIRS, generator=generator, device=device).mul_(2 * math.pi)
            total = _uniform((group,), PEAK_LOGIT, generator, device)
            peak_offset = _uniform((group,), PEAK_OFFSET, generator, device)
            reads = total / PEAK_PAIRS / (scaling * PEAK_KEY * SHARED_NORM ** 2)
            for p, theta in enumerate(thetas):
                pair = [p, p + rotary_dim // 2]
                key_angle = torch.stack((psi[p].cos(), psi[p].sin()))
                w_k[g, pair] += PEAK_KEY * key_angle[:, None] * shared
                phi = psi[p] - d0 * theta
                query_angle = torch.stack((phi.cos(), phi.sin()))
                w_q[g * group:(g + 1) * group, pair] += reads[:, None, None] * query_angle[None, :, None] * shared
            strength = (peak_offset - offset[heads_g]) / (scaling * NOPE_KEY * SHARED_NORM ** 2)
            w_q[g * group:(g + 1) * group, nope_rows] += (strength[:, None] * direction[g])[:, :, None] * shared

    if case["id"].endswith(TAIL_SUFFIX):
        # Every sequence's last query gets a large logit on its own key in every head, drawn after every other input:
        # a direction w over TAIL_CHANNELS more channels, whose q and k projection columns shrink to TAIL_COLUMN;
        # TAIL_ROWS of every key head read w along a random direction and the same rows of its query heads read it
        # along that direction, so that a token's component c along w gives its query a logit term
        # TAIL_LOGIT * (c / TAIL_NORM)^2 on its own key; the last token of every sequence takes the component
        # TAIL_NORM. Key and value of that token are visible to its own query only.
        taken = set(channels.tolist()) | set(outliers.tolist())
        pool = torch.randperm(hidden, generator=generator, device=device).tolist()
        tail = torch.tensor([c for c in pool if c not in taken][:TAIL_CHANNELS], device=device)
        w = torch.zeros(hidden, device=device)
        w[tail] = _unit(TAIL_CHANNELS, generator, device)
        for name in ("q_proj_weight", "k_proj_weight"):
            weights[name][:, tail] *= TAIL_COLUMN
        tail_rows = list(TAIL_ROWS)
        w_q[:, tail_rows] *= ROLE_ROW_RANDOM
        w_k[:, tail_rows] *= ROLE_ROW_RANDOM / temperature[:, None, None]
        tail_direction = _unit((kv_heads, len(tail_rows)), generator, device)
        w_k[:, tail_rows] += TAIL_KEY * tail_direction[:, :, None] * w
        target = _uniform((heads,), TAIL_LOGIT, generator, device)
        reads = target / (scaling * TAIL_KEY * TAIL_NORM ** 2)
        w_q[:, tail_rows] += (reads[:, None] * tail_direction[kv_of])[:, :, None] * w
        last = hidden_states[:, -1].float()
        last += (TAIL_NORM - last @ w)[:, None] * w
        hidden_states[:, -1] = last.to(torch.bfloat16)

    cos, sin = rotary_tables(length, rotary_dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "q_proj_weight": weights["q_proj_weight"].to(torch.bfloat16),
            "k_proj_weight": weights["k_proj_weight"].to(torch.bfloat16),
            "v_proj_weight": weights["v_proj_weight"].to(torch.bfloat16),
            "o_proj_weight": weights["o_proj_weight"].to(torch.bfloat16),
            "sinks": sinks.to(torch.bfloat16)}
