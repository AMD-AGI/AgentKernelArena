"""Inputs of MiMo-V2-Flash's sliding-window attention block in a training step, for its backward.

grad_out, drawn first, is normal with standard deviation 2^-20 (a token-mean loss's residual-stream gradient in bfloat16
training without loss scaling), independent of the other inputs. In cases whose id ends in _hardtail the batch's last
HARDTAIL_TOKENS tokens' grad_out rows are HARDTAIL_FACTOR times larger; in cases whose id ends in _seqtail every
sequence's last token's grad_out row is SEQTAIL_FACTOR times larger, and that token is never a marker.

The rotary tables are MiMoV2FlashRotaryEmbedding's for sliding-attention layers (default rotary embedding, theta 10000,
over the first int(192 * 0.334) = 64 channels of a head, attention scaling 1) at positions 0 .. seq_len - 1: the
inverse frequencies in float32, freqs = position * inv_freq in float32, the table [freqs, freqs], its cos and sin
rounded to bfloat16, as the model passes them to every sliding-attention layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, and with its component along a
random direction u over 4 random channels (the residual stream's mean direction) replaced by 3 (1 + 0.1 z) per token.
Marker tokens, the first at a random position from 32 to 96 of every sequence and then one every 129 to 257 positions
(so a window of 129 keys holds at most one; in _seqtail cases none at a sequence's last position), lie almost entirely
on 3 random "massive" channels.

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
  to 120, and the group's other 5 query heads read channels 182 and 183 at 0.02 of their drawn values;
- self heads: in one more key/value head, whose keys keep their content rows unscaled (no temperature), 4 query heads
  add to their content rows (every row without a role) a multiple of the key projection's, so that a query's logit
  on its own key is 4 to 7 (uniform) above the content's mean, with a logit offset against the sink uniform on
  [-1, 1].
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
MARKER_FIRST = (32, 97)  # position of the first marker, uniform
MASSIVE_COLUMN = 0.01
MARKER_OTHER = 0.02  # the marker rows of the marker group's other query heads, times their drawn values
SELF_HEADS = 4  # query heads of one more key/value group that attend mostly to their own position
SELF_LOGIT = (4.0, 7.0)  # their logit at distance 0 from the content rows, uniform
SELF_OFFSET = (-1.0, 1.0)  # their logit offset against the sink, uniform
GRAD_OUT_STD = 2.0 ** -20  # 9.5e-7
HARDTAIL_TOKENS = 16  # the batch's last tokens whose grad_out rows are scaled in cases whose id ends in _hardtail
HARDTAIL_FACTOR = 64.0
SEQTAIL_FACTOR = 4.0  # every sequence's last token's grad_out row, in cases whose id ends in _seqtail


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

    # grad_out first, normal with standard deviation 2^-20 in float32 and rounded to bfloat16.
    grad_out = torch.randn((batch, length, hidden), generator=generator, device=device, dtype=torch.float32)
    grad_out.mul_(GRAD_OUT_STD)
    if case["id"].endswith("_hardtail"):
        # The batch's last HARDTAIL_TOKENS tokens carry HARDTAIL_FACTOR times the gradient (a power of two: their
        # bfloat16 roundings scale with it), so that a dropped remainder of the token axis shows in the sqnr outputs.
        grad_out.view(-1, hidden)[-HARDTAIL_TOKENS:] *= HARDTAIL_FACTOR
    if case["id"].endswith("_seqtail"):
        # Every sequence's last token carries SEQTAIL_FACTOR times the gradient (a power of two), so that an output
        # row dropped at the end of a sequence (its query's gradients and its key and value terms) shows in the sqnr
        # outputs.
        grad_out[:, -1] *= SEQTAIL_FACTOR

    # Hidden states: the input RMS norm's output.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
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
    # Marker tokens: the first at position 32 to 96 of every sequence, then one every 129 to 257 positions, so that
    # every window of 129 keys holds at most one.
    first = torch.randint(MARKER_FIRST[0], MARKER_FIRST[1], (batch, 1), generator=generator, device=device)
    gaps = torch.randint(MARKER_SPACING[0], MARKER_SPACING[1], (batch, length // MARKER_SPACING[0] + 1),
                         generator=generator, device=device)
    starts = torch.cat((first, first + gaps.cumsum(1)), dim=1)
    is_marker = torch.zeros(batch, length, dtype=torch.bool, device=device)
    rows = torch.arange(batch, device=device)[:, None].expand_as(starts)
    keep = starts < length
    is_marker[rows[keep], starts[keep]] = True
    if case["id"].endswith("_seqtail"):
        # The scaled last token of every sequence stays an ordinary token: a marker's query attends about uniformly,
        # so its gradients are small and would hide the row it carries.
        is_marker[:, -1] = False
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

    # Self heads: in one more key/value group, SELF_HEADS query heads add to their content rows (every row without a
    # role) a multiple of the key projection's, so that a query's largest logit is on its own key.
    self_group = int(order[1 + EDGE_GROUPS])
    content_rows = [r for r in range(dim) if r not in role_rows]
    w_k[self_group, content_rows] /= temperature[self_group]  # the group's keys keep the unscaled content
    w_kc = w_k[self_group, content_rows]
    key_square = (w_kc * scale).square().sum() + (SHARED_NORM * (w_kc @ shared)).square().sum()
    self_heads = self_group * group + torch.randperm(group, generator=generator, device=device)[:SELF_HEADS]
    diagonal = _uniform((SELF_HEADS,), SELF_LOGIT, generator, device)
    self_offset = _uniform((SELF_HEADS,), SELF_OFFSET, generator, device)
    for i, h in enumerate(self_heads.tolist()):
        w_q[h, content_rows] += diagonal[i] / (scaling * key_square) * w_kc
        w_q[h, nope_rows] += (((self_offset[i] - offset[h]) / (scaling * NOPE_KEY * SHARED_NORM ** 2))
                              * direction[self_group])[:, None] * shared

    sinks = torch.randn(heads, generator=generator, device=device).mul_(SINK_STD).add_(SINK_MEAN)
    cos, sin = rotary_tables(length, rotary_dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "q_proj_weight": weights["q_proj_weight"].to(torch.bfloat16),
            "k_proj_weight": weights["k_proj_weight"].to(torch.bfloat16),
            "v_proj_weight": weights["v_proj_weight"].to(torch.bfloat16),
            "o_proj_weight": weights["o_proj_weight"].to(torch.bfloat16),
            "sinks": sinks.to(torch.bfloat16), "grad_out": grad_out.to(torch.bfloat16)}
