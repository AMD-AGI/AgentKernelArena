"""Inputs of MiMo-V2-Flash's full-attention block in a training step, for its backward.

grad_out, drawn first, is normal with standard deviation 2^-20 (a token-mean loss's residual-stream gradient in bfloat16
training without loss scaling), independent of the other inputs, except that the batch's last TAIL_TOKENS = 16
tokens' rows are f times larger, f the largest power of two with f^2 <= max(1, batch * seq_len / 16), so that a defect confined
to the last tokens shows in whole-output comparisons at every size. After every other input, a fair coin multiplies the
whole of grad_out by 2^12 (a token-sum loss's magnitude), and then a random 1/64 of the tokens (none of a sequence's last
ZERO_GUARD = 32 positions, and no marker or spike token) get exactly zero grad_out rows, as tokens left out of the loss.

The rotary tables are MiMoV2FlashRotaryEmbedding's for full-attention layers (default rotary embedding, theta 5000000,
over the first int(192 * 0.334) = 64 channels of a head, attention scaling 1) at positions 0 .. seq_len - 1: the
inverse frequencies in float32, freqs = position * inv_freq in float32, the table [freqs, freqs], its cos and sin
rounded to bfloat16, as the model passes them to every full-attention layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, and with its component along a
random direction u over 4 random channels (the residual stream's mean direction) replaced by 3 (1 + 0.1 z) per token.
One marker token per sequence, at a random position from 32 to 96, lies almost entirely on 3 random "massive" channels
(norm sqrt(4096)) and carries u at 3. Two spike tokens per sequence lie on 4 random spike channels, along two orthogonal
directions (the top spike with norm 64, the second with norm 64 (T - 9) / T, T below), and carry u at 3: the second at
a random position in the first half of the positions from min(128, seq_len // 2) to seq_len - 17, the top 1 to 16
positions after it. In the first sequence of every case the positions run from max(ceil(seq_len / 2), B) instead, B the
largest power of two from 64 with B + 2 <= seq_len, and the top spike is 1.5 times as large, the second spike's logit
still 9 below the top's (norms 96 and 64 (1.5 T - 9) / T), so that the pair lies in the second half of the sequence and
past its first B keys. The massive, mean and spike channels are other channels than the outlier channels, the spike
channels among those whose scale is below half the median.

The projections are normal with the trained checkpoint's median standard deviations over its sliding-attention layers
(q 0.02, k 0.02, v 0.0165, o 0.017). The columns of the massive and spike channels are 0.01 times the usual in the q
projection and in the k projection's rows past the rotary channels (a marker's and a spike's key keep an ordinary
rotary part), and 0.1 times the usual in the v projection for the massive channels and the top spike's channels, so
that a marker's and the top spike's value are about a tenth of an ordinary token's; the second spike's value is of the
usual size. Structure, through channels of a head that the generator gives a role (the other entries of those rows
are 0.3 times the usual), read by the queries through u:
- every key/value head's other key rows are scaled by a temperature, log-uniform on [0.6, 1.2] per head;
- offsets: 8 channels without rotary embedding (184-191) of every key read the massive channels along a random
  direction (a marker's key there of the length an ordinary key has), and each query head's same channels read u with
  a strength that gives the marker key a logit of -o, o uniform on [-4, 2] per head (the other keys' logit against the
  marker's), so the heads range from ignoring the marker to attending to it as heads with an attention sink do;
- long-range heads: in 2 random key/value heads, rotary pair 12 (channel 12 with 44, period 2039 positions) of the key
  reads u along a random angle and pair 12 of each of their 16 query heads reads u along an angle that makes the term
  A cos((D - d) theta) of the distance d (A uniform on [4, 8]) largest at a distance D uniform on [384, 1536] per
  key/value head;
- marker head: in one other key/value head, channels 182 and 183 of the key read the massive channels (1 along the
  marker), the same channels of 1 of its query heads read u with a strength that puts the marker's logit at 100 to 120,
  and the group's other 15 query heads read channels 182 and 183 at 0.02 of their drawn values; the marker head's 128
  columns of o_proj are 0.1 times the usual;
- spike head: in the remaining key/value head, channels 180 and 181 of the key read both spike directions equally
  (6 along their sum), and the same channels of 1 of its query heads read only u, with a strength that puts the top
  spike's logit at T (uniform on [160, 180] per draw; 1.5 T in the first sequence) and the second spike's 9 below it,
  before a query's share of u scales them; the spike head's other rows but the offset channels are 0.05 times their
  drawn values, and channels 180 and 181 are zero in the group's other 15 query heads;
- self heads: in the marker head's and the spike head's groups, 6 query heads each, other than the marker and spike
  heads, add to their content rows (every row without a role) a multiple of the key projection's, so that a query's
  logit on its own key is 8 to 10 (uniform) above the content's mean, with o uniform on [-1, 1].
"""
import math

import torch

ROPE_THETA = 5000000.0  # rope_parameters["full_attention"]["rope_theta"] (config.json rope_theta)
ATTENTION_SCALING = 1.0  # the default rotary embedding's attention_factor

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
SHARED_SPREAD = 0.1
WEIGHT_STD = {"q_proj_weight": 0.02, "k_proj_weight": 0.02, "v_proj_weight": 0.0165, "o_proj_weight": 0.017}

# Channels of a query/key head given a role.
NOPE_ROWS = tuple(range(184, 192))  # past the rotary channels: no position dependence
MARKER_ROWS = (182, 183)
SPIKE_ROWS = (180, 181)
LONG_PAIR = 12  # rotary pair: channel 12 with channel 44, period 2039 positions
ROLE_ROW_RANDOM = 0.3  # other entries of a role row, times the usual

TEMPERATURE = (0.6, 1.2)  # content key scale per key/value head, log-uniform
OFFSET = (-4.0, 2.0)  # per query head o: the other keys' logit against the marker's, uniform
NOPE_KEY = 4.0
LONG_GROUPS = 2
LONG_KEY = 2.0
LONG_AMPLITUDE = (4.0, 8.0)
LONG_PEAK = (384.0, 1536.0)  # distance at which the long-range term peaks, uniform per key/value head
MARKER_HEADS = 1  # query heads that read the marker key at MARKER_LOGIT
MARKER_KEY = 1.0
MARKER_LOGIT = (100.0, 120.0)
MARKER_CHANNELS = 3
MEAN_CHANNELS = 4
MARKER_NOISE = 0.01
MARKER_FIRST = (32, 97)  # position of a sequence's marker, uniform
MASSIVE_COLUMN = 0.01  # q columns, and k columns past the rotary rows, of the massive and spike channels
DOMINANT_VALUE = 0.1  # v columns of the massive channels and of the top spike's channels
MARKER_OTHER = 0.02  # the marker rows of the marker group's other query heads, times their drawn values
MARKER_OUTPUT = 0.1  # the marker heads' columns of o_proj, times their drawn values
SPIKE_CHANNELS = 4  # two for each spike direction
SPIKE_SCALE = 0.5  # the spike channels' scale is below SPIKE_SCALE times the median channel scale
SPIKE_HEADS = 1  # query heads that read the spike keys
SPIKE_KEY = 6.0  # the spike keys' read of the spike directions (large, so the spike heads' queries stay moderate)
SPIKE_NORM = 64.0  # norm of the top spike's state, an ordinary token's
SPIKE_LOGIT = (160.0, 180.0)  # the top spike's logit in the spike heads, uniform per draw
SPIKE_GAP = 9.0  # the second spike's logit below the top's
SPIKE_FIRST = 128  # no spike among the first min(SPIKE_FIRST, seq_len // 2) keys of a sequence
SPIKE_FOLLOW = 16  # the top spike 1 to SPIKE_FOLLOW positions after the second
SPIKE_BLOCK = 64  # the first sequence's spikes lie past the first B keys: B a power of two from 64, B + 2 <= seq_len
SPIKE_LATE = 1.5  # the first sequence's top-spike logit, times the other sequences' (its second spike SPIKE_GAP below)
SPIKE_QUERY_OTHER = 0.05  # the spike heads' other query rows, times their drawn values
SELF_HEADS = 6  # query heads of the marker and spike groups that attend mostly to their own position
SELF_LOGIT = (8.0, 10.0)  # their logit at distance 0 from the content rows, uniform
SELF_OFFSET = (-1.0, 1.0)  # their o (the other keys' logit against the marker), uniform
GRAD_OUT_STD = 2.0 ** -20  # 9.5e-7
TAIL_TOKENS = 16  # the batch's last tokens, whose grad_out rows are scaled by a power of two set by the token count
TAIL_SHARE = 16  # f^2 <= tokens / TAIL_SHARE
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's gradient against a token-mean loss's, chosen per draw by a coin
ZERO_SHARE = 1.0 / 64  # tokens whose grad_out row is exactly zero
ZERO_GUARD = 32  # no zero row among a sequence's last ZERO_GUARD positions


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

    # grad_out first, normal with standard deviation 2^-20 in float32.
    grad_out = torch.randn((batch, length, hidden), generator=generator, device=device, dtype=torch.float32)
    grad_out.mul_(GRAD_OUT_STD)
    # The batch's last TAIL_TOKENS tokens carry f times the gradient, f a power of two (their bfloat16 roundings scale
    # with it) with f^2 <= tokens / TAIL_SHARE, so that a dropped remainder of the token axis shows in the sqnr outputs
    # at every size.
    factor = 1
    while (2 * factor) ** 2 * TAIL_SHARE <= batch * length:
        factor *= 2
    grad_out.view(-1, hidden)[-TAIL_TOKENS:] *= factor

    # Hidden states: the input RMS norm's output.
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    permutation = torch.randperm(hidden, generator=generator, device=device)
    scale[permutation[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    # The marker, mean and spike channels: other channels than the outlier channels; the spike channels among the
    # quiet ones (scale below SPIKE_SCALE times the median), so that ordinary tokens read little along them.
    order = torch.randperm(hidden - OUTLIER_CHANNELS, generator=generator, device=device)
    order = permutation[OUTLIER_CHANNELS:][order]
    quiet = scale[order] < SPIKE_SCALE * scale.median()
    spike = order[quiet][:SPIKE_CHANNELS]
    channels = order[~quiet][:MARKER_CHANNELS + MEAN_CHANNELS]
    massive, mean_channels = channels[:MARKER_CHANNELS], channels[MARKER_CHANNELS:]
    shared = torch.zeros(hidden, device=device)
    shared[mean_channels] = _unit(MEAN_CHANNELS, generator, device)
    marker = torch.zeros(hidden, device=device)
    marker[massive] = torch.randn(MARKER_CHANNELS, generator=generator, device=device)
    marker /= marker.norm()
    # The two spike directions, on disjoint halves of the spike channels, and the direction the spike keys read.
    half = SPIKE_CHANNELS // 2
    spike_top, spike_second = torch.zeros(hidden, device=device), torch.zeros(hidden, device=device)
    spike_top[spike[:half]] = _unit(half, generator, device)
    spike_second[spike[half:]] = _unit(half, generator, device)
    spike_read = (spike_top + spike_second) / math.sqrt(2)
    spike_logit = float(_uniform((), SPIKE_LOGIT, generator, device))
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    along = torch.randn(batch, length, generator=generator, device=device).mul_(SHARED_SPREAD).add_(1).mul_(SHARED_NORM)
    states.add_((along - states @ shared)[..., None] * shared)
    # One marker token per sequence (an attention-sink token), at a random position from 32 to 96.
    first = torch.randint(MARKER_FIRST[0], MARKER_FIRST[1], (batch,), generator=generator, device=device)
    is_marker = torch.zeros(batch, length, dtype=torch.bool, device=device)
    is_marker[torch.arange(batch, device=device), first] = True
    states[is_marker] = states[is_marker].mul_(MARKER_NOISE).add_(hidden ** 0.5 * marker + SHARED_NORM * shared)
    # Spike tokens: the second spike in the first half of the positions from low to seq_len - SPIKE_FOLLOW - 1 (at low
    # where that leaves fewer than two), the top spike 1 to SPIKE_FOLLOW positions after it (at most at the last
    # position), so that every later query sees both. low is min(128, seq_len // 2), and in the first sequence
    # max(ceil(seq_len / 2), B), B the largest power of two from SPIKE_BLOCK with B + 2 <= seq_len: its pair lies in the
    # second half of the sequence and past its first B keys, where a maximum over a prefix of the keys misses it.
    block = SPIKE_BLOCK
    while 2 * block + 2 <= length:
        block *= 2
    low = torch.full((batch,), min(SPIKE_FIRST, length // 2), device=device)
    low[0] = max((length + 1) // 2, block)
    sequences = torch.arange(batch, device=device)
    span = ((length - low - SPIKE_FOLLOW) // 2).clamp(min=1)
    second = low + (torch.rand(batch, generator=generator, device=device) * span).long()
    follow = (length - 1 - second).clamp(max=SPIKE_FOLLOW)
    top = second + 1 + (torch.rand(batch, generator=generator, device=device) * follow).long()
    second_norm = (spike_logit - SPIKE_GAP) / spike_logit * SPIKE_NORM
    states[sequences, second] = second_norm * spike_second + SHARED_NORM * shared
    states[sequences, top] = SPIKE_NORM * spike_top + SHARED_NORM * shared
    # The first sequence's top spike is SPIKE_LATE times as large (the second's logit still SPIKE_GAP below the top's),
    # so that the draw's largest logit lies on them even where only the top spike's own row reads it.
    late_norm = (SPIKE_LATE * spike_logit - SPIKE_GAP) / spike_logit * SPIKE_NORM
    states[0, second[0]] = late_norm * spike_second + SHARED_NORM * shared
    states[0, top[0]] = SPIKE_LATE * SPIKE_NORM * spike_top + SHARED_NORM * shared
    is_special = is_marker.clone()
    is_special[sequences, second] = True
    is_special[sequences, top] = True
    hidden_states = states.to(torch.bfloat16)
    del states, along

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * v_dim, hidden)), ("o_proj_weight", (hidden, heads * v_dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    special = torch.cat((massive, spike))
    w_q = weights["q_proj_weight"].view(heads, dim, hidden)
    w_k = weights["k_proj_weight"].view(kv_heads, dim, hidden)
    weights["q_proj_weight"][:, special] *= MASSIVE_COLUMN
    w_k[:, rotary_dim:, special] *= MASSIVE_COLUMN  # the rotary rows keep the usual scale: an ordinary rotary part
    weights["v_proj_weight"][:, massive] *= DOMINANT_VALUE
    weights["v_proj_weight"][:, spike[:half]] *= DOMINANT_VALUE

    # Content: every key/value head's keys scaled by its temperature.
    temperature = _uniform((kv_heads,), [math.log(t) for t in TEMPERATURE], generator, device).exp_()
    w_k.mul_(temperature[:, None, None])
    long_rows = [LONG_PAIR, LONG_PAIR + rotary_dim // 2]
    role_rows = [*NOPE_ROWS, *MARKER_ROWS, *SPIKE_ROWS, *long_rows]
    w_q[:, role_rows] *= ROLE_ROW_RANDOM
    w_k[:, role_rows] *= ROLE_ROW_RANDOM / temperature[:, None, None]

    # Offsets: the NoPE rows of every key read the marker direction (the marker's NoPE key is NOPE_KEY long, as an
    # ordinary token's key is), and each query head's same rows read the shared direction with a strength that sets the
    # marker's logit to -offset, so that the ordinary keys' logits sit offset against the marker's while their own
    # logits are not shifted.
    nope_rows = list(NOPE_ROWS)
    direction = _unit((kv_heads, len(nope_rows)), generator, device)
    w_k[:, nope_rows] += NOPE_KEY / hidden ** 0.5 * direction[:, :, None] * marker
    offset = _uniform((heads,), OFFSET, generator, device)
    kv_of = torch.arange(heads, device=device) // group
    strength = -offset / (scaling * NOPE_KEY * SHARED_NORM)
    w_q[:, nope_rows] += (strength[:, None] * direction[kv_of])[:, :, None] * shared

    order = torch.randperm(kv_heads, generator=generator, device=device)
    marker_group, long_groups = int(order[0]), order[1:1 + LONG_GROUPS]
    spike_group = int(order[1 + LONG_GROUPS])

    # Long-range heads: through LONG_PAIR, a term A cos((D - d) theta) of the distance d, largest at distance D.
    theta = float(rotary_inv_freq(rotary_dim)[LONG_PAIR])
    for g in long_groups.tolist():
        psi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
        w_k[g, long_rows] += LONG_KEY * torch.tensor([math.cos(psi), math.sin(psi)], device=device)[:, None] * shared
        peak = float(_uniform((), LONG_PEAK, generator, device))
        phi = psi - peak * theta
        amplitude = _uniform((group,), LONG_AMPLITUDE, generator, device)
        reads = amplitude / (scaling * LONG_KEY * SHARED_NORM ** 2)
        angle = torch.tensor([math.cos(phi), math.sin(phi)], device=device)
        w_q[g * group:(g + 1) * group, long_rows] += reads[:, None, None] * angle[None, :, None] * shared

    # Marker heads: through MARKER_ROWS, the marker key is large, and a few query heads read it through u.
    marker_rows = torch.tensor(MARKER_ROWS, device=device)
    chi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
    unit = torch.tensor([math.cos(chi), math.sin(chi)], device=device)
    w_k[marker_group, list(MARKER_ROWS)] += MARKER_KEY * unit[:, None] * marker
    marker_heads = marker_group * group + torch.randperm(group, generator=generator, device=device)[:MARKER_HEADS]
    target = _uniform((MARKER_HEADS,), MARKER_LOGIT, generator, device)
    reads = target / (scaling * MARKER_KEY * hidden ** 0.5 * SHARED_NORM)
    w_q[marker_heads[:, None], marker_rows[None]] += reads[:, None, None] * unit[None, :, None] * shared
    # The group's other query heads read the marker rows only weakly, so that the marker key, large there, takes no
    # large logit from their random query content.
    others = [h for h in range(marker_group * group, (marker_group + 1) * group) if h not in marker_heads.tolist()]
    w_q[torch.tensor(others, device=device)[:, None], marker_rows[None]] *= MARKER_OTHER
    # The marker heads' output-projection columns are MARKER_OUTPUT times the usual, so that the marker key, which every
    # later query of a marker head reads, does not collect most of the key and value projections' gradients.
    for h in marker_heads.tolist():
        weights["o_proj_weight"][:, h * v_dim:(h + 1) * v_dim] *= MARKER_OUTPUT

    # Spike heads: through SPIKE_ROWS, the spike keys are large (the top spike's SPIKE_KEY * SPIKE_NORM / sqrt(2)),
    # and a few query heads read them through u alone; the group's other query heads have zeros there, so that the
    # spikes are no dominant keys of their rows.
    spike_rows = torch.tensor(SPIKE_ROWS, device=device)
    chi = float(torch.rand((), generator=generator, device=device)) * 2 * math.pi
    unit = torch.tensor([math.cos(chi), math.sin(chi)], device=device)
    w_k[spike_group, list(SPIKE_ROWS)] += SPIKE_KEY * unit[:, None] * spike_read
    w_q[spike_group * group:(spike_group + 1) * group, list(SPIKE_ROWS)] = 0
    spike_heads = spike_group * group + torch.randperm(group, generator=generator, device=device)[:SPIKE_HEADS]
    reads = spike_logit / (scaling * SPIKE_KEY * SPIKE_NORM / math.sqrt(2) * SHARED_NORM)
    w_q[spike_heads[:, None], spike_rows[None]] = reads * unit[None, :, None] * shared
    # The spike heads' other rows (rotary and content) are small, so that the spikes' rotary parts, of the usual size,
    # move the gap between the two spikes' logits by much less than a unit.
    other_rows = [r for r in range(dim) if r not in (*SPIKE_ROWS, *NOPE_ROWS)]
    w_q[spike_heads[:, None], torch.tensor(other_rows, device=device)[None]] *= SPIKE_QUERY_OTHER

    # Self heads: in the marker and spike heads' groups (not the long-range groups, whose distance term would add to
    # the own key's logit), SELF_HEADS query heads other than the marker and spike heads add to their content rows
    # (every row without a role) a multiple of the key projection's, so that a query's logit on its own key is
    # SELF_LOGIT above the content's mean, with o on SELF_OFFSET.
    content_rows = [r for r in range(dim) if r not in role_rows]
    special_heads = set(marker_heads.tolist()) | set(spike_heads.tolist())
    for g in (marker_group, spike_group):
        w_kc = w_k[g, content_rows]
        key_square = (w_kc * scale).square().sum() + (SHARED_NORM * (w_kc @ shared)).square().sum()
        order_g = torch.randperm(group, generator=generator, device=device).tolist()
        self_heads = [g * group + i for i in order_g if g * group + i not in special_heads][:SELF_HEADS]
        diagonal = _uniform((SELF_HEADS,), SELF_LOGIT, generator, device)
        self_offset = _uniform((SELF_HEADS,), SELF_OFFSET, generator, device)
        for i, h in enumerate(self_heads):
            w_q[h, content_rows] += diagonal[i] / (scaling * key_square) * w_kc
            w_q[h, nope_rows] += (((offset[h] - self_offset[i]) / (scaling * NOPE_KEY * SHARED_NORM))
                                  * direction[g])[:, None] * shared

    # Drawn last: the loss's magnitude, then the tokens left out of the loss.
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad_out.mul_(TOKEN_SUM_SCALE)
    zero = torch.rand(batch, length, generator=generator, device=device) < ZERO_SHARE
    zero[:, max(0, length - ZERO_GUARD):] = False
    zero &= ~is_special
    grad_out[zero] = 0

    cos, sin = rotary_tables(length, rotary_dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "q_proj_weight": weights["q_proj_weight"].to(torch.bfloat16),
            "k_proj_weight": weights["k_proj_weight"].to(torch.bfloat16),
            "v_proj_weight": weights["v_proj_weight"].to(torch.bfloat16),
            "o_proj_weight": weights["o_proj_weight"].to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
