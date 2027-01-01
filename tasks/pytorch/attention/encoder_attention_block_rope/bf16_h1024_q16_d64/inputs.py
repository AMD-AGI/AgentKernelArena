"""Inputs of ModernBERT-large's attention block in a training step, for its full_attention (global) layers.

The rotary tables are ModernBertRotaryEmbedding's for full_attention layers (default RoPE, global_rope_theta 160000,
over all 64 channels of a head) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16, as
ModernBertModel passes them to every global layer.

hidden_states is the layer's attn_norm output, a LayerNorm without bias (epsilon 1e-5) of a synthetic residual stream:
normal, each channel scaled by exp(0.5 z), z standard normal, with 4 random outlier channels at 8 times the median
scale, normalized to unit mean square, plus a component of norm 16 along a random direction u shared by every token
(the residual stream's mean direction). The first token of every sequence ([CLS]) and [SEP] (the last token; one
before it in _seqtail cases) lie almost entirely on 3 random "massive" channels each, which are quiet (0.05 times the
median scale) in every other token. The LayerNorm weight is normal with mean 0.5 and standard deviation 0.09, with 2
channels at 0.1 (trained attn_norm weights: medians 0.29 to 0.92 over the layers, spreads 0.04 to 0.10).

The projections are normal with the trained checkpoint's median standard deviations (q, k and v rows of Wqkv 0.071, Wo
0.068). The value rows have no component along the direction the shared component u takes in hidden_states, and their
columns at [CLS]'s massive channels are 0.01 times the usual (attending to [CLS] is close to a no-op, while [SEP]'s
value is ordinary).

Random weights give nearly uniform attention, which hides window, scale and rotation errors, so the generator gives
the 16 heads roles (in a random order per draw):
- 4 positional heads: query and key rows of rotary pairs 3 .. 22 (channels i and i + 32) read u at phases that put
  the largest logit at distance +64.5, -64.5 (around the edge of the local layers' window), +1000.5 or -1000.5; their
  other rows are 0.5 times the usual;
- 2 neighbour heads, built the same way with the largest logit at distance +1 and -1;
- 2 self heads, whose key rows are 0.7 times their query rows plus 0.71 times their own draw;
- 2 strong sink heads, whose query rows of slowly rotating pairs read u and whose key rows of the same pairs read the
  sinks' massive channels: in one, pairs 26 .. 31 put a logit of 240 to 300 on [SEP], a key past the first ones, so
  that no constant, first key's logit or first keys' maximum subtracted in place of the row maximum keeps every row of
  the task inside float32's exp range; in the other, pairs 29 .. 31 put logits past 88 on both sinks, the higher (140
  to 170) 25 to 35 above the other, so that a row seeing both is one-hot with two logits past 88, which a softmax that
  clamps logits instead of subtracting the row maximum makes equal;
- 1 low head, whose rotary pair 28 puts every key's logit about 20 below 0 for ordinary tokens' queries (the query
  rows read u, the key rows -u and the sinks' directions), so that a key left at logit 0 (an unmasked padding key)
  would take most of its rows;
- 5 ordinary heads, query and key rows scaled by a temperature log-uniform on [1, 1.4];
- in every head but the strong and the low ones, pair 31 reads [CLS] and pair 30 [SEP] with logit offsets uniform on
  [0, 11].

In cases whose id ends in _seqtail, [SEP] sits at position seq_len - 2 and the last token of every sequence is an
ordinary token whose residual also holds a component of norm 128 along a direction over 8 more quiet channels (random
signs, drawn after the residual stream's normals); rotary pair 24 of every head's query and key rows also reads it,
giving that token a logit of 40 on its own key (a pair reads its own position unrotated), and the value rows read
those channels 0.25 sqrt(seq_len) times as strongly as the usual, so that each sequence's last output row carries a
measurable share of its sequence's output energy (2.6% to 21.3% on the scored draws) and a kernel that drops a
sequence's last rows or keys fails on long sequences too.

make_inputs refuses any call of more than 32768 tokens (batch x seq_len), the task's domain.
"""
import math

import torch

ROPE_THETA = 160000.0  # global_rope_theta, rope_parameters["full_attention"]
NORM_EPS = 1e-5  # norm_eps of attn_norm
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 16.0
MASSIVE_CHANNELS = 3
MASSIVE_VALUE = 60.0
MASSIVE_QUIET = 0.05  # scale of the massive channels in the other tokens, relative to the median channel
LN_WEIGHT_MEAN, LN_WEIGHT_STD, LN_WEIGHT_LOW, LN_LOW_CHANNELS = 0.5, 0.09, 0.1, 2
WEIGHT_STD = {"q": 0.071, "k": 0.071, "v": 0.071, "o": 0.068}
SINK_VALUE_SCALE = 0.01
TEMPERATURE_LOG2 = math.log2(1.4)
# Positional heads: amplitude of each rotary pair's logit term (|q_pair| |k_pair| / 8) and the distance (key position
# minus query position) of the largest logit.
POSITIONAL_AMPLITUDE = {**{p: 1.2 for p in range(3, 12)}, **{p: 0.6 for p in range(12, 23)}}
POSITIONAL_OTHER_ROWS = 0.5
STRONG_PAIRS = range(26, 32)
STRONG_LOGIT = (240.0, 300.0)  # the single-sink head's sink logit over STRONG_PAIRS
PAIR_PAIRS = range(29, 32)  # the two-sink head's pairs (at most 0.16 radians over 8192 positions in global layers)
PAIR_LOGIT = (140.0, 170.0)  # its higher sink's logit
PAIR_GAP = (25.0, 35.0)  # how far the other sink's logit is below
MEDIUM_PAIRS = {"cls": 31, "sep": 30}
MEDIUM_LOGIT = 11.0  # largest logit offset of a medium sink
SELF_SHARE = 0.7
LOW_PAIR = 28  # the low head's pair (turns at most 0.23 radians over 8192 positions)
LOW_LOGIT = 20.0  # how far below 0 the low head puts the logit of every key
ROLES = ["near+", "near-", "far+", "far-", "next", "previous", "self", "self", "strong_single", "strong_pair", "low",
         "ordinary", "ordinary", "ordinary", "ordinary", "ordinary"]
# Cases whose id ends in _seqtail: every sequence ends in an ordinary token (with [SEP] one position earlier) that
# reads mostly a direction over TAIL_CHANNELS more quiet channels; rotary pair TAIL_PAIR of every head's query and key
# rows reads it, giving that token a logit of TAIL_LOGIT on its own key, and the value rows read it TAIL_VALUE(L)
# times as strongly as the usual, so that each sequence's last output row carries a few percent of the output.
TAIL_SUFFIX = "_seqtail"
TAIL_CHANNELS = 8
TAIL_NORM = 128.0
TAIL_PAIR = 24
TAIL_LOGIT = 40.0
TAIL_VALUE_PER_SQRT_TOKEN = 0.25
MAX_TOKENS = 32768  # batch x seq_len of a training micro-batch: 64 x 512 or 4 x 8192
DISTANCE = {"near+": 64.5, "near-": -64.5, "far+": 1000.5, "far-": -1000.5, "next": 1.0, "previous": -1.0}


def _unit(v):
    return v / v.norm()


def rotary_tables(length, dim, device):
    """ModernBertRotaryEmbedding.forward for full_attention at positions 0 .. length - 1: [length, dim] cos and sin
    in bfloat16 (attention scaling 1)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _set_pair(rows, pair, half, direction, amplitude, phase):
    """Rotary pair (pair, pair + half) of one head's rows reads ``direction``: amplitude (cos, sin) of the phase."""
    rows[pair] = amplitude * math.cos(phase) * direction
    rows[pair + half] = amplitude * math.sin(phase) * direction


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, dim = axes["num_attention_heads"], axes["head_dim"]
    half = dim // 2
    if batch * length > MAX_TOKENS:
        raise ValueError(f"case {case['id']}: {batch} x {length} tokens is outside the task's domain, at most "
                         f"{MAX_TOKENS} tokens per call")
    seqtail = case["id"].endswith(TAIL_SUFFIX)
    sep_position = length - 2 if seqtail else length - 1
    quiet = OUTLIER_CHANNELS + 2 * MASSIVE_CHANNELS + (TAIL_CHANNELS if seqtail else 0)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    def rand():
        return float(torch.rand(1, generator=generator, device=device))

    # The residual stream and its attn_norm LayerNorm (no bias).
    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    massive = {"cls": channels[OUTLIER_CHANNELS:OUTLIER_CHANNELS + MASSIVE_CHANNELS],
               "sep": channels[OUTLIER_CHANNELS + MASSIVE_CHANNELS:OUTLIER_CHANNELS + 2 * MASSIVE_CHANNELS]}
    median = scale.median()
    scale[channels[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * median
    scale[channels[OUTLIER_CHANNELS:quiet]] = MASSIVE_QUIET * median
    scale /= scale.square().mean().sqrt()
    signs = {name: torch.randint(0, 2, (MASSIVE_CHANNELS,), generator=generator, device=device) * 2.0 - 1.0
             for name in massive}
    shared = _unit(randn(hidden))
    ln_weight = randn(hidden).mul_(LN_WEIGHT_STD).add_(LN_WEIGHT_MEAN).clamp_(min=0.07)
    ln_weight[channels[-LN_LOW_CHANNELS:]] = LN_WEIGHT_LOW

    residual = randn(batch, length, hidden).mul_(scale).add_(SHARED_NORM * shared)
    for name, position in (("cls", 0), ("sep", sep_position)):
        residual[:, position].mul_(0.1)
        residual[:, position, massive[name]] += MASSIVE_VALUE * signs[name]
    # Unit directions the shared component and each sink's massive channels take in hidden_states.
    u_dir = _unit(ln_weight * (shared - shared.mean()))
    if seqtail:
        tail_channels = channels[OUTLIER_CHANNELS + 2 * MASSIVE_CHANNELS:quiet]
        tail = torch.zeros(hidden, device=device)
        tail[tail_channels] = torch.randint(0, 2, (TAIL_CHANNELS,), generator=generator, device=device) * 2.0 - 1.0
        residual[:, -1] += TAIL_NORM * _unit(tail)
    hidden_states = torch.nn.functional.layer_norm(residual, (hidden,), ln_weight, None, NORM_EPS)
    del residual
    u_size = float((hidden_states[:, 1:sep_position] @ u_dir).mean())
    sink_dir, sink_size = {}, {}
    for name, position in (("cls", 0), ("sep", sep_position)):
        sink_dir[name] = _unit(hidden_states[:, position].mean(0))
        sink_size[name] = float((hidden_states[:, position] @ sink_dir[name]).mean())
    if seqtail:
        tail = _unit(tail)
        tail_dir = _unit(ln_weight * (tail - tail.mean()))
        tail_size = float((hidden_states[:, -1] @ tail_dir).mean())
    hidden_states = hidden_states.to(torch.bfloat16)

    w = {name: randn(rows, hidden).mul_(std) for name, rows, std in
         (("q", hidden, WEIGHT_STD["q"]), ("k", hidden, WEIGHT_STD["k"]), ("v", hidden, WEIGHT_STD["v"]),
          ("o", hidden, WEIGHT_STD["o"]))}
    w["v"] -= (w["v"] @ u_dir)[:, None] * u_dir
    w["v"][:, massive["cls"]] *= SINK_VALUE_SCALE

    order = torch.randperm(heads, generator=generator, device=device).tolist()
    single = "sep"  # the single-sink head sinks on [SEP], past the first keys, which so takes the largest logit
    single_logit = STRONG_LOGIT[0] + rand() * (STRONG_LOGIT[1] - STRONG_LOGIT[0])
    high = "cls" if rand() < 0.5 else "sep"  # the two-sink head's higher sink
    pair_logit = {high: PAIR_LOGIT[0] + rand() * (PAIR_LOGIT[1] - PAIR_LOGIT[0])}
    low = "sep" if high == "cls" else "cls"
    pair_logit[low] = pair_logit[high] - (PAIR_GAP[0] + rand() * (PAIR_GAP[1] - PAIR_GAP[0]))
    for h, role in zip(order, ROLES):
        q, k = w["q"][h * dim:(h + 1) * dim], w["k"][h * dim:(h + 1) * dim]
        if role == "ordinary":
            temperature = 2.0 ** (rand() * TEMPERATURE_LOG2)
            q.mul_(temperature)
            k.mul_(temperature)
        elif role == "self":
            k.mul_(math.sqrt(1 - SELF_SHARE ** 2)).add_(SELF_SHARE * q)
        elif role == "low":
            # Rotary pair LOW_PAIR of the query rows reads u and of the key rows -u and the sinks' (and a _seqtail
            # token's) directions, so that every key's logit lies about LOW_LOGIT below 0 while the rest of the head
            # is an ordinary one: a key left at logit 0 would take most of such a row.
            phase = rand() * 2 * math.pi
            size = math.sqrt(8 * LOW_LOGIT) / u_size
            reads = u_dir + sum(u_size / sink_size[name] * sink_dir[name] for name in ("cls", "sep"))
            if seqtail:
                reads = reads + u_size / tail_size * tail_dir
            _set_pair(q, LOW_PAIR, half, u_dir, size, phase)
            _set_pair(k, LOW_PAIR, half, -reads, size, phase)
        elif role in DISTANCE:
            q.mul_(POSITIONAL_OTHER_ROWS)
            k.mul_(POSITIONAL_OTHER_ROWS)
            for pair, amplitude in POSITIONAL_AMPLITUDE.items():
                theta = ROPE_THETA ** (-2 * pair / dim)
                # Over a pair, q . k at distance d (key minus query position) is |q| |k| cos(phase_q - phase_k -
                # d theta): largest at d = (phase_q - phase_k) / theta.
                phase_k = rand() * 2 * math.pi
                size = math.sqrt(8 * amplitude) / u_size
                _set_pair(k, pair, half, u_dir, size, phase_k)
                _set_pair(q, pair, half, u_dir, size, phase_k + DISTANCE[role] * theta)
        if role == "strong_single":
            per_pair = single_logit / len(STRONG_PAIRS)
            for pair in STRONG_PAIRS:
                phase = rand() * 2 * math.pi
                size = math.sqrt(8 * per_pair / (u_size * sink_size[single]))
                _set_pair(q, pair, half, u_dir, size, phase)
                _set_pair(k, pair, half, sink_dir[single], size, phase)
        elif role == "strong_pair":
            # The key rows read both sinks' directions, weighted so that each sink gets its logit.
            size = math.sqrt(8 * pair_logit[high] / len(PAIR_PAIRS) / (u_size * sink_size[high]))
            reads = sum(8 * pair_logit[name] / len(PAIR_PAIRS) / (size * u_size * sink_size[name]) * sink_dir[name]
                        for name in ("cls", "sep"))
            for pair in PAIR_PAIRS:
                phase = rand() * 2 * math.pi
                _set_pair(q, pair, half, u_dir, size, phase)
                _set_pair(k, pair, half, reads, 1.0, phase)
        elif role != "low":
            for name, pair in MEDIUM_PAIRS.items():
                phase = rand() * 2 * math.pi
                size = math.sqrt(8 * rand() * MEDIUM_LOGIT / (u_size * sink_size[name]))
                _set_pair(q, pair, half, u_dir, size, phase)
                _set_pair(k, pair, half, sink_dir[name], size, phase)

    if seqtail:
        w["v"][:, tail_channels] *= TAIL_VALUE_PER_SQRT_TOKEN * math.sqrt(length)
        tail_amplitude = math.sqrt(8 * TAIL_LOGIT) / tail_size
        for h in range(heads):
            phase = rand() * 2 * math.pi
            for rows in (w["q"][h * dim:(h + 1) * dim], w["k"][h * dim:(h + 1) * dim]):
                rows[TAIL_PAIR] += tail_amplitude * math.cos(phase) * tail_dir
                rows[TAIL_PAIR + half] += tail_amplitude * math.sin(phase) * tail_dir

    cos, sin = rotary_tables(length, dim, device)
    wqkv = torch.cat((w["q"], w["k"], w["v"]))
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "wqkv_weight": wqkv.to(torch.bfloat16), "wo_weight": w["o"].to(torch.bfloat16)}
