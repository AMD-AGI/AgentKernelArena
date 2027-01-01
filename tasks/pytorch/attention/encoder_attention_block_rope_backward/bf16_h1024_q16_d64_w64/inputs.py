"""Inputs of ModernBERT-large's attention block backward in a training step, for its sliding_attention (local) layers.

grad_out is drawn first: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss
scaling), rounded to bfloat16. A fair coin, drawn after every other input, multiplies it by 2^12 (a token-sum loss) in
about half the draws; the last draw then sets the grad_out rows of a random 1/16 of the tokens (never the first token
or the last 64 of a sequence) to exactly zero (tokens left out of the loss). In cases whose id ends in _hardtail, the
rows of the batch's last 256 tokens are then multiplied by 16 (no random numbers are drawn).

The rotary tables are ModernBertRotaryEmbedding's for sliding_attention layers (default RoPE, local_rope_theta 1e4,
over all 64 channels of a head) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16, as
ModernBertModel passes them to every local layer.

hidden_states is the layer's attn_norm output, a LayerNorm without bias (epsilon 1e-5) of a synthetic residual stream:
normal, each channel scaled by exp(0.5 z), z standard normal, normalized to unit mean square, plus a component of norm
16 along a random direction u shared by every token (the residual stream's mean direction). A random 1/16 of the
tokens ("marker" tokens) also have a component of norm 16 along a direction spread over 4 random channels
(token-sparse spikes). The first and last token
of every sequence ([CLS] and [SEP]) lie almost entirely on 16 random "massive" channels each (equal magnitudes, random
signs). The marker and massive channels are quiet (0.05 times the median scale) in every other token. The LayerNorm
weight is normal with mean 0.5 and standard deviation 0.09, with 2 channels at 0.1 (trained attn_norm weights: medians
0.29 to 0.92 over the layers, spreads 0.04 to 0.10).

The projections are normal with the trained checkpoint's median standard deviations (q, k and v rows of Wqkv 0.071, Wo
0.068). The value rows have no component along the direction the shared component u takes in hidden_states, and their
columns at both sinks' massive channels are 0.01 times the usual, so that a sink's value is small but not zero.

Random weights give nearly uniform attention, which hides window, scale and rotation errors, so the generator gives
the 16 heads roles (in a random order per draw):
- 2 edge heads per side: query and key rows of rotary pairs 3 .. 22 (channels i and i + 32) read u at phases that put
  the largest logit at distance +64.5 or -64.5, between the window's farthest key and the first key past it; their
  other rows are 0.5 times the usual;
- 2 neighbour heads, built the same way with the largest logit at distance +1 and -1;
- 2 self heads, whose key rows are 0.7 times their query rows plus 0.71 times their own draw;
- 2 strong sink heads, whose query rows of slowly rotating pairs read the marker direction (less its overlap with u)
  and whose key rows of the same pairs read the sinks' massive channels, so that a marker token's query is one-hot on
  a sink while the other queries attend as in an ordinary head: in one, pairs 26 .. 31 put a logit of 240 to 300 on
  [SEP], the last key; in the other, pairs 29 .. 31 put logits past 88 on both sinks, the higher (125 to 145, [CLS] or [SEP] drawn
  per draw) 15 to 20 above the other;
- 6 ordinary heads, query and key rows scaled by a temperature log-uniform on [1, 1.4];
- in every head but the strong ones, pair 31 reads [CLS] and pair 30 [SEP] with logit offsets uniform on [0, 5.5].
"""
import math

import torch

GRAD_OUT_STD = 2.0 ** -20  # a token-mean loss's gradient in bfloat16 training without loss scaling
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, in about half the draws
QUIET_FRACTION = 1 / 16  # tokens whose grad_out row is exactly zero
QUIET_TAIL_FREE = 64  # the last tokens of a sequence keep their grad_out rows
HARDTAIL_TOKENS, HARDTAIL_SCALE = 256, 16.0  # _hardtail cases: the batch's last 256 tokens' grad_out times 16
ROPE_THETA = 10000.0  # local_rope_theta, rope_parameters["sliding_attention"]
NORM_EPS = 1e-5  # norm_eps of attn_norm
CHANNEL_SPREAD = 0.5
SHARED_NORM = 16.0
MARKER_CHANNELS = 4
MARKER_FRACTION = 1 / 16  # tokens whose residual has the marker component
MARKER_NORM = 16.0
MASSIVE_CHANNELS = 16
MASSIVE_QUIET = 0.05  # scale of the marker and massive channels in the other tokens, relative to the median channel
SINK_NOISE = 0.01  # a sink token's residual: this times its draw, plus its massive component of norm sqrt(1024)
LN_WEIGHT_MEAN, LN_WEIGHT_STD, LN_WEIGHT_LOW, LN_LOW_CHANNELS = 0.5, 0.09, 0.1, 2
WEIGHT_STD = {"q": 0.071, "k": 0.071, "v": 0.071, "o": 0.068}
SINK_VALUE_SCALE = 0.01
TEMPERATURE_LOG2 = math.log2(1.4)
# Positional heads: amplitude of each rotary pair's logit term (|q_pair| |k_pair| / 8) and the distance (key position
# minus query position) of the largest logit.
POSITIONAL_AMPLITUDE = {**{p: 1.2 for p in range(3, 12)}, **{p: 0.6 for p in range(12, 23)}}
EDGE_DISTANCE = 64.5
POSITIONAL_OTHER_ROWS = 0.5
STRONG_PAIRS = range(26, 32)
STRONG_LOGIT = (240.0, 300.0)  # the single-sink head's [SEP] logit over STRONG_PAIRS, for a marker query
PAIR_PAIRS = range(29, 32)  # the two-sink head's pairs (at most 0.16 radians over 8192 positions in global layers)
PAIR_LOGIT = (125.0, 145.0)  # its higher sink's logit, for a marker query
PAIR_GAP = (15.0, 20.0)  # how far the other sink's logit is below
MEDIUM_PAIRS = {"cls": 31, "sep": 30}
MEDIUM_LOGIT = 5.5  # largest logit offset of a medium sink (half the forward's)
SELF_SHARE = 0.7
ROLES = ["edge+", "edge+", "edge-", "edge-", "next", "previous", "self", "self", "strong_single", "strong_pair",
         "ordinary", "ordinary", "ordinary", "ordinary", "ordinary", "ordinary"]
DISTANCE = {"edge+": EDGE_DISTANCE, "edge-": -EDGE_DISTANCE, "next": 1.0, "previous": -1.0}


def _unit(v):
    return v / v.norm()


def rotary_tables(length, dim, device):
    """ModernBertRotaryEmbedding.forward for sliding_attention at positions 0 .. length - 1: [length, dim] cos and sin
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

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    def rand():
        return float(torch.rand(1, generator=generator, device=device))

    grad_out = torch.randn((batch, length, hidden), generator=generator, device=device, dtype=torch.float32)
    grad_out = grad_out.mul_(GRAD_OUT_STD).to(torch.bfloat16)

    # The residual stream and its attn_norm LayerNorm (no bias).
    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    marker_channels = channels[:MARKER_CHANNELS]
    massive = {"cls": channels[MARKER_CHANNELS:MARKER_CHANNELS + MASSIVE_CHANNELS],
               "sep": channels[MARKER_CHANNELS + MASSIVE_CHANNELS:MARKER_CHANNELS + 2 * MASSIVE_CHANNELS]}
    scale[channels[:MARKER_CHANNELS + 2 * MASSIVE_CHANNELS]] = MASSIVE_QUIET * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = _unit(randn(hidden))
    marker = torch.zeros(hidden, device=device)
    marker[marker_channels] = randn(MARKER_CHANNELS)
    marker = _unit(marker)
    sink = {}
    for name in ("cls", "sep"):
        sink[name] = torch.zeros(hidden, device=device)
        sink[name][massive[name]] = torch.randint(0, 2, (MASSIVE_CHANNELS,), generator=generator,
                                                  device=device) * 2.0 - 1.0
        sink[name] = _unit(sink[name])
    ln_weight = randn(hidden).mul_(LN_WEIGHT_STD).add_(LN_WEIGHT_MEAN).clamp_(min=0.07)
    ln_weight[channels[-LN_LOW_CHANNELS:]] = LN_WEIGHT_LOW

    residual = randn(batch, length, hidden).mul_(scale).add_(SHARED_NORM * shared)
    marked = torch.rand(batch, length, 1, generator=generator, device=device) < MARKER_FRACTION
    marked[:, 0] = marked[:, -1] = False
    residual.add_(marked * (MARKER_NORM * marker))
    for name, position in (("cls", 0), ("sep", length - 1)):
        residual[:, position].mul_(SINK_NOISE).add_(hidden ** 0.5 * sink[name])
    hidden_states = torch.nn.functional.layer_norm(residual, (hidden,), ln_weight, None, NORM_EPS)
    del residual
    # Unit directions the shared component, the marker and each sink take in hidden_states.
    u_dir = _unit(ln_weight * (shared - shared.mean()))
    u_size = float((hidden_states[:, 1:-1] @ u_dir).mean())
    # The marker direction less its overlap with u, which every token carries: only marker tokens read it.
    m_dir = _unit(ln_weight * (marker - marker.mean()))
    m_dir = _unit(m_dir - (m_dir @ u_dir) * u_dir)
    m_size = float((hidden_states @ m_dir)[marked[..., 0]].mean()) if bool(marked.any()) else 1.0
    del marked
    sink_dir, sink_size = {}, {}
    for name, position in (("cls", 0), ("sep", length - 1)):
        sink_dir[name] = _unit(hidden_states[:, position].mean(0))
        sink_size[name] = float((hidden_states[:, position] @ sink_dir[name]).mean())
    hidden_states = hidden_states.to(torch.bfloat16)

    w = {name: randn(rows, hidden).mul_(std) for name, rows, std in
         (("q", hidden, WEIGHT_STD["q"]), ("k", hidden, WEIGHT_STD["k"]), ("v", hidden, WEIGHT_STD["v"]),
          ("o", hidden, WEIGHT_STD["o"]))}
    w["v"] -= (w["v"] @ u_dir)[:, None] * u_dir
    w["v"][:, torch.cat((massive["cls"], massive["sep"]))] *= SINK_VALUE_SCALE

    order = torch.randperm(heads, generator=generator, device=device).tolist()
    single = "sep"  # the single-sink head's sink, the last key, whose value in that head is close to a no-op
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
                size = math.sqrt(8 * per_pair / (m_size * sink_size[single]))
                _set_pair(q, pair, half, m_dir, size, phase)
                _set_pair(k, pair, half, sink_dir[single], size, phase)
        elif role == "strong_pair":
            # The key rows read both sinks' directions, weighted so that each sink gets its logit.
            size = math.sqrt(8 * pair_logit[high] / len(PAIR_PAIRS) / (m_size * sink_size[high]))
            reads = sum(8 * pair_logit[name] / len(PAIR_PAIRS) / (size * m_size * sink_size[name]) * sink_dir[name]
                        for name in ("cls", "sep"))
            for pair in PAIR_PAIRS:
                phase = rand() * 2 * math.pi
                _set_pair(q, pair, half, m_dir, size, phase)
                _set_pair(k, pair, half, reads, 1.0, phase)
        else:
            for name, pair in MEDIUM_PAIRS.items():
                phase = rand() * 2 * math.pi
                size = math.sqrt(8 * rand() * MEDIUM_LOGIT / (u_size * sink_size[name]))
                _set_pair(q, pair, half, u_dir, size, phase)
                _set_pair(k, pair, half, sink_dir[name], size, phase)

    cos, sin = rotary_tables(length, dim, device)
    wqkv = torch.cat((w["q"], w["k"], w["v"]))
    if rand() < 0.5:  # the loss's reduction, the last random draw: a token sum instead of a token mean
        grad_out.mul_(TOKEN_SUM_SCALE)
    quiet = torch.rand(batch, length, generator=generator, device=device) < QUIET_FRACTION
    quiet[:, 0] = False
    quiet[:, max(1, length - QUIET_TAIL_FREE):] = False
    grad_out.masked_fill_(quiet[..., None], 0)
    if case["id"].endswith("_hardtail"):  # the batch's last tokens carry several times the gradient
        grad_out.view(-1, hidden)[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            "wqkv_weight": wqkv.to(torch.bfloat16), "wo_weight": w["o"].to(torch.bfloat16), "grad_out": grad_out}
