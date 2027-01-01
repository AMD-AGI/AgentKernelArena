"""Inputs of Qwen3-32B's attention block in a training step, for its backward.

grad_out, drawn first, is normal with standard deviation 2^-20 (a token-mean loss's residual-stream gradient in bfloat16
training without loss scaling), independent of the other inputs. In cases whose id ends in _hardtail the batch's last 4
tokens' grad_out rows are 64 times larger, and in cases whose id ends in _seqtail the last 4 tokens' rows of every
sequence.

The rotary tables are Qwen3RotaryEmbedding's (default RoPE, theta 1e6) at positions 0 .. seq_len - 1, computed in
float32 and rounded to bfloat16 as the model passes them to every layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale on a random 1 in
32 tokens each, plus a component of norm 3 along a random direction u shared by every token (the residual stream's
mean direction). The first token of every sequence is an attention sink: its hidden state, of half an ordinary
token's norm, lies almost entirely on 16 random channels (99.99% of its square norm). A random 1 in 16 of the other
tokens (at least one per sequence) are spike tokens, whose hidden state also carries a component of norm 8 along a
second random direction f, orthogonal to u, along which the other tokens have none.

The projections are normal with the trained checkpoint's standard deviations (q 0.020, k 0.023, v 0.026, o 0.023).
q_norm_weight and k_norm_weight follow the trained norms: median 1.7 and 1.8, log spread 0.3 and 0.45, 3 and 5
channels near zero. One low-frequency channel c (48 <= c < 64 or 112 <= c < 128; it rotates by at most 0.26 rad
over 8192 positions) carries the sink, as channel 50, 112 or 114 does in the checkpoint, where k_norm_weight is 7.25
to 19.75 in 6 of the 9 layers read:
- k_norm_weight[c] = 10, q_norm_weight[c] = 2;
- every key head's row c of k_proj_weight reads the sink's channels (1.0 along the sink's direction, other entries
  0.2 times the usual), so the sink's normalized key concentrates on channel c and other keys stay small there;
- every query head's row c of q_proj_weight has 0.3 times the usual entries; in 6 sink heads it also reads f with
  1.3 to 1.69, so the spike tokens' queries there put most of their attention on the sink, with logits up to about
  160;
- v_proj_weight's columns at the sink's channels are 0.01 times the usual and it has no component along u or f, so
  the sink's value is small and attending to it is close to a no-op, as in trained models.
Self heads: the 8 query heads of one random key/value head read the key projection's rows other than c, so that each
one's raw query is a times that head's raw key plus its own random part, with a correlation between the two of 0.3 to
0.5 (uniform per head): a query's logit on its own key is then well above the others, so that every key, the
sequence's last ones included, takes a share of the key and value gradients.
"""
import torch

ROPE_THETA = 1000000.0  # config.json rope_theta
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
OUTLIER_EVERY = 32
SHARED_NORM = 3.0
SPIKE_EVERY = 16
SPIKE_NORM = 8.0
SINK_CHANNELS = 16
SINK_KEY = 1.0
SINK_SCALE = 0.5
SINK_VALUE = 0.01
SINK_NOISE = 0.01
STRONG_SINK_HEADS = 6
STRONG_SINK_QUERY = 1.3
SINK_ROW_RANDOM = {"q_proj_weight": 0.3, "k_proj_weight": 0.2}
WEIGHT_STD = {"q_proj_weight": 0.020, "k_proj_weight": 0.023, "v_proj_weight": 0.026, "o_proj_weight": 0.023}
Q_NORM = (1.7, 0.3, 3)  # median, log spread, channels near zero
K_NORM = (1.8, 0.45, 5)
SINK_Q_NORM = 2.0
SINK_K_NORM = 10.0
GRAD_OUT_STD = 2.0 ** -20  # 9.5e-7
HARDTAIL_TOKENS = 4  # scaled tokens: the batch's last (_hardtail cases), each sequence's last (_seqtail cases)
HARDTAIL_FACTOR = 64.0
SELF_CORRELATION = (0.3, 0.5)


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Qwen3RotaryEmbedding.forward at positions 0 .. length - 1: [length, dim] cos and sin in bfloat16."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _norm_weight(dim, median, spread, near_zero, generator, device):
    weight = torch.randn(dim, generator=generator, device=device).mul_(spread).exp_().mul_(median)
    small = torch.randperm(dim, generator=generator, device=device)[:near_zero]
    weight[small] = torch.rand(near_zero, generator=generator, device=device).mul_(0.1).sub_(0.05)
    return weight


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group = heads // kv_heads

    # grad_out first, normal with standard deviation 2^-20 in float32 and rounded to bfloat16.
    grad_out = torch.randn((batch, length, hidden), generator=generator, device=device, dtype=torch.float32)
    grad_out.mul_(GRAD_OUT_STD)
    if case["id"].endswith("_hardtail"):
        # The batch's last HARDTAIL_TOKENS tokens carry HARDTAIL_FACTOR times the gradient (a power of two: their
        # bfloat16 roundings scale with it), so that a dropped remainder of the token axis shows in every output.
        grad_out.view(-1, hidden)[-HARDTAIL_TOKENS:] *= HARDTAIL_FACTOR
    elif case["id"].endswith("_seqtail"):
        # The same for the last tokens of every sequence: a remainder dropped from any sequence shows.
        grad_out[:, -HARDTAIL_TOKENS:] *= HARDTAIL_FACTOR

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    shared = _unit(hidden, generator, device)
    spike = _unit(hidden, generator, device)
    spike -= (spike @ shared) * shared
    spike /= spike.norm()
    sink = torch.zeros(hidden, device=device)
    massive = torch.randperm(hidden, generator=generator, device=device)[:SINK_CHANNELS]
    sink[massive] = torch.randn(SINK_CHANNELS, generator=generator, device=device)
    sink /= sink.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    # Outlier channels spike on a few tokens each: 8 times the median channel scale on a random 1 in 32 tokens.
    spiking = torch.rand(batch, length, OUTLIER_CHANNELS, generator=generator, device=device) < 1 / OUTLIER_EVERY
    states[..., outliers] *= torch.where(spiking, OUTLIER_SCALE * scale.median() / scale[outliers], 1.0)
    states -= (states @ spike)[..., None] * spike
    states.add_(SHARED_NORM * shared)
    # Spike tokens: a random 1 in 16 of the tokens after the first, at least one per sequence.
    draw = torch.rand(batch, length, generator=generator, device=device)
    draw[:, 0] = 2.0
    spikes = draw < 1 / SPIKE_EVERY
    spikes[torch.arange(batch, device=device), draw.argmin(-1)] = True
    states.add_(spikes[..., None] * spike, alpha=SPIKE_NORM)
    states[:, 0] = states[:, 0].mul(SINK_NOISE * SINK_SCALE).add_(SINK_SCALE * hidden ** 0.5 * sink)
    hidden_states = states.to(torch.bfloat16)
    del states, spiking, draw, spikes

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    # One of the 16 lowest-frequency channels of either half: 48-63 or 112-127.
    pick = int(torch.randint(0, 32, (1,), generator=generator, device=device))
    channel = pick // 16 * (dim // 2) + dim // 2 - 16 + pick % 16
    weights["v_proj_weight"][:, massive] *= SINK_VALUE
    for direction in (shared, spike):
        weights["v_proj_weight"] -= (weights["v_proj_weight"] @ direction)[:, None] * direction
    for name, factor in SINK_ROW_RANDOM.items():
        weights[name][channel::dim] *= factor
    weights["k_proj_weight"][channel::dim] += SINK_KEY * sink
    strong = torch.randperm(heads, generator=generator, device=device)[:STRONG_SINK_HEADS]
    spike_strength = torch.rand(STRONG_SINK_HEADS, generator=generator, device=device).mul_(0.3).add_(1).mul_(
        STRONG_SINK_QUERY)
    weights["q_proj_weight"][strong * dim + channel] += spike_strength[:, None] * spike
    # Self heads: the query heads of one key/value head read its key rows (all but c) as a multiple of them.
    w_q = weights["q_proj_weight"].view(heads, dim, hidden)
    w_k = weights["k_proj_weight"].view(kv_heads, dim, hidden)
    self_group = int(torch.randint(0, kv_heads, (1,), generator=generator, device=device))
    low, high = SELF_CORRELATION
    correlation = torch.rand(group, generator=generator, device=device).mul_(high - low).add_(low)
    rows = [r for r in range(dim) if r != channel]
    for i in range(group):
        h = self_group * group + i
        r = float(correlation[i])
        a = r * WEIGHT_STD["q_proj_weight"] / (WEIGHT_STD["k_proj_weight"] * (1 - r * r) ** 0.5)
        w_q[h, rows] += a * w_k[self_group, rows]
    q_norm = _norm_weight(dim, *Q_NORM, generator, device)
    k_norm = _norm_weight(dim, *K_NORM, generator, device)
    q_norm[channel] = SINK_Q_NORM
    k_norm[channel] = SINK_K_NORM
    cos, sin = rotary_tables(length, dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
