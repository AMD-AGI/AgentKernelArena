"""Inputs of Qwen3-30B-A3B's attention block in a training step, and the gradient of its output.

grad_out is drawn first: normal with standard deviation 2^-20 (a token-mean loss's residual-stream gradient in bfloat16
training without loss scaling). In cases whose id ends in _hardtail the batch's last 16 token rows are 64 times larger.

The rotary tables are Qwen3MoeRotaryEmbedding's (default RoPE, theta 1e6) at positions 0 .. seq_len - 1, computed in
float32 and rounded to bfloat16 as the model passes them to every layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along
a random direction u shared by every token (the residual stream's mean direction). The first token of every sequence
is an attention sink: its hidden state lies almost entirely on 3 random "massive" channels.

The projections are normal with the trained checkpoint's standard deviations (q 0.026, k 0.025, v 0.030, o 0.026);
q_norm_weight and k_norm_weight follow the trained norms: median * exp(spread * z), z standard normal clipped to
[-3, 3], median 1.7 and 1.8, log spread 0.3 and 0.35, 4 and 6 channels drawn near zero (fewer where the sink channels
below overwrite them). Structure on top of that:
- Sink: the 16 lowest-frequency channels of the first half (48-63; they rotate by at most 0.26 rad over 8192
  positions) carry it, each with a weight p uniform on [0.5, 1.5]. Every key head's rows there read the massive
  channels (0.5 p along them, other entries 0.2 times the usual) and k_norm_weight there is 3.5 sqrt(p), so the sink's
  normalized key lies on those channels; every query head's rows there read u with strength s p (other entries 0.2
  times the usual), s uniform on [0, 0.35] for ordinary heads and on [1.5, 1.9] for 3 strong heads, and
  q_norm_weight there is 2.5 sqrt(p). v_proj_weight's columns at the massive channels are 0.1 times the usual, so the
  sink's value is small.
- Self heads: 4 query heads of one key/value group (not strong, s = 0) mix the group's key rows into their own
  outside the sink channels (query row = sqrt(1 - m^2) row + m (0.026 / 0.025) key row, m uniform on [0.3, 0.5] per
  head), so a query puts a large share of its mass on its own key and a sequence's last keys carry key and value
  gradient.
In cases whose id ends in _marker (keyed on that suffix; no random number is drawn for it, and the other inputs are
unchanged), the token at min(seq_len // 4 + 8 b, seq_len - 2) of sequence b becomes a marker, alpha sqrt(hidden_size)
times the sink's direction plus sqrt(1 - alpha^2) times its own hidden state, and every 31st token after it a reader,
0.6 x + 0.8 sqrt(hidden_size) u, whose queries in the heads that read u on the sink channels lie almost wholly there.
alpha (bisection in float64 from the bfloat16 values) sets the median, over the strong heads' reader rows, of the
sink's logit less the marker's to min(9, max(3, m - 92)), m the median of the sink's logits there, so that those rows
hold two logits past 88; the marker's value is close to an ordinary token's.
"""
import torch

ROPE_THETA = 1000000.0  # config.json rope_theta
GRAD_STD = 2.0 ** -20
HARDTAIL_TOKENS = 16
HARDTAIL_SCALE = 64.0
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 3.0
MASSIVE_CHANNELS = 3
SINK_NOISE = 0.01
WEIGHT_STD = {"q_proj_weight": 0.026, "k_proj_weight": 0.025, "v_proj_weight": 0.030, "o_proj_weight": 0.026}
Q_NORM = (1.7, 0.3, 4)  # median, log spread, channels near zero
K_NORM = (1.8, 0.35, 6)
NORM_Z = 3.0  # the normal draw behind a norm weight is clipped to [-3, 3]
SINK_CHANNELS = 16
SINK_ROW_RANDOM = 0.2
SINK_KEY = 0.5
SINK_K_NORM = 3.5
SINK_Q_NORM = 2.5
SINK_VALUE = 0.1
SINK_QUERY = 0.35
STRONG_SINK_HEADS = 3
STRONG_SINK_QUERY = (1.5, 1.9)
SELF_HEADS = 4
SELF_MIX = (0.3, 0.5)


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Qwen3MoeRotaryEmbedding.forward at positions 0 .. length - 1: [length, dim] cos and sin in bfloat16."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def _norm_weight(dim, median, spread, near_zero, generator, device):
    weight = torch.randn(dim, generator=generator, device=device).clamp_(-NORM_Z, NORM_Z)
    weight.mul_(spread).exp_().mul_(median)
    small = torch.randperm(dim, generator=generator, device=device)[:near_zero]
    weight[small] = torch.rand(near_zero, generator=generator, device=device).mul_(0.1).sub_(0.05)
    return weight


def _uniform(n, bounds, generator, device):
    low, high = bounds
    return torch.rand(n, generator=generator, device=device).mul_(high - low).add_(low)


MARKER_SUFFIX = "_marker"
MARKER_GAP = (3.0, 9.0)  # bounds of the median, over the strong heads' reader rows, of sink logit less marker logit
MARKER_LOGIT = 92.0  # between those bounds the median gap is the sink's median logit there less this
READER_EVERY = 31
READER_SHARED = 0.8  # a reader's hidden state: sqrt(1 - 0.8^2) x + 0.8 sqrt(hidden_size) u


def _normed_rotated(x, weight, norm_weight, epsilon, cos, sin, heads, dim):
    """float64 q or k heads of the rows x [n, hidden] at the tables' rows cos, sin [n, dim]: [n, heads, dim]."""
    t = (x @ weight.T).view(x.shape[0], heads, dim)
    t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + epsilon) * norm_weight
    half = dim // 2
    return t * cos[:, None] + torch.cat((-t[..., half:], t[..., :half]), -1) * sin[:, None]


def _place_markers(hidden_states, w_q, w_k, q_norm, k_norm, cos, sin, epsilon, sink, shared, strong, kv_heads):
    """Marker and reader tokens of the _marker cases (no random numbers); returns the new bfloat16 hidden_states.

    In sequence b the token at min(seq_len // 4 + 8 b, seq_len - 2) becomes a marker, a partial copy of the sink:
    alpha sqrt(hidden_size) times the sink's direction plus sqrt(1 - alpha^2) times its own hidden state; every
    READER_EVERY-th token after it becomes a reader, its hidden state turned toward u, so that its queries in the heads
    that read u on the sink channels lie almost wholly there. alpha is set by bisection (float64 from the bfloat16
    values) so that over the strong heads' reader rows the median of the sink's logit less the marker's is
    min(9, max(3, m - 92)), m the median of the sink's logits there."""
    batch, length, hidden = hidden_states.shape
    dim = w_k.shape[0] // kv_heads
    heads = w_q.shape[0] // dim
    group = heads // kv_heads
    wq, wk, gq, gk = w_q.double(), w_k.double(), q_norm.double(), k_norm.double()
    cos64, sin64 = cos.double(), sin.double()
    states = hidden_states.clone()
    kv = strong // group
    for b in range(batch):
        marker = min(length // 4 + 8 * b, length - 2)
        readers = torch.arange(marker + READER_EVERY, length, READER_EVERY, device=states.device)
        x = states[b, readers].float()
        x = x * (1 - READER_SHARED ** 2) ** 0.5 + READER_SHARED * hidden ** 0.5 * shared
        states[b, readers] = x.to(states.dtype)
        q = _normed_rotated(states[b, readers].double(), wq, gq, epsilon, cos64[readers], sin64[readers], heads, dim)
        q = q[:, strong]  # [readers, strong heads, dim]
        k_sink = _normed_rotated(states[b, :1].double(), wk, gk, epsilon, cos64[:1], sin64[:1], kv_heads, dim)[0, kv]
        sink_logits = (q * k_sink).sum(-1) * dim ** -0.5
        own = states[b, marker].float()
        target = min(MARKER_GAP[1], max(MARKER_GAP[0], sink_logits.median().item() - MARKER_LOGIT))

        def gap(alpha):
            x_m = (alpha * hidden ** 0.5 * sink + (1 - alpha * alpha) ** 0.5 * own).to(states.dtype)
            k_m = _normed_rotated(x_m.double()[None], wk, gk, epsilon, cos64[marker:marker + 1],
                                  sin64[marker:marker + 1], kv_heads, dim)[0, kv]
            return (sink_logits - (q * k_m).sum(-1) * dim ** -0.5).median().item(), x_m

        low, high = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (low + high)
            if gap(mid)[0] > target:
                low = mid
            else:
                high = mid
        states[b, marker] = gap(high)[1]
    return states


def block_inputs(case, generator, device):
    """hidden_states, the rotary tables and the parameters (the forward's inputs but epsilon)."""
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group = heads // kv_heads

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    sink = torch.zeros(hidden, device=device)
    massive = torch.randperm(hidden, generator=generator, device=device)[:MASSIVE_CHANNELS]
    sink[massive] = torch.randn(MASSIVE_CHANNELS, generator=generator, device=device)
    sink /= sink.norm()
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    states.add_(SHARED_NORM * shared)
    states[:, 0] = states[:, 0].mul(SINK_NOISE).add_(hidden ** 0.5 * sink)
    hidden_states = states.to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])
    w_q = weights["q_proj_weight"].view(heads, dim, hidden)
    w_k = weights["k_proj_weight"].view(kv_heads, dim, hidden)
    weights["v_proj_weight"][:, massive] *= SINK_VALUE
    channels = torch.arange(dim // 2 - SINK_CHANNELS, dim // 2, device=device)
    profile = _uniform(SINK_CHANNELS, (0.5, 1.5), generator, device)
    w_k[:, channels] *= SINK_ROW_RANDOM
    w_q[:, channels] *= SINK_ROW_RANDOM
    w_k[:, channels] += SINK_KEY * profile[None, :, None] * sink
    strength = _uniform(heads, (0.0, SINK_QUERY), generator, device)
    strong = torch.randperm(heads, generator=generator, device=device)[:STRONG_SINK_HEADS]
    strength[strong] = _uniform(STRONG_SINK_HEADS, STRONG_SINK_QUERY, generator, device)
    self_group = int(torch.randint(kv_heads, (1,), generator=generator, device=device))
    strong_heads = set(strong.tolist())
    self_heads = [h for h in range(self_group * group, (self_group + 1) * group) if h not in strong_heads][:SELF_HEADS]
    mix = _uniform(len(self_heads), SELF_MIX, generator, device)
    other = torch.ones(dim, dtype=torch.bool, device=device)
    other[channels] = False
    ratio = WEIGHT_STD["q_proj_weight"] / WEIGHT_STD["k_proj_weight"]
    for head, m in zip(self_heads, mix.tolist()):
        w_q[head, other] = w_q[head, other] * (1 - m * m) ** 0.5 + w_k[self_group, other] * (m * ratio)
        strength[head] = 0.0
    w_q[:, channels] += strength[:, None, None] * profile[None, :, None] * shared
    q_norm = _norm_weight(dim, *Q_NORM, generator, device)
    k_norm = _norm_weight(dim, *K_NORM, generator, device)
    q_norm[channels] = SINK_Q_NORM * profile.sqrt()
    k_norm[channels] = SINK_K_NORM * profile.sqrt()
    cos, sin = rotary_tables(length, dim, device)
    weights = {name: w.to(torch.bfloat16) for name, w in weights.items()}
    q_norm, k_norm = q_norm.to(torch.bfloat16), k_norm.to(torch.bfloat16)
    if str(case["id"]).endswith(MARKER_SUFFIX):
        epsilon = float(case.get("scalars", {}).get("epsilon", 1e-6))
        hidden_states = _place_markers(hidden_states, weights["q_proj_weight"], weights["k_proj_weight"], q_norm,
                                       k_norm, cos, sin, epsilon, sink, shared, strong, kv_heads)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin, **weights,
            "q_norm_weight": q_norm, "k_norm_weight": k_norm}


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    grad = torch.randn(axes["batch"], axes["seq_len"], axes["hidden_size"], generator=generator, device=device)
    grad.mul_(GRAD_STD)
    if str(case["id"]).endswith("_hardtail"):
        grad.view(-1, axes["hidden_size"])[-HARDTAIL_TOKENS:] *= HARDTAIL_SCALE
    grad_out = grad.to(torch.bfloat16)
    del grad
    return {"grad_out": grad_out, **block_inputs(case, generator, device)}
