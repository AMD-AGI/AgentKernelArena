"""Inputs of Kimi K2's and Kimi K2.5's attention block (DeepseekV3Attention) in a training step, for its backward:
activations, weights, rope tables, the softmax scale and grad_out. The forward task's generator with three changes
(BOS_KEY 0.35, SINK_HIGH 5, S_FEATURE 24) and grad_out.

softmax_scale is a case scalar with three values: Kimi K2's 192^-0.5 (0.1 ln 32 + 1)^2, Kimi K2.5's
192^-0.5 (0.1 ln 64 + 1)^2 and 192^-0.5 (the scale without YaRN's mscale), each rounded to float32; make_inputs refuses
any other. cos and sin are DeepseekV3RotaryEmbedding's tables for positions 0..seq_len-1 (rope_theta 50000, original
4096 positions, attention factor 1; float32, rounded to bfloat16): Kimi K2's (YaRN factor 32, beta_fast 1, beta_slow
1) with its scale and with 192^-0.5, Kimi K2.5's (factor 64, beta_fast 32, beta_slow 1) with its scale. The engineered
logits below are built for the case's scale, so they are the same for every scale; the ordinary heads' logits scale
with it.

The checkpoints' license keeps their weights out of the Census, so every scale is synthetic: the projections are normal
with standard deviation 0.02 (the configurations' initializer_range) apart from the engineered directions below. The
RMS-norm weights are m exp(0.3 g), g standard normal, with medians m of 0.6 (q_a_layernorm) and 1.6 (kv_a_layernorm).
Each head's query rows (q_b_proj) are scaled by exp(0.1 g), so the heads' attention temperatures differ.

hidden_states is the input RMS norm's output: per token, h = z + 0.7 m with z standard normal and m a standard normal
vector shared by every token (the residual stream's mean), divided by its RMS and multiplied per channel by exp(0.3 g);
the channel scales have unit mean square. In 4 random channels a random 1 in 64 tokens also carry a spike of 16 times
the median channel scale (one sign per channel, magnitude varying by 25%). The first token of every sequence is a BOS
token: its h also carries 10 e, e a fixed standard normal vector. Every sequence holds two marker tokens at distinct
random positions in [max(ceil(seq_len / 2), B), seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len
(so both lie in the second half and past the first B keys): the top marker's h is sqrt(7168) times a unit direction mu,
the second's sqrt(7168) (0.955 mu + 0.296 w), w a unit direction orthogonal to mu; no other token has a component
along mu or w. The last token of every sequence and a random 1 in 32 of the tokens after both markers are marker
queries, whose h also carries 3 f (f another fixed standard normal vector) before the normalization; their component
along the shared direction is then set to the mean of the other tokens' (BOS tokens aside).

Latent features. An RMS norm scales its latent channel by channel, so a feature of the pre-norm latent along a unit
direction d is read after the norm through d divided by the norm weight, and a latent along d is, after the norm,
proportional to d times the norm weight. Each feature direction is drawn so that the norm weight maps it to random
signs of equal size: after the norm a feature lies on all latent channels evenly. Ordinary latent channels have an RMS
of 0.02 sqrt(7168) (one unit below):

- q_a_proj maps the shared direction to a latent direction d_Q alone, so the q latent along d_Q is about 6 units for
  every token and the queries have no other common component; it maps the marker queries' f to an orthogonal d_S
  (about S_FEATURE units on marker queries, near 0 elsewhere).
- kv_a_proj_with_mqa's latent rows are orthogonal to every sequence's BOS state as first drawn and to mu and w, except
  for three maps: the BOS direction to d_C (40 units for a BOS token), mu to a_M and w to a_W (40 units each: the top
  marker's latent is 40 a_M, the second's 40 (0.955 a_M + 0.296 a_W)). d_C and a_W are orthogonal to a_M and to a_M
  times the squared norm weight, so the read along a_M after the norm, r_M, sees neither and the second marker's read
  is 0.955 times the top marker's. Its k_rot rows read mu and w with 0.2 of their random entries (the markers' rotary
  parts are a fifth of an ordinary key's). In rotary pairs 0-7 (the fastest, 1 to 0.094 rad per position, unscaled by
  YaRN in both tables) the k_rot rows read the shared direction as a common vector c of LOCAL_COMMON units per pair
  (random phases), and their other entries are 0.3 times the usual; in the other pairs they do not read it.

Heads (roles drawn per draw). 4 marker heads have no sink: their key rows read r_M into a unit vector u_h (u_h's other
input weights are random, orthogonal to r_M and to the second marker's extra direction), and their nope query rows map
the marker queries' feature to delta u_h, so that a marker query's logit is about 205 on the top marker and 9 lower on
the second, with every other logit of the row far below: a softmax without the running-maximum subtraction overflows,
the rows' maxima span more than 192, and a first-tile maximum or a clamped exp fails. 8 local heads: their rotary query
rows map d_Q's common feature to a multiple of c, so a query's logit on the key at distance d has a term
A sum_p cos(d theta_p) / 8 over pairs 0-7, A uniform in [LOCAL_LOW, LOCAL_HIGH] per head (largest on the query's own
key, about 0.9 A on the previous one, near 0 from about 10 back): the last queries read the last keys. In every other
head the rotary query rows do not read d_Q. In all 60 heads that are not marker heads the BOS token is an attention
sink: the key rows of kv_b_proj map the BOS latent's direction to u_h and the rest of the latent orthogonally to u_h,
and the nope query rows map the common query feature to gamma_h u_h, so the BOS key's logit has an extra term L_h for
every query, L_h uniform in [SINK_LOW, SINK_HIGH] in the 52 sink heads and in [-2, 2] in the local heads. The value
rows of kv_b_proj are orthogonal to the mean normalized latents of the BOS tokens and of the other tokens and read the
BOS latent's and the top marker's directions only through a small random response: the sink's and the top marker's
values are 0.1 times a typical value's RMS, and the values have no common mean. o_proj_weight is drawn as is.

Last, every sequence's BOS token gains a latent part of its own, so that no two sequences share a BOS key or value:
its hidden state takes the smallest change that adds to its kv latent a normal vector of BOS_PART units per channel,
without its components along d_C, a_M, a_M times the squared norm weight and g (the part of d_C times the squared norm
weight orthogonal to those three), plus the multiple of g that keeps the latent's read along e_C after the norm; its
query latent, its k_rot and its components along mu and w are unchanged up to the BOS row's bf16 rounding. The part's
random numbers come after every other input's.

grad_out (drawn after every other input): normal with standard deviation 2^-20 (a token-mean loss's gradient in bf16
training without loss scaling), or 2^-8 (a token-sum loss's) when a fair coin drawn after the normals says so; then a
random 1 in 64 of the tokens at positions 1 .. seq_len - 65 of each sequence that are neither BOS nor a marker get
zero rows (tokens left out of the loss). In cases whose id ends in _hardtail every sequence's last HARDTAIL_TOKENS
tokens' rows are HARDTAIL_FACTOR times larger, and its last HARDTAIL_LAST tokens' HARDTAIL_LAST_FACTOR times.
"""
import math

import torch

# softmax_scale values (float32) and the rope tables each takes: (YaRN factor, beta_fast, beta_slow).
SCALE_TABLES = {
    0.1308608055114746: (32.0, 1.0, 1.0),   # Kimi K2: 192^-0.5 (0.1 ln 32 + 1)^2
    0.14467962086200714: (64.0, 32.0, 1.0),  # Kimi K2.5: 192^-0.5 (0.1 ln 64 + 1)^2
    0.07216878235340118: (32.0, 1.0, 1.0),  # 192^-0.5, with Kimi K2's tables
}
DEFAULT_SCALE = 0.1308608055114746
WEIGHT_STD = 0.02  # config.json initializer_range
SHARED = 0.7
BOS_WEIGHT = 10.0
CHANNEL_SPREAD = 0.3
SPIKE_CHANNELS = 4
CHANNEL_SPIKE_FRACTION = 1.0 / 64
CHANNEL_SPIKE_SCALE = 16.0
NORM_SPREAD = 0.3
Q_NORM_MEDIAN, KV_NORM_MEDIAN = 0.6, 1.6
HEAD_SPREAD = 0.1
# Latent features, in units of an ordinary latent channel's RMS (WEIGHT_STD * sqrt(hidden_size)).
Q_FEATURE = 6.0
S_FEATURE = 24.0
C_FEATURE = 40.0
M_FEATURE = 40.0
SINK_LOW, SINK_HIGH = -2.0, 5.0
LOCAL_SINK_LOW, LOCAL_SINK_HIGH = -2.0, 2.0
BOS_KEY = 0.35
VALUE_SINK = 0.1
MARKER_HEADS = 4
LOCAL_HEADS = 8
LOCAL_PAIRS = 8
LOCAL_COMMON = 3.0   # the common k_rot vector's norm per local pair, in units
LOCAL_NOISE = 0.3    # the local pairs' other k_rot entries, against the usual
LOCAL_LOW, LOCAL_HIGH = 9.0, 12.0
SECOND_MARKER = 0.955
MARKER_ROTARY = 0.2
TOP_LOGIT = 205.0
BOS_PART = 0.3  # each BOS latent's own part, units per channel
QUERY_FRACTION = 1.0 / 32
QUERY_WEIGHT = 3.0
ROPE_THETA = 50000.0
YARN_ORIGINAL = 4096
MAX_TOKENS = 32768
TOKEN_MEAN_GRAD, TOKEN_SUM_GRAD = 2.0 ** -20, 2.0 ** -8
ZERO_FRACTION = 1.0 / 64
HARDTAIL_TOKENS, HARDTAIL_FACTOR = 256, 32.0
HARDTAIL_LAST, HARDTAIL_LAST_FACTOR = 8, 128.0


def _yarn_inv_freq(dim, factor, beta_fast, beta_slow):
    """_compute_yarn_parameters of transformers/modeling_rope_utils.py (truncate, attention factor 1), on the CPU."""
    def correction_dim(rotations):
        return (dim * math.log(YARN_ORIGINAL / (rotations * 2 * math.pi))) / (2 * math.log(ROPE_THETA))

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = ROPE_THETA ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extrapolation_factor = 1 - ramp
    return inv_freq_interpolation * (1 - extrapolation_factor) + inv_freq_extrapolation * extrapolation_factor


def rope_tables(seq_len, dim, device, softmax_scale):
    """DeepseekV3RotaryEmbedding.forward for position_ids = arange(seq_len), cast to bfloat16."""
    inv_freq = _yarn_inv_freq(dim, *SCALE_TABLES[softmax_scale]).to(device=device, dtype=torch.float)
    freqs = torch.arange(seq_len, device=device).float()[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * 1.0).to(torch.bfloat16), (emb.sin() * 1.0).to(torch.bfloat16)


def case_scale(case):
    value = float(case.get("scalars", {}).get("softmax_scale", DEFAULT_SCALE))
    for known in SCALE_TABLES:
        if abs(value - known) <= 1e-6 * known:
            return known
    raise ValueError(f"case {case['id']}: softmax_scale {value!r} is outside the task's domain {list(SCALE_TABLES)}")


def _normal(shape, std, generator, device):
    return torch.randn(shape, generator=generator, device=device).mul_(std)


def _unit(shape, generator, device):
    vector = torch.randn(shape, generator=generator, device=device)
    return vector / vector.norm(dim=-1, keepdim=True)


def _flat(gain, generator, device):
    """A unit pre-norm direction that the norm's weight maps to random signs of equal size."""
    signs = torch.randint(0, 2, gain.shape, generator=generator, device=device).mul_(2).sub_(1)
    direction = signs / gain
    return direction / direction.norm()


def _orthonormal(vectors):
    """Gram-Schmidt over the rows (rows already in the span of the earlier ones are dropped)."""
    basis = []
    for vector in vectors:
        for other in basis:
            vector = vector - (other @ vector) * other
        norm = vector.norm()
        if norm > 1e-3:
            basis.append(vector / norm)
    return torch.stack(basis)


def _unit_orthogonal(vector, others):
    """vector made orthogonal to the rows of others, then normalized."""
    basis = _orthonormal(others)
    vector = vector - (basis @ vector) @ basis
    return vector / vector.norm()


def _map_input(weight, direction, image):
    """weight [..., out, in] made to map the unit input direction to image [..., out]: its response to the direction is
    replaced, its response to the orthogonal complement kept."""
    weight.sub_((weight @ direction)[..., None] * direction).add_(image[..., None] * direction)


def _map_output(weight, direction, image):
    """weight [out, in] given the output component image [in] along the unit output direction, replacing its own."""
    weight.sub_(direction[:, None] * (direction @ weight)).add_(direction[:, None] * image)


def _marker_positions(batch, seq_len, generator, device):
    """Per sequence the top and the second marker's positions, distinct, in [max(ceil(seq_len / 2), B), seq_len - 1)."""
    block = 64
    while 2 * block + 3 <= seq_len:
        block *= 2
    lo = max(-(-seq_len // 2), block)
    hi = seq_len - 1
    draws = torch.rand(batch, hi - lo, generator=generator, device=device, dtype=torch.float64).argsort(-1)[:, :2] + lo
    return draws[:, 0], draws[:, 1]


def _bos_part(hidden_states, q_a_weight, kv_a_weight, gain, d_c, a_m, markers, unit, generator):
    """Every sequence's BOS token gains a latent part of its own (see the module docstring), computed in float64; the
    random numbers come after every other input's."""
    batch, kv_lora = hidden_states.shape[0], d_c.shape[0]
    part = torch.randn(batch, kv_lora, generator=generator, device=hidden_states.device)
    f64 = torch.float64
    g2 = gain.to(f64).square()
    d, a = d_c.to(f64), a_m.to(f64)
    keep = _orthonormal(torch.stack([d, a, g2 * a]))
    g_d = g2 * d
    g = g_d - (keep @ g_d) @ keep
    g = g / g.norm()
    basis = torch.cat([keep, g[None]])
    own = part.to(f64) * (BOS_PART * unit)
    own -= (own @ basis.T) @ basis
    q_a, kv_a = q_a_weight.to(f64), kv_a_weight.to(f64)
    tokens = hidden_states[:, 0].to(f64)
    latent = tokens @ kv_a[:kv_lora].T
    read, norm2 = latent @ g_d, latent.square().sum(-1)
    moved = latent + own
    # beta g keeps read / |latent|: (read + beta (g . g_d))^2 |latent|^2 = read^2 |moved + beta g|^2, the root nearest 0
    gamma = g @ g_d
    qa = gamma ** 2 * norm2 - read ** 2
    qb = 2 * read * gamma * norm2 - 2 * read ** 2 * (moved @ g)
    qc = read ** 2 * (norm2 - moved.square().sum(-1))
    beta = qc / (-0.5 * (qb + torch.sign(qb) * (qb ** 2 - 4 * qa * qc).sqrt()))
    zeros = torch.zeros(batch, q_a.shape[0], dtype=f64, device=q_a.device)
    fixed = torch.zeros(batch, kv_a.shape[0] - kv_lora + markers.shape[0], dtype=f64, device=q_a.device)
    change = torch.cat((zeros, own + beta[:, None] * g, fixed), dim=1)
    reach = torch.cat((q_a, kv_a, markers.to(f64)))
    step = torch.cholesky_solve(change.T, torch.linalg.cholesky(reach @ reach.T)).T
    hidden_states[:, 0] = (tokens + step @ reach).to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, q_lora, kv_lora = axes["num_heads"], axes["q_lora_rank"], axes["kv_lora_rank"]
    nope, rope, v_dim = axes["qk_nope_head_dim"], axes["qk_rope_head_dim"], axes["v_head_dim"]
    qk = nope + rope
    if batch * seq_len > MAX_TOKENS:
        raise ValueError(f"case {case['id']}: {batch} x {seq_len} tokens is outside the task's domain, at most "
                         f"{MAX_TOKENS} tokens per call")
    softmax_scale = case_scale(case)
    unit = WEIGHT_STD * math.sqrt(hidden)  # an ordinary latent channel's RMS for unit-RMS hidden states

    # Tokens: BOS at 0, two markers per sequence, marker queries after both markers and at the end.
    top, second = _marker_positions(batch, seq_len, generator, device)
    positions = torch.arange(seq_len, device=device)
    after = positions[None, :] > torch.maximum(top, second)[:, None]
    queries = after & (torch.rand(batch, seq_len, generator=generator, device=device) < QUERY_FRACTION)
    queries[:, -1] = True
    rows = torch.arange(batch, device=device)

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    shared = torch.randn(hidden, generator=generator, device=device)
    bos = torch.randn(hidden, generator=generator, device=device)
    query_vec = torch.randn(hidden, generator=generator, device=device)
    states = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    states.add_(shared, alpha=SHARED)
    states[:, 0].add_(bos, alpha=BOS_WEIGHT)
    states.add_(queries[..., None] * query_vec, alpha=QUERY_WEIGHT)
    states.mul_(states.square().mean(-1, keepdim=True).rsqrt_()).mul_(scale)
    # Token-sparse spikes through a few channels rather than whole outlier channels.
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    hit = torch.rand(batch, seq_len, SPIKE_CHANNELS, generator=generator, device=device) < CHANNEL_SPIKE_FRACTION
    size = torch.randn(batch, seq_len, SPIKE_CHANNELS, generator=generator, device=device).mul_(0.25).add_(1.0)
    states[..., channels] += hit * size * sign * (CHANNEL_SPIKE_SCALE * float(scale.median()))
    del hit, size
    shared_dir = shared * scale
    shared_dir /= shared_dir.norm()
    # The marker queries keep an ordinary token's component along the shared direction (their f would shrink it).
    read = states @ shared_dir
    plain = ~queries
    plain[:, 0] = False
    states[queries] += (read[plain].mean() - read[queries])[:, None] * shared_dir
    del read, plain
    bos_dir = bos * scale
    bos_dir /= bos_dir.norm()
    query_dir = query_vec * scale
    query_dir /= query_dir.norm()
    mu = _unit_orthogonal(torch.randn(hidden, generator=generator, device=device), shared_dir[None])
    w = _unit_orthogonal(torch.randn(hidden, generator=generator, device=device), torch.stack([shared_dir, mu]))
    markers = torch.stack([mu, w])
    states -= (states @ markers.T) @ markers  # only the markers carry mu and w
    states[rows, top] = mu * math.sqrt(hidden)
    states[rows, second] = (SECOND_MARKER * mu + math.sqrt(1 - SECOND_MARKER ** 2) * w) * math.sqrt(hidden)
    hidden_states = states.to(torch.bfloat16)
    del states

    q_norm = torch.randn(q_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(Q_NORM_MEDIAN)
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(KV_NORM_MEDIAN)
    q_norm, kv_norm = q_norm.to(torch.bfloat16), kv_norm.to(torch.bfloat16)
    q_gain, kv_gain = q_norm.float(), kv_norm.float()
    # Pre-norm latent directions and the directions of the normalized latents that read them (direction / gain reads
    # the pre-norm component alone; gain * direction is where a latent along the direction lands).
    d_q = _flat(q_gain, generator, device)
    d_s = _unit_orthogonal(_flat(q_gain, generator, device), d_q[None])
    a_m = _flat(kv_gain, generator, device)
    d_c = _unit_orthogonal(_flat(kv_gain, generator, device), torch.stack([a_m, kv_gain.square() * a_m]))
    a_w = _unit_orthogonal(_flat(kv_gain, generator, device), torch.stack([a_m, kv_gain.square() * a_m, d_c]))
    e_q = q_gain * d_q / (q_gain * d_q).norm()
    v_s = d_s / q_gain / (d_s / q_gain).norm()  # orthogonal to e_Q
    e_c = kv_gain * d_c / (kv_gain * d_c).norm()
    r_m = kv_gain * a_m / (kv_gain * a_m).norm()
    f_w = kv_gain * a_w / (kv_gain * a_w).norm()  # where the second marker's extra part lands; orthogonal to r_M

    q_a = _normal((q_lora, hidden), WEIGHT_STD, generator, device)
    kv_a = _normal((kv_lora + rope, hidden), WEIGHT_STD, generator, device)
    x = hidden_states.view(-1, hidden).float()
    is_query = queries.view(-1)
    shared_read = float((x @ shared_dir).mean())
    q_a -= (q_a @ shared_dir)[:, None] * shared_dir  # no query latent direction but d_Q reads the shared direction
    _map_output(q_a, d_q, shared_dir * (Q_FEATURE * unit / shared_read))
    query_read = query_dir - (query_dir @ shared_dir) * shared_dir  # d_S does not read the shared direction
    query_read /= query_read.norm()
    _map_output(q_a, d_s, query_read * (S_FEATURE * unit / float((x[is_query] @ query_read).mean())))
    # The latent rows read neither the BOS tokens nor the markers, but through the three maps.
    special = _orthonormal(torch.cat([markers, hidden_states[:, 0].float()]))
    kv_a[:kv_lora] -= (kv_a[:kv_lora] @ special.T) @ special
    kv_a[kv_lora:] -= (1 - MARKER_ROTARY) * (kv_a[kv_lora:] @ markers.T) @ markers  # markers' k_rot a fifth
    bos_read = float((hidden_states[:, 0].float() @ bos_dir).mean())
    _map_output(kv_a[:kv_lora], d_c, bos_dir * (C_FEATURE * unit / bos_read))
    kv_a[:kv_lora] += (M_FEATURE * unit / math.sqrt(hidden)) * (a_m[:, None] * mu + a_w[:, None] * w)
    # k_rot: rows 0 .. 2 LOCAL_PAIRS - 1 (pairs 0-7, interleaved) read the shared direction as the common vector c,
    # their other entries LOCAL_NOISE times the usual; the other rows do not read it.
    rot = kv_a[kv_lora:]
    rot -= (rot @ shared_dir)[:, None] * shared_dir
    local_rows = 2 * LOCAL_PAIRS
    rot[:local_rows] *= LOCAL_NOISE
    phase = torch.rand(LOCAL_PAIRS, generator=generator, device=device).mul_(2 * math.pi)
    common = torch.stack((phase.cos(), phase.sin()), dim=-1).reshape(-1).mul_(LOCAL_COMMON * unit)
    rot[:local_rows] += (common / shared_read)[:, None] * shared_dir
    q_a_proj_weight, kv_a_proj_with_mqa_weight = q_a.to(torch.bfloat16), kv_a.to(torch.bfloat16)
    del q_a, kv_a, rot

    # The features as the bfloat16 module sees them: q_a_layernorm's output along e_Q (mean over all tokens) and along
    # v_S (mean over the marker queries), kv_a_layernorm's output along e_C (mean over the BOS tokens) and along r_M
    # (mean over the top markers), and the common k_rot vector (mean over the ordinary tokens).
    latent_q = x @ q_a_proj_weight.float().T
    latent_q *= latent_q.square().mean(-1, keepdim=True).add_(1e-6).rsqrt_()
    latent_q *= q_gain
    q_feature = float((latent_q @ e_q).mean())
    s_feature = float((latent_q[is_query] @ v_s).mean())
    del latent_q
    latent_c = x @ kv_a_proj_with_mqa_weight.float().T
    del x
    k_rot = latent_c[:, kv_lora:].view(batch, seq_len, rope)
    latent_c = latent_c[:, :kv_lora]
    latent_c *= latent_c.square().mean(-1, keepdim=True).add_(1e-6).rsqrt_() * kv_gain
    latent_c = latent_c.view(batch, seq_len, kv_lora)
    c_feature = float((latent_c[:, 0] @ e_c).mean())
    m_feature = float((latent_c[rows, top] @ r_m).mean())
    ordinary = torch.ones(batch, seq_len, dtype=torch.bool, device=device)
    ordinary[:, 0] = False
    ordinary[rows, top] = False
    ordinary[rows, second] = False
    c_vec = k_rot[ordinary][:, :local_rows].mean(0)
    # The value rows of kv_b_proj are orthogonal to e_C, r_M, the mean normalized latent of the BOS tokens and that of
    # the ordinary tokens, then read e_C and r_M with a small random response.
    value_null = _orthonormal(torch.stack([e_c, r_m, latent_c[:, 0].mean(0), latent_c[ordinary].mean(0)]))
    del latent_c, ordinary, k_rot

    roles = torch.randperm(heads, generator=generator, device=device)
    marker_heads = roles[:MARKER_HEADS]
    local_heads = roles[MARKER_HEADS:MARKER_HEADS + LOCAL_HEADS]
    sink = torch.rand(heads, generator=generator, device=device).mul_(SINK_HIGH - SINK_LOW).add_(SINK_LOW)
    sink[local_heads] = torch.rand(LOCAL_HEADS, generator=generator, device=device).mul_(
        LOCAL_SINK_HIGH - LOCAL_SINK_LOW).add_(LOCAL_SINK_LOW)
    sink[marker_heads] = 0.0
    local = torch.rand(LOCAL_HEADS, generator=generator, device=device).mul_(LOCAL_HIGH - LOCAL_LOW).add_(LOCAL_LOW)
    direction = _unit((heads, nope), generator, device)
    gamma = sink / (softmax_scale * q_feature * c_feature * BOS_KEY)
    delta = TOP_LOGIT / (softmax_scale * s_feature * m_feature)

    q_b = _normal((heads, qk, q_lora), WEIGHT_STD, generator, device)
    q_b.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    _map_input(q_b[:, :nope], e_q, gamma[:, None] * direction)  # the only common component of the nope queries
    q_b_marker = q_b[marker_heads, :nope]
    _map_input(q_b_marker, v_s, delta * direction[marker_heads])
    q_b[marker_heads, :nope] = q_b_marker
    # Rotary query rows: no common component but in the local heads, where it is a multiple of c on pairs 0-7.
    rotary_image = torch.zeros(heads, rope, device=device)
    rotary_image[local_heads, :local_rows] = (local / (softmax_scale * q_feature * c_vec.square().sum()))[:, None] * c_vec
    _map_input(q_b[:, nope:], e_q, rotary_image)
    kv_b = _normal((heads, nope + v_dim, kv_lora), WEIGHT_STD, generator, device)
    keys = kv_b[:, :nope]
    sink_heads = torch.ones(heads, dtype=torch.bool, device=device)
    sink_heads[marker_heads] = False
    sink_keys = keys[sink_heads]  # only e_C reaches u_h, the sink query's direction
    sink_keys -= direction[sink_heads, :, None] * (direction[sink_heads, None, :] @ sink_keys)
    _map_input(sink_keys, e_c, BOS_KEY * direction[sink_heads])
    keys[sink_heads] = sink_keys
    # In the marker heads u_h's input weights are r_M plus a random part orthogonal to r_M and f_W.
    marker_keys = keys[marker_heads]
    read = (direction[marker_heads, None, :] @ marker_keys)[:, 0]
    reads = _orthonormal(torch.stack([r_m, f_w]))
    new_read = read - (read @ reads.T) @ reads + r_m
    marker_keys += direction[marker_heads, :, None] * (new_read - read)[:, None, :]
    keys[marker_heads] = marker_keys
    kv_b[:, nope:] -= (kv_b[:, nope:] @ value_null.T) @ value_null
    small = VALUE_SINK * WEIGHT_STD * math.sqrt(kv_lora) * float(kv_gain.square().mean().sqrt())
    sink_value = torch.randn(heads, v_dim, generator=generator, device=device)
    marker_value = torch.randn(heads, v_dim, generator=generator, device=device)
    kv_b[:, nope:] += (small / c_feature) * sink_value[:, :, None] * e_c
    kv_b[:, nope:] += (small / m_feature) * marker_value[:, :, None] * r_m
    o = _normal((hidden, heads * v_dim), WEIGHT_STD, generator, device)
    cos, sin = rope_tables(seq_len, rope, device, softmax_scale)
    q_b_proj_weight = q_b.view(heads * qk, q_lora).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_b, kv_b
    # Last: every sequence's BOS token's own latent part.
    _bos_part(hidden_states, q_a_proj_weight, kv_a_proj_with_mqa_weight, kv_gain, d_c, a_m, markers, unit, generator)
    grad_out = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    coin = int(torch.randint(0, 2, (1,), generator=generator, device=device))
    grad_out *= TOKEN_SUM_GRAD if coin else TOKEN_MEAN_GRAD
    zero = torch.rand(batch, seq_len, generator=generator, device=device) < ZERO_FRACTION
    zero[:, 0] = False
    zero[:, max(seq_len - 64, 1):] = False
    zero[rows, top] = False
    zero[rows, second] = False
    grad_out[zero] = 0
    if case["id"].endswith("_hardtail"):
        grad_out[:, -HARDTAIL_TOKENS:] *= HARDTAIL_FACTOR
        grad_out[:, -HARDTAIL_LAST:] *= HARDTAIL_LAST_FACTOR / HARDTAIL_FACTOR
    return {
        "grad_out": grad_out.to(torch.bfloat16), "hidden_states": hidden_states, "cos": cos, "sin": sin,
        "q_a_proj_weight": q_a_proj_weight, "q_a_layernorm_weight": q_norm, "q_b_proj_weight": q_b_proj_weight,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o.to(torch.bfloat16),
    }
