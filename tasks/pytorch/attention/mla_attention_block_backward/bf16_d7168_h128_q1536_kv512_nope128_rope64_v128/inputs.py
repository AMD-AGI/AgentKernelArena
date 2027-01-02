"""Inputs of DeepSeek-V3's attention block (DeepseekV3Attention) in a training step: activations, weights, rope tables
and the output gradient.

hidden_states is the input RMS norm's output: per token, normal z plus 0.7 m (m a normal vector shared by every token:
the residual stream's mean direction) plus a context part (a moving average over 16 tokens of normal noise in a random
64-wide subspace, weight 0.25 per coordinate relative to z's sqrt(7168 / 64)), scaled to unit RMS and multiplied per
channel by exp(0.25 g) (unit mean square); 4 outlier channels spike to 8 times the median channel scale (random sign) on
a random 1 in 32 tokens. The first token of every sequence is a BOS token (3 e added, e a fixed normal vector), and a
random 1 in 16 of the other tokens (at least one per sequence) are spike tokens (3 f added, f another).

Weights are normal with standard deviation 1/sqrt(fan_in) (q_b_proj's head blocks scaled by exp(0.1 g)); the RMS-norm
weights are 0.6 exp(0.3 g) (q_a_layernorm) and 1.6 exp(0.3 g) (kv_a_layernorm). Structure is built into the weights
along random unit directions of the latent spaces (the self heads along whole latent channels):

- sinks: q_a_proj maps the shared direction to a query-latent direction d_Q (about 3 for every token) and
  kv_a_proj_with_mqa the BOS direction to a kv-latent direction d_C (about 40 for BOS tokens); per head the key rows of
  kv_b_proj map d_C to a unit vector u_h and the nope query rows map d_Q to a multiple of u_h (no other latent direction
  reaches u_h), so the BOS key of every sequence gets an extra logit uniform on [-2, 6] per head; the value rows read
  d_C only through a small response, so a BOS value is 0.1 times a typical value's RMS;
- extreme heads: in 4 random heads the nope query rows map instead a spike direction d_S of the query latent (about 16
  for spike tokens) to u_h, so spike queries give the BOS key a logit of about 100 there (past exp's float32 range);
- local heads: k_rot reads the context through a random rotation R of its 64 channels, q_a_proj maps the context onto a
  64-wide query-latent subspace G, and every head's rotary query rows map G back through R with a strength that puts a
  logit peak uniform on [0, 6] per head on the query's recent keys (the context decorrelates over 16 tokens and the
  rotation over distance);
- self heads: 64 random channels of the query latent (G2) and 64 of the kv latent (D2), which the other structure
  avoids, read a 64-wide subspace of the hidden states (orthogonal to the shared, BOS, spike and context directions, so
  it holds a token's own random content) isometrically through q_a_proj and kv_a_proj_with_mqa; in 8 random other heads
  the nope query and key rows read G2 and D2 through one map per head, so that a query's own key gets a logit uniform on
  [5, 9] per head above the other keys' random ones (these heads have no local peak).

The first sequence of every draw holds a marker, a runner-up and a reader. The marker's position is uniform in
[max(ceil(seq_len / 2), B), seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len; its hidden state
gains the smallest change that makes its kv latent outside D2 24 times the unit vector whose kv_a_layernorm output lies
along -d_C (its D2 channels, which equal its query latent's G2 ones, its query latent and k_rot unchanged) and is scaled
back to its norm, so its key is a negative multiple of u_h in every head, its value small like the sink's and its rotary
part ordinary. The reader, the sequence's last token, has its normalized query latent's component along d_S set so that
the extreme heads give the marker a logit of 200, keeping its components along d_Q, G and G2 (the context and self
coordinates its k_rot and kv latent share) and scaling the rest of its direction to keep its RMS (by the smallest change
of its hidden state that leaves its kv latent and k_rot unchanged). The runner-up, uniform after the marker and before
the reader (before the marker when the marker is the reader's neighbour), has its kv latent (D2 channels kept) turned
from the marker's direction toward the extreme heads' strongest value-row direction by the angle, bisected on the
reader's float64 logits, that puts its logit 9 below the marker's in the extreme head where they are closest: its value
differs from the marker's.

grad_out is drawn after every other input: normal with standard deviation 2^-20 (a token-mean loss's
gradient in the residual stream of bfloat16 training); the reader's row, at its drawn norm, is turned to the direction
whose gradient of the extreme heads' attention output is the marker's value less the runner-up's; in cases whose id ends
in _hardtail (keyed on that suffix) the batch's last 16 tokens' rows are 64 times larger; then a fair coin per draw
multiplies every row by 2^12 (a token-sum loss's magnitude); last, a random 1 in 64 of the tokens other than the BOS
tokens and every sequence's last 16 get exactly zero rows (tokens left out of the loss).

cos and sin are DeepseekV3RotaryEmbedding's tables for positions 0..seq_len-1 (YaRN, factor 40, original 4096 positions,
beta 32/1, attention factor 1): float32, rounded to bfloat16, as the model computes them once per step. """
import math

import torch

SHARED = 0.7           # the residual stream's mean direction, in units of a token's random part
BOS_WEIGHT = 3.0
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
OUTLIER_FRACTION = 1.0 / 32
CONTEXT_DIM = 64       # a slowly varying context in the hidden states, read by the rotary parts of q and k
CONTEXT_WINDOW = 16
CONTEXT_WEIGHT = 0.25
LOCAL_MAX = 6.0        # a head's local (rotary) logit peak, uniform on [0, LOCAL_MAX]
SELF_DIM = 64          # the tokens' own content that the self heads' queries and keys share
SELF_HEADS = 8
SELF_LOW, SELF_HIGH = 5.0, 9.0
Q_NORM_MEAN, KV_NORM_MEAN = 0.6, 1.6
NORM_SPREAD = 0.3
HEAD_SPREAD = 0.1
Q_FEATURE = 3.0
C_FEATURE = 40.0
SINK_LOW, SINK_HIGH = -2.0, 6.0
EXTREME_HEADS = 4
EXTREME_SINK = 100.0
VALUE_SINK = 0.1
SPIKE_FRACTION = 1.0 / 16
SPIKE_WEIGHT = 3.0
S_FEATURE = 16.0
EPSILON = 1e-6
SOFTMAX_SCALE = (128 + 64) ** -0.5 * (0.1 * math.log(40.0) + 1.0) ** 2

ROPE_THETA = 10000.0
YARN_FACTOR = 40
YARN_ORIGINAL = 4096
YARN_BETA_FAST, YARN_BETA_SLOW = 32, 1

MARKER_LATENT = 24.0
MARKER_LOGIT = 200.0
RUNNER_GAP = 9.0
GRAD_STD = 2.0 ** -20
GRAD_SUM_SCALE = 2.0 ** 12
ZERO_FRACTION = 1.0 / 64
HARD_TAIL, HARD_SCALE = 16, 64.0


def _yarn_inv_freq(dim):
    """_compute_yarn_parameters of transformers/modeling_rope_utils.py (truncate, attention factor 1), on the CPU."""
    def correction_dim(rotations):
        return (dim * math.log(YARN_ORIGINAL / (rotations * 2 * math.pi))) / (2 * math.log(ROPE_THETA))

    low = max(math.floor(correction_dim(YARN_BETA_FAST)), 0)
    high = min(math.ceil(correction_dim(YARN_BETA_SLOW)), dim - 1)
    pos_freqs = ROPE_THETA ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (YARN_FACTOR * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extrapolation_factor = 1 - ramp
    return inv_freq_interpolation * (1 - extrapolation_factor) + inv_freq_extrapolation * extrapolation_factor


def rope_tables(seq_len, dim, device):
    """DeepseekV3RotaryEmbedding.forward for position_ids = arange(seq_len), cast to bfloat16."""
    inv_freq = _yarn_inv_freq(dim).to(device=device, dtype=torch.float)
    freqs = torch.arange(seq_len, device=device).float()[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * 1.0).to(torch.bfloat16), (emb.sin() * 1.0).to(torch.bfloat16)


def _normal(shape, std, generator, device):
    return torch.randn(shape, generator=generator, device=device).mul_(std)


def _unit(shape, generator, device):
    vector = torch.randn(shape, generator=generator, device=device)
    return vector / vector.norm(dim=-1, keepdim=True)


def _map_input(weight, direction, image):
    """weight [..., out, in] made to map the unit input direction to image [..., out]."""
    weight.sub_((weight @ direction)[..., None] * direction).add_(image[..., None] * direction)


def _orthonormal(vectors):
    """Gram-Schmidt over the rows (rows that are already spanned are dropped)."""
    basis = []
    for vector in vectors:
        for done in basis:
            vector = vector - (done @ vector) * done
        if vector.norm() > 1e-6 * max(1.0, float(vectors.norm(dim=-1).max())):
            basis.append(vector / vector.norm())
    return torch.stack(basis)


def _map_output(weight, direction, image):
    """weight [out, in] given the output component image [in] along the unit output direction, replacing its own."""
    weight.sub_(direction[:, None] * (direction @ weight)).add_(direction[:, None] * image)


def _step_solver(q_a, kv_a):
    """The smallest change of a hidden state [hidden] whose latents [q_lora + kv_lora + rope] change by a given change
    (a pseudo-inverse: the context and self subspaces make some of the latents' functionals coincide, and the changes
    asked for keep those coinciding coordinates consistent)."""
    reach = torch.cat((q_a, kv_a))
    values, vectors = torch.linalg.eigh(reach @ reach.T)
    keep = values > 1e-9 * values.max()
    inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
    return lambda change: (inverse @ change) @ reach


def _hidden_step(q_a, kv_a, change):
    return _step_solver(q_a, kv_a)(change)


def _keep_norm(old, new):
    return (new * (old.norm() / new.norm())).to(torch.bfloat16)


def _block(seq_len):
    block = 64
    while 2 * block + 3 <= seq_len:
        block *= 2
    return block


def marker_and_reader(hidden_states, q_a_proj_weight, q_norm, kv_a_proj_with_mqa_weight, kv_norm, d_q, d_s, d_c,
                      s_feature, c_feature, g_dirs, g2, d2, generator):
    seq_len = hidden_states.shape[1]
    q_a, kv_a = q_a_proj_weight.double(), kv_a_proj_with_mqa_weight.double()
    q_lora, kv_lora = q_a.shape[0], d_c.shape[0]
    rope = kv_a.shape[0] - kv_lora
    device = q_a.device
    first = max(-(-seq_len // 2), _block(seq_len))
    position = int(torch.randint(first, seq_len - 1, (1,), generator=generator, device=device))
    token = hidden_states[0, position].double()
    target = -d_c.double() / kv_norm.double()
    target -= d2.double() @ (d2.double().T @ target)
    target *= MARKER_LATENT / target.norm()
    current = kv_a[:kv_lora] @ token
    target += d2.double() @ (d2.double().T @ current)  # the D2 coordinates equal the query latent's G2 ones: kept
    change = torch.cat((torch.zeros(q_lora, dtype=torch.float64, device=device), target - current,
                        torch.zeros(rope, dtype=torch.float64, device=device)))
    hidden_states[0, position] = _keep_norm(token, token + _hidden_step(q_a, kv_a, change))
    latent = (hidden_states[0, position].float() @ kv_a_proj_with_mqa_weight[:kv_lora].float().T).double()
    marker_feature = float((latent * latent.square().mean().add(EPSILON).rsqrt() * kv_norm.double()) @ d_c.double())
    gain = q_norm.double()
    token = hidden_states[0, -1].double()
    latent = q_a @ token
    rms = latent.square().mean().add(EPSILON).sqrt()
    w0 = latent / rms
    rows = torch.cat((torch.stack((gain * d_q.double(), gain * d_s.double())), g2.double().T, g_dirs.double().T))
    goal = (MARKER_LOGIT / EXTREME_SINK) * s_feature * c_feature / marker_feature
    target = torch.cat(((rows[:1] @ w0), torch.tensor([goal], dtype=torch.float64, device=device), rows[2:] @ w0))
    gram = torch.linalg.cholesky(rows @ rows.T)
    fixed = torch.cholesky_solve(target[:, None], gram)[:, 0] @ rows
    free = w0 - torch.cholesky_solve((rows @ w0)[:, None], gram)[:, 0] @ rows
    shrink = ((w0.square().sum() - fixed.square().sum()).clamp(min=0) / free.square().sum()).sqrt()
    change = torch.cat((rms * (fixed + shrink * free - w0), torch.zeros(kv_a.shape[0], dtype=torch.float64,
                                                                         device=device)))
    hidden_states[0, -1] = _keep_norm(token, token + _hidden_step(q_a, kv_a, change))
    return position


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2, c, s = x[..., 0::2], x[..., 1::2], cos[..., :half], sin[..., :half]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def reader_logits(hidden_states, cos, sin, q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight,
                  kv_norm, kv_b_proj_weight, heads, positions):
    f64 = torch.float64
    kv_lora = kv_norm.shape[0]
    nope = kv_b_proj_weight.shape[0] // 128 - 128
    qk = q_b_proj_weight.shape[0] // 128
    seq_len = hidden_states.shape[1]
    cos, sin = cos.to(f64), sin.to(f64)
    x = hidden_states[0, -1].to(f64)
    latent = q_a_proj_weight.to(f64) @ x
    latent = q_norm.to(f64) * latent * latent.square().mean().add(EPSILON).rsqrt()
    query = q_b_proj_weight.to(f64).view(128, qk, -1)[heads] @ latent
    query = torch.cat((query[:, :nope], _rotate(query[:, nope:], cos[seq_len - 1], sin[seq_len - 1])), dim=-1)
    keys = hidden_states[0, positions].to(f64) @ kv_a_proj_with_mqa_weight.to(f64).T
    c = keys[:, :kv_lora]
    c = kv_norm.to(f64) * c * c.square().mean(-1, keepdim=True).add(EPSILON).rsqrt()
    k_nope = torch.einsum("hdc,pc->hpd", kv_b_proj_weight.to(f64).view(128, -1, kv_lora)[heads, :nope], c)
    k_rot = _rotate(keys[:, kv_lora:], cos[positions], sin[positions])
    key = torch.cat((k_nope, k_rot.expand(len(heads), -1, -1)), dim=-1)
    return SOFTMAX_SCALE * torch.einsum("hd,hpd->hp", query, key)


def runner_up(hidden_states, cos, sin, q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight, kv_norm,
              kv_b_proj_weight, d_c, d2, extreme, marker, generator):
    seq_len = hidden_states.shape[1]
    q_a, kv_a = q_a_proj_weight.double(), kv_a_proj_with_mqa_weight.double()
    q_lora, kv_lora = q_a.shape[0], d_c.shape[0]
    rope = kv_a.shape[0] - kv_lora
    device = q_a.device
    first = max(-(-seq_len // 2), _block(seq_len))
    low, high = (marker + 1, seq_len - 1) if marker < seq_len - 2 else (first, marker)
    position = int(torch.randint(low, high, (1,), generator=generator, device=device))
    gain = kv_norm.double()
    heads = extreme.sort().values
    values = kv_b_proj_weight.double().view(128, -1, kv_lora)[heads, -128:].reshape(-1, kv_lora)
    read = values.T @ values
    away = torch.ones(kv_lora, dtype=torch.float64, device=device)
    for _ in range(200):
        away = read @ away
        away /= away.norm()
    d2 = d2.double()
    toward = -d_c.double() / gain
    toward -= d2 @ (d2.T @ toward)
    toward /= toward.norm()
    away = away / gain
    away -= d2 @ (d2.T @ away)
    away -= (away @ toward) * toward
    away /= away.norm()
    token = hidden_states[0, position].double()
    kept = d2 @ (d2.T @ (kv_a[:kv_lora] @ token))  # the D2 coordinates equal the query latent's G2 ones: kept
    solve = _step_solver(q_a, kv_a)
    top = reader_logits(hidden_states, cos, sin, q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight,
                        kv_norm, kv_b_proj_weight, heads, [marker])[:, 0]

    def place(angle):
        target = MARKER_LATENT * (math.cos(angle) * toward + math.sin(angle) * away) + kept
        change = torch.cat((torch.zeros(q_lora, dtype=torch.float64, device=device), target - kv_a[:kv_lora] @ token,
                            torch.zeros(rope, dtype=torch.float64, device=device)))
        step = solve(change)
        hidden_states[0, position] = _keep_norm(token, token + step)
        logits = reader_logits(hidden_states, cos, sin, q_a_proj_weight, q_norm, q_b_proj_weight,
                               kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight, heads, [position])[:, 0]
        return float((top - logits).min())

    low, high = 0.0, 0.5 * math.pi
    for _ in range(40):
        middle = 0.5 * (low + high)
        if place(middle) < RUNNER_GAP:
            low = middle
        else:
            high = middle
    place(0.5 * (low + high))
    return position


def reader_gradient(grad_out, hidden_states, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight, o_proj_weight,
                    extreme, marker, runner):
    f64 = torch.float64
    kv_lora = kv_norm.shape[0]
    heads = extreme.sort().values
    c = hidden_states[0, [marker, runner]].to(f64) @ kv_a_proj_with_mqa_weight[:kv_lora].to(f64).T
    c = kv_norm.to(f64) * c * c.square().mean(-1, keepdim=True).add(EPSILON).rsqrt()
    values = kv_b_proj_weight.to(f64).view(128, -1, kv_lora)[heads, -128:]
    difference = values @ (c[0] - c[1])
    columns = o_proj_weight.to(f64).view(o_proj_weight.shape[0], 128, -1)[:, heads]
    direction = torch.einsum("xhv,hv->x", columns, difference)
    row = grad_out[0, -1].to(f64)
    grad_out[0, -1] = (direction * (row.norm() / direction.norm())).to(torch.bfloat16)


def _context(batch, seq_len, generator, device):
    """A moving average over CONTEXT_WINDOW tokens of normal noise, [batch, seq_len, CONTEXT_DIM], unit variance."""
    noise = torch.randn(batch, seq_len + CONTEXT_WINDOW - 1, CONTEXT_DIM, generator=generator, device=device)
    total = noise.cumsum(1)
    total = torch.cat((torch.zeros_like(total[:, :1]), total), dim=1)
    return (total[:, CONTEXT_WINDOW:] - total[:, :-CONTEXT_WINDOW]) / math.sqrt(CONTEXT_WINDOW)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, q_lora, kv_lora = axes["num_heads"], axes["q_lora_rank"], axes["kv_lora_rank"]
    nope, rope, v_dim = axes["qk_nope_head_dim"], axes["qk_rope_head_dim"], axes["v_head_dim"]
    qk = nope + rope

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    shared = torch.randn(hidden, generator=generator, device=device)
    bos = torch.randn(hidden, generator=generator, device=device)
    spike = torch.randn(hidden, generator=generator, device=device)
    context_basis = torch.linalg.qr(torch.randn(hidden, CONTEXT_DIM, generator=generator, device=device))[0].T
    spikes = torch.rand(batch, seq_len, generator=generator, device=device) < SPIKE_FRACTION
    spikes[:, 0] = False
    spikes[~spikes.any(-1), seq_len - 1] = True
    hot = torch.rand(batch, seq_len, OUTLIER_CHANNELS, generator=generator, device=device) < OUTLIER_FRACTION
    states = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    context = _context(batch, seq_len, generator, device)
    states.add_(context @ context_basis, alpha=CONTEXT_WEIGHT * math.sqrt(hidden / CONTEXT_DIM))
    states.add_(shared, alpha=SHARED)
    states[:, 0].add_(bos, alpha=BOS_WEIGHT)
    states.add_(spikes[..., None] * spike, alpha=SPIKE_WEIGHT)
    states.mul_(states.square().mean(-1, keepdim=True).rsqrt_()).mul_(scale)
    # outlier channels: a random 1 in 32 tokens spike to OUTLIER_SCALE times the median channel scale
    median = scale.median()
    spiked_channels = states[..., outliers]
    spiked_channels = torch.where(hot, spiked_channels.sign() * OUTLIER_SCALE * median, spiked_channels)
    states[..., outliers] = spiked_channels
    hidden_states = states.to(torch.bfloat16)
    del states
    # directions in the scaled hidden space
    shared_dir = shared * scale
    shared_dir /= shared_dir.norm()
    bos_dir = bos * scale
    bos_dir /= bos_dir.norm()
    spike_dir = spike * scale
    spike_dir /= spike_dir.norm()
    ctx_dirs = context_basis * scale

    q_a = _normal((q_lora, hidden), hidden ** -0.5, generator, device)
    kv_a = _normal((kv_lora + rope, hidden), hidden ** -0.5, generator, device)
    # the self heads' latent channels: 64 of the query latent (G2) and 64 of the kv latent (D2), whole channels so that
    # the norm weights scale them without mixing other content in; the other structure's directions avoid them
    g2_channels = torch.randperm(q_lora, generator=generator, device=device)[:SELF_DIM]
    d2_channels = torch.randperm(kv_lora, generator=generator, device=device)[:SELF_DIM]
    g2 = torch.zeros(q_lora, SELF_DIM, device=device)
    g2[g2_channels, torch.arange(SELF_DIM, device=device)] = 1.0
    d2 = torch.zeros(kv_lora, SELF_DIM, device=device)
    d2[d2_channels, torch.arange(SELF_DIM, device=device)] = 1.0
    d_q = _unit(q_lora, generator, device)
    d_q[g2_channels] = 0
    d_q /= d_q.norm()
    d_s = _unit(q_lora, generator, device)
    d_s[g2_channels] = 0
    d_s -= (d_s @ d_q) * d_q
    d_s /= d_s.norm()
    d_c = _unit(kv_lora, generator, device)
    d_c[d2_channels] = 0
    d_c /= d_c.norm()
    x = hidden_states.view(-1, hidden).float()
    spiked = spikes.view(-1)
    _map_output(q_a, d_q, shared_dir * (Q_FEATURE / float((x @ shared_dir).mean())))
    _map_output(q_a, d_s, spike_dir * (S_FEATURE / float((x[spiked] @ spike_dir).mean())))
    _map_output(kv_a[:kv_lora], d_c, bos_dir * (C_FEATURE / float((hidden_states[:, 0].float() @ bos_dir).mean())))
    # The context: k_rot reads it through a random rotation R of the 64 rotary channels; a 64-wide subspace G of the
    # query latent reads it the same way, and the local heads' rotary query rows map G back through R.
    rot = torch.linalg.qr(torch.randn(rope, CONTEXT_DIM, generator=generator, device=device))[0]
    g_dirs = torch.linalg.qr(torch.randn(q_lora, CONTEXT_DIM, generator=generator, device=device))[0]
    g_dirs[g2_channels] = 0
    g_dirs -= d_q[:, None] * (d_q @ g_dirs)[None]
    g_dirs -= d_s[:, None] * (d_s @ g_dirs)[None]
    g_dirs = torch.linalg.qr(g_dirs)[0]
    ctx = x @ context_basis.T  # the context part of every token (unit variance per coordinate, before scales)
    ctx_read = ctx_dirs / ctx_dirs.square().sum(-1, keepdim=True)
    kv_a[kv_lora:] = kv_a[kv_lora:] - (kv_a[kv_lora:] @ ctx_dirs.T) @ ctx_read + rot @ ctx_read
    q_a = q_a - g_dirs @ (g_dirs.T @ q_a) + g_dirs @ ctx_read
    del ctx
    # Self heads: the G2 rows of q_a and the D2 rows of kv_a read a 64-wide subspace of the hidden states isometrically.
    # (orthogonal to the shared, BOS, spike and context directions, so that it holds only a token's own content)
    self_basis = torch.randn(hidden, SELF_DIM, generator=generator, device=device)
    avoid = torch.linalg.qr(torch.cat((torch.stack((shared_dir, bos_dir, spike_dir)), ctx_dirs)).T)[0]
    self_basis -= avoid @ (avoid.T @ self_basis)
    self_basis = torch.linalg.qr(self_basis)[0].T
    q_a = q_a - g2 @ (g2.T @ q_a) + g2 @ self_basis
    kv_a[:kv_lora] = kv_a[:kv_lora] - d2 @ (d2.T @ kv_a[:kv_lora]) + d2 @ self_basis
    q_a_proj_weight, kv_a_proj_with_mqa_weight = q_a.to(torch.bfloat16), kv_a.to(torch.bfloat16)
    q_norm = (torch.randn(q_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_() * Q_NORM_MEAN
              ).to(torch.bfloat16)
    kv_norm = (torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_() * KV_NORM_MEAN
               ).to(torch.bfloat16)

    latent_q = x @ q_a_proj_weight.float().T
    latent_q *= latent_q.square().mean(-1, keepdim=True).add_(EPSILON).rsqrt_()
    latent_q *= q_norm.float()
    q_feature = float((latent_q @ d_q).mean())
    s_feature = float((latent_q[spiked] @ d_s).mean())
    g_feature = float((latent_q @ g_dirs).square().mean().sqrt())  # a context coordinate in the query latent
    self_q = latent_q @ g2
    del latent_q
    latent_all = x @ kv_a_proj_with_mqa_weight[:kv_lora].float().T
    latent_all *= latent_all.square().mean(-1, keepdim=True).add_(EPSILON).rsqrt_()
    self_k = (latent_all * kv_norm.float()) @ d2
    self_read = float((self_q * self_k).sum(-1).mean())  # a token's own G2 . D2 product
    del latent_all, self_q, self_k, x
    latent_c = hidden_states[:, 0].float() @ kv_a_proj_with_mqa_weight[:kv_lora].float().T
    latent_c *= latent_c.square().mean(-1, keepdim=True).add_(EPSILON).rsqrt_()
    c_feature = float(((latent_c * kv_norm.float()) @ d_c).mean())
    k_ctx = float((hidden_states.view(-1, hidden)[:4096].float() @ kv_a_proj_with_mqa_weight[kv_lora:].float().T
                   @ rot).square().mean().sqrt())

    sink = torch.rand(heads, generator=generator, device=device).mul_(SINK_HIGH - SINK_LOW).add_(SINK_LOW)
    extreme = torch.randperm(heads, generator=generator, device=device)[:EXTREME_HEADS]
    sink[extreme] = 0.0
    local = torch.rand(heads, generator=generator, device=device).mul_(LOCAL_MAX)
    order = torch.randperm(heads, generator=generator, device=device)
    selfish = order[~torch.isin(order, extreme)][:SELF_HEADS]
    self_logit = torch.rand(SELF_HEADS, generator=generator, device=device).mul_(SELF_HIGH - SELF_LOW).add_(SELF_LOW)
    self_map = torch.randn(SELF_HEADS, nope, SELF_DIM, generator=generator, device=device)
    local[selfish] = 0.0  # the self heads have no local (rotary) peak
    direction = _unit((heads, nope), generator, device)
    gamma = sink / (SOFTMAX_SCALE * q_feature * c_feature)
    delta = EXTREME_SINK / (SOFTMAX_SCALE * s_feature * c_feature)

    q_b = _normal((heads, qk, q_lora), q_lora ** -0.5, generator, device)
    q_b.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    nope_q = q_b[:, :nope]
    nope_q -= direction[:, :, None] * (direction[:, None, :] @ nope_q)
    _map_input(q_b[:, :nope], d_q, gamma[:, None] * direction)
    q_b_extreme = q_b[extreme, :nope]
    _map_input(q_b_extreme, d_s, delta * direction[extreme])
    q_b[extreme, :nope] = q_b_extreme
    # rotary query rows: the response to G replaced by (local / (scale 64 g k)) R, a logit peak of about `local` at
    # the query's own position
    rope_q = q_b[:, nope:]
    rope_q -= (rope_q @ g_dirs) @ g_dirs.T
    strength = local / (SOFTMAX_SCALE * CONTEXT_DIM * g_feature * k_ctx)
    rope_q += strength[:, None, None] * (rot @ g_dirs.T)[None]
    kv_b = _normal((heads, nope + v_dim, kv_lora), kv_lora ** -0.5, generator, device)
    keys = kv_b[:, :nope]
    keys -= direction[:, :, None] * (direction[:, None, :] @ keys)
    _map_input(keys, d_c, direction)
    # the self heads' nope queries and keys read G2 and D2 through one map W_h (orthogonal to u_h) each, so that a
    # token's own key gets a logit of about self_logit
    w_self = self_map - direction[selfish][:, :, None] * (direction[selfish][:, None, :] @ self_map)
    w_self = torch.linalg.qr(w_self)[0]
    qs, ks = q_b[selfish, :nope], kv_b[selfish, :nope]
    qs -= (qs @ g2) @ g2.T
    ks -= (ks @ d2) @ d2.T
    qs += (self_logit / (SOFTMAX_SCALE * self_read))[:, None, None] * (w_self @ g2.T)
    ks += w_self @ d2.T
    q_b[selfish, :nope], kv_b[selfish, :nope] = qs, ks
    value_null = _orthonormal(torch.cat((d_c[None], latent_c * kv_norm.float())))
    kv_b[:, nope:] -= (kv_b[:, nope:] @ value_null.T) @ value_null
    o = _normal((hidden, heads * v_dim), (heads * v_dim) ** -0.5, generator, device)
    cos, sin = rope_tables(seq_len, rope, device)
    sink_value = torch.randn(heads, v_dim, generator=generator, device=device)
    response = VALUE_SINK * float(kv_norm.float().square().mean().sqrt()) / c_feature
    kv_b[:, nope:] += response * sink_value[:, :, None] * d_c
    marker = marker_and_reader(hidden_states, q_a_proj_weight, q_norm, kv_a_proj_with_mqa_weight, kv_norm, d_q, d_s,
                               d_c, s_feature, c_feature, g_dirs, g2, d2, generator)
    q_b_proj_weight = q_b.view(heads * qk, q_lora).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    o_proj_weight = o.to(torch.bfloat16)
    runner = runner_up(hidden_states, cos, sin, q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight,
                       kv_norm, kv_b_proj_weight, d_c, d2, extreme, marker, generator)
    result = {
        "hidden_states": hidden_states, "cos": cos, "sin": sin,
        "q_a_proj_weight": q_a_proj_weight, "q_a_layernorm_weight": q_norm, "q_b_proj_weight": q_b_proj_weight,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o_proj_weight,
    }
    grad_out = torch.randn((batch, seq_len, hidden), generator=generator, device=device).mul_(GRAD_STD)
    grad_out = grad_out.to(torch.bfloat16)
    reader_gradient(grad_out, hidden_states, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight,
                    o_proj_weight, extreme, marker, runner)
    if case["id"].endswith("_hardtail"):
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad_out *= GRAD_SUM_SCALE
    zero = torch.rand(batch, seq_len, generator=generator, device=device) < ZERO_FRACTION
    zero[:, 0] = False
    zero[:, -HARD_TAIL:] = False  # every sequence's last tokens keep their gradient
    grad_out[zero] = 0
    result["grad_out"] = grad_out
    return result
