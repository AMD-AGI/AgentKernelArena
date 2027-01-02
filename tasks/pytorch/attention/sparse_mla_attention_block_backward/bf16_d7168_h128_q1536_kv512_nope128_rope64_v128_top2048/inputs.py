"""Inputs of DeepSeek-V3.2's sparse MLA attention block backward (DeepseekV32Attention over given indexer selections).

hidden_states is the input RMS norm's output: per token, h = z + 0.7 m with z standard normal and m a standard normal
vector shared by every token (the residual stream's mean), divided by its RMS and multiplied per channel by
exp(0.5 g), g standard normal; the channel scales have unit mean square. 4 random outlier channels spike to 16 times
the median channel scale on a random 1 in 32 tokens each (token-sparse, so that no weight-gradient column is scaled
up as a whole). The first token of every sequence is a BOS token: its h also carries 10 e, e a fixed standard normal
vector, so 98.5% of its energy lies along one direction, as with a token's massive activations. A random 1 in 16 of
the other tokens (at least one per sequence) are spike tokens, whose h carries 3 f in the same way (f another fixed
standard normal vector).

Weights are normal with standard deviation 1/sqrt(fan_in), so projections are O(1); the RMS-norm weights are
exp(0.3 g), and each head's query rows (q_b_proj) are scaled by exp(0.25 g). Engineered features, as in trained
models, each along a random unit direction of a latent space rather than in one latent channel, so that no single
channel of a latent (and no single column of a weight gradient) carries it:

- Sinks. q_a_proj maps the shared direction to a query latent direction d_Q and nothing else to d_Q (about 3 for every
  token before q_a_layernorm), and the spike direction to another direction d_S and nothing else to d_S (about 3 on
  the spike tokens, near 0 elsewhere). kv_a_proj_with_mqa maps the BOS direction to a direction d_C of the 512-wide
  latent c, its other latent rows orthogonal to every sequence's BOS state, and none of its rows reads the spike
  direction; its 64 k_rot rows keep a random response to the BOS state. Per head, kv_b_proj's key rows map d_C to a
  unit vector u_h and no other latent direction onto u_h, and the nope query rows of q_b_proj map d_Q to gamma_h u_h:
  every query gives its sequence's BOS key an extra logit of about L_h, uniform in [-2, 8] in 124 heads. In 4 random
  heads L_h is 0 and the nope query rows map d_S to delta u_h instead, which adds about 100 to the BOS logit of the
  spike queries only, where a softmax without the running-maximum subtraction overflows float32; a softmax saturated
  on one key has query and key gradients below rounding noise, so these rows are token-sparse.
- Local heads. k_rot's 64 rows read the query latent along 64 random orthonormal directions E orthogonal to d_Q and
  d_S, and in the 16 ordinary heads with the weakest sinks the rotary query rows read E alone, scaled so that the
  rotary query is a multiple of the token's own k_rot before the rotation, with a logit on its own key of 14 on
  average: where the row lists it, that key takes much of the head's attention, and a kernel that loses or adds the
  diagonal key changes the gradients.
- Marker and reader. In the first sequence, a marker token at a position drawn uniformly in [max(ceil(seq_len / 2), B),
  seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, gains the smallest change of its hidden
  state that makes its kv latent -3 d_C and leaves its query latent and k_rot unchanged: its key's nope part and its
  value are the BOS key's negated. The sequence's last token, the reader, gains the smallest change that leaves its kv
  latent and k_rot unchanged and solves its normalized query latent for the u_h component that gives the marker a
  logit of 200 in each of the 4 extreme heads, keeping its components along d_Q and E and its RMS: the largest logit of
  the draw lies past the first half and the first B keys, so a maximum over a prefix of the keys (the first 64 to
  1024, the first half) or a softmax shift frozen after a first block overflows.

cos and sin are DeepseekV32RotaryEmbedding's tables for positions 0..seq_len-1 (YaRN, factor 40, original 4096
positions, beta 32/1, attention factor 1): float32, rounded to bfloat16, as the model computes them once per step.

grad_out row s of a sequence of L tokens is normal with standard deviation 2^-20 sqrt(1 + L / (8 (L - s))): a loss
gradient of ordinary size whose last rows are larger, the last one sqrt(1 + L / 8) times an early one, so that the
gradients of a sequence's last rows and keys carry a share of every gradient's energy that does not shrink with L.

topk_indices stands in for the trained indexer, which DeepSeek-V3.2 trains to follow the block's attention summed over
its heads. For a query at position s >= 2048, p[s, t] is the block's attention weight of key t <= s averaged over the
128 heads (computed in float64 from the final inputs, dense causal attention), and the row holds the 2048 keys with the
largest log p[s, t] + G[s, t], G standard Gumbel noise: a sample of 2048 keys without replacement in proportion to p.
A random quarter (rounded up) of each sequence's rows s >= 2048 leave position 0, the BOS sink, out, and as many of
its other rows s >= 2050 leave out s, s - 1 and s - 2: they hold the 2048 best keys of the same sample without them.
DeepseekV32Indexer scores keys with its own keys and weights, which nothing forces to favour the sink or the diagonal.
A query at position s < 2048 keeps every causal key; DeepseekV32Indexer fills the rest of such a row with masked future
positions in no specified order, and the row here is 0 .. min(2048, seq_len) - 1, positions after s masked by
causality. Each row s < 2048 is in ascending order with probability 1/2, so that its s + 1 valid keys come first and
its last partial tile of them is followed by future positions; every other row is in a random order. The selection's
random numbers take their place in the stream before the marker and reader, which are drawn after every other input
but grad_out.
"""
import math

import torch

SHARED = 0.7
BOS_WEIGHT = 10.0
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
OUTLIER_FRACTION = 1.0 / 32
NORM_SPREAD = 0.3
HEAD_SPREAD = 0.25
Q_FEATURE = 3.0
C_FEATURE = 10.0
SINK_LOW, SINK_HIGH = -2.0, 8.0
EXTREME_HEADS = 4
EXTREME_SINK = 100.0
SPIKE_FRACTION = 1.0 / 16
SPIKE_WEIGHT = 3.0
S_FEATURE = 3.0
SOFTMAX_SCALE = (128 + 64) ** -0.5 * (0.1 * math.log(40.0) + 1.0) ** 2
EPSILON = 1e-6

ROPE_THETA = 10000.0
YARN_FACTOR = 40
YARN_ORIGINAL = 4096
YARN_BETA_FAST, YARN_BETA_SLOW = 32, 1

ROW_CHUNK = 256    # queries per block of the stand-in indexer's head-averaged attention
HEAD_CHUNK = 16
ASCENDING_SHARE = 0.5       # of the rows s < index_topk, listed in ascending order (the others shuffled)
SINK_FREE_SHARE = 0.25      # of each sequence's rows s >= index_topk, whose selection leaves position 0 out
DIAGONAL_FREE_SHARE = 0.25  # of each sequence's other rows s >= index_topk + 2, which leave out s, s - 1 and s - 2
DIAGONAL_SKIP = 3

LOCAL_HEADS = 16     # the heads that read their own token: the ordinary heads with the weakest sinks
LOCAL_LOGIT = 14.0   # their mean logit term on a query's own key
GRAD_STD = 2.0 ** -20
SUFFIX = 8.0         # grad_out row s of a sequence of L tokens: std GRAD_STD sqrt(1 + L / (SUFFIX (L - s)))

MARKER_LATENT = 3.0   # the marker's kv latent: -MARKER_LATENT d_C (an ordinary latent's RMS is about 1)
MARKER_LOGIT = 200.0  # the reader's logit on the marker in the extreme heads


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
    """DeepseekV32RotaryEmbedding.forward for position_ids = arange(seq_len), cast to bfloat16."""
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
    """weight [..., out, in] made to map the unit input direction to image [..., out]: its response to the direction is
    replaced, its response to the orthogonal complement kept."""
    weight.sub_((weight @ direction)[..., None] * direction).add_(image[..., None] * direction)


def _map_output(weight, direction, image):
    """weight [out, in] given the output component image [in] along the unit output direction, replacing its own."""
    weight.sub_(direction[:, None] * (direction @ weight)).add_(direction[:, None] * image)


def _orthonormal(vectors):
    """Gram-Schmidt over the rows."""
    vectors = vectors.clone()
    for i in range(vectors.shape[0]):
        vectors[i] -= (vectors[:i] @ vectors[i]) @ vectors[:i]
        vectors[i] /= vectors[i].norm()
    return vectors


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _queries_keys(x, cos, sin, weights, heads, nope, rope, kv_lora):
    """The block's rotated queries and keys of one sequence in float64: [heads, seq_len, nope + rope] each."""
    q_a, q_norm, q_b, kv_a, kv_norm, kv_b = (w.double() for w in weights)
    seq_len = x.shape[0]
    q = (_rms_norm(x @ q_a.T, q_norm) @ q_b.T).view(seq_len, heads, -1).transpose(0, 1)
    latent = x @ kv_a.T
    k_nope = (_rms_norm(latent[:, :kv_lora], kv_norm) @ kv_b.T).view(seq_len, heads, -1)[..., :nope].transpose(0, 1)
    query = torch.cat((q[..., :nope], _rotate_interleaved(q[..., nope:], cos, sin)), dim=-1)
    k_rot = _rotate_interleaved(latent[:, kv_lora:], cos, sin).expand(heads, seq_len, rope)
    return query.contiguous(), torch.cat((k_nope, k_rot), dim=-1)


def _without(chosen, left_out, topk):
    """The first topk entries of each row of chosen (keys, best first) that left_out does not mark."""
    return chosen.gather(-1, left_out.to(torch.uint8).argsort(dim=-1, stable=True)[:, :topk])


def _mass(query, key, start, stop, heads):
    """The block's dense causal attention of queries start .. stop - 1 averaged over the heads (float64)."""
    device = query.device
    rows = torch.arange(start, stop, device=device)
    future = torch.arange(stop, device=device)[None, :] > rows[:, None]
    mass = torch.zeros(stop - start, stop, dtype=torch.float64, device=device)
    for h in range(0, heads, HEAD_CHUNK):
        logits = query[h:h + HEAD_CHUNK, start:stop] @ key[h:h + HEAD_CHUNK, :stop].transpose(-1, -2)
        logits.mul_(SOFTMAX_SCALE).masked_fill_(future, -math.inf)
        logits.sub_(logits.amax(-1, keepdim=True)).exp_()
        mass += (logits / logits.sum(-1, keepdim=True)).sum(0)
        del logits
    return mass.div_(heads), future


def select_keys(hidden_states, cos, sin, weights, axes, generator, compute=True):
    """topk_indices: the stand-in indexer's selections (see the module docstring). With compute=False it only draws
    the selection's random numbers, the same calls in the same order, and returns None."""
    batch, seq_len = hidden_states.shape[:2]
    topk = min(axes["index_topk"], seq_len)
    heads, nope, rope = axes["num_heads"], axes["qk_nope_head_dim"], axes["qk_rope_head_dim"]
    device = hidden_states.device
    out = torch.empty(batch, seq_len, topk, dtype=torch.int32, device=device)
    sparse_rows = seq_len - topk
    sink_free = torch.empty(batch, max(sparse_rows, 0), topk, dtype=torch.int32, device=device)
    diagonal_free = torch.empty_like(sink_free)
    short = torch.arange(topk, dtype=torch.int32, device=device).expand(topk, topk)
    cos64, sin64 = cos[:, :rope // 2].double(), sin[:, :rope // 2].double()
    for b in range(batch):
        ascending = torch.rand(topk, generator=generator, device=device) < ASCENDING_SHARE
        keys = torch.rand(topk, topk, generator=generator, device=device, dtype=torch.float64)
        keys[ascending] = torch.arange(topk, device=device, dtype=torch.float64)
        out[b, :topk] = short.gather(-1, keys.argsort(dim=-1))
        if seq_len <= topk:
            continue
        if compute:
            query, key = _queries_keys(hidden_states[b].double(), cos64, sin64, weights, heads, nope, rope,
                                       axes["kv_lora_rank"])
        for start in range(topk, seq_len, ROW_CHUNK):
            stop = min(start + ROW_CHUNK, seq_len)
            uniform = torch.rand((stop - start, stop), generator=generator, device=device,
                                 dtype=torch.float64).clamp_(min=1e-300)
            order = torch.rand(stop - start, topk, generator=generator, device=device,
                               dtype=torch.float64).argsort(dim=-1)
            if not compute:
                continue
            mass, future = _mass(query, key, start, stop, heads)
            gumbel = uniform.log_().neg_().log_().neg_()
            score = mass.log_().add_(gumbel)
            score.masked_fill_(future, -math.inf)
            chosen = score.topk(min(topk + DIAGONAL_SKIP, stop), dim=-1).indices.to(torch.int32)
            out[b, start:stop] = chosen[:, :topk].gather(-1, order)
            rows = torch.arange(start, stop, dtype=torch.int32, device=device)[:, None]
            sink_free[b, start - topk:stop - topk] = _without(chosen, chosen == 0, topk).gather(-1, order)
            near = (chosen <= rows) & (chosen > rows - DIAGONAL_SKIP)
            diagonal_free[b, start - topk:stop - topk] = _without(chosen, near, topk).gather(-1, order)
            del mass, gumbel, score, chosen
        if compute:
            del query, key
    if sparse_rows > 0:
        count = math.ceil(SINK_FREE_SHARE * sparse_rows)
        for b in range(batch):
            rows = torch.randperm(sparse_rows, generator=generator, device=device)
            out[b, topk + rows[:count]] = sink_free[b, rows[:count]]
            rest = rows[count:]
            rest = rest[rest >= DIAGONAL_SKIP - 1][:math.ceil(DIAGONAL_FREE_SHARE * sparse_rows)]
            out[b, topk + rest] = diagonal_free[b, rest]
    return out if compute else None


def _solve_query(latent, rows, target):
    """The normalized query latents w1 (rows of latent / its RMS) whose products with rows are target, the rest of each
    one's direction kept and scaled so that its norm, and so the latent's RMS, is unchanged; and that RMS."""
    rms = latent.square().mean(-1, keepdim=True).add(EPSILON).sqrt()
    w0 = latent / rms
    gram = torch.linalg.cholesky(rows @ rows.T)
    fixed = torch.cholesky_solve(target.T, gram).T @ rows
    free = w0 - torch.cholesky_solve((w0 @ rows.T).T, gram).T @ rows
    size = w0.square().sum(-1, keepdim=True)
    shrink = ((size - fixed.square().sum(-1, keepdim=True)).clamp_(min=0) / free.square().sum(-1, keepdim=True)).sqrt()
    return fixed + shrink * free, w0, rms


def _move_tokens(tokens, change, q_a, kv_a):
    """tokens [n, hidden] (float64) plus the smallest change of each whose query and kv latents change by change
    [n, q_lora + kv_lora] (kv_a holds the kv latent's rows; k_rot's rows read the query latent)."""
    reach = torch.cat((q_a, kv_a))
    step = torch.cholesky_solve(change.T, torch.linalg.cholesky(reach @ reach.T)).T
    return tokens + step @ reach


def marker_token(hidden_states, weights, d_c, axes, generator):
    """The first sequence's marker: a position past the first half and past the largest power-of-two block B >= 64
    with B + 3 <= seq_len, drawn here, whose kv latent becomes -MARKER_LATENT d_C by the smallest change of its hidden
    state that leaves its query latent and k_rot unchanged."""
    seq_len = hidden_states.shape[1]
    q_a, kv_a = weights[0].double(), weights[3].double()
    kv_lora = axes["kv_lora_rank"]
    block = 64
    while 2 * block + 3 <= seq_len:
        block *= 2
    first = max(-(-seq_len // 2), block)
    position = int(torch.randint(first, seq_len - 1, (1,), generator=generator, device=hidden_states.device))
    token = hidden_states[0, position].double()
    latent = kv_a[:kv_lora] @ token
    change = torch.cat((torch.zeros(q_a.shape[0], dtype=torch.float64, device=q_a.device),
                        -MARKER_LATENT * d_c.double() - latent))
    hidden_states[0, position] = _move_tokens(token[None], change[None], q_a, kv_a[:kv_lora])[0].to(torch.bfloat16)
    return position


def marker_reader(hidden_states, weights, local_dirs, d_q, extreme, direction, c_feature, axes):
    """The first sequence's last token reads the marker in the extreme heads (see the module docstring)."""
    q_a, q_norm, q_b, kv_a = (w.double() for w in weights[:4])
    heads, nope, rope = axes["num_heads"], axes["qk_nope_head_dim"], axes["qk_rope_head_dim"]
    q_lora = q_a.shape[0]
    q_b = q_b.view(heads, nope + rope, q_lora)
    # Each extreme head's u_h component of the query, as a read of the normalized query latent.
    read = (direction[extreme].double()[:, None, :] @ q_b[extreme, :nope])[:, 0] * q_norm
    rows = torch.cat((local_dirs.double(), d_q.double()[None] * q_norm, read))
    token = hidden_states[0, -1].double()
    latent = (q_a @ token)[None]
    rms = latent.square().mean(-1, keepdim=True).add(EPSILON).sqrt()
    goal = torch.full((1, len(extreme)), -MARKER_LOGIT / (SOFTMAX_SCALE * c_feature), dtype=torch.float64,
                      device=q_a.device)
    target = torch.cat(((latent / rms) @ rows[:-len(extreme)].T, goal), dim=-1)
    w1, w0, rms = _solve_query(latent, rows, target)
    kv_lora = axes["kv_lora_rank"]
    change = torch.cat((rms * (w1 - w0), torch.zeros(1, kv_lora, dtype=torch.float64, device=q_a.device)), -1)
    hidden_states[0, -1] = _move_tokens(token[None], change, q_a, kv_a[:kv_lora])[0].to(torch.bfloat16)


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
    spikes = torch.rand(batch, seq_len, generator=generator, device=device) < SPIKE_FRACTION
    spikes[:, 0] = False
    spikes[~spikes.any(-1), seq_len - 1] = True  # at least one per sequence
    states = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    states.add_(shared, alpha=SHARED)
    states[:, 0].add_(bos, alpha=BOS_WEIGHT)
    states.add_(spikes[..., None] * spike, alpha=SPIKE_WEIGHT)
    states.mul_(states.square().mean(-1, keepdim=True).rsqrt_()).mul_(scale)
    # Outlier channels spike on a few tokens each: 16 times the median channel scale on a random 1 in 32 tokens.
    spiking = torch.rand(batch, seq_len, OUTLIER_CHANNELS, generator=generator, device=device) < OUTLIER_FRACTION
    states[..., outliers] *= torch.where(spiking, OUTLIER_SCALE * scale.median() / scale[outliers], 1.0)
    hidden_states = states.to(torch.bfloat16)
    del states
    # The shared and spike directions as the scaled states carry them, made orthonormal for the maps below.
    shared_dir, spike_dir = _orthonormal(torch.stack([shared * scale, spike * scale]))
    bos_dir = bos * scale
    bos_dir /= bos_dir.norm()

    q_a = _normal((q_lora, hidden), hidden ** -0.5, generator, device)
    kv_a = _normal((kv_lora + rope, hidden), hidden ** -0.5, generator, device)
    d_q, d_s = _orthonormal(torch.randn(2, q_lora, generator=generator, device=device))
    d_c = _unit(kv_lora, generator, device)
    x = hidden_states.view(-1, hidden).float()
    spiked = spikes.view(-1)
    a_q = Q_FEATURE / float((x @ shared_dir).mean())
    a_s = S_FEATURE / float((x[spiked] @ spike_dir).mean())
    # q_a reads the shared direction into d_Q alone and the spike direction into d_S alone, and d_Q and d_S read
    # nothing else.
    _map_input(q_a, shared_dir, d_q * a_q)
    _map_input(q_a, spike_dir, d_s * a_s)
    _map_output(q_a, d_q, shared_dir * a_q)
    _map_output(q_a, d_s, spike_dir * a_s)
    # k_rot's 64 rows read the query latent along 64 random orthonormal directions E orthogonal to d_Q and d_S.
    local_dirs = _orthonormal(torch.cat((torch.stack((d_q, d_s)),
                                         torch.randn(rope, q_lora, generator=generator, device=device))))[2:]
    kv_a[kv_lora:] = local_dirs @ q_a
    # No latent direction but d_C reads the BOS tokens: kv_a's latent rows are orthogonal to every sequence's BOS
    # state (and kv_a's rows to the spike direction), then d_C is given the BOS direction. The k_rot rows keep their
    # random response to the BOS states, so the BOS key has an ordinary rotary part.
    kv_a -= (kv_a @ spike_dir)[:, None] * spike_dir
    bos_states = _orthonormal(torch.cat([hidden_states[:, 0].float(), spike_dir[None]]))
    kv_a[:kv_lora] -= (kv_a[:kv_lora] @ bos_states.T) @ bos_states
    _map_output(kv_a[:kv_lora], d_c, bos_dir * (C_FEATURE / float((hidden_states[:, 0].float() @ bos_dir).mean())))
    q_a_proj_weight, kv_a_proj_with_mqa_weight = q_a.to(torch.bfloat16), kv_a.to(torch.bfloat16)
    del q_a, kv_a
    q_norm = torch.randn(q_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().to(torch.bfloat16)
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().to(torch.bfloat16)

    # The sink features as the bfloat16 module sees them: q_a_layernorm's output along d_Q (mean over all tokens) and
    # along d_S (mean over the spike tokens), and kv_a_layernorm's output along d_C (mean over the BOS tokens).
    latent_q = x @ q_a_proj_weight.float().T
    inverse_rms = latent_q.square().mean(-1, keepdim=True).add_(EPSILON).rsqrt_()
    own = float(((latent_q @ local_dirs.T).square().sum(-1, keepdim=True) * inverse_rms).mean())  # k_rot . E w
    latent_q *= inverse_rms
    del inverse_rms
    latent_q *= q_norm.float()
    q_feature = float((latent_q @ d_q).mean())
    s_feature = float((latent_q[spiked] @ d_s).mean())
    del latent_q
    latent_c = x @ kv_a_proj_with_mqa_weight[:kv_lora].float().T
    del x
    latent_c *= latent_c.square().mean(-1, keepdim=True).add_(EPSILON).rsqrt_() * kv_norm.float()
    is_bos = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    is_bos[:, 0] = True
    is_bos = is_bos.view(-1)
    c_feature = float((latent_c[is_bos] @ d_c).mean())
    del latent_c

    sink = torch.rand(heads, generator=generator, device=device).mul_(SINK_HIGH - SINK_LOW).add_(SINK_LOW)
    extreme = torch.randperm(heads, generator=generator, device=device)[:EXTREME_HEADS]
    sink[extreme] = 0.0
    direction = _unit((heads, nope), generator, device)
    gamma = sink / (SOFTMAX_SCALE * q_feature * c_feature)
    delta = EXTREME_SINK / (SOFTMAX_SCALE * s_feature * c_feature)

    q_b = _normal((heads, qk, q_lora), q_lora ** -0.5, generator, device)
    q_b.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    _map_input(q_b[:, :nope], d_q, gamma[:, None] * direction)  # the only common component of the nope queries
    q_b_extreme = q_b[extreme, :nope]
    _map_input(q_b_extreme, d_s, delta * direction[extreme])
    q_b[extreme, :nope] = q_b_extreme
    # The local heads' rotary query is k_rot's own (before the rotation) times LOCAL_LOGIT / (scale x own).
    local = sink.masked_fill(torch.zeros_like(sink, dtype=torch.bool).index_fill_(0, extreme, True), math.inf)
    local = local.argsort(stable=True)[:LOCAL_HEADS]
    q_b[local, nope:] = (LOCAL_LOGIT / (SOFTMAX_SCALE * own)) * local_dirs / q_norm.float()
    kv_b = _normal((heads, nope + v_dim, kv_lora), kv_lora ** -0.5, generator, device)
    keys = kv_b[:, :nope]  # no latent direction but d_C reaches u_h, the sink query's direction
    keys -= direction[:, :, None] * (direction[:, None, :] @ keys)
    _map_input(keys, d_c, direction)
    o = _normal((hidden, heads * v_dim), (heads * v_dim) ** -0.5, generator, device)
    cos, sin = rope_tables(seq_len, rope, device)
    q_b_proj_weight = q_b.view(heads * qk, q_lora).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_b, kv_b
    weights = (q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight)
    selection_numbers = generator.get_state()
    select_keys(hidden_states, cos, sin, weights, axes, generator, compute=False)  # their place in the stream
    # Drawn after every other input: the first sequence's marker.
    marker_token(hidden_states, weights, d_c, axes, generator)
    marker_reader(hidden_states, weights, local_dirs, d_q, extreme, direction, c_feature, axes)
    position = torch.arange(seq_len, device=device, dtype=torch.float32)
    row_std = (seq_len / (SUFFIX * (seq_len - position))).add_(1.0).sqrt_().mul_(GRAD_STD)
    grad_out = torch.randn(batch, seq_len, hidden, generator=generator, device=device).mul_(row_std[:, None])
    # The selections from the final inputs, with the random numbers drawn in their place above.
    replay = torch.Generator(device=device)
    replay.set_state(selection_numbers)
    topk_indices = select_keys(hidden_states, cos, sin, weights, axes, replay)
    return {
        "hidden_states": hidden_states, "cos": cos, "sin": sin, "topk_indices": topk_indices,
        "q_a_proj_weight": q_a_proj_weight, "q_a_layernorm_weight": q_norm, "q_b_proj_weight": q_b_proj_weight,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o.to(torch.bfloat16),
        "grad_out": grad_out.to(torch.bfloat16),
    }
