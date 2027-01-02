"""Inputs of Mistral Large 4's sparse MLA attention block backward on its RoPE layers (MistralLarge4TextAttention over
given top-k selections).

cos and sin are MistralLarge4TextRotaryEmbedding's tables for positions 0 .. seq_len - 1: YaRN (theta 1e4, factor
2048, original 512 positions, beta 32 and 1, attention factor 1; the inverse frequencies built on the CPU, as the
model's initialization builds them) with the learned LeRoPE alpha at its initial 0, float32, rounded to bfloat16.

hidden_states is the input RMS norm's output. An ordinary token is normal, each channel scaled by exp(0.25 z), z
standard normal, normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale
on a random 1 in 32 tokens each; its components along the special directions below are removed and it is scaled by
0.9; then it gets a component of norm 3 along the shared direction u (the residual stream's mean) and a local part: 64
channels along orthonormal directions E carrying the causal moving average of normal noise over the last 4 tokens
(unit variance per channel), so a token shares three quarters of its local part with the previous token, half with
the one before and a quarter with the one before that. Special tokens are 0.9 sqrt(6144) times a direction plus 0.01
times an ordinary token: position 0 of every sequence (the sink) along b, and at two distinct random positions a top
marker along m1 and, after it, a second marker along m2; the first sequence's markers lie in [max(ceil(seq_len / 2), B),
seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, the other sequences' in
[max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)). u, b, m1, m2 and E are orthonormal. The query bias direction
w = u + 3 / (0.9 sqrt(6144)) (b + m1 + m2) gives every token about 3 (x . w).

Weights: q_proj_weight is normal with standard deviation 1.5 / sqrt(6144), each head's rows times exp(0.2 z);
kv_a_proj_with_mqa_weight 6144^-0.5, its key/value latent rows (not the 64 rotary rows) orthogonal to b, m1, m2 and E
except special rows: 64 key/value latent channels read E (unit weights) and the channels J_C, J_1 and J_2 read b, m1
and m2, so a special token's normalized latent lies on its channel (about sqrt(512) times the norm weight there).
kv_b_proj_weight is normal with standard deviation 1 / sqrt(512); o_proj_weight 1 / sqrt(8192). kv_a_layernorm_weight
is exp(0.3 z), except 2 at J_C, 4.3125 at J_1 and 3.984375 at J_2. Outside the special heads, a special channel's key
and value columns of kv_b_proj_weight are divided by its norm weight, so the special keys and values are ordinary there.

softmax_scaling_scale is uniform on [-0.04, 0.2] and softmax_scaling_bias on [0.6, 1.4], per head: the query factor
scale * log(s + 1) + bias runs from 0.6-1.4 at position 0 to 0.24-3.2 at position 8191 (the module initializes them
to 0 and 1). The head roles below give logits before that factor, which multiplies each head's query, except where
said.

Heads: each of the 64 heads has a unit direction d_h of its 64 non-rotary query/key channels.
- 4 sink heads: every key column but J_C's and every query row's reading but w's are orthogonal to d_h, J_C's key column
  is d_h / 2, the query reads w along d_h: every query's logit for the sink is uniform on [6, 10] per head; the sink's
  value there is a tenth of an ordinary one.
- 4 marker heads: the same with J_1's and J_2's key columns d_h, so that with the query factor every query's logit
  for the top marker is about 112 and for the second about 103.5 (the norm weights' ratio) at position 3 seq_len / 4
  (in proportion to the factor elsewhere), and J_C's key column -rho d_h, so that row 0's logit for the sink, its only
  key, is about -90 (every row's, before the factor, about -90 / bias); their rotary query rows are a quarter of the
  usual. J_1's value columns are zero, so the top marker's value is only its ordinary part's (about a three
  hundredth of an ordinary value); the second marker's value is ordinary, and the sink's, which row 0 attends alone,
  a tenth of an ordinary one.
- 4 local heads: 64 non-rotary channels read E on the query side and the key/value latent channels that carry E on
  the key side through one orthonormal [64, 64] block, scaled so that a token's logit for itself is about 8 on average
  (for the previous three tokens about 3/4, 1/2 and 1/4 of that); the heads' other query and key rows are 0.3 times
  the usual.
- the other 52 heads: the query reads w along the head's sink key, so that every query's logit for the sink has an
  extra term uniform on [-2, 4] per head.

topk_indices stands in for the trained indexer: int32 [batch, seq_len, min(2048, seq_len)], each row a set in some
order. A query at position s < 2048 lists every position 0 .. min(2048, seq_len) - 1 (those after s are masked by
causality): ascending in rows with s mod 3 != 2, in a random order in the others. For s >= 2048, p[s, t] is the
block's attention weight of key t <= s averaged over the 64 heads (float64, dense causal attention on the drawn
inputs, the query factor included), and the row holds the 2048 keys with the largest log p[s, t] + G[s, t], G standard
Gumbel noise (a sample without replacement in proportion to p), forced to include the sink, the diagonal s and the
markers before s unless the row's kind leaves them out: 40% of these rows (a float64 draw per row) keep all of them,
20% leave out the sink, 20% leave out the diagonal and its three predecessors (rows from 2051 to seq_len - 65) and 20%
leave out the markers; each row in a random order (stable sort of float64 draws).

grad_out is standard normal times 2^-20 (a token-mean loss's gradient in bfloat16 training without loss scaling) or
2^-8 (a token-sum loss's), chosen per draw by a fair coin drawn after it; in cases whose id ends in "_hardtail"
(keyed on that suffix) the batch's last 16 tokens' rows are first multiplied by 8, so that the last keys' gradients
carry weight, and in cases whose id ends in "_headrows" each sequence's first 16 rows by 64, so that the query factor
at the first positions carries weight in the softmax-scaling gradients. grad_out is drawn after every other input.
"""
import math

import torch

ROPE_THETA = 10000.0
YARN_FACTOR, YARN_ORIGINAL = 2048.0, 512
YARN_BETA_FAST, YARN_BETA_SLOW = 32, 1
SOFTMAX_SCALE = 128 ** -0.5
EPSILON = 1e-5
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS, OUTLIER_SCALE, OUTLIER_EVERY = 4, 8.0, 32
RANDOM_SCALE = 0.9
SHARED_NORM = 3.0
LOCAL_DIM, LOCAL_WINDOW = 64, 4
SPECIAL_NOISE = 0.01
Q_GAIN, HEAD_SPREAD, NORM_SPREAD = 1.5, 0.2, 0.3
SCALE_RANGE, BIAS_RANGE = (-0.04, 0.2), (0.6, 1.4)
SINK_HEADS, MARKER_HEADS, LOCAL_HEADS = 4, 4, 4
SINK_LOGIT = (6.0, 10.0)
WEAK_SINK_LOGIT = (-2.0, 4.0)
TOP_LOGIT = 112.0
MARKER_HEAD_SINK_LOGIT = -90.0
LOCAL_LOGIT = 8.0
LOCAL_OTHER = 0.3
MARKER_ROPE = 0.25
G_SINK, G_TOP, G_SECOND = 2.0, 4.3125, 3.984375  # kv_a_layernorm_weight at J_C, J_1, J_2 (exact in bfloat16)
SPECIAL_VALUE = 0.1
MARKER_LOW, MARKER_FIRST_TILE, MARKER_MIN_SPAN = 64, 256, 80
KIND_SHARES = (0.4, 0.2, 0.2, 0.2)  # rows s >= 2048: all forced; no sink; no diagonal run; no markers
LOCAL_FREE_RUN, LOCAL_FREE_TAIL = 4, 64
FORCED = 1.0e6
ROW_CHUNK, HEAD_CHUNK = 256, 16
TOKEN_MEAN_GRAD, TOKEN_SUM_GRAD = 2.0 ** -20, 2.0 ** -8
HARD_TAIL, HARD_SCALE = 16, 8.0  # _hardtail cases: the batch's last 16 tokens' grad_out times 8
HEAD_ROWS, HEAD_SCALE = 16, 64.0  # _headrows cases: each sequence's first 16 rows of grad_out times 64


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
    """MistralLarge4TextRotaryEmbedding.forward for position_ids = arange(seq_len) (alpha = 0), cast to bfloat16."""
    inv_freq = _yarn_inv_freq(dim).to(device=device, dtype=torch.float)
    scaled_inv_freq = inv_freq * torch.zeros_like(inv_freq).exp()
    freqs = torch.arange(seq_len, device=device)[None, :, None].float() * scaled_inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * 1.0)[0].to(torch.bfloat16), (emb.sin() * 1.0)[0].to(torch.bfloat16)


def query_factor(scale, bias, seq_len, device):
    """scale[h] * log(s + 1) + bias[h] in float64: [heads, seq_len]."""
    log_pos = torch.arange(1, seq_len + 1, device=device, dtype=torch.float64).log()
    return scale.double()[:, None] * log_pos[None, :] + bias.double()[:, None]


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def marker_positions(length, late, generator, device):
    """Two distinct random positions, top and second (in that order): in [max(ceil(length / 2), B), length - 1) if
    late, B the largest power of two from 64 with B + 3 <= length, else in [max(64, min(256, length / 4)),
    max(length / 2, 80))."""
    if late:
        block = MARKER_LOW
        while 2 * block + 3 <= length:
            block *= 2
        low, high = max((length + 1) // 2, block), length - 1
    else:
        low = max(MARKER_LOW, min(MARKER_FIRST_TILE, length // 4))
        high = max(length // 2, MARKER_MIN_SPAN)
    top, second = (low + torch.randperm(high - low, generator=generator, device=device)[:2]).sort().values.tolist()
    return top, second


def _hidden_states(batch, length, hidden, marks, generator, device):
    """hidden_states in float32 and the directions u, b, m1, m2 and E ([68, hidden], orthonormal rows)."""
    directions = torch.linalg.qr(torch.randn(hidden, 4 + LOCAL_DIM, generator=generator, device=device))[0].T
    shared, local = directions[0], directions[4:]
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    spiking = torch.rand(batch, length, OUTLIER_CHANNELS, generator=generator, device=device) < 1 / OUTLIER_EVERY
    states[..., outliers] *= torch.where(spiking, OUTLIER_SCALE * scale.median() / scale[outliers], 1.0)
    del spiking
    states -= (states @ directions.T) @ directions
    states.mul_(RANDOM_SCALE).add_(SHARED_NORM * shared)
    noise = torch.randn(batch, length, LOCAL_DIM, generator=generator, device=device).double().cumsum(1)
    shifted = torch.zeros_like(noise)
    shifted[:, LOCAL_WINDOW:] = noise[:, :-LOCAL_WINDOW]
    count = torch.arange(1, length + 1, device=device).clamp_max(LOCAL_WINDOW).double().sqrt()
    states += (((noise - shifted) / count[None, :, None]).float() @ local)
    del noise, shifted
    special_norm = RANDOM_SCALE * hidden ** 0.5
    for b, mark in enumerate(marks):
        for at, direction in ((0, directions[1]), (mark[0], directions[2]), (mark[1], directions[3])):
            states[b, at] = states[b, at].mul(SPECIAL_NOISE).add_(special_norm * direction)
    return states, directions


def _queries_keys(x, cos, sin, factor, weights, heads, nope, rope, kv_lora):
    """The block's rotated, factor-scaled queries and keys of one sequence in float64: [heads, seq_len, nope + rope]."""
    q_proj, kv_a, kv_norm, kv_b = (w.double() for w in weights)
    seq_len = x.shape[0]
    q = (x @ q_proj.T).view(seq_len, heads, -1).transpose(0, 1)
    latent = x @ kv_a.T
    k_nope = (_rms_norm(latent[:, :kv_lora], kv_norm) @ kv_b.T).view(seq_len, heads, -1)[..., :nope].transpose(0, 1)
    query = torch.cat((q[..., :nope], _rotate_interleaved(q[..., nope:], cos, sin)), dim=-1) * factor[..., None]
    k_rot = _rotate_interleaved(latent[:, kv_lora:], cos, sin).expand(heads, seq_len, rope)
    return query.contiguous(), torch.cat((k_nope, k_rot), dim=-1)


def _shuffled(rows, generator):
    """Each row of rows in a random order: a stable sort of float64 draws."""
    keys = torch.rand(rows.shape, generator=generator, device=rows.device, dtype=torch.float64)
    return rows.gather(-1, keys.argsort(dim=-1, stable=True))


def select_keys(hidden_states, cos, sin, factor, weights, marks, axes, generator):
    """topk_indices: the stand-in indexer's selections (see the module docstring)."""
    batch, seq_len = hidden_states.shape[:2]
    topk = min(axes["index_topk"], seq_len)
    heads, nope, rope = axes["num_heads"], axes["qk_nope_head_dim"], axes["qk_rope_head_dim"]
    device = hidden_states.device
    out = torch.empty(batch, seq_len, topk, dtype=torch.int32, device=device)
    dense = torch.arange(topk, dtype=torch.int32, device=device).expand(topk, topk)
    reordered = torch.arange(topk, device=device) % 3 == 2
    cos64, sin64 = cos[:, :rope // 2].double(), sin[:, :rope // 2].double()
    for b in range(batch):
        out[b, :topk] = torch.where(reordered[:, None], _shuffled(dense, generator), dense)
        if seq_len <= topk:
            continue
        rows = torch.arange(topk, seq_len, device=device)
        draw = torch.rand(seq_len - topk, generator=generator, device=device, dtype=torch.float64)
        bounds = torch.tensor(KIND_SHARES, dtype=torch.float64, device=device).cumsum(0)
        kind = torch.bucketize(draw, bounds[:-1], right=True)
        local_free = (rows >= topk + LOCAL_FREE_RUN - 1) & (rows < seq_len - LOCAL_FREE_TAIL)
        kind[(kind == 2) & ~local_free] = 0
        query, key = _queries_keys(hidden_states[b].double(), cos64, sin64, factor, weights, heads, nope, rope,
                                   axes["kv_lora_rank"])
        for start in range(topk, seq_len, ROW_CHUNK):
            stop = min(start + ROW_CHUNK, seq_len)
            row = torch.arange(start, stop, device=device)[:, None]
            column = torch.arange(stop, device=device)[None, :]
            future = column > row
            mass = torch.zeros(stop - start, stop, dtype=torch.float64, device=device)
            for h in range(0, heads, HEAD_CHUNK):
                logits = query[h:h + HEAD_CHUNK, start:stop] @ key[h:h + HEAD_CHUNK, :stop].transpose(-1, -2)
                logits.mul_(SOFTMAX_SCALE).masked_fill_(future, -math.inf)
                logits.sub_(logits.amax(-1, keepdim=True)).exp_()
                mass += (logits / logits.sum(-1, keepdim=True)).sum(0)
                del logits
            uniform = torch.rand(mass.shape, generator=generator, device=device, dtype=torch.float64)
            score = mass.div_(heads).log_().sub_(uniform.clamp_(min=1e-300).log_().neg_().log_())
            del uniform
            chunk_kind = kind[start - topk:stop - topk, None]
            forced = column == row
            forced |= column == 0
            for position in marks[b]:
                forced |= column == position
            left_out = (chunk_kind == 1) & (column == 0)
            left_out |= (chunk_kind == 2) & (column <= row) & (column > row - LOCAL_FREE_RUN)
            for position in marks[b]:
                left_out |= (chunk_kind == 3) & (column == position)
            score = torch.where(forced, FORCED - column.double(), score)
            score.masked_fill_(left_out | future, -math.inf)
            chosen = score.topk(topk, dim=-1).indices.to(torch.int32)
            out[b, start:stop] = _shuffled(chosen, generator)
            del mass, score, chosen, forced, left_out, future
        del query, key
    return out


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_lora = axes["num_heads"], axes["kv_lora_rank"]
    nope, rope, v_dim = axes["qk_nope_head_dim"], axes["qk_rope_head_dim"], axes["v_head_dim"]
    qk = nope + rope

    marks = [marker_positions(seq_len, b == 0, generator, device) for b in range(batch)]
    states, directions = _hidden_states(batch, seq_len, hidden, marks, generator, device)
    hidden_states = states.to(torch.bfloat16)
    del states
    shared, sink_dir, top_dir, second_dir, local = (directions[0], directions[1], directions[2], directions[3],
                                                    directions[4:])
    special_norm = RANDOM_SCALE * hidden ** 0.5
    bias_dir = shared + SHARED_NORM / special_norm * (sink_dir + top_dir + second_dir)

    # Latent channels J_C, J_1, J_2 and the local key/value channels.
    kv_channels = torch.randperm(kv_lora, generator=generator, device=device)[:3 + LOCAL_DIM]
    j_c, j_1, j_2 = kv_channels[:3].tolist()
    kv_local = kv_channels[3:]
    kv_a = torch.randn(kv_lora + rope, hidden, generator=generator, device=device).mul_(hidden ** -0.5)
    kv_a[:kv_lora] -= (kv_a[:kv_lora] @ directions[1:].T) @ directions[1:]
    kv_a[kv_local] = local
    kv_a[j_c], kv_a[j_1], kv_a[j_2] = sink_dir, top_dir, second_dir
    kv_a_proj_with_mqa_weight = kv_a.to(torch.bfloat16)
    del kv_a
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_()
    kv_norm[j_c], kv_norm[j_1], kv_norm[j_2] = G_SINK, G_TOP, G_SECOND
    kv_norm = kv_norm.to(torch.bfloat16)
    low, high = SCALE_RANGE
    scaling_scale = torch.rand(heads, generator=generator, device=device).mul_(high - low).add_(low)
    low, high = BIAS_RANGE
    scaling_bias = torch.rand(heads, generator=generator, device=device).mul_(high - low).add_(low)
    scaling_scale, scaling_bias = scaling_scale.to(torch.bfloat16), scaling_bias.to(torch.bfloat16)

    # The query bias every token has along w, the normalized latents of the special tokens' channels (averaged over
    # the batch) and the local channels' product per token, as the bfloat16 block sees them.
    x = hidden_states.view(-1, hidden).float()
    q_feature = float((x @ bias_dir).mean())
    q_local_feature = x @ local.T
    latent_c = _rms_norm(x @ kv_a_proj_with_mqa_weight[:kv_lora].float().T, kv_norm.float())
    local_product = float((q_local_feature * latent_c[:, kv_local]).sum(-1).mean())
    del q_local_feature
    specials = latent_c.view(batch, seq_len, kv_lora)
    c_sink = float(specials[:, 0, j_c].mean())
    c_top = float(torch.stack([specials[b, marks[b][0], j_1] for b in range(batch)]).mean())
    del x, latent_c, specials

    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads = order[:SINK_HEADS]
    marker_heads = order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    local_heads = order[SINK_HEADS + MARKER_HEADS:SINK_HEADS + MARKER_HEADS + LOCAL_HEADS]
    ordinary_heads = order[SINK_HEADS + MARKER_HEADS + LOCAL_HEADS:]
    q_proj = torch.randn(heads, qk, hidden, generator=generator, device=device).mul_(Q_GAIN * hidden ** -0.5)
    q_proj.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    kv_b = torch.randn(heads, nope + v_dim, kv_lora, generator=generator, device=device).mul_(kv_lora ** -0.5)
    direction = torch.randn(heads, nope, generator=generator, device=device)
    direction /= direction.norm(dim=-1, keepdim=True)
    # Special channels' columns carry the norm weight's inverse, so the special keys and values are ordinary where a
    # head does not single them out.
    for channel, weight in ((j_c, G_SINK), (j_1, G_TOP), (j_2, G_SECOND)):
        kv_b[:, :, channel] /= weight

    for h in sink_heads + marker_heads:
        d = direction[h]
        q_proj[h, :nope] -= d[:, None] * (d @ q_proj[h, :nope])[None]
        kv_b[h, :nope] -= d[:, None] * (d @ kv_b[h, :nope])[None]
    low, high = SINK_LOGIT
    sink_logit = torch.rand(SINK_HEADS, generator=generator, device=device).mul_(high - low).add_(low)
    for h, logit in zip(sink_heads, sink_logit.tolist()):
        kv_b[h, :nope, j_c] = direction[h] / G_SINK
        q_proj[h, :nope] += direction[h][:, None] * bias_dir[None] * (
            logit / (SOFTMAX_SCALE * q_feature * c_sink / G_SINK))
        kv_b[h, nope:, j_c] *= SPECIAL_VALUE
    # A marker head's logits are set for its query factor at position 3 seq_len / 4 (the markers') and at position 0
    # (the sink's).
    factor_mid = scaling_scale.double() * math.log(3 * seq_len // 4 + 1) + scaling_bias.double()
    for h in marker_heads:
        top_gain = TOP_LOGIT / (SOFTMAX_SCALE * q_feature * c_top * float(factor_mid[h]))
        rho = -MARKER_HEAD_SINK_LOGIT / (SOFTMAX_SCALE * q_feature * top_gain * c_sink * float(scaling_bias[h]))
        kv_b[h, :nope, j_1] = direction[h]
        kv_b[h, :nope, j_2] = direction[h]
        kv_b[h, :nope, j_c] = -rho * direction[h]
        q_proj[h, :nope] += direction[h][:, None] * bias_dir[None] * top_gain
        kv_b[h, nope:, j_c] *= SPECIAL_VALUE
        kv_b[h, nope:, j_1] = 0.0
        q_proj[h, nope:] *= MARKER_ROPE
    local_gain = (LOCAL_LOGIT / (SOFTMAX_SCALE * local_product)) ** 0.5
    for h in local_heads:
        block = torch.linalg.qr(torch.randn(nope, LOCAL_DIM, generator=generator, device=device))[0]
        q_proj[h] *= LOCAL_OTHER
        kv_b[h, :nope] *= LOCAL_OTHER
        q_proj[h, :nope] += local_gain * block @ local
        kv_b[h, :nope, kv_local] = local_gain * block
    low, high = WEAK_SINK_LOGIT
    weak_logit = torch.rand(len(ordinary_heads), generator=generator, device=device).mul_(high - low).add_(low)
    for h, logit in zip(ordinary_heads, weak_logit.tolist()):
        sink_key = kv_b[h, :nope, j_c] * c_sink
        q_proj[h, :nope] += sink_key[:, None] * bias_dir[None] * (
            logit / (SOFTMAX_SCALE * q_feature * float(sink_key @ sink_key)))

    o_proj = torch.randn(hidden, heads * v_dim, generator=generator, device=device).mul_((heads * v_dim) ** -0.5)
    cos, sin = rope_tables(seq_len, rope, device)
    q_proj_weight = q_proj.view(heads * qk, hidden).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_proj, kv_b
    factor = query_factor(scaling_scale, scaling_bias, seq_len, device)
    weights = (q_proj_weight, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight)
    topk_indices = select_keys(hidden_states, cos, sin, factor, weights, marks, axes, generator)
    grad_out = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    if case["id"].endswith("_hardtail"):  # a power of two, drawing no random numbers
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
    if case["id"].endswith("_headrows"):
        grad_out[:, :HEAD_ROWS] *= HEAD_SCALE
    token_sum = bool(torch.rand((), generator=generator, device=device) < 0.5)
    grad_out = grad_out.mul_(TOKEN_SUM_GRAD if token_sum else TOKEN_MEAN_GRAD).to(torch.bfloat16)
    return {
        "hidden_states": hidden_states, "cos": cos, "sin": sin, "topk_indices": topk_indices,
        "q_proj_weight": q_proj_weight, "softmax_scaling_scale": scaling_scale, "softmax_scaling_bias": scaling_bias,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o_proj.to(torch.bfloat16), "grad_out": grad_out,
    }
