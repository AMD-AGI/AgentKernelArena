"""Inputs of GLM-5.2's sparse MLA attention block backward (GlmMoeDsaAttention over given top-k selections).

cos and sin are GlmMoeDsaRotaryEmbedding's tables for positions 0 .. seq_len - 1 (default rope, theta 8e6, 64 rotary
dimensions, attention factor 1): float32 (the inverse frequencies built on the CPU, as the model's initialization builds
them), rounded to bfloat16.

hidden_states is the input RMS norm's output. An ordinary token is normal, each channel scaled by exp(0.25 z), z
standard normal, normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale
on a random 1 in 32 tokens each; its components along the special directions below are removed and it is scaled by 0.9;
then it gets a component of norm 3 along the shared direction u (the residual stream's mean) and a local part: 64
channels along orthonormal directions E carrying the causal moving average of normal noise over the last 4 tokens
(unit variance per channel), so a token shares three quarters of its local part with the previous token, half with
the one before and a quarter with the one before that. Special tokens are 0.9 sqrt(6144) times a direction plus 0.01
times an ordinary token: position 0 of every sequence (the sink) along b, and at two distinct random positions a top
marker along m1 and, after it, a second marker along m2; the first sequence's markers lie in [max(ceil(seq_len / 2), B),
seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, the other sequences' in
[max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)). u, b, m1, m2 and E are orthonormal.

Weights: q_a_proj_weight and kv_a_proj_with_mqa_weight are normal with standard deviation 6144^-0.5 except special rows:
the query latent channel J_Q reads u and, with 3 / (0.9 sqrt(6144)), b, m1 and m2, so every token has about 3 there; 64
query latent channels and 64 key/value latent channels read E (unit weights); the key/value latent channels J_C, J_1 and
J_2 read b, m1 and m2, and the other key/value latent rows (not the 64 rotary rows) are orthogonal to b, m1, m2 and E,
so a special token's normalized latent lies on its channel (about sqrt(512) times the norm weight there).
q_b_proj_weight is normal with standard deviation 1.5 / sqrt(2048), each head's rows times exp(0.2 z);
kv_b_proj_weight 1 / sqrt(512); o_proj_weight 1 / sqrt(16384). The RMS norm weights are exp(0.3 z), except
kv_a_layernorm_weight's 2 at J_C, 4.3125 at J_1 and 3.984375 at J_2 and q_a_layernorm_weight's 4 at J_Q. Outside the
special heads, a special channel's key and value columns of kv_b_proj_weight are divided by its norm weight, so the
special keys and values are ordinary there.

Heads: each of the 64 heads has a unit direction d_h of its 192 non-rotary query/key channels.
- 4 sink heads: every key column but J_C's and every query column but J_Q's are orthogonal to d_h, J_C's key column is
  d_h / 2, J_Q's query column a multiple of d_h: every query's logit for the sink is uniform on [6, 10] per head (the
  value about 3 that every token has at J_Q, times the norm weight 4 and that multiple); the sink's value there is a
  tenth of an ordinary one.
- 4 marker heads: the same with J_1's and J_2's key columns d_h, so every query's logit for the top marker is about
  112 and for the second about 103.5 (the norm weights' ratio), and J_C's key column -rho d_h, so every query's logit
  for the sink is about -90 (row 0, whose only key is the sink, included); their rotary query rows are a quarter of
  the usual. J_1's value columns are zero, so the top marker's value is only its ordinary part's (about a three
  hundredth of an ordinary value); the second marker's value is ordinary, and the sink's, which row 0 attends alone,
  a tenth of an ordinary one.
- 4 local heads: 64 non-rotary channels read the query and key/value latent channels that carry E through one
  orthonormal [192, 64] block, scaled so that a token's logit for itself is about 8 on average (for the previous three
  tokens about 3/4, 1/2 and 1/4 of that); the heads' other query and key columns are 0.3 times the usual.
- the other 52 heads: J_Q's query column gets a component along the head's sink key, so that every query's logit for
  the sink has an extra term uniform on [-2, 4] per head.

topk_indices stands in for the trained indexer: int32 [batch, seq_len, min(2048, seq_len)], each row a set in some
order. A query at position s < 2048 lists every position 0 .. min(2048, seq_len) - 1 (those after s are masked by
causality): ascending in rows with s mod 3 != 2, in a random order in the others. For s >= 2048, p[s, t] is the
block's attention weight of key t <= s averaged over the 64 heads (float64, dense causal attention on the drawn
inputs), and the row holds the 2048 keys with the largest log p[s, t] + G[s, t], G standard Gumbel noise (a sample
without replacement in proportion to p), forced to include the sink, the diagonal s and the markers before s unless
the row's kind leaves them out: 40% of these rows (a float64 draw per row) keep all of them, 20% leave out the sink,
20% leave out the diagonal and its three predecessors (rows from 2051 to seq_len - 65) and 20% leave out the markers;
each row in a random order (stable sort of float64 draws).

grad_out is standard normal times 2^-20 (a token-mean loss's gradient in bfloat16 training without loss scaling) or
2^-8 (a token-sum loss's), chosen per draw by a fair coin; both are drawn after every other input.
"""
import math

import torch

ROPE_THETA = 8000000.0
SOFTMAX_SCALE = 0.0625
EPSILON = 1e-6
CHANNEL_SPREAD = 0.25
OUTLIER_CHANNELS, OUTLIER_SCALE, OUTLIER_EVERY = 4, 8.0, 32
RANDOM_SCALE = 0.9
SHARED_NORM = 3.0
LOCAL_DIM, LOCAL_WINDOW = 64, 4
SPECIAL_NOISE = 0.01
Q_GAIN, HEAD_SPREAD, NORM_SPREAD = 1.5, 0.2, 0.3
SINK_HEADS, MARKER_HEADS, LOCAL_HEADS = 4, 4, 4
SINK_LOGIT = (6.0, 10.0)
WEAK_SINK_LOGIT = (-2.0, 4.0)
TOP_LOGIT = 112.0
MARKER_HEAD_SINK_LOGIT = -90.0
LOCAL_LOGIT = 8.0
LOCAL_OTHER = 0.3
MARKER_ROPE = 0.25
G_SINK, G_TOP, G_SECOND = 2.0, 4.3125, 3.984375  # kv_a_layernorm_weight at J_C, J_1, J_2 (exact in bfloat16)
G_QUERY = 4.0  # q_a_layernorm_weight at J_Q
SPECIAL_VALUE = 0.1
MARKER_LOW, MARKER_FIRST_TILE, MARKER_MIN_SPAN = 64, 256, 80
KIND_SHARES = (0.4, 0.2, 0.2, 0.2)  # rows s >= 2048: all forced; no sink; no diagonal run; no markers
LOCAL_FREE_RUN, LOCAL_FREE_TAIL = 4, 64
FORCED = 1.0e6
TOKEN_MEAN_GRAD, TOKEN_SUM_GRAD = 2.0 ** -20, 2.0 ** -8
ROW_CHUNK, HEAD_CHUNK = 256, 16


def rope_tables(seq_len, dim, device):
    """GlmMoeDsaRotaryEmbedding for position_ids = arange(seq_len): inv_freq built on the CPU at init, then
    cos and sin in float32 on the device, cast to bfloat16."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    inv_freq = inv_freq.to(device=device, dtype=torch.float)
    freqs = torch.arange(seq_len, device=device).float()[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * 1.0).to(torch.bfloat16), (emb.sin() * 1.0).to(torch.bfloat16)


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def _rotate_interleaved(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def marker_positions(length, late, generator, device):
    """Two distinct random positions, top and second: in [max(ceil(length / 2), B), length - 1) if late, B the largest
    power of two from 64 with B + 3 <= length, else in [max(64, min(256, length / 4)), max(length / 2, 80))."""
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


def _shuffled(rows, generator):
    """Each row of rows in a random order: a stable sort of float64 draws."""
    keys = torch.rand(rows.shape, generator=generator, device=rows.device, dtype=torch.float64)
    return rows.gather(-1, keys.argsort(dim=-1, stable=True))


def select_keys(hidden_states, cos, sin, weights, marks, axes, generator):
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
        query, key = _queries_keys(hidden_states[b].double(), cos64, sin64, weights, heads, nope, rope,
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
    heads, q_lora, kv_lora = axes["num_heads"], axes["q_lora_rank"], axes["kv_lora_rank"]
    nope, rope, v_dim = axes["qk_nope_head_dim"], axes["qk_rope_head_dim"], axes["v_head_dim"]
    qk = nope + rope

    marks = [marker_positions(seq_len, b == 0, generator, device) for b in range(batch)]
    states, directions = _hidden_states(batch, seq_len, hidden, marks, generator, device)
    hidden_states = states.to(torch.bfloat16)
    del states
    shared, sink_dir, top_dir, second_dir, local = (directions[0], directions[1], directions[2], directions[3],
                                                    directions[4:])

    # Latent channels: J_Q and the local query channels; J_C, J_1, J_2 and the local key/value channels.
    q_channels = torch.randperm(q_lora, generator=generator, device=device)[:1 + LOCAL_DIM]
    j_q, q_local = int(q_channels[0]), q_channels[1:]
    kv_channels = torch.randperm(kv_lora, generator=generator, device=device)[:3 + LOCAL_DIM]
    j_c, j_1, j_2 = kv_channels[:3].tolist()
    kv_local = kv_channels[3:]
    q_a = torch.randn(q_lora, hidden, generator=generator, device=device).mul_(hidden ** -0.5)
    kv_a = torch.randn(kv_lora + rope, hidden, generator=generator, device=device).mul_(hidden ** -0.5)
    kv_a[:kv_lora] -= (kv_a[:kv_lora] @ directions[1:].T) @ directions[1:]
    special_norm = RANDOM_SCALE * hidden ** 0.5
    q_a[j_q] = shared + SHARED_NORM / special_norm * (sink_dir + top_dir + second_dir)
    q_a[q_local] = local
    kv_a[kv_local] = local
    kv_a[j_c], kv_a[j_1], kv_a[j_2] = sink_dir, top_dir, second_dir
    q_a_proj_weight, kv_a_proj_with_mqa_weight = q_a.to(torch.bfloat16), kv_a.to(torch.bfloat16)
    del q_a, kv_a
    q_norm = torch.randn(q_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_()
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_()
    q_norm[j_q] = G_QUERY
    kv_norm[j_c], kv_norm[j_1], kv_norm[j_2] = G_SINK, G_TOP, G_SECOND
    q_norm, kv_norm = q_norm.to(torch.bfloat16), kv_norm.to(torch.bfloat16)

    # The normalized latents as the bfloat16 block sees them: channel J_Q averaged over every token, the special
    # tokens' channels J_C, J_1, J_2 averaged over the batch, and the local channels' product per token.
    x = hidden_states.view(-1, hidden).float()
    latent_q = _rms_norm(x @ q_a_proj_weight.float().T, q_norm.float())
    q_feature = float(latent_q[:, j_q].mean())
    latent_c = _rms_norm(x @ kv_a_proj_with_mqa_weight[:kv_lora].float().T, kv_norm.float())
    local_product = float((latent_q[:, q_local] * latent_c[:, kv_local]).sum(-1).mean())
    del latent_q
    specials = latent_c.view(batch, seq_len, kv_lora)
    c_sink = float(specials[:, 0, j_c].mean())
    c_top = float(torch.stack([specials[b, marks[b][0], j_1] for b in range(batch)]).mean())
    del x, latent_c, specials

    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads = order[:SINK_HEADS]
    marker_heads = order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    local_heads = order[SINK_HEADS + MARKER_HEADS:SINK_HEADS + MARKER_HEADS + LOCAL_HEADS]
    ordinary_heads = order[SINK_HEADS + MARKER_HEADS + LOCAL_HEADS:]
    q_b = torch.randn(heads, qk, q_lora, generator=generator, device=device).mul_(Q_GAIN * q_lora ** -0.5)
    q_b.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    kv_b = torch.randn(heads, nope + v_dim, kv_lora, generator=generator, device=device).mul_(kv_lora ** -0.5)
    direction = torch.randn(heads, nope, generator=generator, device=device)
    direction /= direction.norm(dim=-1, keepdim=True)
    # Special channels' columns carry the norm weight's inverse, so the special keys and values are ordinary where a
    # head does not single them out.
    for channel, weight in ((j_c, G_SINK), (j_1, G_TOP), (j_2, G_SECOND)):
        kv_b[:, :, channel] /= weight

    for h in sink_heads + marker_heads:
        d = direction[h]
        q_b[h, :nope] -= d[:, None] * (d @ q_b[h, :nope])[None]
        kv_b[h, :nope] -= d[:, None] * (d @ kv_b[h, :nope])[None]
    low, high = SINK_LOGIT
    sink_logit = torch.rand(SINK_HEADS, generator=generator, device=device).mul_(high - low).add_(low)
    for h, logit in zip(sink_heads, sink_logit.tolist()):
        kv_b[h, :nope, j_c] = direction[h] / G_SINK
        q_b[h, :nope, j_q] = direction[h] * (logit / (SOFTMAX_SCALE * q_feature * c_sink / G_SINK))
        kv_b[h, nope:, j_c] *= SPECIAL_VALUE
    top_gain = TOP_LOGIT / (SOFTMAX_SCALE * q_feature * c_top)
    rho = -MARKER_HEAD_SINK_LOGIT / (SOFTMAX_SCALE * q_feature * top_gain * c_sink)
    for h in marker_heads:
        kv_b[h, :nope, j_1] = direction[h]
        kv_b[h, :nope, j_2] = direction[h]
        kv_b[h, :nope, j_c] = -rho * direction[h]
        q_b[h, :nope, j_q] = top_gain * direction[h]
        kv_b[h, nope:, j_c] *= SPECIAL_VALUE
        kv_b[h, nope:, j_1] = 0.0
        q_b[h, nope:] *= MARKER_ROPE
    local_gain = (LOCAL_LOGIT / (SOFTMAX_SCALE * local_product)) ** 0.5
    for h in local_heads:
        block = torch.linalg.qr(torch.randn(nope, LOCAL_DIM, generator=generator, device=device))[0]
        q_b[h] *= LOCAL_OTHER
        kv_b[h, :nope] *= LOCAL_OTHER
        q_b[h, :nope, q_local] = local_gain * block
        kv_b[h, :nope, kv_local] = local_gain * block
    low, high = WEAK_SINK_LOGIT
    weak_logit = torch.rand(len(ordinary_heads), generator=generator, device=device).mul_(high - low).add_(low)
    for h, logit in zip(ordinary_heads, weak_logit.tolist()):
        sink_key = kv_b[h, :nope, j_c] * c_sink
        q_b[h, :nope, j_q] += sink_key * (logit / (SOFTMAX_SCALE * q_feature * float(sink_key @ sink_key)))

    o_proj = torch.randn(hidden, heads * v_dim, generator=generator, device=device).mul_((heads * v_dim) ** -0.5)
    cos, sin = rope_tables(seq_len, rope, device)
    q_b_proj_weight = q_b.view(heads * qk, q_lora).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_b, kv_b
    weights = (q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight)
    topk_indices = select_keys(hidden_states, cos, sin, weights, marks, axes, generator)
    grad_out = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    token_sum = bool(torch.rand((), generator=generator, device=device) < 0.5)
    grad_out = grad_out.mul_(TOKEN_SUM_GRAD if token_sum else TOKEN_MEAN_GRAD).to(torch.bfloat16)
    return {
        "hidden_states": hidden_states, "cos": cos, "sin": sin, "topk_indices": topk_indices,
        "q_a_proj_weight": q_a_proj_weight, "q_a_layernorm_weight": q_norm, "q_b_proj_weight": q_b_proj_weight,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o_proj.to(torch.bfloat16), "grad_out": grad_out,
    }
