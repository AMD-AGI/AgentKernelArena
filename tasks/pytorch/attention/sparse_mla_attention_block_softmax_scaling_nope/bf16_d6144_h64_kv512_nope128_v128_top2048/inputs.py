"""Inputs of Mistral Large 4's sparse MLA attention block on a NoPE layer with its own latent KV
(MistralLarge4TextAttention over given top-k selections).

hidden_states is the input RMS norm's output. An ordinary token is normal, each channel scaled by exp(0.25 z), z
standard normal, normalized to unit mean square, with 4 random outlier channels that spike to 8 times the median scale
on a random 1 in 32 tokens each; its components along the special directions below are removed and it is scaled by 0.9;
then it gets a component of norm 3 along the shared direction u (the residual stream's mean) and a local part: 64
channels along orthonormal directions E carrying the causal moving average of normal noise over the last 4 tokens
(unit variance per channel), so a token shares three quarters of its local part with the previous token, half with
the one before and a quarter with the one before that. Special tokens are 0.9 sqrt(6144) times a direction plus 0.01
times an ordinary token: position 0 of every sequence (the sink) along b, and at two distinct random positions a top
marker along m1 and a second marker along m2; the first sequence's markers lie in [max(ceil(seq_len / 2), B),
seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, the other sequences' in
[max(64, min(256, seq_len / 4)), max(seq_len / 2, 80)). u, b, m1, m2 and E are orthonormal. Position 1 of every
sequence is a quiet token: the component of its hidden state in the row space of kv_a_proj_with_mqa_weight (bfloat16)
is scaled so that its latent's mean square is uniform on [0.1, 1] times the epsilon 1e-5 (before hidden_states is
rounded to bfloat16, which leaves it between about 0.3 and 1.3 times the epsilon).

Weights: kv_a_proj_with_mqa_weight is normal with standard deviation 6144^-0.5 except special rows: 64 latent channels
read E (unit weights), the latent channels J_C, J_1 and J_2 read b, m1 and m2, and the other rows are orthogonal to b,
m1, m2 and E, so a special token's normalized latent lies on its channel (about sqrt(512) times the norm weight there).
q_proj_weight is normal with standard deviation 1.5 / sqrt(6144), each head's rows times exp(0.2 z); kv_b_proj_weight
1 / sqrt(512); o_proj_weight 1 / sqrt(8192). kv_a_layernorm_weight is exp(0.3 z) except 2 at J_C, 4.3125 at J_1 and
3.984375 at J_2. Outside the special heads, a special channel's key and value columns of kv_b_proj_weight are divided
by its norm weight, so the special keys and values are ordinary there. Every token has about 3 along the feature
direction u + 3 / (0.9 sqrt(6144)) (b + m1 + m2), which the special heads' query rows read.

Softmax scaling: softmax_scaling_scale is uniform on [-0.04, 0.12] and softmax_scaling_bias on [0.75, 1.25] per head
(float64 draws rounded to bfloat16), except the 12 special heads' scale on [0, 0.12] and bias on [1, 1.25], so their
query factor f_h(s) = scale[h] log(s + 1) + bias[h] grows from bias[h] at position 0 to its largest at seq_len - 1.

Heads: each of the 64 heads has a unit direction d_h of its 128 query/key channels. Logits below are before the factor
unless stated.
- 4 sink heads: every key column but J_C's and every query row's component along d_h are removed, J_C's key column is
  d_h / 2 and the query rows get a multiple of d_h times the feature direction: every query's logit for the sink is
  uniform on [6, 10] per head; the sink's value there is a tenth of an ordinary one.
- 4 marker heads: the same with J_1's and J_2's key columns d_h, so the last query's logit (after its factor) for the
  top marker is about 112 and for the second about 103.5 (the norm weights' ratio), a query at s f_h(s) / f_h(seq_len
  - 1) times those, and J_C's key column -rho d_h, so row 0's logit for the sink (its only key) is about -90 and a
  query at s about -90 f_h(s) / f_h(0). The top marker's value is a tenth of an ordinary one, the second marker's
  ordinary.
- 4 local heads: 64 query/key channels read E and the key/value latent channels that carry E through one orthonormal
  [128, 64] block, scaled so that a token's logit for itself is about 8 on average (for the previous three tokens about
  3/4, 1/2 and 1/4 of that); the heads' other query and key columns are 0.3 times the usual.
- the other 52 heads: the query rows get a component along the head's sink key times the feature direction, so that
  every query's logit for the sink has an extra term uniform on [-2, 4] per head.

topk_indices stands in for the trained indexer: int32 [batch, seq_len, min(2048, seq_len)], each row a set in some
order. A query at position s < 2048 lists every position 0 .. min(2048, seq_len) - 1 (those after s are masked by
causality): ascending in rows with s mod 3 != 2, in a random order in the others. For s >= 2048, p[s, t] is the
block's attention weight of key t <= s averaged over the 64 heads (float64, dense causal attention on the drawn
inputs, the softmax scaling included), and the row holds the 2048 keys with the largest log p[s, t] + G[s, t], G
standard Gumbel noise (a sample without replacement in proportion to p), forced to include the sink, the diagonal s and
the markers before s unless the row's kind leaves them out: 40% of these rows (a float64 draw per row) keep all of
them, 20% leave out the sink, 20% leave out the diagonal and its three predecessors (rows from 2051 to seq_len - 65)
and 20% leave out the markers (row 2048, with 2049 keys to list 2048 of, keeps the earlier of two); each row in a
random order (stable sort of float64 draws).

block_inputs(..., quiet=False) leaves out the quiet token (the backward's generator).
"""
import math

import torch

SOFTMAX_SCALE = 128 ** -0.5
EPSILON = 1e-5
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
G_SINK, G_TOP, G_SECOND = 2.0, 4.3125, 3.984375  # kv_a_layernorm_weight at J_C, J_1, J_2 (exact in bfloat16)
SPECIAL_VALUE = 0.1
SCALE_RANGE, BIAS_RANGE = (-0.04, 0.12), (0.75, 1.25)  # softmax scaling of the ordinary heads
SPECIAL_SCALE_RANGE, SPECIAL_BIAS_RANGE = (0.0, 0.12), (1.0, 1.25)  # of the sink, marker and local heads
QUIET_POSITION, QUIET_RANGE = 1, (0.1, 1.0)  # latent mean square of the quiet token, in units of EPSILON
MARKER_LOW, MARKER_FIRST_TILE, MARKER_MIN_SPAN = 64, 256, 80
KIND_SHARES = (0.4, 0.2, 0.2, 0.2)  # rows s >= 2048: all forced; no sink; no diagonal run; no markers
LOCAL_FREE_RUN, LOCAL_FREE_TAIL = 4, 64
FORCED = 1.0e6
ROW_CHUNK, HEAD_CHUNK = 256, 16


def _rms_norm(x, weight):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON))


def softmax_factor(scale, bias, seq_len):
    """The query factor scale[h] * log(s + 1) + bias[h] in float64: [heads, seq_len]."""
    log_pos = torch.arange(1, seq_len + 1, device=scale.device, dtype=torch.float64).log()
    return scale.double()[:, None] * log_pos + bias.double()[:, None]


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
    top, second = (low + torch.randperm(high - low, generator=generator, device=device)[:2]).tolist()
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


def _quiet(states, kv_a, generator):
    """Scales the component of each sequence's token QUIET_POSITION in the row space of kv_a (bfloat16) so that its
    latent's mean square is a uniform draw from QUIET_RANGE times EPSILON (before rounding hidden_states)."""
    basis = torch.linalg.qr(kv_a.double().T)[0]
    low, high = QUIET_RANGE
    target = torch.rand(states.shape[0], generator=generator, device=states.device, dtype=torch.float64)
    target = target.mul_(high - low).add_(low).mul_(EPSILON)
    x = states[:, QUIET_POSITION].double()
    inside = (x @ basis) @ basis.T
    mean_square = (inside @ kv_a.double().T).square().mean(-1)
    states[:, QUIET_POSITION] = (x - inside + inside * (target / mean_square).sqrt()[:, None]).float()


def _queries_keys(x, factor, weights, heads, nope):
    """The block's scaled queries and keys of one sequence in float64: [heads, seq_len, nope] each."""
    q_proj, kv_a, kv_norm, kv_b = (w.double() for w in weights)
    seq_len = x.shape[0]
    query = (x @ q_proj.T).view(seq_len, heads, nope).transpose(0, 1) * factor[:, :, None]
    key = (_rms_norm(x @ kv_a.T, kv_norm) @ kv_b.T).view(seq_len, heads, -1)[..., :nope].transpose(0, 1)
    return query.contiguous(), key.contiguous()


def _shuffled(rows, generator):
    """Each row of rows in a random order: a stable sort of float64 draws."""
    keys = torch.rand(rows.shape, generator=generator, device=rows.device, dtype=torch.float64)
    return rows.gather(-1, keys.argsort(dim=-1, stable=True))


def select_keys(hidden_states, factor, weights, marks, axes, generator):
    """topk_indices: the stand-in indexer's selections (see the module docstring)."""
    batch, seq_len = hidden_states.shape[:2]
    topk = min(axes["index_topk"], seq_len)
    heads, nope = axes["num_heads"], axes["qk_nope_head_dim"]
    device = hidden_states.device
    out = torch.empty(batch, seq_len, topk, dtype=torch.int32, device=device)
    dense = torch.arange(topk, dtype=torch.int32, device=device).expand(topk, topk)
    reordered = torch.arange(topk, device=device) % 3 == 2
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
        query, key = _queries_keys(hidden_states[b].double(), factor, weights, heads, nope)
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
            # Row 2048 lists 2048 of its 2049 keys: leaving out two markers, it keeps the earlier one.
            score = torch.where(left_out, -FORCED - column.double(), score)
            score.masked_fill_(future, -math.inf)
            chosen = score.topk(topk, dim=-1).indices.to(torch.int32)
            out[b, start:stop] = _shuffled(chosen, generator)
            del mass, score, chosen, forced, left_out, future
        del query, key
    return out


def _uniform(count, bounds, generator, device):
    low, high = bounds
    return torch.rand(count, generator=generator, device=device, dtype=torch.float64).mul_(high - low).add_(low)


def block_inputs(case, generator, device, quiet):
    """Every input of the block, and its head roles and special positions for the backward's generator."""
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_lora = axes["num_heads"], axes["kv_lora_rank"]
    nope, v_dim = axes["qk_nope_head_dim"], axes["v_head_dim"]

    marks = [marker_positions(seq_len, b == 0, generator, device) for b in range(batch)]
    states, directions = _hidden_states(batch, seq_len, hidden, marks, generator, device)
    shared, sink_dir, top_dir, second_dir, local = (directions[0], directions[1], directions[2], directions[3],
                                                    directions[4:])

    # Latent channels J_C, J_1, J_2 and the local channels read b, m1, m2 and E; the other rows are orthogonal to them.
    kv_channels = torch.randperm(kv_lora, generator=generator, device=device)[:3 + LOCAL_DIM]
    j_c, j_1, j_2 = kv_channels[:3].tolist()
    kv_local = kv_channels[3:]
    kv_a = torch.randn(kv_lora, hidden, generator=generator, device=device).mul_(hidden ** -0.5)
    kv_a -= (kv_a @ directions[1:].T) @ directions[1:]
    kv_a[kv_local] = local
    kv_a[j_c], kv_a[j_1], kv_a[j_2] = sink_dir, top_dir, second_dir
    kv_a_proj_with_mqa_weight = kv_a.to(torch.bfloat16)
    del kv_a
    if quiet:
        _quiet(states, kv_a_proj_with_mqa_weight, generator)
    hidden_states = states.to(torch.bfloat16)
    del states
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_()
    kv_norm[j_c], kv_norm[j_1], kv_norm[j_2] = G_SINK, G_TOP, G_SECOND
    kv_norm = kv_norm.to(torch.bfloat16)

    # Every token has about SHARED_NORM along feature (ordinary ones through u, special ones through their direction).
    special_norm = RANDOM_SCALE * hidden ** 0.5
    feature = shared + SHARED_NORM / special_norm * (sink_dir + top_dir + second_dir)
    x = hidden_states.view(-1, hidden).float()
    q_feature = float((x @ feature).mean())
    latent_c = _rms_norm(x @ kv_a_proj_with_mqa_weight.float().T, kv_norm.float())
    local_product = float(((x @ local.T) * latent_c[:, kv_local]).sum(-1).mean())
    specials = latent_c.view(batch, seq_len, kv_lora)
    c_sink = float(specials[:, 0, j_c].mean())
    c_top = float(torch.stack([specials[b, marks[b][0], j_1] for b in range(batch)]).mean())
    del x, latent_c, specials

    order = torch.randperm(heads, generator=generator, device=device).tolist()
    sink_heads = order[:SINK_HEADS]
    marker_heads = order[SINK_HEADS:SINK_HEADS + MARKER_HEADS]
    local_heads = order[SINK_HEADS + MARKER_HEADS:SINK_HEADS + MARKER_HEADS + LOCAL_HEADS]
    ordinary_heads = order[SINK_HEADS + MARKER_HEADS + LOCAL_HEADS:]
    scale = _uniform(heads, SCALE_RANGE, generator, device)
    bias = _uniform(heads, BIAS_RANGE, generator, device)
    special = torch.tensor(sink_heads + marker_heads + local_heads, device=device)
    scale[special] = _uniform(len(special), SPECIAL_SCALE_RANGE, generator, device)
    bias[special] = _uniform(len(special), SPECIAL_BIAS_RANGE, generator, device)
    softmax_scaling_scale, softmax_scaling_bias = scale.to(torch.bfloat16), bias.to(torch.bfloat16)
    factor = softmax_factor(softmax_scaling_scale, softmax_scaling_bias, seq_len)
    first, last = factor[:, 0].tolist(), factor[:, -1].tolist()  # a special head's smallest and largest factor
    q_proj = torch.randn(heads, nope, hidden, generator=generator, device=device).mul_(Q_GAIN * hidden ** -0.5)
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
        q_proj[h] -= d[:, None] * (d @ q_proj[h])[None]
        kv_b[h, :nope] -= d[:, None] * (d @ kv_b[h, :nope])[None]
    sink_logit = _uniform(SINK_HEADS, SINK_LOGIT, generator, device).tolist()
    for h, logit in zip(sink_heads, sink_logit):
        kv_b[h, :nope, j_c] = direction[h] / G_SINK
        q_proj[h] += torch.outer(direction[h] * (logit / (SOFTMAX_SCALE * q_feature * c_sink / G_SINK)), feature)
        kv_b[h, nope:, j_c] *= SPECIAL_VALUE
    for h in marker_heads:
        # TOP_LOGIT at the last position, where the head's factor is largest; MARKER_HEAD_SINK_LOGIT at position 0.
        top_gain = TOP_LOGIT / (SOFTMAX_SCALE * q_feature * c_top * last[h])
        rho = -MARKER_HEAD_SINK_LOGIT / (SOFTMAX_SCALE * q_feature * top_gain * c_sink * first[h])
        kv_b[h, :nope, j_1] = direction[h]
        kv_b[h, :nope, j_2] = direction[h]
        kv_b[h, :nope, j_c] = -rho * direction[h]
        q_proj[h] += torch.outer(top_gain * direction[h], feature)
        kv_b[h, nope:, j_1] *= SPECIAL_VALUE
    local_gain = (LOCAL_LOGIT / (SOFTMAX_SCALE * local_product)) ** 0.5
    for h in local_heads:
        block = torch.linalg.qr(torch.randn(nope, LOCAL_DIM, generator=generator, device=device))[0]
        q_proj[h] *= LOCAL_OTHER
        kv_b[h, :nope] *= LOCAL_OTHER
        q_proj[h] += local_gain * block @ local
        kv_b[h, :nope, kv_local] = local_gain * block
    weak_logit = _uniform(len(ordinary_heads), WEAK_SINK_LOGIT, generator, device).tolist()
    for h, logit in zip(ordinary_heads, weak_logit):
        sink_key = kv_b[h, :nope, j_c] * c_sink
        q_proj[h] += torch.outer(sink_key * (logit / (SOFTMAX_SCALE * q_feature * float(sink_key @ sink_key))),
                                 feature)

    o_proj = torch.randn(hidden, heads * v_dim, generator=generator, device=device).mul_((heads * v_dim) ** -0.5)
    q_proj_weight = q_proj.view(heads * nope, hidden).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_proj, kv_b
    weights = (q_proj_weight, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight)
    topk_indices = select_keys(hidden_states, factor, weights, marks, axes, generator)
    inputs = {
        "hidden_states": hidden_states, "topk_indices": topk_indices, "q_proj_weight": q_proj_weight,
        "softmax_scaling_scale": softmax_scaling_scale, "softmax_scaling_bias": softmax_scaling_bias,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o_proj.to(torch.bfloat16),
    }
    roles = {"sink_heads": sink_heads, "marker_heads": marker_heads, "local_heads": local_heads, "marks": marks,
             "channels": (j_c, j_1, j_2)}
    return inputs, roles


def make_inputs(case, inputs, generator, device):
    return block_inputs(case, generator, device, quiet=True)[0]
