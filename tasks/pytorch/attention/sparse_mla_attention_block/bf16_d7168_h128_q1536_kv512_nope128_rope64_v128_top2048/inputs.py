"""Inputs of DeepSeek-V3.2's sparse MLA attention block (DeepseekV32Attention over given indexer selections).

hidden_states is the input RMS norm's output: per token, h = z + 0.7 m with z standard normal and m a standard normal
vector shared by every token (the residual stream's mean), divided by its RMS and multiplied per channel by
exp(0.5 g), g standard normal, except 4 random outlier channels at 16 times the median scale; the channel scales have
unit mean square. The first token of every sequence is a BOS token: its h also carries 10 e, e a fixed standard normal
vector, so 98.5% of its energy lies along one direction, as with a token's massive activations.

Weights are normal with standard deviation 1/sqrt(fan_in), so projections are O(1); the RMS-norm weights are
exp(0.3 g), and each head's query rows (q_b_proj) are scaled by exp(0.25 g). Engineered features, as in trained models:

- Sinks. One q_a_proj row (latent channel J_Q) lies along the shared direction, so that channel is about 3 for every
  token, and the other rows are orthogonal to it. One kv_a_proj_with_mqa row (latent channel J_C) lies along the BOS
  direction, and the other 512 latent rows are orthogonal to every sequence's BOS state. Per head, column J_C of the
  key rows of kv_b_proj is a unit vector u_h, the other columns orthogonal to it, and column J_Q of the nope query rows
  is gamma_h u_h: every query gives its sequence's BOS key an extra logit of about L_h, uniform in [-2, 12] in 124
  heads and 100 in 4 random heads, where a softmax without the running-maximum subtraction overflows float32.
- Local heads. k_rot's 64 rows are the q_a_proj rows of 64 random latent channels R_Q other than J_Q, and in the 16
  ordinary heads with the weakest sinks the rotary query rows read channels R_Q alone, scaled so that the rotary query
  is a multiple of the token's own k_rot before the rotation, with a logit on its own key of 14 on average. A query's
  logit on its own key then exceeds its row's mean by 11 to 14 on average in those heads: where the row lists it,
  that key takes most of the head's attention, and a kernel that loses or adds the diagonal key changes the output.
- Marker and reader. In the first sequence, a marker token at a position drawn uniformly in [max(ceil(seq_len / 2), B),
  seq_len - 1), B the largest power of two from 64 with B + 3 <= seq_len, gains the smallest change of its hidden
  state that makes its kv latent -3 along channel J_C alone and leaves its query latent and k_rot unchanged: its key's
  nope part and its value are the BOS key's negated. The sequence's last token, the reader, is changed the same way
  (its kv latent and k_rot unchanged) so that, in the ordinary head with the weakest sink after the 16 local heads, its
  logit on the marker is 200: the largest logit of the draw lies past the first half and the first B keys, so a
  maximum over a prefix of the keys (the first 64 to 1024, the first half) or a softmax shift frozen after a first
  block overflows. Its query latent keeps its channels J_Q and R_Q and its RMS. Column J_R of that head's nope query
  rows (the query latent channel other than J_Q whose norm weight is nearest, in ratio, the lower median) gains a
  multiple of u_h, so that the reader needs 25 of its normalized latent's norm sqrt(1536) along one direction; every
  other query has its own random component there, which moves that head's BOS and marker logits from query to query.

cos and sin are DeepseekV32RotaryEmbedding's tables for positions 0..seq_len-1 (YaRN, factor 40, original 4096
positions, beta 32/1, attention factor 1): float32, rounded to bfloat16, as the model computes them once per step.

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
random numbers take their place in the stream before the marker and reader, which are drawn after every other input.
"""
import math

import torch

SHARED = 0.7
BOS_WEIGHT = 10.0
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SPREAD = 0.3
HEAD_SPREAD = 0.25
Q_FEATURE = 3.0
C_FEATURE = 10.0
SINK_LOW, SINK_HIGH = -2.0, 12.0
EXTREME_HEADS = 4
EXTREME_SINK = 100.0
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

MARKER_LATENT = 3.0   # the marker's kv latent: -MARKER_LATENT along channel J_C (an ordinary channel's RMS is about 1)
MARKER_LOGIT = 200.0  # the reader's logit on the marker in the marker head
MARKER_READ = 25.0    # the reader's normalized query latent (norm sqrt(1536)) along the marker head's read direction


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


def marker_token(hidden_states, weights, j_c, axes, generator):
    """The first sequence's marker: a position past the first half and past the largest power-of-two block B >= 64
    with B + 3 <= seq_len, drawn here, whose kv latent becomes -MARKER_LATENT along channel J_C alone by the smallest
    change of its hidden state that leaves its query latent and k_rot unchanged."""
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
    target = torch.zeros_like(latent)
    target[j_c] = -MARKER_LATENT
    # k_rot's rows are query latent rows, which the query latent's constraint holds
    change = torch.cat((torch.zeros(q_a.shape[0], dtype=torch.float64, device=q_a.device), target - latent))
    reach = torch.cat((q_a, kv_a[:kv_lora]))
    step = torch.cholesky_solve(change[:, None], torch.linalg.cholesky(reach @ reach.T))[:, 0]
    hidden_states[0, position] = (token + step @ reach).to(torch.bfloat16)
    return position


def marker_reader(hidden_states, weights, sink, direction, j_q, r_q, c_feature, axes):
    """The first sequence's last token reads the marker in one head (see the module docstring)."""
    q_a, q_norm, q_b_proj_weight, kv_a = weights[0].double(), weights[1].double(), weights[2], weights[3].double()
    heads, nope, rope = axes["num_heads"], axes["qk_nope_head_dim"], axes["qk_rope_head_dim"]
    q_lora = q_a.shape[0]
    order = sink.argsort(stable=True)
    head = int(order[LOCAL_HEADS])  # the weakest sink of the heads that are not local
    u = direction[head].double()
    # Column J_R of the head's nope query rows (the first query latent channel but J_Q whose norm weight is nearest,
    # in ratio, the lower median weight) gains a component along u_h, so that the head's u_h component, per unit of
    # the normalized query latent, reads goal / MARKER_READ along its direction.
    spread = (q_norm.log() - q_norm.log().median()).abs()
    j_r = int(spread.masked_fill(torch.arange(q_lora, device=q_norm.device) == j_q, math.inf).argmin())
    q_b = q_b_proj_weight.view(heads, nope + rope, q_lora)
    read = (u @ q_b[head, :nope].double()) * q_norm
    # The reader's u_h component; the marker's key reads -c_feature along u_h.
    goal = torch.tensor(-MARKER_LOGIT / (SOFTMAX_SCALE * c_feature), dtype=torch.float64, device=q_a.device)
    rest = read.square().sum() - read[j_r].square()
    gain = (((goal / MARKER_READ) ** 2 - rest).clamp(min=0).sqrt() - read[j_r]) / q_norm[j_r]
    q_b[head, :nope, j_r] = (q_b[head, :nope, j_r].double() + gain * u).to(torch.bfloat16)
    read = (u @ q_b[head, :nope].double()) * q_norm
    # The token's normalized query latent: that component set to goal, channels J_Q and R_Q (k_rot's) kept, the
    # rest of its direction scaled to keep its RMS; its kv latent unchanged.
    kept = torch.cat((torch.tensor([j_q], device=q_a.device), r_q))
    rows = torch.cat((torch.nn.functional.one_hot(kept, q_lora).double(), read[None]))
    token = hidden_states[0, -1].double()
    latent = q_a @ token
    rms = latent.square().mean().add(EPSILON).sqrt()
    w0 = latent / rms
    target = torch.cat((rows[:-1] @ w0, goal.reshape(1)))
    gram = torch.linalg.cholesky(rows @ rows.T)
    fixed = torch.cholesky_solve(target[:, None], gram)[:, 0] @ rows
    free = w0 - torch.cholesky_solve((rows @ w0)[:, None], gram)[:, 0] @ rows
    shrink = ((w0.square().sum() - fixed.square().sum()).clamp(min=0) / free.square().sum()).sqrt()
    kv_lora = axes["kv_lora_rank"]
    reach = torch.cat((q_a, kv_a[:kv_lora]))
    change = torch.cat((rms * (fixed + shrink * free - w0),
                        torch.zeros(kv_lora, dtype=torch.float64, device=q_a.device)))
    step = torch.cholesky_solve(change[:, None], torch.linalg.cholesky(reach @ reach.T))[:, 0]
    hidden_states[0, -1] = (token + step @ reach).to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, q_lora, kv_lora = axes["num_heads"], axes["q_lora_rank"], axes["kv_lora_rank"]
    nope, rope, v_dim = axes["qk_nope_head_dim"], axes["qk_rope_head_dim"], axes["v_head_dim"]
    qk = nope + rope

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = torch.randn(hidden, generator=generator, device=device)
    bos = torch.randn(hidden, generator=generator, device=device)
    states = torch.randn(batch, seq_len, hidden, generator=generator, device=device)
    states.add_(shared, alpha=SHARED)
    states[:, 0].add_(bos, alpha=BOS_WEIGHT)
    states.mul_(states.square().mean(-1, keepdim=True).rsqrt_()).mul_(scale)
    hidden_states = states.to(torch.bfloat16)
    del states
    shared_dir = shared * scale
    shared_dir /= shared_dir.norm()
    bos_dir = bos * scale
    bos_dir /= bos_dir.norm()

    q_a = _normal((q_lora, hidden), hidden ** -0.5, generator, device)
    kv_a = _normal((kv_lora + rope, hidden), hidden ** -0.5, generator, device)
    j_q = int(torch.randint(0, q_lora, (1,), generator=generator, device=device))
    j_c = int(torch.randint(0, kv_lora, (1,), generator=generator, device=device))
    x = hidden_states.view(-1, hidden).float()
    q_a -= (q_a @ shared_dir)[:, None] * shared_dir  # no query latent channel but J_Q reads the shared direction
    q_a[j_q] = shared_dir * (Q_FEATURE / float((x @ shared_dir).mean()))
    # k_rot's 64 rows are the query latent rows of 64 random channels R_Q other than J_Q: the local heads read them.
    r_q = torch.randperm(q_lora - 1, generator=generator, device=device)[:rope]
    r_q += (r_q >= j_q).long()
    kv_a[kv_lora:] = q_a[r_q]
    # No latent channel but J_C reads the BOS tokens: the other latent rows are orthogonal to every sequence's BOS
    # state. The k_rot rows keep their random response, so the BOS key has an ordinary rotary part.
    bos_states = hidden_states[:, 0].float()
    for i in range(batch):  # Gram-Schmidt
        bos_states[i] -= (bos_states[:i] @ bos_states[i]) @ bos_states[:i]
        bos_states[i] /= bos_states[i].norm()
    kv_a[:kv_lora] -= (kv_a[:kv_lora] @ bos_states.T) @ bos_states
    kv_a[j_c] = bos_dir * (C_FEATURE / float((hidden_states[:, 0].float() @ bos_dir).mean()))
    q_a_proj_weight, kv_a_proj_with_mqa_weight = q_a.to(torch.bfloat16), kv_a.to(torch.bfloat16)
    q_norm = torch.randn(q_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().to(torch.bfloat16)
    kv_norm = torch.randn(kv_lora, generator=generator, device=device).mul_(NORM_SPREAD).exp_().to(torch.bfloat16)

    # The two sink features as the bfloat16 module sees them: q_a_layernorm's output in channel J_Q (mean over all
    # tokens) and kv_a_layernorm's output in channel J_C (mean over the BOS tokens).
    latent_q = x @ q_a_proj_weight.float().T
    inverse_rms = latent_q.square().mean(-1).add(1e-6).rsqrt()
    q_feature = float((latent_q[:, j_q] * inverse_rms).mean()) * float(q_norm[j_q])
    own = float((latent_q[:, r_q].square().sum(-1) * inverse_rms).mean())  # k_rot . normalized latent in R_Q
    del latent_q
    latent_c = x @ kv_a_proj_with_mqa_weight[:kv_lora].float().T
    del x
    latent_c *= latent_c.square().mean(-1, keepdim=True).add_(1e-6).rsqrt_() * kv_norm.float()
    is_bos = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    is_bos[:, 0] = True
    is_bos = is_bos.view(-1)
    c_feature = float(latent_c[is_bos, j_c].mean())
    del latent_c

    sink = torch.rand(heads, generator=generator, device=device).mul_(SINK_HIGH - SINK_LOW).add_(SINK_LOW)
    sink[torch.randperm(heads, generator=generator, device=device)[:EXTREME_HEADS]] = EXTREME_SINK
    direction = torch.randn(heads, nope, generator=generator, device=device)
    direction /= direction.norm(dim=-1, keepdim=True)
    gamma = sink / (SOFTMAX_SCALE * q_feature * c_feature)

    q_b = _normal((heads, qk, q_lora), q_lora ** -0.5, generator, device)
    q_b.mul_(torch.randn(heads, 1, 1, generator=generator, device=device).mul_(HEAD_SPREAD).exp_())
    q_b[:, :nope, j_q] = gamma[:, None] * direction  # the only common component of the nope queries
    # The local heads' rotary query is k_rot's own (before the rotation) times LOCAL_LOGIT / (scale x own).
    local = sink.argsort(stable=True)[:LOCAL_HEADS]
    q_b[local, nope:] = 0.0
    q_b[local[:, None], nope + torch.arange(rope, device=device), r_q] = (
        LOCAL_LOGIT / (SOFTMAX_SCALE * own) / q_norm[r_q].float())
    kv_b = _normal((heads, nope + v_dim, kv_lora), kv_lora ** -0.5, generator, device)
    keys = kv_b[:, :nope]  # every key column orthogonal to u_h but J_C's, which is u_h: only J_C reaches the sink query
    keys -= direction[:, :, None] * (direction[:, None, :] @ keys)
    keys[:, :, j_c] = direction
    o = _normal((hidden, heads * v_dim), (heads * v_dim) ** -0.5, generator, device)
    cos, sin = rope_tables(seq_len, rope, device)
    q_b_proj_weight = q_b.view(heads * qk, q_lora).to(torch.bfloat16)
    kv_b_proj_weight = kv_b.view(heads * (nope + v_dim), kv_lora).to(torch.bfloat16)
    del q_b, kv_b
    weights = (q_a_proj_weight, q_norm, q_b_proj_weight, kv_a_proj_with_mqa_weight, kv_norm, kv_b_proj_weight)
    selection_numbers = generator.get_state()
    select_keys(hidden_states, cos, sin, weights, axes, generator, compute=False)  # their place in the stream
    # Drawn after every other input: the first sequence's marker.
    marker_token(hidden_states, weights, j_c, axes, generator)
    marker_reader(hidden_states, weights, sink, direction, j_q, r_q, c_feature, axes)
    # The selections from the final inputs, with the random numbers drawn in their place above.
    replay = torch.Generator(device=device)
    replay.set_state(selection_numbers)
    topk_indices = select_keys(hidden_states, cos, sin, weights, axes, replay)
    return {
        "hidden_states": hidden_states, "cos": cos, "sin": sin, "topk_indices": topk_indices,
        "q_a_proj_weight": q_a_proj_weight, "q_a_layernorm_weight": q_norm, "q_b_proj_weight": q_b_proj_weight,
        "kv_a_proj_with_mqa_weight": kv_a_proj_with_mqa_weight, "kv_a_layernorm_weight": kv_norm,
        "kv_b_proj_weight": kv_b_proj_weight, "o_proj_weight": o.to(torch.bfloat16),
    }
