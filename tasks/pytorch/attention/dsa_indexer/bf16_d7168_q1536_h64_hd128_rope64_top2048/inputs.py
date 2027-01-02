"""Inputs of DeepSeek-V3.2's sparse-attention indexer (DeepseekV32Indexer) in a training step.

topk_indices is compared exactly, so the inputs are built so that every query's selection is clear of rounding (see
Selection below), while it still depends on every part of the computation. Logits below are q . k of one head before the
128^-0.5 scale.

Keys. Every token has one of TOPICS topics, and the topics cluster along the sequence. Every sequence opens with a sink
run of SINK_TOPIC (SINK_RANGE tokens, uniform; no other token has that topic). After it, runs of one topic alternate
with mixed segments: a run's topic is one of the RUN_TOPICS run topics (shares exp(RUN_SHARE_SPREAD u), u uniform) and
its length lognormal (median RUN_MEDIAN, log standard deviation RUN_SPREAD); the mixed segment after it is MIXED_RATIO
times as long, times exp(MIXED_SPREAD z), and its tokens take the other topics one by one (shares exp(SHARE_SPREAD u));
lengths are rounded and clamped to SEGMENT_RANGE. A token's own run is the last run that started at or before it (its
segment if that is a run). Before k_norm_weight and k_norm_bias, a token's normalized key (norm sqrt(128)) is a random
vector in the 64 rotated channels and TOPIC_NORM e_topic + COMMON_NORM e_common + SPARE_NORM noise in the other 64, all
those directions orthonormal and zero-mean there. wk_weight @ x is that vector plus a per-token constant (standard
normal), times a per-token exp(KEY_SCALE_SPREAD z): the LayerNorm removes both. The unrotated part of k_norm_bias is
orthogonal to the topic directions the queries read (e_topic / k_norm_weight) and has COMMON_BIAS along e_common /
k_norm_weight, so it moves every head's gate by the same amount for every key.

hidden_states is a post-norm activation (normal, channel scales exp(0.5 z), OUTLIER_CHANNELS channels at 16 times the
median scale), moved within the row space of [wk_weight; weights_proj_weight] so that wk_weight @ x is the key above and
weights_proj_weight @ x / 8 the head weights: exp(0.3 z) in magnitude, SHARP_WEIGHT times that for SHARP_HEADS ladder
heads whose queries are 1 / SHARP_WEIGHT times larger, so that their share of a score is ordinary.

Queries. q_resid holds chosen-, boundary- and penalized-topic indicators, an offset channel, rotary content and
background channels, and a random permutation of its channels (wq_b_weight's columns permuted alike, q unchanged)
spreads them over all q_lora channels. wq_b_weight maps them so that the topic heads give a key of a chosen topic the
logit FULL_LOGIT a_h and every other key about -TOPIC_OFFSET a_h; the PENALTY_HEADS penalty heads (negative weights)
give a key of a penalized topic PENALTY_LOGIT a_h and every other key about -PENALTY_OFFSET a_h; and the LADDER_HEADS
ladder heads give a key of the boundary topic LADDER_BIAS + r and every other key about -LADDER_OFFSET + r, r being the
head's rotary product (standard deviation ROPE_STD), a pseudo-random function of the query, the key and their distance.
The BACKGROUND_HEADS background heads, with positive weights in every query, give every key BACKGROUND_LOGIT plus such a
product with standard deviation BACKGROUND_STD (their unstructured wq_b entries are BACKGROUND_QUIET times the other
heads'): every key gets a small relu'd score from them, so the keys a query leaves out score a dense background below
the selected ones.

Selection. For a query at position s >= 2048, topics are taken while their keys among 0 .. s fit below 2048: first the
query's own topic (so the query selects its own key, the last causal one; where no plan then exists, as when a topic the
query cannot leave out fills most of the 2048, the own topic only keeps its place in the order below), then every topic
with more than PARTIAL_MAX keys and at least as many as the query leaves out (it cannot be left out), then, each in its
share of the queries, the query's own run's topic (OWN_RUN: a recent window behind the query), the previous run's
(PREVIOUS_RUN) and the sink topic (SINK_ROWS: the first blocks), then the other topics with more than PARTIAL_MAX keys
and then the rest, each group in random order. The boundary topic is the smallest topic left out that can supply the
remainder m and keep a key out. The query's keys are then all keys of the included topics and the m best of the boundary
topic's, ranked by the ladder heads, so a query's selection fills some blocks of keys and leaves others nearly empty. In
a share NEGATIVE_ROWS of the queries (and, at position index_topk, the query of every sequence with an odd index
counting from 0, of no other) the selection ends among negative scores: every ladder head has a negative weight, a share
ZERO_TOPICS of the included topics is left unmarked (their keys score only the background) and every other topic but the
boundary one is penalized. In float64 every selected key's score must exceed every left-out key's by TOLERANCE (tau_a +
tau_b), where tau is 128^-0.5 |k| times the sum of |w_h| |q_h| over the heads whose logit for that key is positive or
within LIVE_BAND |q_h| |k| of 0; a row that falls short gets new rotary content, and every REPLAN_EVERY tries a new
plan.

Cases whose id ends in _deep multiply weights_proj_weight by DEEP_SCALE: every score scales by it, so the selection and
its margin are unchanged while the scores reach further below 0.

cos and sin are DeepseekV32RotaryEmbedding's tables (YaRN, factor 40, original 4096 positions, beta 32/1, attention
factor 1): float32, rounded to bfloat16, as the model computes them once per step."""
import math

import torch

TOPICS = 48              # key topics: orthonormal directions in the key's last 64 (unrotated) channels
SINK_TOPIC = 0           # the topic of every sequence's first tokens, and of no other token
SINK_RANGE = (128, 384)  # tokens of a sequence's sink run (uniform)
RUN_TOPICS = 23          # topics 1 .. RUN_TOPICS come in runs; the others are drawn token by token
RUN_MEDIAN = 160.0       # after the sink run, runs of one topic (lognormal lengths) alternate with mixed segments
RUN_SPREAD = 0.8         # log standard deviation of a run's length
MIXED_RATIO = 0.6        # a mixed segment's length over its run's, times exp(MIXED_SPREAD z); its tokens take
MIXED_SPREAD = 0.3       # topics drawn one by one
SEGMENT_RANGE = (16, 1024)
OWN_RUN = 0.8            # share of scored queries whose plan takes their own run's topic first
PREVIOUS_RUN = 0.5       # ... the previous run's topic
SINK_ROWS = 0.75         # ... the sink topic
TOPIC_NORM = 6.0         # norm of a key's topic component (a normalized key has norm sqrt(128))
COMMON_NORM = 6.0        # norm of the component every key shares (along one more direction)
SPARE_NORM = 2.0         # key noise in the remaining unrotated directions
SHARE_SPREAD = 5.0       # topic shares exp(SHARE_SPREAD * u), u uniform in [0, 1), of the token-by-token topics
RUN_SHARE_SPREAD = 2.0   # ... and of the run topics
KEY_SCALE_SPREAD = 0.3   # per-token scale of wk @ x before the LayerNorm
KEY_MEAN = 1.0           # per-token mean of wk @ x (times its scale), which the LayerNorm removes
GAMMA_SPREAD = 0.4
BETA_STD = 1.0
LADDER_HEADS = 32        # heads whose rotary content orders the boundary topic's keys
PENALTY_HEADS = 4        # heads with negative weights that push penalized topics' keys far down
BACKGROUND_HEADS = 8     # heads with positive weights that give every key a small relu'd logit
BACKGROUND_LOGIT = 0.35  # their mean logit for every key
BACKGROUND_STD = 0.15    # and its standard deviation (rotary product)
BACKGROUND_QUIET = 0.25  # the background heads' unstructured wq_b entries, relative to BACKGROUND
NEGATIVE_LADDER = 6      # ladder heads with negative weights (in a query whose selection ends above 0)
NEGATIVE_TOPIC = 2       # topic heads with negative weights
SHARP_HEADS = 4          # ladder heads whose weights are SHARP_WEIGHT times smaller and queries as much larger
SHARP_WEIGHT = 0.02
NEGATIVE_ROWS = 0.25     # share of queries past index_topk whose selection ends among negative scores
ZERO_TOPICS = 0.5        # share of such a query's included topics left unmarked (only the background)
PENALTY_LOGIT = 40.0     # a penalty head's logit for a key of a penalized topic (times a_h)
PENALTY_OFFSET = 12.0    # ... and minus this for every other key, far from the relu's kink
COMMON_BIAS = 0.4        # k_norm_bias . (e_common / k_norm_weight) in the unrotated channels
TOPIC_SPREAD = 0.3       # per-head scale of the topic heads
FULL_LOGIT = 6.0         # a topic head's logit for a key of a chosen topic (times the head's scale a_h)
TOPIC_OFFSET = 4.0       # ... and minus this for every other key
LADDER_OFFSET = 7.5      # a ladder head's logit offset for keys outside the boundary topic
LADDER_BIAS = 0.25       # a ladder head's mean logit for keys of the boundary topic, with the bias's shift
ROPE_STD = 2.0           # standard deviation of a ladder head's rotary query-key product
JITTER = 0.03            # noise on the indicator channels of q_resid
BACKGROUND = 0.03        # standard deviation of the unstructured wq_b entries, times sqrt(q_lora)
WEIGHT_SPREAD = 0.3
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
PARTIAL_MIN, PARTIAL_MAX = 2, 10
PLAN_TRIES = 32
PLAN_WIDENINGS = 6
TOLERANCE = 4.0e-3
LIVE_BAND = 1.0e-3        # a logit this close to 0 (times |q_h| |k|) counts as passing the relu for the margin
MAX_REDRAWS = 400
REPLAN_EVERY = 20
ROW_CHUNK = 256
TOKEN_CHUNK = 16384
DEEP_SCALE = 32768.0     # weights_proj_weight's factor in the _deep cases (a power of two: the selection is unchanged)

ROPE_THETA = 10000.0
YARN_FACTOR = 40
YARN_ORIGINAL = 4096
YARN_BETA_FAST, YARN_BETA_SLOW = 32, 1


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


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def _keys(x, wk, gamma, beta, cos, sin, rope):
    """The indexer keys of one sequence in float64 (LayerNorm, then the half-split rotation of the first channels)."""
    k = torch.nn.functional.layer_norm(x @ wk.T, (wk.shape[0],), gamma, beta, 1e-6)
    return torch.cat((_rotate(k[:, :rope], cos, sin), k[:, rope:]), dim=-1)


def _queries(q_resid, wq, cos, sin, heads, rope):
    q = (q_resid @ wq.T).view(q_resid.shape[0], heads, -1)
    return torch.cat((_rotate(q[..., :rope], cos[:, None], sin[:, None]), q[..., rope:]), dim=-1)


def _scores(q, k, w, rows):
    """index_scores of the given query rows against all keys, future keys at -inf: [len(rows), keys]."""
    head_dim = q.shape[-1]
    s = torch.einsum("rhd,td->rht", q, k).mul_(head_dim ** -0.5).relu_()
    out = torch.einsum("rh,rht->rt", w, s)
    future = torch.arange(k.shape[0], device=k.device)[None, :] > rows[:, None]
    return out.masked_fill_(future, float("-inf"))


def error_scales(q, k, w):
    """For every key: the sum of |w_h| |q_h| |k| / sqrt(head_dim) over the heads whose logit passes the relu or lies
    within LIVE_BAND |q_h| |k| of it (a rounding could carry it over): [rows, keys]."""
    pre = torch.einsum("rhd,td->rht", q, k)
    band = q.norm(dim=-1)[..., None] * k.norm(dim=-1)[None, None, :]
    live = (pre > -LIVE_BAND * band).to(q.dtype)
    return torch.einsum("rh,rht->rt", w.abs() * q.norm(dim=-1), live) * k.norm(dim=-1) * q.shape[-1] ** -0.5


def _plan(counts, first, target, generator, device):
    """Per row: the chosen topics and the boundary topic, from the prefix counts [rows, topics].

    Topics are taken in random order while their keys fit below target: first every topic with more than PARTIAL_MAX
    keys and at least as many as the row leaves out, then those first marks (entries below -1, in increasing order),
    then topics with more than PARTIAL_MAX keys before the others. The boundary topic is then the smallest topic left
    out that can supply the remainder and still keep a key out. A row whose boundary topic would have more than
    PARTIAL_MAX keys tries another order; after PLAN_TRIES orders the cap doubles.
    """
    rows, topics = counts.shape
    spare = counts.sum(dim=-1, keepdim=True) - target                  # keys a row leaves out
    first = first - 8.0 * ((counts >= spare) & (counts > PARTIAL_MAX)).double()
    chosen = torch.zeros(rows, topics, dtype=torch.bool, device=device)
    boundary = torch.zeros(rows, dtype=torch.long, device=device)
    done = torch.zeros(rows, dtype=torch.bool, device=device)
    for attempt in range(PLAN_TRIES * PLAN_WIDENINGS):
        todo = (~done).nonzero().flatten()
        if todo.numel() == 0:
            break
        cap = PARTIAL_MAX * 2 ** (attempt // PLAN_TRIES)
        c = counts[todo]
        keys = torch.rand(todo.numel(), topics, generator=generator, device=device, dtype=torch.float64)
        order = (keys + first[todo] - (c > PARTIAL_MAX).double()).argsort(dim=-1, stable=True)
        cum = torch.zeros(todo.numel(), dtype=torch.long, device=device)
        full = torch.zeros(todo.numel(), topics, dtype=torch.bool, device=device)
        for j in range(topics):
            topic = order[:, j]
            n = c.gather(1, topic[:, None]).squeeze(1)
            fits = cum + n <= target - 1
            cum += n * fits
            full.scatter_(1, topic[:, None], fits[:, None])
        remainder = (target - cum)[:, None]
        candidate = ~full & (c > remainder) & (c >= PARTIAL_MIN) & (c <= cap)
        size = c.double() + torch.rand(c.shape, generator=generator, device=device, dtype=torch.float64)
        partial = size.masked_fill_(~candidate, float("inf")).argmin(dim=-1)
        ok = candidate.any(dim=-1)
        chosen[todo[ok]] = full[ok]
        boundary[todo[ok]] = partial[ok]
        done[todo[ok]] = True
    return chosen, boundary, done


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, seq_len, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    q_lora, heads, head_dim = axes["q_lora_rank"], axes["index_n_heads"], axes["index_head_dim"]
    rope = axes["qk_rope_head_dim"]
    topk = min(axes["index_topk"], seq_len)
    passing = head_dim - rope
    f64 = torch.float64
    g = generator

    def randn(*shape, dtype=f64):
        return torch.randn(*shape, generator=g, device=device, dtype=dtype)

    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device, dtype=f64)

    # Layer weights.
    wk = (randn(head_dim, hidden) * hidden ** -0.5).to(torch.bfloat16)
    wp = (randn(heads, hidden) * hidden ** -0.5).to(torch.bfloat16)
    gamma = randn(head_dim).mul_(GAMMA_SPREAD).exp_().to(torch.bfloat16)
    gamma64 = gamma.double()
    basis = randn(passing, passing - 1)
    basis -= basis.mean(dim=0, keepdim=True)
    basis = torch.linalg.qr(basis.cpu())[0].to(device)           # zero-mean orthonormal columns
    topic_dirs, common_dir, spare_dirs = basis[:, :TOPICS].T, basis[:, TOPICS], basis[:, TOPICS + 1:].T
    # The unrotated channels' bias is orthogonal to the topic directions the queries read (topic_dir / gamma), and
    # reads COMMON_BIAS along the common one: it moves every head's gate by the same amount for every key.
    beta = randn(head_dim) * BETA_STD
    read = (basis[:, :TOPICS + 1] / gamma64[rope:, None]).cpu()
    projection = read @ torch.linalg.lstsq(read, beta[rope:, None].cpu()).solution
    target = torch.zeros(TOPICS + 1, 1, dtype=f64)
    target[TOPICS] = COMMON_BIAS
    beta[rope:] += (read @ torch.linalg.lstsq(read.T @ read, target).solution - projection).squeeze(1).to(device)
    beta = beta.to(torch.bfloat16)
    roles = torch.randperm(heads, generator=g, device=device)
    ladder = roles[:LADDER_HEADS]
    sharp = ladder[NEGATIVE_LADDER:NEGATIVE_LADDER + SHARP_HEADS]
    penalty = roles[LADDER_HEADS:LADDER_HEADS + PENALTY_HEADS]
    background = roles[LADDER_HEADS + PENALTY_HEADS:LADDER_HEADS + PENALTY_HEADS + BACKGROUND_HEADS]
    topic_heads = roles[LADDER_HEADS + PENALTY_HEADS + BACKGROUND_HEADS:]

    # Queries at positions topk .. seq_len - 1 whose selection ends among negative scores.
    tokens = batch * seq_len
    positions = torch.arange(seq_len, device=device).expand(batch, seq_len)
    negative_row = (positions >= topk) & (rand(batch, seq_len) < NEGATIVE_ROWS)
    # The first scored query (position index_topk) ends among negative scores exactly in the odd-indexed sequences.
    if seq_len > topk:
        negative_row[:, topk] = torch.arange(batch, device=device) % 2 == 1

    # Keys: the topic of every token and its normalized key, then hidden states that produce them.
    # Topics: every sequence opens with a sink run of SINK_TOPIC, then runs of one topic (drawn by share) alternate
    # with mixed segments, whose tokens take topics drawn one by one. A token's own run is the last run that started
    # at or before it (its segment if that is a run).
    def topic_draw(first_topic, count, spread):
        """Shares exp(spread u) of the topics first_topic .. first_topic + count - 1, and a sampler."""
        cdf = (rand(count).mul_(spread).exp_()).cumsum(0)
        cdf /= cdf[-1].clone()
        return lambda *shape: first_topic + torch.searchsorted(cdf, rand(*shape)).clamp_(max=count - 1)

    draw_run_topics = topic_draw(1, RUN_TOPICS, RUN_SHARE_SPREAD)
    draw_mixed_topics = topic_draw(1 + RUN_TOPICS, TOPICS - 1 - RUN_TOPICS, SHARE_SPREAD)
    sink_len = SINK_RANGE[0] + (rand(batch) * (SINK_RANGE[1] - SINK_RANGE[0] + 1)).long()
    pairs = seq_len // (2 * SEGMENT_RANGE[0]) + 1                    # (run, mixed segment) pairs after the sink run
    run_len = randn(batch, pairs).mul_(RUN_SPREAD).exp_().mul_(RUN_MEDIAN)
    mixed_len = randn(batch, pairs).mul_(MIXED_SPREAD).exp_().mul_(run_len).mul_(MIXED_RATIO)
    seg_len = torch.stack((run_len, mixed_len), dim=-1).view(batch, 2 * pairs).round_().clamp_(*SEGMENT_RANGE).long()
    seg_start = sink_len[:, None] + seg_len.cumsum(dim=1) - seg_len
    segment = torch.searchsorted(seg_start, positions.contiguous(), right=True)       # 0: the sink run
    run_topic = torch.cat((torch.full((batch, 1), SINK_TOPIC, device=device), draw_run_topics(batch, pairs)), dim=1)
    run_id = (segment + 1) // 2                                                        # the last run so far
    own_topic = run_topic.gather(1, run_id)
    previous_topic = run_topic.gather(1, (run_id - 1).clamp_(min=0))
    mixed = (segment % 2 == 0) & (segment > 0)
    topic = torch.where(mixed, draw_mixed_topics(batch, seq_len), own_topic)
    del run_len, mixed_len, seg_len, seg_start, segment, run_id, mixed
    spare_count = spare_dirs.shape[0]
    rot_norm2 = head_dim - TOPIC_NORM ** 2 - COMMON_NORM ** 2 - SPARE_NORM ** 2
    rot_part = randn(batch, seq_len, rope) * math.sqrt(rot_norm2 / (rope - 1))
    rot_part -= rot_part.mean(dim=-1, keepdim=True)
    pass_part = (TOPIC_NORM * topic_dirs[topic] + COMMON_NORM * common_dir
                 + SPARE_NORM / math.sqrt(spare_count) * (randn(batch, seq_len, spare_count) @ spare_dirs))
    u = torch.cat((rot_part, pass_part), dim=-1)
    del rot_part, pass_part
    u *= math.sqrt(head_dim) / u.norm(dim=-1, keepdim=True)
    key_scale = randn(batch, seq_len, 1).mul_(KEY_SCALE_SPREAD).exp_()
    u += KEY_MEAN * randn(batch, seq_len, 1)
    u *= key_scale
    del key_scale
    # Head weights: positive, except a few ladder and topic heads, the penalty heads, and every ladder head of a
    # query whose selection ends among negative scores.
    weights = randn(batch, seq_len, heads).mul_(WEIGHT_SPREAD).exp_()
    weights[..., torch.cat((ladder[:NEGATIVE_LADDER], topic_heads[:NEGATIVE_TOPIC], penalty))] *= -1.0
    weights[..., sharp] *= SHARP_WEIGHT
    flip = negative_row[..., None] & torch.isin(torch.arange(heads, device=device), ladder)
    weights = torch.where(flip, -weights.abs(), weights)
    targets = torch.cat((u, weights * math.sqrt(heads)), dim=-1).view(tokens, -1)
    del u, weights, flip

    scale = torch.randn(hidden, generator=g, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=g, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    proj = torch.cat((wk, wp)).double()
    solve = torch.linalg.solve((proj @ proj.T).cpu(), proj.cpu()).to(device)   # (W W^T)^-1 W
    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, TOKEN_CHUNK):
        z = torch.randn(min(TOKEN_CHUNK, tokens - start), hidden, generator=g, device=device).mul_(scale).double()
        z += (targets[start:start + TOKEN_CHUNK] - z @ proj.T) @ solve
        hidden_states[start:start + TOKEN_CHUNK] = z.to(torch.bfloat16)
        del z
    del targets
    hidden_states = hidden_states.view(batch, seq_len, hidden)
    cos, sin = rope_tables(seq_len, rope, device)
    cos64, sin64 = cos.double(), sin.double()
    wk64, wp64, beta64 = wk.double(), wp.double(), beta.double()

    # wq_b: q_resid channels [chosen topics | boundary topic | penalized topics | offset | rotary content |
    # background]. A query reads COMMON_BIAS through the common direction of k_norm_bias, scaled like the offset.
    chosen_ch = slice(0, TOPICS)
    boundary_ch = slice(TOPICS, 2 * TOPICS)
    penalty_ch = slice(2 * TOPICS, 3 * TOPICS)
    offset_ch = 3 * TOPICS
    content_ch = slice(3 * TOPICS + 1, 3 * TOPICS + 1 + rope)
    wq = randn(heads, head_dim, q_lora) * (BACKGROUND * q_lora ** -0.5)
    topic_read = (topic_dirs.T / gamma64[rope:, None])[None]           # [1, 64, topics]
    common_read = (common_dir / gamma64[rope:])[None]                   # [1, 64]
    alpha = randn(heads).mul_(TOPIC_SPREAD).exp_()
    th, ph, lh = topic_heads, penalty, ladder
    bias_shift = TOPIC_OFFSET / COMMON_NORM * COMMON_BIAS
    wq[th, rope:, chosen_ch] += alpha[th, None, None] * (FULL_LOGIT + TOPIC_OFFSET + bias_shift) / TOPIC_NORM * topic_read
    wq[th, rope:, offset_ch] -= alpha[th, None] * TOPIC_OFFSET / COMMON_NORM * common_read
    penalty_shift = PENALTY_OFFSET / COMMON_NORM * COMMON_BIAS
    wq[ph, rope:, penalty_ch] += (alpha[ph, None, None] * (PENALTY_LOGIT + PENALTY_OFFSET + penalty_shift) / TOPIC_NORM
                                  * topic_read)
    wq[ph, rope:, offset_ch] -= alpha[ph, None] * PENALTY_OFFSET / COMMON_NORM * common_read
    ladder_shift = LADDER_OFFSET / COMMON_NORM * COMMON_BIAS
    wq[lh, rope:, boundary_ch] += (LADDER_OFFSET + LADDER_BIAS + ladder_shift) / TOPIC_NORM * topic_read
    wq[lh, rope:, offset_ch] -= LADDER_OFFSET / COMMON_NORM * common_read
    key_rot = math.sqrt(rot_norm2) * float(gamma64[:rope].square().mean().sqrt())
    wq[lh, :rope, content_ch] += randn(LADDER_HEADS, rope, rope) * (ROPE_STD / key_rot / math.sqrt(rope))
    # The background heads read every key alike: BACKGROUND_LOGIT through the offset, plus a rotary product with
    # standard deviation BACKGROUND_STD; their unstructured entries are BACKGROUND_QUIET times the others'.
    bh = background
    wq[bh] *= BACKGROUND_QUIET
    wq[bh, rope:, offset_ch] += BACKGROUND_LOGIT / (COMMON_NORM + COMMON_BIAS) * common_read
    wq[bh, :rope, content_ch] += randn(BACKGROUND_HEADS, rope, rope) * (BACKGROUND_STD / key_rot / math.sqrt(rope))
    # A small weight does not mean a small share: the sharp heads' queries make up for their weights.
    wq[sharp] /= SHARP_WEIGHT
    wq_b = wq.view(heads * head_dim, q_lora).to(torch.bfloat16)
    del wq
    wq64 = wq_b.double()

    # q_resid rows: indicator channels for the plan, rotary content, background.
    rest = q_lora - (3 * TOPICS + 1 + rope)
    q_scale = randn(rest).mul_(CHANNEL_SPREAD).exp_()
    q_scale /= q_scale.square().mean().sqrt()

    def latent(indicators):
        """indicators [n, 3, topics]: chosen, boundary and penalized topics, as 0 / 1."""
        n = indicators.shape[0]
        marks = (indicators + JITTER * randn(n, 3, TOPICS)).view(n, -1)
        offset = 1.0 + JITTER * randn(n, 1)
        return torch.cat((marks, offset, randn(n, rope), randn(n, rest) * q_scale), dim=-1)

    def indicators_of(included, boundary, negative):
        """A positive row marks its included topics as chosen. A negative row marks half of them as chosen and the
        others not at all (their keys score 0), and penalizes every topic it leaves out but the boundary one."""
        n = included.shape[0]
        out = torch.zeros(n, 3, TOPICS, dtype=f64, device=device)
        boundary_onehot = torch.nn.functional.one_hot(boundary, TOPICS).bool()
        keep = rand(n, TOPICS) < ZERO_TOPICS
        out[:, 0] = (included & ~(negative[:, None] & keep)).double()
        out[:, 1] = boundary_onehot.double()
        out[:, 2] = (negative[:, None] & ~included & ~boundary_onehot).double()
        return out

    q_resid = torch.empty(batch, seq_len, q_lora, dtype=torch.bfloat16, device=device)
    # Queries below position topk keep every causal key whatever the scores: their plan is random.
    for b in range(batch):
        marks = torch.zeros(seq_len, 3, TOPICS, dtype=f64, device=device)
        marks[:, 0] = (rand(seq_len, TOPICS) < 0.5).double()
        q_resid[b] = latent(marks).to(torch.bfloat16)
    if seq_len > topk:
        counts = torch.nn.functional.one_hot(topic, TOPICS).cumsum(dim=1)
        rows = torch.arange(topk, seq_len, device=device)
        for b in range(batch):
            # A query's plan takes its own run's topic, the previous run's and the sink topic first, each in a share of
            # the queries.
            first = torch.zeros(rows.numel(), TOPICS, dtype=f64, device=device)
            for mark, share, which in ((-4.0, OWN_RUN, own_topic), (-3.0, PREVIOUS_RUN, previous_topic),
                                       (-2.0, SINK_ROWS, torch.full_like(own_topic, SINK_TOPIC))):
                taken = rand(rows.numel()) < share
                first[taken, which[b, rows][taken]] = mark
            # Every plan takes the query's own topic before all others, so the query selects its own key, unless that
            # leaves no plan: then the own topic keeps only its share's mark.
            own = (torch.arange(rows.numel(), device=device), topic[b, rows])
            shared = first[own]
            first[own] = -9.0
            included, boundary, ok = _plan(counts[b, rows], first, topk, g, device)
            if not bool(ok.all()):
                redo = (~ok).nonzero().flatten()
                first[redo, topic[b, rows[redo]]] = shared[redo]
                included[redo], boundary[redo], ok[redo] = _plan(counts[b, rows[redo]], first[redo], topk, g, device)
            if not bool(ok.all()):
                raise RuntimeError(f"{int((~ok).sum())} rows found no topic plan")
            negative = negative_row[b, rows]
            marks = indicators_of(included, boundary, negative)
            q_resid[b, rows] = latent(marks).to(torch.bfloat16)
            x = hidden_states[b].double()
            k = _keys(x, wk64, gamma64, beta64, cos64, sin64, rope)
            w = (x @ wp64.T) * heads ** -0.5
            pending = torch.arange(rows.numel(), device=device)
            for attempt in range(MAX_REDRAWS + 1):
                bad = []
                for start in range(0, pending.numel(), ROW_CHUNK):
                    i = pending[start:start + ROW_CHUNK]
                    r = rows[i]
                    q = _queries(q_resid[b, r].double(), wq64, cos64[r], sin64[r], heads, rope)
                    s = _scores(q, k, w[r], r)
                    top = s.topk(topk, dim=-1)
                    tau = error_scales(q, k, w[r])
                    # Every key left out must stay below every selected one by the two keys' tolerances.
                    low = (s - TOLERANCE * tau).gather(1, top.indices).amin(dim=-1)
                    left = (s + TOLERANCE * tau).scatter_(1, top.indices, float("-inf"))
                    bad.append(i[left.amax(dim=-1) >= low])  # exact ties fail too
                    del tau, low, left
                pending = torch.cat(bad)
                if pending.numel() == 0:
                    break
                if attempt == MAX_REDRAWS:
                    raise RuntimeError(f"{pending.numel()} rows keep a near tie after {MAX_REDRAWS} redraws")
                if attempt % REPLAN_EVERY == REPLAN_EVERY - 1:
                    # Rows that keep a near tie get a new plan (often a boundary topic with fewer keys).
                    new_included, new_boundary, ok = _plan(counts[b, rows[pending]], first[pending], topk, g,
                                                           device)
                    replanned = pending[ok]
                    marks[replanned] = indicators_of(new_included[ok], new_boundary[ok], negative[replanned])
                q_resid[b, rows[pending]] = latent(marks[pending]).to(torch.bfloat16)
    # One permutation of q_lora's channels, drawn last, spreads the structured channels over all 1536 (q is unchanged).
    perm = torch.randperm(q_lora, generator=g, device=device)
    q_resid = q_resid[..., perm].contiguous()
    wq_b = wq_b[:, perm].contiguous()
    if case["id"].endswith("_deep"):
        wp = wp * DEEP_SCALE
    return {
        "hidden_states": hidden_states, "q_resid": q_resid, "cos": cos, "sin": sin,
        "wq_b_weight": wq_b, "wk_weight": wk, "k_norm_weight": gamma, "k_norm_bias": beta,
        "weights_proj_weight": wp,
    }
