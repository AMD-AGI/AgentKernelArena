"""Inputs of Mistral Large 4's sparse-attention indexer (MistralLarge4TextIndexer) in a training step, for its RoPE
layers (a qk_rope_head_dim axis: the first 64 channels of q and k are rotated). The generator also builds inputs without
that axis (no rotation and no rotary tables, as on the NoPE layers); where they differ is said below.

topk_indices is compared exactly, so the inputs are built so that every query's selection is clear of rounding (see
Selection below), while it still depends on every part of the computation. Logits below are q . k of one head before the
128^-0.5 scale and with the head's softmax-scaling factor f_h(s) = scale_h L(s) + bias_h, L(s) = log(s + 1) (the
module rounds L(s), the product and the sum to bfloat16, which the margin under Selection covers; see Softmax scaling
for the heads whose factor is negative or crosses 0).

Keys. Every token has one of TOPICS topics, and the topics cluster along the sequence. Every sequence opens with a sink
run of SINK_TOPIC (SINK_RANGE tokens, uniform; no other token has that topic). After it, runs of one topic alternate
with mixed segments: a run's topic is one of the RUN_TOPICS run topics (shares exp(RUN_SHARE_SPREAD u), u uniform) and
its length lognormal (median RUN_MEDIAN, log standard deviation RUN_SPREAD); the mixed segment after it is MIXED_RATIO
times as long, times exp(MIXED_SPREAD z), and its tokens take the other topics one by one (shares exp(SHARE_SPREAD u));
lengths are rounded and clamped to SEGMENT_RANGE. A token's own run is the last run that started at or before it (its
segment if that is a run). Before k_norm_weight and k_norm_bias, a token's normalized key (norm sqrt(128)) is a random
vector in the 64 rotated channels and TOPIC_NORM e_topic + COMMON_NORM e_common + SPARE_NORM noise in the other 64, all
those directions orthonormal and zero-mean there. Without rotation all 128 channels are unrotated, and the key's content
lies in its spare directions instead: TOPIC_NORM e_topic + COMMON_NORM e_common + sqrt(128 - TOPIC_NORM^2 -
COMMON_NORM^2) noise. wk_weight @ x is that vector plus a per-token constant (standard normal), times a per-token
exp(KEY_SCALE_SPREAD z): the LayerNorm removes both. The unrotated part of k_norm_bias is orthogonal to the topic
directions the queries read (e_topic / k_norm_weight) and has COMMON_BIAS along e_common / k_norm_weight, so it moves
every head's gate by the same amount for every key.

hidden_states is a post-norm activation (normal, channel scales exp(0.5 z), OUTLIER_CHANNELS channels at 16 times the
median scale), moved within the row space of [wk_weight; weights_proj_weight] so that wk_weight @ x is the key above and
weights_proj_weight @ x / sqrt(32) the head weights: exp(0.3 z) in magnitude, SHARP_WEIGHT times that for SHARP_HEADS
ladder heads whose queries are 1 / SHARP_WEIGHT times larger, so that their share of a score is ordinary. In cases whose
ID ends in DEEP_SUFFIX, weights_proj_weight is then multiplied by DEEP_SCALE (index scores near 1e30, the selection
unchanged).

Queries. The queries are wq_b_weight @ LayerNorm(x; q_input_norm_weight, q_input_norm_bias). x also carries a query
latent z along LATENT zero-mean orthonormal directions E of the hidden space, orthogonal to the rows of wk_weight and
weights_proj_weight (so the latent moves neither keys nor head weights) and removed from the rest of x: chosen-,
boundary- and penalized-topic indicators and content (rotary content on RoPE layers). wq_b_weight reads the latent
through E / q_input_norm_weight, and q_input_norm_bias / q_input_norm_weight is exactly 1 along E's offset direction
(and otherwise orthogonal to E): the bias is every query's offset channel. Through them the topic heads give a key of a
chosen topic the logit FULL_LOGIT a_h f_h and every other key about -TOPIC_OFFSET a_h f_h; the PENALTY_HEADS penalty
heads (negative weights) give a key of a penalized topic PENALTY_LOGIT a_h f_h and every other key about -PENALTY_OFFSET
a_h f_h; and the LADDER_HEADS ladder heads give a key of the boundary topic (LADDER_BIAS + r) f_h and every other key
about (-LADDER_OFFSET + r) f_h, r being the head's rotary product (standard deviation ROPE_STD), a pseudo-random
function of the query, the key and their distance; without rotation r is a random bilinear product of the query's
content and the key's spare directions, with the same standard deviation. The BACKGROUND_HEADS background heads, with
positive weights in every query, give every key BACKGROUND_LOGIT f_h plus such a product with standard deviation
BACKGROUND_STD f_h (their unstructured wq_b entries are BACKGROUND_QUIET times the other heads'): every key gets a small
relu'd score from them, so the keys a query leaves out score a dense background below the selected ones. The LayerNorm
divides each query by its token's standard deviation, a positive factor of the whole row's scores.

Softmax scaling. softmax_scaling_scale is uniform in SCALE_RANGE and softmax_scaling_bias in BIAS_RANGE, so a head's
factor magnitude lies between about 0.53 and 2.28 and the heads' factors differ by up to about 4x late in a sequence.
The penalty heads, one topic head and one ladder head of positive weight have both negated: their factor is negative at
every position and their queries are negated alike, so that their logits keep the roles above. In cases whose ID ends in
POSITION_SUFFIX (set, not drawn: no random numbers), the ladder heads take two factors that change by about 2x along the
scored positions in opposite directions, POSITION_RISING for every other ladder head and POSITION_FALLING for the rest
(negated for the negated one), so that the query position decides the boundary topic's ranking; and two topic heads
become crossing heads, with the factor scale (L(s) - L_0) of CROSSING: 0 at L(s) = L_0 (exactly 0 in the module
wherever L(s) rounds to L_0) and of opposite signs on either side. A crossing head reads content channels of its own, a
rotary product CROSSING_GAIN times a ladder head's, so the sign of its factor decides which keys pass its relu.

Selection. For a query at position s >= 2048, topics are taken while their keys among 0 .. s fit below 2048: first every
topic with more than PARTIAL_MAX keys and at least as many as the query leaves out (it cannot be left out), then the
query's own topic, then, each in its share of the queries, the query's own run's topic (OWN_RUN: a recent window behind
the query), the previous run's (PREVIOUS_RUN) and the sink topic (SINK_ROWS: the first blocks), then the other topics
with more than PARTIAL_MAX keys and then the rest, each group in random order; a query whose own topic first leaves no
plan keeps only its share's mark for it. The boundary topic is the smallest topic left out that can supply the remainder
m and keep a key out. The query's keys are then all keys of the included topics and the m best of the boundary topic's,
ranked by the ladder heads, so a query's selection fills some blocks of keys and leaves others nearly empty, and almost
every query selects its own key. In a share NEGATIVE_ROWS of the queries (and at the first scored position, 2048,
exactly in the odd-indexed sequences) the selection ends among negative scores: every ladder head has a negative weight,
a share ZERO_TOPICS of the included topics is left unmarked (their keys score only the background) and every other topic
but the boundary one is penalized. In float64 every selected key's score must exceed every left-out key's by tolerance
(tau_a + tau_b), tolerance being TOLERANCE (TIGHT_TOLERANCE in cases whose ID ends in TIGHT_SUFFIX), where tau is
128^-0.5 |k| times the sum of |w_h| |q_h| over the heads whose logit for that key is positive or within LIVE_BAND |q_h|
|k| of 0 (q_h with its factor), plus, divided by tolerance, the score error that each head's factor error can make, in
full: factor_rounding's largest among the module's (L(s), its product with the scale and the sum with the bias each
rounded to bfloat16) and those of L(s) in float16 or float32 with the factor rounded as the module rounds it, in one
fused rounding or in float32. A row that falls short gets new content, and every REPLAN_EVERY tries a new plan. A row
still short after MAX_REDRAWS tries has its latent scaled by its token's standard deviation, which the query LayerNorm
divides out (a large pre-norm key can raise it to about 2, flattening the query's logits), its later plans keep only its
own topic's mark (the own run's, previous run's and sink topics' can leave one boundary topic whose keys cannot be
ranked clear of the margin), and it gets MAX_REDRAWS more. A row still short after those (one just past 2048, for
instance, whose left-out keys can only be those of one boundary topic of more than PARTIAL_MAX keys, the smaller topics
filling the rest) then keeps the shares RELAXED of the error_scales term, MAX_REDRAWS tries each, the factor's rounding
still counted in full; no scored draw needs them.

On RoPE layers, cos and sin are MistralLarge4TextRotaryEmbedding's tables (YaRN: theta 1e4, factor 2048, 512 original
positions, beta 32 / 1, attention factor 1, the learned alpha at its initial 0): inv_freq in float32 on the CPU, as the
module builds it, then the angles, cosines and sines in float32 on the generator's device, rounded to bfloat16, as the
model computes them once per step."""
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
GAMMA_SPREAD = 0.2
BETA_STD = 0.3
LADDER_HEADS = 16        # heads whose rotary content orders the boundary topic's keys
PENALTY_HEADS = 2        # heads with negative weights that push penalized topics' keys far down
BACKGROUND_HEADS = 4     # heads with positive weights that give every key a small relu'd logit
BACKGROUND_LOGIT = 0.35  # their mean logit for every key
BACKGROUND_STD = 0.15    # and its standard deviation (rotary or content product)
BACKGROUND_QUIET = 0.25  # the background heads' unstructured wq_b entries, relative to BACKGROUND
NEGATIVE_LADDER = 3      # ladder heads with negative weights (in a query whose selection ends above 0)
NEGATIVE_TOPIC = 0       # topic heads with negative weights (late factors would let one outweigh the rest)
SHARP_HEADS = 2          # ladder heads whose weights are SHARP_WEIGHT times smaller and queries as much larger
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
NOPE_CONTENT = 64        # without rotary channels: latent content channels the ladder heads read keys' spare part with
JITTER = 0.03            # noise on the indicator channels of the query latent
BACKGROUND = 0.03        # standard deviation of the unstructured wq_b entries, times sqrt(hidden_size)
WEIGHT_SPREAD = 0.3
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
Q_GAMMA_SPREAD = 0.3     # q_input_norm_weight = exp(Q_GAMMA_SPREAD z)
Q_BETA_STD = 0.3         # q_input_norm_bias, besides its offset direction
SCALE_RANGE = (-0.03, 0.12)   # softmax_scaling_scale (negated with the bias for the negative-factor heads)
BIAS_RANGE = (0.8, 1.2)       # softmax_scaling_bias
POSITION_SUFFIX = "_posfactor"  # cases in which the query position's factor ranks the boundary topic's keys: half
POSITION_RISING = (0.5, -3.1875)   # the ladder heads take this (scale, bias), a factor of 0.625 at position 2048 and
POSITION_FALLING = (-0.5, 5.125)   # 1.318 at 8191, the other half this one, 1.312 at 2048 and 0.620 at 8191
CROSSING = ((1.0, 7.75), (-1.0, 8.125))  # _posfactor: (scale, L_0) of the crossing heads, factor scale (L - L_0)
CROSSING_GAIN = 1.5      # a crossing head's rotary product, relative to a ladder head's
DEEP_SUFFIX = "_deep"
DEEP_SCALE = 2.0 ** 100  # weights_proj_weight's factor in _deep cases (a power of two: the selection is unchanged)
TOKEN_MEAN = 0.5        # per-token mean of hidden_states over its channels (standard deviation)
MEAN_READ = 0.05        # the offset channel's read of the channel mean (which the LayerNorm removes)
PARTIAL_MIN, PARTIAL_MAX = 2, 10
PLAN_TRIES = 32
PLAN_WIDENINGS = 6
TOLERANCE = 1.2e-2
TIGHT_SUFFIX = "_tight"
TIGHT_TOLERANCE = 3.0e-3  # TOLERANCE in cases whose ID ends in TIGHT_SUFFIX (the factor's rounding still in full)
LIVE_BAND = 1.0e-3        # a logit this close to 0 (times |q_h| |k|) counts as passing the relu for the margin
MAX_REDRAWS = 800
REPLAN_EVERY = 20
RELAXED = (0.5, 0.25)     # a row's share of the rounding allowance after 2 and 3 times MAX_REDRAWS tries
ROW_CHUNK = 256
TOKEN_CHUNK = 16384
LN_EPSILON = 1e-6        # q_input_norm and k_norm: nn.LayerNorm(..., eps=1e-6)

ROPE_THETA = 10000.0
YARN_FACTOR = 2048.0
YARN_ORIGINAL = 512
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
    """MistralLarge4TextRotaryEmbedding.forward for position_ids = arange(seq_len) (alpha = 0), cast to bfloat16."""
    inv_freq = _yarn_inv_freq(dim).to(device=device, dtype=torch.float)
    scaled_inv_freq = inv_freq * torch.zeros_like(inv_freq).exp()
    freqs = torch.arange(seq_len, device=device)[None, :, None].float() * scaled_inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * 1.0)[0].to(torch.bfloat16), (emb.sin() * 1.0)[0].to(torch.bfloat16)


def query_factor(scale, bias, positions):
    """scale_h * L(s) + bias_h in float64, L(s) = log(s + 1): [len(positions), heads]."""
    return (positions.double() + 1).log()[:, None] * scale.double()[None, :] + bias.double()[None, :]


def _rotate(x, cos, sin):
    """apply_rotary_pos_emb_interleave on x's channels (cos, sin: the per-pair angles)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _layer_norm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, LN_EPSILON)


def _keys(x, wk, gamma, beta, cos, sin, rope):
    """The indexer keys of one sequence in float64 (LayerNorm, then the interleaved rotation of the first channels)."""
    k = _layer_norm(x @ wk.T, gamma, beta)
    if rope == 0:
        return k
    return torch.cat((_rotate(k[:, :rope], cos, sin), k[:, rope:]), dim=-1)


def _queries(x, q_gamma, q_beta, wq, cos, sin, heads, rope):
    """The indexer queries of the given rows in float64 before their softmax-scaling factors (a per-head scalar,
    which the rotation commutes with)."""
    q = (_layer_norm(x, q_gamma, q_beta) @ wq.T).view(x.shape[0], heads, -1)
    if rope == 0:
        return q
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


def factor_rounding(scale, bias, positions):
    """The largest error of a head's factor, against scale_h log(s + 1) + bias_h, among the ways correct implementations
    compute it: L(s) rounded to bfloat16 as the module casts it, or in float16 or float32; then the product with the
    scale and the sum with the bias each rounded to bfloat16 as the module rounds them, rounded once (a fused
    multiply-add) or in float32: [len(positions), heads]."""
    log_pos = (positions.double() + 1).log()
    exact = log_pos[:, None] * scale.double()[None, :] + bias.double()[None, :]
    a32, b32 = scale.float()[None, :], bias.float()[None, :]
    errors = []
    for log32 in (log_pos.float().to(torch.bfloat16).float(), log_pos.float().half().float(), log_pos.float()):
        product = log32[:, None] * a32
        for factor in (((product.to(torch.bfloat16).float() + b32).to(torch.bfloat16)).float(),
                       (product + b32).to(torch.bfloat16).float(), product + b32):
            errors.append((factor.double() - exact).abs())
    return torch.stack(errors).amax(dim=0)


def factor_error_scales(q, raw, k, w, factor, err):
    """For every key: the sum of |w_h| err_h |raw_h . k| / sqrt(head_dim) over the heads whose logit (q_h, with the
    factor f_h) passes the relu or lies within LIVE_BAND |q_h| |k| of it, or whose factor an error err_h can turn
    (err_h >= |f_h|): the score error an error err_h of each head's factor can make (raw_h: the head's query before its
    factor; factor, err: [rows, heads])."""
    pre = torch.einsum("rhd,td->rht", q, k)
    band = q.norm(dim=-1)[..., None] * k.norm(dim=-1)[None, None, :]
    live = (pre > -LIVE_BAND * band) | (err >= factor.abs())[..., None]
    dots = torch.einsum("rhd,td->rht", raw, k).abs_()
    return torch.einsum("rh,rht->rt", w.abs() * err, dots * live.to(q.dtype)) * q.shape[-1] ** -0.5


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
    heads, head_dim = axes["index_n_heads"], axes["index_head_dim"]
    rope = axes.get("qk_rope_head_dim", 0)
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
    position_case = case["id"].endswith(POSITION_SUFFIX)
    crossing = topic_heads[topic_heads.numel() - len(CROSSING):] if position_case else topic_heads[:0]
    topic_heads = topic_heads[:topic_heads.numel() - crossing.numel()]
    # Heads whose factor is negative at every position: their queries are negated alike, so that their logits keep
    # the roles below.
    plain = NEGATIVE_LADDER + SHARP_HEADS                          # the first ladder head of positive weight
    flipped = torch.cat((penalty, topic_heads[:1], ladder[plain:plain + 1]))
    scaling_scale = (rand(heads) * (SCALE_RANGE[1] - SCALE_RANGE[0]) + SCALE_RANGE[0]).to(torch.bfloat16)
    scaling_bias = (rand(heads) * (BIAS_RANGE[1] - BIAS_RANGE[0]) + BIAS_RANGE[0]).to(torch.bfloat16)
    if position_case:
        # The ladder heads rank the boundary topic's keys: the query position sets the balance of their two halves;
        # each crossing head's factor scale (L - L_0) is exactly 0 where L(s) = L_0 and changes sign there (no
        # random numbers drawn).
        scaling_scale[ladder[0::2]], scaling_bias[ladder[0::2]] = POSITION_RISING
        scaling_scale[ladder[1::2]], scaling_bias[ladder[1::2]] = POSITION_FALLING
        for head, (slope, zero) in zip(crossing.tolist(), CROSSING):
            scaling_scale[head], scaling_bias[head] = slope, -slope * zero
    scaling_scale[flipped] *= -1.0
    scaling_bias[flipped] *= -1.0

    # Queries at positions topk .. seq_len - 1 whose selection ends among negative scores.
    tokens = batch * seq_len
    positions = torch.arange(seq_len, device=device).expand(batch, seq_len)
    negative_row = (positions >= topk) & (rand(batch, seq_len) < NEGATIVE_ROWS)
    # The first scored query (position index_topk) ends among negative scores exactly in the odd-indexed sequences.
    if seq_len > topk:
        negative_row[:, topk] = torch.arange(batch, device=device) % 2 == 1
    position_factor = query_factor(scaling_scale, scaling_bias, torch.arange(seq_len, device=device))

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
    if rope:
        rot_part = randn(batch, seq_len, rope) * math.sqrt(rot_norm2 / (rope - 1))
        rot_part -= rot_part.mean(dim=-1, keepdim=True)
        spare_norm = SPARE_NORM
    else:
        # No rotated channels: the keys' content lies in the spare directions, where the ladder heads read it.
        rot_part = randn(batch, seq_len, 0)
        spare_norm = math.sqrt(head_dim - TOPIC_NORM ** 2 - COMMON_NORM ** 2)
    pass_part = (TOPIC_NORM * topic_dirs[topic] + COMMON_NORM * common_dir
                 + spare_norm / math.sqrt(spare_count) * (randn(batch, seq_len, spare_count) @ spare_dirs))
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

    # The query latent's directions: zero-mean, orthonormal, orthogonal to the rows of wk and weights_proj.
    content = rope or NOPE_CONTENT
    latent = 3 * TOPICS + 1 + (1 + crossing.numel()) * content
    chosen_ch = slice(0, TOPICS)
    boundary_ch = slice(TOPICS, 2 * TOPICS)
    penalty_ch = slice(2 * TOPICS, 3 * TOPICS)
    offset_ch = 3 * TOPICS
    content_ch = slice(3 * TOPICS + 1, 3 * TOPICS + 1 + content)
    cross_ch = [slice(content_ch.stop + i * content, content_ch.stop + (i + 1) * content)
                for i in range(crossing.numel())]
    proj = torch.cat((wk, wp)).double()
    span = torch.cat((torch.ones(1, hidden, device=device, dtype=f64), proj))
    span_q = torch.linalg.qr(span.T.cpu())[0].to(device)                      # [hidden, 1 + rows]
    raw = randn(hidden, latent)
    raw -= span_q @ (span_q.T @ raw)
    directions = torch.linalg.qr(raw.cpu())[0].to(device)                      # [hidden, latent]

    scale = torch.randn(hidden, generator=g, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=g, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    solve = torch.linalg.solve((proj @ proj.T).cpu(), proj.cpu()).to(device)   # (W W^T)^-1 W
    base_states = torch.empty(tokens, hidden, dtype=f64, device=device)
    for start in range(0, tokens, TOKEN_CHUNK):
        z = torch.randn(min(TOKEN_CHUNK, tokens - start), hidden, generator=g, device=device).mul_(scale).double()
        z -= (z @ directions) @ directions.T
        z += TOKEN_MEAN * torch.randn(z.shape[0], 1, generator=g, device=device, dtype=f64)
        z += (targets[start:start + TOKEN_CHUNK] - z @ proj.T) @ solve
        base_states[start:start + TOKEN_CHUNK] = z
        del z
    del targets
    base_states = base_states.view(batch, seq_len, hidden)

    # q_input_norm: weight exp(Q_GAMMA_SPREAD z); bias / weight is 1 along the offset direction, Q_BETA_STD noise
    # orthogonal to every latent direction.
    q_gamma = randn(hidden).mul_(Q_GAMMA_SPREAD).exp_().to(torch.bfloat16)
    q_gamma64 = q_gamma.double()
    noise = randn(hidden) * Q_BETA_STD
    noise -= directions @ (directions.T @ noise)
    noise -= noise.mean()
    q_beta = (q_gamma64 * (noise + directions[:, offset_ch])).to(torch.bfloat16)
    q_beta64 = q_beta.double()

    cos, sin = rope_tables(seq_len, max(rope, 2), device)
    if rope == 0:
        cos, sin = cos[:, :0], sin[:, :0]
    half = rope // 2
    cos64, sin64 = cos[:, :half].double(), sin[:, :half].double()
    wk64, wp64, beta64 = wk.double(), wp.double(), beta.double()

    # wq_b: the latent channels [chosen topics | boundary topic | penalized topics | offset | rotary content], read
    # through directions / q_input_norm_weight. A query reads COMMON_BIAS through the common direction of
    # k_norm_bias, scaled like the offset.
    wq = torch.zeros(heads, head_dim, latent, dtype=f64, device=device)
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
    # The background heads read every key alike: BACKGROUND_LOGIT through the offset, plus a product with
    # standard deviation BACKGROUND_STD.
    bh = background
    wq[bh, rope:, offset_ch] += BACKGROUND_LOGIT / (COMMON_NORM + COMMON_BIAS) * common_read
    if rope:
        key_rot = math.sqrt(rot_norm2) * float(gamma64[:rope].square().mean().sqrt())
        wq[lh, :rope, content_ch] += randn(LADDER_HEADS, rope, rope) * (ROPE_STD / key_rot / math.sqrt(rope))
        wq[bh, :rope, content_ch] += (randn(BACKGROUND_HEADS, rope, rope)
                                      * (BACKGROUND_STD / key_rot / math.sqrt(rope)))
        for head, ch in zip(crossing.tolist(), cross_ch):
            wq[head, :rope, ch] += randn(rope, rope) * (CROSSING_GAIN * ROPE_STD / key_rot / math.sqrt(rope))
    else:
        # r = c . (the key's spare coefficients), c a random map of the query's content: standard deviation ROPE_STD.
        spare_read = (spare_dirs.T / gamma64[:, None])[None]                          # [1, 128, spare]
        content_map = randn(LADDER_HEADS, spare_count, content) * (ROPE_STD / spare_norm / math.sqrt(content))
        wq[lh, :, content_ch] += spare_read @ content_map
        content_map = (randn(BACKGROUND_HEADS, spare_count, content)
                       * (BACKGROUND_STD / spare_norm / math.sqrt(content)))
        wq[bh, :, content_ch] += spare_read @ content_map
        for head, ch in zip(crossing.tolist(), cross_ch):
            content_map = randn(spare_count, content) * (CROSSING_GAIN * ROPE_STD / spare_norm / math.sqrt(content))
            wq[head, :, ch] += spare_read[0] @ content_map
    # A small weight does not mean a small share: the sharp heads' queries make up for their weights.
    wq[sharp] /= SHARP_WEIGHT
    wq[flipped] *= -1.0
    # The offset channel also reads the channel mean, which the LayerNorm removes from every token.
    reads = directions.clone()
    reads[:, offset_ch] += MEAN_READ * hidden ** -0.5
    wq_b = (wq.view(heads * head_dim, latent) @ reads.T) / q_gamma64
    unstructured = randn(heads, head_dim, hidden) * (BACKGROUND * hidden ** -0.5)
    unstructured[background] *= BACKGROUND_QUIET
    wq_b += unstructured.view(heads * head_dim, hidden)
    del unstructured
    wq_b = wq_b.to(torch.bfloat16)
    del wq
    wq64 = wq_b.double()

    def latent_rows(indicators):
        """indicators [n, 3, topics]: chosen, boundary and penalized topics, as 0 / 1; then rotary content, and that of
        the crossing heads."""
        n = indicators.shape[0]
        marks = (indicators + JITTER * randn(n, 3, TOPICS)).view(n, -1)
        parts = [marks, torch.zeros(n, 1, dtype=f64, device=device), randn(n, content)]
        parts += [randn(n, content) for _ in range(crossing.numel())]
        return torch.cat(parts, dim=-1)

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

    hidden_states = torch.empty(batch, seq_len, hidden, dtype=torch.bfloat16, device=device)
    # Queries below position topk keep every causal key whatever the scores: their plan is random.
    for b in range(batch):
        marks = torch.zeros(seq_len, 3, TOPICS, dtype=f64, device=device)
        marks[:, 0] = (rand(seq_len, TOPICS) < 0.5).double()
        hidden_states[b] = (base_states[b] + latent_rows(marks) @ directions.T).to(torch.bfloat16)
    if seq_len > topk:
        counts = torch.nn.functional.one_hot(topic, TOPICS).cumsum(dim=1)
        rows = torch.arange(topk, seq_len, device=device)
        factor = position_factor[rows]
        err = factor_rounding(scaling_scale, scaling_bias, rows)
        tolerance = TIGHT_TOLERANCE if case["id"].endswith(TIGHT_SUFFIX) else TOLERANCE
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
            hidden_states[b, rows] = (base_states[b, rows] + latent_rows(marks) @ directions.T).to(torch.bfloat16)
            every = torch.arange(rows.numel(), device=device)
            pending = every
            boost = torch.ones(rows.numel(), 1, dtype=f64, device=device)
            share = torch.ones(rows.numel(), 1, dtype=f64, device=device)
            last = (2 + len(RELAXED)) * MAX_REDRAWS
            for attempt in range(last + 1):
                # Keys and head weights from the current (rounded) states: a redrawn latent leaves them unchanged
                # but for the rounding of its token's state, so a pass that redraws nothing checks every row.
                x = hidden_states[b].double()
                k = _keys(x, wk64, gamma64, beta64, cos64, sin64, rope)
                w = (x @ wp64.T) * heads ** -0.5
                bad = []
                for start in range(0, pending.numel(), ROW_CHUNK):
                    i = pending[start:start + ROW_CHUNK]
                    r = rows[i]
                    raw = _queries(hidden_states[b, r].double(), q_gamma64, q_beta64, wq64, cos64[r], sin64[r],
                                   heads, rope)
                    q = raw * factor[i, :, None]
                    s = _scores(q, k, w[r], r)
                    top = s.topk(topk, dim=-1)
                    # The factor's own rounding moves the rankings too: the margin covers it in full.
                    tau = (error_scales(q, k, w[r]) * share[i]
                           + factor_error_scales(q, raw, k, w[r], factor[i], err[i]) / tolerance)
                    # Every key left out must stay below every selected one by the two keys' tolerances.
                    low = (s - tolerance * tau).gather(1, top.indices).amin(dim=-1)
                    rest = (s + tolerance * tau).scatter_(1, top.indices, float("-inf"))
                    short = rest.amax(dim=-1) >= low  # exact ties fail too
                    bad.append(i[short])
                    del tau, low, rest
                failed = torch.cat(bad)
                if failed.numel() == 0:
                    if pending.numel() == every.numel():
                        break
                    pending = every
                    continue
                pending = failed
                if attempt == last:
                    raise RuntimeError(f"rows {rows[pending].tolist()} of sequence {b} keep a near tie after "
                                       f"{last} redraws")
                if attempt == MAX_REDRAWS:
                    # The query LayerNorm divides a token's latent by the token's standard deviation, which a large
                    # pre-norm key (its per-token constant and scale) can raise well above 1, flattening its query's
                    # logits: rows that still fall short scale their latent by it.
                    boost[pending] = hidden_states[b, rows[pending]].double().std(dim=-1, unbiased=False,
                                                                                  keepdim=True).clamp_(min=1.0)
                    # Their later plans keep only the own topic's mark: the others can force a single boundary topic
                    # (an own and a previous run of 1207 and 831 keys leave 10 places) whose keys stay in a near tie.
                    first[pending] = first[pending].masked_fill(first[pending] > -5.0, 0.0)
                if attempt % MAX_REDRAWS == 0 and 2 <= attempt // MAX_REDRAWS < 2 + len(RELAXED):
                    # Rows still short rarely clear the full margin (one just past topk may leave out only keys of
                    # one large boundary topic, smaller topics filling the rest, ranked by the ladder heads alone):
                    # their allowance for an implementation's rounding shrinks (the factor's stays in full).
                    share[pending] = RELAXED[attempt // MAX_REDRAWS - 2]
                if attempt % REPLAN_EVERY == REPLAN_EVERY - 1:
                    # Rows that keep a near tie get a new plan (often a boundary topic with fewer keys).
                    new_included, new_boundary, ok = _plan(counts[b, rows[pending]], first[pending], topk, g,
                                                           device)
                    replanned = pending[ok]
                    marks[replanned] = indicators_of(new_included[ok], new_boundary[ok], negative[replanned])
                redo = rows[pending]
                hidden_states[b, redo] = (base_states[b, redo]
                                          + (latent_rows(marks[pending]) * boost[pending]) @ directions.T).to(
                    torch.bfloat16)
            del x, k, w
    del base_states
    if case["id"].endswith(DEEP_SUFFIX):
        wp = wp * DEEP_SCALE
    out = {
        "hidden_states": hidden_states, "q_input_norm_weight": q_gamma, "q_input_norm_bias": q_beta,
        "wq_b_weight": wq_b, "softmax_scaling_scale": scaling_scale, "softmax_scaling_bias": scaling_bias,
        "wk_weight": wk, "k_norm_weight": gamma, "k_norm_bias": beta, "weights_proj_weight": wp,
    }
    if rope:
        out["cos"], out["sin"] = cos, sin
    return out
