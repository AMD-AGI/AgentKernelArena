"""Hidden states, gate weight, token ids, hash table and routing-weight gradient of DeepSeek-V4-Flash's hash-routing MoE
router (DeepseekV4HashRouter, its first three MoE layers), for its backward. The hidden states, weight, token ids and
table are drawn as for the router's forward task, except for the saturated tokens' second large logit (below).

hidden_states is the post-attention RMS norm's output (DeepseekV4RMSNorm, bfloat16 output): a synthetic residual-stream
row (normal, each channel scaled by exp(0.3 z), z standard normal, 8 random outlier channels at 8 times the median
scale, plus a mean shared by every token of 0.25 times the rows' RMS) normalized to unit mean square and multiplied by a
norm weight 0.26 exp(0.016 z) (the medians over the three hash layers of the trained post_attention_layernorm weights'
medians and of their standard deviations of ln |w|, divisor n - 1; their median log-spread, (ln P90 - ln P10 of |w|) /
2.563, is 0.012).

weight has the trained hash-layer gates' shape: each expert's row is its own part (normal, columns scaled by exp(0.042
z), rows by exp(0.08 z)) plus a common row of 0.90 times the median own-row norm with the same column profile, both
orthogonal to the hidden states' mean, and each expert's mean logit is set along that mean to -2 plus normal noise of
standard deviation 0.3. The own parts are scaled so that a token's logits have a standard deviation of about 2 across
the experts.

input_ids follow a Zipf law over the 129280 token ids (the token of rank r drawn with probability proportional to
(r+2.7)^-1.07, ranks assigned to ids at random), so the experts' loads follow the table's hashing of frequent tokens.
tid2eid gives every token id 6 distinct experts in random order, as the trained tables do, drawn without replacement (in
float64) with per-expert propensities exp(0.047 z), so that the experts' shares of the table spread by about 5%, as in
the trained tables.

A post-norm token's norm is fixed by the norm weight, so the rows built for the cases below keep the norm of the token
they start from where the target logits allow: their component in the gate's row space is solved for the target logits,
and their component in the gate's null space is shrunk to make room, down to nothing. Where the solved component alone
is longer than the token, the row is that component and longer than the token (6247 of the 61558 rows given large logits
on the scored draws, about one in ten, up to 21.5% above the median token's norm). Cases whose id ends in "_saturated"
give one token in 16 (at least 2) large logits for the two of its 6 experts with the longest gate rows (the other logits
unchanged): the longer one's between 92 and 108, where the softplus is linear (exp overflows float32 past 88.7) and the
score is about 10, the other's between 14 and 90, across PyTorch's softplus threshold (it returns x above 20), where exp
is large (and finite in float32 below 88.7). (The forward task raises one expert per token, half of them into each
range; the backward raises two, so that the two share the token's weight: with one, it takes about 95% of the weight,
and its gradient is a small difference of bfloat16 terms.) Two further tokens of these cases have their logits spread
uniformly over -24 to -16 (before rounding to bfloat16), the score's exponential tail: their scores are 6e-6 to 3.4e-4
(log(1 + exp(x)) in float32 gives 0 below about -16.6), and their weights follow the ratios of those scores. One token
in 64 more (at least 16) of these cases gets all its logits spread uniformly over -85 to -81, each rounded to bfloat16
(a unit of 0.5 there, so that the module's bfloat16 logits differ from them by only the rounding of the hidden states):
its scores, about exp(x / 2), sum to far less than an epsilon of 1e-6 in the weights' denominator, while a clamp of the
logits from below at -81 or above makes them equal. One token in 256 more (at least 4) gets all its logits over -88.5 to
-87.5 on bfloat16's grid (-88.5, -88 and -87.5), where the module's bfloat16 softplus and sigmoid are subnormal while
its scores, about exp(x / 2), are normal numbers. A post-norm token reaches all-equal logits of about -114 with these
weights; the module's bfloat16 softplus underflows to 0 from -93, where its backward turns NaN. Cases whose id ends in
"_collapsed" give 90% of the tokens one of three token ids, as in a long run of repeated tokens, so that the tokens
concentrate on those ids' experts. Cases whose id ends in "_repeated" give one token id to a run of 63/64 of the tokens
(all but n_tokens // 64, from a random start), as a long run of one repeated token would, so that each of that id's 6
experts receives at least 63/64 of the tokens; the run's start and token id are drawn after the earlier inputs, and the
tokens outside the run keep their Zipf ids. The stress rows never take the first or the last token. The first token's id
is 0 and the last token's vocab_size - 1, the table's first and last rows, which hold expert 0 and the last expert (set
in the row's first slot when the draw lacks it); both tokens' hidden states set their 6 experts' logits to PIN_LOGITS in
ascending expert id (the other logits as drawn), keeping the token's norm. These pins draw no random number.

grad_topk_weights (one value per expert of the token's table row, in the ascending expert-id order of topk_weights;
bfloat16 like the module's topk_weights) is what the routed experts' backward returns, grad_out[t] .
expert_e(hidden_states[t]): with the residual-stream gradient at about 2^-20 per element (bfloat16 training without loss
scaling, a token-mean loss) and expert outputs of order 0.5, a root mean square of 2^-21 sqrt(hidden_size). Each token's
row is scaled by exp(0.5 z) (tokens weigh differently in the loss) and its 6 values share a component (correlation 1/3
between two of them), which the renormalization's backward removes: only the differences between a token's values reach
the scores. The saturated tokens' rows are 16 times larger (a power of two), so that the large logits' derivative, 1/(2
sqrt(x)) (about 0.05 at 100), carries a visible share of the gradients' energy, and the two exponential-tail rows' are 2
times larger, so that those rows, whose weights the largest of their 6 scores dominates, count too (at 4 times, their
cancelling bfloat16 gradients took the module's own SQNR within 3 dB of its bound on rare fresh draws); the deep-tail
and subnormal rows' are as drawn. The first and the last token's rows are PIN_SCALE sqrt(n_tokens) times the root
mean square, with alternating signs in ascending expert id (drawing no random number), so that either row left out or
wrong shows in both gradients at every size. Each draw then takes, with probability one half (a coin drawn from the
seeded generator after the gradient's own values), a token-sum loss's magnitude instead, 2^12 times larger. Last,
among the ordinary tokens (never the first or last token nor a constructed row), one in 8 on average is a further
2^-20 smaller (a confidently predicted token) and max(1, n_tokens // 64) of the others are exactly zero (left out of
the loss).
"""
import torch

TOP_K = 6
CHANNEL_SPREAD = 0.3
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
MEAN_RATIO = 0.25
NORM_MEDIAN = 0.26
NORM_SPREAD = 0.016
COLUMN_SPREAD = 0.042
ROW_SPREAD = 0.08
COMMON_RATIO = 0.90
LOGIT_STD = 2.0
LOGIT_MEAN = -2.0
OFFSET_STD = 0.3
TABLE_SPREAD = 0.047
CALIBRATION_TOKENS = 16384
ZIPF_SHIFT = 2.7
ZIPF_EXPONENT = 1.07
SATURATED_EVERY = 16
SATURATED_LOGIT = (92.0, 108.0)
LARGE_LOGIT = (14.0, 90.0)
SATURATED_GRAD_SCALE = 16.0
TAIL_GRAD_SCALE = 2.0
SMALL_SCORE_TOKENS = 2
TAIL_LOGITS = (-24.0, -16.0)
DEEP_TAIL_LOGITS = (-85.0, -81.0)
DEEP_TAIL_EVERY = 64
DEEP_TAIL_MIN = 16
SUBNORMAL_LOGITS = (-88.5, -87.5)  # the module's bfloat16 softplus is subnormal below about -87.3
SUBNORMAL_EVERY = 256
SUBNORMAL_MIN = 4
PIN_LOGITS = (1.5, -1.0, 0.5, -2.0, -0.5, 2.0)  # the first and the last token's 6 logits
HOT_TOKENS = 3
HOT_SHARE = 0.9
REPEATED_REST = 64  # the run of one token id leaves n_tokens // 64 tokens outside it
PIN_SCALE = 0.5  # the first and the last token's rows: PIN_SCALE sqrt(n_tokens) times the root mean square
PIN_SIGNS = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
CONFIDENT_SHARE = 1 / 8  # tokens whose rows are a further 2^-20 smaller (confidently predicted)
CONFIDENT_SCALE = 2.0 ** -20
ZERO_EVERY = 64  # max(1, n_tokens // ZERO_EVERY) tokens left out of the loss: rows exactly zero
CHUNK = 32768
GRAD_RMS_PER_CHANNEL = 2.0 ** -21  # 2^-20 per residual-stream element times expert outputs of order 0.5
TOKEN_SUM_SCALE = 2.0 ** 12
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts, vocab = axes["n_tokens"], axes["hidden_size"], axes["n_experts"], axes["vocab_size"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    def uniform(count, low=0.0, high=1.0):
        return low + (high - low) * torch.rand(count, generator=generator, device=device, dtype=torch.float64)

    scale = normal(hidden).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = (
        OUTLIER_SCALE * scale.median())
    scale /= scale.square().mean().sqrt()
    mean = normal(hidden)
    mean *= MEAN_RATIO * hidden ** 0.5 / mean.norm()
    norm_weight = NORM_MEDIAN * normal(hidden).mul_(NORM_SPREAD).exp_()

    def draw(count):
        """Post-norm hidden states (float32): residual rows normalized to unit mean square, times the norm weight."""
        rows = normal(count, hidden).mul_(scale).add_(mean)
        rows *= torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + 1e-6)
        return rows * norm_weight

    calibration = draw(CALIBRATION_TOKENS).to(torch.bfloat16).double()
    center = calibration.mean(dim=0)
    along = center / center.square().sum()  # a row component along it adds its coefficient to every logit

    columns = normal(hidden, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    own = normal(experts, hidden, dtype=torch.float64) * columns
    own *= normal(experts, 1, dtype=torch.float64).mul_(ROW_SPREAD).exp_()
    own -= (own @ center).unsqueeze(-1) * along
    own *= LOGIT_STD / (calibration @ own.T).std(dim=-1).mean()
    common = normal(hidden, dtype=torch.float64) * columns
    common -= (common @ center) * along
    common *= COMMON_RATIO * own.norm(dim=1).median() / common.norm()
    offsets = LOGIT_MEAN + OFFSET_STD * normal(experts, dtype=torch.float64)
    weight = (own + common + offsets.unsqueeze(-1) * along).to(torch.bfloat16)
    weight64 = weight.double()
    solve = weight64.T @ torch.linalg.inv(weight64 @ weight64.T)  # the least-norm row with given logits: solve @ logits
    del calibration, own

    def with_logits(rows, logits):
        """rows (float32) moved to the given logits (float64), keeping each row's norm."""
        rows = rows.double()
        norm = rows.norm(dim=-1, keepdim=True)
        part = logits @ solve.T
        null = rows - (rows @ weight64.T) @ solve.T
        room = (norm.square() - part.square().sum(dim=-1, keepdim=True)).clamp(min=0).sqrt()
        return (part + null * room / null.norm(dim=-1, keepdim=True)).float()

    # The trained table: 6 distinct experts per token id, in random order. Weighted sampling without replacement by
    # the largest keys log(u) / propensity (Efraimidis and Spirakis), in float64: the GPU's multinomial breaks its
    # float32 ties in no fixed order.
    propensity = normal(experts, dtype=torch.float64).mul_(TABLE_SPREAD).exp_()
    tid2eid = torch.empty(vocab, TOP_K, dtype=torch.int64, device=device)
    for start in range(0, vocab, CHUNK):
        count = min(CHUNK, vocab - start)
        keys = torch.rand(count, experts, generator=generator, device=device, dtype=torch.float64).log_() / propensity
        tid2eid[start:start + count] = keys.topk(TOP_K, dim=-1).indices
    # The table's first row holds expert 0 and its last row the last expert (set in the row's first slot when
    # absent, drawing no random number), so that the pinned first and last tokens below reach both ends of the
    # expert axis too.
    for row, expert in ((0, 0), (vocab - 1, experts - 1)):
        if not bool((tid2eid[row] == expert).any()):
            tid2eid[row, 0] = expert
    ranks = torch.arange(vocab, dtype=torch.float64, device=device)
    cumulative = (ranks + ZIPF_SHIFT).pow(-ZIPF_EXPONENT).cumsum(0)
    ids_by_rank = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(cumulative / cumulative[-1], uniform(tokens)).clamp(max=vocab - 1)
    input_ids = ids_by_rank[rank]
    if case["id"].endswith("_collapsed"):
        hot = torch.randperm(vocab, generator=generator, device=device)[:HOT_TOKENS]
        repeated = uniform(tokens) < HOT_SHARE
        choice = torch.randint(0, HOT_TOKENS, (tokens,), generator=generator, device=device)
        input_ids = torch.where(repeated, hot[choice], input_ids)

    saturated = torch.zeros(tokens, dtype=torch.bool, device=device)
    small_scores = deep_tail = None
    if case["id"].endswith("_saturated"):
        count = max(2, tokens // SATURATED_EVERY)
        order = 1 + torch.randperm(tokens - 2, generator=generator, device=device)  # never the first or last token
        saturated[order[:count]] = True
        small_scores = order[count:count + SMALL_SCORE_TOKENS]
        first = count + SMALL_SCORE_TOKENS
        deep_tail = order[first:first + max(DEEP_TAIL_MIN, tokens // DEEP_TAIL_EVERY)]
    row_norms = weight64.norm(dim=1)
    bounds = torch.tensor([SATURATED_LOGIT, LARGE_LOGIT], dtype=torch.float64, device=device)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        rows = draw(index.numel())
        hot = saturated[index]
        if bool(hot.any()):
            # Two of the token's 6 experts, the two with the longest gate rows, get logits in SATURATED_LOGIT (the
            # longer one) and LARGE_LOGIT.
            logits = rows[hot].double() @ weight64.T
            chosen = tid2eid[input_ids[index[hot]]]
            expert = chosen.gather(1, row_norms[chosen].topk(2, dim=-1).indices)
            low, high = bounds[:, 0], bounds[:, 1]
            logits.scatter_(1, expert, low + (high - low) * uniform(2 * expert.shape[0]).view(-1, 2))
            rows[hot] = with_logits(rows[hot], logits)
        hidden_states[index] = rows.to(torch.bfloat16)
    if small_scores is not None:
        # The exponential-tail rows: logits spread over TAIL_LOGITS, so that the experts' weights follow the ratios of
        # their tail scores (equal logits would give equal weights whatever the scores).
        logits = uniform(SMALL_SCORE_TOKENS * experts, *TAIL_LOGITS).view(SMALL_SCORE_TOKENS, experts)
        hidden_states[small_scores] = with_logits(draw(SMALL_SCORE_TOKENS), logits).to(torch.bfloat16)
    if case["id"].endswith("_repeated"):
        # A long run of one repeated token id, drawn after the forward task's other inputs.
        run = tokens - tokens // REPEATED_REST
        start = int(torch.randint(0, tokens - run + 1, (), generator=generator, device=device))
        input_ids[start:start + run] = torch.randint(0, vocab, (), generator=generator, device=device)

    subnormal = None
    if deep_tail is not None:
        # The deep-tail rows: all their logits spread over DEEP_TAIL_LOGITS, each rounded to bfloat16 (a unit of 0.5
        # there), so that the module's bfloat16 logits differ from them by only the rounding of the hidden states.
        logits = uniform(deep_tail.numel() * experts, *DEEP_TAIL_LOGITS).view(deep_tail.numel(), experts)
        logits = logits.to(torch.bfloat16).double()
        hidden_states[deep_tail] = with_logits(draw(deep_tail.numel()), logits).to(torch.bfloat16)
        # The subnormal rows: all their logits on bfloat16's grid over SUBNORMAL_LOGITS (-88.5, -88 and -87.5),
        # where the module's softplus is subnormal and its scores about exp(x / 2) stay normal numbers; from tokens
        # the earlier stress rows did not take.
        count = max(SUBNORMAL_MIN, tokens // SUBNORMAL_EVERY)
        taken = torch.zeros(tokens, dtype=torch.bool, device=device)
        taken[0] = taken[-1] = True
        taken[saturated] = True
        taken[small_scores] = True
        taken[deep_tail] = True
        free = (~taken).nonzero().squeeze(-1)
        subnormal = free[torch.randperm(free.numel(), generator=generator, device=device)[:count]]
        logits = uniform(count * experts, *SUBNORMAL_LOGITS).view(count, experts).to(torch.bfloat16).double()
        hidden_states[subnormal] = with_logits(draw(count), logits).to(torch.bfloat16)
    # The first and the last token carry the two ends of the vocabulary (the table's first and last rows), drawing
    # no random number.
    input_ids[0] = 0
    input_ids[-1] = vocab - 1
    # Their hidden states set their 6 experts' logits to PIN_LOGITS (in ascending expert id; the other logits as
    # drawn), keeping the token's norm, so that their weights and gradients are the same kind in every draw.
    pins = torch.tensor([0, tokens - 1], device=device)
    rows = hidden_states[pins].float()
    logits = rows.double() @ weight64.T
    logits.scatter_(1, tid2eid[input_ids[pins]].sort(dim=-1).values,
                    torch.tensor(PIN_LOGITS, dtype=torch.float64, device=device).expand(2, -1))
    hidden_states[pins] = with_logits(rows, logits).to(torch.bfloat16)

    # Root mean square: E[exp(0.5 z)^2] = exp(0.5), and the shared and own parts add variances.
    rms = GRAD_RMS_PER_CHANNEL * hidden ** 0.5
    token_scale = normal(tokens, 1).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = normal(tokens, TOP_K) + GRAD_SHARED * normal(tokens, 1)
    grad *= token_scale * (rms / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5)
    grad[saturated] *= SATURATED_GRAD_SCALE
    if small_scores is not None:
        grad[small_scores] *= TAIL_GRAD_SCALE
    # The first and the last token's rows: PIN_SCALE sqrt(n_tokens) times rms, with alternating signs in ascending
    # expert id (drawing no random number), so that either row left out or wrong shows in both gradients at every
    # size and the renormalization's backward cancels at none of their experts.
    grad[[0, -1]] = PIN_SCALE * tokens ** 0.5 * rms * torch.tensor(PIN_SIGNS, dtype=grad.dtype, device=device)
    # The loss's reduction, a fair coin drawn after the gradient's own values: a token-sum loss's magnitude or a
    # token-mean's.
    if bool(torch.rand((), generator=generator, device=device) < 0.5):
        grad *= TOKEN_SUM_SCALE
    # Last, among the ordinary tokens (never the first or last token nor a constructed row): one in 8 on average a
    # further 2^-20 smaller (a confidently predicted token) and max(1, n_tokens // 64) of the others exactly zero
    # (left out of the loss).
    ordinary = torch.ones(tokens, dtype=torch.bool, device=device)
    ordinary[0] = ordinary[-1] = False
    ordinary[saturated] = False
    for rows in (small_scores, deep_tail, subnormal):
        if rows is not None:
            ordinary[rows] = False
    confident = ordinary & (torch.rand(tokens, generator=generator, device=device) < CONFIDENT_SHARE)
    grad[confident] *= CONFIDENT_SCALE
    free = (ordinary & ~confident).nonzero().squeeze(-1)
    zero = free[torch.randperm(free.numel(), generator=generator, device=device)[:max(1, tokens // ZERO_EVERY)]]
    grad[zero] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "input_ids": input_ids, "tid2eid": tid2eid,
            "grad_topk_weights": grad.to(torch.bfloat16)}
