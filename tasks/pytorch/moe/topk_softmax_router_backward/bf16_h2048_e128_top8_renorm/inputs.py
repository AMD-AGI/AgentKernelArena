"""Hidden states, gate weight and routing-weight gradient of Qwen3-30B-A3B's MoE router (Qwen3MoeTopKRouter).

hidden_states and weight are drawn as in the router's forward task, except for token-sparse spikes instead of
outlier channels, the saturated tokens and the redraw of nearly one-hot rows (below).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.45 z), z standard
normal (the spread of the trained norm weights), normalized to unit mean square. It has no shared mean. One token
in 32 on average is a spike token: its values in 8 random channels, the same for every spike token, are 8 times
the median channel scale with a fixed sign per channel, so that the rows of grad_weight stay even. Cases whose id
ends in "_outliers" keep the forward task's persistent outlier channels instead: those 8 channels are scaled to 8
times the median scale on every token (before the normalization), and no token is a spike token.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part
r_e. r_e is normal, each column scaled by exp(0.18 z), except one column in 7 (chosen at random) scaled by
4 exp(0.65 z) (the trained weights' column norms: most within 0.6 to 1.5 times their median, a tail to 10 to 25
times it), and each row by exp(0.13 z). It is scaled so that a token's logits have a standard deviation of about
1.5 across the experts. m has the same column profile and a norm of 0.72 times the median row norm, as in the
trained weights: it adds one value to all of a token's logits (a standard deviation of about 1.6 over the
tokens), which leaves the softmax unchanged but sets the logits' magnitude, and so their bfloat16 rounding.

Rows of hidden_states whose top-8 choice is ambiguous are redrawn, because the module rounds the logits to bfloat16,
a kernel may not, and the backward's choice of experts must be the reference's. A logit's tolerance is the half
bfloat16 unit in the last place at its magnitude plus its accumulation tolerance, 2^-16 times the sum of
|hidden_states x weight| over the channels; a row is ambiguous unless each chosen expert's logit minus its tolerance
exceeds each other expert's logit plus its tolerance. A row is redrawn too when a chosen logit of magnitude
MIDPOINT_FLOOR or more lies within its accumulation tolerance of a bfloat16 rounding midpoint, so that
implementations that round the logits to bfloat16 after any float32 accumulation order round them as the module
does; when its 9th logit lies more than 80 below its largest, so that the 8th and 9th probabilities stay normal
float32 numbers; and when its largest weight lies within 2^-16 of 1: there the gradient at the largest weight, sum
over the others of w_j (g_1 - g_j), is so much smaller than g_1 that w * (g - sum(g w)) evaluated in float32 cancels
to an error of about the module's own bfloat16 rounding of the gradient, growing as 1 / (1 - largest weight).

Cases whose id ends in "_saturated" make one token in 16 (at least 2) saturated, never the last token and always the
second- and third-to-last: its row is scaled by 3 and then moved along the least-norm direction that raises all 128
logits equally, so that its largest logit is drawn between 90 and 120 (raised: half of them, the second-to-last
token among them) and between -120 and -90 (lowered: the other half, the third-to-last among them), while the
softmax (and the gradient) stays that of the scaled row. exp overflows float32 in the raised rows unless the softmax
subtracts the row maximum, and underflows in the lowered rows, whose logits all lie far below 0, unless it subtracts
it there too: the rows' largest logits span more than 192, so no single constant shift keeps every row in range.
Cases whose id ends in "_collapsed" model a router that has collapsed onto 4 experts: every token also carries a
component 16 v along a random unit vector v, and 4 random experts' rows also carry (4.5, 5, 5.5, 6) / 16 v, so those
experts' logits are raised by 4.5 to 6 for every token.

grad_topk_weights (one value per chosen expert, in the ascending expert-id order of topk_weights) is what the routed
experts' backward returns, grad_out[t] . expert_e(hidden_states[t]): with the residual-stream gradient at about
2^-20 per element (a token-mean loss in bfloat16 training without loss scaling) and expert outputs of order 0.5 over
2048 channels, a root mean square of 2^-15. Each token's row is scaled by exp(0.5 z) (tokens weigh differently in
the loss) and its 8 values share a component (correlation 1/3 between two of them), which the softmax's backward
removes: only the differences between a token's 8 values reach the logits. A saturated token's row is divided by its
hidden state's root mean square (about 4) and scaled by 2^-3, so that its terms in grad_weight are an eighth of any
other token's: the module's error in these rows, up to tens of percent, would otherwise set grad_weight's accuracy
in these cases. Cases whose id ends in "_hardtail" make the last 256 tokens' rows 16 times an ordinary row without
its per-token scale, so that a tail left out of grad_weight's sum over the tokens carries a measurable share of it.
Then, in this order: one token in 8 on average is a confidently predicted token, its row a further 2^-20 smaller; a
fair coin per draw makes the loss a token sum, every row 2^12 times larger; and max(2, n_tokens // 1024) tokens are
left out of the loss, their rows exactly zero. Neither confident nor zero rows fall among the last min(256, n_tokens
// 2) tokens."""
import torch

TOP_K = 8
CHANNEL_SPREAD = 0.45
SPIKE_EVERY = 32  # one token in SPIKE_EVERY, on average, is a spike token
SPIKE_CHANNELS = 8
SPIKE_SCALE = 8.0
COLUMN_SPREAD = 0.18
WIDE_COLUMN_EVERY = 7
WIDE_COLUMN_SCALE = 4.0
WIDE_COLUMN_SPREAD = 0.65
ROW_SPREAD = 0.13
LOGIT_STD = 1.5
COMMON_RATIO = 0.72  # norm of the common row over the median row norm
ACCUMULATION = 2.0 ** -16
MAX_SPAN = 80.0
MIDPOINT_FLOOR = 1.0
ONE_HOT_MARGIN = 2.0 ** -16  # the largest weight stays at most 1 - ONE_HOT_MARGIN
SATURATED_EVERY = 16
SATURATED_LOGIT = (90.0, 120.0)
SATURATED_SCALE = 3.0
SATURATED_GRAD = 2.0 ** -3  # a saturated token's gradient scale against an ordinary token's
SHARED_NORM = 16.0
HOT_BOOSTS = (4.5, 5.0, 5.5, 6.0)
CHUNK = 32768
MAX_REDRAWS = 100
GRAD_RMS = 2.0 ** -15
GRAD_TOKEN_SPREAD = 0.5
GRAD_SHARED = 0.5 ** 0.5  # standard deviation of a row's shared component over that of each value's own part
TAIL = 256
HARDTAIL = 16.0
CONFIDENT_EVERY = 8
CONFIDENT_SCALE = 2.0 ** -20
TOKEN_SUM = 2.0 ** 12
ZERO_EVERY = 1024


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _ambiguous(rows, weight):
    """Whether each row (float64) has an ambiguous top-8 choice, a 9th logit too far below its largest or a
    largest weight within ONE_HOT_MARGIN of 1."""
    logits = rows @ weight.T
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    tolerance = _half_ulp(logits.abs() + accumulation) + accumulation
    order = logits.argsort(dim=-1, descending=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    span = logits.gather(1, order[:, :1]) - logits.gather(1, order[:, TOP_K:TOP_K + 1])
    # 1 - (largest weight) = rest / (1 + rest), rest = sum of exp(l_k - l_1) over the 2nd to 8th chosen logits.
    top = logits.gather(1, order[:, :TOP_K])
    rest = (top[:, 1:] - top[:, :1]).exp().sum(dim=-1)
    # A chosen logit of magnitude MIDPOINT_FLOOR or more within its accumulation tolerance of a bfloat16 rounding
    # midpoint: implementations that round the logits to bfloat16 after another accumulation order round it apart.
    magnitude = top.abs()
    _, exponent = torch.frexp(magnitude)
    unit = torch.ldexp(torch.ones_like(magnitude), exponent - 8)
    position = magnitude / unit
    to_midpoint = (position - position.floor() - 0.5).abs() * unit
    midpoint = ((to_midpoint <= accumulation.gather(1, chosen)) & (magnitude >= MIDPOINT_FLOOR)).any(dim=-1)
    return ((low <= high) | (span.squeeze(-1) > MAX_SPAN) | (rest < ONE_HOT_MARGIN / (1 - ONE_HOT_MARGIN))
            | midpoint)


def _redraw_rows(states, weight):
    """Indices of the rows of states (bfloat16) to redraw."""
    bad = []
    for start in range(0, states.shape[0], CHUNK):
        bad.append(_ambiguous(states[start:start + CHUNK].double(), weight).nonzero().flatten() + start)
    return torch.cat(bad)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, experts = axes["n_tokens"], axes["hidden_size"], axes["n_experts"]

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    scale = normal(hidden).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    spike_channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    spike_values = (SPIKE_SCALE * scale.median()
                    * torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1))
    outliers = case["id"].endswith("_outliers")
    if outliers:  # the forward task's outlier channels: the spike channels' scale raised on every token
        scale[spike_channels] = SPIKE_SCALE * scale.median()
        scale /= scale.square().mean().sqrt()

    columns = normal(hidden, dtype=torch.float64).mul_(COLUMN_SPREAD).exp_()
    wide = torch.randperm(hidden, generator=generator, device=device)[:hidden // WIDE_COLUMN_EVERY]
    columns[wide] = WIDE_COLUMN_SCALE * normal(wide.numel(), dtype=torch.float64).mul_(WIDE_COLUMN_SPREAD).exp_()
    own = normal(experts, hidden, dtype=torch.float64) * columns
    own *= normal(experts, 1, dtype=torch.float64).mul_(ROW_SPREAD).exp_()
    # A token's logits across the experts have variance sum_c h_c^2 own_ec^2 averaged over e: about LOGIT_STD^2.
    own *= LOGIT_STD / (scale.double().square() * own.square().mean(dim=0)).sum().sqrt()
    common = normal(hidden, dtype=torch.float64) * columns
    # |m| = COMMON_RATIO |row| with |row|^2 = |m|^2 + |r_e|^2.
    median_own = own.norm(dim=1).median()
    common *= COMMON_RATIO / (1 - COMMON_RATIO ** 2) ** 0.5 * median_own / common.norm()
    weight = own + common

    shared = None
    if case["id"].endswith("_collapsed"):
        shared = normal(hidden)
        shared /= shared.norm()
        hot = torch.randperm(experts, generator=generator, device=device)[:len(HOT_BOOSTS)]
        boosts = torch.tensor(HOT_BOOSTS, dtype=torch.float64, device=device)
        weight[hot] += (boosts / SHARED_NORM).unsqueeze(-1) * shared.double()
    weight = weight.to(torch.bfloat16)
    weight64 = weight.double()

    def draw(count):
        rows = normal(count, hidden).mul_(scale)
        if not outliers:
            spikes = torch.rand(count, generator=generator, device=device) < 1 / SPIKE_EVERY
            rows[spikes.nonzero()[:, :1], spike_channels] = spike_values
        if shared is not None:
            rows += SHARED_NORM * shared
        return rows

    # 1: the row's logits are shifted so that the largest lies in SATURATED_LOGIT; -1: in -SATURATED_LOGIT.
    saturated = torch.zeros(tokens, dtype=torch.int8, device=device)
    if case["id"].endswith("_saturated"):
        # Never the last token; the second- and third-to-last tokens always, raised and lowered, so that a last
        # partial tile of 3 or more rows holds both kinds.
        count = max(2, tokens // SATURATED_EVERY)
        picked = torch.randperm(tokens - 1, generator=generator, device=device)[:count]
        saturated[picked[:(count + 1) // 2]] = 1
        saturated[picked[(count + 1) // 2:]] = -1
        saturated[tokens - 2] = 1
        saturated[tokens - 3] = -1

    shift = None
    if case["id"].endswith("_saturated"):
        # The least-norm direction that raises every expert's logit by 1: weight @ shift = 1.
        gram = weight64 @ weight64.T
        ones = torch.ones(experts, dtype=torch.float64, device=device)
        solution = torch.linalg.solve(gram, ones)
        solution += torch.linalg.solve(gram, ones - gram @ solution)
        shift = weight64.T @ solution
        if float((weight64 @ shift - 1).abs().max()) > 1e-9:
            raise RuntimeError("the shift direction does not raise every logit equally")

    def saturate(rows, lowered):
        """Scale each row (float32) by SATURATED_SCALE and shift all its logits so that the largest lies in
        SATURATED_LOGIT, or in -SATURATED_LOGIT where lowered is set."""
        rows = rows * SATURATED_SCALE
        top = (rows.double() @ weight64.T).amax(dim=-1)
        low, high = SATURATED_LOGIT
        target = low + (high - low) * torch.rand(rows.shape[0], generator=generator, device=device,
                                                 dtype=torch.float64)
        target = torch.where(lowered, -target, target)
        return rows + ((target - top).unsqueeze(-1) * shift).float()

    def fill(index):
        rows = draw(index.numel())
        hot = saturated[index] != 0
        if bool(hot.any()):
            rows[hot] = saturate(rows[hot], saturated[index][hot] < 0)
        return rows.to(torch.bfloat16)

    hidden_states = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK):
        index = torch.arange(start, min(start + CHUNK, tokens), device=device)
        hidden_states[index] = fill(index)
    bad = _redraw_rows(hidden_states, weight64)
    for _ in range(MAX_REDRAWS):
        if bad.numel() == 0:
            break
        hidden_states[bad] = fill(bad)
        bad = bad[_redraw_rows(hidden_states[bad], weight64)]
    if bad.numel():
        raise RuntimeError(f"{bad.numel()} rows keep an ambiguous top-8 choice after {MAX_REDRAWS} redraws")

    # Root mean square GRAD_RMS: E[exp(0.5 z)^2] = exp(0.5) and the shared and own parts add variances.
    token_scale = normal(tokens, 1).mul_(GRAD_TOKEN_SPREAD).exp_()
    grad = normal(tokens, TOP_K).add_(normal(tokens, 1).mul_(GRAD_SHARED)).mul_(token_scale)
    grad *= GRAD_RMS / ((1 + GRAD_SHARED ** 2) * torch.e ** (2 * GRAD_TOKEN_SPREAD ** 2)) ** 0.5
    hot = saturated != 0
    if bool(hot.any()):
        # A saturated token's terms in grad_weight an eighth of an ordinary token's: its gradient is divided by
        # its hidden state's root mean square (about 4 instead of 1) and scaled by SATURATED_GRAD.
        grad[hot] *= SATURATED_GRAD / hidden_states[hot].float().square().mean(dim=-1, keepdim=True).sqrt()
    # The last TAIL tokens (at most half the tokens) are ordinary: never confident, never left out of the loss.
    tail = min(TAIL, tokens // 2)
    if case["id"].endswith("_hardtail"):
        # The last TAIL tokens' rows HARDTAIL times an ordinary row, without the per-token spread, so that a tail
        # left out of grad_weight's sum over the tokens carries a measurable share of it.
        grad[tokens - tail:] *= HARDTAIL / token_scale[tokens - tail:]
    # Confidently predicted tokens: one in CONFIDENT_EVERY on average, a further CONFIDENT_SCALE smaller.
    confident = torch.rand(tokens, generator=generator, device=device) < 1 / CONFIDENT_EVERY
    confident[tokens - tail:] = False
    grad[confident] *= CONFIDENT_SCALE
    # The loss's reduction, by a fair coin per draw: a token mean (as above) or a token sum, 2^12 times larger.
    if bool(torch.rand(1, generator=generator, device=device) < 0.5):
        grad *= TOKEN_SUM
    # Tokens left out of the loss (padding, unlabelled tokens): exactly zero rows, drawn last.
    zero = torch.randperm(tokens - tail, generator=generator, device=device)[:max(2, tokens // ZERO_EVERY)]
    grad[zero] = 0.0
    return {"hidden_states": hidden_states, "weight": weight, "grad_topk_weights": grad.to(torch.bfloat16)}
