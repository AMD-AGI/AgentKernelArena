"""Hidden states and gate weight of Qwen3-30B-A3B's MoE router (Qwen3MoeTopKRouter).

hidden_states is the post-attention RMS norm's output: normal, each channel scaled by exp(0.45 z), z standard
normal (the spread of the trained norm weights), except 8 random outlier channels at 8 times the median scale,
normalized to unit mean square. It has no shared mean.

weight follows the shape of the trained router weights: every expert's row is a common row m plus its own part
r_e. r_e is normal, each column scaled by exp(0.18 z), except one column in 7 (chosen at random) scaled by
4 exp(0.65 z) (the trained weights' column norms: most within 0.6 to 1.5 times their median, a tail to 10 to 25
times it), and each row by exp(0.13 z). It is scaled so that a token's logits have a standard deviation of about
1.5 across the experts. m has the same column profile and a norm of 0.72 times the median row norm, as in the
trained weights: it adds one value to all of a token's logits (a standard deviation of about 1.6 over the
tokens), which leaves the softmax unchanged but sets the logits' magnitude, and so their bfloat16 rounding.

Rows of hidden_states whose top-8 choice is ambiguous are redrawn, because the module rounds the logits to
bfloat16, a kernel may not, and topk_ids is compared exactly. A logit's tolerance is the half bfloat16 unit in
the last place at its magnitude plus its accumulation tolerance, 2^-16 times the sum of |hidden_states x weight|
over the channels; a row is ambiguous unless each chosen expert's logit minus its tolerance exceeds each other
expert's logit plus its tolerance. A row is redrawn too when a chosen logit of magnitude MIDPOINT_FLOOR or more lies
within its accumulation tolerance of a bfloat16 rounding midpoint, so that implementations that round the logits to
bfloat16 after any float32 accumulation order round them as the module does, and when its 8th logit lies more than
80 below its largest, so that the chosen probabilities stay normal float32 numbers.

Cases whose id ends in "_saturated" move one token in 32 (at least 1; never the last token, always the
second-to-last) toward 8 random experts: the token gains the combination of the experts' rows, less the common row's
direction, that raises those experts' logits by one amount, so that they keep their own spread below a largest one
drawn between 96 and 127, and leaves the other experts' logits unchanged. Another token in 32 (always the
third-to-last) is moved likewise and then along the combination of the experts' rows that lowers every logit alike,
so that its largest logit is drawn between -127 and -96. The rows' largest logits so span more than 192: exp
overflows float32 past 88.7 and underflows about 103 below zero, so neither an unshifted softmax, nor one shifted by
any single constant, nor one that subtracts the row maximum only where it is positive keeps every row in range; a
shift per row by its maximum does, and so does one by any other of its chosen logits (a row's 8th logit lies at most
80 below its largest, above), while the tokens' weights stay spread over their experts. Cases whose id ends in
"_collapsed" model a router that has collapsed onto 4 experts: every token also carries a component 16 v along a
random unit vector v, and 4 random experts' rows also carry (4.5, 5, 5.5, 6) / 16 v, so those experts' logits are
raised by 4.5 to 6 for every token.
"""
import torch

TOP_K = 8
CHANNEL_SPREAD = 0.45
OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 8.0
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
SATURATED_EVERY = 16  # one row in 32 lifted, one in 32 lifted and then lowered
SATURATED_LOGIT = (96.0, 127.0)
SHARED_NORM = 16.0
HOT_BOOSTS = (4.5, 5.0, 5.5, 6.0)
CHUNK = 32768
MAX_REDRAWS = 100


def _half_ulp(x):
    """Half the bfloat16 unit in the last place at magnitude x (x > 0)."""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - 9)


def _ambiguous(rows, weight):
    """Whether each row (float64) has an ambiguous top-8 choice or an 8th logit too far below its largest."""
    logits = rows @ weight.T
    accumulation = ACCUMULATION * (rows.abs() @ weight.abs().T)
    tolerance = _half_ulp(logits.abs() + accumulation) + accumulation
    order = logits.argsort(dim=-1, descending=True)
    chosen, others = order[:, :TOP_K], order[:, TOP_K:]
    low = (logits - tolerance).gather(1, chosen).amin(dim=-1)
    high = (logits + tolerance).gather(1, others).amax(dim=-1)
    span = logits.gather(1, order[:, :1]) - logits.gather(1, order[:, TOP_K - 1:TOP_K])
    # A chosen logit of magnitude MIDPOINT_FLOOR or more within its accumulation tolerance of a bfloat16 rounding
    # midpoint: implementations that round the logits to bfloat16 after another accumulation order round it apart.
    magnitude = logits.gather(1, chosen).abs()
    _, exponent = torch.frexp(magnitude)
    unit = torch.ldexp(torch.ones_like(magnitude), exponent - 8)
    position = magnitude / unit
    to_midpoint = (position - position.floor() - 0.5).abs() * unit
    midpoint = ((to_midpoint <= accumulation.gather(1, chosen)) & (magnitude >= MIDPOINT_FLOOR)).any(dim=-1)
    return (low <= high) | (span.squeeze(-1) > MAX_SPAN) | midpoint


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
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = (
        OUTLIER_SCALE * scale.median())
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
    common_unit = common / common.norm()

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
        if shared is not None:
            rows += SHARED_NORM * shared
        return rows

    # 1: the row's largest logit is lifted into SATURATED_LOGIT; -1: then all its logits are lowered alike into
    # -SATURATED_LOGIT.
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
        # The experts' rows less the common row's direction, and their Gram matrix (float64, on the CPU).
        basis = weight64 - (weight64 @ common_unit).unsqueeze(-1) * common_unit
        gram = (basis @ basis.T).cpu()
        # The least-norm combination of the experts' rows that moves every expert's logit by one:
        # weight @ shift = 1.
        ones = torch.ones(experts, 1, dtype=torch.float64)
        shift = (weight64.T @ torch.linalg.solve((weight64 @ weight64.T).cpu(), ones).to(device)).squeeze(-1)

    def saturate(rows, lowered):
        """Move each row (float32) so that TOP_K random experts' logits lie up to SATURATED_LOGIT.

        The row gains the combination of the experts' rows, less the common row's direction, that raises those
        experts' logits by one amount, so that they keep their own spread below a largest one drawn in
        SATURATED_LOGIT, and leaves the other experts' logits unchanged (solved in float64, on the CPU). Rows
        where lowered is set are then moved along shift, which lowers every logit alike, so that their largest
        lies in -SATURATED_LOGIT.
        """
        logits = rows.double() @ weight64.T
        count = rows.shape[0]
        chosen = torch.rand(count, experts, generator=generator, device=device).argsort(dim=-1)[:, :TOP_K]
        own = logits.gather(1, chosen)
        low, high = SATURATED_LOGIT
        top = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        lift = torch.zeros(count, experts, dtype=torch.float64, device=device).scatter_(
            1, chosen, (top - own.amax(dim=-1, keepdim=True)).expand(-1, TOP_K))
        coefficients = torch.linalg.solve(gram, lift.T.cpu()).to(device)
        moved = rows.double() + coefficients.T @ basis
        bottom = low + (high - low) * torch.rand(count, 1, generator=generator, device=device, dtype=torch.float64)
        moved += torch.where(lowered.unsqueeze(-1), -(top + bottom), 0.0) * shift
        return moved.float()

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
    return {"hidden_states": hidden_states, "weight": weight}
