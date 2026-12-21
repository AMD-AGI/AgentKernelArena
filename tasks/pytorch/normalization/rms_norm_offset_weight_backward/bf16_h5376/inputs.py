"""Draws the Gemma 3 27B RMSNorm backward's inputs: the forward's hidden states, the offset norm weight and the output
gradient.

x: per token, a per-token scale 2^U(-9, 6), stratified over the tokens (rows from near epsilon up to deep
residual-stream rows in every case), times a per-channel scale exp(0.25 z) times (a per-channel mean m_c + a standard
normal), with m_c = 0.5 z: a fixed mean direction shared by every token. 8 channels have m_c = +-1, so they mostly keep
one sign. One token in 256 (at least one) carries a massive activation of 2^U(7, 11) times its scale in two channels,
each channel with one sign.
weight: the module scales by 1 + weight, so the effective scale 1 + weight is drawn and weight = (scale - 1) rounded
to bfloat16. The scale has a median of 2^U(-5, 6) with a log-normal spread exp(z); 1/64 of the channels are near
zero (either sign), 1/128 negative and 1/256 2^U(3, 6) times larger.
grad_out: normal with standard deviation g times a per-token scale 2^U(-2, 2) (2^U(1, 2) on the last 256 tokens, the
last half below 512 tokens), where g is 2^-20 (a token-mean loss) or 2^-8 (a token-sum loss, 2^12 times larger),
chosen per draw by a fair coin. One row in 8, drawn among the tokens without a massive activation, adds a component of
the same size along the normalized input x_hat, so the projection term of grad_x is as large as the direct term there.
Another row in 8, neither radial nor massive nor among the last 256 tokens (the last half below 512 tokens), is 2^-20
times smaller: a token the model already predicts confidently. After the coin, one row in 128 (at least one), drawn
among the tokens that are neither massive nor among those last tokens, is set exactly to zero: a token left out of the
loss.
"""
import torch

CHANNEL_SPREAD = 0.25  # log standard deviation of the per-channel scale
SIGNED_CHANNELS = 8  # channels whose mean is +-1
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
SCALE_SPREAD = 1.0
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 64, 128, 256
TOKEN_MEAN_GRAD, TOKEN_SUM_GRAD = 2.0 ** -20, 2.0 ** -8  # grad_out scale of a token-mean and of a token-sum loss
TINY_ROW_FRACTION, TINY_SCALE = 8, 2.0 ** -20  # one grad_out row in TINY_ROW_FRACTION is TINY_SCALE times smaller
RADIAL_ROW_FRACTION = 8  # one grad_out row in RADIAL_ROW_FRACTION has a component along x_hat
ZERO_ROW_FRACTION = 128  # one grad_out row in ZERO_ROW_FRACTION is zero
TAIL_TOKENS = 256  # the last TAIL_TOKENS tokens (the last half below 512 tokens): no tiny or zero grad_out row,
TAIL_SCALE = (1.0, 2.0)  # and a per-token grad_out scale of 2^U(TAIL_SCALE)
EPSILON = 1.0e-6  # rms_norm_eps of Gemma 3 27B, for the radial rows' x_hat


def make_inputs(case, inputs, generator, device):
    n_tokens, hidden_size = case["axes"]["n_tokens"], case["axes"]["hidden_size"]

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, generator=generator, device=device, dtype=torch.float32)

    def sign(*shape):
        return torch.randint(0, 2, shape, generator=generator, device=device).float().mul_(2).sub_(1)

    channels = torch.randperm(hidden_size, generator=generator, device=device)
    signed = channels[:SIGNED_CHANNELS]
    massive_channels = channels[SIGNED_CHANNELS:SIGNED_CHANNELS + 2]
    channel_scale = torch.exp(CHANNEL_SPREAD * normal(hidden_size))
    channel_mean = CHANNEL_MEAN * normal(hidden_size)
    channel_mean[signed] = sign(SIGNED_CHANNELS)
    # Stratified: the n_tokens scale exponents fall one in each of n_tokens equal slices of [-9, 6), in random order,
    # so every case holds rows from near epsilon to the deepest residual-stream rows.
    strata = torch.randperm(n_tokens, generator=generator, device=device).float()[:, None]
    token_scale = torch.exp2(-9.0 + 15.0 * (strata + uniform(0.0, 1.0, n_tokens, 1)) / n_tokens)
    x = normal(n_tokens, hidden_size).add_(channel_mean).mul_(channel_scale).mul_(token_scale)
    count = max(1, n_tokens // MASSIVE_TOKEN_FRACTION)
    order = torch.randperm(n_tokens, generator=generator, device=device)
    massive_tokens = order[:count]
    massive = sign(1, 2) * torch.exp2(uniform(7.0, 11.0, count, 2)) * token_scale[massive_tokens]
    x[massive_tokens[:, None], massive_channels[None, :]] = massive
    x = x.to(torch.bfloat16)

    scale = torch.exp2(uniform(-5.0, 6.0, 1)) * torch.exp(SCALE_SPREAD * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    scale[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    scale[special[near_zero:near_zero + negative]] *= -1.0
    scale[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(3.0, 6.0, large))
    weight = (scale - 1.0).to(torch.bfloat16)

    grad_out = normal(n_tokens, hidden_size)
    # The radial rows come from the rest of the shuffled order, so none of them carries a massive activation.
    radial = order[count:count + n_tokens // RADIAL_ROW_FRACTION]
    rows = x[radial].float()
    x_hat = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + EPSILON)
    grad_out[radial] += sign(radial.numel(), 1) * x_hat
    del rows, x_hat
    row_scale = torch.exp2(uniform(-2.0, 2.0, n_tokens, 1))
    last = n_tokens - min(TAIL_TOKENS, n_tokens // 2)
    row_scale[last:] = torch.exp2(uniform(*TAIL_SCALE, n_tokens - last, 1))
    # The tiny rows come from the shuffled order after the massive and the radial tokens, before the last tokens.
    rest = order[count + radial.numel():]
    tiny = rest[rest < last][:max(1, n_tokens // TINY_ROW_FRACTION)]
    row_scale[tiny] *= TINY_SCALE
    # The loss's magnitude is a fair coin per draw; a power-of-two scale leaves every rounding unchanged.
    token_sum = bool(torch.randint(0, 2, (1,), generator=generator, device=device).item())
    grad_out.mul_(row_scale.mul_(TOKEN_SUM_GRAD if token_sum else TOKEN_MEAN_GRAD))
    # Zero rows, drawn after the coin among the tokens that are not massive and not among the last tokens.
    candidates = order[count:]
    candidates = candidates[candidates < last]
    pick = torch.randperm(candidates.numel(), generator=generator, device=device)
    grad_out[candidates[pick[:max(1, n_tokens // ZERO_ROW_FRACTION)]]] = 0.0
    return {"x": x, "weight": weight, "grad_out": grad_out.to(torch.bfloat16)}
