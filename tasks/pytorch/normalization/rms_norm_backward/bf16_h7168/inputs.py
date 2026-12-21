"""Draws the RMSNorm backward's inputs: hidden states with a mean direction, the norm weight, the output gradient and
the per-token rsigma the forward saved.

x: per token, a per-token scale 2^U(-9, 6), stratified over the tokens (rows from near epsilon up to deep
residual-stream rows in every case), times a per-channel scale exp(0.25 z) times (a per-channel mean m_c + a standard
normal), with m_c = 0.5 z: a fixed mean direction shared by every token. 8 channels have m_c = +-1, so they mostly keep
one sign. One token in 256 (at least one) carries a massive activation of 2^U(7, 11) times its scale in two channels,
each channel with one sign; the first of them takes its scale from 2^U(5.5, 6) and its first massive value from
2^U(10.75, 11) times that scale, so x passes float16's largest value (65504) in every draw.
gamma: a median of 2^U(-7, -1) with a log-normal spread exp(s z), s = U(0.15, 0.7); 1/1024 of the channels are near
zero (either sign), 1/512 negative and 1/512 2^U(1, 4.5) times larger: synthetic (README.md), its median below 1.
dy: normal with standard deviation g times a per-token scale 2^U(-2, 2), where g is 2^-20 (a token-mean loss) or
2^-8 (a token-sum loss, 2^12 times larger), chosen per draw by a fair coin. One row in 8, drawn among the tokens
without a massive activation, adds a component of the same size along the normalized input x_hat, so the projection
term of dx is as large as the direct term there. Another row in 8, neither radial nor massive nor among the last 256
tokens (the last half below 512 tokens), is 2^-20 times smaller: a token the model already predicts confidently.
After the coin, one row in 128 (at least one), drawn among the tokens that are neither massive nor among the last 256
(the last half below 512 tokens), is set exactly to zero: a token left out of the loss. The last tokens' rows thus
keep an ordinary magnitude in every draw.
rsigma: rsqrt(mean(x^2) + 1e-6), computed from the bfloat16 x in float32 as DeepseekV3RMSNorm.forward computes it.
"""
import torch

EPSILON = 1.0e-6  # rms_norm_eps of DeepSeek-V3
CHANNEL_SPREAD = 0.25  # log standard deviation of the per-channel scale
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
SIGNED_CHANNELS = 8  # channels whose mean is +-1
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
TOP_TOKEN_SCALE = (5.5, 6.0)  # log2 range of the first massive token's scale, the top of 2^U(-9, 6)
TOP_MASSIVE_SCALE = (10.75, 11.0)  # log2 range of its first massive value over that scale, the top of 2^U(7, 11)
GAMMA_MEDIAN = (-7.0, -1.0)  # log2 range of the norm weight's median
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 1024, 512, 512
TOKEN_MEAN_GRAD, TOKEN_SUM_GRAD = 2.0 ** -20, 2.0 ** -8  # dy scale of a token-mean and of a token-sum loss
TINY_ROW_FRACTION, TINY_SCALE = 8, 2.0 ** -20  # one dy row in TINY_ROW_FRACTION is TINY_SCALE times smaller
RADIAL_ROW_FRACTION = 8  # one dy row in RADIAL_ROW_FRACTION has a component along x_hat
ZERO_ROW_FRACTION = 128  # one dy row in ZERO_ROW_FRACTION is zero
ORDINARY_TAIL = 256  # the last ORDINARY_TAIL tokens (the last half below 512) hold no tiny and no zero dy row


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
    count = max(1, n_tokens // MASSIVE_TOKEN_FRACTION)
    order = torch.randperm(n_tokens, generator=generator, device=device)
    massive_tokens = order[:count]
    token_scale[massive_tokens[:1]] = torch.exp2(uniform(*TOP_TOKEN_SCALE, 1, 1))
    x = normal(n_tokens, hidden_size).add_(channel_mean).mul_(channel_scale).mul_(token_scale)
    magnitude = torch.exp2(uniform(7.0, 11.0, count, 2))
    magnitude[0, 0] = torch.exp2(uniform(*TOP_MASSIVE_SCALE, 1))
    x[massive_tokens[:, None], massive_channels[None, :]] = sign(1, 2) * magnitude * token_scale[massive_tokens]
    x = x.to(torch.bfloat16)

    # DeepseekV3RMSNorm.forward: hidden_states.to(float32).pow(2).mean(-1, keepdim=True), rsqrt(variance + eps).
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    rsigma = torch.rsqrt(variance + EPSILON)
    del variance

    spread = uniform(0.15, 0.7, 1)
    gamma = torch.exp2(uniform(*GAMMA_MEDIAN, 1)) * torch.exp(spread * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    gamma[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    gamma[special[near_zero:near_zero + negative]] *= -1.0
    gamma[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(1.0, 4.5, large))

    dy = normal(n_tokens, hidden_size)
    # The radial rows come from the rest of the shuffled order, so none of them carries a massive activation.
    radial = order[count:count + n_tokens // RADIAL_ROW_FRACTION]
    dy[radial] += sign(radial.numel(), 1) * hidden_states[radial] * rsigma[radial]
    row_scale = torch.exp2(uniform(-2.0, 2.0, n_tokens, 1))
    # The tiny and the zero rows come from the shuffled order after the massive and the radial tokens, outside the
    # last tokens.
    head = n_tokens - min(ORDINARY_TAIL, n_tokens // 2)
    candidates = order[count + radial.numel():]
    candidates = candidates[candidates < head]
    tiny = candidates[:max(1, n_tokens // TINY_ROW_FRACTION)]
    row_scale[tiny] *= TINY_SCALE
    # The loss's magnitude is a fair coin per draw; a power-of-two scale leaves every rounding unchanged.
    token_sum = bool(torch.randint(0, 2, (1,), generator=generator, device=device).item())
    dy.mul_(row_scale.mul_(TOKEN_SUM_GRAD if token_sum else TOKEN_MEAN_GRAD))
    # Zero rows, drawn after the coin among the tokens that are not massive and not among the last ones.
    candidates = order[count:]
    candidates = candidates[candidates < head]
    pick = torch.randperm(candidates.numel(), generator=generator, device=device)
    dy[candidates[pick[:max(1, n_tokens // ZERO_ROW_FRACTION)]]] = 0.0
    return {"dy": dy.to(torch.bfloat16), "x": x, "gamma": gamma.to(torch.bfloat16), "rsigma": rsigma.squeeze(-1)}
