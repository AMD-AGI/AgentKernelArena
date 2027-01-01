"""Draws the Gemma 3 27B RMSNorm forward's inputs: hidden states with a mean direction and the offset norm weight.

x: per token, a per-token scale 2^U(-9, 6), stratified over the tokens (rows from near epsilon up to deep
residual-stream rows in every case), times a per-channel scale exp(0.5 z) times (a per-channel mean m_c + a standard
normal), with m_c = 0.5 z: a fixed mean direction shared by every token. 8 outlier channels are 16x larger, with
m_c = +-1. One token in 256 (at least one) carries a massive activation of 2^U(7, 11) times its scale in two channels,
each channel with one sign.
weight: the module scales by 1 + weight, so the effective scale 1 + weight is drawn and weight = (scale - 1) rounded
to bfloat16. The scale has a median of 2^U(-5, 6) with a log-normal spread exp(z); 1/64 of the channels are near
zero (either sign), 1/128 negative and 1/256 2^U(3, 6) times larger.
Cases whose id ends in _f16 take the scale's median at 2^6, give the first massive channel a scale of 2^12 and the
first massive token an activation of magnitude 2^17 there, so that both x and out pass float16's largest value.
"""
import torch

OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
SCALE_SPREAD = 1.0
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 64, 128, 256
F16_SUFFIX, F16_MEDIAN, F16_SCALE, F16_ACTIVATION = "_f16", 2.0 ** 6, 2.0 ** 12, 2.0 ** 17


def make_inputs(case, inputs, generator, device):
    n_tokens, hidden_size = case["axes"]["n_tokens"], case["axes"]["hidden_size"]
    f16 = case["id"].endswith(F16_SUFFIX)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device, dtype=torch.float32)

    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, generator=generator, device=device, dtype=torch.float32)

    def sign(*shape):
        return torch.randint(0, 2, shape, generator=generator, device=device).float().mul_(2).sub_(1)

    channels = torch.randperm(hidden_size, generator=generator, device=device)
    outliers = channels[:OUTLIER_CHANNELS]
    massive_channels = channels[OUTLIER_CHANNELS:OUTLIER_CHANNELS + 2]
    channel_scale = torch.exp(0.5 * normal(hidden_size))
    channel_scale[outliers] *= OUTLIER_SCALE
    channel_mean = CHANNEL_MEAN * normal(hidden_size)
    channel_mean[outliers] = sign(OUTLIER_CHANNELS)
    # Stratified: the n_tokens scale exponents fall one in each of n_tokens equal slices of [-9, 6), in random order,
    # so every case holds rows from near epsilon to the deepest residual-stream rows.
    strata = torch.randperm(n_tokens, generator=generator, device=device).float()[:, None]
    token_scale = torch.exp2(-9.0 + 15.0 * (strata + uniform(0.0, 1.0, n_tokens, 1)) / n_tokens)
    x = normal(n_tokens, hidden_size).add_(channel_mean).mul_(channel_scale).mul_(token_scale)
    count = max(1, n_tokens // MASSIVE_TOKEN_FRACTION)
    massive_tokens = torch.randperm(n_tokens, generator=generator, device=device)[:count]
    massive = sign(1, 2) * torch.exp2(uniform(7.0, 11.0, count, 2)) * token_scale[massive_tokens]
    x[massive_tokens[:, None], massive_channels[None, :]] = massive
    if f16:
        x[massive_tokens[0], massive_channels[0]] = massive[0, 0].sign() * F16_ACTIVATION
    x = x.to(torch.bfloat16)

    median = torch.exp2(uniform(-5.0, 6.0, 1))
    scale = (F16_MEDIAN if f16 else median) * torch.exp(SCALE_SPREAD * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    scale[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    scale[special[near_zero:near_zero + negative]] *= -1.0
    scale[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(3.0, 6.0, large))
    if f16:
        scale[massive_channels[0]] = F16_SCALE
    return {"x": x, "weight": (scale - 1.0).to(torch.bfloat16)}
