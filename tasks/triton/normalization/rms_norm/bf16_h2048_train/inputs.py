"""Draws the RMSNorm forward's inputs: hidden states with a mean direction, and the norm weight.

x: per token, a per-token scale 2^U(-9, 6), stratified over the tokens (rows from near epsilon up to deep
residual-stream rows in every case), times a per-channel scale exp(0.5 z) times (a per-channel mean m_c + a standard
normal), with m_c = 0.5 z: a fixed mean direction shared by every token. 8 outlier channels are 16x larger, with
m_c = +-1. One token in 256 (at least one) carries a massive activation of 2^U(7, 11) times its scale in two channels,
each channel with one sign.
weight: a median of 2^U(-7, 1) with a log-normal spread exp(s z), s = U(0.15, 0.7); 1/1024 of the channels are near
zero (either sign), 1/512 negative and 1/512 2^U(1, 4.5) times larger, after per-tensor summary statistics of the
trained Qwen3-30B-A3B norm weights (README.md).
"""
import torch

OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 1024, 512, 512


def make_inputs(case, inputs, generator, device):
    n_tokens, hidden_size = case["axes"]["n_tokens"], case["axes"]["hidden_size"]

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
    x = x.to(torch.bfloat16)

    spread = uniform(0.15, 0.7, 1)
    weight = torch.exp2(uniform(-7.0, 1.0, 1)) * torch.exp(spread * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    weight[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    weight[special[near_zero:near_zero + negative]] *= -1.0
    weight[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(1.0, 4.5, large))
    return {"x": x, "weight": weight.to(torch.bfloat16)}
