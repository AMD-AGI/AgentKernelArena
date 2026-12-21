"""Draws the RMSNorm forward's inputs: hidden states with a mean direction, and the norm weight.

x: per token, a per-token scale 2^U(-9, 6) (rows from near epsilon up to deep residual-stream rows) times a
per-channel scale exp(0.5 z) times (a per-channel mean m_c + a standard normal), with m_c = 0.5 z: a fixed mean
direction shared by every token. 8 outlier channels are 16x larger, with m_c = +-1. One token in 256 (at least one)
carries a massive activation of 2^U(7, 11) times its scale in two channels, each channel with one sign; the first of
them takes its scale from 2^U(5.5, 6) and its first massive value from 2^U(10.75, 11) times that scale, so x passes
float16's largest value (65504) in every draw. One token in 64 (at least two), neither massive, is quiet: its scale
comes from 2^U(-9, -8.5), so its mean square sits within a few times 1e-5.
weight: a median of 2^U(-7, 0) with a log-normal spread exp(0.3 z); 1/1024 of the channels are near zero (either
sign), 1/256 negative and 1/512 2^U(1, 5) times larger: synthetic, in the range of trained norm weights of other
models (README.md).
"""
import torch

OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
TOP_TOKEN_SCALE = (5.5, 6.0)  # log2 range of the first massive token's scale, the top of 2^U(-9, 6)
TOP_MASSIVE_SCALE = (10.75, 11.0)  # log2 range of its first massive value over that scale, the top of 2^U(7, 11)
QUIET_ROW_FRACTION, QUIET_TOKEN_SCALE = 64, (-9.0, -8.5)  # one token in QUIET_ROW_FRACTION from the bottom of the range
WEIGHT_SPREAD = 0.3
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 1024, 256, 512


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
    token_scale = torch.exp2(uniform(-9.0, 6.0, n_tokens, 1))
    order = torch.randperm(n_tokens, generator=generator, device=device)
    count = max(1, n_tokens // MASSIVE_TOKEN_FRACTION)
    massive_tokens = order[:count]
    quiet = order[count:count + max(2, n_tokens // QUIET_ROW_FRACTION)]
    token_scale[quiet] = torch.exp2(uniform(*QUIET_TOKEN_SCALE, quiet.numel(), 1))
    token_scale[massive_tokens[:1]] = torch.exp2(uniform(*TOP_TOKEN_SCALE, 1, 1))
    x = normal(n_tokens, hidden_size).add_(channel_mean).mul_(channel_scale).mul_(token_scale)
    magnitude = torch.exp2(uniform(7.0, 11.0, count, 2))
    magnitude[0, 0] = torch.exp2(uniform(*TOP_MASSIVE_SCALE, 1))
    massive = sign(1, 2) * magnitude * token_scale[massive_tokens]
    x[massive_tokens[:, None], massive_channels[None, :]] = massive
    x = x.to(torch.bfloat16)

    weight = torch.exp2(uniform(-7.0, 0.0, 1)) * torch.exp(WEIGHT_SPREAD * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    weight[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    weight[special[near_zero:near_zero + negative]] *= -1.0
    weight[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(1.0, 5.0, large))
    return {"x": x, "weight": weight.to(torch.bfloat16)}
