"""Draws the RMSNorm forward's inputs: hidden states with a mean direction, and the norm weight.

x: per token, a per-token scale 2^U(-9, 6) (rows from near epsilon up to deep residual-stream rows) times a
per-channel scale exp(0.5 z) times (a per-channel mean m_c + a standard normal), with m_c = 0.5 z: a fixed mean
direction shared by every token. 8 outlier channels are 16x larger, with m_c = +-1. One token in 256 (at least one)
carries a massive activation of 2^U(7, 11) times its scale in two channels, each channel with one sign; the first of
them takes its scale from 2^U(5.5, 6), its first massive value from 2^U(10.75, 11) times that scale and its second
from 2^U(7, 9) times it, so x passes float16's largest value (65504) in every draw. One token in 64 (at least two),
neither massive, is quiet: its scale comes from 2^U(-9, -8.5), so its mean square sits within a few times 1e-5.
weight: a median of 2^U(-7, 6) with a log-normal spread exp(s z), s = U(0.25, 1.25); 1/64 of the channels are near
zero (either sign), 1/128 negative and 1/256 2^U(1, 4.5) times larger. The first massive channel's weight is
2^U(3, 11.2) times the median, with a random sign, so where the median is large the output passes 65504 too. Every
weight is then clamped to +-1248, the largest |w| of the trained norms. This follows per-tensor summary statistics of
the trained Gemma 4 31B norm weights (README.md).
"""
import torch

OUTLIER_CHANNELS = 8
OUTLIER_SCALE = 16.0
CHANNEL_MEAN = 0.5  # standard deviation of the per-channel mean, in units of the channel scale
MASSIVE_TOKEN_FRACTION = 256  # one token in MASSIVE_TOKEN_FRACTION carries a massive activation
TOP_TOKEN_SCALE = (5.5, 6.0)  # log2 range of the first massive token's scale, the top of 2^U(-9, 6)
TOP_MASSIVE_SCALE = (10.75, 11.0)  # log2 range of its first massive value over that scale, the top of 2^U(7, 11)
TOP_SECOND_SCALE = (7.0, 9.0)  # log2 range of its second massive value over that scale
QUIET_ROW_FRACTION, QUIET_TOKEN_SCALE = 64, (-9.0, -8.5)  # one token in QUIET_ROW_FRACTION from the bottom of the range
WEIGHT_MEDIAN = (-7.0, 6.0)  # log2 range of the weight's median
WEIGHT_SPREAD = (0.25, 1.25)  # range of the log-normal spread s
NEAR_ZERO_FRACTION, NEGATIVE_FRACTION, LARGE_FRACTION = 64, 128, 256
LARGE_SCALE = (1.0, 4.5)  # log2 range of the large channels' factor
MASSIVE_WEIGHT_SCALE = (3.0, 11.2)  # log2 range of the first massive channel's weight over the median
WEIGHT_LIMIT = 1248.0  # the largest |w| of the trained decoder-layer norm weights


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
    magnitude[0, 1] = torch.exp2(uniform(*TOP_SECOND_SCALE, 1))
    massive = sign(1, 2) * magnitude * token_scale[massive_tokens]
    x[massive_tokens[:, None], massive_channels[None, :]] = massive
    x = x.to(torch.bfloat16)

    median = torch.exp2(uniform(*WEIGHT_MEDIAN, 1))
    weight = median * torch.exp(uniform(*WEIGHT_SPREAD, 1) * normal(hidden_size))
    special = torch.randperm(hidden_size, generator=generator, device=device)
    near_zero = hidden_size // NEAR_ZERO_FRACTION
    negative = hidden_size // NEGATIVE_FRACTION
    large = hidden_size // LARGE_FRACTION
    weight[special[:near_zero]] *= uniform(-0.02, 0.02, near_zero)
    weight[special[near_zero:near_zero + negative]] *= -1.0
    weight[special[near_zero + negative:near_zero + negative + large]] *= torch.exp2(uniform(*LARGE_SCALE, large))
    weight[massive_channels[:1]] = sign(1) * median * torch.exp2(uniform(*MASSIVE_WEIGHT_SCALE, 1))
    return {"x": x, "weight": weight.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT).to(torch.bfloat16)}
