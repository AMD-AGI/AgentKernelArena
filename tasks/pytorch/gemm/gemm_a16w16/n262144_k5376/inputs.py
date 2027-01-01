"""Hidden states and lm_head weight of Gemma 4 31B's language-model head.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale), normalized per token to unit mean square as
the norm does, times NORM_SCALE, the median of the trained norm weight (see README.md).

b (lm_head.weight, tied to the embedding table; one row per vocabulary entry) follows summary statistics of the
trained checkpoint (see README.md); no weight values are used. A trained row is a shared mean row plus a row of its
own: the mean row is normal with a heavy-tailed per-channel scale exp(MEAN_SPREAD z), root mean square MEAN_RMS. The
own part is normal, each column scaled by exp(COLUMN_SPREAD z) and each row by ROW_RMS exp(ROW_SPREAD z). One row in
UNTRAINED_EVERY, at random, is untrained: a vector shared by all of them, UNTRAINED_SPIKE in one channel and root mean
square SHARED_RMS elsewhere, correlated with the mean row (MEAN_COSINE), plus an own part of only UNTRAINED_RMS. The
checkpoint holds its untrained rows at both ends of the vocabulary and among the others; here they are scattered at
random, and the spike channel is a random one other than a's outlier channels.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 6.28
MEAN_RMS = 0.0030
MEAN_SPREAD = 0.77
COLUMN_SPREAD = 0.064
ROW_RMS = 0.0150
ROW_SPREAD = 0.067
UNTRAINED_EVERY = 23
UNTRAINED_SPIKE = 0.824
SHARED_RMS = 0.0067
MEAN_COSINE = 0.665
UNTRAINED_RMS = 0.00027


def _heavy(n, generator, device):
    # Normal with a lognormal per-channel scale, normalized to unit root mean square.
    v = torch.randn(n, generator=generator, device=device)
    v *= torch.randn(n, generator=generator, device=device).mul_(MEAN_SPREAD).exp_()
    return v / v.square().mean().sqrt()


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    channels = torch.randperm(hidden, generator=generator, device=device)
    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[channels[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= NORM_SCALE * a.square().mean(1, keepdim=True).rsqrt()

    mean = _heavy(hidden, generator, device)
    column = torch.randn(hidden, generator=generator, device=device).mul_(COLUMN_SPREAD).exp_()
    row = torch.randn(vocab, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_().mul_(ROW_RMS)
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean * MEAN_RMS)

    untrained = torch.randperm(vocab, generator=generator, device=device)[:vocab // UNTRAINED_EVERY]
    spike = channels[OUTLIER_CHANNELS]
    shared = MEAN_COSINE * mean + (1 - MEAN_COSINE ** 2) ** 0.5 * _heavy(hidden, generator, device)
    shared[spike] = 0.0
    shared *= SHARED_RMS * (hidden / shared.square().sum()) ** 0.5
    shared[spike] = UNTRAINED_SPIKE
    b[untrained] = torch.randn(len(untrained), hidden, generator=generator, device=device).mul_(UNTRAINED_RMS).add_(shared)
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
