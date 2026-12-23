"""Hidden states and lm_head weight of the Phi-4 language-model head.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z),
z standard normal, except OUTLIER_CHANNELS random outlier channels at OUTLIER_SCALE times the median scale), normalized
per token to unit mean square as the norm does, times NORM_SCALE, the median of the trained norm weight (see
README.md).

b (lm_head.weight, one row per vocabulary entry) follows summary statistics of the trained checkpoint (see
README.md); no weight values are used. Each row is a shared mean row plus a row of its own: the mean row is normal
with a per-channel scale exp(MEAN_SPREAD z), root mean square MEAN_RMS. The own part is normal, each column scaled by
exp(COLUMN_SPREAD z) and each row by ROW_RMS exp(ROW_SPREAD z). One row in UNTRAINED_EVERY, at random, is untrained,
with an own part of only UNTRAINED_RMS, so it nearly equals the mean row: the checkpoint's rarely trained tokens and
its special and unused tokens. The checkpoint holds the latter at the end of the vocabulary; they are scattered here.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 1.96
MEAN_RMS = 0.0039
MEAN_SPREAD = 0.12
COLUMN_SPREAD = 0.033
ROW_RMS = 0.0178
ROW_SPREAD = 0.109
UNTRAINED_EVERY = 400
UNTRAINED_RMS = 0.005


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= NORM_SCALE * a.square().mean(1, keepdim=True).rsqrt()

    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SPREAD).exp_()
    mean *= MEAN_RMS / mean.square().mean().sqrt()
    column = torch.randn(hidden, generator=generator, device=device).mul_(COLUMN_SPREAD).exp_()
    row = torch.randn(vocab, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_().mul_(ROW_RMS)
    row[torch.randperm(vocab, generator=generator, device=device)[:vocab // UNTRAINED_EVERY]] = UNTRAINED_RMS
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean)
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
