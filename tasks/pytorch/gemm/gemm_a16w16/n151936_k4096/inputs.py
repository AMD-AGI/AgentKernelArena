"""Hidden states and lm_head weight of Qwen3-VL-8B's language-model head.

a is the final RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, except 4 random
outlier channels at 16 times the median scale, normalized to unit mean square.

b (lm_head.weight, one row per vocabulary entry) follows summary statistics of the trained checkpoint (see
README.md); no weight values are used. Each row is a shared mean row plus a row of its own: the mean row is normal
with a heavy-tailed per-channel scale, root mean square MEAN_RMS. The own part is normal, each column scaled by
exp(0.05 z) and each row by ROW_RMS exp(0.136 z); one row in UNDERTRAINED_EVERY (the checkpoint's rarely trained
tokens) has an own part of only UNDERTRAINED_RMS, so it nearly equals the mean row.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
MEAN_RMS = 0.0060
MEAN_SPREAD = 0.5
COLUMN_SPREAD = 0.05
ROW_RMS = 0.0249
ROW_SPREAD = 0.136
UNDERTRAINED_EVERY = 30
UNDERTRAINED_RMS = 0.0045


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).to(torch.bfloat16)

    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SPREAD).exp_()
    mean *= MEAN_RMS / mean.square().mean().sqrt()
    column = torch.randn(hidden, generator=generator, device=device).mul_(COLUMN_SPREAD).exp_()
    row = torch.randn(vocab, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_().mul_(ROW_RMS)
    row[torch.randperm(vocab, generator=generator, device=device)[:vocab // UNDERTRAINED_EVERY]] = UNDERTRAINED_RMS
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean)
    return {"a": a, "b": b.to(torch.bfloat16)}
