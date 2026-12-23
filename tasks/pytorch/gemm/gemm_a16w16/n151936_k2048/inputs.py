"""Hidden states and lm_head weight of Qwen3-30B-A3B's language-model head.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale), normalized per token to unit mean square as
the norm does, times NORM_SCALE, the median of the trained norm weight (see README.md).

b (lm_head.weight, one row per vocabulary entry) follows summary statistics of the trained checkpoint (see
README.md); no weight values are used. Each row is a shared mean row plus a row of its own: the mean row is normal
with a heavy-tailed per-channel scale exp(MEAN_SPREAD z), root mean square MEAN_RMS. The own part is normal, each
column scaled by exp(COLUMN_SPREAD z) and each row by ROW_RMS exp(ROW_SPREAD z). One row in UNDERTRAINED_EVERY, at
random, is untrained, with an own part of only UNTRAINED_RMS, so it nearly equals the mean row: the checkpoint's rarely
trained tokens and its rows past the tokenizer's entries. The checkpoint holds the latter at the end of the vocabulary;
they are scattered here, so the partial last tile of logit columns carries ordinary logits.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 2.84
MEAN_RMS = 0.0069
MEAN_SPREAD = 0.4
COLUMN_SPREAD = 0.06
ROW_RMS = 0.0259
ROW_SPREAD = 0.124
UNDERTRAINED_EVERY = 51
UNTRAINED_RMS = 0.0065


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
    row[torch.randperm(vocab, generator=generator, device=device)[:vocab // UNDERTRAINED_EVERY]] = UNTRAINED_RMS
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean)
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
