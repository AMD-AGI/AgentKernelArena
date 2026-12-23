"""Hidden states and lm_head weight of Gemma 3n E4B's language-model head.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z),
z standard normal, except OUTLIER_CHANNELS random outlier channels at OUTLIER_SCALE times the median scale),
normalized per token to unit mean square as the norm does, times NORM_SCALE, the norm weight at its initialization
(ones).

b (lm_head.weight, tied to the embedding table) is normal with standard deviation INITIALIZER_RANGE, the config's
initializer_range, as Transformers initializes it: the checkpoint's license is not Apache-2.0 or MIT, so no trained
statistics are used. Every row is drawn, the padding row too, which the initialization zeroes.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 1.0
INITIALIZER_RANGE = 0.02


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= NORM_SCALE * a.square().mean(1, keepdim=True).rsqrt()

    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE)
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
