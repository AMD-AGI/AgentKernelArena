"""Hidden states and lm_head weight of the Llama 3.1 8B language-model head.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z),
z standard normal, except OUTLIER_CHANNELS random outlier channels at OUTLIER_SCALE times the median scale), normalized
per token to unit mean square as the norm does. The norm weight keeps its initial value, one. The last HOT_TOKENS
positions' rows are then scaled by sqrt(m / HOT_RATIO): they hold about a sixth of the logits' energy at every size
(17.6% at 128 tokens, 16.7% from a few thousand up), so an error confined to the last rows of a case (where every
partial last tile and every remainder of a chunked loop lies) weighs on the whole output's signal-to-noise ratio at
every size, while the other rows keep the rest.

b (lm_head.weight, one row per vocabulary entry) is normal with standard deviation INITIALIZER_RANGE, the config's
initializer_range, as Transformers initializes an nn.Linear weight.
"""
import math

import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
INITIALIZER_RANGE = 0.02
HOT_TOKENS = 8
HOT_RATIO = 40.0


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= a.square().mean(1, keepdim=True).rsqrt()
    a[-HOT_TOKENS:] *= math.sqrt(tokens / HOT_RATIO)

    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE)
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
