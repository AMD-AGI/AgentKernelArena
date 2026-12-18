"""Hidden states and weights of Phi-4's MLP: per-channel and per-row scales, outlier channels and large gate units.

x is the post-attention RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, except 4
random outlier channels at 16 times the median scale, normalized to unit mean square.

w_up is normal with standard deviation 1/sqrt(hidden_size), each row scaled by exp(0.2 z) (the spread of the row
norms of Phi-4's trained gate_up_proj), so gate and up have about unit variance. A random 1/512 of the gate rows
(35 of 17920) are 32 times larger: those units' pre-activations reach |gate| > 88.7, where exp(|gate|) overflows
float32, so SiLU is checked deep in both saturated tails. Their rows of w_down (columns of down_proj) are 4 times
smaller, so they carry about a tenth of the output's variance instead of most of it.

w_down is normal with standard deviation 1/sqrt(intermediate_size).
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
ROW_SPREAD = 0.2
LARGE_UNIT_FRACTION = 512  # one gate row in LARGE_UNIT_FRACTION belongs to a large unit
GATE_SCALE = 32.0
DOWN_SCALE = 0.25


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, up_size = axes["n_tokens"], axes["hidden_size"], axes["up_size"]
    intermediate = up_size // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).to(torch.bfloat16)

    units = torch.randperm(intermediate, generator=generator, device=device)[:intermediate // LARGE_UNIT_FRACTION]
    row_scale = torch.randn(up_size, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_()
    row_scale.mul_(hidden ** -0.5)
    row_scale[units] *= GATE_SCALE
    w_up = torch.randn(up_size, hidden, generator=generator, device=device).mul_(row_scale).to(torch.bfloat16)

    down_scale = torch.full((intermediate, 1), intermediate ** -0.5, device=device)
    down_scale[units] *= DOWN_SCALE
    w_down = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(down_scale)
    return {"x": x, "w_up": w_up, "w_down": w_down.to(torch.bfloat16)}
