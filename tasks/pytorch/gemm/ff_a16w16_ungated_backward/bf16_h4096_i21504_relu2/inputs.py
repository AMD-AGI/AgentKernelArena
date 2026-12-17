"""Hidden states, up-projection and output gradient of Nemotron-H 8B's MLP for its backward, with even weight gradients.

x stands for the block's RMS norm output: normal plus a mean direction shared by all tokens (MEAN_SCALE times a normal
vector), each channel scaled by exp(0.25 z) and each token by exp(0.2 z), z standard normal, the channel scales
normalized to unit mean square. One token in 512 (at least two) is a hot token, scaled as a whole by one of HOT_SCALES
instead, alternately: a synthetic range stress, beyond what a norm's output holds. Its pre-activations have a standard
deviation of about its scale, and reach past 90 at 24 and past 256 at 80, where h = relu(pre)^2 passes float16's
largest value, so relu^2 and its derivative 2 relu are checked far along their range.
One token in 256 (at least one) is a spike token: its values in 4 random channels, the same for every spike token, are
16 times their channel scale, with a fixed sign per channel.

w_up (up_proj.weight) is normal with standard deviation 1/sqrt(hidden_size), each row scaled by exp(0.1 z), so the
pre-activations have about the token's scale as their standard deviation. A block of DEAD_UNITS consecutive rows at a
random position points against the shared mean direction, so that their pre-activations are about -DEAD_MARGIN times
the token's scale: these units are dead for every token, and h, grad_pre and their rows and columns of the weight
gradients are exactly zero there, as whole tiles.

grad_out is normal with standard deviation 2^-20, a hot token's row its scale squared times smaller (a choice of the
task, not a measured gradient pattern), so that a hot token's terms in grad_w_up and grad_w_down are as large as any
other token's.

Every scale is spread over tokens or kept mild, so that no column of grad_w_up (one per channel) or of grad_w_down
(one per unit) is much larger than the rest of its row: the per-row error bound would otherwise be set by those few
columns, as whole outlier channels (large on every token) or whole scaled units (up_proj rows larger for every
token) would.
"""
import torch

CHANNEL_SPREAD = 0.25
MEAN_SCALE = 0.3
TOKEN_SPREAD = 0.2
HOT_TOKEN_FRACTION = 512  # one token in HOT_TOKEN_FRACTION is a hot token
HOT_SCALES = (24.0, 80.0)
SPIKE_TOKEN_FRACTION = 256  # one token in SPIKE_TOKEN_FRACTION is a spike token
SPIKE_CHANNELS = 4
SPIKE_SCALE = 16.0
ROW_SPREAD = 0.1
DEAD_UNITS = 384
DEAD_MARGIN = 10.0
GRAD_STD = 2.0 ** -20


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, hidden, intermediate = axes["n_tokens"], axes["hidden_size"], axes["intermediate_size"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    token_scale = torch.randn(tokens, 1, generator=generator, device=device).mul_(TOKEN_SPREAD).exp_()
    hot = torch.randperm(tokens, generator=generator, device=device)[:max(2, tokens // HOT_TOKEN_FRACTION)]
    hot_scale = torch.tensor(HOT_SCALES, device=device)[torch.arange(hot.numel(), device=device) % len(HOT_SCALES)]
    token_scale[hot] = hot_scale[:, None]
    mean = torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SCALE).mul_(scale)
    x = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale).add_(mean).mul_(token_scale)
    spikes = torch.randperm(tokens, generator=generator, device=device)[:max(1, tokens // SPIKE_TOKEN_FRACTION)]
    channels = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    sign = torch.randint(0, 2, (SPIKE_CHANNELS,), generator=generator, device=device).mul_(2).sub_(1)
    x[spikes[:, None], channels] = (SPIKE_SCALE * sign * scale[channels]).expand(spikes.numel(), -1)
    x = x.to(torch.bfloat16)

    row_scale = torch.randn(intermediate, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_()
    w_up = torch.randn(intermediate, hidden, generator=generator, device=device).mul_(row_scale.mul_(hidden ** -0.5))
    dead = int(torch.randint(0, intermediate - DEAD_UNITS + 1, (1,), generator=generator, device=device))
    w_up[dead:dead + DEAD_UNITS] -= mean * (DEAD_MARGIN / mean.square().sum())

    grad_out = torch.randn(tokens, hidden, generator=generator, device=device).mul_(GRAD_STD)
    grad_out[hot] /= hot_scale[:, None].square()
    return {"x": x, "w_up": w_up.to(torch.bfloat16), "grad_out": grad_out.to(torch.bfloat16)}
