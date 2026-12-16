"""Hidden states, expert weights and biases, and router decisions of GPT-OSS-120B's MoE layer.

The weight and bias distributions follow summary statistics of the trained checkpoint (openai/gpt-oss-120b at
b5c939de8f754692c1647ca79fbf85e8c1e70f8a, layers 0, 17 and 35; see README.md). The hidden states are synthetic.

hidden_states is normal with each channel scaled by exp(0.5 z), z standard normal, except 4 random outlier channels
at 10 times the median scale, normalized to unit mean square: the post-attention RMS norm's output, with the spread
of a norm weight and a few large channels.

gate_up_proj [E, H, 2I] holds the gate (even columns) and up (odd columns) units interleaved. Each column is normal
with standard deviation s / sqrt(H), so a unit's pre-activation has a standard deviation of about s: s = 2.5 exp(0.35
z) for gate units and 4.5 exp(0.25 z) for up units. 3 random gate units of each expert are 12 times larger, so their
pre-activations reach |gate| > 88 (the positive side is clamped at 7; on the negative side sigmoid(1.702 gate)
underflows). The biases are normal with mean -0.3 and standard deviation 0.4.

down_proj [E, I, H] is normal with standard deviation 0.03 exp(0.2 z) per intermediate unit; down_proj_bias is normal
with standard deviation 0.16, except 6 random output channels shared by every expert at 6 times that.

The routing is GptOssTopKRouter's, in float64, on the generated hidden states: logits hidden_states @ router.T + bias,
the top 4 logits, softmax over those 4. Each expert's router row is normal with norm 1.3 exp(0.1 z) and the router bias
normal with standard deviation 0.15, so the experts' loads differ as a trained router's do.

Cases whose id ends in "_collapsed" model a router that has collapsed onto one expert: every hidden state also
carries a shared component 16.7 u along a random unit vector u, and a random expert's router row is 0.18 u. Its logit
is about 3 for every token, so it is in 55 to 86% of the tokens' top 4, usually not first.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 10.0
GATE_STD = 2.5
GATE_SPREAD = 0.35
UP_STD = 4.5
UP_SPREAD = 0.25
LARGE_UNITS = 3
LARGE_GATE_SCALE = 12.0
GATE_UP_BIAS_MEAN = -0.3
GATE_UP_BIAS_STD = 0.4
DOWN_STD = 0.03
DOWN_SPREAD = 0.2
DOWN_BIAS_STD = 0.16
BIAS_CHANNELS = 6
BIAS_CHANNEL_SCALE = 6.0
ROUTER_NORM = 1.3
ROUTER_SPREAD = 0.1
ROUTER_BIAS_STD = 0.15
SHARED_NORM = 16.7
HOT_ROW_NORM = 0.18


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, experts, hidden, inter, top_k = (axes[name] for name in ("num_tokens", "num_experts", "hidden_size",
                                                                     "intermediate_size", "top_k"))
    collapsed = case["id"].endswith("_collapsed")

    def randn(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    scale = randn(hidden).mul_(CHANNEL_SPREAD).exp_()
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    states = randn(tokens, hidden).mul_(scale)
    if collapsed:
        shared = randn(hidden, dtype=torch.float64)
        shared /= shared.norm()
        hot = int(torch.randint(0, experts, (1,), generator=generator, device=device))
        states += SHARED_NORM * shared.float()
    hidden_states = states.to(torch.bfloat16)
    del states

    gate_std = randn(experts, inter).mul_(GATE_SPREAD).exp_().mul_(GATE_STD)
    large = torch.rand(experts, inter, generator=generator, device=device).argsort(dim=1)[:, :LARGE_UNITS]
    gate_std.scatter_(1, large, gate_std.gather(1, large) * LARGE_GATE_SCALE)
    up_std = randn(experts, inter).mul_(UP_SPREAD).exp_().mul_(UP_STD)
    column_std = torch.stack([gate_std, up_std], dim=-1).reshape(experts, 1, 2 * inter) * hidden ** -0.5
    gate_up_proj = randn(experts, hidden, 2 * inter).mul_(column_std).to(torch.bfloat16)
    gate_up_proj_bias = randn(experts, 2 * inter).mul_(GATE_UP_BIAS_STD).add_(GATE_UP_BIAS_MEAN).to(torch.bfloat16)

    row_std = randn(experts, inter, 1).mul_(DOWN_SPREAD).exp_().mul_(DOWN_STD)
    down_proj = randn(experts, inter, hidden).mul_(row_std).to(torch.bfloat16)
    channel = torch.ones(hidden, device=device)
    channel[torch.randperm(hidden, generator=generator, device=device)[:BIAS_CHANNELS]] = BIAS_CHANNEL_SCALE
    down_proj_bias = randn(experts, hidden).mul_(channel * DOWN_BIAS_STD).to(torch.bfloat16)

    router = randn(experts, hidden, dtype=torch.float64)
    norm = randn(experts, 1, dtype=torch.float64).mul_(ROUTER_SPREAD).exp_().mul_(ROUTER_NORM)
    router *= norm / router.norm(dim=1, keepdim=True)
    router_bias = randn(experts, dtype=torch.float64).mul_(ROUTER_BIAS_STD)
    if collapsed:
        router[hot] = HOT_ROW_NORM * shared
    logits = hidden_states.double() @ router.T + router_bias
    values, ids = torch.topk(logits, top_k, dim=-1)
    weights = torch.exp(values - values[:, :1])
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return {"hidden_states": hidden_states, "gate_up_proj": gate_up_proj, "gate_up_proj_bias": gate_up_proj_bias,
            "down_proj": down_proj, "down_proj_bias": down_proj_bias, "topk_weights": weights.float(),
            "topk_ids": ids.to(torch.int32)}
