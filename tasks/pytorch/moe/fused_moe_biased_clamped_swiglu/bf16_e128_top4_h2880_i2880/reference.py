"""GPT-OSS-120B's routed experts in float64: GptOssExperts.forward of the pinned Transformers file, per expert."""
import torch

ALPHA = 1.702  # swiglu_alpha
LIMIT = 7.0  # swiglu_limit


def reference(*, hidden_states, gate_up_proj, gate_up_proj_bias, down_proj, down_proj_bias, topk_weights, topk_ids):
    num_experts = gate_up_proj.shape[0]
    next_states = torch.zeros(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    weights = topk_weights.double()
    for expert in range(num_experts):
        token_idx, top_k_pos = torch.where(topk_ids == expert)
        if token_idx.numel() == 0:
            continue
        current_state = hidden_states[token_idx].double()
        gate_up = current_state @ gate_up_proj[expert].double() + gate_up_proj_bias[expert].double()
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = gate.clamp(min=None, max=LIMIT)
        up = up.clamp(min=-LIMIT, max=LIMIT)
        glu = gate / (1.0 + torch.exp(-ALPHA * gate))  # gate * sigmoid(alpha * gate)
        gated_output = (up + 1) * glu
        out = gated_output @ down_proj[expert].double() + down_proj_bias[expert].double()
        next_states.index_add_(0, token_idx, out * weights[token_idx, top_k_pos, None])
    return next_states
