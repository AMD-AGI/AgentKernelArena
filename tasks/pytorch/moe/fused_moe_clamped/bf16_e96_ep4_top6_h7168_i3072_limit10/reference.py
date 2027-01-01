"""DeepSeek-V4-Pro's routed experts on one rank of 4-way expert parallelism in float64: DeepseekV4Experts.forward of the
pinned modeling_deepseek_v4.py (lines 1050-1065), per expert, with its clamped SwiGLU (_apply_gate, lines 1067-1074).
Slots with the off-rank id (num_experts) belong to no expert of the rank and add nothing, as in the module's loop."""
import torch
import torch.nn.functional as F

SWIGLU_LIMIT = 10.0  # swiglu_limit


def reference(*, hidden_states, w13, w2, topk_weights, topk_ids):
    num_experts = w13.shape[0]
    final = torch.zeros(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    weights = topk_weights.double()
    for expert in range(num_experts):
        top_k_pos, token_idx = torch.where(topk_ids.T == expert)  # the module's order: by slot, then token
        if token_idx.numel() == 0:
            continue
        gate, up = F.linear(hidden_states[token_idx].double(), w13[expert].double()).chunk(2, dim=-1)
        gate = gate.clamp(max=SWIGLU_LIMIT)
        up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        current = F.linear(F.silu(gate) * up, w2[expert].double()) * weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, current)
    return final
