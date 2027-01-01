"""LongCat-Flash's experts in float64: LongcatFlashExperts.forward of the pinned Transformers file, per expert.

Ids num_experts to num_experts + 255 are the 256 zero-computation experts, whose output is their input; the id
num_experts + 256 marks a slot routed to another rank, which belongs to no expert of the rank and adds nothing.
"""
import torch
import torch.nn.functional as F

NUM_ZERO_EXPERTS = 256  # zero_expert_num


def reference(*, hidden_states, w13, w2, topk_weights, topk_ids):
    num_experts = w13.shape[0]
    final_hidden_states = torch.zeros(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    weights = topk_weights.double()
    for expert in topk_ids.unique().tolist():
        if expert >= num_experts + NUM_ZERO_EXPERTS:
            continue  # off-rank slots
        token_idx, top_k_pos = torch.where(topk_ids == expert)
        current_state = hidden_states[token_idx].double()
        if expert >= num_experts:
            current_hidden_states = current_state
        else:
            gate, up = F.linear(current_state, w13[expert].double()).chunk(2, dim=-1)
            current_hidden_states = F.silu(gate) * up
            current_hidden_states = F.linear(current_hidden_states, w2[expert].double())
        current_hidden_states = current_hidden_states * weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states)
    return final_hidden_states
