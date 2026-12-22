"""Mistral Large 4's routed experts on one expert-parallel rank in float64: MistralLarge4TextExperts.forward of the
pinned Transformers file, per expert. Slots with the off-rank id num_experts belong to no expert of the rank, as in the
module's loop, and add nothing."""
import torch
import torch.nn.functional as F


def reference(*, hidden_states, w13, w2, topk_weights, topk_ids):
    num_experts = w13.shape[0]
    final_hidden_states = torch.zeros(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    weights = topk_weights.double()
    for expert in range(num_experts):
        top_k_pos, token_idx = torch.where(topk_ids.T == expert)  # the module's order: by slot, then token
        if token_idx.numel() == 0:
            continue
        current_state = hidden_states[token_idx].double()
        gate, up = F.linear(current_state, w13[expert].double()).chunk(2, dim=-1)
        current_hidden_states = F.silu(gate) * up
        current_hidden_states = F.linear(current_hidden_states, w2[expert].double())
        current_hidden_states = current_hidden_states * weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states)
    return final_hidden_states
