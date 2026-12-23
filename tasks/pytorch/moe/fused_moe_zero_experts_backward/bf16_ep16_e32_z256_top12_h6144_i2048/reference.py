"""Backward of LongCat-Flash's experts in float64: torch.autograd.grad through LongcatFlashExperts.forward of the
pinned Transformers file, one expert at a time.

Ids num_experts to num_experts + 255 are the 256 zero-computation experts, whose output is their input; the id
num_experts + 256 marks a slot routed to another rank, which belongs to no expert of the rank. Each
expert's contribution y * topk_weights[t, k] depends only on its own rows, weights and routing weights, so its
vector-Jacobian product is taken alone: grad_w13[e], grad_w2[e] and the routing weights' gradients are written directly
and the hidden states' gradients add up over a token's 12 experts.
"""
import torch
import torch.nn.functional as F

NUM_ZERO_EXPERTS = 256  # zero_expert_num


def reference(*, hidden_states, w13, w2, topk_weights, topk_ids, grad_out):
    num_experts = w13.shape[0]
    device = hidden_states.device
    grad_hidden_states = torch.zeros(hidden_states.shape, dtype=torch.float64, device=device)
    grad_w13 = torch.zeros(w13.shape, dtype=torch.float64, device=device)
    grad_w2 = torch.zeros(w2.shape, dtype=torch.float64, device=device)
    grad_topk_weights = torch.zeros(topk_weights.shape, dtype=torch.float64, device=device)
    with torch.enable_grad():
        for expert in topk_ids.unique().tolist():
            if expert >= num_experts + NUM_ZERO_EXPERTS:
                continue  # off-rank slots: no expert of the rank, zero gradients
            token_idx, top_k_pos = torch.where(topk_ids == expert)
            current_state = hidden_states[token_idx].double().requires_grad_()
            routing_weight = topk_weights[token_idx, top_k_pos].double().requires_grad_()
            if expert >= num_experts:
                current_hidden_states = current_state * routing_weight[:, None]  # identity_expert
                grads = torch.autograd.grad(current_hidden_states, (current_state, routing_weight),
                                            grad_out[token_idx].double())
            else:
                gate_up_proj = w13[expert].double().requires_grad_()
                down_proj = w2[expert].double().requires_grad_()
                gate, up = F.linear(current_state, gate_up_proj).chunk(2, dim=-1)
                current_hidden_states = F.linear(F.silu(gate) * up, down_proj) * routing_weight[:, None]
                grads = torch.autograd.grad(current_hidden_states,
                                            (current_state, routing_weight, gate_up_proj, down_proj),
                                            grad_out[token_idx].double())
                grad_w13[expert] = grads[2]
                grad_w2[expert] = grads[3]
                del gate, up, gate_up_proj, down_proj
            grad_hidden_states.index_add_(0, token_idx, grads[0])
            grad_topk_weights[token_idx, top_k_pos] = grads[1]
            del current_state, routing_weight, current_hidden_states, grads
    return {"grad_hidden_states": grad_hidden_states, "grad_w13": grad_w13, "grad_w2": grad_w2,
            "grad_topk_weights": grad_topk_weights}
