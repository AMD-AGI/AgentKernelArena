"""Backward of DeepSeek-V4-Flash's routed experts in float64: torch.autograd.grad through DeepseekV4Experts.forward of
the pinned modeling_deepseek_v4.py (lines 1050-1065), with its _apply_gate (lines 1067-1074: gate clamped above at
swiglu_limit 10, up clamped to [-10, 10], SiLU of the gate times up), one expert at a time.

Each expert's contribution y = (silu(min(gate, 10)) * clamp(up, -10, 10)) @ w2[e].T * topk_weights[t, k] depends only
on its own rows, weights and routing weights, so its vector-Jacobian product is taken alone: grad_w13[e], grad_w2[e]
and the routing weights' gradients are written directly and the hidden states' gradients add up over a token's
experts on the rank. Slots with the off-rank id num_experts belong to no expert of the rank, as in the module's loop,
and get zero gradients. torch.clamp passes the gradient where the value lies within the limits, the limits included.
"""
import torch
import torch.nn.functional as F

SWIGLU_LIMIT = 10.0


def reference(*, hidden_states, w13, w2, topk_weights, topk_ids, grad_out):
    num_experts = w13.shape[0]
    device = hidden_states.device
    grad_hidden_states = torch.zeros(hidden_states.shape, dtype=torch.float64, device=device)
    grad_w13 = torch.zeros(w13.shape, dtype=torch.float64, device=device)
    grad_w2 = torch.zeros(w2.shape, dtype=torch.float64, device=device)
    grad_topk_weights = torch.zeros(topk_weights.shape, dtype=torch.float64, device=device)
    with torch.enable_grad():
        for expert in range(num_experts):
            token_idx, top_k_pos = torch.where(topk_ids == expert)
            if token_idx.numel() == 0:
                continue  # an expert without rows gets a zero gradient
            current_state = hidden_states[token_idx].double().requires_grad_()
            gate_up_proj = w13[expert].double().requires_grad_()
            down_proj = w2[expert].double().requires_grad_()
            routing_weight = topk_weights[token_idx, top_k_pos].double().requires_grad_()
            gate, up = F.linear(current_state, gate_up_proj).chunk(2, dim=-1)
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            current = F.linear(F.silu(gate) * up, down_proj) * routing_weight[:, None]
            grads = torch.autograd.grad(current, (current_state, gate_up_proj, down_proj, routing_weight),
                                        grad_out[token_idx].double())
            grad_hidden_states.index_add_(0, token_idx, grads[0])
            grad_w13[expert] = grads[1]
            grad_w2[expert] = grads[2]
            grad_topk_weights[token_idx, top_k_pos] = grads[3]
            del current_state, gate, up, current, grads
    return {"grad_hidden_states": grad_hidden_states, "grad_w13": grad_w13, "grad_w2": grad_w2,
            "grad_topk_weights": grad_topk_weights}
