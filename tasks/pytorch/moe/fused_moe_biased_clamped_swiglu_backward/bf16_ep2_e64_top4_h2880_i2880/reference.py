"""Backward of GPT-OSS-120B's routed experts in float64: torch.autograd.grad through GptOssExperts.forward of the
pinned Transformers file, one expert at a time.

Each expert's contribution y = ((up + 1) * glu) @ down_proj[e] + down_proj_bias[e]) * topk_weights[t, k] depends only
on its own rows, weights, biases and routing weights, so its vector-Jacobian product is taken alone, over its rows in
chunks that bound the memory: the expert's weight and bias gradients add up over its chunks, the routing weights'
gradients are written directly and the hidden states' gradients add up over a token's 4 experts.
"""
import torch

ALPHA = 1.702  # swiglu_alpha
LIMIT = 7.0  # swiglu_limit
ROWS_PER_CHUNK = 32768


def _apply_gate(gate_up):
    """GptOssExperts._apply_gate (torch.sigmoid: its gradient stays finite where exp(-1.702 gate) overflows)."""
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = gate.clamp(min=None, max=LIMIT)
    up = up.clamp(min=-LIMIT, max=LIMIT)
    glu = gate * torch.sigmoid(gate * ALPHA)
    return (up + 1) * glu


def reference(*, hidden_states, gate_up_proj, gate_up_proj_bias, down_proj, down_proj_bias, topk_weights, topk_ids,
              grad_out):
    num_experts = gate_up_proj.shape[0]
    device = hidden_states.device

    def zeros(tensor):
        return torch.zeros(tensor.shape, dtype=torch.float64, device=device)

    grads = {"grad_hidden_states": zeros(hidden_states), "grad_gate_up_proj": zeros(gate_up_proj),
             "grad_gate_up_proj_bias": zeros(gate_up_proj_bias), "grad_down_proj": zeros(down_proj),
             "grad_down_proj_bias": zeros(down_proj_bias), "grad_topk_weights": zeros(topk_weights)}
    with torch.enable_grad():
        for expert in range(num_experts):
            token_idx, top_k_pos = torch.where(topk_ids == expert)
            if token_idx.numel() == 0:
                continue  # an expert without rows gets zero gradients
            params = [p[expert].double().requires_grad_()
                      for p in (gate_up_proj, gate_up_proj_bias, down_proj, down_proj_bias)]
            for start in range(0, token_idx.numel(), ROWS_PER_CHUNK):
                rows, slots = token_idx[start:start + ROWS_PER_CHUNK], top_k_pos[start:start + ROWS_PER_CHUNK]
                current_state = hidden_states[rows].double().requires_grad_()
                routing_weight = topk_weights[rows, slots].double().requires_grad_()
                gate_up = current_state @ params[0] + params[1]
                out = _apply_gate(gate_up) @ params[2] + params[3]
                weighted_output = out * routing_weight[:, None]
                d_state, d_gate_up, d_gate_up_bias, d_down, d_down_bias, d_weight = torch.autograd.grad(
                    weighted_output, (current_state, *params, routing_weight), grad_out[rows].double())
                grads["grad_hidden_states"].index_add_(0, rows, d_state)
                grads["grad_gate_up_proj"][expert] += d_gate_up
                grads["grad_gate_up_proj_bias"][expert] += d_gate_up_bias
                grads["grad_down_proj"][expert] += d_down
                grads["grad_down_proj_bias"][expert] += d_down_bias
                grads["grad_topk_weights"][rows, slots] = d_weight
                del current_state, routing_weight, gate_up, out, weighted_output, d_state
    return grads
