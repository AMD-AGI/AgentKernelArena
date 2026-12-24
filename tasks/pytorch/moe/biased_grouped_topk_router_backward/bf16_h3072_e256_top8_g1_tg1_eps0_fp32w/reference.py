"""Backward of MiniMax-M2.7's MoE router in float64: torch.autograd.grad through MiniMaxM2TopKRouter.forward.

The forward is the module's of the pinned Transformers file with its float32 product (its float32 weight casts the
hidden states to float32) and float32 sigmoid made float64, the token rows taken in chunks of 32768: router_logits =
hidden_states @ weight^T, routing_weights = sigmoid(router_logits), the top-k choice on routing_weights +
e_score_correction_bias, the chosen experts' scores divided by their sum (nothing added, no scaling factor), each
row's (expert, weight) pairs sorted by expert id, the task's order of topk_weights and so of grad_topk_weights.
Nothing is rounded. The choice of experts gets no gradient, and neither does the correction bias (a buffer).
"""
import torch
import torch.nn.functional as F

TOP_K = 8
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    weight64 = weight.double().requires_grad_()
    bias = e_score_correction_bias.double()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64)
            routing_weights = torch.sigmoid(router_logits)
            with torch.no_grad():
                scores_for_choice = routing_weights + bias
                _, top_k_index = torch.topk(scores_for_choice, TOP_K, dim=-1, sorted=False)
                top_k_index = top_k_index.sort(dim=-1).values
            top_k_weights = routing_weights.gather(1, top_k_index)
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
            grad_rows, grad_w = torch.autograd.grad(
                top_k_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
