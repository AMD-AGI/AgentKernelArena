"""Backward of LongCat-Flash's MoE router in float64: torch.autograd.grad through LongcatFlashTopkRouter.forward.

The forward is the module's of the pinned Transformers file with its float32 casts made float64 and its softmax
written as exp(x - max) / sum, the token rows taken in chunks of 16384: router_logits = hidden_states @ weight^T,
scores = softmax over all 768 experts, the top-12 choice on scores + e_score_correction_bias (under no_grad, as in
the module), the chosen experts' scores times routed_scaling_factor (6.0), each row's (expert, weight) pairs sorted
by expert id, the task's order of topk_weights and so of grad_topk_weights. Nothing is rounded. The choice of experts
gets no gradient, and neither does the correction bias (a buffer); the softmax passes the gradient to all 768 logits.
"""
import torch
import torch.nn.functional as F

TOP_K = 12
ROUTED_SCALING_FACTOR = 6.0
CHUNK = 16384  # rows per float64 product, to bound the float64 copies


def reference(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight64 = weight.double().requires_grad_()
    bias = e_score_correction_bias.double().unsqueeze(0)
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64)
            shifted = (router_logits - router_logits.amax(dim=-1, keepdim=True).detach()).exp()
            scores = shifted / shifted.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                topk_indices = torch.topk(scores + bias, k=TOP_K, dim=-1, sorted=False)[1].sort(dim=-1).values
            topk_weights = scores.gather(1, topk_indices) * ROUTED_SCALING_FACTOR
            grad_rows, grad_w = torch.autograd.grad(
                topk_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
