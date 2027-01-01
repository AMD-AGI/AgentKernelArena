"""Backward of DeepSeek-V4-Flash's MoE router in float64: torch.autograd.grad through DeepseekV4TopKRouter.forward.

The forward is the module's of the pinned Transformers file, in float64, the token rows taken in chunks of 32768:
router_logits = hidden_states @ weight^T, scores = sqrt(softplus(router_logits)) (F.softplus with its default
threshold, as SqrtSoftplusActivation calls it), the top-6 choice on scores + e_score_correction_bias, the chosen
experts' scores divided by (their sum + 1e-20) and multiplied by routed_scaling_factor, each row's (expert, weight)
pairs sorted by expert id, the task's order of topk_weights and so of grad_topk_weights. Nothing is rounded. The
choice of experts gets no gradient, and neither does the correction bias (a buffer).
"""
import torch
import torch.nn.functional as F

TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight64 = weight.double().requires_grad_()
    bias = e_score_correction_bias.double()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64)
            scores = F.softplus(router_logits).sqrt()
            with torch.no_grad():
                indices = torch.topk(scores + bias, TOP_K, dim=-1, sorted=False).indices
                indices = indices.sort(dim=-1).values
            topk_weights = scores.gather(1, indices)
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weights = topk_weights * ROUTED_SCALING_FACTOR
            grad_rows, grad_w = torch.autograd.grad(
                topk_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
