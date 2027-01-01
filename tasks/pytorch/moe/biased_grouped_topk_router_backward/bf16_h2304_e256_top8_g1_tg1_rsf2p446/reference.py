"""Backward of Kimi-Linear-48B-A3B's MoE router in float64: torch.autograd.grad through KimiLinearTopkRouter.forward.

The forward is the module's of the pinned Transformers file with its float32 casts made float64 (the bfloat16
correction bias is added to float64 scores), the token rows taken in chunks of 32768: router_logits =
hidden_states @ weight^T, scores = sigmoid(router_logits), the top-k choice on scores + e_score_correction_bias (with
n_group = topk_group = 1 the group step keeps every expert), the chosen experts' scores divided by (their sum +
1e-20) and multiplied by routed_scaling_factor (2.446), each row's (expert, weight) pairs sorted by expert id, the
task's order of topk_weights and so of grad_topk_weights. Nothing is rounded. The choice of experts gets no
gradient, and neither does the correction bias (a buffer).
"""
import torch
import torch.nn.functional as F

N_GROUP = 1
TOPK_GROUP = 1
TOP_K = 8
ROUTED_SCALING_FACTOR = 2.446
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights):
    num_experts, hidden_dim = weight.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight64 = weight.double().requires_grad_()
    bias = e_score_correction_bias.double()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64)
            scores = router_logits.sigmoid()
            with torch.no_grad():
                scores_for_choice = scores + bias
                group_scores = (
                    scores_for_choice.view(-1, N_GROUP, num_experts // N_GROUP)
                    .topk(2, dim=-1)[0]
                    .sum(dim=-1)
                )
                group_idx = torch.topk(group_scores, k=TOPK_GROUP, dim=-1, sorted=False)[1]
                group_mask = torch.zeros_like(group_scores)
                group_mask.scatter_(1, group_idx, 1)
                score_mask = (
                    group_mask.unsqueeze(-1)
                    .expand(-1, N_GROUP, num_experts // N_GROUP)
                    .reshape(-1, num_experts)
                )
                scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
                topk_indices = torch.topk(scores_for_choice, k=TOP_K, dim=-1, sorted=False)[1]
                topk_indices = topk_indices.sort(dim=-1).values
            topk_weights = scores.gather(1, topk_indices)
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
            topk_weights = topk_weights * ROUTED_SCALING_FACTOR
            grad_rows, grad_w = torch.autograd.grad(
                topk_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
