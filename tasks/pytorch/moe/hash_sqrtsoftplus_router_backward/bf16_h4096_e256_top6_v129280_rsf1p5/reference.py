"""Backward of DeepSeek-V4-Flash's hash-routing MoE router in float64: torch.autograd.grad through
DeepseekV4HashRouter.forward.

The forward is the module's of the pinned Transformers file, in float64, the token rows taken in chunks of 32768:
router_logits = hidden_states @ weight^T, scores = sqrt(softplus(router_logits)) (F.softplus with its default
threshold, as SqrtSoftplusActivation calls it), the experts tid2eid[input_ids], their scores divided by (their sum +
1e-20) and multiplied by routed_scaling_factor. Each row's (expert, weight) pairs are put in ascending expert id, the
task's order of topk_weights and so of grad_topk_weights. Nothing is rounded. The table lookup gets no gradient.
"""
import torch
import torch.nn.functional as F

ROUTED_SCALING_FACTOR = 1.5
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, input_ids, tid2eid, grad_topk_weights):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    indices_all = tid2eid[input_ids.reshape(-1)].long().sort(dim=-1).values
    weight64 = weight.double().requires_grad_()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            scores = F.softplus(F.linear(rows, weight64)).sqrt()
            topk_weights = scores.gather(1, indices_all[start:start + CHUNK])
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weights = topk_weights * ROUTED_SCALING_FACTOR
            grad_rows, grad_w = torch.autograd.grad(
                topk_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
