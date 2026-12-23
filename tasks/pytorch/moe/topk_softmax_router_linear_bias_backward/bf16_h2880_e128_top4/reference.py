"""Backward of GPT-OSS-120B's MoE router in float64: torch.autograd.grad through GptOssTopKRouter.forward.

The forward is the module's of the pinned Transformers file in float64, the token rows taken in chunks of 32768:
router_logits = hidden_states @ weight^T + bias, the 4 largest logits, their softmax (written as exp(x - max) / sum),
each row's (expert, weight) pairs sorted by expert id, the task's order of topk_weights and so of grad_topk_weights.
Nothing is rounded. The other 124 logits of a row get no gradient (the top-k's backward), and the choice of experts
gets none either.
"""
import torch
import torch.nn.functional as F

TOP_K = 4
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, bias, grad_topk_weights):
    weight64 = weight.double().requires_grad_()
    bias64 = bias.double().requires_grad_()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    grad_bias = torch.zeros_like(bias64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64, bias64)
            with torch.no_grad():
                topk_indices = torch.topk(router_logits, TOP_K, dim=-1).indices.sort(dim=-1).values
            chosen = router_logits.gather(1, topk_indices)
            chosen = (chosen - chosen.detach().amax(dim=-1, keepdim=True)).exp()
            topk_weights = chosen / chosen.sum(dim=-1, keepdim=True)
            grad_rows, grad_w, grad_b = torch.autograd.grad(
                topk_weights, (rows, weight64, bias64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
        grad_bias += grad_b
    return grad_hidden_states, grad_weight, grad_bias
