"""Backward of Qwen3.5-397B-A17B's MoE router in float64: torch.autograd.grad through Qwen3_5MoeTopKRouter.forward.

The forward is the module's of the pinned Transformers file in float64, the token rows taken in chunks of 32768:
router_logits = hidden_states @ weight^T, probs = softmax(router_logits) (written as exp(x - max) / sum), the 10
largest probs, renormalized to sum to 1 (always), each row's (expert, weight) pairs sorted by expert id,
the task's order of topk_weights and so of grad_topk_weights. Nothing is rounded.

The renormalized top-10 probabilities equal the softmax of the 10 chosen logits; they are differentiated in that
form, so the other 502 logits of a row get an exactly zero gradient, as they do mathematically (differentiating
through the softmax over all 512 logits leaves a rounding residue there). The choice of experts gets no gradient.
"""
import torch
import torch.nn.functional as F

TOP_K = 10
CHUNK = 32768  # rows per float64 product, to bound the float64 copies of the hidden states


def reference(*, hidden_states, weight, grad_topk_weights):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    weight64 = weight.double().requires_grad_()
    grad_hidden_states = torch.empty(hidden_states.shape, dtype=torch.float64, device=hidden_states.device)
    grad_weight = torch.zeros_like(weight64)
    for start in range(0, hidden_states.shape[0], CHUNK):
        rows = hidden_states[start:start + CHUNK].double().requires_grad_()
        with torch.enable_grad():
            router_logits = F.linear(rows, weight64)
            with torch.no_grad():
                shifted = (router_logits - router_logits.amax(dim=-1, keepdim=True)).exp()
                router_probs = shifted / shifted.sum(dim=-1, keepdim=True)
                _, router_indices = torch.topk(router_probs, TOP_K, dim=-1)
                topk_indices = router_indices.sort(dim=-1).values
            chosen = router_logits.gather(1, topk_indices)
            chosen = (chosen - chosen.detach().amax(dim=-1, keepdim=True)).exp()
            topk_weights = chosen / chosen.sum(dim=-1, keepdim=True)  # the module always renormalizes
            grad_rows, grad_w = torch.autograd.grad(
                topk_weights, (rows, weight64), grad_topk_weights[start:start + CHUNK].double())
        grad_hidden_states[start:start + CHUNK] = grad_rows
        grad_weight += grad_w
    return grad_hidden_states, grad_weight
