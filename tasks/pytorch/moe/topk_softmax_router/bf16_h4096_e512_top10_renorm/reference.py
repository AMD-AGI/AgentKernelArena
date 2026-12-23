"""Qwen3.5-397B-A17B's MoE router in float64: Qwen3_5MoeTopKRouter.forward of the pinned Transformers file.

Nothing is rounded: the logits stay float64 (the module rounds them to bfloat16) and so do the softmax and the
weights (the module computes them in float32 and rounds them to bfloat16). The softmax is written as
exp(x - max) / sum. The module's top-k returns a row's 10 experts by decreasing probability; the task orders them
by ascending expert id, so ids and weights are compared pair by pair.
"""
import torch
import torch.nn.functional as F

TOP_K = 10
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    weight = weight.double()
    router_logits = torch.cat([F.linear(rows.double(), weight) for rows in hidden_states.split(CHUNK)])
    shifted = (router_logits - router_logits.amax(dim=-1, keepdim=True)).exp()
    router_probs = shifted / shifted.sum(dim=-1, keepdim=True)
    router_top_value, router_indices = torch.topk(router_probs, TOP_K, dim=-1)
    router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)  # the module always renormalizes
    topk_ids, order = router_indices.sort(dim=-1)
    return router_top_value.gather(1, order), topk_ids
