"""Mistral Large 4's MoE router in float64: MistralLarge4TextTopkRouter.forward of the pinned Transformers file.

The module's float32 casts become float64, and the softmax is written as exp(x - max) / sum. With n_group =
topk_group = 1 its group step keeps every expert. The module's top-k leaves the order of a row's 4 entries
unspecified; the task orders them by ascending expert id, so ids and weights are compared pair by pair.
"""
import torch
import torch.nn.functional as F

N_GROUP = 1
TOPK_GROUP = 1
TOP_K = 4
ROUTED_SCALING_FACTOR = 1.0
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight):
    num_experts, hidden_dim = weight.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight = weight.double()
    router_logits = torch.cat([F.linear(rows.double(), weight) for rows in hidden_states.split(CHUNK)])
    shifted = (router_logits - router_logits.amax(dim=-1, keepdim=True)).exp()
    scores = shifted / shifted.sum(dim=-1, keepdim=True)
    group_scores = (
        scores.view(-1, N_GROUP, num_experts // N_GROUP).topk(2, dim=-1)[0].sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=TOPK_GROUP, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, N_GROUP, num_experts // N_GROUP)
        .reshape(-1, num_experts)
    )
    scores_for_choice = scores.masked_fill(~score_mask.bool(), 0.0)
    topk_ids = torch.topk(scores_for_choice, k=TOP_K, dim=-1, sorted=False)[1]
    topk_ids = topk_ids.sort(dim=-1).values
    topk_weights = scores.gather(1, topk_ids)
    denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
    topk_weights = topk_weights / denominator
    topk_weights = topk_weights * ROUTED_SCALING_FACTOR
    return topk_weights, topk_ids
