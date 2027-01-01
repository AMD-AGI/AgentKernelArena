"""GLM-5.2's MoE router in float64: GlmMoeDsaTopkRouter.forward of the pinned Transformers file.

The module's float32 casts become float64. With n_group = topk_group = 1 its group step keeps every expert. Its
top-k leaves the order of a row's 8 entries unspecified; the task fixes it to ascending expert id, so ids and
weights are compared pair by pair. The logits the module also returns are not used by the MoE block and are not
an output.
"""
import torch
import torch.nn.functional as F

N_GROUP = 1
TOPK_GROUP = 1
TOP_K = 8
ROUTED_SCALING_FACTOR = 2.5
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias):
    num_experts, hidden_dim = weight.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight = weight.double()
    router_logits = torch.cat([F.linear(rows.double(), weight) for rows in hidden_states.split(CHUNK)])
    scores = router_logits.sigmoid()
    scores_for_choice = scores + e_score_correction_bias.double()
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
    topk_ids = topk_indices.sort(dim=-1).values
    topk_weights = scores.gather(1, topk_ids)
    denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20  # norm_topk_prob
    topk_weights = topk_weights / denominator
    topk_weights = topk_weights * ROUTED_SCALING_FACTOR
    return topk_weights, topk_ids
