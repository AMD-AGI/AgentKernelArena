"""MiniMax-M2.7's MoE router in float64: MiniMaxM2TopKRouter.forward of the pinned Transformers file.

The module's float32 product (its float32 weight casts the hidden states to float32) and float32 sigmoid become
float64 ones. Its top-k leaves the order of a row's 8 entries unspecified; the task fixes it to ascending expert id,
so ids and weights are compared pair by pair.
"""
import torch
import torch.nn.functional as F

TOP_K = 8
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    weight = weight.double()
    router_logits = torch.cat([F.linear(rows.double(), weight) for rows in hidden_states.split(CHUNK)])
    routing_weights = torch.sigmoid(router_logits)
    scores_for_choice = routing_weights + e_score_correction_bias.double()
    _, top_k_index = torch.topk(scores_for_choice, TOP_K, dim=-1, sorted=False)
    top_k_index = top_k_index.sort(dim=-1).values
    top_k_weights = routing_weights.gather(1, top_k_index)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    return top_k_weights, top_k_index
