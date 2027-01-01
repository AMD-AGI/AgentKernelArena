"""DeepSeek-V4-Flash's MoE router in float64: DeepseekV4TopKRouter.forward of the pinned Transformers file.

The module computes in the model's bfloat16; here every step is float64. Its top-k leaves the order of a row's 6
entries unspecified; the task fixes it to ascending expert id, so ids and weights are compared pair by pair.
"""
import torch
import torch.nn.functional as F

TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    flat = hidden_states.reshape(-1, hidden_dim)
    weight = weight.double()
    logits = torch.cat([F.linear(rows.double(), weight) for rows in flat.split(CHUNK)])
    scores = F.softplus(logits).sqrt()  # ACT2FN["sqrtsoftplus"]
    indices = torch.topk(scores + e_score_correction_bias.double(), TOP_K, dim=-1, sorted=False).indices
    indices = indices.sort(dim=-1).values
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * ROUTED_SCALING_FACTOR, indices
