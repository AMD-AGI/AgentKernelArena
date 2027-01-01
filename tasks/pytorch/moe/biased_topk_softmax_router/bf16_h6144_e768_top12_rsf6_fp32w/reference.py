"""LongCat-Flash's MoE router in float64: LongcatFlashTopkRouter.forward of the pinned Transformers file.

The module's float32 casts become float64, and its softmax is written as exp(x - max) / sum. Its top-k leaves the
order of a row's 12 entries unspecified; the task fixes it to ascending expert id, so ids and weights are compared
pair by pair. The router treats its 512 routed and 256 zero-computation experts alike.
"""
import torch
import torch.nn.functional as F

TOP_K = 12
ROUTED_SCALING_FACTOR = 6.0
CHUNK = 16384  # rows per float64 product, to bound the float64 copies


def reference(*, hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    weight = weight.double()
    bias = e_score_correction_bias.double().unsqueeze(0)
    weights, indices = [], []
    for rows in hidden_states.split(CHUNK):
        router_logits = F.linear(rows.double(), weight)
        shifted = (router_logits - router_logits.amax(dim=-1, keepdim=True)).exp()
        scores = shifted / shifted.sum(dim=-1, keepdim=True)
        topk_indices = torch.topk(scores + bias, k=TOP_K, dim=-1, sorted=False)[1].sort(dim=-1).values
        weights.append(scores.gather(1, topk_indices) * ROUTED_SCALING_FACTOR)
        indices.append(topk_indices)
    return torch.cat(weights), torch.cat(indices)
