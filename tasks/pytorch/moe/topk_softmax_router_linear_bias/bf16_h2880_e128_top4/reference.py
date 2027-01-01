"""GPT-OSS-120B's MoE router in float64: GptOssTopKRouter.forward of the pinned Transformers file.

Nothing is rounded: the logits (the gate product plus the bias) stay float64 (the module rounds them to bfloat16),
and so does the softmax over the chosen 4 (the module computes it in float32 and rounds it to bfloat16). The softmax
is written as exp(x - max) / sum. The module's top-k returns a row's 4 experts by decreasing logit; the task orders
them by ascending expert id, so ids and weights are compared pair by pair.
"""
import torch
import torch.nn.functional as F

TOP_K = 4
CHUNK = 32768  # rows per float64 product, to bound the float64 copy of the hidden states


def reference(*, hidden_states, weight, bias):
    weight, bias = weight.double(), bias.double()
    router_logits = torch.cat([F.linear(rows.double(), weight, bias) for rows in hidden_states.split(CHUNK)])
    router_top_value, router_indices = torch.topk(router_logits, TOP_K, dim=-1)
    shifted = (router_top_value - router_top_value.amax(dim=-1, keepdim=True)).exp()
    router_scores = shifted / shifted.sum(dim=-1, keepdim=True)
    topk_ids, order = router_indices.sort(dim=-1)
    return router_scores.gather(1, order), topk_ids
