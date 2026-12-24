# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# DeepseekV3TopkRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/deepseek_v3/modeling_deepseek_v3.py lines 133-158 (the class at 120-158; the generated file
# carries no copyright line; this one is the deepseek_v3 package's), with the module's weight and correction bias passed
# in and the configuration of DeepSeek-V3 (8 groups, top-4 groups, top-8 experts, norm_topk_prob, routed_scaling_factor
# 2.5) as constants. run() sorts each row's (id, weight) pairs by expert id, the order of the task's topk_weights and so
# of grad_topk_weights, takes the backward with torch.autograd.grad through that forward and writes the gradients of the
# hidden states and the weight into the preallocated outputs (the logits the module also returns are not used by the MoE
# block, so they receive no gradient; the correction bias is a buffer).
import torch
from torch.nn import functional as F

TOP_K = 8
NUM_GROUP = 8
TOPK_GROUP = 4
ROUTED_SCALING_FACTOR = 2.5


def router_forward(hidden_states, weight, e_score_correction_bias):
    num_experts, hidden_dim = weight.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    router_logits = F.linear(hidden_states.type(torch.float32), weight.type(torch.float32))
    scores = router_logits.sigmoid()
    scores_for_choice = scores + e_score_correction_bias
    group_scores = (
        scores_for_choice.view(-1, NUM_GROUP, num_experts // NUM_GROUP)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=TOPK_GROUP, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, NUM_GROUP, num_experts // NUM_GROUP)
        .reshape(-1, num_experts)
    )
    scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    topk_indices = torch.topk(scores_for_choice, k=TOP_K, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
    topk_weights /= denominator
    topk_weights = topk_weights * ROUTED_SCALING_FACTOR
    return router_logits, topk_weights, topk_indices


def run(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights, grad_hidden_states, grad_weight):
    with torch.enable_grad():
        hidden_states = hidden_states.detach().requires_grad_()
        weight = weight.detach().requires_grad_()
        _, weights, indices = router_forward(hidden_states, weight, e_score_correction_bias)
        order = indices.sort(dim=-1).indices
        topk_weights = weights.gather(1, order)
        gradients = torch.autograd.grad(topk_weights, (hidden_states, weight), grad_topk_weights)
    grad_hidden_states.copy_(gradients[0])
    grad_weight.copy_(gradients[1])
