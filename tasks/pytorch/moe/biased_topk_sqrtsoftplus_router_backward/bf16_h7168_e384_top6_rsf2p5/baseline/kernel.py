# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
# DeepseekV4TopKRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/deepseek_v4/modeling_deepseek_v4.py lines 1088-1095 (the class at 1077-1095), with the
# module's weight and e_score_correction_bias passed in and DeepSeek-V4-Pro's configuration (top-6, scoring_func
# sqrtsoftplus, routed_scaling_factor 2.5) as constants. The score function is ACT2FN["sqrtsoftplus"]
# (src/transformers/activations.py lines 217-221: softplus(x).sqrt()). Its torch.topk(sorted=False) leaves the order
# of a row's 6 ids unspecified (over 384 experts it varies between runs): the ids are sorted to ascending expert id
# (the task's order of topk_weights and so of grad_topk_weights) right after the top-k, so the scores are gathered and
# summed in a fixed order. run() makes the hidden states and the weight autograd leaves, runs that forward, takes the
# backward with torch.autograd.grad given grad_topk_weights and writes the two gradients into the preallocated
# outputs. The router logits, which DeepseekV4SparseMoeBlock discards, get no gradient; the correction bias is a buffer
# and the choice of experts an index, so neither gets one.
import torch
from torch.nn import functional as F

TOP_K = 6
ROUTED_SCALING_FACTOR = 2.5


def router_forward(hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    flat = hidden_states.reshape(-1, hidden_dim)
    logits = F.linear(flat, weight)
    scores = F.softplus(logits).sqrt()
    indices = torch.topk(scores + e_score_correction_bias, TOP_K, dim=-1, sorted=False).indices
    indices = indices.sort(dim=-1).values
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * ROUTED_SCALING_FACTOR, indices


def run(*, hidden_states, weight, e_score_correction_bias, grad_topk_weights, grad_hidden_states, grad_weight):
    with torch.enable_grad():
        hidden_states = hidden_states.detach().requires_grad_()
        weight = weight.detach().requires_grad_()
        _, topk_weights, _ = router_forward(hidden_states, weight, e_score_correction_bias)
        gradients = torch.autograd.grad(topk_weights, (hidden_states, weight), grad_topk_weights)
    grad_hidden_states.copy_(gradients[0])
    grad_weight.copy_(gradients[1])
