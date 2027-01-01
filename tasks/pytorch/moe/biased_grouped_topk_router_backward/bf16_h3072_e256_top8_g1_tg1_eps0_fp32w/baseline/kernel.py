# Copyright 2025 the MiniMax AI Team and HuggingFace Team. All rights reserved.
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
# MiniMaxM2TopKRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/minimax_m2/modeling_minimax_m2.py lines 54-64 (the class at 46-64), with the module's weight
# passed in (the correction bias, a buffer of MiniMaxM2SparseMoeBlock, lines 107-124, is an argument of the module's
# forward as upstream) and the configuration of MiniMax-M2.7 (top-8 experts) as a constant. run() sorts each row's
# (id, weight) pairs by expert id, the order of the task's topk_weights and so of grad_topk_weights, takes the
# backward with torch.autograd.grad through that forward and writes the gradients of the hidden states and the float32
# weight into the preallocated outputs (the logits the module also returns are not used by the MoE block, so they
# receive no gradient; the correction bias is a buffer).
import torch
from torch import nn
from torch.nn import functional as F

TOP_K = 8


def router_forward(hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    router_logits = F.linear(hidden_states.to(weight.dtype), weight)  # (seq_len, num_experts)
    # Main difference to other Moe, using Sigmoid activation instead of Softmax
    routing_weights = nn.functional.sigmoid(router_logits.float())
    scores_for_choice = routing_weights + e_score_correction_bias
    _, top_k_index = torch.topk(scores_for_choice, TOP_K, dim=-1, sorted=False)
    top_k_weights = routing_weights.gather(1, top_k_index)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    router_scores = top_k_weights
    return router_logits, router_scores, top_k_index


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
