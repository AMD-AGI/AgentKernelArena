# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
# Qwen3NextTopKRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3_next/modeling_qwen3_next.py lines 837-846 (the class at 828-846), with the module's
# weight passed in and the configuration of Qwen3-Next-80B-A3B (top-10 experts, norm_topk_prob) as constants. On ROCm
# torch.topk lists a row's equal values (equal bfloat16 logits) in a run-to-run order, which reorders the
# renormalization backward's float32 sums; _tie_order lists them by ascending expert id, which leaves every value of the
# forward as it is. run() sorts each row's (id, weight) pairs by expert id, the order of the task's topk_weights and so
# of grad_topk_weights, takes the backward with torch.autograd.grad through that forward and writes the gradients of the
# hidden states and the weight into the preallocated outputs (the logits the module also returns are not used by the
# MoE block, so they receive no gradient).
import torch
from torch.nn import functional as F

TOP_K = 10
NORM_TOPK_PROB = True


def _tie_order(values, indices):
    """The top-k's values and indices with equal values listed by ascending index (values keep their order)."""
    indices, by_index = indices.sort(dim=-1)
    values, by_value = values.gather(1, by_index).sort(dim=-1, descending=True, stable=True)
    return values, indices.gather(1, by_value)


def router_forward(hidden_states, weight):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    router_logits = F.linear(hidden_states, weight)  # (seq_len, num_experts)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(router_probs, TOP_K, dim=-1)  # (seq_len, top_k)
    router_top_value, router_indices = _tie_order(router_top_value, router_indices)
    if NORM_TOPK_PROB:
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)
    router_scores = router_top_value
    return router_logits, router_scores, router_indices


def run(*, hidden_states, weight, grad_topk_weights, grad_hidden_states, grad_weight):
    with torch.enable_grad():
        hidden_states = hidden_states.detach().requires_grad_()
        weight = weight.detach().requires_grad_()
        _, weights, indices = router_forward(hidden_states, weight)
        order = indices.sort(dim=-1).indices
        topk_weights = weights.gather(1, order)
        gradients = torch.autograd.grad(topk_weights, (hidden_states, weight), grad_topk_weights)
    grad_hidden_states.copy_(gradients[0])
    grad_weight.copy_(gradients[1])
