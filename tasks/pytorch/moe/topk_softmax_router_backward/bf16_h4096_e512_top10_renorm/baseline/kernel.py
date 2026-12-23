# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
# Qwen3_5MoeTopKRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py lines 879-887 (the class, with its decorator, at
# 870-887), with the module's weight passed in and the configuration of Qwen3.5-397B-A17B (top-10 experts) as a
# constant; the module always renormalizes its top-k weights. run() sorts each row's (id, weight) pairs by expert id,
# the order of the task's topk_weights and so of grad_topk_weights, takes the backward with torch.autograd.grad
# through that forward and writes the gradients of the hidden states and the weight into the preallocated outputs (the
# logits the module also returns are not used by the MoE block, so they receive no gradient). The class's
# use_kernel_forward_from_hub("SoftmaxTopKRouter") decorator leaves this forward in place: the pinned Hub kernel
# mapping has no entry of that name, and the Census inventory recorded this forward.
import torch
from torch.nn import functional as F

TOP_K = 10


def router_forward(hidden_states, weight):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    router_logits = F.linear(hidden_states, weight)  # (seq_len, num_experts)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(router_probs, TOP_K, dim=-1)  # (seq_len, top_k)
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
