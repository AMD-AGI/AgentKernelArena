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
# weight passed in and the configuration of Qwen3-Next-80B-A3B (top-10 experts, norm_topk_prob) as constants. Its
# top-k returns a row's 10 experts by decreasing probability; run() sorts each row's (id, weight) pairs by expert id,
# the task's order, after the module's computation, and writes the module's weights and ids into the preallocated
# outputs (the logits it also returns are not used by the MoE block).
import torch
from torch.nn import functional as F

TOP_K = 10
NORM_TOPK_PROB = True


def router_forward(hidden_states, weight):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    router_logits = F.linear(hidden_states, weight)  # (seq_len, num_experts)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(router_probs, TOP_K, dim=-1)  # (seq_len, top_k)
    if NORM_TOPK_PROB:
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)
    router_scores = router_top_value
    return router_logits, router_scores, router_indices


def run(*, hidden_states, weight, topk_weights, topk_ids):
    _, weights, indices = router_forward(hidden_states, weight)
    indices, order = indices.sort(dim=-1)
    topk_weights.copy_(weights.gather(1, order))
    topk_ids.copy_(indices)
