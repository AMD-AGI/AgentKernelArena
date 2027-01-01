# Copyright 2025 The HuggingFace Team. All rights reserved.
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
# GptOssTopKRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gpt_oss/modeling_gpt_oss.py lines 126-130 (the class at 117-130), with the module's weight
# and bias passed in and the configuration of GPT-OSS-120B (top-4 experts) as a constant. Its top-k returns a row's 4
# experts by decreasing logit; run() sorts each row's (id, weight) pairs by expert id, the task's order, after the
# module's computation, and writes the module's weights and ids into the preallocated outputs (the logits it also
# returns are not used by the MoE block).
import torch
from torch.nn import functional as F

TOP_K = 4


def router_forward(hidden_states, weight, bias):
    router_logits = F.linear(hidden_states, weight, bias)  # (num_tokens, num_experts)
    router_top_value, router_indices = torch.topk(router_logits, TOP_K, dim=-1)  # (num_tokens, top_k)
    router_scores = torch.nn.functional.softmax(router_top_value, dim=1, dtype=router_top_value.dtype)
    return router_logits, router_scores, router_indices


def run(*, hidden_states, weight, bias, topk_weights, topk_ids):
    _, weights, indices = router_forward(hidden_states, weight, bias)
    indices, order = indices.sort(dim=-1)
    topk_weights.copy_(weights.gather(1, order))
    topk_ids.copy_(indices)
