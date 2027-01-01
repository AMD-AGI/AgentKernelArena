# Copyright 2025 Meituan and the HuggingFace Inc. team. All rights reserved.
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
# LongcatFlashTopkRouter.forward and .get_topk_indices of
# huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/longcat_flash/modeling_longcat_flash.py lines 142-149 and 151-155 (get_topk_indices, its
# @torch.no_grad() decorator included; the class at 130-155), with the module's classifier weight and correction bias
# passed in and the configuration of LongCat-Flash (512 routed and 256 zero-computation experts, top-12,
# routed_scaling_factor 6.0, no router bias) as constants. Its top-k leaves the order of a row's 12 entries unspecified;
# run() sorts each row's (id, weight) pairs by expert id, the task's order, after the module's computation, and writes
# the weights and ids into the preallocated outputs.
import torch
from torch.nn import functional as F

TOP_K = 12
ROUTED_SCALING_FACTOR = 6.0


def router_forward(hidden_states, weight, e_score_correction_bias):
    hidden_dim = weight.shape[1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    router_logits = F.linear(hidden_states.type(torch.float32), weight.type(torch.float32))
    scores = router_logits.softmax(dim=-1)
    topk_indices = get_topk_indices(scores, e_score_correction_bias)
    topk_weights = scores.gather(1, topk_indices)
    topk_weights = topk_weights * ROUTED_SCALING_FACTOR
    return router_logits, topk_weights.to(router_logits.dtype), topk_indices


@torch.no_grad()
def get_topk_indices(scores, e_score_correction_bias):
    n_routed_experts = e_score_correction_bias.shape[0]
    scores_for_choice = scores.view(-1, n_routed_experts) + e_score_correction_bias.unsqueeze(0)
    topk_indices = torch.topk(scores_for_choice, k=TOP_K, dim=-1, sorted=False)[1]
    return topk_indices


def run(*, hidden_states, weight, e_score_correction_bias, topk_weights, topk_ids):
    _, weights, indices = router_forward(hidden_states, weight, e_score_correction_bias)
    indices, order = indices.sort(dim=-1)
    topk_weights.copy_(weights.gather(1, order))
    topk_ids.copy_(indices)
