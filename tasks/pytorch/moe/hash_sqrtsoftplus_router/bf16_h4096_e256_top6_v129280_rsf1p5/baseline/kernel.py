# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Copyright 2020 The HuggingFace Team. All rights reserved.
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
# DeepseekV4HashRouter.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/deepseek_v4/modeling_deepseek_v4.py lines 1117-1126 (the class at 1098-1126), with the
# module's weight and tid2eid table and the token ids passed in and DeepSeek-V4-Flash's configuration (top-6,
# scoring_func sqrtsoftplus, routed_scaling_factor 1.5) as constants. The score function is ACT2FN["sqrtsoftplus"]
# (SqrtSoftplusActivation, src/transformers/activations.py lines 217-221: softplus(x).sqrt()). The module keeps the
# table's order of a row's 6 experts; run() sorts each row's (id, weight) pairs by expert id, the task's order, after
# the module's computation, and writes the weights and ids into the preallocated outputs. The router logits, which
# DeepseekV4SparseMoeBlock discards, are not an output.
import torch
from torch.nn import functional as F

TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5


def router_forward(hidden_states, weight, input_ids, tid2eid):
    hidden_dim = weight.shape[1]
    flat = hidden_states.reshape(-1, hidden_dim)
    logits = F.linear(flat, weight)
    scores = F.softplus(logits).sqrt()
    indices = tid2eid[input_ids.reshape(-1)].long()
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * ROUTED_SCALING_FACTOR, indices


def run(*, hidden_states, weight, input_ids, tid2eid, topk_weights, topk_ids):
    _, weights, indices = router_forward(hidden_states, weight, input_ids, tid2eid)
    indices, order = indices.sort(dim=-1)
    topk_weights.copy_(weights.gather(1, order))
    topk_ids.copy_(indices)
