# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
# Phi3MLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/phi3/modeling_phi3.py lines 58-64 (the class is lines 49-64), with the module's weights
# passed in, and its backward taken with torch.autograd.grad inside run(), which writes the gradients into the
# preallocated outputs.
import torch
from torch.nn import functional as F


def _phi3_mlp(hidden_states, gate_up_proj_weight, down_proj_weight):
    up_states = F.linear(hidden_states, gate_up_proj_weight)

    gate, up_states = up_states.chunk(2, dim=-1)
    up_states = up_states * F.silu(gate)  # ACT2FN["silu"]

    return F.linear(up_states, down_proj_weight)


def run(*, x, w_up, w_down, grad_out, grad_x, grad_w_up, grad_w_down):
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        gate_up_proj_weight = w_up.detach().requires_grad_()
        w_down_leaf = w_down.detach().requires_grad_()
        # down_proj.weight is [hidden, intermediate]; the task stores its transpose.
        out = _phi3_mlp(hidden_states, gate_up_proj_weight, w_down_leaf.t())
        gradients = torch.autograd.grad(out, (hidden_states, gate_up_proj_weight, w_down_leaf), grad_out)
    for destination, gradient in zip((grad_x, grad_w_up, grad_w_down), gradients):
        destination.copy_(gradient)
