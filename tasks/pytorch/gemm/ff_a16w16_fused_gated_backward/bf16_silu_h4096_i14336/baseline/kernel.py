# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Copyright 2020 The HuggingFace Team. All rights reserved. (src/transformers/activations.py)
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
# The backward of LlamaMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/llama/modeling_llama.py lines 163-165 (the class is lines 152-165; Llama 3.1 8B's
# mlp_bias is false), with the module's weights passed in and its ACT2FN["silu"], SiLUActivation.forward of
# src/transformers/activations.py lines 102-103 (the class is lines 92-103), as F.silu. run() recomputes only the
# forward products the backward reads (gate_proj, up_proj and the gated intermediate), not the down projection's
# output; it takes the down projection's two gradients as autograd's matrix-product backward forms them and the rest
# with torch.autograd.grad, and writes the gradients into the preallocated outputs.
import torch
from torch.nn import functional as F


def _gated_intermediate(x, gate_proj_weight, up_proj_weight):
    """Line 164 of LlamaMLP.forward without its down_proj: the input of down_proj."""
    return F.silu(F.linear(x, gate_proj_weight)) * F.linear(x, up_proj_weight)  # ACT2FN["silu"]


def run(*, x, w_up, w_down, grad_out, grad_x, grad_w_up, grad_w_down):
    # gate_proj.weight and up_proj.weight are the two halves of the stacked w_up (gate rows first);
    # down_proj.weight is [hidden, intermediate] and the task stores its transpose.
    intermediate = w_down.shape[0]
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        gate_proj_weight = w_up[:intermediate].detach().requires_grad_()
        up_proj_weight = w_up[intermediate:].detach().requires_grad_()
        h = _gated_intermediate(hidden_states, gate_proj_weight, up_proj_weight)
    # down_proj(h) = h @ w_down with down_proj.weight = w_down^T: autograd's backward of that product gives
    # grad_h = grad_out @ w_down^T and grad_w_down = h^T @ grad_out.
    grad_h = torch.mm(grad_out, w_down.t())
    grad_w_down.copy_(torch.mm(h.detach().t(), grad_out))
    gradients = torch.autograd.grad(h, (hidden_states, gate_proj_weight, up_proj_weight), grad_h)
    for destination, gradient in zip((grad_x, grad_w_up[:intermediate], grad_w_up[intermediate:]), gradients):
        destination.copy_(gradient)
