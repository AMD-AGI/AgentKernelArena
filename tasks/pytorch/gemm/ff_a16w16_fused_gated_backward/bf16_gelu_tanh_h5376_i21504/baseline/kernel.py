# Copyright 2026 the HuggingFace Team. All rights reserved.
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
# The backward of Gemma4TextMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma4/modeling_gemma4.py lines 1074-1076 (the class is lines 1060-1076), with the module's
# weights passed in and its ACT2FN["gelu_pytorch_tanh"] as F.gelu(..., approximate="tanh"). run() recomputes only the
# forward products the backward reads (gate_proj, up_proj and the gated intermediate), not the down projection's
# output; it takes the down projection's two gradients as autograd's matrix-product backward forms them and the rest
# with torch.autograd.grad, and writes the gradients into the preallocated outputs.
import torch
from torch.nn import functional as F


def _gated_intermediate(x, gate_proj_weight, up_proj_weight):
    """Line 1075 of Gemma4TextMLP.forward without its down_proj: the input of down_proj."""
    return F.gelu(F.linear(x, gate_proj_weight), approximate="tanh") * F.linear(x, up_proj_weight)


def run(*, x, w_up, w_down, grad_out, grad_x, grad_w_up, grad_w_down):
    # gate_proj.weight and up_proj.weight, the module's two parameters, are the two halves of the stacked w_up (gate
    # rows first), each its own autograd leaf; down_proj.weight is [hidden, intermediate] and the task stores its
    # transpose.
    intermediate = w_down.shape[0]
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        gate_proj_weight = w_up[:intermediate].detach().requires_grad_()
        up_proj_weight = w_up[intermediate:].detach().requires_grad_()
        h = _gated_intermediate(hidden_states, gate_proj_weight, up_proj_weight)
    # down_proj(h) = h @ w_down with down_proj.weight = w_down^T: autograd's backward of that product
    # gives grad_h = grad_out @ w_down^T and grad_w_down = h^T @ grad_out.
    grad_h = torch.mm(grad_out, w_down.t())
    grad_w_down.copy_(torch.mm(h.detach().t(), grad_out))
    gradients = torch.autograd.grad(h, (hidden_states, gate_proj_weight, up_proj_weight), grad_h)
    for destination, gradient in zip((grad_x, grad_w_up[:intermediate], grad_w_up[intermediate:]), gradients):
        destination.copy_(gradient)
