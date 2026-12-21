# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
#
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
# The backward of Gemma3nTextMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3n/modeling_gemma3n.py lines 962-969 (the class is lines 950-985), in a layer whose
# activation_sparsity is 0.0 (Gemma 3n E4B's layers 10-34), so the Gaussian top-k branch is not taken; the module's
# weights are passed in and its ACT2FN["gelu_pytorch_tanh"] is F.gelu(approximate="tanh"). run() recomputes only the
# forward products the backward reads (gate_proj, up_proj and the gated intermediate), not the down projection's
# output; it takes the down projection's two gradients as autograd's matrix-product backward forms them and the rest
# with torch.autograd.grad, and writes the gradients into the preallocated outputs.
import torch
from torch.nn import functional as F


def _gated_intermediate(hidden_states, gate_proj_weight, up_proj_weight):
    """Lines 963 and 966-968 of Gemma3nTextMLP.forward without its down_proj: the input of down_proj."""
    gate_proj = F.linear(hidden_states, gate_proj_weight)
    activations = F.gelu(gate_proj, approximate="tanh")  # ACT2FN["gelu_pytorch_tanh"]
    up_proj = F.linear(hidden_states, up_proj_weight)
    return activations * up_proj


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
