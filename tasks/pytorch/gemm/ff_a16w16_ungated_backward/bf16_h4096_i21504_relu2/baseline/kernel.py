# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
# The backward of NemotronHMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/nemotron_h/modeling_nemotron_h.py lines 649-650 (the class is lines 639-650), with the
# module's weights passed in and its ACT2FN["relu2"], ReLUSquaredActivation.forward of
# src/transformers/activations.py lines 211-214 (the class is lines 206-214), inlined. run() recomputes only the
# forward products the backward reads (up_proj and the squared ReLU), not the down projection's output; it takes the
# down projection's two gradients as autograd's matrix-product backward forms them and the rest with
# torch.autograd.grad, and writes the gradients into the preallocated outputs.
import torch
from torch.nn import functional as F


def _relu_squared(input):
    relu_applied = F.relu(input)
    squared = torch.square(relu_applied)
    return squared


def _intermediate(x, up_proj_weight):
    """self.act_fn(self.up_proj(x)), line 650 of NemotronHMLP.forward at 649-650: the input of down_proj."""
    return _relu_squared(F.linear(x, up_proj_weight))


def run(*, x, w_up, w_down, grad_out, grad_x, grad_w_up, grad_w_down):
    # w_up and w_down are up_proj.weight [intermediate, hidden] and down_proj.weight [hidden, intermediate].
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        up_proj_weight = w_up.detach().requires_grad_()
        h = _intermediate(hidden_states, up_proj_weight)
    # down_proj(h) = h @ w_down^T: autograd's backward of that product gives grad_h = grad_out @ w_down and
    # grad_w_down = grad_out^T @ h.
    grad_h = torch.mm(grad_out, w_down)
    grad_w_down.copy_(torch.mm(grad_out.t(), h.detach()))
    gradients = torch.autograd.grad(h, (hidden_states, up_proj_weight), grad_h)
    for destination, gradient in zip((grad_x, grad_w_up), gradients):
        destination.copy_(gradient)
