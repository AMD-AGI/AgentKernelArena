# Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team. All rights reserved.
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
# The backward of ModernBertMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/modernbert/modeling_modernbert.py lines 88-90 (the class is lines 73-90), with the module's
# weights passed in. run() recomputes only the forward products the backward reads (the Wi product and the gated
# intermediate), not the Wo projection's output; it takes Wo's two gradients as autograd's matrix-product backward
# forms them and the rest with torch.autograd.grad, and writes the gradients into the preallocated outputs.
import torch
from torch.nn import functional as F


def _gated_intermediate(hidden_states, wi_weight):
    """Lines 89-90 of ModernBertMLP.forward without its Wo: the input of Wo."""
    # ACT2FN["gelu"] is GELUActivation, which calls F.gelu (the exact erf form); self.drop is Dropout(p=0.0), the
    # identity.
    input, gate = F.linear(hidden_states, wi_weight).chunk(2, dim=-1)
    return F.gelu(input) * gate


def run(*, x, w_up, w_down, grad_out, grad_x, grad_w_up, grad_w_down):
    # w_up is Wi.weight as is; Wo.weight is [hidden, intermediate], the task stores its transpose.
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        wi_weight = w_up.detach().requires_grad_()
        h = _gated_intermediate(hidden_states, wi_weight)
    # Wo(h) = h @ w_down with Wo.weight = w_down^T: autograd's backward of that product gives
    # grad_h = grad_out @ w_down^T and grad_w_down = h^T @ grad_out.
    grad_h = torch.mm(grad_out, w_down.t())
    grad_w_down.copy_(torch.mm(h.detach().t(), grad_out))
    gradients = torch.autograd.grad(h, (hidden_states, wi_weight), grad_h)
    for destination, gradient in zip((grad_x, grad_w_up), gradients):
        destination.copy_(gradient)
