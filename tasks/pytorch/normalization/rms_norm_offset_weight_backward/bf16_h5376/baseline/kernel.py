# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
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
# The backward of Gemma3RMSNorm._norm and forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3/modeling_gemma3.py lines 142-143 and 145-150 (class at lines 136-153), written out in
# the order and at the rounding points of the module's autograd graph. The forward's rsigma and normalized input,
# which the backward reads, are recomputed from x; the forward output is not computed.
import torch

EPS = 1e-6  # rms_norm_eps of Gemma 3 27B (Gemma3TextConfig's default; its config.json does not set it)


def run(*, x, weight, grad_out, grad_x, grad_weight):
    hidden_states = x.float()  # _norm(x.float())
    # x.pow(2).mean(-1, keepdim=True), torch.rsqrt(... + self.eps): recomputed, the backward reads them.
    r = torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + EPS)
    normalized = hidden_states * r
    # output.type_as(x): the gradient of the cast; output * (1.0 + self.weight.float()): both factors' gradients.
    grad = grad_out.float()
    grad_normalized = grad * (1.0 + weight.float())
    grad_weight.copy_((grad * normalized).sum(0))  # summed over the tokens in float32, then cast
    # x * torch.rsqrt(...): the direct term and the gradient of rsigma.
    grad_rsigma = (grad_normalized * hidden_states).sum(-1, keepdim=True)
    # rsqrt, mean over the hidden axis and pow(2), in autograd's order.
    grad_variance = -0.5 * grad_rsigma * r.pow(3)
    grad_square = grad_variance.expand_as(hidden_states) / hidden_states.shape[-1]
    grad_hidden = grad_normalized * r + grad_square * (2.0 * hidden_states)
    grad_x.copy_(grad_hidden)
