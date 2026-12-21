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
# The backward of Gemma4RMSNorm._norm and forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma4/modeling_gemma4.py lines 214-217 and 219-223 (with_scale true), written out in the
# order and at the rounding points of its autograd graph, with the given rsigma in place of the forward's
# torch.pow(mean_squared, -0.5): pow's backward factor mean_squared^(-3/2) is taken as rsigma^3. The forward output is
# not recomputed; the normalized input the weight gradient needs is recomputed from x and rsigma in float32, as the
# module saves it. The weight gradient, which the module sums in float32 and returns in bfloat16, is kept in float32,
# the float32 dgamma of the operator's interface.
import torch


def run(*, dy, x, gamma, rsigma, dx, dgamma):
    hidden_states = x.float()  # hidden_states.float()
    r = rsigma.unsqueeze(-1)  # torch.pow(mean_squared, -0.5), saved by the forward
    # normed_output.type_as(hidden_states) and normed_output * self.weight.float(): float32 throughout.
    grad_output = dy.float()
    grad_normed = grad_output * gamma.float()
    # hidden_states * torch.pow(mean_squared, -0.5): the direct term and the gradient of the power.
    grad_power = (grad_normed * hidden_states).sum(-1, keepdim=True)
    # torch.pow(mean_squared, -0.5), the + eps, mean over the hidden axis and pow(2), in autograd's order.
    grad_mean_squared = grad_power * (-0.5 * r.pow(3))
    grad_square = grad_mean_squared.expand_as(hidden_states) / hidden_states.shape[-1]
    grad_hidden = grad_normed * r + grad_square * (2.0 * hidden_states)
    dx.copy_(grad_hidden)
    torch.sum(grad_output * (hidden_states * r), dim=0, out=dgamma)
