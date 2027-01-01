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
# The backward of Phi3RMSNorm.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/phi3/modeling_phi3.py lines 266-271 (Glm4MoeRMSNorm.forward of
# src/transformers/models/glm4_moe/modeling_glm4_moe.py lines 320-325 is the same code), written out in the order and
# at the rounding points of its autograd graph, with the given rsigma in place of the forward's
# torch.rsqrt(variance + self.variance_epsilon). The forward output is not recomputed. The weight gradient, which the
# module returns in bfloat16 from its bfloat16-rounded normalized input, is summed in float32 from the float32
# normalized input, the float32 dgamma of the operator's interface.
import torch


def run(*, dy, x, gamma, rsigma, dx, dgamma):
    hidden_states = x.to(torch.float32)  # hidden_states.to(torch.float32)
    r = rsigma.unsqueeze(-1)  # torch.rsqrt(variance + self.variance_epsilon), saved by the forward
    # self.weight * hidden_states.to(input_dtype): the gradient of the bfloat16 normalized input, then of its cast.
    grad_normalized = (dy * gamma).to(torch.float32)
    # hidden_states * rsqrt(...): the direct term and the gradient of rsigma.
    grad_rsigma = (grad_normalized * hidden_states).sum(-1, keepdim=True)
    # rsqrt, mean over the hidden axis and pow(2), in autograd's order.
    grad_variance = -0.5 * grad_rsigma * r.pow(3)
    grad_square = grad_variance.expand_as(hidden_states) / hidden_states.shape[-1]
    grad_hidden = grad_normalized * r + grad_square * (2.0 * hidden_states)
    dx.copy_(grad_hidden)
    torch.sum(dy.to(torch.float32) * (hidden_states * r), dim=0, out=dgamma)
