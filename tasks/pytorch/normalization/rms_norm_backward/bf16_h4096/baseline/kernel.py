# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
# Qwen3VLTextRMSNorm.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3_vl/modeling_qwen3_vl.py lines 427-432, with the module's weight passed in, and its
# backward taken with torch.autograd.grad inside run(), which writes the gradients into the preallocated outputs.
import torch

VARIANCE_EPSILON = 1e-6  # config.json rms_norm_eps of Qwen3-VL-8B (text_config)


def _qwen3_vl_text_rms_norm(hidden_states, weight):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + VARIANCE_EPSILON)
    return weight * hidden_states.to(input_dtype)


def run(*, dy, x, gamma, rsigma, dx, dgamma):
    # rsigma is not read: like the module's autograd graph, the forward computes it from x.
    with torch.enable_grad():
        hidden_states = x.detach().requires_grad_()
        weight = gamma.detach().requires_grad_()
        out = _qwen3_vl_text_rms_norm(hidden_states, weight)
        grad_x, grad_weight = torch.autograd.grad(out, (hidden_states, weight), dy)
    dx.copy_(grad_x)
    dgamma.copy_(grad_weight)
