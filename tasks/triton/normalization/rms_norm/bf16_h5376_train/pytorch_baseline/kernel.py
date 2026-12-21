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
# Gemma4RMSNorm._norm and forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma4/modeling_gemma4.py lines 214-217 and 219-223 (with_scale true, as in every
# decoder-layer norm), with the module's weight and its eps (the epsilon input) passed in and the final conversion
# written into the preallocated output.
import torch


def run(*, x, weight, epsilon, out):
    hidden_states = x.float()
    mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + epsilon
    # Use torch.pow() (over torch.sqrt() or torch.rsqrt()) to address compiler differences between Torch and JAX
    normed_output = hidden_states * torch.pow(mean_squared, -0.5)
    normed_output = normed_output * weight.float()
    out.copy_(normed_output)
