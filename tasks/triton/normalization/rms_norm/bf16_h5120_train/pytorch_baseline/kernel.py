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
# Phi3RMSNorm.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/phi3/modeling_phi3.py lines 266-271 (Glm4MoeRMSNorm.forward of
# src/transformers/models/glm4_moe/modeling_glm4_moe.py lines 320-325 is the same code), with the module's weight and
# its variance_epsilon passed in and the final product written into the preallocated output.
import torch


def run(*, x, weight, epsilon, out):
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + epsilon)
    torch.mul(weight, hidden_states.to(input_dtype), out=out)
