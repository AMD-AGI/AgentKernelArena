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
# src/transformers/models/qwen3_vl/modeling_qwen3_vl.py lines 427-432, with the module's weight passed in and the
# final product written into the preallocated output.
import torch

VARIANCE_EPSILON = 1e-6  # config.json rms_norm_eps of Qwen3-VL-8B (text_config)


def run(*, x, weight, out):
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + VARIANCE_EPSILON)
    torch.mul(weight, hidden_states.to(input_dtype), out=out)
