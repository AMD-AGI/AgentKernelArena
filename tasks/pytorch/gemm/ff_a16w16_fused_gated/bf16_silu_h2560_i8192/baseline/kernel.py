# Copyright 2024 AI21 Labs Ltd. and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
# JambaMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/jamba/modeling_jamba.py lines 638-640 (the class is lines 627-640), with the module's
# weights passed in; run() writes the result into the preallocated output.
from torch.nn import functional as F


def _jamba_mlp(x, gate_proj_weight, up_proj_weight, down_proj_weight):
    down_proj = F.linear(F.silu(F.linear(x, gate_proj_weight)) * F.linear(x, up_proj_weight),  # ACT2FN["silu"]
                         down_proj_weight)
    return down_proj


def run(*, x, w_up, w_down, out):
    # gate_proj.weight and up_proj.weight are the two halves of the stacked w_up (gate rows first);
    # down_proj.weight is [hidden, intermediate] and the task stores its transpose.
    intermediate = w_down.shape[0]
    out.copy_(_jamba_mlp(x, w_up[:intermediate], w_up[intermediate:], w_down.t()))
