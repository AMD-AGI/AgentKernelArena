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
# ModernBertMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/modernbert/modeling_modernbert.py lines 88-90 (the class is lines 73-90), with the module's
# weights passed in; run() writes the result into the preallocated output.
from torch.nn import functional as F


def _modernbert_mlp(hidden_states, wi_weight, wo_weight):
    # ACT2FN["gelu"] is GELUActivation, which calls F.gelu (the exact erf form); self.drop is Dropout(p=0.0), the
    # identity.
    input, gate = F.linear(hidden_states, wi_weight).chunk(2, dim=-1)
    return F.linear(F.gelu(input) * gate, wo_weight)


def run(*, x, w_up, w_down, out):
    # w_up is Wi.weight as is; Wo.weight is [hidden, intermediate], the task stores its transpose.
    out.copy_(_modernbert_mlp(x, w_up, w_down.t()))
