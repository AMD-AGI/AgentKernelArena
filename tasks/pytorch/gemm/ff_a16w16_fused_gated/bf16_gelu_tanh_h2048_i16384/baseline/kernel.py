# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
#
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
# Gemma3nTextMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3n/modeling_gemma3n.py lines 962-969 (the class is lines 950-985), in a layer whose
# activation_sparsity is 0.0 (Gemma 3n E4B's layers 10-34), so the Gaussian top-k branch is not taken; the module's
# weights are passed in and run() writes the result into the preallocated output.
from torch.nn import functional as F


def _gemma3n_text_mlp(hidden_states, gate_proj_weight, up_proj_weight, down_proj_weight):
    gate_proj = F.linear(hidden_states, gate_proj_weight)
    # ACT2FN["gelu_pytorch_tanh"] is F.gelu(..., approximate="tanh")
    activations = F.gelu(gate_proj, approximate="tanh")
    up_proj = F.linear(hidden_states, up_proj_weight)
    down_proj = F.linear(activations * up_proj, down_proj_weight)
    return down_proj


def run(*, x, w_up, w_down, out):
    # w_up stacks gate_proj.weight over up_proj.weight; down_proj.weight is [hidden, intermediate], the task stores
    # its transpose.
    intermediate = w_down.shape[0]
    out.copy_(_gemma3n_text_mlp(x, w_up[:intermediate], w_up[intermediate:], w_down.t()))
