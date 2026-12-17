# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright 2020 The HuggingFace Team. All rights reserved.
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
# NemotronHMLP.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/nemotron_h/modeling_nemotron_h.py lines 649-650 (the class is lines 639-650), with the
# module's weights passed in and its ACT2FN["relu2"], ReLUSquaredActivation.forward of
# src/transformers/activations.py lines 211-214 (the class is lines 206-214), inlined; run() writes the result into
# the preallocated output.
import torch
from torch.nn import functional as F


def _relu_squared(input):
    relu_applied = F.relu(input)
    squared = torch.square(relu_applied)
    return squared


def _nemotron_h_mlp(x, up_proj_weight, down_proj_weight):
    return F.linear(_relu_squared(F.linear(x, up_proj_weight)), down_proj_weight)


def run(*, x, w_up, w_down, out):
    # w_up and w_down are up_proj.weight [intermediate, hidden] and down_proj.weight [hidden, intermediate].
    out.copy_(_nemotron_h_mlp(x, w_up, w_down))
