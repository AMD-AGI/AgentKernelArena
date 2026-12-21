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
# Gemma3nTextMLP.forward and Gemma3nTextMLP._gaussian_topk of
# huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22, src/transformers/models/gemma3n/modeling_gemma3n.py
# lines 962-985 (the class is lines 950-985), in a layer whose activation_sparsity is 0.95 (Gemma 3n E4B's layers
# 0-9), with the module's weights passed in; run() writes the result into the preallocated output. The sparsity
# target is created on the device with torch.full instead of torch.tensor, which copies from the host and cannot be
# captured in a CUDA graph; it holds the same float32 value.
import torch
from torch import nn
from torch.nn import functional as F

ACTIVATION_SPARSITY = 0.95  # text_config.activation_sparsity_pattern[layer_idx] for layers 0-9


def _gaussian_topk(inputs):
    target_sparsity_tensor = torch.full((), ACTIVATION_SPARSITY, dtype=torch.float32, device=inputs.device)
    # normal_dist and std_multiplier are adapted from jax.scipy.stats.norm.ppf().
    #
    # References:
    #   *   https://docs.jax.dev/en/latest/_autosummary/jax.scipy.stats.norm.ppf.html
    #   *   https://pytorch.org/docs/stable/distributions.html#torch.distributions.normal.Normal
    #   *   https://pytorch.org/docs/stable/distributions.html#torch.distributions.transformed_distribution.TransformedDistribution.icdf
    normal_dist = torch.distributions.normal.Normal(0, 1)
    std_multiplier: torch.Tensor = normal_dist.icdf(target_sparsity_tensor)
    std_multiplier = std_multiplier.type(inputs.dtype)
    inputs_mean = torch.mean(inputs, dim=-1, keepdim=True)
    inputs_std = torch.std(inputs, dim=-1, keepdim=True, unbiased=False)
    cutoff_x = inputs_mean + inputs_std * std_multiplier
    return nn.functional.relu(inputs - cutoff_x)


def _gemma3n_text_mlp(hidden_states, gate_proj_weight, up_proj_weight, down_proj_weight):
    gate_proj = F.linear(hidden_states, gate_proj_weight)
    gate_proj = _gaussian_topk(gate_proj)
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
