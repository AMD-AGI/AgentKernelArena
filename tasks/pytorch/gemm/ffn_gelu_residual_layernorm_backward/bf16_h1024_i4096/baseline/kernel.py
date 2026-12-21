# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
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
# The backward of BertLayer.feed_forward_chunk of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/bert/modeling_bert.py lines 416-419, with the modules it calls: BertIntermediate.forward
# (lines 336-339) with ACT2FN["gelu"], GELUActivation (src/transformers/activations.py lines 69-89,
# nn.functional.gelu, the exact erf form), and BertOutput.forward (lines 349-353). XLMRobertaLayer.feed_forward_chunk
# (src/transformers/models/xlm_roberta/modeling_xlm_roberta.py lines 461-464) with XLMRobertaIntermediate.forward
# (lines 381-384) and XLMRobertaOutput.forward (lines 394-398) is the same code. The modules' parameters and the
# LayerNorm's epsilon (config.json layer_norm_eps) are passed in, the hidden size is a constant, nn.Linear calls are
# F.linear, nn.LayerNorm is F.layer_norm, dropout (hidden_dropout_prob 0.1 in the configs, taken as 0: the identity)
# is dropped, the token axes are flattened (the block acts on each token alone), and run() takes the backward with
# torch.autograd.grad, writing the seven gradients into the preallocated outputs.
import torch
import torch.nn.functional as F

HIDDEN_SIZE = 1024


def intermediate(hidden_states, dense_weight, dense_bias):
    """BertIntermediate.forward."""
    hidden_states = F.linear(hidden_states, dense_weight, dense_bias)
    hidden_states = F.gelu(hidden_states)
    return hidden_states


def output(hidden_states, input_tensor, dense_weight, dense_bias, layer_norm_weight, layer_norm_bias, layer_norm_eps):
    """BertOutput.forward."""
    hidden_states = F.linear(hidden_states, dense_weight, dense_bias)
    hidden_states = F.layer_norm(hidden_states + input_tensor, (HIDDEN_SIZE,), layer_norm_weight, layer_norm_bias,
                                 layer_norm_eps)
    return hidden_states


def run(*, x, w_up, b_up, w_down, b_down, layer_norm_weight, layer_norm_bias, epsilon, grad_out, grad_x, grad_w_up,
        grad_b_up, grad_w_down, grad_b_down, grad_layer_norm_weight, grad_layer_norm_bias):
    # w_up and w_down are intermediate.dense.weight [4096, 1024] and output.dense.weight [1024, 4096]. Every forward
    # step is one the backward reads: the up product and the GELU (h, and the GELU's derivative at the up product),
    # the down product plus the residual (the LayerNorm's input), and the LayerNorm's mean and inverse standard
    # deviation, which its forward kernel computes together with its output.
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            x, w_up, b_up, w_down, b_down, layer_norm_weight, layer_norm_bias)]
        attention_output, up_weight, up_bias, down_weight, down_bias, norm_weight, norm_bias = leaves
        # BertLayer.feed_forward_chunk
        intermediate_output = intermediate(attention_output, up_weight, up_bias)
        layer_output = output(intermediate_output, attention_output, down_weight, down_bias, norm_weight, norm_bias,
                              epsilon)
        gradients = torch.autograd.grad(layer_output, leaves, grad_out)
    for destination, gradient in zip((grad_x, grad_w_up, grad_b_up, grad_w_down, grad_b_down, grad_layer_norm_weight,
                                      grad_layer_norm_bias), gradients):
        destination.copy_(gradient)
