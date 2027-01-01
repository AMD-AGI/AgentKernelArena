# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2019 Facebook AI Research and the HuggingFace Inc. team.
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
# BertAttention.forward of huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/bert/modeling_bert.py lines 306-324, as a training step of the encoder runs it
# (self-attention, no cache, no padding mask, dropout 0) with the "eager" attention implementation, with the functions
# and modules it calls: BertSelfAttention.forward (lines 166-205), eager_attention_forward (lines 112-137) and
# BertSelfOutput.forward (lines 290-294). XLMRobertaAttention.forward
# (src/transformers/models/xlm_roberta/modeling_xlm_roberta.py lines 351-369) with XLMRobertaSelfAttention.forward
# (lines 211-250), eager_attention_forward (lines 157-182) and XLMRobertaSelfOutput.forward (lines 335-339) is the same
# code. Without padding there is no attention mask, so the attention is over every key of the sequence. The model's
# default "sdpa" implementation is not used: in the scoring image, scaled_dot_product_attention's flash and
# memory-efficient kernels return nondeterministic, sometimes wrong results for long non-causal sequences of 64-channel
# heads. The module's parameters and the LayerNorm's epsilon (config.json layer_norm_eps) are passed in, the head size
# is a constant, nn.Linear calls are F.linear, nn.LayerNorm is F.layer_norm and dropout (the identity at p 0) is
# dropped. run() takes the backward with torch.autograd.grad and writes the eleven gradients into the preallocated
# outputs. Every forward product is one the backward reads: the projections (the attention's inputs), the logits and
# their softmax (the probabilities), the attention output (the output projection's weight gradient), the output
# projection plus the residual (the LayerNorm's input), and the LayerNorm's mean and inverse standard deviation, which
# its forward kernel computes together with its output. The attention runs on groups of sequences whose logits hold at
# most 2^30 elements, and one sequence at a time when seq_len is not a multiple of 64 (in the scoring image the batched
# bfloat16 logit product is intermittently wrong for many sequences at lengths just above a multiple of 64); every row
# still spans all keys of its sequence. The module is one autograd graph, as upstream.
import torch
import torch.nn.functional as F

HIDDEN_SIZE = 1024
HEAD_DIM = 64  # attention_head_size = hidden_size / num_attention_heads
SCALING = HEAD_DIM ** -0.5
MAX_LOGITS = 1 << 30  # elements of the attention logits of one group of sequences
ALIGNED_LENGTH = 64  # sequences of a multiple of this length may be attended together


def eager_attention_forward(query, key, value, scaling):
    """eager_attention_forward without a mask or dropout."""
    # Take the dot product between "query" and "key" to get the raw attention scores.
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling

    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output


def group_size(batch, heads, length):
    """Sequences attended in one batched product."""
    if length % ALIGNED_LENGTH:
        return 1
    return max(1, min(batch, MAX_LOGITS // (heads * length * length)))


def projections(hidden_states, query_weight, query_bias, key_weight, key_bias, value_weight, value_bias):
    """BertSelfAttention.forward up to the attention: [batch, heads, seq_len, head_dim] each."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, HEAD_DIM)

    # get all proj
    query_layer = F.linear(hidden_states, query_weight, query_bias).view(*hidden_shape).transpose(1, 2)
    key_layer = F.linear(hidden_states, key_weight, key_bias).view(*hidden_shape).transpose(1, 2)
    value_layer = F.linear(hidden_states, value_weight, value_bias).view(*hidden_shape).transpose(1, 2)
    return query_layer, key_layer, value_layer


def attention(query_layer, key_layer, value_layer):
    """The eager attention of every group of sequences: [batch, seq_len, heads * head_dim]."""
    batch, heads, length, _ = query_layer.shape
    group = group_size(batch, heads, length)
    attn_output = torch.cat([
        eager_attention_forward(query_layer[start:start + group], key_layer[start:start + group],
                                value_layer[start:start + group], SCALING)
        for start in range(0, batch, group)])
    return attn_output.reshape(batch, length, -1).contiguous()


def self_output(hidden_states, input_tensor, dense_weight, dense_bias, layer_norm_weight, layer_norm_bias,
                layer_norm_eps):
    """BertSelfOutput.forward."""
    hidden_states = F.linear(hidden_states, dense_weight, dense_bias)
    hidden_states = F.layer_norm(hidden_states + input_tensor, (HIDDEN_SIZE,), layer_norm_weight, layer_norm_bias,
                                 layer_norm_eps)
    return hidden_states


def run(*, hidden_states, query_weight, query_bias, key_weight, key_bias, value_weight, value_bias, dense_weight,
        dense_bias, layer_norm_weight, layer_norm_bias, epsilon, grad_out, grad_hidden_states, grad_query_weight,
        grad_query_bias, grad_key_weight, grad_key_bias, grad_value_weight, grad_value_bias, grad_dense_weight,
        grad_dense_bias, grad_layer_norm_weight, grad_layer_norm_bias):
    eps = float(epsilon)
    destinations = (grad_hidden_states, grad_query_weight, grad_query_bias, grad_key_weight, grad_key_bias,
                    grad_value_weight, grad_value_bias, grad_dense_weight, grad_dense_bias, grad_layer_norm_weight,
                    grad_layer_norm_bias)
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_() for tensor in (
            hidden_states, query_weight, query_bias, key_weight, key_bias, value_weight, value_bias, dense_weight,
            dense_bias, layer_norm_weight, layer_norm_bias)]
        x, w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o, gamma, beta = leaves
        # BertAttention.forward as one graph, differentiated as upstream.
        query_layer, key_layer, value_layer = projections(x, w_q, b_q, w_k, b_k, w_v, b_v)
        attn_output = attention(query_layer, key_layer, value_layer)
        out = self_output(attn_output, x, w_o, b_o, gamma, beta, eps)
        gradients = torch.autograd.grad(out, leaves, grad_out)
    for destination, gradient in zip(destinations, gradients):
        destination.copy_(gradient)
