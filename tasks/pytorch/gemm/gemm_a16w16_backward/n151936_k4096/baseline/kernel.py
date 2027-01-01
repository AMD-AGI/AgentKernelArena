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
# The backward of the language-model head of Qwen3VLForConditionalGeneration in
# huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/qwen3_vl/modeling_qwen3_vl.py: lm_head = nn.Linear(text_config.hidden_size,
# text_config.vocab_size, bias=False) (line 1253), applied in forward (lines 1358-1359) to every position
# (logits_to_keep 0, as in training). nn.Linear.forward is F.linear(input, weight) without a bias, the product
# input @ weight.T; autograd's backward of that product is grad_input = grad_output @ weight and
# grad_weight = grad_output^T @ input, which run() writes straight into the preallocated outputs.
import torch


def run(*, a, b, grad_out, grad_a, grad_b):
    # a is the final norm's hidden states [tokens, hidden], b is lm_head.weight [vocab, hidden] and grad_out is the
    # loss's gradient of the logits [tokens, vocab].
    torch.mm(grad_out, b, out=grad_a)
    torch.mm(grad_out.T, a, out=grad_b)
