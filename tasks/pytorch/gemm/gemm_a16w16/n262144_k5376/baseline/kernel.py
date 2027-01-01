# Copyright 2026 the HuggingFace Team. All rights reserved.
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
# The language-model head of Gemma4ForCausalLM in huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma4/modeling_gemma4.py: lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
# (line 1866 of Gemma4ForCausalLM.__init__ at 1862-1869), applied at line 1928 of Gemma4ForCausalLM.forward
# (lines 1874-1946) to every position (logits_to_keep 0, as in training). Its weight is tied to the embedding table
# (_tied_weights_keys, line 1855). nn.Linear.forward is F.linear(input, weight) without a bias, which for a matrix
# input is the product input @ weight.T (torch.mm). The batch and sequence axes are flattened into the rows of a, and
# run() has that product written straight into the preallocated output, as the module's GEMM writes its logits,
# instead of copying a new tensor into it; the result is bitwise the module's. The final logit softcapping that
# forward applies after the head (lines 1929-1932) is not part of it.
import torch


def run(*, a, b, out):
    # a is the final norm's hidden states [tokens, hidden]; b is lm_head.weight [vocab, hidden].
    torch.mm(a, b.T, out=out)
