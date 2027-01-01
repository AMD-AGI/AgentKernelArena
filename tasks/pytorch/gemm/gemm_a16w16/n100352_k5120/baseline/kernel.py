# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
# The language-model head of Phi3ForCausalLM in huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/phi3/modeling_phi3.py: lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
# (line 426), applied in forward (lines 474-475) to every position (logits_to_keep 0, as in training).
# nn.Linear.forward is F.linear(input, weight, bias) with no bias, which for a matrix input is the product
# input @ weight.T (torch.mm). The batch and sequence axes are flattened into the rows of a, and run() has that
# product written straight into the preallocated output, as the module's GEMM writes its logits, instead of copying a
# new tensor into it; the result is bitwise the module's.
import torch


def run(*, a, b, out):
    # a is the final norm's hidden states [tokens, hidden]; b is lm_head.weight [vocab, hidden].
    torch.mm(a, b.T, out=out)
