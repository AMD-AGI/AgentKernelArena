# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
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
# The language-model head of Gemma3nForCausalLM in huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3n/modeling_gemma3n.py: lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
# (line 1799), applied in forward (lines 1807-1865) at line 1849 to every position (logits_to_keep 0, as in training).
# Its weight is tied to the embedding table (_tied_weights_keys, line 1789). nn.Linear.forward is
# F.linear(input, weight, bias) with no bias, which for a matrix input is the product input @ weight.T (torch.mm);
# ROCm PyTorch runs it as one hipBLASLt bfloat16 GEMM. The batch and sequence axes are flattened into the rows of a,
# and run() writes the product straight into the preallocated output instead of returning a new tensor. The final
# logit softcapping that forward applies after the head (lines 1850-1853) is not part of it.
import torch


def run(*, a, b, out):
    # a is the final norm's hidden states [tokens, hidden]; b is lm_head.weight [vocab, hidden].
    torch.mm(a, b.T, out=out)
