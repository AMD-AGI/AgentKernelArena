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
# The language-model head of Gemma3ForCausalLM in huggingface/transformers@e41087b973a6542ad64f341b68ed8991b0318e22,
# src/transformers/models/gemma3/modeling_gemma3.py: lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
# (line 583), applied in forward (line 633) to every position (logits_to_keep 0, as in training). Its weight is
# tied to the embedding table (_tied_weights_keys, line 573). nn.Linear.forward is F.linear(input, weight, bias)
# with no bias, which for a matrix input is the product input @ weight.T (torch.mm). The batch and sequence axes are
# flattened into the rows of a, and run() writes that product straight into the preallocated output instead of
# copying a new tensor into it; the result is bitwise the module's. Gemma 3's config sets no final logit
# softcapping, so the logits leave forward as the head computes them.
import torch


def run(*, a, b, out):
    # a is the final norm's hidden states [tokens, hidden]; b is lm_head.weight [vocab, hidden].
    torch.mm(a, b.T, out=out)
