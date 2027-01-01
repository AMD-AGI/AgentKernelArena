# Backward of the bf16 GEMM, N=128256, K=4096: the Llama 3.1 8B language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `llama_3_1_8b` (`meta-llama/Llama-3.1-8B-Instruct` at
  revision `0e9e39f249a16976918f6564b8830bc894c89659`) and `llama_3_2_11b_vision`
  (`meta-llama/Llama-3.2-11B-Vision-Instruct` at revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`, its
  `text_config`): `hidden_size` 4096, `vocab_size` 128256, `tie_word_embeddings` false, so `lm_head.weight` is a
  parameter of its own, not the token embedding table.
- Block `lm_head (torch.nn.Linear)`: built in `LlamaForCausalLM.__init__` as
  `nn.Linear(config.hidden_size, config.vocab_size, bias=False)` (`src/transformers/models/llama/modeling_llama.py`
  line 422 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied in its `forward` at
  lines 470-471 with `logits_to_keep` 0, as in training; `MllamaForCausalLM` (`models/mllama/modeling_mllama.py`)
  builds the same head at line 1171 and applies it at lines 1248-1249. This task is the head's vector-Jacobian
  product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 4.8% of the training floor of
  either model, 67% of it in the backward.

## Interface

```text
forward:  out = a @ b^T
inputs:   a [m, 4096] (the final norm's hidden states), b [128256, 4096] (lm_head.weight), grad_out [m, 128256]
outputs:  grad_a = grad_out @ b        [m, 4096]
          grad_b = grad_out^T @ a      [128256, 4096]
```

All tensors are bfloat16. The inputs are those of the forward operator `gemm_a16w16` (`a [m, k]`, `b [n, k]`) in its
layout, followed by `grad_out`, the loss's gradient of the logits. The backward needs no forward product. There is
no mutable state; `m`, the batch and sequence axes flattened, runs from 128 to 65536 tokens.

## Reference

`reference.py` forms both products in float64 from the bfloat16 inputs, 2048 tokens of `grad_out` at a time
(`grad_b` summed over the chunks in float64), and returns them unrounded. Checked once against `torch.autograd.grad`
through `LlamaForCausalLM` and `MllamaForCausalLM` of the pinned files in float64, each with its decoder replaced by a
stub that returns the task's hidden states and its `lm_head` given `b`: equal to within 2.5e-16 of each gradient's
largest value on both scored draws of 128, 4093 and 16744 tokens.

## Baseline

`baseline/kernel.py` is the backward of the module's call, `F.linear(a, b)` without a bias: autograd's two products,
`grad_out @ b` and `grad_out^T @ a`, written as `torch.mm` calls into the preallocated outputs, bitwise equal to
`torch.autograd.grad` through the bfloat16 `F.linear` on every scored draw, and bitwise repeatable (four runs of every
scored draw). On ROCm each is one hipBLASLt GEMM with float32 accumulation and one rounding to bfloat16. No
production kernel in this repository computes this backward, so the module's products are the baseline and **the
score is the speedup over them**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.518 ms |
| 1024 | 1.72 ms |
| 4093 | 5.84 ms |
| 8192 | 11.5 ms |
| 16384 | 22.9 ms |
| 32768 | 46.0 ms |

## Workloads

`m` is a training micro-batch of either model on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192); the head treats every token alone. The 68 cases:

- Six performance cases, 128, 1024, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 62 correctness-only cases: every residue of `m` modulo 32; every residue modulo 4 in each power-of-two bucket from
  128 tokens up; in every such bucket, `m` 33 to 63 past a multiple of 128 (and of 256 from 256 tokens up), so that
  the last 128-token tile holds 33 to 63 tokens, and in the three buckets below 1024 tokens also 17 to 32 past a
  multiple of 128 (and of 256 from 256 tokens up); 1, 2 and 3 tokens past a multiple of 4096 (4097-4099 and
  61441-61443); odd multiples of 32 to 2048 in [4096, 8192) and in [32768, 65536], for `grad_b`'s sum over tokens,
  and of 4096 (12288); sizes one short of 256 and of 65536, whose last tiles hold tile - 1 rows for every
  power-of-two tile; a size 16388 past 32768; and 16743 and 16744 tokens, on either side of the token count at which
  `grad_out` passes 2^31 elements. Every case from 16744 tokens up has rows past that point.

The largest checked case is 65536 tokens (8 x 8192) and runs first; the largest timed case is 32768 (4 x 8192).

## Inputs

`inputs.py` draws every input:

- `a` stands for the final RMS norm's output: a residual stream drawn normal, each of the 4096 channels scaled by
  `exp(0.5 z)` (z standard normal) and 4 random outlier channels at 16 times the median scale, each token normalized
  to unit mean square as the norm does, rounded to bfloat16 (largest magnitude 30 to 46.5 per scored draw). The norm
  weight keeps its initial value, one, and `b` is normal with standard deviation 0.02, the config's
  `initializer_range`: the checkpoints' licenses (the Llama 3.1 and 3.2 community licenses) are not Apache-2.0 or
  MIT, so no trained statistics are used.
- `grad_out` is the gradient of Transformers' causal-LM loss (cross-entropy of the logits upcast to float32) with
  respect to the logits `a @ b^T` of these inputs: `(softmax - onehot(label))` times the loss scale, in float32,
  rounded to bfloat16. Each position's label is drawn from a Zipf law (probability proportional to 1 / rank) over a
  random ranking of the vocabulary (95 to 19441 distinct labels per scored draw, the most frequent one on up to 12.7%
  of the positions), and its probability set to `p = sigmoid(z)`, z normal with mean -1 and standard deviation 2; the
  other entries keep the softmax's shape and sum to 1 - p. A row's label entry is therefore `(p - 1)` times the
  scale, and its other entries reach down to 4.8e-10 of the row's largest.
- The first position and the last three take labels that no other position of the case has, and `p` at most 1/2,
  so each of them sets most of its own row of `grad_b`.
- The loss scale is 2^-12 (a token mean over 4096 tokens) or 1 (a token sum), by a fair coin drawn after the values
  above: the token sum on 63 of the 136 scored draws, 13 of the 30 from 32768 tokens up.
- max(1, m // 1024) positions, drawn last at random among all but the first and the last three, end a packed
  document; a document's last position has no label, so its row of `grad_out` is zero.

## Comparison

Both outputs use the default `baseline_relative` bound (`k = 2`, no violations).
