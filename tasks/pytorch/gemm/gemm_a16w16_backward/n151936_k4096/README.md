# Backward of a bfloat16 GEMM (NT), N=151936, K=4096: Qwen3-VL-8B's language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_vl_8b`: `Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, whose `config.json` (`text_config`) gives `hidden_size` 4096 and
  `vocab_size` 151936. `tie_word_embeddings` is false, so `lm_head.weight` is a parameter of its own, not the token
  embedding table.
- Block `lm_head` (`torch.nn.Linear`) of `Qwen3VLForConditionalGeneration` in
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`: built at line 1253 of `__init__` (lines 1250-1255) as
  `nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)` and applied at lines
  1358-1359 of `forward` (lines 1286-1372) to every position (`logits_to_keep` 0 in training). The module applies
  no logit softcapping; the loss is computed outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the head holds 4.92% of Qwen3-VL-8B's
  training floor, 67% of it in this backward.

## Interface

```text
forward:   out    = a @ b^T            a [m, 4096], b [151936, 4096] = lm_head.weight, out [m, 151936]
backward:  grad_a = grad_out @ b       [m, 4096]
           grad_b = grad_out^T @ a     [151936, 4096]
```

The inputs are those of the forward operator `gemm_a16w16`, `a` (the final norm's hidden states) and `b`, with its
names and layout, followed by `grad_out`, the loss's gradient of the logits. The outputs are the gradients of `a`
and `b`. All tensors are bfloat16; there is no mutable state. The backward needs no product of the forward.
`m`, the only varying axis, is the micro-batch's tokens, batch x sequence length flattened.

## Reference

`reference.py` computes both products in float64 from the bfloat16 inputs, 2048 tokens of `grad_out` at a time,
`grad_b` summed over the chunks in float64, and returns them unrounded. Checked against `torch.autograd.grad`
through the pinned `Qwen3VLForConditionalGeneration.forward`, built from the Qwen3-VL-8B config with its decoder
replaced by a stub that returns the task's hidden states as batch x sequence, in float64: equal to within
1.8e-16 of each output's largest magnitude on both scored draws of 128 (1 x 128), 4093 (1 x 4093) and 24576
(3 x 8192) tokens.

## Baseline

`baseline/kernel.py` is the head's backward as autograd computes it for the pinned module (source and changes in
`task.yaml`): `nn.Linear` without a bias is `F.linear(input, weight)`, whose backward is
`grad_input = grad_output @ weight` and `grad_weight = grad_output^T @ input`, written into the outputs with
`torch.mm(grad_out, b, out=grad_a)` and `torch.mm(grad_out.T, a, out=grad_b)`: two hipBLASLt bfloat16 GEMMs with
float32 accumulation, each element rounded once. Both outputs are bitwise equal to `torch.autograd.grad` through
the bfloat16 module (the same check in bfloat16) on those draws.

**The score is the speedup over this PyTorch baseline.** No production kernel for this backward is vendored: the
module's own computation is the task's baseline.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 24576 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.614 ms | 1.17 ms | 3.70 ms | 7.11 ms | 14.1 ms | 28.5 ms | 43.6 ms |

## Workloads

`m` is a training micro-batch of Qwen3-VL-8B on one device (batch 1-64, sequence 128-8192), from 128 tokens, the
shortest training sequence, to 49152 (6 x 8192). Of the 57 cases, seven are performance cases, 128, 512, 2048, 4093
(the inventory point, batch 1 x 4093), 8192, 16384 and 24576 tokens, which are also checked; the other 50 are
correctness-only. The largest timed case is 24576 tokens; the largest checked case, the axis maximum 49152, runs
first. Together the cases hold:

- every residue of `m` modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 (the last is
  [32768, 49152]);
- in each bucket, a count more than 32 past a multiple of 128 (192, 292, 577, 1090, 4093, 8191, 14134, 28268,
  49151);
- counts 1 and 2 past a multiple of 64 below 1100 tokens (577, 1090) and 1, 2 and 3 past a multiple of 4096 below
  24576 (4097-4099) and above (32769, 40962, 45059), and one short of a multiple of 256 (255, 8191, 49151);
- odd multiples of each power of two from 32 to 2048 below 24576 (4128, 192, 128, 768, 512, 3072, 2048) and above
  (49120, 49088, 49024, 48896, 48640, 48128, 47104), and of 4096, 8192 and 16384 (28672, 24576, 49152);
- both sides of the points where `grad_out` passes 2^31 elements (14134 and 14135 tokens) and 2^32 elements (28268
  and 28269); 24 cases lie past the first point and 17 past the second.

`grad_b` sums over the token axis, and `grad_a` over the vocabulary, 151936 = 593.5 x 256, a multiple of 128 but
not of 256.

## Inputs

`inputs.py` draws, in this order:

- `a`, the final RMS norm's output: normal, each of the 4096 channels scaled by `exp(0.5 z)` (z standard normal),
  except 4 random outlier channels set to 16 times the median scale; scales normalized to a unit mean square;
  rounded to bfloat16.
- `b` from summary statistics of the trained `lm_head.weight` (the checkpoint is Apache-2.0; 2560 rows of
  `model-00004-of-00004.safetensors` at the pinned revision; the task holds no weight values): a shared mean row
  (normal times `exp(0.5 z)` per channel, root mean square 0.0060) plus a row of its own (normal, columns scaled by
  `exp(0.05 z)`, rows by `0.0249 exp(0.136 z)`, except one row in 30 whose own part has root mean square 0.0045, as
  the checkpoint's rarely trained tokens nearly equal the mean row); rounded to bfloat16.
- `grad_out`, the gradient of Transformers' causal-LM loss (`ForCausalLMLoss`: the bfloat16 logits upcast to float32,
  then cross-entropy) with respect to the logits `a @ b^T` of these inputs: (softmax - onehot(label)) times the loss
  scale, computed in float32 and rounded to bfloat16 as the upcast's backward does. Each position's label is drawn
  from a Zipf law (probability proportional to 1 / rank over a random ranking of the vocabulary), so frequent tokens
  are the label of many positions: the most frequent label is that of 4.8% to 10.5% of a draw's positions on the
  scored draws (7.3% to 8.4% from 4096 tokens up). The label's probability is `p = sigmoid(z)`, z normal with
  mean -1 and standard deviation 2, so its entry `(p - 1) x scale` is not the loss scale itself; the other probabilities
  keep the softmax of the bfloat16 logits, scaled to sum to `1 - p`.
- The loss scale is 2^-12 (a mean over 4096 tokens) or, on a fair coin drawn after the labels, 1 (a token-sum loss):
  54 of the 114 scored draws take the token-sum scale, 19 of the 40 draws from 24576 tokens up.
- Last, `max(1, m // 1024)` positions, at random but never the last, end a packed document: a document's last token
  has no label (`ignore_index`), so its row of `grad_out` is zero, while the batch's last position keeps a label.

## Comparison

`grad_a` uses the default bound. `grad_b` uses `baseline_relative` with `k = 1` instead of the default `k = 2`, with
no violations admitted: each element passes within one times the larger of the baseline's error at that element and
the root mean square of the baseline's error over its row, plus one bfloat16 rounding of the reference value
(2^-8 of its magnitude), and the mean error must pass the bias test. (Rows with fewer than 8 elements that are
nonzero in the reference or the baseline would use the root mean square over the whole output; every row of
`grad_b` has more.)

`k = 1` is the smallest integer at which every correct implementation measured would still pass with its errors
doubled: no element of it needs more than `k / 2`, the need of an element being
`(|error| - 2^-8 |reference|) / max(|baseline error|, row root mean square)`. Implementations that round each element
once after float32 accumulation in other kernels and orders (other GEMM kernels, float32 GEMMs, split-K over the
vocabulary or over the tokens with float32 partials, `grad_b` summed over token chunks of 8192 in order or of 1024 in
reverse order) need at most 0.08 on `grad_b` over the 114 scored draws and 552 fresh draws; their largest error is
at most 0.51 of the bound, and their mean error stays below the bias test's threshold (at most 0.7 of it). The
baseline's SQNR against the reference rounded to bfloat16 is 80.84 to 105.09 dB on `grad_b` and 78.24 to 88.11 dB
on `grad_a` over the scored draws.

`grad_b` sums over the token axis, so a reduction that leaves tokens out changes whole rows of it: at `k = 1`,
dropping the last 1, 2 or 3 tokens, or the contribution of the middle token or of a token whose label is the most
frequent label, puts at least 30319 elements of `grad_b` past the bound on every scored draw.
