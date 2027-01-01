# Backward of the bfloat16 GEMM (NT), N=151936, K=2048: the Qwen3-30B-A3B language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_next_80b_a3b` (`Qwen/Qwen3-Next-80B-A3B-Instruct` at
  revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`); both `config.json` give `hidden_size` 2048, `vocab_size`
  151936 and `tie_word_embeddings` false, so `lm_head.weight` is a parameter of its own and its gradient is the
  head's alone (not summed with the token embeddings').
- Block `lm_head (torch.nn.Linear)`: `nn.Linear(hidden_size, vocab_size, bias=False)`, built at line 587 of
  `src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` (huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied at lines 646-647 of `Qwen3MoeForCausalLM.forward`, the
  loss following at lines 649-651; `Qwen3NextForCausalLM` builds it the same way (`modeling_qwen3_next.py` line
  1136, applied at lines 1195-1196). This task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 2.97% of Qwen3-30B-A3B's
  training floor and 0.96% of Qwen3-Next-80B-A3B's, two thirds of it in this backward.

## Interface

```text
forward:  out = a @ b.T
inputs:   a [m, 2048], b [151936, 2048] (row-major), grad_out [m, 151936]
outputs:  grad_a = grad_out @ b        [m, 2048]
          grad_b = grad_out^T @ a      [151936, 2048]
```

All tensors are bfloat16. The inputs are those of the forward operator `gemm_a16w16` in its layouts (`a` the final
norm's hidden states of `m` tokens, `b` is `lm_head.weight`), followed by the gradient of its one output. Nothing
the forward saved is given or needed: neither gradient reads the logits. There is no mutable state; `m` is the
only varying axis.

## Reference

`reference.py` computes both products in float64 from the bfloat16 inputs, 2048 tokens at a time (`grad_b` summed
over the chunks in float64), and returns them unrounded. Checked once against `torch.autograd.grad` through
`Qwen3MoeForCausalLM.forward` and `Qwen3NextForCausalLM.forward` of the pinned files in float64 (each built from
its model's config, the decoder replaced by a stub returning this task's hidden states, `lm_head` given this
task's weight, `logits_to_keep` 0), given this task's `grad_out`: bitwise equal on generated inputs of 128 and 131
tokens.

## Baseline

`baseline/kernel.py` is the module's backward as autograd computes it: `nn.Linear` without a bias is
`F.linear(input, weight)`, the product `input @ weight.T`, whose backward is `grad_input = grad_output @ weight`
and `grad_weight = grad_output^T @ input`. `run()` writes these two products straight into the outputs with
`torch.mm`: two hipBLASLt bfloat16 GEMMs with float32 accumulation, each element rounded once. No production
kernel computes this backward as one operator, so the module's call is the baseline and **the score is the speedup
over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.329 ms |
| 512 | 0.603 ms |
| 1024 | 1.05 ms |
| 2048 | 1.95 ms |
| 4093 | 3.75 ms |
| 8192 | 7.19 ms |
| 16384 | 14.6 ms |
| 32768 | 29.7 ms |
| 49152 | 45.1 ms |

## Workloads

`m` is a training micro-batch on one device, batch x sequence length flattened (batch 1-64, sequence 128-8192):
the head treats every token alone, and `grad_b` sums over all of them. The axis runs from 128 to 49152 tokens
(6 x 8192). The 66 cases:

- Nine performance cases, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384, 32768
  and 49152, which are also checked.
- 57 correctness-only cases: every residue of `m` modulo 32; every residue modulo 4 in each power-of-two bucket
  from 128 to the axis maximum; counts 1, 2 and 3 past multiples of 64 to 4096, short (129-131, 513-515,
  2049-2051, 4097-4099) and large (45057-45059); odd multiples of every power of two from 16 to 32768, and of
  each from 32 to 2048 both within [4096, 8192) and within [24576, 49152], where `grad_b`'s sum over tokens is
  longest; an odd size in every bucket; 49151, one short of the maximum, a partial last tile of every
  power-of-two height from 16 to 256; and 14134 and 14135, the largest token count whose `[m, 151936]`
  `grad_out` stays under 2^31 elements and one more.

The largest timed and checked case is 49152 tokens; it runs first.

## Inputs

All drawn by `inputs.py`.

- `a` is the final RMS norm's output, synthetic: a residual stream drawn normal, each channel scaled by `exp(0.5 z)`
  (z standard normal) and 4 random outlier channels at 16 times the median scale, each token normalized to unit
  mean square, as the norm does, and multiplied by 2.84, the median of Qwen3-30B-A3B's trained final norm weight.
  On the scored draws each token's root mean square, after the bfloat16 rounding, lies between 2.834 and 2.846,
  and the largest |a| of a draw between 73.5 and 106.
- `b` follows summary statistics of Qwen3-30B-A3B's trained `lm_head.weight` (the checkpoint is Apache-2.0: 2560
  rows in 160 random blocks of 16 and the last 336 rows of the bfloat16 tensor in
  `model-00016-of-00016.safetensors` at the pinned revision, read by HTTP range requests; the task holds no weight
  values): a shared mean row (normal times `exp(0.4 z)` per channel, root mean square 0.0069) plus an own part,
  normal, each column scaled by `exp(0.06 z)` and each row by `0.0259 exp(0.124 z)`; one row in 51, at random, is
  untrained, with an own part of root mean square 0.0065.
- `grad_out` is the gradient of Transformers' causal-LM loss (`ForCausalLMLoss`: the bfloat16 logits upcast to
  float32, then cross-entropy) with respect to the logits `a @ b.T` of these very inputs: softmax minus the one-hot
  label, times the loss scale, computed in float32 and rounded to bfloat16. Each position's label is drawn from a
  Zipf law (probability proportional to 1 / rank over a random ranking of the vocabulary); its probability is
  `sigmoid(z)`, z normal with mean -1 and standard deviation 2, as a trained model's logits favour the next token,
  and the other probabilities keep the softmax of the logits, scaled to sum to the rest. The logits, in float64
  from the bfloat16 inputs, have a root mean square of 3.40 to 3.69 per draw and a largest magnitude of 21.5 to
  31.0.
- The loss scale is 2^-12 (a mean over 4096 tokens) or 1 (a token-sum loss) by a fair coin drawn after the labels:
  1 on 62 of the 132 scored draws, 13 of the 36 from 24576 tokens up.
- The micro-batch packs documents: `max(1, m // 1024)` positions, drawn last and never the last position, end a
  document. Such a token has no label (`ignore_index`), so its `grad_out` row is zero, and so is its `grad_a` row.

## Comparison

`grad_a` uses `k = 3` and `max_violation_fraction = 1e-7` instead of the default (`k` 2, no violations); `grad_b`
keeps the default. The bounds follow one rule: correct implementations that round each gradient once but
accumulate in other orders or precisions (float32 GEMMs, the vocabulary or token sums split into float32
partials, hipBLASLt and Triton GEMMs) ran on both draws of every case and on 160 named fresh draws, and `k` is the
smallest integer at which, with their errors doubled, a fraction of at most 2e-5 keeps them within the bound and
their mean error within half the bias test's fallback allowance. `grad_b` meets that at the default. `grad_a`'s
elements each sum 151936 products, and the baseline's own error leans: its bias z-score (mean error over error
RMS) passes the test's threshold, 5 over the square root of the element count, on 34 of the 56 scored draws from 8192
tokens up, by up to 1.94 times at 49152. A correct implementation's lean is then held to the fallback allowance,
`k` times the baseline's mean error plus 5 times its own error RMS over the square root of the element count. At
`k = 2` a float32 GEMM rounded once reached 0.51 of it; at `k = 3` the largest share is 0.38. The fraction admits
floor(1e-7 x m x 2048) elements of `grad_a`, none below 4883 tokens and 10 at 49152, each within 16 times the
bound; with doubled errors a float32 GEMM needed 3 at 24593 tokens.

`grad_a`'s rows for tokens without a label are zero in the reference and in the baseline. The evaluator holds
each element of such a row to `k` times the baseline's error RMS pooled over the output's other rows (its rule for
rows with fewer than 8 sampled elements), or 16 times that for the few elements the fraction admits. A `grad_a`
row left zero or scaled by 0.8, and one token's term left out of `grad_b`'s sum (the first token's, the middle
one's, or the last one to three tokens'), fail on every scored draw.
