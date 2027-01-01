# Backward of Gemma 3n E4B's language-model head in training (bf16 GEMM, N = 262400, K = 2048)

Given the loss gradient `grad_out [m, 262400]` of the head's logits `out = a @ b.T`, compute
`grad_a = grad_out @ b [m, 2048]` and `grad_b = grad_out^T @ a [262400, 2048]`, bfloat16, accumulated in float32 or
better and rounded once; tiling, splits and accumulation order are free within the precision under Comparison.

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, `config.json` `text_config`: `hidden_size` 2048, `vocab_size` 262400,
  `final_logit_softcapping` 30, bfloat16). Phase `train`, direction backward.
- Block: `lm_head (torch.nn.Linear)` of `Gemma3nForCausalLM`, `nn.Linear(hidden_size, vocab_size, bias=False)`
  (`src/transformers/models/gemma3n/modeling_gemma3n.py` line 1799, huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), applied in `forward` (lines 1807-1865) at line 1849; this task is its
  backward. The head is tied to the token embeddings (`_tied_weights_keys`, line 1789), so `grad_b` is the head's
  share of their gradient. The softcapping after the head (lines 1850-1853) is outside it: `grad_out` comes after
  its backward.
- Census v2 training inventory (MI355X, batch 1 x 4093 tokens): `lm_head` holds 3.6% of Gemma 3n E4B's training
  floor, two thirds of it in this backward.
- Operator `gemm_a16w16_backward`, named after its forward `gemm_a16w16` and keeping its inputs and layouts.

## Interface

- Inputs: `a [m, 2048]` (the hidden states), `b [262400, 2048]` (the weight, row-major as Transformers stores
  `lm_head.weight`) and `grad_out [m, 262400]`, all bfloat16; neither output needs the forward's logits.
- Outputs: `grad_a [m, 2048]` and `grad_b [262400, 2048]`, bfloat16. No state.
- `m`, the micro-batch's token count, is the only varying axis (128 to 32768).

## Reference

`reference.py` computes both products in float64 from the bfloat16 inputs, 2048 tokens at a time (`grad_b` summed over
the chunks in float64), and returns them unrounded. Check: `torch.autograd.grad` through `Gemma3nForCausalLM.forward` of
the pinned file in float64 (its decoder replaced by a stub returning `a`, its `lm_head` given `b`), with `grad_out`
applied to the head's output before the softcapping, agreed with `reference.py` to within 4.1e-16 of each gradient's
largest value on both draws of 128, 4093, 8185 and 16369 tokens (bitwise at 128).

## Baseline

`baseline/kernel.py` is the module's own backward: autograd's backward of `F.linear(a, b)`, `grad_a = grad_out @ b`
and `grad_b = grad_out^T @ a`, as two `torch.mm` calls into the outputs, hipBLASLt bfloat16 GEMMs with float32
accumulation and one rounding per element; it recomputes nothing. It is bitwise equal to `torch.autograd.grad`
through the bfloat16 `F.linear` on every scored draw and bitwise reproducible. No production kernel computes this
backward at this granularity, so **the score is the speedup over this PyTorch baseline**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.538 ms |
| 512 | 1.01 ms |
| 1024 | 1.74 ms |
| 2048 | 3.23 ms |
| 4093 | 6.24 ms |
| 8192 | 11.9 ms |
| 16384 | 24.9 ms |

A case's work is two products of `2 x m x 262400 x 2048` FLOPs (8.80e12 at 4093 tokens); its traffic is dominated
by the `m x 262400 x 2` bytes of `grad_out` and the 1.07 GB weight and weight gradient.

## Workloads

`m` is a training micro-batch on one device, batch x sequence length flattened. The 65 cases:

- Seven performance cases, also checked: 128, 512, 1024, 2048, 4093 (the inventory point), 8192 and 16384 tokens.
- 58 correctness-only cases from 129 to 32768 tokens (4 x 8192): every residue of `m` modulo 32; every residue
  modulo 4 in each power-of-two bucket from 128 up (the last, 16384 to 32768, included); counts 1 to 3 past
  multiples of 64 to 4096 (129-131, 1025, 4097-4099, 28673-28675); odd multiples of every power of two from 16 to
  32768, among them each of 32 to 2048 both in [4096, 8192) and in [16384, 32768] for `grad_b`'s sum over tokens;
  partial last tiles of 255 rows for 256-row tiles (255 and 32767); and both sides of the token counts where
  `grad_out` passes 2^31 and 2^32 elements (8184/8185, 16368/16369).
- The largest timed case is 16384 tokens, the largest checked one 32768; it runs first.

## Inputs

All drawn by `inputs.py`; no trained statistics are used (the checkpoint's license is neither Apache-2.0 nor MIT).

- `a` is the final RMS norm's output: per-channel scales `exp(0.5 z)` and 4 outlier channels at 16 times the
  median scale, each token normalized to unit mean square; `b` is normal with standard deviation 0.02, the config's
  `initializer_range`, every row drawn.
- `grad_out` is what Transformers' causal-LM loss sends back through the softcapping for these logits: the cross-entropy
  gradient `(softmax - onehot(label)) x scale` of the capped bfloat16 logits, rounded to bfloat16 and passed back
  through the cap's three bfloat16 operations by autograd. Labels follow a Zipf law over a random ranking of the
  vocabulary; each label's probability is `p = sigmoid(z)`, `z` normal with mean -1 and standard deviation 2, the other
  probabilities keeping the softmax of the capped logits scaled to sum to `1 - p`. `m // 8` positions are confident
  predictions whose `1 - p` is 2^20 times smaller, and `max(1, m // 1024)` positions end a document and have no label,
  so their rows are zero (a confident position that ends a document is zero too, so up to `m // 8` rows are confident);
  both are drawn among the positions other than the first and last four, which always carry an ordinary gradient. The
  last position's label lies in the vocabulary's last 256 rows. The scale is 2^-12 (a token mean over 4096 tokens) or,
  on a fair coin drawn after every other input, 1 (a token sum): 64 of the 130 scored draws take the token sum, 12 of
  the 30 from 16384 tokens up.
- On the scored draws `a`'s largest magnitude is 24.75 to 36 per draw and the bfloat16 logits have a root mean
  square of 0.9046 to 0.9056 and a largest magnitude of 4.78125 to 6.40625; every nonzero row of `grad_out` holds
  exactly one negative entry, the label's; per draw, the smallest nonzero entry of any row is 2^-25.4 to 2^-27.8 of
  that row's largest, and at least 99.99% of the nonzero entries lie below float16's smallest normal number, 2^-14.
  The most frequent label takes 4.1% to 11.1% of a draw's positions.

## Comparison

`grad_a` uses the operator default, `baseline_relative` with `k = 2` and no violation admitted; `grad_b` uses
`baseline_relative` with `k = 1` and `max_violation_fraction: 1.0e-7`, which admits 53 of its 537395200 elements (about
a fortieth of one 2048-element row) in every case. An element passes within `2^-8 |y| + k max(|e_b|, r)`: one bfloat16
rounding of the reference `y` plus `k` times the larger of the baseline's own error at that element and the root mean
square `r` of the baseline's error over the element's row; a row with fewer than 8 elements where the reference or the
baseline is nonzero (a document end's zero row of `grad_a`) takes the whole output's error RMS. An output fails when
more elements than admitted pass the bound, or one passes 16 times it. The mean error passes the bias test when its
z-score is at most `5 / sqrt(n)`, or else when it is at most `k` times the baseline's mean error plus 5 times the error
RMS over `sqrt(n)`.

The baseline accumulates in float32 and rounds each element once, so an implementation that accumulates in float32 in
another order differs from it only where a sum lands on the other side of a rounding boundary. The rule: the smallest
integer `k` at which a violation fraction of at most about 2e-5 keeps every correct implementation within the bound on
every draw with its errors doubled, and its bias test within half the fallback allowance. Measured on the 130 scored
draws and 226 named fresh draws of 128 to 32768 tokens, with float32 accumulation in other orders, splits of either
reduction into float32 partials, `grad_b` summed over 1024-token chunks in float32 and other GEMM kernels (hipBLASLt
with the operands swapped, Triton GEMMs): every element stays within 0.35 of the bound on `grad_a` and 0.51 on `grad_b`;
with errors doubled at most 15 elements of `grad_b` pass the bound and none of `grad_a`. `grad_a` takes `k = 2` for the
bias test: the baseline's own error leans (it trips the threshold on 40 of the 130 scored draws), and correct
implementations use at most 0.45 of the fallback allowance at `k = 2` (0.69 at `k = 1`). One wrong row of `grad_a`
(zeroed, or scaled by 0.8), and `grad_b` without the terms of the first token or of the last 1, 2 or 3 tokens, fail on
every scored draw.
