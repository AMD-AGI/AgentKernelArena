# Backward of the bfloat16 NT GEMM: the Phi-4 language-model head (n 100352, k 5120)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `phi_4`: `microsoft/phi-4` at revision
  `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, whose `config.json` gives `hidden_size` 5120, `vocab_size` 100352,
  `torch_dtype` bfloat16 and `tie_word_embeddings` false, so `lm_head.weight` is a parameter of its own and its
  gradient is the head's alone.
- Block `lm_head (torch.nn.Linear)`: `nn.Linear(config.hidden_size, config.vocab_size, bias=False)` built in
  `Phi3ForCausalLM.__init__` (`src/transformers/models/phi3/modeling_phi3.py` line 426 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied at lines 474-475 of `Phi3ForCausalLM.forward` (lines
  434-487), with `logits_to_keep` 0 in training; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 2.6% of Phi-4's training floor,
  67% of it in the backward.

## Interface

```text
forward:  out = a @ b^T
inputs:   a [m, 5120] hidden states, b [100352, 5120] = lm_head.weight, grad_out [m, 100352]
outputs:  grad_a = grad_out @ b        [m, 5120]
          grad_b = grad_out^T @ a      [100352, 5120]
```

All tensors are bfloat16; there is no bias and no mutable state. The inputs are the forward operator
`gemm_a16w16`'s, in its layouts, followed by the gradient of its one output; nothing the forward saved is needed.
`m`, the tokens of a training micro-batch (batch x sequence length, flattened), is the only varying axis: the row
axis of `grad_a` and the reduction axis of `grad_b`.

## Reference

`reference.py` computes both products in float64 from the bfloat16 inputs, 2048 tokens of `grad_out` at a time (each
chunk's share of `grad_b` added in float64), and returns them unrounded. Checked once against `torch.autograd.grad`
through `Phi3ForCausalLM.forward` of the pinned file in float64 (one decoder layer, replaced by a stub returning the
task's hidden states as a leaf; `lm_head` given the task's weight; `logits_to_keep` 0) with the task's `grad_out`:
bitwise equal on both scored draws of 128 tokens, and within 1.2e-15 of each
gradient's largest element on both of 4093 and 8211 tokens.

## Baseline

`baseline/kernel.py` is the head's backward as autograd computes it for `F.linear(input, weight)`: `grad_input =
grad_output @ weight` and `grad_weight = grad_output^T @ input`, written as `torch.mm(grad_out, b, out=grad_a)` and
`torch.mm(grad_out.T, a, out=grad_b)`. It is eager PyTorch: two hipBLASLt bfloat16 GEMMs with float32 accumulation,
each element rounded once, recomputing nothing of the forward. It is bitwise equal to `torch.autograd.grad` through
the bfloat16 module and bitwise reproducible (four runs of every scored draw). No production kernel computes this
backward, so **the score is the speedup over this PyTorch port**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.543 ms |
| 768 | 1.35 ms |
| 1536 | 2.41 ms |
| 3072 | 4.48 ms |
| 4093 | 6.14 ms |
| 6144 | 8.75 ms |
| 16384 | 23.7 ms |
| 32768 | 48.0 ms |

## Workloads

`m` runs from 128 tokens (batch 1 x sequence 128) to 32768 (for example 4 x 8192). The 65 cases:

- Eight performance cases, also checked: 128, 768, 1536, 3072, 4093 (the inventory point, batch 1 x 4093), 6144,
  16384 and 32768 tokens.
- 57 correctness-only cases. With the performance cases they hold every residue of `m` modulo 32 and every residue
  modulo 4 in each power-of-two bucket from 128 (the last one `[16384, 32768]`), and in each bucket a last 128-token
  tile of 65 to 96 tokens and one of 97 to 127 tokens; token counts 1, 2 and 3 past a multiple of 64 and 128 (129-131)
  and of every power of two from 64 to 4096, short (4097-4099) and large (28673-28675); an odd multiple of each power
  of two from 64 to 2048, short (192 to 6144) and large (21504 to 23872); 21399 and 21400 tokens, the most whose
  `grad_out` stays under 2^31 elements and one more, with every case from 21400 up past that point; and 8191, 16383
  and 32767, one short of 8192, 16384 and the axis maximum, with partial last tiles of tile - 1 tokens for every
  power-of-two tile up to 4096, 8192 and 16384 in turn.
- The vocabulary, 100352 = 49 x 2048, is `grad_a`'s reduction length and `grad_b`'s row count.

The largest timed and the largest checked case is 32768 tokens; it runs first, and every case from 8192 tokens up
follows a small one.

## Inputs

All drawn by `inputs.py`; the figures are measured on the scored draws (both seeds of every case).

- `a` is the final RMS norm's output, synthetic: a residual stream drawn normal, each channel scaled by `exp(0.5 z)`
  (z standard normal) and 4 random outlier channels set to 16 times the median scale; each token is normalized to
  unit mean square, as the norm does, and multiplied by 1.96, the median of the trained `model.norm.weight`. Its root
  mean square is 1.96 and its largest magnitude 61 to 93.5 per draw.
- `b` follows per-tensor summary statistics of Phi-4's trained `lm_head.weight` (the checkpoint is MIT; rows of the
  bfloat16 tensor in `model-00006-of-00006.safetensors` at the pinned revision read by HTTP range requests; the task
  holds no weight values): a shared mean row (normal, each channel scaled by `exp(0.12 z)`, root mean square 0.0039)
  plus a row of its own, normal with each column scaled by `exp(0.033 z)` and each row by `0.0178 exp(0.109 z)`; 250
  rows (one in 400), at random, are untrained, with an own part of root mean square 0.005.
- `grad_out` is the gradient that Transformers' causal-LM loss (`ForCausalLMLoss`: the bfloat16 logits upcast to
  float32, then cross-entropy) gives these logits: `(softmax - onehot(label)) x scale` in float32, rounded to
  bfloat16 as the upcast's backward does. The generator computes it from the bfloat16 logits `a @ b^T` of the drawn
  operands, with each label's logit raised as a trained model's favors the next token: the label takes probability
  `p = sigmoid(z)`, z normal with mean -1 and standard deviation 2, and the other tokens keep the softmax of the
  logits, scaled to sum to `1 - p`. Labels follow a Zipf law (probability proportional to 1 / rank) over a random
  ranking of the vocabulary; the most frequent label takes 5.2% to 10.7% of a draw's positions.
-  `m // 8` positions (at least one) are confident predictions, whose `1 - p`, and so their whole row, is 2^20 times
  smaller. The loss scale is 2^-12 (a token mean over 4096 tokens) or, on a fair coin drawn after the gradient, 1 (a
  token-sum loss's magnitude): 70 of the 130 scored draws take 1, and the cases from 16384 tokens up, taken together,
  see both. With the scale 2^-12 all but 1e-5 of the entries lie below float16's smallest normal number. Last,
  `max(1, m // 1024)` positions end a document: their label is `ignore_index`, so their rows are zero (a document end
  can fall on a confident position). Confident positions and document ends are drawn among all positions but the first
  and the last four, which always carry an ordinary gradient.

## Comparison

Both outputs use the default bound, `baseline_relative` with `k = 2` and no violation fraction: every element within
twice the baseline's own error, or its row's error RMS (the error RMS pooled over the whole output for rows with fewer
than 8 elements nonzero in the reference or the baseline, such as the zero rows of `grad_a`), plus one output
rounding, and the mean error unbiased relative to the baseline's. The baseline rounds each element once after a
float32 sum, so a correct implementation that sums in float32 or better, in any order or split, differs from it only
by rounding flips. Correct implementations that sum in other orders and splits (other GEMM kernels and layouts, a
Triton GEMM, float32 GEMMs of the upcast operands, float32 partial sums over vocabulary and token chunks) kept every
element within the bound computed with `k` = 0.27 in place of 2 (within 0.40 of the bound at `k` = 2), on the scored
draws and 939 fresh ones. On the same draws their bias z-score stayed under the test's threshold or, where it did not,
their mean error stayed within 0.39 of the fallback allowance (`k` times the baseline's mean error plus 5 times the
candidate's error RMS over the square root of the element count). So one wrong nonzero row of `grad_a` (zeroed or
scaled by 0.8) fails at every size, and so does `grad_b` without the first token's or the last 1, 2 or 3 tokens'
contributions (measured on every scored draw), which are ordinary rows of `grad_out` in every draw.
