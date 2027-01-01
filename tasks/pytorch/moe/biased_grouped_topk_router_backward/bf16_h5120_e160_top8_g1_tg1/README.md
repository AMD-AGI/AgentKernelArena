# MoE router of GLM-4.7, backward (bf16, hidden 5120, 160 experts in one group, top-8)

## Census origin

- Subset `model`, model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`: hidden
  5120, 160 routed experts, top-8, `n_group` 1, `topk_group` 1, `norm_topk_prob`, `routed_scaling_factor` 2.5),
  phase `train`, direction `backward`.
- Block: the router `Glm4MoeTopkRouter` (`model.layers.*.mlp.gate`, the 89 MoE layers of 92), called by
  `Glm4MoeMoE`. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it holds 1.99% of the model's
  training floor, 66% of that in its backward; the whole MoE block holds 60.7%.
- The top-8 choice can flip under rounding, so the router is its own task (forward operator
  `biased_grouped_topk_router`).

## Interface

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 5120]` and `weight [160, 5120]` (`mlp.gate.weight`),
  bfloat16; `e_score_correction_bias [160]` and `grad_topk_weights [T, 8]`, float32. `grad_topk_weights` is the
  gradient of the forward's `topk_weights`, whose rows list a token's 8 experts in ascending expert id.
- Outputs: `grad_hidden_states [T, 5120]` and `grad_weight [160, 5120]`, bfloat16. With `s` a token's 8 chosen
  sigmoid scores, `D = sum(s) + 1e-20` and `g` its row of `grad_topk_weights`:
  `grad_s = 2.5 / D * (g - sum(g * s) / D)` and `grad_logits = grad_s * s * (1 - s)` at its 8 chosen experts, 0 at
  the other 152; `grad_hidden_states = grad_logits @ weight`, `grad_weight = grad_logits^T @ hidden_states`.
- Nothing the forward saved is given: an implementation recomputes the logits in float32 (any accumulation order)
  and the choice of experts on `s + e_score_correction_bias`. The choice gets no gradient, and neither does the
  correction bias: it is a buffer (`nn.Buffer`, line 280) and enters only the choice.

## Reference

`reference.py` takes `torch.autograd.grad` through `Glm4MoeTopkRouter.forward`
(`src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines 282-307 of the class at 269-307,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, its float32 casts promoted, the
choice under `no_grad` and each row's ids sorted ascending. Check: Transformers' own module in float64 (casts
promoted), sorted by id and differentiated with `.backward()`, agreed with it within 7.5e-16 of the largest
`grad_hidden_states` element and 4.5e-16 of the largest `grad_weight` element on both scored draws of seven cases
(128 to 4093 tokens, every stress kind among them).

## Baseline

`baseline/kernel.py` is `Glm4MoeTopkRouter.forward` as Transformers runs it, with the weight and the bias passed in,
and `torch.autograd.grad` through it after each row's (id, weight) pairs are sorted by id. It recomputes what the
backward needs (float32 copies of both operands, the float32 gate product over all 160 experts, the sigmoid, the
choice, the renormalization), then runs the module's backward in float32: a dense `grad_logits` over all 160 experts
and two float32 GEMMs, each output rounded once to bfloat16. It captures as a CUDA graph unchanged. No production
kernel computes this backward, so the score is the speedup over this port. Times (amortized cold-cache CUDA
graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 | 7 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.1962 | 0.2095 | 0.2979 | 0.4376 | 0.6519 | 1.1351 | 2.0554 | 3.4466 |

Per token: 10240 bytes of `hidden_states` read and of `grad_hidden_states` written, `2 x 160 x 5120` FLOPs in the
recomputed gate product and `2 x 2 x 8 x 5120` in the two gradient products over the token's 8 experts; the weight
is read and `grad_weight` written once (1.64 MB each).

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened. 74 cases, all checked;
8 timed (above); the axis maximum, 8 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32 up to 8297 tokens; in each power-of-two bucket from 128 up, every residue modulo 4 and a
  last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- 1, 2 and 3 past a multiple of 4096 (so of 512 to 4096) at 4097, 8194 and 16387 and at 61441, 53250 and 45059;
  513, 1025 and 2049;
- odd multiples of each power of two from 32 to 2048 in [4096, 8192) (4128 to 6144) and above 32768 (65504, 65472,
  39296, 49408, 35328, 52224, 43008); 192, 384, 768, 1536 and 3072; 65535;
- each stress kind (`_saturated`, `_collapsed`, `_biaslo`, `_biashi`; Inputs) in every power-of-two bucket, the last
  taken as [32768, 65536] with the axis maximum.

## Inputs

All drawn by `inputs.py`; the hidden states are synthetic. Figures are over both scored draws of every case.

- `hidden_states`, `weight`, `e_score_correction_bias`: drawn as for the forward operator (the post-attention norm's
  output with per-channel scales, 8 outlier channels and a shared mean direction; router rows modelled on the
  trained weights' per-tensor statistics, read from the checkpoint above (MIT; no values kept), logits about -3 on
  average and below 16.8 in magnitude outside the `_saturated` cases; the balancing bias with offset -0.88, 11.64 in
  `_biashi`, and in `_biaslo` shifted so that its 8th-largest value is -8.10, every selection score then negative).
  From 4093 tokens (collapsed cases aside) the busiest expert gets 1.16 to 1.46 times the mean load and the least
  used 0.60 to 0.86 times.
- Near ties: a row is redrawn unless every chosen expert's selection score clears every unchosen one's by the sum of
  their tolerances. A selection score's tolerance is `s (1 - s) 2^-16 sum_c |hidden_states[c] weight[e, c]|` (a
  statistical margin, not a worst-case bound, for its logit's float32 accumulation error in any order or split,
  through the sigmoid's slope) plus 2e-6 and 2^-22 of its magnitude. A free draw would redraw 1.9% to 3.2% of the
  rows (cases of 1020 tokens and more, saturated and collapsed aside).
- `grad_topk_weights`: a token-mean loss's magnitude (root mean square `2^-21 sqrt(5120)`) or, by a fair coin per
  draw, a token-sum loss's, 2^12 times larger (87 of the 148 scored draws; 22 of the 32 draws from 32768 tokens);
  rows scaled by `exp(0.5 z)` with a component shared by a row's 8 values, and one token in 8 a further 2^-20 smaller
  (a confidently predicted token). In token-mean draws 99.96% or more of `grad_logits` lies below float16's normal
  range. The first and the last 4 tokens' rows are scaled so that their `grad_logits` has 4 times the median root
  mean square of the tokens that are neither constructed nor confident. Before that scaling a row is drawn again
  while some chosen expert's `g_i - sum(g * s) / D` (the renormalization's backward) lies within 1e-3 of the row's
  root mean square, where it would amplify a float32 rounding of the scores into a lone token's `grad_weight` row.
  Drawn last, one token in 64 (at least one; none of those 5 and no constructed token below) has a zero row.
- `_saturated`: one token in 16 (at least 2) is moved so that 1 or 2 experts' logits lie between 90 and 120 and 2
  others' between -120 and -90 (before the rounding to bfloat16; `exp` overflows float32 on both sides of the
  sigmoid), its row divided by its hidden state's root mean square. Two tokens' logits all equal -60 and -120,
  which the bias alone routes (the `1e-20` sets their weights; the second's scores are 0 in float32);
  max(1, T // 4096) tokens' logits all equal -88, where the float32 sigmoid is subnormal, their `grad_logits` at
  that median. max(1, T // 4096) tokens are moved until their largest logit is -20 (`grad_logits` at the median)
  and max(5, T // 1024) until the 8 scores the bias chooses sum to 1, 2, 1/2, 4 and 1/4 times `1e-20` in turn (at
  half of it).
- `_collapsed`: 4 experts' rows read the mean direction (logits of about 3 to 4.5 for every token): the busiest
  expert takes 20 times the mean load. Such a case below 256 tokens is drawn again until some expert receives no
  token.
- In every draw the first and the last expert (ids 0 and 159) are each chosen by a token whose row is neither zero
  nor a confident token's.

## Comparison

Both outputs use the default bound, `baseline_relative` with `k = 2` and no admitted violation: each element within
twice the larger of the baseline's error there and the root mean square of the baseline's error over its row, plus
`2^-8` of the reference's magnitude, and the mean error unbiased against the baseline's. A row of `grad_weight` is
one expert's, so each expert's gradient is held to its own error level, whatever its load; a row with fewer than 8
elements nonzero in the reference or the baseline (an expert no token chose; a token left out of the loss) takes the
root mean square over the whole output instead. The correct implementations measured (float32 logits from other
accumulation orders, channel splits or one running sum per logit, the sigmoid through `exp2`, `grad_s` in closed or
autograd form, the sigmoid's derivative as `s sigmoid(-x)`, `grad_hidden_states` gathered over the 8 chosen experts,
`grad_weight` by float32 atomics or token-ordered or chunked partial sums) needed `k` of at most 0.566 on `grad_weight`
and 0.996 on `grad_hidden_states` (on the rows of the -120 tokens, whose float32 gradient underflows to zero as the
baseline's does) over both scored draws of every case and 11415 fresh draws, with bias statistics at most 0.76
of the test's threshold.

Logits rounded to bfloat16 (a gate GEMM with a bfloat16 output) and `grad_logits` rounded to bfloat16 for bfloat16
GEMMs add roundings the module does not make: each fails all 148 scored draws.
