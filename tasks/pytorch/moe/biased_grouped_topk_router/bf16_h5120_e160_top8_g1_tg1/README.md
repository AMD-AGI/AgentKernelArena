# MoE router of GLM-4.7, forward (bf16, hidden 5120, 160 experts in one group, top-8)

## Census origin

- Subset `model`, model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`: hidden
  5120, 160 routed experts, top-8, `n_group` 1, `topk_group` 1, `norm_topk_prob`, `routed_scaling_factor` 2.5),
  phase `train`, direction `forward`.
- Block: the router `Glm4MoeTopkRouter` (`model.layers.*.mlp.gate`, the 89 MoE layers of 92), called by
  `Glm4MoeMoE`. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it holds 1.99% of the model's
  training floor, 66% of that in its backward; the whole MoE block holds 60.7%.
- The top-8 choice can flip under rounding, so the router is its own task; the routed experts take its outputs as
  inputs. The backward is a separate operator.

## Interface

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 5120]` and `weight [160, 5120]` (`mlp.gate.weight`),
  bfloat16; `e_score_correction_bias [160]`, float32 (a buffer, kept in float32 as in the checkpoint).
- Outputs: `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64. Per token: `logits = hidden_states @
  weight^T` (the module casts both operands to float32), `s = sigmoid(logits)`, the 8 experts with the largest
  `s + e_score_correction_bias` (one group: every expert is eligible), and their `s` divided by (the sum of those
  8 + 1e-20), times 2.5. The bias only chooses; the weights come from the unbiased scores.
- Each row lists the token's 8 experts in ascending expert id, with each weight in its expert's position; a
  candidate must return that order (the module's `torch.topk(sorted=False)` leaves it unspecified). How the values
  are computed is free (float32 logits in any accumulation order or split, the sigmoid through `exp` or `exp2`, the
  renormalization before or after the scaling). The `1e-20` and 2.5 are constants of the function.

## Reference

`reference.py` is `Glm4MoeTopkRouter.forward` (`src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines 282-307
of the class at 269-307, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, its
float32 casts promoted, with each row's ids sorted ascending before the weights are gathered. Check: Transformers'
own module in float64 (casts promoted), given the task's inputs, chose the same experts in every row of both scored
draws of seven cases (128 to 4093 tokens, every stress kind among them), with weights within a relative 5.7e-16.

## Baseline

`baseline/kernel.py` is `Glm4MoeTopkRouter.forward` as Transformers runs it, with the weight and the bias passed in
(float32 copies of both operands, a float32 GEMM, the sigmoid, the bias add, the one-group step, `torch.topk`, the
gather, the renormalization and the scaling); `run()` then sorts each row's pairs by id. It captures as a CUDA graph
unchanged. Production routing kernels such as AITER's `biased_grouped_topk` take the logits as given; none computes
the gate product with the biased selection at this granularity, so the score is the speedup over this port. Times
(amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 | 7 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.1099 | 0.1222 | 0.1534 | 0.2056 | 0.2745 | 0.4544 | 0.8174 | 1.3816 |

Each case reads `hidden_states` (10240 bytes per token), the weight (1.64 MB) and the bias, writes 96 bytes per
token, and does `2 x 160 x 5120` FLOPs per token in the gate product.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened: the router acts on
each token alone. 68 cases, all checked; 8 timed (above; 7 x 8192 the largest). The axis maximum, 8 x 8192, is
checked with a collapsed router. Across the cases:

- every residue modulo 32 up to 8297 tokens; in each power-of-two bucket from 128 up, every residue modulo 4 and a
  last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- 1, 2 and 3 past a multiple of 4096 (so of 512 to 4096) at 4097, 8194 and 16387 and at 61441, 53250 and 45059;
  513, 1025 and 2049;
- odd multiples of 64 to 2048, short (192, 384, 768, 1536, 3072, 6144) and above 32768 (65472, 39296, 49408, 35328,
  52224, 43008); 65535, 63 past a multiple of 64;
- each stress kind (`_saturated`, `_collapsed`, `_biaslo`, `_biashi`; Inputs) in every power-of-two bucket, the last
  taken as [32768, 65536] with the axis maximum.

## Inputs

All drawn by `inputs.py`; the hidden states are synthetic. Figures are over both scored draws of every case;
logits are the function's, in float64.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 8 outlier
  channels at 16 times the median scale, unit mean square, plus a component of norm 30 shared by every token (the
  residual stream's mean direction). Elements reach 64.5 in magnitude outside the `_saturated` cases (1456 in them).
- `weight`: each expert's own part (normal, standard deviation 1.5/sqrt(5120), rows scaled by `exp(0.15 z)`) plus
  a common row of 0.43 times the median own part's norm, which gives a token's logits a mean of about -3: the row
  spread and the common row's share of the trained router weights, read by byte ranges from the checkpoint above
  (MIT; no weight values kept). The logit scale is chosen: a token's logits have a standard deviation of
  1.58 to 1.72 across the experts (2.19 to 2.28 in `_collapsed` cases; median over tokens, cases from 4093 tokens)
  and lie within [-15.8, 11.2] outside the `_saturated` cases.
- `e_score_correction_bias`: what auxiliary-loss-free balancing learns for this router (400 updates of 0.002 against
  each expert's load on 4096 drawn tokens, then noise of 0.002), centred, plus a common offset: -0.88 (the trained
  layers' median) by default and 11.64 (their largest) in `_biashi` cases. In `_biaslo` cases it is shifted so that
  its 8th-largest value is -8.10, below the trained layers' deepest 8th-largest value (-8.08): every selection score
  is then negative (-8.86 to -7.11), and each draw's lowest chosen one lies at -8.100 to -8.069. From 4093 tokens
  (collapsed cases aside) the busiest expert gets 1.19 to 1.69 times the mean load and the least used 0.64 to 0.85
  times; a row's largest weight (before the factor 2.5) is 0.146 to 0.389 and its smallest 0.0081 to 0.103 (each
  draw's 5th and 95th percentiles).
- Near ties: a row is redrawn unless every chosen expert's selection score clears every unchosen one's by the sum of
  their tolerances. A selection score's tolerance is `s (1 - s) 2^-16 sum_c |hidden_states[c] weight[e, c]|` (a
  statistical margin, not a worst-case bound, for its logit's float32 accumulation error in any order or split,
  through the sigmoid's slope) plus 2e-6 and 2^-22 of its magnitude (the float32 sigmoid and the sum with the bias).
  A free draw would redraw 2.0% to 3.4% of the rows (cases of 1020 tokens and more, saturated and collapsed aside).
- `_saturated`: one token in 256 (at least 2) is scaled by +32 and -32 in turn; logits then span -408 to 374 and
  pass -214 and 188 in every draw, so the sigmoid's `exp` overflows float32 on both sides (in 3 to 256 rows per
  draw). Two tokens are the least-norm hidden states whose logits all equal -60 and -120, which the bias alone
  routes: the first's chosen scores sum to about 7e-26 and the second's are 0 in float32, so the `1e-20` sets their
  weights. `max(1, n_tokens // 4096)` tokens are moved along the direction that shifts all logits alike until the
  largest is -20, and `max(5, n_tokens // 1024)` more until the 8 scores the bias chooses sum to 1, 2, 1/2, 4 and 1/4
  times `1e-20` in turn (2.48e-21 to 4.04e-20).
- `_collapsed`: every token carries a component `16 v` along a random unit vector `v`, which 4 experts' rows read,
  giving them logits of about 5 to 8: the busiest expert takes 20 times the mean load, the most possible.
- In every draw the first and the last expert (ids 0 and 159) are each chosen by some token.

## Comparison

`topk_ids` is compared exactly, row by row in the fixed ascending-id order, so each weight must sit beside its
expert.

`topk_weights` uses `sqnr` with `min_db: 95` instead of the default `baseline_relative`:
`20 log10(|y| / |a - y|) >= 95` over the whole output, `y` the reference rounded to float32; a non-finite weight
fails. A weight's error follows its logits' float32 sums, whose order is free, and a row's baseline error is an
8-element sample: one running float32 sum per logit put up to 2.9% of a scored draw's weights past `k = 8`. The floor
is at least 3 dB below the least accurate correct implementation (float32 logits from other accumulation orders,
channel splits or one running sum per logit, float64 rounded once, the sigmoid through `exp` or `exp2` to within 2
ulp, the renormalization before or after the scaling) on both scored draws of every case and 16728 fresh draws of
128 to 65536 tokens: the least, 98.91 dB, was a running sum on a 165-token `_saturated` draw; the baseline reads
114.5 dB or more. A 1% weight error (40.0 dB) and one token's row scaled by 0.8 (62.8 dB at most) fail every case.

Logits rounded to bfloat16 (a gate GEMM with a bfloat16 output) add a rounding the module does not make: they fail
every scored draw (21.2 to 73.5 dB) and choose other experts on 115 of the 136.
