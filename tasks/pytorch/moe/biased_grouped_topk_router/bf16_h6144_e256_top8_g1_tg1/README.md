# GLM-5.2 MoE router, forward (bf16, hidden 6144, 256 experts in one group, top-8)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `glm_5_2`: `zai-org/GLM-5.2` at revision
  `cf457fa734ab149ffef225f80893eb38c6ff5cdc` (`hidden_size` 6144, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `n_group` 1, `topk_group` 1, `routed_scaling_factor` 2.5, `norm_topk_prob` true; 75 of 78 layers are MoE).
- Block: the router `GlmMoeDsaTopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py` lines 471-509 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), which `GlmMoeDsaMoE` calls before its routed experts. In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) the router holds 1.89% of the model's training floor, 66% of it
  in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 6144]` and the gate's `weight [256, 6144]`, both bfloat16, and the
  buffer `e_score_correction_bias [256]` float32 (the model keeps it in float32). Outputs: `topk_weights [T, 8]`
  float32 and `topk_ids [T, 8]` int64; no mutable state. For each token:

```text
logits  = hidden_states[t] @ weight^T          float32 product of the bfloat16 operands (the module casts both)
s       = sigmoid(logits)                      float32
ids     = the 8 experts with the largest s + e_score_correction_bias   (one group: all 256 eligible)
weights = s[ids] / (sum of s[ids] + 1e-20) * 2.5                       float32
```

- Each row lists its 8 experts in ascending expert id, each weight in its expert's slot; a candidate must write that
  order (the module's `torch.topk(sorted=False)` leaves it open). With one group the group step keeps every expert.
  The logits are not an output: the MoE block discards them.
- Input domain, held on every draw: each row's choice is unambiguous by the margin under Inputs.

## Reference

`reference.py` is `GlmMoeDsaTopkRouter.forward` (lines 484-509) in float64, the chosen ids sorted ascending before
the weights are gathered; nothing is rounded. Check: Transformers' own `GlmMoeDsaTopkRouter`, built from the model's
`config.json` and run in float64 with its float32 casts promoted, chose the same experts in every row of both draws of
seven cases (128 to 4093 tokens, each stress kind among them) with weights within a relative 5.5e-16.

## Baseline

`baseline/kernel.py` is `GlmMoeDsaTopkRouter.forward` as Transformers runs it (both operands cast to float32, a
float32 GEMM, then small kernels for the sigmoid, the biased top-8, the gather and the renormalization), with the
weight and bias passed in and the configuration as constants; `run()` sorts each row's (id, weight) pairs by id and
copies them into the outputs. No production kernel computes this module's gate product, biased selection and weights
together, so **the score is the speedup over this port**. Four runs on both draws of every case were bitwise equal.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 4093 | 6144 | 12288 | 24576 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.108 | 0.253 | 0.309 | 0.522 | 0.938 | 1.23 | 1.81 | 2.36 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 65 cases.

- Eight performance cases (also checked): 128, 4093 (the inventory point), 6144 (3 x 2048), 12288 (3 x 4096), 24576
  (3 x 8192), 32768, 49152 (6 x 8192) and 64512 (63 x 1024). The largest checked case is the axis maximum, 65536,
  with a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 to 65536 every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past a
  multiple of 512 to 4096 short (513, 1026, 2051, 4097, 8194, 16387) and near the maximum (53251, 57346, 61441);
  odd multiples of 64 to 2048 short (192 to 6144) and near the maximum (63488 to 65472); 65535 and 57381 (7 x 8192
  + 37).
- Stresses (Inputs): `_saturated`, `_biaslo` and `_biaszero` in every power-of-two range from 128 to 65536,
  `_biashi` at 255, 7926, 29260 and 63519 tokens, `_collapsed` at 467, 13461 and 65536.

## Inputs

All drawn by `inputs.py`; figures are measured on both draws of every case, in float64 from the inputs as drawn.

- `hidden_states`: the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, 8 random outlier
  channels at 16 times the median scale, unit mean square, plus a mean of norm 30 every token shares.
- `weight`: each expert's row is its own part, normal with standard deviation `1.5 / sqrt(6144)` and the row scaled
  by `exp(0.165 z)`, plus a common row of 0.41 times the median own part's norm whose component along the mean gives a
  token's logits a mean of about -3. The shape (common row, row spread) follows per-tensor statistics read by byte
  ranges from the trained checkpoint's `mlp.gate.weight` at the revision above (MIT; the task holds no weight values);
  the scale is a design choice that keeps the sigmoid in its exponential tail, so a row's renormalized weights spread.
- `e_score_correction_bias`: what auxiliary-loss-free balancing learns for this router (400 updates
  `bias += 0.002 sign(mean load - load)` on 4096 drawn tokens, plus noise of 0.002), centred and given a common offset:
  8.26 by default (the trained layers' median), 34.46 in `_biashi` cases (the largest, the coarsest float32 selection
  scores), -1.5 in `_biaslo` cases (every selection score negative; each draw's lowest chosen one lies at -1.290 to
  -1.252) and 0 in `_biaszero` cases (every row's selection scores of both signs).
- Exact ids: a row is redrawn unless every chosen selection score minus its tolerance exceeds every unchosen one plus
  its own, pair by pair; a score's tolerance is `sigmoid'(x) x 4e-4 x` the row's RMS plus `2e-6` plus `2^-23` times
  its magnitude. Every implementation under Comparison chose the reference's experts on every draw measured; float32
  logits from four GEMM orders, with either sigmoid form, put the selection scores within 0.32 of a tolerance.
- Tokens 1 and T - 2 are steered, without random numbers: the least-norm change of each sets 8 fixed experts' logits
  to +4 and lowers its other logits alike until the largest is -4, so that token 1 chooses ids 0, 63, 64, 127, 128,
  191, 192 and 255 and token T - 2 ids 0-3 and 252-255. Every draw so routes some token to the first and last expert.
- `_saturated` cases scale one token in 256 (at least 2) by +32 and -32 alternately (each draw has logits above 184
  and below -208, where the sigmoid is 1, subnormal or 0) and build 8 tokens among tokens 8 to T - 9: the least-norm
  hidden states whose logits all equal -60 and -120 (chosen scores summing to about 7e-26 and, in float32, 0, so the
  `1e-20` sets their weights), a drawn token shifted along the direction that moves all its logits alike until its
  largest is -20, and five shifted until the 8 scores the bias chooses sum to 1/4, 1/2, 1, 2 and 4 times `1e-20`.
- `_collapsed` cases add a component `16 v` (a random unit vector) to every token and set 4 random experts' rows to
  `(5, 6, 7, 8) / 16 v`: the busiest expert is in the top 8 of every token but the two steered ones.
- Outside the `_saturated` cases every logit lies between -20.9 and 11.3; with them, between -404 and 384. Every draw
  has logits below -12.2, where a sigmoid's `exp(-x)` passes float16's range.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 94` instead of `baseline_relative`: the
bound is `20 log10(|y| / |a - y|) >= 94` over the whole output, `y` the reference rounded to float32, and a non-finite
weight fails. A weight's error is its logits' float32 accumulation error, which depends on the order of the sums, and
a row's baseline error is an 8-element sample: on the scored draws of six cases one running float32 sum per logit put
up to 4.8% of the weights past a `k = 8` element-wise bound, the largest at 20.2 times it. Rule: the floor lies at
least 3 dB below the least accurate correct implementation measured on both draws of every case and on named fresh
draws (2810, and 5310 for the least accurate; most of the small `_saturated` cases, whose built tokens carry the
largest errors): float32 logits from other GEMM orders, a bfloat16 product with float32 output, splits over the
channels and one running sum per logit, the sigmoid through `exp` or `exp2`, approximate (2-ulp) divisions, and the
renormalization before or after the factor 2.5. The least, 97.23 dB, is one running float32 sum per logit on a fresh
129-token `_saturated` draw; the baseline reads 107.9 dB or more. A 1% gain error of the weights (40 dB) and one
token's row scaled by 0.8 (62.8 dB at most) fail every case.

Logits rounded to bfloat16 (a bfloat16-output gate GEMM) add a rounding the module does not make: with the weights
taken from them they fail every scored draw (73.4 dB at most), and they choose other experts on 121 of the 130.
