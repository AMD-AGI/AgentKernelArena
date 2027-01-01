# GLM-5.2 MoE router, backward (bf16, hidden 6144, 256 experts in one group, top-8)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `glm_5_2`: `zai-org/GLM-5.2` at revision
  `cf457fa734ab149ffef225f80893eb38c6ff5cdc` (`hidden_size` 6144, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `n_group` 1, `topk_group` 1, `routed_scaling_factor` 2.5, `norm_topk_prob` true; 75 of 78 layers are MoE).
- Block: the vector-Jacobian product of the router `GlmMoeDsaTopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py` lines 471-509 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), which `GlmMoeDsaMoE` calls before its routed experts. In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) the router holds 1.89% of the model's training floor, 66% of it
  in the backward.

## Interface

- Inputs (T = `n_tokens`): the forward's `hidden_states [T, 6144]` and gate `weight [256, 6144]` (bfloat16) and
  buffer `e_score_correction_bias [256]` (float32), and `grad_topk_weights [T, 8]` float32, the gradient of the
  forward's `topk_weights` in its order: each row's 8 chosen experts in ascending expert id. Outputs:
  `grad_hidden_states [T, 6144]` and `grad_weight [256, 6144]`, bfloat16; no mutable state. For each token, with `g`
  its row of `grad_topk_weights`:

```text
logits  = hidden_states[t] @ weight^T, s = sigmoid(logits)               float32, as the forward
ids     = the 8 experts with the largest s + e_score_correction_bias    in ascending id
D       = sum of s[ids] + 1e-20
grad_s  = 2.5 / D * (g - sum(g * s[ids]) / D)                            at ids; 0 at the other 248 experts
grad_logits = grad_s * s * (1 - s)
grad_hidden_states[t] = grad_logits @ weight,  grad_weight = sum over tokens of grad_logits^T hidden_states[t]
```

- The choice of experts is recomputed from the inputs (nothing the forward saved is given) and gets no gradient.
  `e_score_correction_bias` is a buffer (`nn.Buffer`), which the model updates by load balancing, not by gradient,
  so it has no gradient output. With one group the module's group step keeps every expert.
- Input domain, held on every draw: each row's choice is unambiguous by the margin under Inputs.

## Reference

`reference.py` takes `torch.autograd.grad` through `GlmMoeDsaTopkRouter.forward` (lines 484-509) in float64, the
chosen ids sorted ascending; nothing is rounded. Check: Transformers' own `GlmMoeDsaTopkRouter`, built from the model's
`config.json`, run in float64 with its float32 casts promoted and differentiated by autograd, matched both gradients
within a relative 3.4e-16 (L2) on both draws of seven cases (128 to 4093 tokens, each stress kind among them).

## Baseline

`baseline/kernel.py` is `GlmMoeDsaTopkRouter.forward` as Transformers runs it, with the weight and bias passed in and
the configuration as constants; `run()` makes the hidden states and the weight autograd leaves, sorts each row's
(id, weight) pairs by id and takes the backward with `torch.autograd.grad`. It recomputes the logits over all 256
experts, which the choice needs, and runs its backward as float32 GEMMs over all 256 experts with the outputs rounded
once to bfloat16. No production kernel computes this module's backward, so **the score is the speedup over this
port**. Run four times on both draws of every case it returned bitwise equal outputs.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 4093 | 6144 | 12288 | 24576 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.204 | 0.567 | 0.744 | 1.32 | 2.45 | 3.19 | 4.70 | 6.13 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 70 cases.

- Eight performance cases (also checked): 128, 4093 (the inventory point), 6144 (3 x 2048), 12288 (3 x 4096), 24576
  (3 x 8192), 32768, 49152 (6 x 8192) and 64512 (63 x 1024). The largest checked case is the axis maximum, 65536,
  with a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 to 65536 every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past a
  multiple of 512 to 4096 short (513, 1026, 2051, 4097, 8194, 16387) and near the maximum (53251, 57346, 61441);
  odd multiples of 32 to 2048 between 4128 and 6144 and between 63488 and 65504, and of 64 to 1024 below 4096;
  65535 and 57381 (7 x 8192 + 37).
- Stresses (Inputs): `_saturated`, `_biaslo` and `_biaszero` in every power-of-two range from 128 to 65536,
  `_biashi` at 255, 7926, 29260 and 63519 tokens, `_collapsed` at 467, 13461 and 65536.

## Inputs

All drawn by `inputs.py`; figures are measured on both draws of every case, in float64 from the inputs as drawn.

- `hidden_states`, `weight` and `e_score_correction_bias` are drawn as in the forward task: the post-attention norm's
  output (per-channel scales `exp(0.5 z)`, 8 outlier channels at 16 times the median scale, unit mean square, a
  shared mean of norm 30); per-expert rows of standard deviation `1.5 / sqrt(6144)` scaled by `exp(0.165 z)` plus a
  common row that gives a token's logits a mean of about -3 (shape from per-tensor statistics of the trained
  checkpoint's `mlp.gate.weight` at the revision above, MIT; the task holds no weight values); and a balancing-learned
  bias offset by 8.26 by default, 34.46 in `_biashi`, -1.5 in `_biaslo` (every selection score negative) and 0 in
  `_biaszero` cases (every row's selection scores of both signs).
- Exact ids: a row is redrawn unless every chosen selection score minus its tolerance exceeds every unchosen one plus
  its own, pair by pair; a score's tolerance is `sigmoid'(x) x 4e-4 x` the row's RMS plus `2e-6` plus `2^-23` times
  its magnitude.
- Tokens 1 and T - 2 are steered, without random numbers, to choose ids 0, 63, 64, 127, 128, 191, 192, 255 and ids
  0-3, 252-255 (their lifted logits +4, the others at -4 or below), so the first and last experts' rows of
  `grad_weight` sum some token's term in every draw.
- `_saturated` cases move one token in 16 (at least 2) so that 1 or 2 experts' logits lie between 90 and 120 and 2
  others' between -120 and -90 (exp overflows float32 on both sides of the sigmoid), and build tokens among tokens 8 to
  T - 9: logits all at -60, -120 and -88 (at -88 the float32 sigmoid is subnormal, and the scores still reach the
  gradient through the `1e-20`), a token whose largest logit is -20, and five whose 8 chosen scores sum to 1/4 to 4
  times `1e-20`. Their gradient rows are divided by their hidden state's RMS.
- `_collapsed` cases set 4 experts' rows along the hidden states' mean direction (logits about 3 to 4.5 for every
  token).
- Outside the `_saturated` cases every logit lies between -20.8 and 11.0; with them, between -120.1 and 120.1. Every
  draw has logits below -12.1, where a sigmoid's `exp(-x)` passes float16's range.
- `grad_topk_weights`: an RMS of `2^-14.7` (a token-mean loss's residual gradient of about `2^-20` per element through
  expert outputs of order 0.5), rows scaled by `exp(0.5 z)`, the 8 values of a row correlated by 1/3; about one token
  in eight among tokens 8 to T - 9 a further `2^-20` lower; a fair coin per draw makes the whole draw `2^12` larger (a
  token-sum loss): 69 of the 140 scored draws, and both magnitudes among the cases from 32768 tokens. Then one token
  in 64 (at least one) among tokens 8 to T - 9 that are neither saturated, built nor steered gets an exactly zero row
  (left out of the loss). Last, a nonzero row is redrawn (its scale kept) while some chosen expert's
  `g_i - sum(g * s[ids]) / D` lies within `1e-3` of the row's RMS: there that difference cancels, and float32
  roundings of the scores would move a token's gradient by up to the inverse of that ratio times itself.

## Comparison

Both outputs use the default bound, `baseline_relative` with `k = 2` and no admitted violation: each element within
twice the larger of the baseline's error there and the RMS of the baseline's error over its row, plus `2^-8` of the
reference's magnitude, and the mean error unbiased against the baseline's. A row of `grad_weight` is one expert's, so
each expert's gradient is held to its own error level; a row that is exactly zero in both the reference and the
baseline (an expert no token chose, up to 11 in a draw; a token left out of the loss) takes the whole output's error
RMS instead. The baseline keeps float32 up to each output's single rounding. The correct implementations measured
(float32 logits from other GEMM orders and channel splits, the gathered 8-expert form, `exp2` sigmoids, the closed
form of the renormalization's derivative, token-block partial sums of `grad_weight`) needed `k` of at most 0.73 over
both draws of every case and 2462 named fresh draws, except on the rows of the -120 tokens, whose float32 gradient
underflows to zero as the baseline's does (0.996); their bias stayed within 0.81 of the bias test's threshold.
