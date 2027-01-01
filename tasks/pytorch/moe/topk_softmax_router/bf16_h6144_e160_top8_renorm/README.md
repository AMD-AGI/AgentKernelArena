# MoE router of Qwen3-Coder-480B-A35B, forward (bf16, hidden 6144, 160 experts, top-8, renormalized)

## Census origin

- Subset `model`, model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`: hidden 6144, 160 experts, top-8, `norm_topk_prob`), phase `train`,
  direction `forward`.
- Block: the router `Qwen3MoeTopKRouter` (`model.layers.*.mlp.gate`, all 62 decoder layers), called by
  `Qwen3MoeSparseMoeBlock`. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it holds 0.37% of the
  model's training floor, 81% of that in its backward; the whole MoE block holds 65.4%.
- The router's top-8 choice can flip under rounding, so the router is its own task and the routed experts take its
  ids and weights as inputs. The backward is a separate operator.

## Interface

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 6144]` and `weight [160, 6144]` (`mlp.gate.weight`),
  bfloat16.
- Outputs: `topk_weights [T, 8]` bfloat16 and `topk_ids [T, 8]` int64. Per token: `logits = hidden_states @
  weight^T`, `probs = softmax(logits)` over the 160 experts in float32, the 8 experts with the largest `probs`, and
  their `probs` divided by the sum of those 8.
- Each row lists the token's 8 experts in ascending expert id, with each weight in its expert's position; a
  candidate must return that order (the module's `torch.topk` returns them by decreasing probability). How the
  values are computed is free: logits rounded to bfloat16 as the module does or kept in float32, the softmax over
  all 160 experts or over the 8 chosen (the renormalized weights are the softmax of the 8 chosen logits), any
  accumulation order. There is no float constant.

## Reference

`reference.py` is `Qwen3MoeTopKRouter.forward` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines
259-268 of the class at 250-268, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64:
the logits are not rounded to bfloat16, the softmax is written as `exp(x - max) / sum`, and each row's (id, weight)
pairs are then sorted by id. Check: Transformers' own module in float64 (its float32 softmax promoted), given the
task's weight, chose the same experts in every row of ten CPU draws of 128 to 2062 tokens (`_collapsed` and
`_saturated` among them), with weights within 2.3e-16.

## Baseline

`baseline/kernel.py` is `Qwen3MoeTopKRouter.forward` as Transformers runs it, with the weight passed in: a bfloat16
GEMM whose output (the logits) is bfloat16, a float32 softmax over the 160 experts, `torch.topk`, the division by
the sum of the 8 and the cast to bfloat16; `run()` then sorts each row's (id, weight) pairs by id and copies them
into the outputs. It captures as a CUDA graph unchanged. No production kernel computes the whole router (the gate
product with its top-k selection) at this granularity, so the score is the speedup over this port. Times
(amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 | 7 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.0579 | 0.0626 | 0.0746 | 0.0925 | 0.1091 | 0.1469 | 0.2224 | 0.3781 |

Each case reads `hidden_states` (12288 bytes per token) and the weight (1.97 MB) and does `2 x 160 x 6144` FLOPs per
token in the gate product.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened: the router acts on
each token alone. 52 cases, all checked; 8 timed (above; 7 x 8192 the largest). The axis maximum, 8 x 8192, is
checked with a collapsed router. Across the cases:

- every residue modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 up;
- 1, 2 and 3 past a multiple of 4096 (so of 512 to 4096) at 4097-4099 and at 61441, 53250 and 45059;
- odd multiples of 64 to 2048 short (320, 128, 1280, 512, 5120, 2048) and above 32768 (65472, 39296, 49408,
  35328, 52224, 43008); 65535, whose last 64-, 128- and 256-row tiles hold 63, 127 and 255 rows;
- stress cases, small and large: `_collapsed` (409, 65536) and `_saturated` (2580, 65472).

The largest case runs first, then small and large cases alternate.

## Inputs

All drawn by `inputs.py`; the hidden states are synthetic. Figures are over both scored draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.06 z)` (the spread of
  the trained `post_attention_layernorm` weights) and 8 outlier channels at 8 times the median scale, unit mean
  square, plus a component of norm `0.35 sqrt(6144)` shared by every token (the residual stream's mean direction).
  Elements reach 45.25 in magnitude outside the `_saturated` cases (83.0 in them).
- `weight`: every expert's row is a common row `m` (0.754 times the median row norm) plus its own part, orthogonal
  to the mean direction, with a column profile (one column in 14 wide) and row spread modelled on the trained router
  weights', scaled so that a token's logits have a standard deviation of about 1.5 across the experts. The
  statistics were read from byte ranges of the `mlp.gate.weight` and `post_attention_layernorm.weight` tensors of
  the checkpoint above (Apache-2.0); the task holds no weight values. `m` adds one value to all of a token's logits,
  which sets their magnitude and so their bfloat16 rounding.
- Outside the stress cases a token's largest logit is 2.2 to 5.2 (median per draw) and every logit lies within
  [-16.6, 14.7]; up to 7 experts get no token in draws below 1035 tokens. From 4093 tokens the busiest expert gets
  1.91 to 3.43 times the mean load and the least used 0.027 to 0.27 times, the chosen 8 hold 41.9% to 43.9% of the
  softmax, the largest weight is 0.273 to 0.290 and the smallest 0.0589 to 0.0625 (medians per draw).
- Near ties: a row is redrawn unless each chosen expert's logit minus its tolerance exceeds every other expert's
  logit plus its tolerance, the tolerance being half a bfloat16 unit at the logit's magnitude plus `2^-16` times
  `sum |hidden_states[c] x weight[e, c]|` over the channels. So every implementation whose logits stay within
  that tolerance chooses the reference's experts; rounding to nearest bfloat16 from any float32 accumulation order
  does (the implementations measured, Comparison, kept their logits within 0.994 of it). Rows whose 8th logit lies
  more than 80 below their largest are redrawn too. Every scored draw has at least 101 rows choosing an expert
  among 128-159 and at least 3 rows whose 8th logit is negative.
- `_saturated`: one token in 4096 (at least one) is moved toward 8 random experts' rows so that their logits keep
  their spread below a largest one between 96 and 127, and one more (at least one) is then lowered so that its
  largest logit lies between -127 and -96: the rows' maxima span 225 to 249 per draw, so no single constant shift
  of the softmax keeps every row within float32's exponent range.
- `_collapsed`: 4 experts' rows also read the mean direction (their logits rise by about 4.5 to 6 for every token):
  the busiest expert gets 19.1 to 19.9 times the mean load (20 is the most possible), and the chosen 8 hold 84.0% to
  87.7% of the softmax (median per draw).

## Comparison

`topk_ids` is compared exactly, row by row in the fixed ascending-id order, so each weight must sit beside its
expert.

`topk_weights` uses `sqnr` with `min_db: 37` (against the reference rounded to bfloat16) instead of the default
`baseline_relative`. The module rounds each logit to bfloat16, by up to 2^-8 of its magnitude, which moves the
weights by about that fraction of their value (tens of percent in the saturated rows, whose logits pass 96), so its
weights are one error sample of that size. A correct implementation that rounds elsewhere (float32 logits, the gate
product accumulated in another order or split over the hidden dimension before its bfloat16 rounding, the softmax
over the 8 chosen logits, `exp2`) carries an error of the same size at other weights, and a row of 8 weights gives
no wider sample of the baseline's error: single weights of such implementations needed `k` up to 11.05 in the
baseline-relative bound on fresh draws of 409 and 2580 tokens, where a violation fraction of at most 2e-5 admits no
element. The floor follows the rule: at least 3 dB below the least accurate correct implementation on every draw
of the workload's cases measured, both scored draws of every case (13 implementations, the module
among them) and 18390 fresh draws of 128 to 65536 tokens (at least 5 of them on every draw). The lowest was 40.32 dB,
on a fresh 2580-token `_saturated` draw; the baseline reads 42.55 to 47.69 dB on the scored draws.
