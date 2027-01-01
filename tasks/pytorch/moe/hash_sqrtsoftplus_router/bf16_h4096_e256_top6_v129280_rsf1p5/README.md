# DeepSeek-V4-Flash hash-routing MoE router, forward (bf16, hidden 4096, 256 experts, top-6, vocabulary 129280, routed scaling 1.5)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at
  revision `60d8d70770c6776ff598c94bb586a859a38244f1`, `config.json`: `hidden_size` 4096, `n_routed_experts` 256,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 1.5, `vocab_size` 129280,
  `num_hash_layers` 3, so MoE layers 0 to 2 route by hash).
- Block: the router `DeepseekV4HashRouter` (`model.layers.{0,1,2}.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1098-1126 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `DeepseekV4SparseMoeBlock` with the model's `input_ids`. In
  the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the three hash routers hold 0.0087% of
  DeepSeek-V4-Flash's training floor (94 us), 78% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` and the gate's `weight [256, 4096]`, bfloat16; `input_ids [T]`
  int64 (token ids in `[0, 129280)`); the frozen hash table `tid2eid [129280, 6]` int64 (a buffer: 6 distinct expert
  ids in `[0, 256)` per token id). Outputs, in the module's dtypes: `topk_weights [T, 6]` bfloat16 and
  `topk_ids [T, 6]` int64; no mutable state. For each token:

```text
logits       = hidden_states[t] @ weight^T            bfloat16 operands
s            = sqrt(softplus(logits))                  PyTorch's softplus: beta 1, the identity above 20
experts      = tid2eid[input_ids[t]]                   the token id's 6 experts
topk_ids     = experts in ascending id
topk_weights = 1.5 * s[experts] / (sum of those 6 s + 1e-20)
```

- A candidate lists each row's 6 expert ids in ascending order, each weight in its expert's slot (the module keeps
  the table's order). The experts come from the table, not from the scores, so no choice depends on rounding; only
  the 6 looked-up logits enter the outputs. The module rounds the logits, the softplus, the square root and each
  step of the weights to bfloat16; keeping any of them in float32 is as correct.

## Reference

`reference.py` is `DeepseekV4HashRouter.forward` (lines 1117-1126) in float64 (the product in chunks of 32768 rows),
then the sort of each row's ids; nothing is rounded. Check: Transformers' `DeepseekV4HashRouter`, built from the
model's `config.json` with the task's weight and table and run in float64, returned the reference's ids in every row
of both draws of seven cases (128 to 65536 tokens, every stress kind) with weights within a relative 6.7e-16.

## Baseline

`baseline/kernel.py` is `DeepseekV4HashRouter.forward` as Transformers runs it in bfloat16, with the weight, table
and token ids passed in and the configuration as constants; the score function `ACT2FN["sqrtsoftplus"]`
(`SqrtSoftplusActivation`, `src/transformers/activations.py` lines 217-221) is written as
`F.softplus(logits).sqrt()`. It forms all 256 logits with a bfloat16 GEMM, their softplus and square root, gathers the
6 looked-up scores, renormalizes and scales; `run()` sorts each row's (id, weight) pairs by id and drops the logits
the block discards. It returns bitwise the Transformers module's outputs on every scored draw. No production kernel
computes the gate product with a hash-table choice, so **the score is the speedup over this port**. Times (the
evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.054 | 0.060 | 0.070 | 0.083 | 0.091 | 0.118 | 0.191 | 0.277 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone;
128 to 65536 tokens (8 x 8192), 69 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536,
  with a collapsed token stream.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1,
  2 and 3 tokens past a multiple of 4096 (4097, 8194, 16387, 53251, 57346, 61441), 5 and 6 past one (4101, 61446) and
  1-3 past a multiple of 512 to 2048 (513, 1026, 2051); 31 past a multiple of 2048 (2079, 63519); 65535; 49196 (16428
  past 32768); odd multiples of every power of two from 16 to 32768, those of 32 to 2048 both at 4128-6144 tokens and
  at 63488-65504.
- Stresses, in a small and a large case each: saturated and deep-tail rows (`_saturated`: 617, 16379, 63519), a
  collapsed token stream (`_collapsed`: 2120, 65536) and one repeated token id (`_repeated`: 12358, 49196).

## Inputs

Drawn by `inputs.py`; statistics of the trained checkpoint's three hash layers (MIT license; per-tensor shape
statistics only, the task holds no weight or table values) set the shapes. Figures are measured on both scored
draws of every case, logits in float64 from the bfloat16 inputs.

- `hidden_states`: the post-attention RMS norm's output: normal rows with per-channel scales `exp(0.3 z)`, 8 outlier
  channels at 8 times the median scale and a shared mean, normalized and multiplied by a norm weight
  `0.26 exp(0.016 z)`; every token's norm lies between 16.51 and 16.79, `|hidden_states|` up to 8.625.
- `weight`: each expert's row is its own part (columns scaled by `exp(0.042 z)`, rows by `exp(0.08 z)`) plus a
  common row, and reads the hidden states' mean so that its mean logit is -2 plus noise of 0.3: outside the stress
  cases a draw's median looked-up logit lies between -2.24 and -1.78, its 5th percentile between -7.01 and -6.03,
  and a row's largest weight is a median 7.1 to 9.5 times its smallest.
- `input_ids` follow a Zipf law (rank `r` with probability proportional to `(r + 2.7)^-1.07`, ranks mapped to ids at
  random), so loads follow the table's hashing of frequent tokens: from 4093 tokens up the busiest expert gets 2.9 to
  5.3 times the mean load. `tid2eid` draws 6 distinct experts per id with per-expert propensities `exp(0.047 z)`. The
  first token's id is 0 and the last token's 129279 (the table's first and last rows, which hold expert 0 and expert
  255); both tokens' 6 logits are set to 1.5, -1, 0.5, -2, -0.5 and 2 in ascending expert id (within 0.02).
- `_saturated`: one token in 16 has one logit moved to 92-108 (half of them) or 14-90 (exp of a logit passes float16's
  65504 above 11.09, and float32's range above 88.7); two tokens have all logits over -24 to -16; one in 64 (at
  least 16) all logits over -85 to -81 and one in 256 (at least 4) all over -88.5 to -87.5 on bfloat16's grid, where the
  module's bfloat16 softplus is subnormal (about `exp(x)`) and the scores, about `exp(x / 2)`, are not. Logits reach
  -88.51 and 107.99. `_collapsed`: 90% of the tokens carry one of three ids (the busiest expert gets 30.5% to 31.9% of
  the tokens). `_repeated`: one id over a run of all but `T // 64` tokens (98.4% to 98.6% of the tokens). Elsewhere
  the logits lie within -16.7 and 12.7.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `baseline_relative` with `k = 8` (no admitted violation) instead
of `k = 2`: each element within 8 times the larger of the baseline's error there and the RMS of the baseline's error
over the whole output (rows of 6 elements pool, as `compare_tensor` does for rows under 8), plus `2^-8 |y|`, and the
mean error must pass the bias test. The module rounds every step to bfloat16 (47.2 to 48.5 dB against the reference
rounded to bfloat16 on the scored draws), so an implementation that rounds at fewer or other of the module's points
carries an independent error of the same kind, large at a row's largest weights against the pooled RMS that the
typical weight sets. Rule: every correct implementation within 0.8 of the bound. Those measured keep float32
throughout, or the module's bfloat16 logits, softplus or whole chain after float32 logits, with split-K and per-token
products, `log1p` or threshold softplus forms and the float32 scaling before or after the renormalization; over both
draws of every case and 3730 named fresh draws they reach at most 0.76 of the bound, and where their mean error passes
the bias test's threshold (at most 1.75 times it, as the baseline's does) it stays within 0.32 of the fallback
allowance. A bfloat16 reciprocal `1.5 / D`, a rounding the module does not do, fails 5 of the fresh draws. On every
scored draw the bound rejects a 0.4% gain error, the first, the middle (index `T // 2`) or the last token's weights
scaled by 0.8 and the last row zeroed.
