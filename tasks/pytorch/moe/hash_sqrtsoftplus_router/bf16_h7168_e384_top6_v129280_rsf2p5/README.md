# DeepSeek-V4-Pro hash-routing MoE router, forward (bf16, hidden 7168, 384 experts, top-6, vocabulary 129280, routed scaling 2.5)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at
  revision `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `n_routed_experts` 384,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 2.5, `vocab_size` 129280,
  `num_hash_layers` 3).
- Block: the router of the first three MoE layers, `DeepseekV4HashRouter` (`model.layers.{0,1,2}.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1098-1126 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called with the model's `input_ids`; score function
  `SqrtSoftplusActivation` (`src/transformers/activations.py` lines 217-221). In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) the hash router holds 0.0048% of DeepSeek-V4-Pro's training floor over its 3 layers,
  79% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and the gate's `weight [384, 7168]`, bfloat16; `input_ids [T]`,
  int64 token ids in `[0, 129280)`; `tid2eid [129280, 6]`, int64, the module's frozen hash table (a buffer: each row
  holds 6 distinct expert ids in `[0, 384)`). Outputs, in the module's dtypes: `topk_weights [T, 6]` bfloat16 and
  `topk_ids [T, 6]` int64; no mutable state. For each token:

```text
experts = tid2eid[input_ids[t]]                   the table row of the token's id
logits  = hidden_states[t] @ weight[experts]^T      (the module forms all 384 logits and gathers these 6)
s       = sqrt(softplus(logits))                    PyTorch's softplus: x itself above 20
topk_weights[t] = 2.5 * s / (sum(s) + 1e-20),   topk_ids[t] = experts
```

- Each row lists its 6 expert ids in ascending order, each weight in its expert's slot (the module keeps the table's
  order); ids are compared exactly and each weight against its slot.
- The module rounds the logits, the softplus, the square root and each step of the weights to bfloat16; keeping any of
  them in float32 is correct as well. Input domain: every router logit (all 384 experts') of -81.1 or more (the draws
  reach -81.01).

## Reference

`reference.py` is `DeepseekV4HashRouter.forward` (lines 1117-1126) in float64 (chunks of 32768 rows), then the sort of
each row's 6 (id, weight) pairs by id; nothing is rounded. Check: Transformers' `DeepseekV4HashRouter` built with
these constants and given the task's weight and table, run in float64, returned the reference's ids in every row and
weights within 3.9e-16 of the largest on both draws of eight cases (128 to 65536 tokens, every stress kind among
them).

## Baseline

`baseline/kernel.py` is `DeepseekV4HashRouter.forward` as Transformers runs it in bfloat16, with the weight, table and
token ids passed in: a bfloat16 GEMM over all 384 experts, the bfloat16 softplus and square root, the gather of the 6
looked-up scores and their renormalization; `run()` sorts each row's (id, weight) pairs by id and drops the logits. No
production kernel computes this router (routing kernels take given logits and choose by the scores; here a table
chooses), so **the score is the speedup over this port**. Times (the evaluator's amortized cold-cache CUDA-graph
timing, MI355X):

| `n_tokens` | 128 | 4093 | 12288 | 24576 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.057 | 0.109 | 0.165 | 0.254 | 0.384 | 0.496 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128
to 65536 tokens (8 x 8192), 66 cases.

- Six timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536, with
  a collapsed token stream.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
  last tiles of 12 and 9 tokens (140, 32777); 1, 2 and 3 tokens past multiples of 512 to 4096 (513, 1026, 2051, 4097,
  12291, 16386, 53251, 61441); 31 past a multiple of 2048 (8223, 63519); 65535 (last tiles of 63, 127 and 255 tokens);
  odd multiples of every power of two from 16 to 65536, those of 64 to 2048 both at 6144 tokens or fewer and at 63488
  or more.
- Stresses, in a small and a large case each: saturated and deep-tail tokens (`_saturated`: 1021, 64566), a collapsed
  token stream (`_collapsed`: 2731, 65536) and one repeated token id (`_repeated`: 12014, 65535).

## Inputs

All drawn by `inputs.py`; figures are measured in float64 on both draws of every case.

- `hidden_states`: the post-attention RMS norm's output, synthetic: normal rows with per-channel scales `exp(0.3 z)`,
  8 outlier channels at 8 times the median scale and a shared mean, normalized and multiplied by a norm weight
  `0.13 exp(0.028 z)` (median and spread of the trained hash layers' `post_attention_layernorm` weights). Every
  token's norm lies within 1.1% of its draw's median (11.0); `|hidden_states|` is at most 4.5.
- `weight`: the trained hash-layer gates' shape statistics (own parts with column and row spreads, a common row,
  per-expert mean logits of -2 +- 0.3), scaled to logits of standard deviation about 2 across the experts; the
  statistics come from the MIT-licensed checkpoint at the revision above (byte ranges of layers 0-2's gate, table and
  norm tensors); the task holds no values.
- `input_ids` follow a Zipf law over the vocabulary (rank r with probability proportional to `(r + 2.7)^-1.07`, ranks
  assigned to ids at random); `tid2eid` gives each row 6 distinct experts in random order, drawn without replacement
  with per-expert propensities `exp(0.072 z)` (the trained tables' spread). Outside the stress cases a draw's median
  looked-up logit lies between -2.14 and -1.70; a row's largest weight is a median 7.5 to 9.3 times its smallest; from
  4093 tokens up the busiest expert receives 3.8 to 6.8 times the mean load.
- Pinned in every draw, without random numbers: the first token carries token id 0 and the last id 129279, table row 0
  holds expert 0 and the last row expert 383, and these two tokens' 6 looked-up logits are -1, -2.5, -2, -3, -1.5 and
  -0.5 in ascending expert id (the least change of the drawn row that keeps its norm); the first and last hidden
  channel have 4 times the median channel scale and the gate's first and last column 4 times their factor.
- `_saturated` cases: one token in 16 has one expert's logit raised, half of them to 92-108 (`exp` overflows float32
  past 88.7) and half to 14-90 (across softplus's threshold of 20); two tokens have all logits over -24 to -16 (the
  exponential tail); one token in 64 more (at least 16) has all 384 logits over -81 to -77 on bfloat16's grid (6
  scores summing to 2.0e-17 or more). Such rows keep their token's norm; the looked-up logits of these cases reach
  -81.01 and 108.00.
- `_collapsed` cases: 90% of the tokens carry one of three token ids (the busiest expert receives 30.39% to 59.51% of
  the tokens). `_repeated` cases: one token id on a run of all but `n_tokens // 64` tokens (98.46% to 98.49%).

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `baseline_relative` with `k = 8` (the default is 2) and no
admitted violation: each weight within 8 times the larger of the baseline's error there and the RMS of the baseline's
error over the whole output (rows of 6 are below the comparison's 8-element minimum and pool), plus `2^-8` of the
reference's magnitude, and the mean error passes the bias test (within `5/sqrt(n)` of the error's RMS, else within 8
times the baseline's mean error plus 5 times the candidate's error RMS over `sqrt(n)`). Rule: every correct
implementation within the bound; `k = 8` is the framework's largest. Those measured keep the module's bfloat16 steps
or float32 ones but round at other points: float32 throughout, the 6 looked-up dot products alone, split-K logits,
softplus in log1p or `exp2` form, bfloat16 logits with float32 after, the module's bfloat16 chain from float32 logits,
the scaling before the division, the renormalizing sum in float32 or rounded to bfloat16. Over both draws of every
case and 4476 named fresh draws they needed `k` = 6.89 at most (the largest
`(|err| - 2^-8 |y|) / max(|baseline err|, RMS)`), and where their bias passed the threshold it used at most 0.47 of
the fallback allowance. The baseline reads 47.7 dB or more against the reference rounded to bfloat16 on the scored
draws. On every scored draw the bound rejects a gain of 1% in every weight and the first, middle (`T // 2`) or last
token row scaled by 0.8. A bfloat16 reciprocal of the denominator, a rounding the module's division does not do, fails
23 of the 132 scored draws, all through the bias test, from 8223 tokens up.
