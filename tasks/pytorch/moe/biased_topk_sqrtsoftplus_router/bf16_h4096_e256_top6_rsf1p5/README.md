# DeepSeek-V4-Flash MoE router, forward (bf16, hidden 4096, 256 experts, top-6, sqrt-softplus, routed scaling 1.5)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at
  revision `60d8d70770c6776ff598c94bb586a859a38244f1`, `config.json`: `hidden_size` 4096, `n_routed_experts` 256,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 1.5, `num_hash_layers` 3): 40 of its
  43 decoder layers route with this module, the first 3 by a token-id hash table.
- Block: the router `DeepseekV4TopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1077-1095 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `DeepseekV4SparseMoeBlock`; its score function is
  `ACT2FN["sqrtsoftplus"]`, `softplus(x).sqrt()` (`src/transformers/activations.py` lines 217-221). In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.116% of the model's training floor, 78% of it in
  the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` and the gate's `weight [256, 4096]`, bfloat16; the buffer
  `e_score_correction_bias [256]`, float32 (the checkpoint's dtype, kept by `_keep_in_fp32_modules_strict`). Outputs, in
  the module's dtypes: `topk_weights [T, 6]` bfloat16 and `topk_ids [T, 6]` int64; no mutable state. For each token:

```text
logits       = hidden_states[t] @ weight^T            bfloat16 operands
s            = sqrt(softplus(logits))                 softplus as PyTorch's: x above 20
c            = s + e_score_correction_bias            selection scores, float32
chosen       = the 6 experts with the largest c
topk_weights = s[chosen] / (sum of s[chosen] + 1e-20) * 1.5
```

- The module rounds the logits, softplus, square root and each step of the weights to bfloat16 (the bias is added in
  float32); a kernel may keep any step in float32 or round where the module does.
- Each row lists its 6 expert ids in ascending order, each weight in its expert's slot; `topk_ids` is compared exactly,
  each weight against its slot.
- Input domain, held on every draw: each row's choice is unambiguous by the margin under Inputs; the logits (float64
  from the bfloat16 inputs) lie between -63.1 and 108.1 and the selection scores between -2.42e38 and 30.73.

## Reference

`reference.py` is `DeepseekV4TopKRouter.forward` (lines 1088-1095) in float64, the product in chunks of 32768 rows, then
the sort of each row's ids; nothing is rounded. Check: Transformers' `DeepseekV4TopKRouter`, built from the model's
`config.json` and run in float64 with the task's weight and bias, chose the reference's experts in every row of both
draws of eight cases (131 to 65536 tokens, every stress kind among them), with weights within a relative 6.7e-16; in
bfloat16 it returns bitwise the baseline's outputs on those draws.

## Baseline

`baseline/kernel.py` is `DeepseekV4TopKRouter.forward` as Transformers runs it (weight and bias passed in, the
configuration as constants): a bfloat16 GEMM, softplus and square root over all 256 logits, the float32 add of the bias,
the top-6, the sort of each row's ids, then the gather, sum, division and scaling in bfloat16; the logits the module
also returns are dropped. No production kernel computes the gate product with this scoring and selection, so **the score
is the speedup over this port**. Times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 1536 | 4093 | 6144 | 12288 | 24576 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.061 | 0.076 | 0.098 | 0.109 | 0.160 | 0.208 | 0.355 | 0.443 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128 to
65536 tokens (8 x 8192), 65 cases.

- Eight timed cases (the table, plain draws; 4093 is the inventory point); the largest checked case, 65536, has a
  collapsed router.
- Across the cases: every residue modulo 32; in each power-of-two range from 128 (the last ending at 65536) every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1-3 tokens past multiples of
  512 to 4096, short (513 to 16387) and near the maximum (53251, 57346, 61441); 65535; 31 past a multiple of 2048 (2079,
  63519); odd multiples (three times and up) of 64 to 2048, short (192 to 6144) and near the maximum (63488 to 65472).
- Stresses, in every power-of-two range: saturated and tail tokens (`_saturated`), selection scores of both signs
  (`_early`), a bias one float32 binade higher (`_highbias`) and a bias below -1.7e38 (`_deepbias`); a collapsed router
  (`_collapsed`) at 768, 63488 and 65536.

## Inputs

All drawn by `inputs.py`; figures are measured in float64 on both draws of every case.

- `hidden_states`: the post-attention RMS norm's output: a synthetic row (normal, per-channel scales `exp(0.3 z)`, 8
  outlier channels, a shared mean) normalized and times a norm weight `0.43 exp(0.031 z)`, the trained weights' median
  and spread in the MIT-licensed checkpoint's top-k layers (statistics only). Token norms lie between 27.05 and 28.08,
  `|hidden_states|` at most 14.19.
- `weight`: per-expert parts (columns scaled by `exp(0.03 z)`, rows by `exp(0.14 z)`), a common row and a component
  along the hidden states' mean setting each expert's mean logit to -6 plus a popularity offset; a token's logits spread
  about 2 across the experts.
- `e_score_correction_bias`: what auxiliary-loss-free balancing learns on these inputs (800 updates of
  `0.001 sign(mean load - load)` over 65536 tokens) plus 11.1, the trained biases' median (10.52 to 11.45 on the draws);
  from 4093 tokens the busiest expert receives 1.08 to 1.41 times the mean load (1.55 to 1.72 in `_saturated` cases,
  38.5 to 42.2 in `_collapsed` ones; `_deepbias` cases use 6 experts). `_early` cases put a median token's 6th selection
  score at 0, `_highbias` cases add 27.5 (the last top-k layer's trained median), and `_deepbias` cases map the learned
  values to `-2^127 (1 + (max - value) / 2)`, where each selection score equals its bias in float32: the bias alone
  chooses the same 6 experts for every token, experts 0 and 255 among them.
- Exact ids: a row is redrawn unless, for every chosen and unchosen expert, the chosen one's score minus its tolerance
  plus its bias, rounded to float32, exceeds the unchosen one's score plus its tolerance plus its bias, rounded to
  float32. A score's tolerance is its largest change over half a bfloat16 unit of the logit plus `2^-16` times the sum
  of `|hidden_states x weight|`, plus half a bfloat16 unit of the softplus through the square root and of the score: the
  module's roundings and any float32 accumulation order (the module's scores stay within 0.98 of it). The first pass
  redraws 10.2% to 24.8% of a draw's rows (none in `_deepbias` cases). Exact ties among a row's chosen selection scores
  remain (the learned biases repeat values).
- The first token has a logit of 8 at expert 0 and the last token one at expert 255 (norm kept), so those experts are
  chosen in every draw.
- `_saturated` cases give one token in 16 one expert's logit between 92 and 108 (`exp` overflows float32) or 14 and 90
  (across softplus's threshold of 20), two tokens 256 logits on bfloat16 values from -24 to -16 (where `log(1 + exp(x))`
  in float32 gives 0), and one token in 64 (at least 16) logits on bfloat16 values from -63 to -59 at the 6 experts with
  the largest biases (scores far below a selection score's float32 unit: the bias chooses). In `_saturated` and
  `_deepbias` cases the 6th and 7th largest biases are one float32 unit apart, the 6th at the higher id of the two in
  `_saturated` cases and the lower one in `_deepbias` cases. `_collapsed` cases raise four experts' mean logits by 6 to
  7.5 after the bias is learned.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `baseline_relative` with `k = 8` and no admitted violation: each
weight within 8 times the larger of the baseline's error there and the whole output's baseline error RMS (rows of 6 pool
it), plus `2^-8` of the reference's magnitude; the mean error must pass the bias test, whose fallback allowance is 8
times the baseline's mean error plus 5 times the candidate's error RMS over `sqrt(n)`. Rule: every correct
implementation passes with its largest error at most about 0.8 of the bound on every draw, while one wrong token row
(zeroed or scaled by 0.8) and a 1% gain error fail at every size (both draws of every case). The module's bfloat16
roundings set `k`: implementations that keep float32 where the module rounds, or round at other points (other
accumulation orders, the logits, the softplus or the renormalizing sum alone in bfloat16, the scaling before the
division or as a reciprocal, stable or `exp2` softplus, the bias added in float64), needed `k` up to 5.57, their largest
error 0.79 of the bound, over both draws of every case and 1508 fresh draws. Two bfloat16 orders lean: over those and
3024 more fresh draws, the renormalizing sum alone rounded to bfloat16 used up to 0.99, and the scaling before the
division up to 0.59, of the bias test's fallback allowance (on 146-token `_early` and 65280-token `_highbias` draws).
