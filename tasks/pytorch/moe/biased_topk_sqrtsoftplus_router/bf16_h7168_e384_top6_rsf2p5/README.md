# DeepSeek-V4-Pro MoE router, forward (bf16, hidden 7168, 384 experts, top-6, sqrt-softplus, routed scaling 2.5)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at
  revision `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `n_routed_experts` 384,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 2.5; 58 of its 61 layers use this
  router, the first 3 a token-id hash table).
- Block: `DeepseekV4TopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1077-1095 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it
  holds 0.093% of the training floor, 78% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and `weight [384, 7168]`, bfloat16; the buffer
  `e_score_correction_bias [384]`, float32. Outputs, in the module's dtypes: `topk_weights [T, 6]` bfloat16 and
  `topk_ids [T, 6]` int64; no mutable state. For each token:

```text
logits       = hidden_states[t] @ weight^T      (bfloat16 operands; the module rounds the logits to bfloat16)
s            = sqrt(softplus(logits))           (F.softplus, threshold 20; the module rounds each step)
chosen       = the 6 experts with the largest s + e_score_correction_bias (float32 selection scores)
topk_weights = s[chosen] / (sum of s[chosen] + 1e-20) * 2.5   (the bias only chooses)
```

- Each row lists its 6 expert ids in ascending order, each weight in its expert's slot (the module's
  `topk(sorted=False)` leaves the order open). A kernel may round where the module does or keep float32 to the output.
- Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for a kernel that
  rounds at the module's points or at none. Logits lie between -88.53 and 108.00; selection scores between -1.36 and
  52.30 (-2.65e38 to -1.70e38 in `_deepbias`).

## Reference

`reference.py` is `DeepseekV4TopKRouter.forward` (lines 1088-1095, with `SqrtSoftplusActivation`,
`src/transformers/activations.py` lines 217-221) in float64, then the sort of each row's ids. Check: the Transformers
module built from `config.json` with the task's weight and bias, in float64, chose the reference's experts in every row
of both draws of eight cases (128 to 65536 tokens, every stress kind), weights within a relative 6.3e-16.

## Baseline

`baseline/kernel.py` is `DeepseekV4TopKRouter.forward` as Transformers runs it in bfloat16, with the weight and bias
passed in and the configuration as constants. It sorts each row's ids right after the top-k, whose order varies between
runs over 384 experts, and drops the logits. No production kernel in this repository computes the whole router (gate
product, scoring, biased top-6 and renormalization), so **the score is the speedup over this port**. Times (the
evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.079 | 0.163 | 0.259 | 0.418 | 0.734 | 1.417 | 2.049 | 2.676 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened; 128 to 65536 tokens (8 x 8192), 70 cases:
eight timed (the table; 4093 is the inventory point), the axis maximum checked with a collapsed router.

- Every residue of the token count modulo 32; in each power-of-two range from 128 up (the last ending at 65536), every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past a
  multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535; odd multiples of every power
  of two from 16 to 65536, those of 64 to 2048 both at 6144 tokens or fewer and at 63488 or more.
- Stresses, each in a small and a large case: saturated and tail rows (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536), selection scores of both signs (`_early`: 1477, 53273), the bias below -1.7e38
  (`_deepbias`: 1068, 65408), the last top-k layer's bias offset (`_highbias`: 487, 65280).

## Inputs

Drawn by `inputs.py`; figures are measured on both draws of every case (logits in float64).

- `hidden_states`: a post-attention RMS norm's output: normal rows, channels scaled by `exp(0.3 z)`, 8 outlier channels
  at 8 times the median scale and a shared mean, normalized and multiplied by a norm weight `0.30 exp(0.024 z)` (trained
  norms' medians). Token norms 25.2 to 25.7 (35.8 at most on subnormal rows), `|x|` at most 10.8125.
- `weight`: rows with the trained gates' shape statistics (from byte ranges of the checkpoint, MIT license), scaled so
  that a draw's median token has logits of mean -6.17 to -5.81 and standard deviation 1.99 to 2.03 across the experts
  (outside `_collapsed`).
- `e_score_correction_bias`: auxiliary-loss-free balancing learned on these inputs (800 steps of
  `0.001 sign(mean load - load)`), plus 7.5, the trained biases' median; in `_saturated` and `_deepbias` cases its 6th
  and 7th largest values are one float32 unit apart, every smaller one below them. From 4093 tokens up, outside
  `_collapsed` and `_saturated`, the busiest expert gets 1.11 to 1.54 times the mean load.
- Exact ids: a row is redrawn unless each chosen expert's lowest selection score (score minus tolerance plus bias,
  rounded to float32) exceeds each other expert's highest (score plus tolerance plus bias, rounded to float32); a
  score's tolerance is its largest change over the logit's interval (half a bfloat16 unit plus `2^-16` of the sum of
  `|hidden_states x weight|`) plus half a bfloat16 unit of the softplus (through the square root) and of the score.
  The implementations under Comparison stay within 0.96 of it (plus half a float32 unit) on every draw. The first pass
  redraws 17% to 28% of a draw's rows (none in `_deepbias`).
- The first and the last token are pinned (not in `_deepbias`, whose bias chooses experts 0 and 383): a drawn row, with
  no random numbers of its own, moved so that expert 0's logit (first token) or expert 383's (last) is 12; those
  experts are chosen in every draw, and `exp(12)` passes float16's range.
- `_saturated`: one token in 16 (at least 2) gets one expert's logit between 92 and 108 (`exp` overflows float32) or
  between 14 and 90 (across softplus's threshold); two tokens have all logits over -24 to -16 (scores 6.1e-6 to 3.4e-4);
  one token in 64 (at least 16) has all logits on bfloat16 values from -63 to -59 (scores 2.0e-14 to 1.6e-13: the 6
  largest biases choose, the weights follow the scores); one in 256 (at least 4), drawn last, has all logits on -88.5,
  -88 and -87.5, where softplus is subnormal (a row's 6 scores sum to 3.8e-19 to 6.0e-19, so the 1e-20 moves its weights
  by 1.6% to 2.6%).
- `_collapsed` raises one random expert's mean logit by 6.75: it gets 86.3% to 93.7% of the tokens at 65536 tokens.
  `_early` offsets the bias by minus a median token's 6th selection score (97.7% to 98.0% of the selection scores
  negative, the 6th chosen one in 46% to 48% of the rows); `_deepbias` maps the learned values to
  `-2^127 (1 + (max - value) / 2)`, so that every selection score equals its bias and the bias alone chooses experts 0,
  383 and four more for every token; `_highbias` by 48.5, the last top-k layer's trained median (selection scores 47.83
  to 52.30).

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `baseline_relative` with `k = 8` (default 2), no admitted
violation: each weight within 8 times the larger of the baseline's error there and the whole output's baseline-error
RMS (rows under 8 elements pool it), plus `2^-8` of the reference's magnitude, and a mean error within the bias test (z
at most `5 / sqrt(n)`, else at most 8 times the baseline's mean error plus 5 times the candidate's error RMS over
`sqrt(n)`). Why 8: the module rounds the logits, softplus, score, sum, quotient and product to bfloat16; an
implementation rounding elsewhere has an independent error of that size, and a row's largest weights err by up to two
bfloat16 units against a bound the typical weight sets.

Rule: correct implementations, the module's bfloat16 path or float32 throughout, stay below 0.8 of the bound and the z
threshold. On both draws of every case and 830 named fresh draws, float32 throughout (accumulation orders, split-K,
softplus's stable or threshold form, scaling before or after the renormalization or as a reciprocal), float32 logits
with the module's bfloat16 scores, bfloat16 logits then float32, and the module's path with split-K logits needed at
most 5.85 (0.74 of the bound; the need is the largest `(|error| - 2^-8 |reference|) / max(|baseline error|, RMS)`). The
baseline reads 46.0 to 48.8 dB SQNR on the scored draws, each of which rejects a 0.5% gain in every weight and the
first, middle or last token's weights scaled by 0.8. Other bfloat16 orders lean and are left out: the scaling before
the division fails the bias test on 1 of the fresh draws (65408 tokens, `_deepbias`), the quotient and product with
the sum kept in float32 on 4 of the 140 scored draws, a bfloat16 reciprocal `2.5 / sum` on 56.
