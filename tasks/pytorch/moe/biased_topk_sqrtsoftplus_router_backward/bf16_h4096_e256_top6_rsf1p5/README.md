# DeepSeek-V4-Flash MoE router, backward (bf16, hidden 4096, 256 experts, top-6, sqrt-softplus, routed scaling 1.5)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at
  revision `60d8d70770c6776ff598c94bb586a859a38244f1`, `config.json`: `hidden_size` 4096, `n_routed_experts` 256,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 1.5, `num_hash_layers` 3): 40 of its
  43 decoder layers route with this module, the first 3 by a token-id hash table.
- Block: the router `DeepseekV4TopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1077-1095 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; score function `softplus(x).sqrt()`, `src/transformers/activations.py`
  lines 217-221); this task is its vector-Jacobian product. In the Census v2 training inventory (MI355X, batch 1 x 4093
  tokens) the router holds 0.116% of the model's training floor, 78% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` and `weight [256, 4096]`, bfloat16; the buffer
  `e_score_correction_bias [256]`, float32; `grad_topk_weights [T, 6]`, bfloat16 (the forward's `topk_weights` gradient,
  each row in ascending expert id).
- Outputs: `grad_hidden_states [T, 4096]` and `grad_weight [256, 4096]`, bfloat16; no mutable state. With each token's 6
  experts recomputed from the inputs (the choice gets no gradient), `x` their logits, `s = sqrt(softplus(x))` their
  scores, `D = sum(s) + 1e-20` and `g` the token's `grad_topk_weights` row:

```text
grad_s[t, e]       = 1.5 / D * (g_e - sum_j g_j s_j / D)
grad_logits[t, e]  = grad_s[t, e] * sigmoid(x_e) / (2 s_e)   at the 6 chosen experts (sigmoid taken as 1 above
                     x = 20, where softplus is the identity), 0 elsewhere
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- The module runs the forward and its autograd backward in bfloat16 (the bias added in float32); a kernel may keep any
  step in float32 up to each output's rounding, or round where the module does. `e_score_correction_bias` is a buffer
  (`nn.Buffer`) that only enters the discrete choice: the model does not train it by gradient, and it gets no gradient
  output. Nothing the forward saved is given (activation recomputation).
- Input domain, held on every draw: each row's choice is unambiguous by the margin under Inputs; the logits (float64
  from the bfloat16 inputs) lie between -63.1 and 108.1.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV4TopKRouter.forward` (lines 1088-1095), the
token rows in chunks of 32768; nothing is rounded. Check: Transformers' `DeepseekV4TopKRouter`, built from the model's
`config.json`, run in float64 with the task's weight and bias and differentiated by autograd, matched it within 6.5e-16
(`grad_hidden_states`) and 1.6e-14 (`grad_weight`) of each gradient's largest element on both draws of eight cases (131
to 65536 tokens, every stress kind among them).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `DeepseekV4TopKRouter.forward` as Transformers
runs it: it recomputes the bfloat16 logits, softplus and square root of all 256 experts, the top-6 and the
renormalization, runs their backward in bfloat16 and the two GEMMs on bfloat16 operands; it returns no forward output.
No production kernel computes this backward, so **the score is the speedup over this port**. Times (the evaluator's
amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 1536 | 4093 | 6144 | 12288 | 24576 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.118 | 0.159 | 0.225 | 0.246 | 0.344 | 0.504 | 0.864 | 1.122 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128 to
65536 tokens (8 x 8192), 72 cases.

- Eight timed cases (the table, plain draws; 4093 is the inventory point); the largest checked case, 65536, has a
  collapsed router.
- Across the cases: every residue modulo 32; in each power-of-two range from 128 (the last ending at 65536) every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1-3 tokens past multiples of
  512 to 4096, short (513 to 16387) and near the maximum (53251, 57346, 61441); 65535; 31 past a multiple of 2048 (2079,
  63519); odd multiples (three times and up) of 64 to 2048 from 192 to 6144, and of 32 to 2048 from 4128 to 6144 and
  from 63488 to 65504.
- Stresses, in every power-of-two range: `_saturated`, `_early` (selection scores of both signs), `_highbias` and
  `_deepbias` (a bias below -1.7e38); a collapsed router (`_collapsed`) at 768, 63488 and 65536.

## Inputs

All drawn by `inputs.py`; figures are measured in float64 on both draws of every case.

- `hidden_states`, `weight` and `e_score_correction_bias` as in the forward: post-norm hidden states (per-channel
  scales, 8 outlier channels, a shared mean, a norm weight `0.43 exp(0.031 z)` from the MIT-licensed checkpoint's
  statistics), gate rows with the trained gates' shape statistics and logits about -6 +- 2, and the bias learned by
  auxiliary-loss-free balancing plus 11.1 (from 4093 tokens the busiest expert receives 1.09 to 1.38 times the mean load
  outside the stress cases). `_early` cases put a median token's 6th selection score at 0, `_highbias` cases add 27.5
  and `_deepbias` cases map the learned values to `-2^127 (1 + (max - value) / 2)`, where the bias alone chooses the
  same 6 experts for every token, experts 0 and 255 among them; `_collapsed` cases raise four experts' mean logits. The
  first token has a logit of 8 at expert 0 and the last one at expert 255 (outside `_deepbias`), so the first and last
  rows of `grad_weight` get a token in every draw.
- Exact choice, the forward's rule: a row is redrawn unless, for every chosen and unchosen expert, the chosen one's
  score minus its tolerance plus its bias, rounded to float32, exceeds the unchosen one's score plus its tolerance plus
  its bias, rounded to float32; a score's tolerance covers the module's bfloat16 roundings of the logit, the softplus
  and the score and any float32 accumulation order. A `_deepbias` row is also redrawn while its largest chosen score
  exceeds 0.6 of the 6 chosen scores' sum (the bias chooses whatever the scores). The first pass redraws 10.1% to 26.0%
  of a draw's rows outside `_deepbias`.
- `_saturated` tokens: one in 16 raises two experts, one to 92-108 and one to 14-90, which share its weight; two tokens
  have 256 logits on bfloat16 values from -24 to -16; one in 64 (at least 16) has logits on bfloat16 values from -63 to
  -59 at the 6 experts with the largest biases. In `_saturated` and `_deepbias` cases the 6th and 7th largest biases are
  one float32 unit apart.
- `grad_topk_weights`: normal, rows scaled by `exp(0.5 z)` with a shared component, root mean square `2^-21 sqrt(4096)`
  (a token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a token-sum loss: 69 of the 144
  draws, 15 of the 34 from 32768 tokens); saturated rows 16 and exponential-tail rows 2 times larger. One token in 8 on
  average is `2^-20` smaller and one in 64 (at least one) exactly zero. A row is redrawn, its scale kept, while some
  chosen expert's `g_e - sum_j g_j s_j / D` lies within `1e-3` of the row's root mean square. Edge rows: the first and
  the last token's rows are raised where needed so that each gives `grad_hidden_states` at least `2^-6` of the energy of
  the other rows, and each other token of the last min(127, T // 4) at least `2^-12`; built, `2^-20` and zero rows are
  drawn among the tokens before them.

## Comparison

Both outputs use `sqnr`: `20 log10(|y| / |a - y|) >= min_db` over the whole output, `y` the reference rounded to
bfloat16; a non-finite element fails. `grad_hidden_states` needs 34 dB and `grad_weight` 36 dB. Not per element: the
module runs its backward in bfloat16, so its error in a token's row, or in an expert's row summed over few tokens, is a
sample of a few roundings, and correct implementations that round at other points needed `k` over 50
(`grad_hidden_states`) and over 4000 (`grad_weight`) at single elements. Rule: each floor at least 3 dB below the least
accurate correct implementation over both draws of every case and 2498 fresh draws (1500 of them of the module and
another bfloat16 order only). Measured: implementations that keep float32 where the module rounds or round at other
points (float32 throughout, the module's bfloat16 forward with a float32 backward, `grad_logits` rounded to bfloat16 for
bfloat16 products, the token reduction in blocks of 64 or 1024 tokens, another bfloat16 order of the chain) read at
least 37.30 dB (`grad_hidden_states`) and 39.07 dB (`grad_weight`), the module itself at these minima; the baseline
reads at least 39.60 and 40.70 dB on the scored draws. The edge rows keep row and tail defects visible: zeroing the
first or the last token's row, or leaving out any tail of the last 64- to 256-token tile or 32 rows of the last
128-token tile, a 1- to 7-token tail past a multiple of 512 to 4096 tokens or of a four-token step, or the last odd
block of 64 to 2048 tokens (the reference without those tokens, rounded once), reads at most 22.0 dB on either output on
every scored draw.
