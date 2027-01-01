# DeepSeek-V4-Pro MoE router, backward (bf16, hidden 7168, 384 experts, top-6, sqrt-softplus, routed scaling 2.5)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at
  revision `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `n_routed_experts` 384,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 2.5; 58 of its 61 layers use this
  router, the first 3 a token-id hash table).
- Block: `DeepseekV4TopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1077-1095 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.093% of the training floor, 78% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and `weight [384, 7168]`, bfloat16; the buffer
  `e_score_correction_bias [384]`, float32; `grad_topk_weights [T, 6]`, bfloat16 (the gradient of the forward's
  `topk_weights`, each row in ascending expert id). Outputs: `grad_hidden_states [T, 7168]` and
  `grad_weight [384, 7168]`, bfloat16; no mutable state. With each token's 6 experts recomputed from the inputs (the
  choice gets no gradient), `x` their logits, `s = sqrt(softplus(x))`, `D = sum(s) + 1e-20`, `g` the token's row:

```text
grad_logits[t, e]  = 2.5 / D * (g_e - sum_j g_j s_j / D) * sigmoid(x_e) / (2 s_e)   at the 6 chosen experts
                     (sigmoid taken as 1 above softplus's threshold of 20), 0 at the other 378
grad_hidden_states = grad_logits @ weight;     grad_weight = grad_logits^T @ hidden_states
```

- The module runs forward and backward in bfloat16; a kernel may round where it does or keep float32 to the outputs.
  `e_score_correction_bias` is a buffer (`nn.Buffer`) that only enters the choice: the model does not train it by
  gradient, and it gets no gradient output. Nothing the forward saved is given.
- Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for a kernel that
  rounds at the module's points or at none. Logits lie between -88.53 and 108.02.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV4TopKRouter.forward` (lines 1088-1095, with
`SqrtSoftplusActivation`, `src/transformers/activations.py` lines 217-221). Check: the Transformers module in float64,
differentiated with `.backward`, matched it within 5.4e-16 (`grad_hidden_states`) and 5.6e-15 (`grad_weight`) of each
gradient's largest element on both draws of eight cases (128 to 65536 tokens, every stress kind), and left the
correction bias without a gradient.

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `DeepseekV4TopKRouter.forward` as
Transformers runs it in bfloat16 (the bfloat16 logits, scores, top-6 and renormalization recomputed, their backward and
two bfloat16 GEMMs), each row's ids sorted right after the top-k (the order of `grad_topk_weights`). No production
kernel computes this backward, so **the score is the speedup over this port**. Times (the evaluator's amortized
cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.144 | 0.270 | 0.439 | 0.674 | 1.106 | 2.035 | 2.953 | 3.886 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened; 128 to 65536 tokens (8 x 8192), 75
cases: eight timed (the table; 4093 is the inventory point), the largest checked case the axis maximum with a
collapsed router.

- Every residue of the token count modulo 32; in each power-of-two range from 128 up (the last ending at 65536), every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past a
  multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535; odd multiples of every power
  of two from 16 to 65536, those of 64 to 2048 both at 6144 tokens or fewer and at 63488 or more, and those of 32 to
  2048 between 4096 and 8192.
- Stresses, each in a small and a large case: saturated and tail rows (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536), selection scores of both signs (`_early`: 1477, 53273), the bias below -1.7e38
  (`_deepbias`: 1068, 65408), the last top-k layer's bias offset (`_highbias`: 487, 65280).

## Inputs

Drawn by `inputs.py`; figures are measured on both draws of every case (logits in float64).

- `hidden_states`, `weight` and `e_score_correction_bias` as in this router's forward task (RMS-norm outputs with
  channel scales, outlier channels and a shared mean; gate rows with the checkpoint's shape statistics, MIT license):
  token norms 25.1 to 25.7 (35.8 at most on subnormal rows), `|x|` at most 10.5; a draw's median token's logits have
  mean -6.12 to -5.84 and standard deviation 1.99 to 2.03 outside `_collapsed`; the bias is learned by
  auxiliary-loss-free balancing plus 7.5 (from 4093 tokens up, outside `_collapsed` and `_saturated`, the busiest expert
  gets 1.12 to 1.54 times the mean load).
- Exact ids: a row is redrawn unless each chosen expert's lowest selection score (score minus tolerance plus bias,
  rounded to float32) exceeds each other expert's highest (score plus tolerance plus bias, rounded to float32); a
  score's tolerance is its largest change over the logit's interval (half a bfloat16 unit plus `2^-16` of the sum of
  `|hidden_states x weight|`) plus half a bfloat16 unit of the softplus (through the square root) and of the score.
  The first pass redraws 11% to 29% of a draw's rows (none in `_deepbias`). In `_saturated` and `_deepbias` cases the
  6th and 7th largest biases are one float32 unit apart, every smaller one below them.
- The first and the last token are pinned (not in `_deepbias`, whose bias chooses experts 0 and 383): a drawn row moved
  so that expert 0's logit (first token) or expert 383's (last) is 12, so the first and last rows of `grad_weight` get a
  token.
- `grad_topk_weights`: normal, rows scaled by `exp(0.5 z)` with a shared component, root mean square `2^-21 sqrt(7168)`
  (a token-mean loss) or, by a coin per draw, `2^12` times that (a token-sum loss: 72 of the 150 scored draws, 14 of the
  32 from 32768 tokens up). One token in 8 on average is `2^-20` smaller, one in 64 (at least one) exactly zero, never a
  pinned or constructed token. A pinned token's row is 0 but `0.5 sqrt(T)` times the root mean square at its pinned
  expert's slot and `-0.25 sqrt(T)` times it at the row's other end.
- `_saturated`: one token in 16 (at least 2) gets one expert's logit between 92 and 108 (`exp` overflows float32) and
  another's between 14 and 90 (across softplus's threshold), and a gradient row 16 times larger; two tokens have all
  logits over -24 to -16 (scores 6.1e-6 to 3.4e-4; rows 2 times larger); one token in 64 (at least 16) has all logits on
  bfloat16 values from -63 to -59 (scores 2.0e-14 to 1.6e-13: the 6 largest biases choose); one in 256 (at least 4),
  drawn after every other input, has all logits on -88.5, -88 and -87.5, where softplus and sigmoid are subnormal
  (scores 5.9e-20 to 1.1e-19).
- `_collapsed` raises four experts' mean logits by 6 to 7.5 (the busiest gets 92.0% to 93.9% of 65536 tokens); `_early`
  offsets the bias by minus a median token's 6th selection score (97.7% to 97.9% of the selection scores negative, the
  6th chosen one in 45% to 48% of the rows); `_deepbias` maps the learned values to `-2^127 (1 + (max - value) / 2)`
  (the bias alone chooses); `_highbias` by 48.5, the last top-k layer's trained median (47.93 to 52.26).

## Comparison

Both outputs use `sqnr` against the reference rounded to bfloat16 instead of the default `baseline_relative`: at least
34.5 dB for `grad_hidden_states` and 35.5 dB for `grad_weight`. The module runs its whole backward in bfloat16: an
implementation rounding elsewhere has an independent error of its size, while the per-element bound scales from the
baseline's error per row (6 weight rows in a row of `grad_hidden_states`, the few tokens an expert got in one of
`grad_weight`). Correct implementations needed `k` up to 73.0 (`grad_hidden_states`) and 1869 (`grad_weight`) there,
past its limit of 8.

Rule: at least 3 dB below the least accurate correct implementation over both draws of every case and 1260 named fresh
draws of every stress kind. Those measured keep float32 throughout (accumulation orders, `grad_hidden_states` gathered
over the 6 experts, `grad_weight` in 4096-token float32 partials or per-pair float32 atomics) or round where the module
does: its top-k order, its forward roundings with a float32 backward (with or without bfloat16 products), float32
`grad_logits` rounded for bfloat16 products, and the module's bfloat16 arithmetic in another order. The least accurate,
that last one, read 38.13 dB (`grad_hidden_states`, a fresh 1068-token `_deepbias` draw) and 39.04 dB (`grad_weight`,
a fresh 198-token `_saturated` draw) at the lowest; the baseline reads 41.0 dB or more on the scored draws. Without
the last token's contribution, either output reads at most 19.9 dB on every scored draw.
