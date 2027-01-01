# LongCat-Flash MoE router, backward (bf16 hidden states, float32 weight, 768 experts, top-12, scale 6)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `longcat_flash` (`meituan-longcat/LongCat-Flash-Chat` at
  revision `f0b8e8d7380330f450ca1fde4ec56823a514584c`, `config.json`: `hidden_size` 6144, `n_routed_experts` 512,
  `zero_expert_num` 256 (`zero_expert_type` identity), `moe_topk` 12, `routed_scaling_factor` 6.0; no `router_bias`).
- Block: the router `LongcatFlashTopkRouter` (`model.layers.*.mlp.router`,
  `src/transformers/models/longcat_flash/modeling_longcat_flash.py` lines 130-155 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `LongcatFlashMoE`. In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) the router holds 1.13% of LongCat-Flash's training floor, 66% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 6144]` bfloat16; the classifier `weight [768, 6144]`, the buffer
  `e_score_correction_bias [768]` and `grad_topk_weights [T, 12]` (the gradient of the forward's `topk_weights`, each
  row in ascending expert id), float32.
- Outputs: `grad_hidden_states [T, 6144]` bfloat16 and `grad_weight [768, 6144]` float32 (each its input's dtype); no
  mutable state. With each token's 12 experts recomputed from the inputs as the forward chooses them (the 12 largest
  `p + e_score_correction_bias`, `p` the float32 softmax of the float32 logits over all 768 experts) and `g` the
  token's `grad_topk_weights` row:

```text
a[t, e]            = 6.0 * g_e at the 12 chosen experts, 0 at the other 756
grad_logits[t, e]  = p_e * (a_e - sum_j a_j p_j)        every one of the 768 logits
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- Experts 0-511 are routed and 512-767 zero-computation experts, treated alike. The choice gets no gradient;
  `e_score_correction_bias` is a buffer (`nn.Buffer`) that only enters it: the model does not train it by gradient,
  and it gets no gradient output. Nothing the forward saved is given (activation recomputation).
- Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for a kernel that
  recomputes the logits and probabilities in float32 as the module does. Logits lie between -72.5 and 250.1.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `LongcatFlashTopkRouter.forward` (lines 142-149) and
`get_topk_indices` (lines 151-155), the module's float32 casts made float64 and its softmax written as
`exp(x - max) / sum`; nothing is rounded. Check: Transformers' `LongcatFlashTopkRouter` in float64 (casts promoted),
differentiated with `torch.autograd.grad`, matched it within 1.72e-15 (`grad_hidden_states`) and 7.82e-15
(`grad_weight`) of each gradient's largest element on both draws of seven cases (128 to 65536 tokens, every stress
kind among them).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `LongcatFlashTopkRouter.forward` and
`get_topk_indices` as Transformers runs them, with the weight and bias passed in and the configuration as constants:
it recomputes the float32 logits, the softmax and the biased top-12, runs the softmax's backward and two float32 GEMMs
over all 768 experts, and rounds `grad_hidden_states` to bfloat16 once. No production kernel computes this backward,
so **the score is the speedup over this port**. Times (the evaluator's amortized cold-cache CUDA-graph timing,
MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.157 | 0.665 | 1.073 | 1.982 | 3.851 | 7.689 | 11.399 | 14.849 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128
to 65536 tokens (8 x 8192), 75 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case, 65536, has a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1,
  2 and 3 tokens past a multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535; odd
  multiples of every power of two from 16 to 65536, those of 32 to 2048 both between 4096 and 8192 and between 32768
  and 65536.
- Stresses, in a small and a large case each: saturated tokens (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536) and every selection score negative (`_negbias`: 1068, 65408).

## Inputs

Drawn by `inputs.py`; figures are measured on both draws of every case.

- `hidden_states`, `weight` and `e_score_correction_bias` as in the forward task: per-channel scaled hidden states
  with 8 outlier channels and a shared mean of norm 28; weight rows from the trained classifier's per-tensor
  statistics (no weight values in the task); the bias learned by auxiliary-loss-free balancing, plus noise of 1e-5 and
  two routed experts at -0.97.
- Exact choice, the forward's redraw rule: a row is redrawn unless each chosen selection score minus its tolerance
  `p (8e-4 r + 2^-20) + 2^-22 |c| + 1e-12` (`r` the token's hidden-state RMS) exceeds each unchosen one plus its own;
  in `_saturated` cases the bias noise is redrawn until the values ranked 8 to 13 lie 4 summed tolerances apart. The
  first pass redraws up to 5.80% of a draw's rows.
- `grad_topk_weights`: normal, root mean square `2^-21 sqrt(6144)` in a routed expert's slot and twice that in a
  zero-computation expert's (a token-mean loss without loss scaling), rows scaled by `exp(0.5 z)` with a shared
  component; a fair coin per draw scales the draw by `2^12` (a token-sum loss: 82 of the 150 scored draws, 20 of the
  32 from 32768 tokens up). One token in 8 is `2^-20` smaller and, drawn last, one in 64 (at least one) exactly zero.
  The first and the last token are never saturated, lowered, smaller or zero, and keep the plain row scale.
- `_saturated` cases move one token in 16 (at least 2) by the least-norm change that sets 2 to 4 random experts'
  logits to a largest logit drawn between 160 and 250 and up to 3 below it: `exp` overflows float32 unless the softmax
  subtracts the row maximum, while those experts share the mass; their gradient rows are `2^-8` smaller and divided by
  the hidden state's RMS. Two more tokens are lowered along the common row's direction (largest logit drawn between
  -60 and -50), so no constant shift keeps every row's exponentials within float32.
- `_collapsed` cases add `16 v` to every token and `(5, 5.5, 6, 6.5) / 16 v` to 4 random routed experts' rows: the
  busiest expert receives 82.4% to 92.6% of the tokens. `_negbias` subtracts 1.5 from the bias (every selection score
  negative, chosen ones down to -1.498).

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction: 2e-6` instead of `k = 2` with
none: each element within 8 times the larger of the baseline's error there and its row's error RMS, plus `2^-8` of the
reference's magnitude, but for at most `floor(2e-6 x elements)` elements (1 at 128 tokens, 805 at 65536, less than a
row) within 16 times that; the mean error unbiased against the baseline's. A row zero in both the reference and the
baseline takes the whole output's error RMS. Reason: the saturated tokens' logits near 200 carry float32 errors of
about `1e-2` in another accumulation order, and where a token's leading experts' terms nearly cancel, correct elements
exceed the baseline's error many times: the least accurate needed `k = 15.8` on 187 elements of one row (a fresh
65472-token `_saturated` draw), and `k = 4.72` at most in the cases without saturated tokens.

`grad_weight` uses `sqnr` with `min_db: 80` instead of `baseline_relative`: `20 log10(|y| / |a - y|) >= 80` over the
whole output, `y` the reference rounded to float32; a non-finite element fails. It sums every token's float32 logit
error through the softmax, which each accumulation order samples afresh: correct implementations need `k` up to 4672
against the baseline's per-element error.

Rule: correct implementations pass every draw with those margins, over both draws of every case and 1579 named fresh
draws, the `sqnr` floor at least 3 dB below the least accurate. They keep float32 up to each output's single rounding
but round elsewhere: the logits in other accumulation orders and channel splits (a running sum per logit, the weight
as three bfloat16 parts, a float64 product rounded once), the softmax in another form or online, `grad_logits` as
`p a - p sum(a p)`, either gradient from a float64 product rounded once, and `grad_weight` from token-block partial
products, per-token float32 atomics in token order or `grad_logits` as three bfloat16 parts. The least accurate, the
running sum per logit, reads 86.15 dB on `grad_weight` at the lowest (a fresh 198-token `_saturated` draw); the
baseline reads 102.2 dB or more on the scored draws. On every scored draw the bounds reject one token's
`grad_hidden_states` row zeroed and its term left out of `grad_weight` (60.2 dB at most), and one expert's
`grad_weight` row zeroed (65.5 dB at most). Logits, `grad_logits` or the weight rounded to bfloat16 are reduced
precision and fail every scored draw. Forming `grad_hidden_states` as two products subtracted,
`(p a) @ weight - sum(a p) (p @ weight)`, cancels where they nearly agree: it is not in the correct set and fails one
draw each of t20000 and t65536_collapsed.
