# MoE router of MiniMax-M2.7, backward (bf16 hidden states, float32 weight, hidden 3072, 256 experts, top-8, no epsilon)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`): `config.json` gives `hidden_size` 3072, `num_local_experts` 256 and
  `num_experts_per_tok` 8; each of its 62 decoder layers has an MoE block. `router_jitter_noise` keeps its default 0.
- Block: `MiniMaxM2TopKRouter` (`src/transformers/models/minimax_m2/modeling_minimax_m2.py` lines 46-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `MiniMaxM2SparseMoeBlock`
  (lines 107-124), which owns the `e_score_correction_bias` buffer and passes it to the router's forward.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.48% of the model's training
  floor, 73% of it in the backward. This is the vector-Jacobian product of the `biased_grouped_topk_router` forward
  (one group, nothing added to the sum, float32 gate weight and bias); the routed experts' backward returns the
  gradient of the routing weights, which this task takes.

## Interface

```text
recomputed:  logits = hidden_states @ weight.T (float32), s = sigmoid(logits), c = s + e_score_correction_bias,
             S = the 8 experts with the largest c,  D = sum(s[S]),  w = s[S] / D
grad_logits[t, S]     = (g - sum(g * w)) / D * s * (1 - s)     g = grad_topk_weights[t]; 0 at the other 248 experts
grad_hidden_states[t] = grad_logits[t] @ weight;    grad_weight = sum over t of grad_logits[t]^T hidden_states[t]
```

- Inputs (T = `n_tokens`, 128 to 65536): the forward's `hidden_states [T, 3072]` bfloat16, `weight [256, 3072]`
  float32 and `e_score_correction_bias [256]` float32, and `grad_topk_weights [T, 8]` float32, the gradient of the
  forward's `topk_weights` in its order (each row in ascending expert id). Nothing the forward saved is given: an
  implementation recomputes the logits and the choice.
- Outputs: `grad_hidden_states [T, 3072]` bfloat16 and `grad_weight [256, 3072]` float32. The choice of experts gets
  no gradient, nor does the correction bias, a buffer (`nn.Buffer`) that enters only the choice.
- How a kernel computes it is free (the logits in any accumulation order, `grad_logits` dense or 8 per token, the
  products dense or gathered, atomics included). The inputs keep every token's choice clear of float32 rounding
  (Inputs). Logits lie within +-120.01 and chosen ones at -88.08 or above; a chosen expert's float32 sigmoid below the
  normal range (the `_saturated` cases' -88 token) must be kept, not flushed to zero.

## Reference

`reference.py` takes `torch.autograd.grad` through `MiniMaxM2TopKRouter.forward` (lines 54-64) in float64, in chunks
of 32768 tokens, with the choice under `no_grad` and the sort by expert id; nothing is rounded. Check: the pinned
class, given the task's weight and bias, run in float64 with its float32 cast promoted and differentiated with
`.backward(grad_topk_weights)` after the sort, agrees with it to 8.1e-16 (`grad_hidden_states`) and 1.3e-14
(`grad_weight`) of each output's largest element on both draws of every case.

## Baseline

`baseline/kernel.py` is `MiniMaxM2TopKRouter.forward` as Transformers runs it, with the weight and bias passed in;
`run()` sorts each row's (id, weight) pairs by id and takes `torch.autograd.grad` of the hidden states and the weight
given `grad_topk_weights`. It recomputes the float32 gate product
over all 256 experts, the sigmoid, the top-8 and the renormalization, then runs autograd's backward in float32 (the
division's, the gather's and the sigmoid's, `grad_logits` dense over 256 experts, two float32 GEMMs) and casts
`grad_hidden_states` to bfloat16. No production kernel in this repository computes this backward, so the baseline is
PyTorch and **the score is the speedup over this module.** The Transformers class, differentiated with `.backward()`,
returns bitwise its gradients on every scored draw. Measured times (the evaluator's amortized cold-cache CUDA-graph
timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.139 | 0.140 | 0.217 | 0.326 | 0.519 | 0.887 | 1.65 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened: 1 x 128 to 8 x 8192. Seven timed
cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768. 64 more are correctness-only, up to the axis
maximum, 65536 tokens with a collapsed router (checked first). Across the 71 cases:

- every residue of the token count modulo 32, and in each power-of-two bucket from 128 up (the last ending at 65536)
  every residue modulo 4 and a case whose last 128-token tile holds 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- counts 1, 2 and 3 past a multiple of 4096 (so also of 512, 1024 and 2048), short (4097, 8194, 20483) and large
  (57345, 61442, 53251), and 513, 1026 and 2051; 31 past a multiple of 2048 (2079, 63519); odd multiples of every
  power of two from 16 to 65536, those of 32 to 2048 both in 4096-8191 and in 32768-65536; 65535;
- each stress kind of Inputs (`_saturated`, `_collapsed`, `_negbias`, `_posbias`) in every power-of-two bucket.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw. Figures are over both scored draws of every case, logits in
float64; "ordinary" tokens exclude the `_saturated` stress tokens.

- `hidden_states` (the post-attention RMS norm's output: normal, channels scaled by `exp(0.5 z)`, 8 outlier channels
  at 16 times the median scale, unit mean square, plus a mean `m` of norm 20), `weight` (the config's
  `initializer_range` 0.02, as the checkpoint's license is not Apache-2.0 or MIT, with a component along `m` that
  sets every logit to about -3) and `e_score_correction_bias` (auxiliary-loss-free balancing of this router plus
  noise of 0.002, -0.36 to 0.24) are drawn as in the forward task. Ordinary logits stay within 12.37 in magnitude.
- A token is redrawn, up to 100 times, when its choice is not clear: each chosen selection score minus its tolerance
  must exceed every other expert's plus its own, the tolerance being `sigmoid'(x) x 4e-4 x` the hidden state's RMS
  `+ 2e-6 + 2^-22 |c|`. Correct float32 logits use at most 13.3% of it. The first token's choice always holds expert 0
  and the last token's expert 255 (a token whose choice holds it is swapped in, or a row drawn anew if none does).
- `_saturated`: one token in 16 (at least 2) has 1 or 2 random experts' logits moved to between 90 and 120 (chosen on
  every scored draw, with a float32 score of exactly 1, so no gradient) and 2 others' to between -120 and -90 by the
  least-norm change of its hidden state; its `grad_topk_weights` row is divided by its hidden state's RMS. Three more
  tokens are the least-norm hidden states whose 256 logits all equal -25, -50 and -88 (within 0.08), routed by the
  bias alone: their chosen scores, about 1e-11, 2e-22 and (below float32's normal range) 6e-39, give weights of about
  1/8 each; their gradient rows are 2^-8 smaller. Logits reach -120.003 and 120.006.
- `_collapsed`: every token carries a component along a direction 4 random experts' rows read, raising their logits
  by 6 to 9: the busiest expert is in every token's top 8. `_negbias` lowers the bias by 2 (every selection score
  negative; each draw's lowest chosen one at -1.820 to -1.764); `_posbias` raises it by 8 (selection scores 7.69 to
  9.09).
- `grad_topk_weights` stands for `grad_out . expert_output`: normal with a component shared by a token's 8 values
  (correlation 1/3), each token scaled by `exp(0.5 z)`; RMS 2^-15.2 (a token-mean loss, bfloat16 training without
  loss scaling) or 2^-3.2 (a token-sum loss) by a fair coin per draw (token-sum in 72 of the 142 scored draws, 16 of
  the 32 from 32768 tokens up). One token in 8 is a further 2^-20 smaller (a confidently predicted token), and
  max(2, n_tokens // 1024) tokens are exactly zero (left out of the loss); none of either is the first token or among
  the last 256 (the last half below 512 tokens). In token-mean draws every `grad_logits` value lies below float16's
  normal range (at most 3.2e-5); token-sum draws reach 0.156.

## Comparison

- `grad_weight` uses `sqnr` with a minimum of 109 dB instead of `baseline_relative`: the norm of the error against the
  reference rounded to float32 must stay below 10^(-109/20) of the reference's norm, and a non-finite element fails.
  Its error is the logits' float32 accumulation error carried through the sigmoid's derivative and the
  renormalization, plus the float32 sums over the tokens, so implementations that sum in other orders need up to 380
  times the baseline's error (or its row's RMS) per element, and at `k = 8` up to 2.5% of the elements admitted, more
  than six experts' rows. Correct implementations (accumulation orders down to one running float32 sum per logit,
  sums split over the channels, the weight split into three bfloat16 parts, `grad_logits` dense or gathered, the
  weight gradient summed in token chunks, by float32 atomics per (token, expert) pair or from three bfloat16 parts of
  `grad_logits`) read 113.21 dB or more on both scored draws of every case and 3542 fresh draws; the floor is 4.21 dB
  below. They read least in the smallest `_saturated` cases, whose small-score tokens pass their logits' accumulation
  error whole into their gradients. A uniform 1% gain reads 40.0 dB, the first expert's row zeroed or the last one's
  scaled by 0.8 at most 60.5 dB, and the last token left out at most 54.5 dB, so each fails every case.
