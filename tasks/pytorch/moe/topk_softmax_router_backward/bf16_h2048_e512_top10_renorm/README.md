# Qwen3-Next-80B-A3B MoE router, backward (bf16, hidden 2048, 512 experts, top-10, renormalized)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_next_80b_a3b`: `Qwen/Qwen3-Next-80B-A3B-Instruct`
  at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` (`hidden_size` 2048, `num_experts` 512,
  `num_experts_per_tok` 10, `norm_topk_prob` true).
- Block: the router `Qwen3NextTopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/qwen3_next/modeling_qwen3_next.py` lines 828-846 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.44% of the model's training floor, 72% of it in the
  backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 2048]`, the gate's `weight [512, 2048]` and `grad_topk_weights
  [T, 10]`, all bfloat16; `grad_topk_weights` is the gradient of the forward's `topk_weights`, each row in ascending
  expert id.
- Outputs: `grad_hidden_states [T, 2048]` and `grad_weight [512, 2048]`, bfloat16; no mutable state. With each
  token's 10 experts recomputed from the inputs (the choice gets no gradient), `w` their renormalized weights in
  float32 before the module's rounding and `g` the token's row of `grad_topk_weights`:

```text
grad_logits[t, e]  = w_e (g_e - sum_j g_j w_j) at the 10 chosen experts, 0 at the other 502
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- Nothing the forward saved is given: the task models training with activation recomputation. Input domain, held
  on every draw: each row's top 10 is unambiguous by the margin under Inputs, its 10th logit at most 80 below its
  largest, its largest weight at most `1 - 2^-16`, its chosen logits away from bfloat16 rounding midpoints, and
  every logit between -400 and 128.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `Qwen3NextTopKRouter.forward` (lines 837-846), the
renormalized weights written as the softmax over the chosen logits (the 502 others get an exactly zero gradient);
nothing is rounded. Check: Transformers' own module in float64 (its softmax's float32 `dtype`
promoted), differentiated with `.backward`, matched it within 1.7e-15 of each gradient's largest element on both
draws of five cases (128 to 4093 tokens, `_saturated` and `_collapsed` among them).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `Qwen3NextTopKRouter.forward` as
Transformers runs it: it recomputes the bfloat16 logits, the float32 softmax over all 512 experts, `torch.topk` and
the renormalization, runs the renormalization's and the softmax's backward (the latter over all 512 experts) in
float32, rounds `grad_logits` to bfloat16 (the logits' dtype) and runs two bfloat16 GEMMs. On ROCm `torch.topk`
lists equal values in a run-to-run order, which reorders the renormalization backward's float32 sums; the port lists
them by ascending expert id (every forward value unchanged) and is bitwise reproducible. No production kernel
computes this backward, so **the score is the speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 6144 | 12288 | 24576 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.187 | 0.284 | 0.311 | 0.342 | 0.480 | 0.764 | 0.953 | 1.316 | 1.681 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 60 cases.

- Nine performance cases (also checked): 128, 2048, 4093 (the inventory point), 6144, 12288, 24576, 32768, 49152 and
  64512 tokens. The largest checked case is the axis maximum, 65536, with a collapsed router.
- Across the cases: every residue of the token count modulo 32 and every residue modulo 4 in each power-of-two range
  from 128 to 65536; 1, 2 and 3 tokens past a multiple of 4096 (4097-4099 and 61441-61443); odd multiples of every
  power of two from 16 to 65536, those of 32 to 2048 both between 4128 and 6144 and between 63488 and 65504; and
  255, 3327, 6911, 13055, 28927 and 65535 (a last partial block of B - 1 tokens for every block of B = 4 to 256).
- Stresses: saturated rows (`_saturated`: 148, 8216 and 65500 tokens), a collapsed router (`_collapsed`: 409, 2731
  and 65536), persistent outlier channels (`_outliers`: 526 and 40976), and 16 times larger gradients on the last
  256 tokens (`_hardtail`: 65535).

## Inputs

All synthetic, drawn by `inputs.py`.

- `hidden_states`: normal, each channel scaled by `exp(0.145 z)`, unit mean square, plus a component of norm
  `0.35 sqrt(2048)` every token shares (the residual stream's mean direction after the norm). One token in 32 on
  average is a spike token, 8 times the median scale in 8 fixed channels (`_outliers` cases: on every token).
  `weight`: a common row plus per-expert rows with the trained router's column and row profile (byte ranges of the
  checkpoint's `mlp.gate.weight` and `post_attention_layernorm.weight` at the revision above, Apache-2.0; no weight
  values in the task), orthogonal to the mean direction, logits of standard deviation about 2 across the experts.
- In every case 16 tokens are steered onto fixed sets of 10 experts (one aligned block of 64 ids per token, ids
  480-511, 0-9 and 502-511, runs across 64, 128, 256 and 384, ids at block edges): their logits are lifted 1 to 4
  above every other one.
- Redraws: a row is redrawn unless each chosen logit minus its tolerance exceeds each other logit plus its own, pair
  by pair (half a bfloat16 unit at its magnitude plus `2^-16` times the sum of `|hidden_states x weight|`), so the
  choice is the same with the logits rounded to bfloat16 or not and in any accumulation order; and when a chosen
  logit lies within `2^-18` times that sum of a midpoint between two bfloat16 values (there the module's rounding,
  which moves every weight of the row, would follow the accumulation order), when its largest weight is within
  `2^-16` of 1, when its 10th logit lies more than 80 below its largest, or when a logit leaves [-400, 128].
- `grad_topk_weights`: normal, rows scaled by `exp(0.5 z)` with a shared component, root mean square `2^-21 sqrt(2048)`
  (a token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a token-sum loss): 65 of the
  120 scored draws, both magnitudes among the largest cases. One token in 8 on average is `2^-20` smaller and one in
  64 (at least one) exactly zero.
- `_saturated` cases lift one token in 32 to a largest logit targeted between 96 and 127 and lower another to one
  between -127 and -96 (the maxima span 244 or more on every scored draw); their `grad_topk_weights` rows are
  divided by 32 times the token's RMS. `_collapsed` cases make 4 random experts' rows read the mean direction with
  weights `(8, 9, 10, 11) / |mean|`: the busiest expert receives 96.09% to 99.97% of the tokens. `_hardtail`
  multiplies the last 256 tokens' rows by 16.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction: 3.1e-5`; `grad_weight` uses
`sqnr` with `min_db: 31`.

- `grad_hidden_states`: each element may differ from the reference by 8 times the larger of the baseline's error
  there and its row's RMS of that error (the whole output's for a row zero in both reference and baseline), plus
  `2^-8` of its value; `floor(3.1e-5 x 2048 T)` elements per case may exceed that (8
  at 128 tokens), each within 16 times its bound. Implementations that round elsewhere (logits kept in float32,
  `grad_logits` and the GEMMs in float32, sums over the chosen experts, another accumulation order, the reference
  in float32) exceed `k = 2` on single elements where the baseline's own row error happens to be small. Rule:
  `k = 8`, where their need is smallest, and twice the largest fraction they need (4 of the 262144 elements of a
  128-token draw, logits kept in float32) over both scored draws of every case and 5648 named fresh draws; their
  violating elements stay within 3.3 times the bound and, on the scored draws, their bias below its threshold.
  Logits rounded to float16 instead of bfloat16 are left out of that set: they fail 4 of those fresh draws (one of
  148 tokens, `_saturated`, with 59 elements over the bound; two of 409 and one of 2731 tokens, `_collapsed`).
- `grad_weight`: rows of experts no token chose are zero in the reference while autograd through the softmax over
  all 512 experts writes rounding residues there (about 1e-8 of a used row), and the row of an expert one token
  chose is one scalar times that token's hidden state, so a per-row bound would compare independent roundings. The
  floor is 3.1 dB below the least accurate correct implementation over the same draws: the baseline itself, 34.16 dB
  on a fresh 409-token `_collapsed` draw (37.2 dB or more on the scored draws), against the reference rounded to
  bfloat16.
