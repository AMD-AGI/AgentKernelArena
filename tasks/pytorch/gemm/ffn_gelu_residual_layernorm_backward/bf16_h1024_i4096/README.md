# Backward of the BGE encoders' feed-forward block (bf16, hidden 1024, 4096 GELU units, residual LayerNorm)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `bge_large_en_v1_5` (`BAAI/bge-large-en-v1.5` at
  revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`), `bge_m3` (`BAAI/bge-m3` at
  `5617a9f61b028005a4858fdac845db406aefb181`) and `bge_reranker_v2_m3` (`BAAI/bge-reranker-v2-m3` at
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`): hidden size 1024, 4096 units, `hidden_act` "gelu", `layer_norm_eps`
  1e-12 (BGE-large-en-v1.5) or 1e-5 (the other two). Their dropout (`hidden_dropout_prob` 0.1) is taken as 0, the
  Census's training semantics.
- Blocks `BertIntermediate` (lines 327-339) and `BertOutput` (lines 342-353) of
  `src/transformers/models/bert/modeling_bert.py`, composed by `BertLayer.feed_forward_chunk` (lines 416-419), and
  `XLMRobertaIntermediate` (lines 372-384) and `XLMRobertaOutput` (lines 387-398) of
  `src/transformers/models/xlm_roberta/modeling_xlm_roberta.py`, composed by `XLMRobertaLayer.feed_forward_chunk`
  (lines 461-464), at huggingface/transformers `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is their
  vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 32 x 512 tokens) the two blocks hold 60.8% of BGE-large-en-v1.5's
  training floor, 60.4% of BGE-M3's and 60.6% of BGE-reranker-v2-m3's, 65.8% of it in the backward.

## Interface

```text
forward:  pre = x @ w_up^T + b_up,  h = gelu(pre),  y = h @ w_down^T + b_down + x
          xhat = (y - mean(y)) * r,  r = 1 / sqrt(var(y) + epsilon),  out = xhat * layer_norm_weight + layer_norm_bias
inputs:   x [n_tokens, 1024], w_up [4096, 1024], b_up [4096], w_down [1024, 4096], b_down [1024],
          layer_norm_weight [1024], layer_norm_bias [1024], epsilon (float32 scalar), grad_out [n_tokens, 1024]
outputs:  grad_layer_norm_weight = sum_t grad_out * xhat,   grad_layer_norm_bias = sum_t grad_out
          g = grad_out * layer_norm_weight,   grad_y = r * (g - mean(g) - xhat * mean(g * xhat))
          grad_w_down = grad_y^T @ h,   grad_b_down = sum_t grad_y
          grad_pre = (grad_y @ w_down) * gelu'(pre),   grad_w_up = grad_pre^T @ x,   grad_b_up = sum_t grad_pre
          grad_x = grad_pre @ w_up + grad_y
```

GELU is the exact erf form; the LayerNorm runs over each token's 1024 channels with the biased variance. The inputs
are the forward operator `ffn_gelu_residual_layernorm`'s and `grad_out`; nothing the forward saved is given. All
tensors are bfloat16, each gradient in its parameter's shape. `epsilon` is the model's `layer_norm_eps`: 1e-12 by
default, 1e-5 in the cases that say so; these two values are the domain (`inputs.py` refuses any other). No state;
`n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through the forward in float64, 16384 tokens at a time, with nothing rounded
(GELU as `pre * erfc(-pre / sqrt(2)) / 2`). Checked against the float64 `.backward()` of Transformers' modules, both
pairs, with the case's epsilon: within 1.5e-14 of each gradient's largest value on both scored draws of every case.

## Baseline

`baseline/kernel.py` recomputes the forward of `BertLayer.feed_forward_chunk` and takes `torch.autograd.grad` through
it (source and changes in `task.yaml`). No production kernel computes this backward at the block's granularity, so
the port is the baseline and **the score is the speedup over it**. Every forward step it recomputes is one the
backward reads: `pre` (for `gelu'`), `h` (for `grad_w_down`), `y` and the LayerNorm's mean and `r` (whose kernel also
writes the LayerNorm's output). Its GEMM outputs and elementwise steps round to bfloat16, and `grad_x` is the bfloat16
sum of its two paths. Its outputs are bitwise those of both bfloat16 modules' `.backward()` and bitwise repeatable.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.130 ms |
| 512 | 0.188 ms |
| 2048 | 0.300 ms |
| 4096 | 0.400 ms |
| 8192 | 0.688 ms |
| 16384 | 1.12 ms |
| 32768 | 2.05 ms |

## Workloads

`n_tokens` is a training micro-batch flattened (1-64 sequences of 128-512 tokens for BGE-large-en-v1.5, up to 8192 for
BGE-M3), from 128 to 32768 tokens. The 57 cases:

- Seven timed cases at the default epsilon: 128, 512, 2048, 4096, 8192, 16384 (32 x 512) and 32768 tokens.
- 50 correctness-only cases: every residue of the token count modulo 32; every residue modulo 4 in each power-of-two
  bucket from 1024 up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768, and of each
  from 32 to 2048 in [4096, 8192) and [16384, 32768] (the weight gradients sum over the tokens); one past 128, 5 past
  8192, one short of 144 and 256, tails past half a 128- and a 256-token tile. At the largest sizes the count ends 1, 3,
  31 and 255 rows past a multiple of 256 (32513, 32515, 30751, 32767): a long input's last 64-, 128- or 256-row tile
  holds 1, 3, 31, 63, 127 or 255 rows.
- Seven take epsilon 1e-5: 134, 777, 1514, 2093, 6166, 12315 and 32514 tokens. In `t32513_hardtail` the last 64 rows
  of `grad_out` are 4 times larger.

The largest timed and checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics are in float64 from the bfloat16 inputs, over the 114 scored draws.

- 4 random outlier channels per draw, shared by every parameter. `x` stands for the attention block's output
  LayerNorm: a synthetic residual stream (normal, channels scaled by `exp(0.25 z)`; one token in 16 a marker of norm 12
  over the outlier channels) normalized per token, scaled by a weight of mean 0.9 and shifted by a bias of standard
  deviation 0.12 (0.25 to 1 in magnitude in the outlier channels).
- Weight scales follow per-tensor summary statistics of BGE-large-en-v1.5's trained checkpoint (MIT) at the pinned
  revision (no weight values are in the task): standard deviations 0.036 for `w_up` and 0.034 for `w_down` (32 units
  with weights of magnitude 0.25 to 2 into each outlier channel); `b_up` mean -0.062, standard deviation 0.03;
  `layer_norm_weight` mean 0.86, standard deviation 0.05 (0.05 to 0.6 in the outlier channels); `layer_norm_bias`
  standard deviation 0.06 (0.4 to 1.9 in magnitude there). `b_down` is `-w_down @ gelu(b_up)` rounded to bfloat16.
- 8 detector rows of `w_up` (norm 4.5) read the mean of `x` at about -4 (normal, standard deviation 1); spike tokens
  (one in 128) lie along one, alternating signs: their pre-activation passes 98.7 and -104.7 in every draw.
- Flat tokens (one in 512, at least 2, and the second-to-last token) have a small `x` that puts `y`'s variance near
  2^-17, 2^-16 or 2^-15 (7.58e-6 to 3.08e-5): there `r` is 13% to 35% lower at epsilon 1e-5 than at 1e-12.
- `grad_out`: standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling) or, on a fair coin
  per draw, 2^-8 (a token-sum loss; 57 of the 114 scored draws, 14 of the 28 from 16384 tokens up). Spike tokens' rows
  are 2^-8 times that, flat tokens' 2^-9 (their `r` is 156 to 364), one token in 8 is 2^-20 times smaller (a
  confidently predicted token) and, drawn last, one in 16 is exactly zero (outside the loss). The last 64 tokens are
  ordinary, but for the second-to-last.
- Ordinary tokens: pre-activations of standard deviation 1.11 to 1.16 per draw, 22.8% to 24.2% positive and 12.6%
  to 13.9% between -6 and -2; `y`'s per-token variance 0.869 to 80.4.

## Comparison

The baseline's SQNR against the bf16-rounded reference is 47.9 to 52.9 dB per output on the scored draws (48.3 to 48.5
for `grad_w_down`; `grad_layer_norm_bias` 80.3 dB or exact). A correct implementation that rounds at other points errs
as much at other elements, so `k = 2` with no violation rejects it. Such implementations ran on the 114 scored and
1534 other draws: fused epilogues that keep `pre`, `y`, the LayerNorm backward and `grad_pre` in float32 and round
`h`, `grad_y` and `grad_pre` once for the GEMMs (also with `y` rounded to bfloat16, `grad_x`'s residual term in
bfloat16, or weight gradients summed over 4096-token chunks), every step in float32, and the module's roundings with
float32 GEMMs in another layout. None fails a bound below on any draw. The rule: the smallest `k` at which a fraction
of at most about 2e-5, below one `grad_x` token row at 32768 tokens, keeps each within the bound with its errors
doubled (at most half of the admitted elements exceed `k`, no other element needs more than `k / 2`).

- `grad_x`: `k = 8`, `max_violation_fraction = 2e-5` (2 elements at 128 tokens, 671 at 32768). No `k` up to 8 meets
  the rule on every draw: at `k = 8` the largest element is 0.93 of the bound, and on all but 4 draws (128 to 190
  tokens) no element past the admitted ones needs more than `k / 2` (on those up to 10 more need 4.0 to 4.85). A larger
  fraction would admit a token row scaled by 0.8 at 32768 tokens (at least 876 of its elements exceed the bound).
- `grad_w_up`: `k = 8`, `max_violation_fraction = 2e-5` (83 elements): at most 49 elements need more than `k / 2`;
  `k = 7` would need 2.69e-5.
- `grad_b_up` and `grad_layer_norm_weight`: `k = 8`; `grad_b_down`: `k = 3`; no violation. Their largest elements need
  3.59, 4.58 and 1.23 times the baseline's error; `grad_layer_norm_weight`'s exceed `k / 2` on 3 draws, one element
  each.
- `grad_w_down`: `sqnr`, `min_db = 45`. It sums `grad_y * h` over the tokens, and `h`'s positive mean makes rounding
  errors lean together: the baseline itself exceeds the bias test's threshold (up to 3.1 times it) and fused epilogues
  reach 1.67 times its fallback allowance. The floor is 3.3 dB below the lowest SQNR of a correct implementation (48.30
  dB, the module's). A one-token tail of `t32513_hardtail` left out of this sum alone reads 31.7 to 33.0 dB.
