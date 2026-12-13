# Backward of the Qwen3-VL-8B RMSNorm (bf16, hidden size 4096)

The vector-Jacobian product of the decoder-layer RMSNorm of the Qwen3-VL-8B text model (`Qwen3VLTextRMSNorm` in Hugging
Face Transformers) as a training step runs it. The forward is

```text
rsigma = rsqrt(mean(x^2) + 1e-6)        per token, over the hidden axis, in float32
x_hat  = x * rsigma
y      = gamma * x_hat                  x [n_tokens, 4096], gamma [4096], y [n_tokens, 4096], all bfloat16
```

and, given `dy [n_tokens, 4096]` and the forward's `rsigma`, the task returns the gradients of the input and of the norm
weight:

```text
dx     = rsigma * (dy * gamma - x_hat * mean(dy * gamma * x_hat))     [n_tokens, 4096], bfloat16
dgamma = sum over tokens of dy * x_hat                                [4096], bfloat16 (the gamma dtype)
```

How a kernel computes them is free (one pass or two, any reduction order, reading `rsigma` or recomputing it with the
epsilon 1e-6, rounding once or where Transformers rounds) as long as the result is the same function to the precision
below. The epsilon is a constant of the task, not an input.

## Census origin

- Model: `qwen3_vl_8b` (`Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`,
  `config.json`, `text_config`). It has `hidden_size` 4096, `rms_norm_eps` 1e-6 and 36 decoder layers in bfloat16.
- Block: `model.language_model.layers.*.input_layernorm` and `post_attention_layernorm`, class `Qwen3VLTextRMSNorm`,
  lines 417-435 of `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` in huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`.
- Share in the Census v2 training inventory (MI355X, batch 1, 4093 tokens): each of the two norms is 8.2% of the model's
  training floor (16.5% together). 73.9% of it is the backward, so this task stands for 6.1% per norm and 12.2%
  together.
- Related norms:
  - The final `model.norm` (one instance, 0.22%) has the same shape.
  - The query and key norms (`q_norm`, `k_norm`, over the head dimension 128) use the same class but belong to the
    attention block.
- The forward is the `rms_norm` scenario `bf16_h4096`; this task is its backward. The block has no discrete selection,
  so it is not split.

## Interface

This is a scenario of the existing operator `rms_norm_backward`, and it keeps that operator's interface: inputs `dy`,
`x`, `gamma` and the forward's per-token `rsigma` (float32, `[n_tokens]`), outputs `dx` and `dgamma`. `dgamma` is
bfloat16, the dtype of the norm weight, as Transformers' `weight.grad` is in bfloat16 training. The forward task calls
the weight `weight`; the backward operator's name `gamma` wins.

`rsigma` is what the forward computes (`torch.rsqrt(variance + eps)` in float32). `inputs.py` derives it from `x` with
the module's own operations, and on MI355X it equals the value the module recomputes bitwise. An implementation may read
it or recompute it from `x` with the epsilon 1e-6; one that recomputes it with another epsilon fails (see Comparison).

The operator's other census scenarios cover other hidden sizes and epsilons. The `bf16_h4096_eps1em5` scenario has the
same hidden size with epsilon 1e-5 (Llama 3.1 8B), so it is a separate task.

## Reference

`reference.py` evaluates the formulas above in float64 with the given `rsigma`, 16384 tokens at a time; `dgamma` adds up
in float64 over the chunks. Nothing is rounded.

Reference check (the check script is not part of the task): the pinned Transformers module `Qwen3VLTextRMSNorm` was
built with hidden size 4096 and epsilon 1e-6 and given the task's `gamma`. It was run in float64, with its internal
`.to(torch.float32)` promoted to float64, and differentiated with `torch.autograd.grad`. With a float64 `rsigma`,
`reference.py` matched it:

- on the CPU at 128, 129, 1000 and 4093 tokens (both draws): to at most 1.9e-16 of the largest `dx`, and bitwise on
  `dgamma`;
- on MI355X (the pinned Transformers on the scoring image's PyTorch) in both draws of all 52 cases: to at most 2.2e-16
  of the largest `dx` and 9.5e-16 of the largest `dgamma` (another summation order).

With the task's float32 `rsigma` the difference is at most 9.0e-8 of the largest `dx` and 6.4e-8 of the largest
`dgamma`, the rounding of the saved statistic, far below the bfloat16 output rounding.

## Baseline

`baseline/kernel.py` is `Qwen3VLTextRMSNorm.forward` (lines 427-432) of the pinned file as a function of the input and
the weight, with `variance_epsilon` 1e-6 from the config. `run()` makes both autograd leaves, takes the backward with
`torch.autograd.grad` and copies both gradients into the outputs. Like the module's autograd graph, it computes `rsigma`
from `x` and does not read the `rsigma` input. Autograd follows the module's rounding points:

1. `dy * gamma` is rounded to bfloat16 (the module multiplies in bfloat16);
2. the rest of `dx` is computed in float32 from the unrounded `x` and rounded once;
3. each product `dy * x_hat` is formed from the bfloat16 `x_hat` and rounded to bfloat16;
4. the products are summed over the tokens with float32 accumulation into a bfloat16 `dgamma`.

On MI355X the baseline is bitwise equal to the pinned `Qwen3VLTextRMSNorm` in bfloat16 with the same weight, called on
`[n, 4096]`, `[1, n, 4096]` and, where 128 divides n, `[n / 128, 128, 4096]` views, in both draws of all 52 cases. Four
runs of every case gave bitwise-equal outputs, and every scored draw regenerated bitwise.

**The score is the speedup over this PyTorch port**, whose time includes the recomputed forward (about 27%, below). No
production kernel for this backward is vendored; the `baseline_relative` bound is relative to this port's error.

Measured baseline (the evaluator's cold-cache CUDA-graph timer, MI355X):

| Tokens | Baseline time | Roofline floor | Floor share |
| ---: | ---: | ---: | ---: |
| 128 | 0.102 ms | | |
| 4093 | 0.416 ms | 12.3 us | 3.0% |
| 65536 | 6.16 ms | | |
| 262144 | 24.3 ms | 786 us | 3.2% |

The roofline floor comes from `src/roofline`'s memory-bound rule for this operator: `x` and `dy` read and `dx` written
once; `rsigma` is not counted because it can be recomputed. The baseline runs the module's forward again before its
backward, as activation recomputation does (`rsigma`, `x_hat` and the output product, which the backward does not need);
timed alone, that forward takes 28% of the baseline's time at 4093 tokens and 27% at 262144. At 2048 tokens and below
(0.10 to 0.25 ms) the baseline's time is mostly the fixed cost of its eager kernels.

## Workloads

The cases are the forward scenario's (`rms_norm/bf16_h4096`) and sixteen correctness-only cases added for the
backward: 2304, 3072 and 20480 tokens, and 1023, 1534, 2051, 8191, 8193, 16382, 16385, 32766, 32769, 49154, 81922,
147457 and 196610 tokens, which complete the residues below. `n_tokens` is a training micro-batch, batch x sequence
length, flattened because the norm acts on each token alone.

- **Performance cases.** Ten cases from 128 to 262144 tokens (2048x): 128, 512, 2048, the inventory point 4093, 8192,
  16384, 32768, 65536, 131072 and 262144. The baseline takes 0.10 ms at the smallest.
- **Correctness-only cases.** Forty-two cases leave partial last tiles or an odd number of whole ones:
  - one-token tails: 129, 4097, 8193, 16385, 32769, 65537 and 147457 (one past 9 x 16384);
  - every residue modulo 16: 129 (1), 130 (2), 1027 (3), 8196 (4), 261 (5), 134 (6), 12279 (7), 200 (8), 1033 (9), 4106
    (10), 8203 (11), 16396 (12), 4093 (13), 4094 (14) and the 2^k - 1 sizes (15);
  - every residue modulo 4 in each power-of-two bucket `[2^j, 2^(j+1))` from 1024 tokens to the axis maximum, which a
    review found missing: 1534 (2) in `[1024, 2048)`, 2051 (3) in `[2048, 4096)`, 8191 (3) in `[4096, 8192)`, 8193 (1)
    and 16382 (2) in `[8192, 16384)`, 16385 (1) and 32766 (2) in `[16384, 32768)`, 32769 (1) and 49154 (2) in
    `[32768, 65536)`, 81922 (2) in `[65536, 131072)`, and 147457 (1) and 196610 (2) in `[131072, 262144)` complete the
    other cases' residues there (262144 is alone in its bucket). 2051 leaves a 3-token tail past 2048, 196610 a 2-token
    tail at every power-of-two tile up to 65536;
  - an odd size in every power-of-two bucket from 128 tokens: 1023 (2^10 - 1) fills `[512, 1024)`;
  - sizes about 16384 tokens past a multiple of 32768, so that a reduction over a fixed grid of tiles that drops its
    leftover whole tiles fails: 49154, 81922 and 147457;
  - multiples of 16, 32 and 64 that are not multiples of the next power of two: 1040, 2080 and 4160;
  - odd multiples of 256, 1024 and 4096, which the forward's cases lack: 2304 (9 x 256), 3072 (3 x 1024) and 20480 (5 x
    4096). With 1040, 2080 and 4160 above and the powers of two 128, 512, 2048 and 8192 to 262144, every power of two
    from 16 to the axis maximum has exactly one odd multiple among the cases, so a `dgamma` that sums its token tiles in
    pairs and drops an unpaired last whole tile fails at every tile size (see Comparison). Without such sizes, a QA
    review of another scenario of this operator built a `dgamma` tile-tail bug that passed every case;
  - a tail after a 256-token block: 261;
  - an unaligned size between 129 and 1000: 200;
  - the multiples 12279 and 98232 of 4093;
  - 16399, 24575, 65535, 131071, 131087 and 196607, which leave large or 15-token partial tiles at every power-of-two
    tile. A `dgamma` that drops such a tail loses a share of every element (see Comparison);
  - in every factor-of-4 span of the performance sizes, a tail past half a 128-token and a 256-token tile: 200, 1000,
    4093, 12279, 65535 and 196607.
- **Gradient magnitude.** Each draw takes `dy` at a token-mean or a token-sum loss's magnitude by a fair coin (see
  Inputs), so a case's two draws may differ: 44 of the 104 scored draws are token-mean and 60 token-sum.
- **Order.** Cases are listed largest first, then alternate between the small and the large end, so two of the largest
  are never built side by side.

Axis limits:

- Axis minimum 128, the shortest training sample (batch 1 x sequence 128); below it `dgamma` would be a sum over a
  handful of tokens.
- Axis maximum 262144 = 32 x 8192 (or 64 x 4096). The Census model-subset range is batch 1-64 and sequence 128-8192
  (8192 is the census's sequence cap, below the model's 262144-token context), but evaluator memory caps the token axis.
  Measured with the baseline run as the candidate (as the QA control suite does), the correctness check peaks at 177 GB
  allocated (205 GB reserved) at 262144 tokens, and timing at 173 GB (244 GB reserved), of the device's 309 GB: inputs
  and float64 references for two draws, the baseline's outputs and autograd intermediates, and the float64 comparison
  temporaries. 64 x 8192 tokens would need about 350 GB.
- The largest buffer has 2^30 elements (`x`, `dy`, `dx` and the baseline's float32 intermediates). That is below the
  2^31-element offset limit, which only n_tokens >= 524288 would reach, so no case crosses it.

## Inputs

All four inputs come from `inputs.py`, which starts from the forward scenario's generator (`rms_norm/bf16_h4096`) and
changes what the backward needs (listed below).

`x` is built per token as a per-token scale `2^U(-9, 6)` times a per-channel scale `exp(0.25 z)` times (a per-channel
mean `m_c` plus a standard normal), with `m_c = 0.5 z`:

- The per-channel mean is a fixed mean direction that every token shares, as residual streams have.
- 8 channels have `m_c = +-1`, so they mostly keep one sign.
- One token in 256 (at least one) carries a massive activation of `2^U(7, 11)` times its scale in two channels, each
  channel with one sign. Its `rsigma` is set by those two channels, and `x_hat` reaches about 42 to 64 there.
- Row RMS runs from 0.0022 to about 2450. The smallest rows stand for the embeddings entering the first layer and for
  small block outputs; their `rsigma` reaches 410, so their `dx` is up to 2^15 times larger than a deep row's for the
  same `dy` (the backward scales by `rsigma`). Over the scored draws, the epsilon changes `rsigma` by more than half a
  bfloat16 rounding (2^-9 relative) in 13 to 25% of the rows, and by more than 1% in 7 to 16%. An implementation that
  recomputes `rsigma` with epsilon 1e-5 or 0 therefore fails (see Comparison).
- `x` reaches 1.3e5, past float16's largest value (65504): in both draws of 12279, 16382, 16384, 16385, 16399, 20480,
  32766, 32768, 32769 and 49154 tokens and of every case from 65535 tokens, and in one draw of 2080, 2304, 4093, 4097,
  4106, 4160, 8192, 8203, 16396 and 24575 tokens. The sum of squares passes 65504 in 25 to 39% of the rows.
- Activations are synthetic, as for every census model.

`gamma` is the forward's `weight` draw, unchanged: a median of `2^U(-7, 2)` and a log-normal spread `exp(s z)` with
`s = U(0.15, 0.7)`; 1/1024 of the channels (4) are near zero, `U(-0.02, 0.02)` times their value, 1/512 (8) are negative
and 1/512 (8) are `2^U(1, 4.5)` times larger. This follows summary statistics of the trained Qwen3-VL-8B norm weights;
the checkpoint is Apache-2.0. The forward scenario took them at the revision above from byte ranges of the safetensors
(per-tensor quantiles, medians and spreads of the 72 decoder-layer norm weights and the final norm; no weight values are
stored in the task): medians from 0.011 to 3.2, log standard deviations within a tensor of 0.15 to 0.68, one or two
negative and near-zero channels per tensor, and a largest channel 1.6 to 24 times the median. `dx` is linear in `gamma`;
the near-zero channels leave only the projection term in their `dx`.

`dy` is normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`, where `g` is chosen per draw by a fair
coin, the generator's last call:

- `g = 2^-20` (44 of the 104 scored draws): bfloat16 training without loss scaling, with a token-mean loss over
  thousands of tokens, leaves gradients this small at a norm's output. `|dy|` stays below 3.9e-5 there, below float16's
  normal range (6.1e-5).
- `g = 2^-8`, a token-sum loss's magnitude (2^12 times larger), in the other 60 draws. `|dy|` reaches 0.19 there.
- Drawn last, the coin leaves every other value of the draw unchanged, and a power-of-two scale leaves every rounding
  unchanged. No shape decides the magnitude: 33 scored draws of even token counts are token-sum and 17 of odd counts
  token-mean, and the largest cases see both (262144, 196610 and 131071 tokens one draw of each, 131087 both token-sum,
  196607, 147457 and 131072 both token-mean). Earlier revisions of this task keyed the magnitude to the token count's
  parity, which let a float16 prescale keyed to the same parity pass (see Known limits).
- One row in 8 (a radial row) adds a component of the same size along its `x_hat`, with a random sign. There the
  projection term of `dx` is as large as the direct term and cancels it in channels whose `gamma` is near the row's
  weighted mean.
- Another row in 8, neither radial nor massive, is `2^-20` times smaller: a token the model already predicts
  confidently, whose loss gradient is nearly zero. Its `dy` (about `2^-40` in the token-mean draws and `2^-28` in the
  token-sum draws) lies far below float16's range, so 13 to 14% of the token-sum `dy` is below float16's normal range
  too.

`rsigma` is `rsqrt(mean(x^2) + 1e-6)` computed from the bfloat16 `x` in float32 with the module's operations, from
0.0004 to 410.

The outputs follow: `dx` reaches 0.52 in the token-mean draws and 882 in the token-sum draws (below 65504); `dgamma`
reaches 0.0059 and 28.

**Changes from the forward's generator** (the forward's draws suit its output, not the weight gradient):

- The forward's 8 one-signed channels are also 16 times larger ("outlier channels"); here they keep their sign but not
  the scale, and the per-channel scale spread is `exp(0.25 z)` instead of `exp(0.5 z)`. `dgamma` is a sum over the
  tokens, so a few channels much larger than the rest make its error one number per channel. Measured with the same
  generator at epsilon 1e-5 (the `bf16_h4096_eps1em5` scenario): with the forward's draws, the 10 largest channels
  carried 66 and 98% of the baseline's `dgamma` error energy in two draws examined at 261 tokens, and a correct
  implementation (`dgamma` from the bfloat16 `x_hat` with float32 accumulation, below) failed in 21 of 200 fresh draws
  at `k = 4`, with peaks up to 6.7 times the bound. With the other two changes but 4x channels it still failed 26 of 341
  draws at `k = 4` and 10 of 342 at `k = 6`; with 2x, 4 of 360 at `k = 4`. Without the extra scale and with the narrower
  spread, the 10 largest `dgamma` elements here hold 4 to 10% of its energy.
- The radial rows of `dy` are drawn among the tokens without a massive activation. A massive token's radial component
  puts a product thousands of times the others into its two channels' `dgamma`, and two such products that nearly cancel
  leave that element's error far above its bound.
- The massive activations, the mean direction, the per-token scales and `gamma` are the forward's.
- `dy`, which the forward does not have, carries the tiny rows above so that float16 staging cannot pass. Without them,
  staging `dy` in float16 after a fixed prescale of `2^8` to `2^16` passed every case (at `2^8` only because the
  admitted `dx` fraction absorbed its few violations). A per-token spread of `2^U(-10, 10)` instead closed that window
  too, but let a few large rows dominate `dgamma`, so that a `dgamma` skipping a token tail passed far more draws.

## Comparison

`dx` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 3.82e-6`; `dgamma` uses `baseline_relative`
with `k = 8` and no admitted violation. Neither is the operator default (`k = 2`, no admitted violations); the QA
auditor reports both as warnings, justified here. `dx`'s bound was `k = 3` with a fraction of 2.5e-6 until a fix-up
measured kernels that round where the module rounds but take the mean square with a float32 `torch.einsum`: on fresh
draws they failed that bound, and `dx` was recalibrated as below. `dgamma`'s bound is unchanged.

All numbers below were measured on MI355X with the evaluator's comparison (`compare_tensor`'s arithmetic, `dx` evaluated
over 16384-token chunks with the bias test from sums over the whole output, which gave `compare_tensor`'s pass flag,
violation fraction, peak and bias statistic in all 514 comparisons of finite outputs checked, every table row's on fresh
draws of 128, 4093 and 65537 tokens; on outputs with non-finite elements it reports the same failure), at every `k` from
2 to 8 in one pass, on both scored draws of every case (104 per implementation) and on fresh draws with seeds
`10000 n + i` at `n` tokens (disjoint between sizes):

- every correct and reduced-precision implementation of the table: `i` from 0 to 299 at 128 tokens, to 199 at 129, 130,
  134, 160, 195, 200, 256 and 261, to 99 at 325, 512, 1000 and 1023, to 49 at 1040, to 19 at 2048 and 4093, to 4 at 8192
  and 16399 and to 1 at 65535 (2402 draws);
- the four rows that round where the module rounds but take the mean square or the projection dot with `torch.einsum` or
  in float64 also, since single flipped elements of small draws set `dx`'s need: `i` to 3999 at 128 tokens, to 2999 at
  160, to 1999 at 129, 130, 134 and 195, to 999 at 200, 223, 256, 292, 325 and 390, to 499 at 261, 449 and 512, to 299
  at 650, 777, 1000 and 1023, to 99 at 1027, 1033, 1040, 1534, 2048 and 2051, to 39 at 4093 and 4097, to 19 at 8192 and
  8193, to 9 at 16385 and 16399, to 3 at 32769 and 65535 and to 1 at 131071 and 262143 (24452 draws, the 2402 among
  them).

The earlier calibration's fresh draws had no recorded seeds; the named ones replace them. The Transformers module ran on
every scored and fresh draw of the first list, called on `[n, 4096]`, `[1, n, 4096]` and, where 128 divides n,
`[n / 128, 128, 4096]` views, bitwise equal to the baseline in all 5661 calls. Defects of scale, truncation, single
elements of `dgamma`, left-out tokens and the scalings under Known limits are applied to the float64 reference before
its rounding to bfloat16, which gives them the most slack; the other implementations change the float32 computation, and
float16 staging converts the scaled tensor to float16 and back.

**`dx`: why `k = 8` and an admitted fraction.** The module rounds `dy * gamma` to bfloat16, computes the rest of `dx` in
float32 and rounds again. A correct kernel with the same first rounding but another float32 path to the end (the given
`rsigma` instead of the recomputed one, `rsigma * (g - x_hat * c)` instead of autograd's order, another reduction order,
`1 / sqrt`) flips the final rounding where the float32 value lies within an ulp of a tie. Where the baseline's two
roundings happen to cancel, its own error there is near zero and the kernel's is a whole output ulp. In rows dominated
by a large-weight channel (up to 2^4.5 times the median weight) or a massive activation, the bound at such an element is
about one output rounding plus `k` times a row error far below it, so these elements exceed any `k` up to 8, more rarely
as `k` grows. The einsum row's elements past `k = 8` on the 11 draws of 200 tokens or fewer that have them all sit in
rows without a massive activation, at channels whose weight is 4.7 to 41 times the median weight, their `dx` from 8.8 to
about 41 times the row's RMS.

Kernels that take the mean square with a float32 `torch.einsum` flip the most (the table's einsum row: the hand-written
backward at the module's rounding points, with the mean square and the projection dot as `torch.einsum`): on the scoring
image `torch.einsum('th,th->t', x, x)` (bitwise equal here to `torch.bmm` of each row with itself) has a mean relative
error of 3.65e-6 and 3.86e-6 in the mean square over 4096 channels, against 3.30e-8 and 3.41e-8 for the module's
`pow(2).mean` (one fresh draw each of 4093 and 65536 tokens, seeds 40930000 and 655360000), about 110 times as much, and
each such error moves the whole row's `rsigma`. An element's "`k` needed",
`(|err| - 2^-8 |y|) / max(|baseline err|, row RMS of the baseline's error)`, the smallest `k` whose bound covers it,
reaches 42.72 for the einsum row on the scored draws (65535 tokens) and 25.05 on the fresh ones (1000 tokens, seed
10000055). Over its 24556 draws (scored and fresh) the einsum row's largest violation fraction is 6.10e-6 at `k = 2`
(four elements of a 160-token draw), 3.81e-6 at `k = 3` (two elements at 128 tokens), 3.79e-6 at `k = 4` and 5 (two at
129 tokens, seed 1291642) and 1.91e-6 from `k = 6` to 8 (one element at 128 tokens; at `k = 8` in 2 of its 4002 draws of
128 tokens, seeds 1282544 and 1283128). Twice that need admits 4096 elements of the 262144-token case at `k = 8`, a
whole row, and more at smaller `k`, so no `k` up to 8 keeps the needed fraction, with its margin of two, below one row:
`dx` takes `k = 8` and twice the need, rounded up to 3.82e-6, and Known limits lists what this admits. At `k = 8` the
einsum row's largest violation fraction is 1.91e-6, half the admitted one, and its peak 1.43 times the bound. The mean
square alone as an einsum gives the same need; with only the projection dot as an einsum the need is at most 8.11 (one
element of a scored 196607-token draw past `k = 8`, 1.24e-9 of it), with the mean square and the projection dot in
float64 at most 5.31 (no element past `k = 6`), and the hand-written row with plain sums gives the module's `dx` bitwise
on every draw. The earlier bound (`k = 3` with 2.5e-6, which admitted one element below 196 tokens) failed the einsum
row on 31 of its 24556 draws, by two or three elements (9 of the 4002 at 128 tokens, 2 of the 2002 at each of 129, 130
and 134, 5 of the 3000 at 160 and 11 of the 2000 at 195), and on the scored draws its one element at 129 tokens
(1.89e-6) already exceeded half the admitted fraction. Among the table's other correct implementations the largest
violation fraction at `k = 8` is 1.25e-6 (one element of a fresh 195-token draw, seed 1950185, `rsigma` as `1 / sqrt`),
below half the admitted one, and the largest peak 1.16 times the bound.

**`dgamma`: a single row.** `dgamma` has 4096 elements and no row structure, so no element is admitted: an admitted
element could be a defect confined to one channel. The bound at a channel is `k` times the larger of the baseline's own
error there and the RMS of its errors over the 4096 channels, plus one output rounding. The baseline rounds `x_hat` and
every product `dy * x_hat` to bfloat16. A correct kernel that takes `dgamma` from the bfloat16 `x_hat` but multiplies
and sums in float32 shares the first error but not the second; where the baseline's two errors happen to cancel at a
large channel, its error there is several times the baseline's. Over the 2506 scored and fresh draws of the table's
implementations it exceeds the bound in 968 draws at `k = 2`, 82 at `k = 3`, 11 at `k = 4`, 3 at `k = 5`, 1 at `k = 6`
and none at `k = 7` and 8, with a largest multiple of the bound of 1.146 at `k = 5`, 1.006 at `k = 6` and 0.808 at
`k = 8`, on a fresh 512-token draw (seed 5120076). The einsum rows take `dgamma` from their own bfloat16 `x_hat`, whose
roundings their `rsigma` moves, summing the bfloat16 products in float32 (the einsum row as a GEMM of a ones row): over
their 24556 draws they reach 0.825 of the `k = 8` bound (a fresh 160-token draw, seed 1602016). These two draws pass the
bound but not the census's margin for an output with no admitted violation (a largest error below about 0.8 of the
bound); on every other draw both stay below 0.8 of it, the float64-statistics row reaches 0.506 and every other correct
implementation 0.40 or less. `k = 8` is the largest `k` the census allows, so `dgamma` keeps it with no admitted
violation, and those two draws are the margin's exceptions; the earlier calibration's unrecorded draws had put the
bfloat16-`x_hat` kernel at up to 0.70 of it.

**Bias.** The test's fallback allowance is `k` times the baseline's mean error plus 5 times the implementation's own
error RMS over `sqrt(n)`, `n` the output's element count (`compare.py`'s `bias_check`), with this output's `k = 8`. On
`dx` every correct implementation's bias statistic stays below 0.58 of the threshold on the scored draws and below 0.89
on the fresh ones. On `dgamma` none exceeds the threshold on the scored draws (the bfloat16-`x_hat` kernel reaches 0.909
of it); on the fresh draws the module's own `dgamma` exceeds it in 14 of the 2402 (by up to 1.49 times), the
bfloat16-`x_hat` kernel in 31 (by up to 1.69 times) and the einsum row in 179 of its 24452 (by up to 1.78 times), and
each passes through the allowance, using at most 0.12, 0.20 and 0.12 of it. The earlier calibration's figures (up to 1.6
times the threshold, at most 0.18 of the allowance) came from its unrecorded fresh draws. `dgamma` has a mean in every
draw (the radial rows add `+-x_hat^2`), so the bias test rejects a `dgamma` scaled by `1 + 2^-9`, below a bfloat16
rounding, in 38 of the 104 draws.

**The table.** It covers both scored draws of all 52 cases at the chosen bounds; "module's roundings" means
`dy * gamma`, `x_hat` and each product `dy * x_hat` rounded to bfloat16 as the module rounds them, with
`dx = r (g - x_hat c)`, `x_hat = x r` and `c = mean(g x_hat)` in float32. For an implementation that passes, the last
two columns give the worst violation fraction (`dx`) or count (`dgamma`), the peak multiple of the bound (the largest
over every element) and the largest bias statistic as a multiple of the test's threshold (where it exceeds 1, the
largest share of the fallback allowance used and the number of such draws). For one that fails, they give the number of
draws failing on elements, with the range of their violation fractions or counts and peaks, and the number failing
through the bias test alone. Ranges are rounded outward to three significant digits.

| Implementation | Result | `dx` | `dgamma` |
| --- | --- | --- | --- |
| Transformers `Qwen3VLTextRMSNorm` in bf16 with the task's weight (bitwise the baseline) | passes 104/104 | 0, 0.125, bias 0.579 | 0, 0.125, bias 0.714 |
| `NemotronHRMSNorm`'s code with this epsilon (`dy * gamma` and `dy * x_hat` in float32) | passes 104/104 | 0, 0.112, bias 0.462 | 0, 0.112, bias 0.486 |
| `torch.nn.functional.rms_norm` in bf16, autograd | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.484 |
| float32 with the given `rsigma`, rounded once (the QA calibration probe's arithmetic) | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.486 |
| float32, `rsigma` recomputed from `x` | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.486 |
| float32, `rsigma` from 64 strided lane partials (channel c in lane c mod 64) | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.488 |
| float32 in autograd's order (`g * rsigma - x * rsigma^3 * sum(g * x) / H`) | passes 104/104 | 0, 0.112, bias 0.462 | 0, 0.112, bias 0.486 |
| float32, `dgamma` as 256 per-program partial sums (blocked rows) | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.486 |
| float32, `dgamma` as 256 per-program partial sums (strided rows, row t in partial t mod 256) | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.485 |
| float64, rounded once | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.112, bias 0.488 |
| float32 `dx`; `dgamma` from the bfloat16 `x_hat`, products and sums in float32 | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.575, bias 0.91 |
| float32 with the module's bfloat16 `dy * gamma` | passes 104/104 | 0, 0.88, bias 0.579 | 0, 0.112, bias 0.486 |
| hand-written eager backward with the module's roundings, in autograd's order (bitwise the baseline) | passes 104/104 | 0, 0.125, bias 0.579 | 0, 0.125, bias 0.714 |
| as the hand-written row, mean square and projection dot as `torch.einsum('th,th->t', ...)`, `dgamma` as a float32 GEMM of a ones row with the bf16 products | passes 104/104 | 1.18e-07, 1.44, bias 0.569 | 0, 0.547, bias 0.712 |
| as the hand-written row, mean square as `torch.einsum('th,th->t', x, x) / H` | passes 104/104 | 1.18e-07, 1.44, bias 0.572 | 0, 0.547, bias 0.712 |
| as the hand-written row, projection dot as `torch.einsum('th,th->t', g, x)` | passes 104/104 | 1.25e-09, 1.01, bias 0.58 | 0, 0.125, bias 0.714 |
| as the hand-written row, mean square and projection dot in float64, each rounded to float32 | passes 104/104 | 0, 0.823, bias 0.58 | 0, 0.27, bias 0.714 |
| module's roundings, given `rsigma`, `dgamma` as 256 per-program float32 partials (Liger-style) | passes 104/104 | 0, 0.88, bias 0.579 | 0, 0.181, bias 0.714 |
| module's roundings, given `rsigma`, `dgamma` as 304 strided partials | passes 104/104 | 0, 0.88, bias 0.579 | 0, 0.181, bias 0.714 |
| module's roundings, `rsigma` as `1 / sqrt(mean(x^2) + eps)` | passes 104/104 | 1.25e-09, 1.04, bias 0.58 | 0, 0.349, bias 0.714 |
| module's roundings, `rsigma` from 64 strided lane partials | passes 104/104 | 0, 0.88, bias 0.579 | 0, 0.349, bias 0.715 |
| module's roundings, `rsigma` from a float64 mean square (rounded to float32 before `rsqrt`) | passes 104/104 | 0, 0.823, bias 0.58 | 0, 0.27, bias 0.714 |
| reduced precision: `rsigma` rounded to float16 | passes 104/104 | 0, 0.414, bias 0.485 | 0, 0.183, bias 1.29 (allowance 0.788, 2 draws) |
| reduced precision: `dgamma`'s 256 partial sums rounded to bfloat16 | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.677, bias 0.547 |
| reduced precision: `rsigma` rounded to bfloat16 | fails 33/104 | 8: 4.13e-06 to 9.4e-06, peak 1.06 to 1.8 | 1: 1 element, peak 1.02; 26 by the bias test only |
| reduced precision: `x_hat` rounded to bfloat16 in the projection term of `dx` | passes 104/104 | 9.94e-09, 1.2, bias 0.486 | 0, 0.112, bias 0.486 |
| reduced precision: module's roundings, given `rsigma`, the projection mean `c` rounded to bfloat16 | passes 104/104 | 3.53e-07, 1.53, bias 0.514 | 0, 0.125, bias 0.714 |
| wrong: projection term missing | fails 104/104 | 104: 0.206 to 0.256, peak 145 to 374 | passes |
| wrong: `rsigma^2` instead of `rsigma^3` in the projection term | fails 104/104 | 104: 0.334 to 0.446, peak 2.02e+03 to 1.63e+05 | passes |
| wrong: projection mean over 8192 (a padded block) | fails 104/104 | 104: 0.133 to 0.154, peak 72.9 to 187 | passes |
| wrong: projection sum without the last 256 channels | fails 104/104 | 104: 0.057 to 0.0938, peak 10.2 to 211 | passes |
| wrong: projection term added instead of subtracted | fails 104/104 | 104: 0.343 to 0.413, peak 290 to 747 | passes |
| wrong: projection mean of `dy * x_hat` without `gamma` | fails 104/104 | 104: 0.0437 to 0.954, peak 22.7 to 2.82e+04 | passes |
| wrong: `dx` without `gamma` / with `1 + gamma` (Gemma 1-3) | fails 104/104 | 104: 0.929 to 1, peak 43.9 to 2.39e+04 | passes |
| wrong: `rsigma` recomputed with epsilon 1e-5 | fails 104/104 | 104: 0.0889 to 0.175, peak 43.8 to 107 | 104: 1248 to 2868 elements, peak 7.38 to 28.9 |
| wrong: `rsigma` recomputed with epsilon 0 | fails 104/104 | 104: 0.0204 to 0.0601, peak 12.3 to 42.9 | 104: 3 to 500 elements, peak 1.15 to 5.92 |
| wrong: every elementwise step in bfloat16 (`rsigma` from the float32 mean square rounded to bfloat16, the projection mean a float32 reduction rounded to bfloat16; `dgamma` sums the bfloat16 products in float32) | fails 104/104 | 104: 2.27e-05 to 0.000133, peak 1.38 to 3.94 | 3: 1 element, peak 1 to 1.04; 33 by the bias test only |
| wrong: `x` staged in float16 (the rest float32, `rsigma` recomputed from the staged `x`) | fails 54/104 | 54: non-finite | 54: non-finite |
| wrong: `dx` truncated (round toward zero) to bfloat16 | fails 104/104 | 104: 6.58e-06 to 4.36e-05, peak 1.2 to 1.85 | passes |
| wrong: `dx` scaled by 1 + 2^-8 | fails 104/104 | 104: 1.48e-05 to 7.63e-05, peak 1.21 to 1.89 | passes |
| wrong: `dgamma` without `rsigma` (sum of `dy * x`) | fails 104/104 | passes | 104: 4075 to 4093 elements, peak 2.49e+03 to 5.61e+04 |
| wrong: `dgamma` multiplied by `gamma` | fails 104/104 | passes | 104: 2866 to 4035 elements, peak 90.8 to 3.67e+03 |
| wrong: `dgamma` accumulated in bfloat16 over 16-token partial sums | fails 95/104 | passes | 95: 1 to 3103 elements, peak 1.05 to 36.5 |
| wrong: the partial last 64-token tile skipped (`dx` rows zero, `dgamma` without them) | fails 78/104 | 78: 6.64e-06 to 0.0604, peak 109 to 236 | 69: 1 to 3683 elements, peak 1 to 110; 1 by the bias test only |
| wrong: `dgamma` skips the partial last 64-token tile | fails 70/104 | passes | 69: 1 to 3683 elements, peak 1 to 110; 1 by the bias test only |
| wrong: `dgamma` skips the partial last 16-token tile | fails 66/104 | passes | 65: 1 to 3487 elements, peak 1 to 110; 1 by the bias test only |
| wrong: `dgamma` skips the partial last 256-token tile | fails 74/104 | passes | 73: 1 to 4013 elements, peak 1 to 121; 1 by the bias test only |
| wrong: `dgamma` sums 256-token tiles in pairs and drops an unpaired last whole tile (odd multiples of 256) | fails 2/104 | passes | 2: 3743 to 3756 elements, peak 57.8 to 70.5 |
| wrong: `dgamma` sums 1024-token tiles in pairs and drops an unpaired last whole tile (odd multiples of 1024) | fails 2/104 | passes | 2: 3901 to 3921 elements, peak 81.4 to 108 |
| wrong: `dgamma` sums 4096-token tiles in pairs and drops an unpaired last whole tile (odd multiples of 4096) | fails 2/104 | passes | 2: 3819 to 3851 elements, peak 68.8 to 84.3 |
| wrong: the same with each other power-of-two tile, 16, 32, 64, 128, 512, 2048, 8192, 16384, 32768, 65536, 131072 and 262144 (one implementation per tile size) | each fails the draws of its odd multiples (2/104) | passes | failing draws: 3025 to 4016 elements, peak 29.7 to 143 |
| wrong: the last `dgamma` element zero | fails 98/104 | passes | 98: 1 element, peak 1 to 76.1 |
| wrong: the last 256 `dgamma` elements zero | fails 104/104 | passes | 104: 242 to 254 elements, peak 69 to 128 |
| wrong: `dgamma` truncated to bfloat16 | fails 47/104 | passes | 47 by the bias test only |
| wrong: `dgamma` scaled by 1 + 2^-8 | fails 55/104 | passes | 2: 1 element, peak 1.03 to 1.14; 53 by the bias test only |
| wrong: `dgamma` scaled by 1 + 2^-9 | fails 38/104 | passes | 38 by the bias test only |
| wrong: `dy` staged in float16 (prescale 1) | fails 104/104 | 104: 0.116 to 0.382, peak 170 to 246 | 44: 9 to 35 elements, peak 1.26 to 2.47 |
| wrong: `dy` staged in float16 with prescale 2^4 | fails 104/104 | 104: 0.104 to 0.123, peak 129 to 245 | passes |
| wrong: `dy` staged in float16 with prescale 2^8 | fails 104/104 | 104: 0.0163 to 0.123, peak 12.6 to 245 | passes |
| wrong: `dy` staged in float16 with prescale 2^16 | fails 44/104 | 44: 0.108 to 0.118, peak 150 to 236 | passes |
| wrong: `dy` staged in float16 with prescale 2^20 | fails 104/104 | 104: 0.0247 to 0.0402, peak 29.2 to 110; 60 non-finite | 60: non-finite |
| wrong: `dy` staged in float16 with prescale 2^28 | fails 60/104 | 60: non-finite | 60: non-finite |
| wrong: `dy` staged in float16 with a prescale keyed to the token count's parity (2^28 even, 2^16 odd) | fails 50/104 | 50: 0.109 to 0.116, peak 150 to 227; 33 non-finite | 33: non-finite |
| wrong: `dx` staged through float16 (prescale 1) | fails 104/104 | 104: 0.0701 to 0.803, peak 159 to 245 | passes |
| wrong: `dx` staged through float16 with prescale 2^16 | fails 104/104 | 104: 0.0269 to 0.12, peak 24.9 to 237; 58 non-finite | passes |
| wrong: `dgamma` staged through float16 with prescale 2^16 | fails 51/104 | passes | 51: non-finite |
| wrong: `dgamma` staged through float16 (see Known limits) | passes 104/104 | 0, 0.112, bias 0.461 | 0, 0.173, bias 0.464 |
| reduced precision: `dy` staged in float16 with a per-draw prescale from its largest element (see Known limits) | passes 104/104 | 0, 0.296, bias 0.461 | 0, 0.112, bias 0.486 |
| wrong: `dx` scaled by 1 + 2^-9 (see Known limits) | passes 104/104 | 0, 0.951, bias 0.513 | 0, 0.112, bias 0.486 |

## Known limits

- **Float16 staging of `dgamma`** passes every case with a prescale of `2^0` to `2^10` (tested in steps of `2^2`):
  `dgamma` stays below 28.4, and where its token-mean elements fall below float16's normal range their float16 spacing
  is still far inside the bound. With `2^12` it overflows in the largest token-sum draws (5 of the 104 draws, at 98232,
  131087, 196610 and 262144 tokens), with `2^14` in 31 and with `2^16` in 51. Float16 staging of `dy`, by contrast,
  fails at every fixed prescale from `2^0` to `2^28` (tested in steps of `2^2`; each fails at least 44 of the 104
  draws): up to `2^24` the token-mean draws lose their tiny rows below float16's normal range, and from `2^20` the
  token-sum draws overflow. Staging `dx` through float16 fails at every prescale from `2^0` to `2^40` (tested in steps
  of `2^4`), and staging `x` fails where it passes 65504 (54 of the 104 draws).
- **Scale errors below a bfloat16 rounding.** `dx` scaled by `1 + 2^-9` passes every draw: `dx` has no mean (`dy` is
  zero-mean), so the bias test cannot see a uniform scale error that the elementwise bound admits. `1 + 2^-8` fails
  every draw. On `dgamma`, which has a mean, `1 + 2^-9` fails 38 of 104 draws through the bias test.
- **Weight-gradient allowance.** The `dgamma` bound is `8` times the baseline's error (or its RMS over the channels)
  plus one rounding per element, and it does not shrink with the token count. A defect of a few channels within that
  allowance passes: `dgamma` truncated to bfloat16 or scaled by `1 + 2^-8` fails only 47 and 55 of the 104 draws (the
  task as a whole rejects both, since one failing case suffices).
- **Short `dgamma` tails.** A `dgamma` that skips the partial last token tile is rejected, but not in every draw that
  has a tail: 16-token tile: 66 of the 74 draws with a tail fail; 64-token tile: 70 of the 78; 256-token tile: 74 of the
  82. For each tile the passing draws have one- or two-token tails, at 8193, 16385, 49154, 65537, 81922 and 147457
  tokens; a one-token tail contributes about `sqrt(1 / n_tokens)` of an element, within the bound when that token's
  gradient is small. The 2-token tail of 196610 tokens fails in both draws.
- **Admitted `dx` violations.** `max_violation_fraction = 3.82e-6` admits a defect confined to a few elements per
  million, each within 16 times the bound: two elements from 128 tokens, three from 192 tokens, 64 at 4093 tokens and
  4101 at 262144 tokens, a little more than one row (4096 elements) and far fewer than a column's 262144. Its need came
  from single flipped elements of small draws (see Comparison), so no `k` up to 8 keeps it below one row. On both scored
  draws of 262144 tokens, scaling the last row of `dx` by 0.8 still fails (its elements pass 16 times the bound, peaks
  25.4 and 28.1), as does scaling the last two to four rows by 0.8, but the last row scaled by `1 + 2^-4` or `1 - 2^-4`
  (an error of 6.25% in a whole token row) passes both draws, and so do the last two rows scaled by `1 + 2^-5` or
  `1 - 2^-5`; the last two rows scaled by `1 + 2^-4` or `1 - 2^-4` fail both.
- **Massive-activation elements of `dx`.** The two massive channels of the massive tokens are 2 of every 256 x 4096
  elements of `dx` (two elements below 512 tokens, 3.81e-6 of it at 128 tokens, and at most 1.91e-6 from 256 tokens; two
  are admitted from 128 tokens), within the admitted fraction in every case, so a defect confined to them is checked
  only up to the 16-times peak limit. Scaling `dx` where `|x_hat| > 16` by `1 + 2^-3` or `1 - 2^-3` passes all 104 draws
  (peaks up to 14.9 times the bound); by `1 + 2^-2` or `1 - 2^-2` it fails 46 of the 104 draws, all of 1040 tokens or
  more, where some element passes 16 times the bound.
- **Small `dx` elements.** The bound for an element is at least `k` times its row's RMS baseline error, which the row's
  largest elements (large-weight channels, massive activations, and every channel of the small-RMS rows, whose `dx` is
  scaled by `rsigma`) set. A defect confined to elements far below their row's typical magnitude can pass.
- **No zero gradient rows.** The census's training semantics have no padding (every sequence is full) and the loss
  covers every token, so no `dy` row is exactly zero (the tiny rows are `2^-20` times smaller, not zero). Right-padded
  micro-batches and loss-masked tokens (prompt or image tokens in fine-tuning) would give zero rows. A kernel that
  divides by a per-row statistic of `dy` (a per-row dynamic scale for low-precision staging) would fail on such rows and
  is not rejected for that.
- **Float16 staging with a prescale read from the draw.** The `dy` magnitude is a fair coin per draw, so no shape
  decides it: the float16 prescale keyed to the token count's parity that a QA review of the `bf16_h7168` scenario
  found passing while the magnitude followed that parity (`2^28` for even and `2^16` for odd counts) now fails 50 of the
  104 draws (the 33 token-sum draws of even counts overflow, the 17 token-mean draws of odd counts lose their tiny
  rows). Each magnitude alone spans fewer binades than float16, though, so a prescale chosen from the draw itself (the
  power of two that brings `dy`'s largest element just below 65504) passes every draw: the tiny rows then stay within
  float16's normal range. It adds a rounding the module does not do.
- **Reduced precision that passes.** `dgamma` from 256 partial sums rounded to bfloat16 (a split reduction with bfloat16
  partials), `rsigma` rounded to float16 and, at the recalibrated `dx` bound, `x_hat` rounded to bfloat16 in the
  projection term of `dx` and the projection mean `c` rounded to bfloat16 (both failed the earlier bound, on 83 and 103
  of the 104 draws) pass every draw; each adds a rounding the module does not do. `rsigma` rounded to bfloat16 fails 33
  of the 104 draws (8 on `dx`'s elements, the other 25 on `dgamma`, 24 of them through the bias test alone).
- **Tempered inputs.** Unlike the forward, no channel is large in every token (see Inputs); large values come from the
  massive activations, the large-weight channels and the per-token scales. A kernel that mishandles only uniformly large
  channels is not exercised beyond the forward's coverage.
- **Workload sizes.** The token axis stops at 262144 (32 x 8192), below the census's 64 x 8192, because evaluator memory
  would pass 200 GB on the candidate path beyond it (see Workloads). The performance cases above 65536 tokens are larger
  than most 8B-model training steps put on one device; they follow the census range and weigh the score toward the
  bandwidth-bound regime. At 2048 tokens and below the baseline's time is mostly the fixed cost of its eager kernels, so
  those cases reward fusing them more than bandwidth.
