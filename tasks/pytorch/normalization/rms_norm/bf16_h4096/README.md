# Forward of the Qwen3-VL-8B RMSNorm (bf16, hidden size 4096)

The decoder-layer RMSNorm of the Qwen3-VL-8B text model, `Qwen3VLTextRMSNorm` in Hugging Face Transformers, in the
forward of a training step:

```text
rsigma = rsqrt(mean(x^2) + 1e-6)        per token, over the hidden axis
out    = weight * x * rsigma            x [n_tokens, 4096], weight [4096], out [n_tokens, 4096], all bfloat16
```

How a kernel computes it is free (one pass or two, any reduction order, rounding once or where Transformers rounds)
as long as the result is the same function to the precision below. The epsilon is a constant of the task, not an
input.

## Census origin

- Model: `qwen3_vl_8b` (`Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`,
  `config.json`, `text_config`). It has `hidden_size` 4096, `rms_norm_eps` 1e-6 and 36 decoder layers in bfloat16.
- Block: `model.language_model.layers.*.input_layernorm` and `post_attention_layernorm`, class `Qwen3VLTextRMSNorm`.
  It is at lines 417-435 of `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` in huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; the decoder layer creates the two norms at lines 562-563.
- Share in the Census v2 training inventory (MI355X, batch 1, 4093 tokens): each of the two norms is 8.2% of the
  model's training floor, 16.5% together. 73.9% of that is in the backward; this forward is the other 26.1%.
- Related norms:
  - The final `model.norm` (one instance, 0.22%) has the same shape.
  - The query and key norms (`q_norm`, `k_norm`, over the head dimension 128) use the same class but belong to the
    attention block.
  - The vision tower's LayerNorms are not part of this task.
- The block has no discrete selection, so it is not split. Its backward is the `rms_norm_backward` operator.

## Interface

This is a scenario of the existing operator `rms_norm` and keeps the interface of its census scenarios under
`tasks/pytorch/normalization/rms_norm/`:

- input `x [n_tokens, hidden_size]`;
- the norm weight `weight [hidden_size]`;
- the output `out`.

The epsilon is fixed in the contract (1e-6) rather than passed as the Triton scenarios' scalar `epsilon`, so an
implementation that hard-codes another value fails. The operator's census scenario with the same hidden size and
epsilon 1e-5 (`bf16_h4096_eps1em5`, Llama 3.1 8B) is a separate task, because the epsilon differs.

## Reference

`reference.py` computes `x * rsqrt(mean(x^2) + 1e-6) * weight` in float64, 16384 tokens at a time. Nothing is rounded.

Reference check (the check script is not part of the task): Transformers' own `Qwen3VLTextRMSNorm` at the pinned
commit was built with hidden size 4096 and epsilon 1e-6 and given the task's weight. Run in float64, with its internal
`.to(torch.float32)` promoted to float64, it matched `reference.py` bitwise:

- on the CPU at 128, 129, 1000 and 4093 tokens (both draws);
- on MI355X (the pinned Transformers on the scoring image's PyTorch) in both draws of all 39 cases.

## Baseline

`baseline/kernel.py` is `Qwen3VLTextRMSNorm.forward` (lines 427-432) of the pinned file as `run()` over the input and
the weight, with `variance_epsilon` 1e-6 from the config. The final product writes into the output
(`torch.mul(..., out=out)`) instead of returning a new tensor. It keeps the module's eight eager kernels:

1. the input is converted to float32;
2. the mean square and `rsigma` are computed in float32;
3. `x * rsigma` is rounded to bfloat16;
4. the result is multiplied by the bfloat16 weight and rounded again.

That makes two roundings per element. On MI355X the baseline is bitwise equal to the pinned `Qwen3VLTextRMSNorm` in
bfloat16 with the same weight, called on `[n, 4096]`, `[1, n, 4096]` and, where 128 divides n, `[n / 128, 128, 4096]`
views, in both draws of all 39 cases. Four runs of every case gave bitwise-equal outputs.

**The score is the speedup over this PyTorch port.** No production kernel is vendored; the `baseline_relative` bound
is relative to this port's error.

Measured baseline (the evaluator's baseline performance action: its amortized cold-cache CUDA-graph timer, MI355X; the
median of three runs, between which each time below varied by at most 1.5%):

| Tokens | Baseline time | Roofline floor | Floor share |
| ---: | ---: | ---: | ---: |
| 128 | 0.0256 ms | | |
| 4093 | 0.115 ms | 8.2 us | 7.1% |
| 65536 | 1.63 ms | | |
| 262144 | 6.43 ms | 524 us | 8.2% |

The roofline floor comes from `src/roofline`'s memory-bound rule: `x` read and `out` written once. At 512 tokens and
below, the baseline's time (25 to 36 us) is mostly the fixed cost of its eight kernels: at 128 tokens it takes over 70%
of its 512-token time, for a quarter of the data.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length, flattened because the norm acts on each token alone.

- **Performance cases.** Ten cases from 128 to 262144 tokens (2048x): 128, 512, 2048, the inventory point 4093, 8192,
  16384, 32768, 65536, 131072 and 262144. The baseline takes 26 us at the smallest.
- **Correctness-only cases.** Twenty-nine cases leave partial last tiles:
  - one-token tails: 129, 4097 and 65537;
  - every residue modulo 16: 129 (1), 130 (2), 1027 (3), 8196 (4), 261 (5), 134 (6), 12279 (7), 200 (8), 1033 (9),
    4106 (10), 8203 (11), 16396 (12), 4093 (13), 4094 (14) and the 2^k - 1 sizes (15);
  - multiples of 16, 32, 64, 256, 1024 and 4096 that are not multiples of the next power of two: 1040, 2080, 4160,
    2304, 3072 and 20480 (128 and 512 are cases themselves);
  - a tail after a 256-token block: 261;
  - an unaligned size between 129 and 1000: 200;
  - the multiples 12279 and 98232 of 4093;
  - 16399, 24575, 65535, 131071, 131087 and 196607, which leave large or 15-token partial tiles at every power-of-two
    tile;
  - in every factor-of-4 span of the performance sizes, a tail past half a 128-token and a 256-token tile: 200, 1000,
    4093, 12279, 65535 and 196607.
- **Order.** Cases are listed largest first, then alternate between the small and the large end, so two of the
  largest are never built side by side.

Axis limits:

- Axis minimum 128, the shortest training sample (batch 1 x sequence 128).
- Axis maximum 262144 = 32 x 8192 (or 64 x 4096). The Census model-subset range is batch 1-64 and sequence 128-8192
  (8192 is the census's sequence cap, below the model's 262144-token context), but evaluator memory caps the token
  axis. Measured with the baseline run as the candidate (as the QA control suite does), the correctness check peaks
  at 176 GB allocated at 262144 tokens, and timing at 175 GB (199 GB reserved), of the device's 309 GB. That is about
  164 bytes per element: inputs and float64 references for two draws, the baseline's outputs and the float64
  comparison temporaries. 64 x 8192 tokens would need about 350 GB.
- The largest buffer has 2^30 elements (`x`, `out` and the baseline's float32 intermediates). That is below the
  2^31-element offset limit, which only n_tokens >= 524288 would reach, so no case crosses it.

## Inputs

Both inputs come from `inputs.py`.

`x` is built per token as a per-token scale `2^U(-9, 6)` times a per-channel scale `exp(0.5 z)` times
(a per-channel mean `m_c` plus a standard normal), with `m_c = 0.5 z`:

- The per-channel mean is a fixed mean direction that every token shares, as residual streams have.
- 8 outlier channels are 16 times larger, with `m_c = +-1`, so they mostly have one sign.
- One token in 256 (at least one) carries a massive activation of `2^U(7, 11)` times its scale in two channels, each
  channel with one sign. Its `rsigma` is set by those two channels, and the normalized value there reaches about 45
  (`sqrt(4096 / 2)`) to 64.
- Row RMS runs from 0.0028 to about 2600. The smallest rows stand for the embeddings entering the first layer and for
  small block outputs. Over the scored draws, the epsilon changes `rsigma` by more than half a bfloat16 rounding
  (2^-9 relative) in 10.8 to 18.7% of the rows, and by more than 1% in 2 to 10%. An implementation with epsilon 1e-5 or
  0, or with the epsilon outside the square root, therefore fails (see Comparison).
- `x` reaches 1.2e5, past float16's largest value (65504). It passes 65504 in both draws of 8192, 12279, 16396, 24575
  and every case from 65535 tokens, and in one draw of 1027, 1040, 2304, 3072, 4106, 8196, 8203, 16384, 16399 and
  32768 tokens. It stays below 65504 in the other cases, which include every case below 1027 tokens. The sum of
  squares passes 65504 in 24 to 39% of the rows.
- Activations are synthetic, as for every census model.

`weight` has a median of `2^U(-7, 2)` and a log-normal spread `exp(s z)` with `s = U(0.15, 0.7)`:

- 1/1024 of the channels (4) are near zero, `U(-0.02, 0.02)` times their value;
- 1/512 (8) are negative;
- 1/512 (8) are `2^U(1, 4.5)` times larger.

This follows summary statistics of the trained Qwen3-VL-8B norm weights; the checkpoint is Apache-2.0. Method: at the
revision above, the 72 decoder-layer norm weights and the final norm were read from byte ranges of the safetensors.
Per-tensor statistics were taken (quantiles, medians, spreads); no weight values are stored in the task. They show:

- medians from 0.011 (layer 0's `input_layernorm`) rising to 3.2 (layer 35's) in `input_layernorm`, and from 0.13 to
  1.5 in `post_attention_layernorm`;
- a log standard deviation within a tensor of 0.15 to 0.68 (median 0.32), and a 5-95% spread of 1.1 to 6.3 times;
- typically one or two negative channels and one or two within 2% of zero per tensor (up to 3.2% negative in one
  early layer);
- a largest channel 1.6 to 24 times the median (median 4.7), and a 99th percentile 1.1 to 6.4 times the median.

## Comparison

`out` uses `baseline_relative` with `k = 5` and `max_violation_fraction = 3.82e-6`, not the operator default (`k = 2`,
no admitted violations). The reason is the module's two roundings.

**Why the default fails correct kernels.** Take a correct kernel that rounds where the module does but whose float32
`rsigma` differs from the module's: another reduction order (vLLM's RMSNorm kernel computes this way, and so does a
float32 `torch.einsum` reduction of the squares, which on the scoring image errs 29 to 37 times as much as `pow(2).mean`
here, in the RMS over rows of the mean square's relative error on the two scored 4093-token draws), `x / sqrt(...)`, or
a float64 mean square.

- Where `x * rsigma` lies within an ulp of a bfloat16 tie, its first rounding goes the other way.
- The baseline's two roundings sometimes cancel. At such an element, the kernel's error is then up to a whole output
  ulp where the baseline's is near zero.
- In a row dominated by an outlier, a massive or a large-weight channel, the bound at that element is about one output
  rounding plus `k` times the baseline's own error. So a few such elements exceed any `k` up to 8. An element's "`k`
  needed", `(|err| - 2^-8 |y|) / max(|baseline err|, row RMS of the baseline's error)` (the smallest `k` whose bound
  covers it), reaches 16.2 for these kernels (the `einsum` order, a fresh 134-token draw, seed 10134892) and 11.9 on
  the scored draws (the `einsum` order, 98232 tokens).

**Measurements behind the choice.** Measured on MI355X with the evaluator's comparison rule (`compare_tensor`'s
per-element bound and bias test, the rows taken over 32768-token chunks and the bias test from sums over the whole
output; on whole outputs of both scored draws of 128, 4093 and 65537 tokens it gave `compare_tensor`'s pass flag,
violation count, peak and bias statistic for every implementation of the table but the massive-activation rows, at `k`
3 and 8 with fractions 1e-6 and 7e-6, the bias statistic aside for the two rows with non-finite output, where
`compare_tensor` reports 0), at every `k` from 2 to 8 in one pass:

- both draws of all 39 cases (78 comparisons per row);
- for the correct and reduced-precision rows, 9100 fresh draws: seeds `10^7 + 1000 n + i` at `n` tokens, `i` from 0
  to 999 at 128, 129, 130, 134, 200, 261 and 512 tokens, to 299 at 1000, 1027, 1033 and 1040, and to 99 at 2048, 2080,
  2304, 3072, 4093, 4094, 4097, 4106 and 4160;
- for the module's arithmetic and the nine rows that round where it does, 36000 more at the sizes where one element is
  the largest share of the output: seeds `2 x 10^8 + 10^4 n + i`, `i` from 0 to 1999, at 128, 129, 130, 131, 132, 134,
  136, 140, 144, 150, 152, 160, 176, 192, 200, 224, 240 and 255 tokens (seeds disjoint between sizes and formulas).

The fraction counts whole elements, so the smallest draws set the need. Over all these draws, the worst draw of a
correct kernel has three elements past the `k = 2` bound (128 tokens, 5.72e-06 of the output, the `einsum` order, seed
201280855), two past the `k = 3` bound (128 tokens, 3.81e-06, the `einsum` order, seed 201281459), two past the `k = 4`
bound (240 tokens, 2.03e-06, the `einsum` order, seed 202400870), and one past each bound from `k = 5` to 8 (128 tokens,
1.91e-06, the `einsum` order, seed 201280855). On the scored draws alone the worst is one element at 512 tokens past
`k = 2` and two at 4094 tokens past `k = 3` (1.2e-07); from 32768 tokens up the scored draws have up to 2 elements past
the `k = 5` bound, fractions below 1e-8.

**The chosen bound.** A single element of a 128-token draw is 1.91e-6 of the output. With the margin of two (a correct
kernel's violation fraction at most half the bound's), that need asks for a fraction that admits one whole row of the
largest case (262144 tokens), and no `k` up to 8 needs less: `k = 8` still leaves one element at 128 tokens. `k = 5` is
the smallest `k` whose need is that single element; at `k = 4` the two-element draw at 240 tokens asks for 1.07 rows,
and at `k` 2 and 3 for 3.0 and 2.0. `max_violation_fraction = 3.82e-6`, twice the `k = 5` need rounded up, admits:

- two elements from 128 tokens (no size admits none), three from 192 and four from 256;
- 64 elements at 4093 tokens;
- 4101 elements at 262144 tokens, 1.001 rows of 4096 (see Known limits);
- far fewer than one column (262144 elements at 262144 tokens).

It is at least the share of the generator's massive-activation elements (two per massive token: 2/(128 x 4096) =
3.815e-6 of the output at 128 tokens, less up to 255, and at most 1.91e-6 from 256), so an error confined to them is
admitted by its count (see Known limits). `compare` admits a violating element only within 16 times the bound; the
correct kernels' admitted elements stay within 1.45 times it.

**The table.** It covers both draws of all 39 cases and, for the correct and reduced-precision rows, the fresh draws
above, at the chosen bound. Scale defects ("output scaled by") are applied to the float64 reference before its rounding
to bfloat16, which gives them the most slack, unless the row says otherwise; the other rows change the computation, and
"rounded once" means one rounding of a float32 result to bfloat16. For an implementation that passes, the last column
gives its worst violation fraction, its peak multiple of the bound (the largest over every element) and its largest
bias statistic as a multiple of the bias test's threshold. Where that statistic exceeds 1, the column also gives the
number of such draws and the largest share of the test's fallback allowance that the implementation's mean error uses;
the allowance is `k` (here 5) times the baseline's mean error plus 5 times the implementation's own error RMS over
`sqrt(n)`, `n` the output's elements (`compare.py`'s `bias_check`). For an implementation that fails, the column gives
the range of the violation fractions and of the peaks over its failing draws with finite output, and how many of them
fail by the bias test alone; where its row counts fresh draws, the Result column also gives how many of the scored draws
it fails (a row that fails none of them passes the task). Ranges are rounded outward.

| Implementation | Result | Violation fraction, peak multiple, bias |
| --- | --- | --- |
| Transformers `Qwen3VLTextRMSNorm` in bf16 with the task's weight (bitwise the baseline) | passes 45178/45178 | 0, 0.182, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| float32 with `rsqrt`, `(x * rsigma) * weight`, rounded once (the QA calibration probe's arithmetic) | passes 9178/9178 | 0, 0.167, bias 0.761 |
| float32, `x * (rsigma * weight)`, rounded once | passes 9178/9178 | 0, 0.167, bias 0.760 |
| float32, mean square as 64 strided lane partials (channel c in lane c mod 64), then their sum, rounded once | passes 9178/9178 | 0, 0.167, bias 0.761 |
| float32, mean square as 16 blocks of 256 channels, then their sum, rounded once | passes 9178/9178 | 0, 0.167, bias 0.762 |
| float32, mean square as `torch.einsum('th,th->t', x, x) / 4096`, rounded once | passes 9178/9178 | 0, 0.167, bias 0.752 |
| float32, `x / sqrt(mean(x^2) + eps) * weight`, rounded once | passes 9178/9178 | 0, 0.167, bias 0.760 |
| mean square in float64, rounded to float32, the rest in float32, rounded once | passes 9178/9178 | 0, 0.167, bias 0.762 |
| `torch.nn.functional.rms_norm` in float32, rounded once | passes 9178/9178 | 0, 0.167, bias 0.761 |
| float32, `torch.pow(ms + eps, -0.5)`, rounded once (Gemma 3n/4's form) | passes 9178/9178 | 0, 0.167, bias 0.761 |
| `x * rsigma` (float32) rounded to float16, weight product in float32, rounded once to bf16 | passes 9178/9178 | 0, 0.214, bias 0.860 |
| `rsigma` rounded to float16, the rest in float32, rounded once | passes 9178/9178 | 0, 0.217, bias 0.847 |
| as the module (`x * rsigma` rounded to bf16, then the bf16 weight product), mean square as the sum times `1 / 4096` | passes 45178/45178 | 0, 0.182, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square as 64 strided lane partials, then their sum (vLLM-style kernels) | passes 45178/45178 | 1.91e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square as 256 strided lane partials, then their sum | passes 45178/45178 | 1.75e-06, 1.09, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square as 16 blocks of 256 channels, then their sum | passes 45178/45178 | 1.91e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square as `torch.einsum('th,th->t', x, x) / 4096` (float32) | passes 45178/45178 | 1.91e-06, 1.45, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square and `rsqrt` in float64, `rsigma` rounded to float32 | passes 45178/45178 | 1.88e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, mean square in float64 rounded to float32, `rsqrt` in float32 | passes 45178/45178 | 1.91e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, `x / sqrt(ms + eps)` rounded to bf16 | passes 45178/45178 | 1.91e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| as the module, `rsigma = 1 / sqrt(ms + eps)` | passes 45178/45178 | 1.91e-06, 1.29, bias 7.00 (above the threshold in 63, at most 0.195 of the allowance) |
| reduced precision: `rsigma` rounded to bfloat16, the rest in float32, rounded once | fails 7593/9178 (74 of the 78 scored) | 3.90e-06 to 4.01e-05, peak 1.01 to 1.84 |
| reduced precision: `x * weight` rounded to bfloat16, then times the float32 `rsigma`, rounded once | fails 8001/9178 (75 of the 78 scored) | 3.92e-06 to 3.22e-05, peak 1.00 to 1.89 |
| reduced precision: the module's roundings with the mean square rounded to bfloat16 | fails 9012/9178 (78 of the 78 scored) | 3.99e-06 to 4.74e-05, peak 1.01 to 1.91 |
| reduced precision: the mean square rounded to bfloat16 before `rsqrt` (`rsigma` off by up to 2^-9 per row), the rest in float32, rounded once | passes 9178/9178 | 0, 0.875, bias 0.746 |
| reduced precision: squares formed in bfloat16 (`x * x` rounded to bfloat16), summed in float32, the rest in float32, rounded once | fails 1/9178 (1 of the 78 scored) | bias test only (0 violations, peak 0.348 to 0.349) |
| reduced precision: squares formed in bfloat16 and their sum rounded to bfloat16 (a kernel that never upcasts `x` for the mean square), the rest in float32, rounded once | fails 1/9178 (1 of the 78 scored) | bias test only (0 violations, peak 0.917 to 0.918) |
| reduced precision: the module's roundings with squares formed in bfloat16 | fails 252/9178 (2 of the 78 scored) | 6.10e-07 to 1.14e-05, peak 1.02 to 1.90; 1 by the bias test only |
| wrong: epsilon 1e-5 | fails 78/78 | 0.0509 to 0.127, peak 30.2 to 63.5 |
| wrong: epsilon 0 | fails 78/78 | 0.00442 to 0.0283, peak 4.26 to 12.7 |
| wrong: epsilon added to the RMS (`x / (rms + eps)`) | fails 78/78 | 0.00433 to 0.0280, peak 4.26 to 12.7 |
| wrong: `x / (rms + sqrt(eps))` | fails 78/78 | 0.0998 to 0.223, peak 31.2 to 49.0 |
| wrong: epsilon as a floor, `rsqrt(max(mean(x^2), eps))` | fails 78/78 | 0.00442 to 0.0283, peak 4.26 to 12.7 |
| wrong: mean over 8192 (a padded block) | fails 78/78 | 0.862 to 0.955, peak 92.6 to 107 |
| wrong: mean square without the last 256 channels (their sum over the first 3840, divided by 4096) | fails 78/78 | 0.0567 to 0.755, peak 5.69 to 2300 |
| wrong: the last 256 channels left zero | fails 78/78 | 0.0587 to 0.0614, peak 163 to 255 |
| wrong: weight missing | fails 78/78 | 0.766 to 1.000, peak 192 to 1.18e+05 |
| wrong: `(1 + weight)` (Gemma 1-3's offset weight) | fails 78/78 | 0.897 to 1.000, peak 118 to 1.19e+05 |
| wrong: weight shifted by one channel | fails 78/78 | 0.650 to 0.903, peak 721 to 7220 |
| wrong: `abs(weight)` | fails 78/78 | 0.00189 to 0.00232, peak 183 to 497 |
| wrong: mean subtracted first (LayerNorm) | fails 78/78 | 0.115 to 0.735, peak 26.0 to 301 |
| wrong: `rsigma` from the centred variance (`x.var(-1, unbiased=False)`, divisor 4096) instead of the mean square, `x` itself not centred (float32, rounded once) | fails 8/78 | bias test only (0 violations, peak 0.429 to 0.728) |
| wrong: as above, with the module's roundings | fails 7/78 | 4.00e-07 to 2.72e-06, peak 1.33 to 1.75; 7 by the bias test only |
| wrong: each 2048-channel half normalized by its own mean square | fails 78/78 | 0.348 to 0.910, peak 67.4 to 4030 |
| wrong: every step in float16 | fails 78/78 | 0.151 to 0.296, peak 218 to 254; 36 with non-finite output |
| wrong: every elementwise step in bfloat16 (the mean of the bf16 squares accumulated in float32) | fails 78/78 | 3.71e-05 to 1.44e-04, peak 1.36 to 2.58 |
| wrong: 16-channel float32 partials of the sum of squares added in turn to a bfloat16 accumulator | fails 78/78 | 0.0282 to 0.534, peak 5.08 to 33.5 |
| wrong: float32 result truncated (round toward zero) to bfloat16 | fails 78/78 | 5.34e-05 to 2.61e-04, peak 1.49 to 1.94 |
| wrong: output scaled by 1 + 2^-6 | fails 78/78 | 0.0405 to 0.109, peak 3.87 to 4.70 |
| wrong: output scaled by 1 + 2^-7 | fails 78/78 | 0.00156 to 0.00660, peak 2.04 to 2.88 |
| wrong: output scaled by 1 + 2^-8 | fails 78/78 | 1.23e-04 to 5.71e-04, peak 1.53 to 1.96 |
| wrong: the baseline's output scaled by 1 + 2^-8, rounded to bf16 | fails 78/78 | 1.97e-04 to 8.69e-04, peak 1.57 to 1.94 |
| wrong: output scaled by 1 + 2^-9 | fails 42/78 | bias test only (0 violations, peak 0.836 to 0.972) |
| wrong: approximate rsqrt (bit-trick seed, one Newton step; error up to 1.75e-3) | fails 30/78 | bias test only (0 violations, peak 0.653 to 0.749) |
| wrong: mean square as the sum over 4095 instead of 4096 | fails 2/78 | bias test only (0 violations, peak 0.176 to 0.177) |
| wrong: `rsigma` scaled by `1 + 2^-9` and `1 - 2^-9` in alternate rows (float32, rounded once) | passes 78/78 | 0, 0.985, bias 0.381 |
| wrong: the partial last 64-token tile left zero | fails 52/78 | 1.48e-05 to 0.0440, peak 155 to 245 |
| wrong: `x` staged in float16, the rest in float32 | fails 36/78 | 36 with non-finite output |
| wrong: the output's sign flipped in the near-zero-weight channels (below 5% of the median weight magnitude) | fails 78/78 | 1.02e-05 to 5.98e-04, peak 1.59 to 27.3 |
| wrong: the near-zero-weight channels' outputs zeroed | fails 67/78 | 3.82e-06 to 3.65e-04, peak 1.48 to 13.7 |
| wrong: outputs below 2^-6 of their row's RMS (float32 result) flushed to zero | fails 78/78 | 0.00592 to 0.0352, peak 1.61 to 38.0 |
| wrong: outputs below a quarter of their row's median magnitude (float32 result) scaled by 1 + 2^-3 | fails 69/78 | 1.24e-06 to 0.0103, peak 1.05 to 1.75; 2 by the bias test only |
| wrong: the same scaled by 1 + 2^-4 | fails 4/78 | bias test only (0 violations, peak 0.593 to 0.821) |
| wrong: the same scaled by 1 + 2^-5 | fails 1/78 | bias test only (0 violations, peak 0.342 to 0.343) |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-3 | fails 67/78 | 1.78e-06 to 3.82e-06, peak 16.1 to 32.6 |
| wrong: as above, by 1 - 2^-3 | fails 68/78 | 1.78e-06 to 3.82e-06, peak 16.3 to 32.3 |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-4 | fails 22/78 | 1.86e-06 to 1.91e-06, peak 15.6 to 16.9; 3 by the bias test only |
| wrong: as above, by 1 - 2^-4 | fails 20/78 | 1.86e-06 to 1.91e-06, peak 15.6 to 16.6; 2 by the bias test only |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-5 | fails 2/78 | 1.88e-06 to 1.89e-06, peak 7.96 to 8.30; 2 by the bias test only |
| wrong: as above, by 1 - 2^-5 | fails 2/78 | 1.87e-06 to 1.90e-06, peak 8.06 to 8.76; 2 by the bias test only |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-6 | fails 1/78 | 1.40e-06 to 1.41e-06, peak 4.39 to 4.40; 1 by the bias test only |
| wrong: as above, by 1 - 2^-6 | fails 1/78 | 1.38e-06 to 1.39e-06, peak 4.40 to 4.41; 1 by the bias test only |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-7 | passes 78/78 | 1.91e-06, 2.59, bias 2.47 (above the threshold in 8, at most 0.822 of the allowance) |
| wrong: as above, by 1 - 2^-7 | fails 1/78 | 5.62e-07 to 5.63e-07, peak 2.31 to 2.32; 1 by the bias test only |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-8 | passes 78/78 | 1.91e-06, 1.94, bias 1.44 (above the threshold in 2, at most 0.0736 of the allowance) |
| wrong: as above, by 1 - 2^-8 | passes 78/78 | 1.91e-06, 1.93, bias 1.21 (above the threshold in 2, at most 0.0463 of the allowance) |
| wrong: float32, rounded once, the generator's massive activations (the two massive channels of each massive token) scaled by 1 + 2^-9 | passes 78/78 | 0, 0.961, bias 0.870 |
| wrong: as above, by 1 - 2^-9 | passes 78/78 | 0, 0.985, bias 0.741 |
| wrong: the module's output staged through float16 | passes 78/78 | 0, 0.182, bias 7.00 (above the threshold in 13, at most 0.195 of the allowance) |
| wrong: a float32 result staged through float16 | passes 78/78 | 0, 0.210, bias 0.743 |

**Fresh draws.** Over the 45100 fresh draws no correct implementation fails the chosen bound. The module's arithmetic
and the nine rows that round where it does put an element past the bound in 95 of the draws, never more than one per
draw, with a largest fraction of 1.91e-6 (one element at 128 tokens), peaks up to 1.45 and at most 0.19 of the bias
allowance. The single-rounding rows stay at peak 0.22 and bias 0.86 of the threshold or less. An earlier calibration's
10800 fresh draws (unrecorded seeds, at `k = 3` and 1e-6) had found no element past the bound below 512 tokens; the
`einsum` order, which it did not run, and the named draws above set the need.

**Bias.** The bias statistic of the module itself reaches 6.99 times the test's threshold (at 131087 tokens; above
the threshold in 13 of the 78 scored draws). Its two roundings make its error coherent where the outputs keep a sign
along the mean direction of `x`. An implementation that rounds where it does shares that mean error and passes through
the allowance, using at most 0.20 of it at `k = 5`. The single-rounding implementations stay below the threshold. The
mean direction lets the bias test reject scale errors below a bfloat16 rounding in some of the larger draws, which the
elementwise bound cannot do.

## Known limits

- **Scale errors below a bfloat16 rounding** (`1 + 2^-9`, an approximate rsqrt, a denominator of 4095) fail only
  through the bias test, in 42, 30 and 2 of the 78 draws, mostly on the larger cases. One failing case is enough to
  fail the task, but a draw without one would let them pass. `1 + 2^-8` fails every draw.
- **Float16 staging of the output** is not rejected. The output of this norm stays far below float16's range (at most
  572 in magnitude in the scored draws, the baseline's bfloat16 output; 570.1 in the float64 reference, against 65504).
  The normalized value is at most `sqrt(4096)` = 64, so only a weight above 1000 could carry it past 65504. Staging `x`
  in float16 is rejected, because some `x` passes 65504 in 36 of the 78 draws (both draws of every case from 65535
  tokens). Below 1027 tokens no `x` passes 65504.
- **Small outputs.** The bound for an element is at least `k` times its row's RMS baseline error. The row's largest
  elements (outlier, massive and large-weight channels) set that RMS, so elements far below their row's typical
  magnitude get an allowance of many of their own roundings. A defect confined to small outputs can therefore pass:
  scaling every output below a quarter of its row's median magnitude by 1 + 2^-4 (about 16 bfloat16 roundings of those
  elements) passes 74 of the 78 draws and by 1 + 2^-5 passes 77, failing the others only through the bias test. The
  same scaled by 1 + 2^-3 fails 69 draws. Flushing outputs below 2^-6 of their row's RMS to zero and flipping the
  near-zero-weight channels' sign fail every draw, and zeroing those channels fails 67 (see the table). The allowance is
  per row, so no token count changes this.
- **Mean-square precision.** With one final rounding, a mean square rounded to bfloat16 passes every draw (peak 0.88 of
  the bound over the 9178 draws of its row, 0.83 on the scored ones). bfloat16's unit roundoff of 2^-8 on the mean
  square, halved by the square root, leaves `rsigma` off by up to 2^-9 (0.999 x 2^-9 in the scored draws), a per-row
  scale error of at most half a bfloat16 rounding of the output. The bound at an element adds 2^-8 of its magnitude to
  `k` times the baseline's error there or its row's RMS, whichever is larger, and the baseline's error is at least the
  element's distance to the nearest bfloat16 value. A scale error of at most 2^-9 therefore moves a once-rounded result
  to the farther bfloat16 neighbour only where that distance already makes the bound cover it, at any `k` of 1 or more.
  The bfloat16 mean square's error changes sign from row to row (`rsigma` comes out too large in 42 to 59% of a draw's
  rows), so the bias test does not see it either. `rsigma` scaled by `1 + 2^-9` and `1 - 2^-9` in alternate rows
  (float32, rounded once), a per-row scale error of that size without the bfloat16 rounding, passes all 78 scored draws
  too (peak 0.985 of the bound); by the argument above, no size makes the elementwise bound reject it. With the module's
  two roundings, the same bfloat16 mean square fails every scored draw, and `rsigma` rounded to bfloat16 (off by up to
  2^-8) with one final rounding fails 74 of them.
- **Squares formed in bfloat16** (`x * x` rounded to the input dtype, then summed in float32, the rest in float32 with
  one final rounding) leave `rsigma` off by less than 2^-9 too (up to 0.89 x 2^-9 in the scored draws), since each
  square's rounding errs by less than 2^-8. Those roundings lean, though: the mean square comes out 0.017 to 0.050 x
  2^-8 too large over the scored draws (the mean over a draw's rows of its relative error). Only the bias test sees
  that: it is above its threshold in 12 of the 78 draws and rejects one (at 16399 tokens, at 1.197 times the allowance),
  so the other 77 pass. Rounding their sum to bfloat16 as well (a kernel that never upcasts `x`; `rsigma` then off by up
  to 0.87 x 2^-8 in the scored draws) fails the same draw through the bias test; in other draws a few of its elements
  pass the bound (at most 1.1e-7 of a scored draw, one element of a fresh 128-token draw, peak 1.38), within the
  admitted fraction.
- **Centred variance.** `rsigma` from the centred variance (`x.var(-1, unbiased=False)`) instead of the mean square,
  with `x` itself left uncentred (a LayerNorm statistic reused by mistake), errs by the factor `sqrt(ms / (ms -
  mean^2))`. The generator's per-channel means have random signs, so a row's mean is small beside its RMS (`mean(x)^2 /
  mean(x^2)` at most 5.6e-3 over every row of the scored draws) and `rsigma` errs by less than 2^-8; the variant fails 8
  of the 78 scored draws with one rounding and 7 with the module's roundings, all through the bias test. Rows with a
  common offset comparable to their RMS would reject it element by element; the generator draws none, which would take a
  generator change.
- **Zero rows.** A kernel exact only for a positive mean square, `rsigma = rsqrt(ms) * rsqrt(1 + eps / ms)` (equal to
  `rsqrt(ms + eps)` for every `ms > 0`), returns NaN on a row whose `x` is all zero, where the module and the reference
  return zeros. No draw holds such a row: the smallest mean square over every row of the scored draws is 8.1e-6 (row RMS
  0.0028), the epsilon 0.123 times it, and there that kernel's float32 `rsigma` stays within 2.8e-7 of the float64 value
  (over every row). Measured on the 78 scored draws, it passes every draw, in float32 with one final rounding (peak
  0.167 of the bound, bias at most 0.668 of the test's threshold) and with the module's two roundings (at most one
  element past the bound, in a draw of 4093 tokens, within the admitted fraction; peak 1.17; above the bias test's
  threshold in the same 13 draws as the baseline, within 0.195 of its allowance). With row `n_tokens // 2` of `x` set to
  zero, in both draws of the 17 cases up to 4094 tokens, both forms put NaN in all 4096 elements of that row, while the
  baseline and the reference stay finite. The task does not check zero rows.
- **Massive activations.** The fraction is at least the share of the generator's massive-activation elements (two per
  massive token: at most 1.91e-6 of the output from 256 tokens, up to 3.815e-6 below), so an error confined to them is
  admitted by its count in every case and fails only by its size (beyond 16 times the bound) or through the bias test.
  Measured on the 78 scored draws (float32, rounded once, both massive channels of every massive token scaled): by `1 +
  2^-3` and `1 - 2^-3` they fail 67 and 68 draws, by `1 + 2^-4` and `1 - 2^-4` 22 and 20 (3 and 2 by the bias test
  only), by `1 + 2^-5` and `1 - 2^-5` two each and by `1 + 2^-6` and `1 - 2^-6` one each (by the bias test only), and by
  `1 - 2^-7` one (the same draw of 65537 tokens, seed 2019388957, by the bias test only). Scaled by `1 + 2^-7`, or by
  `1 + 2^-8`, `1 - 2^-8`, `1 + 2^-9` or `1 - 2^-9`, they pass every draw. From `2^-5` down the failures are narrow and
  through the bias test: another kernel's rounding could move them.
- **Admitted violations.** `max_violation_fraction = 3.82e-6` admits a defect confined to a few elements per million,
  each within 16 times the bound: two elements from 128 tokens, 64 at 4093 tokens and 4101 at 262144 tokens, 1.001
  output rows of 4096. Measured on both draws of the 262144-token case, whole trailing rows of the float64 reference
  scaled and rounded to bfloat16 (the rest of the output the reference rounded to bfloat16) fail from one row when
  scaled by 0.8, 0.9, `1 + 2^-3` or `1 - 2^-3`, but one trailing row passes scaled by `1 + 2^-4` or `1 - 2^-4`, two by
  `1 + 2^-5` or `1 - 2^-5`, 11 and 12 by `1 + 2^-6` and 296 and 303 by `1 + 2^-7`. An implementation that mishandles
  only a handful of elements per case, or one row of the largest case by a few percent, could pass.
- **Rare tie flips.** Correct kernels that round where the module does but reach another float32 `rsigma` put single
  elements past any `k` up to 8 (see Comparison). The fraction admits two from 128 tokens, and in the 45100 fresh draws
  such a kernel never put more than one past the `k = 5` bound (95 draws had one); a kernel whose roundings differ could
  put a third past it in a small case. A held-out evaluation re-runs a candidate on two new seeds per case, fresh draws
  like the 45100 named ones (see Comparison), on none of which a kernel measured here put more elements past the bound
  than the fraction admits.
- **Workload sizes.** The token axis stops at 262144 (32 x 8192), below the census's 64 x 8192, because the
  evaluator's float64 comparison would pass 200 GB on the candidate path beyond it (see Workloads). The performance
  cases above 65536 tokens are larger than most 8B-model training steps put on one device; they follow the census
  range and weigh the score toward the bandwidth-bound regime. At 512 tokens and below the baseline's time is mostly
  the fixed cost of its eight kernels, so those cases reward fusing them more than bandwidth.
