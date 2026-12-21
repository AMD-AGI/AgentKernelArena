# RMSNorm forward of Gemma 3 27B in training (bfloat16, hidden size 5376, scale `1 + weight`)

`out = x * rsqrt(mean(x^2) + 1e-6) * (1 + weight)` over each token row of the decoder layers' RMSNorm, as a training
step runs it. Gemma 1-3 store the norm weight as an offset from one (it initializes to zeros) and scale by `1 + weight`.
The module forms `1 + weight` and the product in float32 and rounds the result to bfloat16 once. How a kernel computes
it is free as long as the result is the same function to the precision under Comparison.

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  `config.json` `text_config`: `hidden_size` 5376, 62 decoder layers, bfloat16). The config does not set `rms_norm_eps`,
  so `Gemma3TextConfig`'s default of 1e-6 applies.
- Phase `train`, direction forward. Block: `Gemma3RMSNorm`, the decoder layers' `input_layernorm`,
  `post_attention_layernorm`, `pre_feedforward_layernorm` and `post_feedforward_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): the four norms are 5.62%, 5.62%, 5.40% and 5.40% of the model's training
  floor, 22.0% together; 73.5% of that is the backward, 26.5% this forward.

## Interface

- Inputs: `x [n_tokens, 5376]` bfloat16 and the stored norm weight `weight [5376]` bfloat16; the module scales by
  `1 + weight`.
- Output: `out [n_tokens, 5376]` bfloat16. No state is updated.
- The epsilon is a constant of the task, 1e-6, not an input.

## Reference

`reference.py` computes `x * rsqrt(mean(x^2) + 1e-6) * (1 + weight)` in float64, 16384 tokens at a time, with nothing
rounded. It follows `Gemma3RMSNorm._norm` and `forward` (lines 142-143 and 145-150 of the class at lines 136-153 of
`src/transformers/models/gemma3/modeling_gemma3.py`, huggingface/transformers at
`e41087b973a6542ad64f341b68ed8991b0318e22`). Check: the pinned module run in float64 (its `.float()` casts promoted)
matched `reference.py` bitwise on every scored draw on MI355X.

## Baseline

`baseline/kernel.py` is `Gemma3RMSNorm._norm` and `forward` of the pinned file as `run()`, with the epsilon as a
constant and the final `type_as` conversion written into the output. It keeps the module's eager kernels: `x` and the
weight converted to float32, the mean square, `rsqrt`, the product with `1.0 + weight` in float32 and one rounding to
bfloat16. It is bitwise equal to the pinned module in bfloat16, called on `[n_tokens, 5376]` and `[1, n_tokens, 5376]`,
on every scored draw. No production kernel on `main` computes this block alone: its RMSNorm kernels multiply by the
weight itself, and its kernels with a `1 + weight` norm fuse it into larger operators (query and key norms with RoPE and
the KV-cache write, whole decoder layers). **The score is the speedup over this port.**

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing); the bytes are
`x` read and `out` written once:

| Tokens | Bytes | Baseline |
| ---: | ---: | ---: |
| 128 | 2.75 MB | 34.2 us |
| 2048 | 44.0 MB | 95.6 us |
| 4093 | 88.0 MB | 160.9 us |
| 8192 | 176.2 MB | 309.2 us |
| 16384 | 352.3 MB | 620.1 us |
| 32768 | 704.6 MB | 1.193 ms |
| 65536 | 1.41 GB | 2.300 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 128, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest timed
  and checked size is 65536.
- 39 correctness-only cases. Together with the performance cases they cover every residue of the token count modulo 32,
  every residue modulo 4 in each power-of-two bucket from 1024 up, an odd size in each bucket from 128 up, odd multiples
  of 16 to 512 above 4096 tokens (4112 to 4608), tails past half a 128- and a 256-token tile in each factor-of-4 span of
  the timed sizes, 31 past a multiple of 2048 (2079, 49183), 143 (one short of 144), one-token tails past 128 and 8192,
  and 65281, 65283 and 65535 (1, 3 and 255 past a multiple of 256) and 65522 (18 past a multiple of 32) next to the axis
  maximum.
- Two cases, `t150_f16` and `t65522_f16`, carry inputs and outputs past float16's largest value (below).
- Cases are listed largest first, large and small alternating.

## Inputs

Both tensors come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)`, stratified over the tokens (one exponent in each of `n_tokens` equal slices of
  the range, in random order), times a per-channel scale `exp(0.5 z)` times (a per-channel mean `m_c` plus a standard
  normal), `m_c = 0.5 z`: a mean direction every token shares. Eight outlier channels are 16x larger with `m_c = +-1`.
  One token in 256 (at least one) carries a massive activation of `2^U(7, 11)` times its scale in two channels.
- `weight` is drawn through its scale `1 + weight`: a median of `2^U(-5, 6)` with a log-normal spread `exp(z)`; 84
  channels near zero (`U(-0.02, 0.02)` times their value), 42 negative and 21 `2^U(3, 6)` times larger; `weight` is the
  scale minus one, rounded to bfloat16, so it lies on both sides of -1 and 0. The weight is synthetic: the Gemma license
  rules out reading the checkpoint's values, and the config's initialization (zeros) would hide the offset.
- In the cases whose id ends in `_f16` the scale's median is `2^6`, the first massive channel's scale is `2^12` and one
  massive token's activation there is `2^17`.
- On the scored draws a row's RMS runs from 0.0028 to 2266. The epsilon moves `rsigma` by more than 2^-9 in 12.1 to
  15.7% of each draw's rows and by more than 1% in 4.35 to 8.54%. `x` passes float16's 65504 in both draws of 12 cases
  (the two `_f16` cases, 4093, 8206, 20506 and every case from 24563 tokens up) and in one draw of 10 more, and `out` in
  both draws of the two `_f16` cases (up to 3.00e5) and in one draw of 1058 tokens.

## Comparison

`out` keeps the default bound, `baseline_relative` with `k` 2 and no violation admitted. The baseline rounds once from
float32, so the bound at an element is at least `k` times its distance to the nearest bfloat16 value, plus `2^-8` of its
magnitude. The implementations measured round once from float32 or float64 arithmetic, with the statistics in several
summation orders (strided and blocked partials, a dot product, float64) and `rsqrt` or a division; on the scored draws
and 582 fresh ones they stayed within 0.334 of the bound, within 0.67 with their errors doubled, and their bias
statistic below 0.76 of the bias test's threshold. Forming `1 + weight` in bfloat16, or rounding `x * rsigma` or
`rsigma` to bfloat16 before the last product, adds a rounding the module does not do: such implementations fail on every
scored draw.
