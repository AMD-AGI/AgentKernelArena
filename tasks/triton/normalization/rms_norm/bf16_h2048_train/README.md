# RMSNorm forward of Qwen3-30B-A3B, Qwen3-Omni-30B-A3B and Gemma 3n E4B in training (bfloat16, hidden size 2048)

`out = x * rsqrt(mean(x^2) + epsilon) * weight` over each token row of the decoder layers' RMSNorm, as a training step
runs it. How a kernel computes it is free as long as the result is the same function to the precision under
Comparison.

## Census origin

- Subset `model`; models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`),
  `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`,
  `thinker_config.text_config`) and `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, `text_config`). All three give `hidden_size` 2048 and `rms_norm_eps` 1e-6
  in bfloat16 (48, 48 and 35 decoder layers).
- Phase `train`, direction forward. Block: `Qwen3MoeRMSNorm`, the Qwen3 decoder layers' `input_layernorm` and
  `post_attention_layernorm` (the Omni thinker's `Qwen3OmniMoeThinkerTextRMSNorm` is the same code), and
  `Gemma3nRMSNorm` with its weight, Gemma 3n's `input_layernorm`, `post_attention_layernorm`,
  `pre_feedforward_layernorm`, `post_feedforward_layernorm` and `post_per_layer_input_norm`. Gemma 3n scales by the
  weight itself, not by `1 + weight`. The same class at this width also runs inside Gemma 3n's AltUp (`router_norm`)
  and LAuReL (`post_laurel_norm`) blocks, as part of those blocks.
- Inventory (MI355X, batch 1 x 4093 tokens): the two Qwen3 norms are 6.62% of each Qwen3 model's training floor each,
  13.24% together, and Gemma 3n's five norms 3.6 to 3.8% each, 18.49% together. The backward is 73.9% (Qwen3) and
  73.4% (Gemma 3n) of that, this forward the rest.

## Interface

- Inputs: `x [n_tokens, 2048]` bfloat16, the norm weight `weight [2048]` bfloat16 and the scalar `epsilon` (float32,
  default 1e-6, the models' value). Its domain is 0 to 2; correctness cases also set 0, 1e-5, 0.25 and 2.
- Output: `out [n_tokens, 2048]` bfloat16. No state is updated.

## Reference

`reference.py` computes `x * rsqrt(mean(x^2) + epsilon) * weight` in float64 with nothing rounded. It follows
`Qwen3MoeRMSNorm.forward` (lines 295-300 of the class at lines 285-303 of
`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py`) and `Gemma3nRMSNorm._norm` and `forward` (lines 139-142
and 144-148 of the class at lines 130-148 of `src/transformers/models/gemma3n/modeling_gemma3n.py`),
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. Check: the pinned `Qwen3MoeRMSNorm`,
`Qwen3OmniMoeThinkerTextRMSNorm` and `Gemma3nRMSNorm` run in float64 (their float32 casts promoted) matched
`reference.py` bitwise on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm forward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/normalization/rmsnorm.py` and `_triton_kernels/normalization/rmsnorm.py`). At hidden size 2048 its
dispatch picks a kernel by the token count: up to 8192 tokens a persistent kernel of `min(n_tokens, 256)` programs,
each taking every 256th row as one 2048-wide block, and above 8192 tokens a tiled kernel with 8 rows per program. Both
take the mean square and `x * rsigma * weight` in float32 and round once. The score is the speedup over this baseline.

`pytorch_baseline/kernel.py` is the Transformers module the kernel replaces: `Qwen3MoeRMSNorm.forward` (lines
295-300) as `run()`, writing the final product into the output. It rounds `x * rsigma` to bfloat16 before the
bfloat16 weight product, and is bitwise equal to the pinned `Qwen3MoeRMSNorm` and `Qwen3OmniMoeThinkerTextRMSNorm` in
bfloat16 on every scored draw. Gemma 3n's module keeps the weight product in float32 and rounds once. The PyTorch
baseline is timed beside the baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing); the bytes
are `x` read and `out` written once:

| Tokens | Bytes | Baseline | PyTorch baseline |
| ---: | ---: | ---: | ---: |
| 777 | 6.4 MB | 4.6 us | 32.7 us |
| 2058 | 16.9 MB | 8.3 us | 48.0 us |
| 4093 | 33.5 MB | 13.9 us | 70.4 us |
| 8192 | 67.1 MB | 24.4 us | 116.5 us |
| 20475 | 167.7 MB | 33.6 us | 268.1 us |
| 33024 | 270.5 MB | 54.1 us | 450.2 us |
| 81920 | 671.1 MB | 117.5 us | 1.038 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 81920 tokens (10 x 8192).

- Seven performance cases: 777, 2058, 4093 (the inventory point), 8192, 20475, 33024 and 81920 tokens. The largest
  timed and checked size is 81920.
- 40 correctness-only cases cover every residue of the token count modulo 32; every residue modulo 4 in each
  power-of-two bucket from 128 up and from 256 to 8192; every residue modulo 8 above 8192; partial last tiles of 1, 3
  and 7 rows past a multiple of 8 next to the maximum (81665, 81667, 81919) and of 1, 2 and 255 rows past a multiple of
  256 just below 8192 (7937, 7938, 8191); 8192 and 8193, on either side of the baseline's switch between its kernels;
  odd multiples of 16 to 256 above 4096 tokens; an odd size in every power-of-two bucket; 143, 255, 511 and 1023, one
  short of 144, 256, 512 and 1024; tails past half a 128- and a 256-token tile in each factor-of-4 span of the timed
  sizes; and 47129, 25 past a multiple of 2048 above half the maximum.
- `epsilon` takes 0, 2 and one of 1e-5 and 0.25 in each size range: below 256 tokens (133, 150, 240), from 256 to
  8192 (7937, 8191, 1031) and above 8192, next to the maximum (81665, 81667, 81904).
- Cases are listed largest first, large and small alternating.

## Inputs

Both tensors come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)`, stratified over the tokens (one exponent in each of `n_tokens` equal slices of
  the range, in random order), times a per-channel scale `exp(0.5 z)` times (a per-channel mean `m_c` plus a standard
  normal), `m_c = 0.5 z`: a mean direction every token shares. Eight outlier channels are 16x larger with
  `m_c = +-1`. One token in 256 (at least one) carries a massive activation of `2^U(7, 11)` times its scale in two
  channels.
- On the scored draws a row's RMS runs from 0.0028 to 3259. In the cases at epsilon 1e-6 the epsilon lowers `rsigma`
  by more than 2^-9 in 9.7 to 14.8% of a draw's rows and by more than 1% in 2.3 to 7.0%. `x` reaches 123904, past
  float16's 65504 (in both draws of 16 cases and in one draw of 4 more), and a row's sum of squares passes 65504 in
  28.8 to 34.2% of the rows of every draw.
- `weight`: a median of `2^U(-7, 1)` with a log-normal spread `exp(s z)`, `s = U(0.15, 0.7)`; 2 channels near zero
  (`U(-0.02, 0.02)` times their value), 4 negative and 4 `2^U(1, 4.5)` times larger. This follows per-tensor summary
  statistics of the 96 trained Qwen3-30B-A3B decoder norm weights (Apache-2.0), read from byte ranges of the
  safetensors at the revision above; no weight values are stored. In the 94 other than the first two layers' input
  norms: medians of `|w|` 0.0151 to 1.83; log spread, `(ln P90 - ln P10 of |w|) / 2.563`, 0.023 to 0.550 (the
  standard deviation of `ln |w|` 0.178 to 0.662); largest channel 1.28 to 9.70 times the median `|w|`; 0 to 2
  negative channels and 0 to 2 below 2% of the median `|w|`. The first two layers' input norms are wider (medians of
  `|w|` 0.001038 and 0.01093; 847 and 170 negative channels). The Gemma 3n and Qwen3-Omni checkpoints' licenses do not
  allow reading their values, so the same distribution stands for them.

## Comparison

`out` uses `tolerance` with `atol` 0 and `rtol` `3.25 x 2^-8`: every element within `4.25 x 2^-8` of the reference's
magnitude (`rtol` plus one bfloat16 unit roundoff), with no violation admitted at any size. The default
`baseline_relative` bound does not fit the model's own arithmetic: the Qwen3 modules round `x * rsigma` to bfloat16
and then the weight product, so their error reaches two roundings where the baseline's single rounding leaves at most
one, and against the baseline they need `k` up to 172 on the scored draws, beyond any `k` up to 8. The rule: twice the
error of a correct implementation stays within the bound. Implementations that round once (the statistics in float32
or float64, in other summation orders, with `rsqrt` or a division) stay within about `1.0 x 2^-8` of an element's
magnitude, and those that round twice (at the modules' points, or the weight product first) within
`(1 + 2^-8)^2 - 1`, about `2.004 x 2^-8`. Measured on the 94 scored and 2195 fresh draws, the largest error was at most
`1.989 x 2^-8`, 0.468 of the bound.
