# RMSNorm forward of the Gemma 4 31B text model in training (bfloat16, hidden size 5376)

`out = weight * x * (mean(x^2) + epsilon)^(-1/2)` over each token row of the decoder layers' RMSNorm, as a training
step runs it: computed in float32 and rounded to bfloat16 once. How a kernel computes it is free as long as the result
is the same function to the precision under Comparison.

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`, `config.json` `text_config`: `hidden_size` 5376, `rms_norm_eps` 1e-6,
  60 decoder layers, bfloat16).
- Phase `train`, direction forward. Block: `Gemma4RMSNorm` (`with_scale` true), the decoder layers'
  `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm` and `post_feedforward_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens), over the 50 sliding-window and 10 full-attention layers:
  `input_layernorm` and `pre_feedforward_layernorm` are 4.30% of the model's training floor each,
  `post_attention_layernorm` and `post_feedforward_layernorm` 4.13% each, 16.9% together; 73.5% of that is the
  backward, 26.5% this forward.

## Interface

- Inputs: `x [n_tokens, 5376]` bfloat16, the norm weight `weight [5376]` bfloat16 and the scalar `epsilon` (float32,
  default 1e-6, the model's). `epsilon` ranges from 1e-6 to 2.0: nine correctness cases set 1e-5, 0.25 or 2.0.
- Output: `out [n_tokens, 5376]` bfloat16. No state is updated.

## Reference

`reference.py` computes `x * (mean(x^2) + epsilon)^(-1/2) * weight` in float64 (the power taken with `torch.pow`, as
the module takes it), 16384 tokens at a time, with nothing rounded. It follows `Gemma4RMSNorm._norm` and `forward`
(lines 214-217 and 219-223 of the class at lines 205-223 of `src/transformers/models/gemma4/modeling_gemma4.py`,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). Check: the pinned module run in float64, its
`.float()` casts promoted, matched `reference.py` bitwise on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm forward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/normalization/rmsnorm.py` and `_triton_kernels/normalization/rmsnorm.py`). At hidden size 5376 it
runs its persistent kernel: `min(n_tokens, 256)` programs (one per compute unit) step through the rows with a stride of
the program count, each row one 8192-wide block masked to 5376 channels; the mean square and `x * rsigma * weight` are
taken in float32 and rounded once. These are the module's own rounding points (Gemma 4 multiplies by the weight in
float32 before its single rounding), so the kernel computes this model's RMSNorm. The score is the speedup over this
kernel.

`pytorch_baseline/kernel.py` is the Transformers module the kernel replaces: `Gemma4RMSNorm._norm` and `forward` as
`run()`, the final conversion written into the output. It keeps every step in float32 and rounds once, and is bitwise
equal to the pinned module in bfloat16 on every scored draw. It is timed beside the baseline and does not set the
score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline | PyTorch baseline |
| ---: | ---: | ---: |
| 640 | 6.2 us | 53.3 us |
| 2048 | 13.2 us | 94.6 us |
| 4093 | 21.9 us | 165.9 us |
| 8192 | 39.0 us | 309.0 us |
| 16384 | 74.2 us | 623.1 us |
| 32768 | 138.8 us | 1.191 ms |
| 65536 | 257.6 us | 2.337 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 640, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest
  timed and checked size is 65536.
- 40 correctness-only cases. With the performance cases, which are checked too, the token counts cover every residue
  modulo 32, every residue modulo 4 below 256 tokens and in each power-of-two bucket from 1024 up, an odd size in each
  bucket from 128 up, odd multiples of 16 to 512 above 4096 tokens and sizes one short of 144, 160 and 256. Above half
  the axis maximum, 65281, 65027, 36876, 49165, 40980, 60444, 57342 and 65535 end 1, 3, 12, 13, 20, 28, 254 and 255
  tokens past a multiple of 256 (the baseline's row stride); each factor-of-4 span of the performance sizes holds a
  tail past half a 128- and a 256-token tile, and 2063 and 49165 lie 15 and 13 tokens past a multiple of 2048.
- Nine cases take another epsilon: 1e-5 at 209, 775 and 65027 tokens, 0.25 at 159, 12279 and 40980, and 2.0 at 150,
  3046 and 57342. Each value has a case below 256 tokens (where the baseline runs one program per row) and one above
  8192 tokens.
- Cases are listed largest first, small and large alternating.

## Inputs

Both tensors come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)` (rows from near the epsilon to deep residual-stream rows) times a per-channel
  scale `exp(0.5 z)` times (a per-channel mean `m_c` plus a standard normal), with `m_c = 0.5 z`: a mean direction
  every token shares. Eight outlier channels are 16x larger with `m_c = +-1`. One token in 256 (at least one) carries
  a massive activation of `2^U(7, 11)` times its scale in two channels; the first of them takes its scale from
  `2^U(5.5, 6)` and its two massive values from `2^U(10.75, 11)` and `2^U(7, 9)` times that scale, so `x` passes
  float16's 65504 in every draw. One token in 64 (at least two), not massive, is quiet: its scale comes from
  `2^U(-9, -8.5)`, so its mean square sits within a few times 1e-5.
- On the scored draws a row's RMS runs from 0.002784 to 1882.044, the largest `|x|` of a draw from 79360 to 125440,
  and a row's sum of squares passes 65504 in at least 26.6% of every draw's rows. At epsilon 1e-6 the epsilon moves
  `rsigma` by more than 2^-9 in 12.5 to 19.4% of a draw's rows and by more than 1% in 5.81 to 11.6%, and by 3.27 to
  5.89% in a draw's most affected row; at 1e-5 it moves it by more than 1% in at least 16.2% of the rows (in at most
  0.52% the mean square lies below it), at 0.25 in at least 64.7% and at 2.0 in at least 75.2%.
- `weight`: a median of `2^U(-7, 6)` with a log-normal spread `exp(s z)`, `s = U(0.25, 1.25)`; 84 channels near zero
  (`U(-0.02, 0.02)` times their value, either sign), 42 negative and 21 that are `2^U(1, 4.5)` times larger. The first
  massive channel's weight is then `2^U(3, 11.2)` times the median, with a random sign, and every weight is clamped to
  `+-1248`. This follows per-tensor summary statistics of the 240 trained Gemma 4 31B decoder-layer norm weights
  (Apache-2.0), read from byte ranges of the safetensors at the revision above; no weight values are stored. Per
  tensor: median `|w|` 1.39e-4 to 268; log spread `(ln P90 - ln P10 of |w|) / 2.563` 0.0913 to 2.8001; largest channel
  1 to 2373.1 times the median `|w|`, and the largest `|w|` of all 1248; 0 to 832 negative channels (none in the
  post-attention and post-feedforward norms) and 0 to 2153 below 2% of the median `|w|`. On the scored draws the
  median `|w|` runs from 0.00793 to 62.75 and the output passes 65504 in 30 of the 94 draws (27 cases).

## Comparison

`out` keeps the operator default: `baseline_relative` with `k` 2, no violation admitted. The module and the baseline
keep float32 arithmetic and round each element once, and the bound (`2^-8 |y|` plus twice the larger of the
baseline's error at the element and its row's error RMS) admits such an implementation with its error doubled. Over
both scored draws of every case and 833 fresh draws, implementations that round once (the mean square summed in other
orders or in float64, the scale taken by division or `rsqrt`, the weight applied first) reached at most 0.334 of the
bound, their doubled errors at most 0.9991 of it, and their mean error at most 0.60 of the bias test's threshold. An
extra bfloat16 rounding of an intermediate (`x * rsigma` before the weight product, or `rsigma` itself) exceeds the
bound.
