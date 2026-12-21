# RMSNorm forward of MiniMax-M2.7 in training (bfloat16, hidden size 3072)

`out = x * rsqrt(mean(x^2) + epsilon) * weight` over each token row of the decoder layers' RMSNorm, as a training step
runs it. How a kernel computes it is free as long as the result is the same function to the precision under
Comparison.

## Census origin

- Subset `model`; model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`, `config.json`: `hidden_size` 3072, `rms_norm_eps` 1e-6, 62 decoder
  layers, bfloat16).
- Phase `train`, direction forward. Block: `MiniMaxM2RMSNorm`, the decoder layers' `input_layernorm` and
  `post_attention_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): `model.layers.*.input_layernorm` and `post_attention_layernorm` (62
  each) are 3.6% of the model's training floor each, 7.2% together; 73.9% of that is the backward, 26.1% this
  forward.

## Interface

- Inputs: `x [n_tokens, 3072]` bfloat16, the norm weight `weight [3072]` bfloat16 and the scalar `epsilon` (float32,
  default 1e-6, the model's). `epsilon` ranges from 1e-6 to 2.0: seven correctness cases set 1e-5, 0.25 or 2.0.
- Output: `out [n_tokens, 3072]` bfloat16. No state is updated.

## Reference

`reference.py` computes `x * rsqrt(mean(x^2) + epsilon) * weight` in float64, 16384 tokens at a time, with nothing
rounded. It follows `MiniMaxM2RMSNorm.forward` (lines 137-142 of the class at lines 127-145 of
`src/transformers/models/minimax_m2/modeling_minimax_m2.py`, huggingface/transformers at
`e41087b973a6542ad64f341b68ed8991b0318e22`). Check: the pinned module run in float64, its `.to(torch.float32)`
promoted, matched `reference.py` bitwise on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm forward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/normalization/rmsnorm.py` and `_triton_kernels/normalization/rmsnorm.py`). At hidden size 3072 it
runs its persistent kernel: `min(n_tokens, 256)` programs (one per compute unit) step through the rows with a stride of
the program count, each row one 4096-wide block masked to 3072 channels; the mean square and `x * rsigma * weight` are
taken in float32 and rounded once. The score is the speedup over this kernel.

`pytorch_baseline/kernel.py` is the Transformers module the kernel replaces: `MiniMaxM2RMSNorm.forward` (lines
137-142) as `run()`, writing the final product into the output. It rounds `x * rsigma` to bfloat16 before the bfloat16
weight product, and is bitwise equal to the pinned module in bfloat16 on every scored draw. It is timed beside the
baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline | PyTorch baseline |
| ---: | ---: | ---: |
| 640 | 5.0 us | 35.9 us |
| 2048 | 9.7 us | 57.7 us |
| 4093 | 17.5 us | 93.8 us |
| 16384 | 55.3 us | 330.9 us |
| 32768 | 107.9 us | 647.1 us |
| 65536 | 205.5 us | 1.245 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Six performance cases: 640, 2048, 4093 (the inventory point), 16384, 32768 and 65536 tokens. The largest timed and
  checked size is 65536.
- 39 correctness-only cases. With the performance cases, which are checked too, the token counts cover every residue
  modulo 32, every residue modulo 4 in each power-of-two bucket from 1024 up and below 256 tokens, an odd size in each
  bucket from 128 up, odd multiples of 16 to 512 above 4096 tokens, sizes one short of 144 and 256, tails of 1, 3, 28
  and 255 tokens past a multiple of 256 near the axis maximum (65281, 65027, 60444, 65535), a tail past half a 128- and
  a 256-token tile in each factor-of-4 span of the performance sizes, and 49165 (13 past a multiple of 2048, above half
  the maximum).
- Seven cases take another epsilon, below 256 tokens (where the baseline runs one program per row), from 256 to 8192
  and above 8192 tokens: 1e-5 at 209, 789 and 65027 tokens, 0.25 at 12279, and 2.0 at 214, 3046 and 57342.
- Cases are listed largest first, small and large alternating.

## Inputs

Both tensors come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)` (rows from near the epsilon to deep residual-stream rows) times a per-channel
  scale `exp(0.5 z)` times (a per-channel mean `m_c` plus a standard normal), with `m_c = 0.5 z`: a mean direction
  every token shares. Eight outlier channels are 16x larger with `m_c = +-1`. One token in 256 (at least one) carries
  a massive activation of `2^U(7, 11)` times its scale in two channels; the first of them takes its scale from
  `2^U(5.5, 6)` and its first massive value from `2^U(10.75, 11)` times that scale, so `x` passes float16's 65504 in
  every draw. One token in 64 (at least two), not massive, is quiet: its scale comes from `2^U(-9, -8.5)`.
- On the scored draws a row's RMS runs from 0.0028 to 2945, the largest `|x|` of a draw from 80384 to 127488, and a
  row's sum of squares passes 65504 in 27.2 to 39.9% of the rows. At epsilon 1e-6 the epsilon moves `rsigma` by more
  than 2^-9 in 9.9 to 19.7% of a draw's rows and by more than 1% in 2.6 to 12.5%, and by 3.161 to 5.659% in a draw's
  most affected row; at 1e-5 it moves it by more than 1% in 14.8 to 18.8% of the rows, at 0.25 in 64.6 to 65.2%
  and at 2.0 in 71.4 to 78.0%.
- `weight`: a median of `2^U(-7, 0)` with a log-normal spread `exp(0.3 z)`; 3 channels near zero (`U(-0.02, 0.02)`
  times their value, either sign), 12 negative and 6 that are `2^U(1, 5)` times larger. It is synthetic:
  MiniMax-M2.7's checkpoint license is neither Apache-2.0 nor MIT, so none of its weight statistics are used, and the
  module's initial weight (all ones) would hide weight defects; the draw takes the median range and log-normal spread
  of trained decoder-layer RMSNorm weights of permissively licensed models (Qwen3-30B-A3B, Phi-4, GLM-4.7). On the
  scored draws its median `|w|` runs from 0.0082 to 0.95, its log spread `(ln P90 - ln P10 of |w|) / 2.563` from
  0.289 to 0.309 and its largest channel from 5.09 to 63.5 times the median `|w|`.

## Comparison

`out` uses `tolerance` with `atol` 0 and `rtol` `1.5 x 2^-8`: every element within `2.5 x 2^-8` of the reference's
magnitude (2.5 bfloat16 unit roundoffs), no violation admitted. The default `baseline_relative` bound does not fit the
model's own arithmetic: the module rounds `x * rsigma` to bfloat16 and then the weight product, so its error reaches
two roundings where the baseline's single rounding leaves at most one. Against the baseline it needs `k` up to 224.6 at
single elements (at least 7.4 on every scored draw), and along the inputs' mean direction its mean error reaches 3.5
times the bias test's threshold. The rule this bound enforces: an implementation that keeps float32 arithmetic and
rounds each element to bfloat16 at most twice errs by less than `2.004 x 2^-8` of the element's magnitude, 0.802 of the
bound. Over both scored draws of every case and 840 fresh draws, implementations that round twice (the module's order,
the weight product formed first, `rsigma` times the weight rounded first) reached 0.795 of the bound and those that
round once 0.398.
