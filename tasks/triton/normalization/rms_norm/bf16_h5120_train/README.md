# RMSNorm forward of Phi-4 and GLM-4.7 in training (bfloat16, hidden size 5120)

`out = x * rsqrt(mean(x^2) + epsilon) * weight` over each token row of the decoder layers' RMSNorm, as a training step
runs it. How a kernel computes it is free as long as the result is the same function to the precision under
Comparison.

## Census origin

- Subset `model`; models `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, 40
  decoder layers) and `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`, 92 decoder
  layers). Both `config.json` give `hidden_size` 5120 and `rms_norm_eps` 1e-5 in bfloat16.
- Phase `train`, direction forward. Block: `Phi3RMSNorm` (Phi-4) and `Glm4MoeRMSNorm` (GLM-4.7), the same code, as the
  decoder layers' `input_layernorm` and `post_attention_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): the two norms are 7.37% of Phi-4's training floor each (14.74%
  together) and 4.01% of GLM-4.7's each (8.02% together); 73.9% of that is the backward, 26.1% this forward.

## Interface

- Inputs: `x [n_tokens, 5120]` bfloat16, the norm weight `weight [5120]` bfloat16 and the scalar `epsilon` (float32,
  default 1e-5, the models'). Thirteen correctness cases set 1e-6, 0.25 or 2.0; the scenario's domain is epsilon from
  1e-6 to 2.0, which the cases cover.
- Output: `out [n_tokens, 5120]` bfloat16. No state is updated.

## Reference

`reference.py` computes `x * rsqrt(mean(x^2) + epsilon) * weight` in float64, with nothing rounded. It follows
`Phi3RMSNorm.forward` (lines 266-271 of the class at lines 256-274 of `src/transformers/models/phi3/modeling_phi3.py`;
`Glm4MoeRMSNorm.forward`, lines 320-325 of `src/transformers/models/glm4_moe/modeling_glm4_moe.py`, is the same code),
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. Check: both pinned modules run in float64,
their `.to(torch.float32)` promoted, matched `reference.py` bitwise on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm forward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/normalization/rmsnorm.py` and `_triton_kernels/normalization/rmsnorm.py`): a persistent kernel of
min(n_tokens, 256) programs, one per compute unit, each normalizing one token row at a time as a single 8192-wide
masked block, with the mean square and `x * rsigma * weight` in float32 and one rounding to bfloat16. The score is
the speedup over this kernel.

`pytorch_baseline/kernel.py` is the Transformers module the kernel replaces: `Phi3RMSNorm.forward` (lines 266-271) as
`run()`, writing the final product into the output. It rounds `x * rsigma` to bfloat16 before the bfloat16 weight
product, and is bitwise equal to the pinned `Phi3RMSNorm` and `Glm4MoeRMSNorm` in bfloat16 on every scored draw. It
is timed beside the baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline | PyTorch baseline |
| ---: | ---: | ---: |
| 512 | 5.22 us | 44.4 us |
| 2048 | 13.0 us | 79.5 us |
| 4093 | 21.3 us | 138 us |
| 8192 | 38.2 us | 264 us |
| 16384 | 72.5 us | 551 us |
| 32768 | 137 us | 1.06 ms |
| 65536 | 253 us | 2.05 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 512, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest
  timed and checked size is 65536.
- 46 correctness-only cases. Together with the performance cases they cover every residue of the token count modulo 32,
  every residue modulo 4 in each power-of-two bucket from 128 up (128-255, 256-511, 512-1023, ..., 32768-65536), an odd
  size in each bucket, odd multiples of 16 to 512 above 4096 tokens, sizes one short of 144, 160, 192 and 256, tails
  past half a 128- and a 256-token tile, ten sizes 2 to 28 past a multiple of 2048 (from 2070 to 61442), and tails of 1,
  3 and 255 tokens past a multiple of 256 next to the axis maximum (65281, 65283, 65535), where the baseline's
  256-program grid leaves its last pass 1, 3 and 255 rows.
- Thirteen of them take another epsilon, at least one in every power-of-two bucket of the token count, and each value
  both below 256 tokens (one program per row) and above 32768: 1e-6 at 134, 383, 1003, 4245 and 61442 tokens, 0.25 at
  136, 2047, 8210 and 40984, 2.0 at 212, 2551, 32767 and 57342.
- Cases are listed largest first, large and small interleaved.

## Inputs

Both tensors come from `inputs.py`.

- `x`: per token a scale `2^U(-11, 6)` times a per-channel scale `exp(0.5 z)` times (a per-channel mean `m_c` plus a
  standard normal), with `m_c = 0.5 z`: a mean direction every token shares. Eight outlier channels are 16x larger
  with `m_c = +-1`. One token in 256 (at least one) carries a massive activation of `2^U(7, 11)` times its scale in
  two channels.
- On the scored draws a row's RMS runs from 0.000694 to 1845. In the cases at epsilon 1e-5, `mean(x^2)` lies below
  the epsilon in 4.18 to 14.9% of a draw's rows, and the epsilon moves `rsigma` by more than 2^-9 in 24.0 to 41.9% of
  them and by more than 1% in 16.7 to 35.7%. `x` reaches 117760, past float16's 65504 (in both draws of ten cases
  from 4160 tokens up), and a row's sum of squares passes 65504 in 21.7 to 34.1% of the rows of every draw.
- `weight`: a median of `2^U(-10, -0.4)` with a log-normal spread `exp(s z)`, `s = U(0.02, 0.35)`; 5 channels near
  zero (`U(-0.02, 0.02)` times their value), 10 negative and 10 `2^U(1, 4.5)` times larger. This follows per-tensor
  summary statistics of the 80 Phi-4 and 184 GLM-4.7 decoder-layer norm weights (both checkpoints MIT-licensed), read
  from byte ranges of the safetensors at the revisions above; no weight values are stored. Per tensor: median `|w|`
  0.000915 to 0.778; log spread, `(ln P90 - ln P10 of |w|) / 2.563`, 0.00762 to 1.06 (0.00975 to 0.327 from the third
  layer on); largest channel 1.02 to 27.9 times the median `|w|`; 0 to 1239 negative channels (0 to 18 from the third
  layer on) and 0 to 59 below 2% of the median `|w|`.

## Comparison

`out` uses `tolerance` with `atol` 0 and `rtol` 0.012: every element within `0.012 + 2^-8`, about `4.07 x 2^-8`, of the
reference's magnitude, no violation admitted. The module rounds `x * rsigma` to bfloat16 and then the weight product, so
its error reaches `(1 + 2^-8)^2 - 1`, about `2.004 x 2^-8`, of an element's magnitude, where the baseline's single
rounding leaves at most `2^-8`; the bound is a little over twice the module's largest error, so that an implementation
rounding twice, at the module's points or at others, stays within half of it. The default `baseline_relative` bound does
not fit: against the baseline's single rounding the module's two roundings lean together along the inputs' mean
direction, and the bias test rejects them on 4 of the 106 scored draws even at `k` 8.
