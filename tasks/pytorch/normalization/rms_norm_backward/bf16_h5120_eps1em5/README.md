# RMSNorm backward of Phi-4 and GLM-4.7 in training (bfloat16, hidden size 5120, epsilon 1e-5)

The vector-Jacobian product of the decoder layers' RMSNorm `y = gamma * x * rsigma`, `rsigma = rsqrt(mean(x^2) +
epsilon)` per token, given the `rsigma` the forward saved:

```text
dx     = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)    over the hidden axis, rounded to bfloat16
dgamma = sum over tokens of dy * x * rsigma                            float32
```

## Census origin

- Subset `model`; models `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, 40
  decoder layers) and `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`, 92 decoder
  layers). Both `config.json` give `hidden_size` 5120 and `rms_norm_eps` 1e-5 in bfloat16.
- Phase `train`, direction backward. Block: `Phi3RMSNorm` (Phi-4) and `Glm4MoeRMSNorm` (GLM-4.7), the same code, as
  the decoder layers' `input_layernorm` and `post_attention_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): the two norms are 7.37% of Phi-4's training floor each (14.74%
  together) and 4.01% of GLM-4.7's each (8.02% together); 73.9% of that is this backward.

## Interface

- Inputs: the output gradient `dy [n_tokens, 5120]` bfloat16, the forward's input `x [n_tokens, 5120]` bfloat16, the
  norm weight `gamma [5120]` bfloat16 and the forward's per-token `rsigma [n_tokens]` float32.
- Outputs: `dx [n_tokens, 5120]` bfloat16 and `dgamma [5120]` float32. No state is updated.
- `rsigma` is the forward's statistic for the models' epsilon 1e-5; thirteen correctness cases (ids ending in
  `_eps1em6`, `_eps0p25`, `_eps2`) give the `rsigma` of epsilon 1e-6, 0.25 or 2.0, so `rsigma` must be read, not
  recomputed. The scenario's domain is the `rsigma` of epsilon from 1e-6 to 2.0, which the cases cover.

## Reference

`reference.py` computes `dx = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)` and `dgamma = sum(dy * x *
rsigma)` in float64 from the given `rsigma`, 32768 tokens at a time, with nothing rounded. It is the gradient of
`Phi3RMSNorm.forward` (lines 266-271 of the class at lines 256-274 of `src/transformers/models/phi3/modeling_phi3.py`;
`Glm4MoeRMSNorm.forward`, lines 320-325 of `src/transformers/models/glm4_moe/modeling_glm4_moe.py`, is the same code),
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. Check: `torch.autograd.grad` through the pinned
module run in float64 (its `.to(torch.float32)` promoted), with the reference given that module's float64 `rsigma`,
agreed within 2.3e-16 (`dx`) and 7e-16 (`dgamma`) of the largest element on every scored draw on MI355X.

## Baseline

`baseline/kernel.py` is the backward of `Phi3RMSNorm.forward` from the pinned file, written out in the order and at
the rounding points of the module's autograd graph, with the given `rsigma` in place of the forward's
`rsqrt(variance + eps)` and without recomputing the forward output. It rounds `dy * gamma` to bfloat16, as the module
does, and computes the rest in float32; its `dx` is bitwise equal to `torch.autograd.grad` through the pinned
`Phi3RMSNorm` and `Glm4MoeRMSNorm` in bfloat16 on every scored draw. The module returns its weight gradient in
bfloat16 from its bfloat16-rounded normalized input; the port sums `dgamma` in float32 from the float32 `x *
rsigma`, the interface's float32 output. **The score is the speedup over this port.**

AITER's Triton RMSNorm backward, the production kernel of the `rms_norm_backward` operator, is not the baseline
because no bound calibrated against it admits the module's own arithmetic: the kernel keeps `dy * gamma` in float32,
while the module rounds it to bfloat16 before the projection term cancels part of it. Where `dx` cancels, single
elements of the module's error need `k` up to 107 against the kernel's, and with its errors doubled 5.7e-4 to 1.4e-3
of its elements exceed the kernel's `k` = 8 bound on every scored draw, far above any admissible fraction. The port
is the baseline, and the bounds below are relative to its rounding.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline |
| ---: | ---: |
| 128 | 65.3 us |
| 2048 | 254 us |
| 4093 | 441 us |
| 8192 | 842 us |
| 16384 | 1.65 ms |
| 32768 | 3.22 ms |
| 65536 | 6.38 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 128, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest
  timed and checked size is 65536.
- 58 correctness-only cases. Together with the performance cases they cover every residue of the token count modulo 32,
  every residue modulo 4 in each power-of-two bucket from 128 up (128-255, 256-511, 512-1023, ..., 32768-65536), an odd
  size in each bucket, an odd multiple of every power of two from 16 to the axis maximum, odd multiples of 32 to 2048
  both in `[4096, 8192)` and in `[32768, 65536]` (`dgamma` sums over the tokens), sizes one short of 144, 160, 192 and
  256, tails past half a 128- and a 256-token tile, ten sizes 2 to 28 past a multiple of 2048, and tails of 1, 3 and 255
  tokens past a multiple of 256 next to the axis maximum (65281, 65283, 65535).
- The thirteen cases with another epsilon's `rsigma` put at least one in every power-of-two bucket of the token count,
  and each value both below 256 tokens and above 32768: 1e-6 at 134, 383, 1003, 4245 and 61442 tokens, 0.25 at 136,
  2047, 8210 and 40984, 2.0 at 212, 2551, 32767 and 57342.
- Cases are listed largest first, large and small interleaved.

## Inputs

All four come from `inputs.py`.

- `x`: per token a scale `2^U(-11, 6)` times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a
  standard normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least
  one) carries a massive activation of `2^U(7, 11)` times its scale in two channels.
- `gamma`: a median of `2^U(-10, -0.4)` with a log-normal spread `exp(s z)`, `s = U(0.02, 0.35)`; 5 channels near
  zero, 10 negative and 10 `2^U(1, 4.5)` times larger, after per-tensor statistics of the 80 Phi-4 and 184 GLM-4.7
  decoder-layer norm weights (MIT; byte ranges of the safetensors at the revisions above, no values stored): median
  `|w|` 0.000915 to 0.778, log spread `(ln P90 - ln P10 of |w|) / 2.563` 0.00762 to 1.06, largest channel 1.02 to
  27.9 times the median `|w|`.
- `rsigma`: `rsqrt(mean(x^2) + epsilon)` from the bfloat16 `x` in float32, as the module computes it.
- `dy`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`. `g` is a fair coin per draw:
  `2^-20` (a token-mean loss; `|dy|` then stays below float16's normal range) or `2^-8` (a token-sum loss). One row in
  8 (not a massive token) adds a component of its size along `x * rsigma`, so the projection term of `dx` is as large
  as the direct term there; another row in 8 is `2^-20` times smaller (a confidently predicted token). After the coin,
  one row in 128 (at least one) is set to zero (a token left out of the loss). No small or zero row falls on a massive
  token or on the last 256 tokens (the last half below 512 tokens).
- On the scored draws `rsigma` runs from 0.000457 to 870, `mean(x^2)` lies below the case's epsilon in 2.61 to
  71.3% of a draw's rows (9.43 to 17.7% at 1e-5), and `x` reaches 119296, past float16's 65504, in both draws of 18
  cases from 12295 tokens up. 68 of the 130 draws take the token-sum magnitude, 20 of the 34 from 32768 tokens up;
  the 65536-token case takes one of each.

## Comparison

- `dx`: `baseline_relative` with `k` 3 and `max_violation_fraction` 1e-5. An implementation that rounds `dy * gamma`
  where the baseline does but sums the projection term in another order lands a float32 roundoff away from the
  baseline before the final rounding, which flips that rounding at single elements; where such an element is large in
  its row and the baseline's own error there small, the flip needs `k` up to 21. With their errors doubled, such
  implementations put at most 6.83e-6 of the output past the `k` = 3 bound (5 of 732160 elements at 143 tokens) on
  the 130 scored draws and 17608 fresh ones. The fraction admits 6 elements at 128 tokens and 3355 at 65536, less than
  one 5120-element token row at every size.
- `dgamma`: `sqnr` with `min_db` 102.5. A float32 sum over up to 65536 tokens depends on its order: summed token by
  token, as float32 atomics do, or in another tree, single channels need `k` up to 265 against the baseline's sum on
  the scored draws, while the SQNR against the reference stays at or above 105.87 dB on every scored draw and on
  17608 fresh ones; 102.5 dB keeps 3 dB below that. It is a float32 bound: the module's own bfloat16 weight gradient,
  summed from its bfloat16-rounded normalized input, reads 50.1 to 52.4 dB and fails it on every scored draw.
