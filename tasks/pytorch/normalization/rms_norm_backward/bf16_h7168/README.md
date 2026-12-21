# RMSNorm backward of DeepSeek-V3 in training (bfloat16, hidden size 7168)

The vector-Jacobian product of the decoder layers' RMSNorm `y = gamma * x * rsigma`, `rsigma = rsqrt(mean(x^2) +
1e-6)` per token, given the `rsigma` the forward saved:

```text
dx     = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)    over the hidden axis, rounded to bfloat16
dgamma = sum over tokens of dy * x * rsigma                            float32
```

## Census origin

- Subset `model`; model `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`, `config.json`: `hidden_size` 7168, `rms_norm_eps` 1e-6, 61 decoder
  layers, 3 dense and 58 MoE, bfloat16; the checkpoint's FP8 `quantization_config` is a storage format).
- Phase `train`, direction backward. Block: `DeepseekV3RMSNorm`, the decoder layers' `input_layernorm` and
  `post_attention_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): each of the two norms is 2.65% of the model's training floor in the MoE
  layers and 0.14% in the dense layers, 5.6% together; 73.9% of that is this backward.

## Interface

- Inputs: the output gradient `dy [n_tokens, 7168]` bfloat16, the forward's input `x [n_tokens, 7168]` bfloat16, the
  norm weight `gamma [7168]` bfloat16 and the forward's per-token `rsigma [n_tokens]` float32.
- Outputs: `dx [n_tokens, 7168]` bfloat16 and `dgamma [7168]` float32. No state is updated.

## Reference

`reference.py` computes `dx = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)` and `dgamma = sum(dy * x *
rsigma)` in float64 from the given `rsigma`, 32768 tokens at a time, with nothing rounded. It is the gradient of
`DeepseekV3RMSNorm.forward` (lines 47-52 of the class at lines 37-55 of
`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py`, huggingface/transformers at
`e41087b973a6542ad64f341b68ed8991b0318e22`). Check: `torch.autograd.grad` through the pinned module in float64 (its
float32 cast promoted), the reference given that module's float64 `rsigma`, agreed within 2.8e-16 (`dx`) and 6.2e-16
(`dgamma`) of the largest element on every scored draw on MI355X.

## Baseline

`baseline/kernel.py` is the backward of `DeepseekV3RMSNorm.forward` from the pinned file, written out in the order and
at the rounding points of the module's autograd graph, with the given `rsigma` in place of the forward's
`rsqrt(variance + eps)` and without recomputing the forward output. It rounds `dy * gamma` to bfloat16, as the module
does, and computes the rest in float32; its `dx` is bitwise equal to `torch.autograd.grad` through the pinned module
in bfloat16 on every scored draw. The module returns its weight gradient in bfloat16 from its bfloat16-rounded
normalized input; the port sums `dgamma` in float32 from the float32 `x * rsigma`, the interface's float32 output.
**The score is the speedup over this port.**

AITER's Triton RMSNorm backward, the production kernel of the `rms_norm_backward` operator, is not the baseline
because no bound calibrated against it admits the module's own arithmetic: the kernel keeps `dy * gamma` in float32,
while the module rounds it to bfloat16 before the projection term cancels part of it. Where `dx` cancels, single
elements of the module's error need `k` up to 120.4 against the kernel's, and with its errors doubled 7.98e-4 to
1.34e-3 of its elements exceed the kernel's `k` = 8 bound on every scored draw, far above any admissible fraction. The
port is the baseline, and the bounds below are relative to its rounding.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing); bytes are
`dy`, `x` and `rsigma` read and `dx` written once:

| Tokens | Bytes | Baseline |
| ---: | ---: | ---: |
| 128 | 5.5 MB | 71.5 us |
| 777 | 33.4 MB | 178.3 us |
| 2058 | 88.5 MB | 325.5 us |
| 4093 | 176.0 MB | 607.8 us |
| 8192 | 352.4 MB | 1.165 ms |
| 20475 | 880.7 MB | 2.834 ms |
| 32768 | 1.409 GB | 4.509 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 32768 tokens (4 x 8192).

- Seven performance cases: 128, 777, 2058, 4093 (the inventory point), 8192, 20475 and 32768 tokens. The largest timed
  and checked size is 32768.
- 41 correctness-only cases. With the performance cases the token counts cover every residue modulo 32, every residue
  modulo 4 in each power-of-two bucket from 1024 up, an odd size in each bucket from 128 up and an odd multiple of
  every power of two from 16 to the axis maximum; those of 16 to 2048 lie between 30720 and 32752, next to the
  maximum (`dgamma` sums over the tokens). AITER's kernel runs at most 256 persistent programs, each taking every
  256th row: 7937, 7938 and 8191, and 32513, 32514 and 32767 end in partial rounds of 1, 2 and 255 rows below 8192 and
  next to the maximum. Below 256 tokens, where it sums one partial `dgamma` row per token in blocks of 128, 129, 143,
  150, 204 and 255 leave 1, 15, 22, 76 and 127 rows in the last block. Each factor-of-4 span of the timed sizes holds a
  tail past half a 128- and a 256-token tile, and 30737 lies 17 past a multiple of 2048 above half the maximum.
- Cases are listed largest first, large and small alternating.

## Inputs

All four come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)`, stratified over the tokens (one exponent per `1 / n_tokens` slice of the
  range, in random order), times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a standard
  normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least one)
  carries a massive activation of `2^U(7, 11)` times its scale in two channels; the first of them takes its scale from
  `2^U(5.5, 6)` and its first massive value from `2^U(10.75, 11)` times that scale, so `x` passes float16's 65504 in
  every draw.
- `gamma`: a median of `2^U(-7, -1)` with a log-normal spread `exp(s z)`, `s = U(0.15, 0.7)`; 7 channels near zero,
  14 negative and 14 that are `2^U(1, 4.5)` times larger, shaped like trained decoder norm weights. It is synthetic:
  DeepSeek-V3's checkpoint license is neither Apache-2.0 nor MIT, so none of its statistics are used, and the module's
  initial weight (all ones) would hide weight defects.
- `rsigma`: `rsqrt(mean(x^2) + 1e-6)` from the bfloat16 `x` in float32, bitwise as the module computes it.
- `dy`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`; `g` is a fair coin per draw, `2^-20` (a
  token-mean loss; all of `dy` then lies below float16's normal range) or `2^-8` (a token-sum loss). One row in 8 (not a
  massive token) adds a component of its size along `x * rsigma`, so the projection term of `dx` is as large as the
  direct term there; another row in 8 is `2^-20` times smaller (a confidently predicted token). After the coin, one row
  in 128 (at least one) is set to zero (a token left out of the loss). These small and zero rows avoid massive tokens
  and the last 256 tokens (the last half below 512), so the last tokens keep ordinary gradients in every draw.
- On the scored draws `rsigma` runs from 0.00055 to 405.65, the largest `|x|` of a draw from 79872 to 127488, and the
  median `|gamma|` of a draw from 0.00805 to 0.504. 47 of the 96 draws take the token-sum magnitude; the two largest
  cases (32768 and 32767 tokens) take it in three of their four. `dgamma`'s ten largest elements hold at most 6.81% of
  its energy.

## Comparison

- `dx`: `baseline_relative` with `k` 3 and `max_violation_fraction` 1e-5. An implementation that rounds `dy * gamma`
  where the baseline does but sums the projection term in another order lands a float32 roundoff away from the baseline
  before the final rounding, which flips that rounding at single elements; where such an element is large in its row and
  the baseline's own error there small, the flip needs `k` up to 9.08. The rule: the smallest `k` at which a fraction of
  at most 2e-5 keeps every correct implementation within the bound on every draw with its errors doubled. With their
  errors doubled, such implementations put up to 1.947e-5 of the output past the `k` 2 bound (18 elements at 129 tokens,
  all that 2e-5 admits there) and at most 3.91e-6 past the `k` 3 bound (4 elements at 143 tokens), on the 96 scored
  draws and 3826 fresh ones. Implementations that keep `dy * gamma` in float32 (AITER's kernel, float32 throughout in
  several summation orders) stay within half the bound everywhere. The fraction admits 9 elements at 128 tokens and
  2348, 0.33 of a 7168-element token row, at 32768.
- `dgamma`: `sqnr` with `min_db` 105. Its float32 sum over up to 32768 tokens depends on the reduction order, and the
  baseline's error at one channel is a single sample of that order's rounding, so a bound relative to it per element
  does not fit. Every float32 order measured (token by token, a per-channel GEMM, torch's reduction, AITER's two-level
  sum, 64 and 1024 strided partial rows, chunks of 1024 tokens) stays at or above 109.0 dB against the reference on
  every scored and fresh draw (the lowest at 32767 tokens); 105 dB keeps 4.0 dB below that. The bound rejects
  `dgamma` summed from the bfloat16-rounded normalized input, the module's own weight gradient (54.7 to 57.6 dB on
  the scored draws): the interface's `dgamma` is the float32 sum from the float32 `x * rsigma`.
