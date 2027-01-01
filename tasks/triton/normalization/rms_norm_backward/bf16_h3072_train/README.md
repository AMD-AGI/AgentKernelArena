# RMSNorm backward of MiniMax-M2.7 in training (bfloat16, hidden size 3072)

The vector-Jacobian product of the decoder layers' RMSNorm `y = gamma * x * rsigma`, `rsigma = rsqrt(mean(x^2) +
1e-6)` per token, given the `rsigma` the forward saved:

```text
dx     = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)    over the hidden axis, rounded to bfloat16
dgamma = sum over tokens of dy * x * rsigma                            float32
```

## Census origin

- Subset `model`; model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`, `config.json`: `hidden_size` 3072, `rms_norm_eps` 1e-6, 62 decoder
  layers, bfloat16).
- Phase `train`, direction backward. Block: `MiniMaxM2RMSNorm`, the decoder layers' `input_layernorm` and
  `post_attention_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): `model.layers.*.input_layernorm` and `post_attention_layernorm` (62
  each) are 3.6% of the model's training floor each, 7.2% together; 73.9% of that is this backward.

## Interface

- Inputs: the output gradient `dy [n_tokens, 3072]` bfloat16, the forward's input `x [n_tokens, 3072]` bfloat16, the
  norm weight `gamma [3072]` bfloat16 and the forward's per-token `rsigma [n_tokens]` float32.
- Outputs: `dx [n_tokens, 3072]` bfloat16 and `dgamma [3072]` float32. No state is updated.

## Reference

`reference.py` computes `dx = rsigma * (dy * gamma - x_hat * mean(dy * gamma * x_hat))` with `x_hat = x * rsigma` and
`dgamma = sum(dy * x_hat)` in float64 from the given `rsigma`, 16384 tokens at a time, with nothing rounded. It is the
gradient of `MiniMaxM2RMSNorm.forward` (lines 137-142 of the class at lines 127-145 of
`src/transformers/models/minimax_m2/modeling_minimax_m2.py`, huggingface/transformers at
`e41087b973a6542ad64f341b68ed8991b0318e22`). Check: `torch.autograd.grad` through the pinned module run in float64
(its `.to(torch.float32)` promoted), with the reference given that module's float64 `rsigma`, agreed within 2.2e-16
(`dx`) and 1.2e-15 (`dgamma`) of the largest element on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm backward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`_rmsnorm_bwd_triton` and `_rmsnorm_bwd_dg_reduce_triton` in `_triton_kernels/normalization/rmsnorm.py`, launched as
`_rmsnorm_backward` in `aiter/ops/triton/normalization/rmsnorm.py`): a persistent kernel of `min(n_tokens, 256)`
programs (one per compute unit) that step through the rows with a stride of the program count, each row one 4096-wide
block masked to 3072 channels, write `dx` from float32 arithmetic, rounded once, and keep a float32 row of partial
`dgamma` per program; a second kernel sums those rows in blocks of 128 into the float32 `dgamma` (AITER's launcher
returns gamma's dtype). The score is the speedup over these kernels.

`pytorch_baseline/kernel.py` is the Transformers module's backward the kernels replace, written out in the order and
at the rounding points of its autograd graph, with the given `rsigma` and without recomputing the forward output. Its
`dx` rounds `dy * gamma` to bfloat16 first, as the module does, and is bitwise equal to `torch.autograd.grad` through
the pinned module in bfloat16 on every scored draw. The module returns its weight gradient in bfloat16 from its
bfloat16-rounded normalized input; the port sums `dgamma` in float32 from the float32 `x * rsigma`, the interface's
float32 output. It is timed beside the baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline | PyTorch baseline |
| ---: | ---: | ---: |
| 128 | 6.4 us | 58.0 us |
| 2048 | 15.6 us | 177.8 us |
| 4093 | 24.6 us | 283.0 us |
| 8192 | 40.5 us | 502.3 us |
| 16384 | 71.8 us | 1.015 ms |
| 32768 | 136.6 us | 1.971 ms |
| 65536 | 262.5 us | 3.863 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 128, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest
  timed and checked size is 65536.
- 45 correctness-only cases. With the performance cases the token counts cover every residue modulo 32, every residue
  modulo 4 in each power-of-two bucket from `[128, 256)` to `[32768, 65536]`, an odd size in each bucket, an odd
  multiple of every power of two from 16 to the axis maximum, and of each from 32 to 2048 in `[32768, 65536]`
  (`dgamma` sums over the tokens). Below 256 tokens, where the baseline's reduction sums one partial row per token, 129,
  143, 158, 200 and 255 leave 1, 15, 30, 72 and 127 rows in its last block of 128. Near the axis maximum 65281, 65027,
  60444 and 65535 end in tails of 1, 3, 28 and 255 tokens past a multiple of 256; each factor-of-4 span of the
  performance sizes holds a tail past half a 128- and a 256-token tile, and 49165 lies 13 past a multiple of 2048
  above half the maximum.
- Cases are listed largest first, with a smaller case before each other case above 8192 tokens.

## Inputs

All four come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)` times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a
  standard normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least
  one) carries a massive activation of `2^U(7, 11)` times its scale in two channels; the first of them takes its scale
  from `2^U(5.5, 6)` and its first massive value from `2^U(10.75, 11)` times that scale, so `x` passes float16's 65504
  in every draw.
- `gamma`: a median of `2^U(-7, 0)` with a log-normal spread `exp(0.3 z)`; 3 channels near zero, 12 negative and 6 that
  are `2^U(1, 5)` times larger. It is synthetic: MiniMax-M2.7's checkpoint license is neither Apache-2.0 nor MIT, so
  none of its statistics are used, and the module's initial weight (all ones) would hide weight defects; the draw takes
  the median range and log-normal spread of trained decoder-layer RMSNorm weights of permissively licensed models
  (Qwen3-30B-A3B, Phi-4, GLM-4.7).
- `rsigma`: `rsqrt(mean(x^2) + 1e-6)` from the bfloat16 `x` in float32, bitwise as the module computes it.
- `dy`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`. `g` is a fair coin per draw: `2^-20` (a
  token-mean loss; `|dy|` then stays below float16's normal range) or `2^-8` (a token-sum loss). One row in 8 (not a
  massive token) adds a component of its size along `x * rsigma`, so the projection term of `dx` is as large as the
  direct term there; another row in 8 is `2^-20` times smaller (a confidently predicted token). After the coin, one row
  in 128 (at least one) is set to zero (a token left out of the loss). Small and zero rows come from the tokens that are
  not massive and not among the last 256 (the last half below 512 tokens), so the last tokens keep ordinary gradients in
  every draw.
- On the scored draws `rsigma` runs from 0.00032 to 413 and the largest `|x|` of a draw from 78848 to 128000. 49 of
  the 104 draws take the token-sum magnitude; the largest case (65536 tokens) takes it in both draws, the next (65535)
  the token-mean one in both.

## Comparison

- `dx`: `baseline_relative` with `k` 8 and `max_violation_fraction` 3e-4. The module rounds `dy * gamma` to bfloat16
  before the projection term cancels part of it, where the baseline keeps it in float32; where the cancellation is deep,
  single elements need `k` up to 285.7, beyond the largest `k` allowed. The rule: at `k` 8 the fraction admits every
  element of a correct implementation with its error doubled. Over the 104 scored and 5203 fresh draws, the module's
  rounding put at most 99 elements beyond `k / 2` (2.52e-4 of the output, at 128 tokens, where the fraction admits 117)
  and at most 1.37e-5 of the output beyond `k`; float32 implementations that round once, in several summation orders,
  needed `k` of at most 0.006. Admitted elements must lie within 16 times the bound: a zeroed token row exceeds it on
  every draw, and a row scaled by 0.8 fails every scored draw. The module's mean error stays within 0.76 of the bias
  test's threshold.
- `dgamma`: `sqnr` with `min_db` 103. Its float32 error depends on the order of the sum over up to 65536 tokens,
  which an element-wise bound relative to the baseline's two-level sum would tie to that order. Over the same draws,
  float32 sums in token order, in GEMM order, by torch's reduction and over 64 to 1024 strided partial rows read
  106.54 dB or more against the reference (the lowest at 65535 tokens); 103 dB keeps 3.5 dB below that. The bound
  requires the products from the float32 normalized input, as the interface's float32 output does: a weight gradient
  formed from the bfloat16-rounded normalized input, as the module's own autograd forms it, reads 49.2 to 60.2 dB and
  fails on every draw.
