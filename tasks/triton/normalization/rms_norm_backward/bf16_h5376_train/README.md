# RMSNorm backward of the Gemma 4 31B text model in training (bfloat16, hidden size 5376)

The vector-Jacobian product of the decoder layers' RMSNorm `y = gamma * x * rsigma`, `rsigma = (mean(x^2) +
1e-6)^(-1/2)` per token, given the `rsigma` the forward saved:

```text
dx     = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)    over the hidden axis, rounded to bfloat16
dgamma = sum over tokens of dy * x * rsigma                            float32
```

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`, `config.json` `text_config`: `hidden_size` 5376, `rms_norm_eps` 1e-6,
  60 decoder layers, bfloat16).
- Phase `train`, direction backward. Block: `Gemma4RMSNorm` (`with_scale` true), the decoder layers'
  `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm` and `post_feedforward_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens), over the 50 sliding-window and 10 full-attention layers:
  `input_layernorm` and `pre_feedforward_layernorm` are 4.30% of the model's training floor each,
  `post_attention_layernorm` and `post_feedforward_layernorm` 4.13% each, 16.9% together; 73.5% of that is this
  backward.

## Interface

- Inputs: the output gradient `dy [n_tokens, 5376]` bfloat16, the forward's input `x [n_tokens, 5376]` bfloat16, the
  norm weight `gamma [5376]` bfloat16 and the forward's per-token `rsigma [n_tokens]` float32.
- Outputs: `dx [n_tokens, 5376]` bfloat16 and `dgamma [5376]` float32. No state is updated.

## Reference

`reference.py` computes `dx = rsigma * (dy * gamma - x_hat * mean(dy * gamma * x_hat))` with `x_hat = x * rsigma` and
`dgamma = sum(dy * x_hat)` in float64 from the given `rsigma`, 16384 tokens at a time, with nothing rounded. It is the
gradient of `Gemma4RMSNorm._norm` and `forward` (lines 214-217 and 219-223 of the class at lines 205-223 of
`src/transformers/models/gemma4/modeling_gemma4.py`, huggingface/transformers at
`e41087b973a6542ad64f341b68ed8991b0318e22`). Check: `torch.autograd.grad` through the pinned module run in float64
(its `.float()` casts promoted), with the reference given that module's float64 `rsigma`, agreed within 2.3e-16 (`dx`)
and 1.1e-15 (`dgamma`) of the largest element on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm backward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`_rmsnorm_bwd_triton` and `_rmsnorm_bwd_dg_reduce_triton` in `_triton_kernels/normalization/rmsnorm.py`, launched as
`_rmsnorm_backward` in `aiter/ops/triton/normalization/rmsnorm.py`): a persistent kernel of `min(n_tokens, 256)`
programs (one per compute unit) that step through the rows with a stride of the program count, each row one 8192-wide
block masked to 5376 channels, write `dx` from float32 arithmetic, rounded once, and keep a float32 row of partial
`dgamma` per program; a second kernel sums those rows in blocks of 128 into the float32 `dgamma` (AITER's launcher
returns gamma's dtype). Like the module's backward, it keeps float32 throughout and rounds `dx` once. The score is
the speedup over these kernels.

`pytorch_baseline/kernel.py` is the Transformers module's backward the kernels replace, written out in the order and
at the rounding points of its autograd graph with the given `rsigma` (the power's gradient factor
`mean_squared^(-3/2)` taken as `rsigma^3`); it recomputes no forward output, only the float32 normalized input the
weight gradient needs. On every scored draw its `dx` differs from autograd through the pinned module in bfloat16 in at
most 1.8e-5 of the elements (those factors differ in float32's last bits), and its `dgamma`, rounded to bfloat16,
equals the module's weight gradient bitwise; it keeps the float32 sum, the interface's output. It is timed beside the
baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | Baseline | PyTorch baseline |
| ---: | ---: | ---: |
| 128 | 7.7 us | 66.8 us |
| 2048 | 21.1 us | 252.9 us |
| 4093 | 33.7 us | 440.3 us |
| 8192 | 56.1 us | 871.6 us |
| 16384 | 103.8 us | 1.684 ms |
| 32768 | 190.3 us | 3.273 ms |
| 65536 | 374.9 us | 6.503 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 128, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest
  timed and checked size is 65536.
- 41 correctness-only cases. With the performance cases the token counts cover every residue modulo 32, every residue
  modulo 4 below 256 tokens and in each power-of-two bucket from 1024 up, an odd size in each bucket from 128 up, an
  odd multiple of every power of two from 16 to the axis maximum, and of each from 32 to 2048 in `[32768, 65536]`
  (`dgamma` sums over the tokens). Below 256 tokens, where the baseline's reduction sums one partial row per token,
  129, 143, 158, 200 and 255 leave 1, 15, 30, 72 and 127 rows in its last block of 128. Above half the axis maximum,
  65281, 65027, 49165, 40980, 36888, 60444, 57334 and 65535 end 1, 3, 13, 20, 24, 28, 246 and 255 tokens past a
  multiple of 256 (the baseline's row stride); each factor-of-4 span of the performance sizes holds a tail past half a
  128- and a 256-token tile, and 2055 and 49165 lie 7 and 13 tokens past a multiple of 2048.
- Cases are listed largest first, small and large alternating.

## Inputs

All four come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)` times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a
  standard normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least
  one) carries a massive activation of `2^U(7, 11)` times its scale in two channels; the first of them takes its scale
  from `2^U(5.5, 6)` and its first massive value from `2^U(10.75, 11)` times that scale, so `x` passes float16's 65504
  in every draw.
- `gamma`: a median of `2^U(-7, 6)` with a log-normal spread `exp(s z)`, `s = U(0.25, 1.25)`; 84 channels near zero,
  42 negative and 21 that are `2^U(1, 4.5)` times larger, clamped to `+-1248`. This follows per-tensor summary
  statistics of the 240 trained Gemma 4 31B decoder-layer norm weights (Apache-2.0, byte ranges of the safetensors at
  the revision above, no values stored): median `|w|` 1.39e-4 to 268, log spread `(ln P90 - ln P10 of |w|) / 2.563`
  0.0913 to 2.8001, largest channel 1 to 2373.1 times the median `|w|`, the largest `|w|` of all 1248.
- `rsigma`: `(mean(x^2) + 1e-6)^(-1/2)` from the bfloat16 `x` in float32 with `torch.pow`, bitwise as the module
  computes it.
- `dy`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`, `g` a fair coin per draw: `2^-20` (a
  token-mean loss; `|dy|` then stays below float16's normal range) or `2^-8` (a token-sum loss). One row in 8 (not a
  massive token) adds a component of its size along `x * rsigma`, so the projection term of `dx` is as large as the
  direct term there; another row in 8 is `2^-20` times smaller (a confidently predicted token). After the coin, one row
  in 128 (at least one) is set to zero (a token left out of the loss). Small and zero rows come from the tokens that are
  not massive and not among the last 256 (the last half below 512 tokens), so the last tokens keep ordinary gradients in
  every draw.
- On the scored draws `rsigma` runs from 0.0004257 to 406.343, the largest `|x|` of a draw from 78336 to 128000 and
  the median `|gamma|` from 0.008789 to 62.75. 43 of the 96 draws take the token-sum magnitude; the largest case (65536
  tokens) takes the token-mean one in both draws, 57334 tokens the token-sum one in both.

## Comparison

- `dx` keeps the operator default: `baseline_relative` with `k` 2, no violation admitted. The module and the baseline
  keep float32 arithmetic and round `dx` once, and the bound (`2^-8 |y|` plus twice the larger of the baseline's error
  at the element and its row's error RMS) admits such an implementation with its error doubled. Over both scored draws
  of every case and 514 fresh draws, implementations that round once (autograd through the module, the row's dot
  product summed in other orders or in float64) reached at most 0.334 of the bound, their doubled errors at most 0.998
  of it, and their mean error at most 0.58 of the bias test's threshold. Rounding `dy * gamma` to bfloat16 first
  exceeds the bound.
- `dgamma`: `sqnr` with `min_db` 102. Its float32 sum over up to 65536 tokens depends on the reduction order
  (correct orders differ at single channels by up to 255 times the baseline's own error, beyond any `k` up to 8).
  Float32 sums in token order (as per-token atomics add), in GEMM order, by torch's reduction and over strided partial
  rows read 106.26 dB or more against the reference on the scored and fresh draws measured, the lowest at 65536
  tokens; 102 dB keeps 4.26 dB below that. A weight gradient from the bfloat16-rounded normalized input reads at
  most 58.0 dB.
