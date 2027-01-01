# RMSNorm backward of Qwen3-30B-A3B, Qwen3-Omni-30B-A3B and Gemma 3n E4B in training (bfloat16, hidden size 2048)

The vector-Jacobian product of the decoder layers' RMSNorm `y = gamma * x * rsigma`, `rsigma = rsqrt(mean(x^2) +
1e-6)` per token, given the `rsigma` the forward saved:

```text
dx     = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)    over the hidden axis, rounded to bfloat16
dgamma = sum over tokens of dy * x * rsigma                            float32
```

## Census origin

- Subset `model`; models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`),
  `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`,
  `thinker_config.text_config`) and `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, `text_config`). All three give `hidden_size` 2048 and `rms_norm_eps` 1e-6
  in bfloat16 (48, 48 and 35 decoder layers).
- Phase `train`, direction backward. Block: `Qwen3MoeRMSNorm` (`input_layernorm`, `post_attention_layernorm`; the
  Omni thinker's `Qwen3OmniMoeThinkerTextRMSNorm` is the same code) and `Gemma3nRMSNorm` with its weight (Gemma 3n's
  input, post-attention, pre- and post-feedforward and post-per-layer-input norms), which scales by the weight itself.
  The same class at this width also runs inside Gemma 3n's AltUp (`router_norm`) and LAuReL (`post_laurel_norm`)
  blocks, as part of those blocks.
- Inventory (MI355X, batch 1 x 4093 tokens): the two Qwen3 norms are 13.24% of each Qwen3 model's training floor (6.62%
  each), Gemma 3n's five 18.49% (3.6 to 3.8% each); 73.9% (Qwen3) and 73.4% (Gemma 3n) of it is this backward.

## Interface

- Inputs: the output gradient `dy [n_tokens, 2048]` bfloat16, the forward's input `x [n_tokens, 2048]` bfloat16, the
  norm weight `gamma [2048]` bfloat16 and the forward's per-token `rsigma [n_tokens]` float32.
- Outputs: `dx [n_tokens, 2048]` bfloat16 and `dgamma [2048]` float32. No state is updated.

## Reference

`reference.py` computes `dx = dy * rsigma * gamma - rsigma^3 * x * mean(dy * x * gamma)` and `dgamma = sum(dy * x *
rsigma)` in float64 from the given `rsigma`, 32768 tokens at a time, with nothing rounded. It is the gradient of
`Qwen3MoeRMSNorm.forward` (lines 295-300 of the class at lines 285-303 of
`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py`) and of `Gemma3nRMSNorm._norm` and `forward` (lines 139-142
and 144-148 of the class at lines 130-148 of `src/transformers/models/gemma3n/modeling_gemma3n.py`),
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. Check: `torch.autograd.grad` through the
three pinned modules in float64 (float32 casts promoted), the reference given their float64 `rsigma`, agreed within
2.8e-16 (`dx`) and 6.5e-16 (`dgamma`) of the largest element on every scored draw on MI355X.

## Baseline

The baseline is AITER's Triton RMSNorm backward (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`,
`_rmsnorm_bwd_triton` and `_rmsnorm_bwd_dg_reduce_triton` in `_triton_kernels/normalization/rmsnorm.py`, launched as
`_rmsnorm_backward` in `aiter/ops/triton/normalization/rmsnorm.py`): `min(n_tokens, 256)` persistent programs, each
taking every 256th row as one 2048-wide block, write `dx` from float32 arithmetic rounded once and a float32 row of
partial `dgamma` each, which a second kernel sums into the float32 `dgamma` (upstream stores it in `gamma`'s
bfloat16). The score is the speedup over these kernels.

`pytorch_baseline/kernel.py` is the Qwen3 module's backward written out in the order and at the rounding points of
its autograd graph, with the given `rsigma` and no forward output recomputed. Its `dx` rounds `dy * gamma` to bfloat16
first, as the module does (Gemma 3n's keeps that product in float32), and is bitwise equal to `torch.autograd.grad`
through the pinned Qwen3 modules in bfloat16 on every scored draw. The module's weight gradient is bfloat16, from its
bfloat16-rounded normalized input; the port sums `dgamma` in float32 from the float32 `x * rsigma`, the interface's
output. It is timed beside the baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing); the bytes
are `dy`, `x` and `rsigma` read and `dx` written once:

| Tokens | Bytes | Baseline | PyTorch baseline |
| ---: | ---: | ---: | ---: |
| 128 | 1.6 MB | 5.8 us | 54.5 us |
| 777 | 9.6 MB | 9.5 us | 92.4 us |
| 2058 | 25.3 MB | 14.2 us | 138.3 us |
| 4093 | 50.3 MB | 21.5 us | 213.6 us |
| 8192 | 100.7 MB | 34.1 us | 351.8 us |
| 20475 | 251.7 MB | 76.0 us | 857.7 us |
| 32768 | 402.8 MB | 114.4 us | 1.333 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 32768 tokens (4 x 8192).

- Seven performance cases: 128, 777, 2058, 4093 (the inventory point), 8192, 20475 and 32768 tokens. The largest timed
  and checked size is 32768.
- 38 correctness-only cases cover every residue of the token count modulo 32; every residue modulo 4 in each
  power-of-two bucket from 128 up; tails of 1, 2 or 3, and 255 rows past a multiple of 256 just below 8192 (7937,
  7938, 8191) and next to the maximum (32513, 32515, 32767); odd multiples of 16 to 128 next to the maximum; an odd
  size in every power-of-two bucket; 143, 255, 511 and 1023; tails past half a 128- and a 256-token tile in each
  factor-of-4 span of the timed sizes; and 30734, 14 past a multiple of 2048 above half the maximum.
- Cases are listed largest first, large and small alternating.

## Inputs

All four come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)`, stratified over the tokens (one exponent per `1 / n_tokens` slice of the
  range, in random order), times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a standard
  normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least one)
  carries a massive activation of `2^U(7, 11)` times its scale in two channels. Unlike the forward scenario's `x`, no
  channel is enlarged and the channel scales spread less, which keeps `dgamma`'s energy spread over the channels.
- `gamma`: a median of `2^U(-7, 1)` with a log-normal spread `exp(s z)`, `s = U(0.15, 0.7)`; 2 channels near zero, 4
  negative and 4 `2^U(1, 4.5)` times larger, after per-tensor summary statistics of the trained Qwen3-30B-A3B decoder
  norm weights (Apache-2.0, read from the safetensors at the revision above; no values stored).
- `rsigma`: `rsqrt(mean(x^2) + 1e-6)` from the bfloat16 `x` in float32, as the module computes it.
- `dy`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`; `g` is a fair coin per draw, `2^-20`
  (a token-mean loss; all of `dy` then lies below float16's normal range) or `2^-8` (a token-sum loss). One row in 8 (not
  a massive token) adds a component of its size along `x * rsigma`, so the projection term of `dx` is as large as the
  direct term there; another row in 8 is `2^-20` times smaller (a confidently predicted token). After the coin, one row
  in 128 (at least one) is set to zero (a token left out of the loss). These small and zero rows avoid massive tokens
  and the last 256 tokens (the last half below 512).
- On the scored draws `rsigma` runs from 0.000288 to 414.21 and `x` reaches 122880, past float16's 65504 (in both
  draws of 8 cases, one draw of 12 more). 44 of the 90 draws take the token-sum magnitude: both draws of the two
  largest cases (32768, 32767), neither of the next (32752). `dgamma`'s ten largest elements hold at most 16.9% of its
  energy.

## Comparison

- `dx`: `baseline_relative` with `k` 8 and `max_violation_fraction` 2.4e-5 (6 elements at 128 tokens, 1610, 0.79 of one
  2048-element token row, at 32768). The Qwen3 modules round `dy * gamma` to bfloat16 before the projection term cancels
  part of it, where the baseline keeps it in float32; where the cancellation is deep, single elements need `k` up to 157
  (the largest `(|err| - 2^-8 |y|) / max(|baseline err|, row RMS)`). Implementations that keep `dy * gamma` in float32
  (Gemma 3n's module, float32 or float64 throughout, other summation orders) need `k` below 0.004. The rule: `k` 8, the
  largest allowed, and a fraction below one token row at the largest case. Over the 90 scored and 6246 fresh draws the
  Qwen3 module puts at most 7.4e-6 of an output's elements past `k` 8 on the scored draws and at most 1.91e-5 on the
  fresh ones (5 elements at 128 tokens, where 6 are admitted); no `k` up to 8 holds a twofold margin for its outliers.
  Its mean error stays within the bias test's threshold on every draw.
- `dgamma`: `sqnr` with `min_db` 105. Its float32 sum over up to 32768 tokens depends on the reduction order, and the
  baseline's error at one channel is a single sample of that order's rounding, so a bound relative to it per element
  does not fit. Every float32 order measured (token by token, `einsum`, per program, in chunks) stays at or above
  109.3 dB on every scored and fresh draw (the lowest at 32515 to 32752 tokens); 105 dB keeps 4.3 dB below that. The
  bound rejects `dgamma` summed from the bfloat16-rounded normalized input, the Qwen3 module's own weight gradient
  (53.5 to 59.6 dB, every draw): the interface's `dgamma` is the float32 sum from the float32 `x * rsigma`, as the
  baseline computes it and as Gemma 3n's module does before its cast to the bfloat16 parameter.
