# Gemma 3n E4B activation-sparse gated GELU MLP, backward (bf16, hidden 2048, intermediate 16384, sparsity 0.95)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `gemma_3n_e4b`: `google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10` (`text_config`: `hidden_size` 2048, `intermediate_size` 16384,
  `hidden_activation` "gelu_pytorch_tanh", `activation_sparsity_pattern` 0.95 for layers 0-9).
- Block `Gemma3nTextMLP` of layers 0-9 (`model.layers.*.mlp`), `src/transformers/models/gemma3n/modeling_gemma3n.py`
  lines 950-985 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22` (`forward`, lines 962-969,
  with `_gaussian_topk`, lines 971-985); this task is its vector-Jacobian product.
- Census v2 training inventory (MI355X, batch 1 x 4093 tokens): the activation-sparse layers' MLP
  (`model.layers.0.mlp` x8, `model.layers.4.mlp` x2) holds 11.2% of Gemma 3n E4B's training floor, 68.8% of it in the
  backward.

## Interface

```text
forward:  gate = x @ w_up[:16384]^T, up = x @ w_up[16384:]^T, cut = mean(gate) + 1.6484375 * std(gate),
          d = gate - cut, a = relu(d), h = gelu_tanh(a) * up, out = h @ w_down
inputs:   x [n_tokens, 2048], w_up [32768, 2048], w_down [16384, 2048], grad_out [n_tokens, 2048]
outputs:  grad_h = grad_out @ w_down^T,  grad_up = grad_h * gelu_tanh(a)
          g_a = grad_h * up * gelu_tanh'(a) where d > 0, else 0;  s = sum of g_a over the token's 16384 units
          grad_gate = g_a - s / 16384 - 1.6484375 * s * (gate - mean(gate)) / (16384 * std(gate))
          grad_x = [grad_gate | grad_up] @ w_up     [n_tokens, 2048]
          grad_w_up = [grad_gate | grad_up]^T @ x   [32768, 2048]
          grad_w_down = h^T @ grad_out              [16384, 2048]
```

`gelu_tanh(a) = 0.5 a (1 + t)`, `t = tanh(sqrt(2 / pi) (a + 0.044715 a^3))`, is GELU's tanh approximation
(`gelu_pytorch_tanh`, not the erf form), and `gelu_tanh'(a) = 0.5 (1 + t) + 0.5 a (1 - t^2) sqrt(2 / pi) (1 + 3 x
0.044715 a^2)`. The mean and the standard deviation (divisor 16384) are over each token's gates; the gradient flows
through both. All tensors are bfloat16, in the forward operator's layouts (`w_up` stacks `gate_proj.weight` over
`up_proj.weight`; `w_down` is `down_proj.weight` transposed). Nothing the forward saved is given. The reference takes
the statistics in float64; the baseline, as the bfloat16 module, accumulates them in float32 and rounds the mean, the
standard deviation, their product with 1.6484375 (`Normal(0, 1).icdf(0.95)` cast to bfloat16) and the cutoff to
bfloat16; a kernel may take them in any precision and order. `n_tokens` is the only varying axis; there is no mutable
state.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, 4096 tokens at a time, with no intermediate
rounding. Checked against Transformers' `Gemma3nTextMLP` (layer 0) in float64 with `.backward()`: that module keeps
the float32 `icdf`, 1.6448536, as its multiplier (bfloat16 casts it to 1.6484375), and `reference.py` with that
multiplier matches it to within 1.4e-15 of each gradient's largest value on every scored draw.

## Baseline

`baseline/kernel.py` is the backward of `Gemma3nTextMLP.forward` and `_gaussian_topk` of the pinned file in eager
PyTorch (changes in `task.yaml`). No production kernel computes this backward with its cutoff, so the port is the
baseline and **the score is the speedup over it**. `run()` recomputes the gate and up products, the cutoff and `h`,
not the down projection's output; it forms `grad_h` and `grad_w_down` as autograd's matrix-product backward does and
the rest with `torch.autograd.grad` from `h`, in bfloat16 with float32 GEMM accumulation, as a training step with
activation recomputation runs the block. Its outputs are bitwise those of the bfloat16 module's `.backward()` (with
`down_proj.weight` the transposed view of `w_down`) and bitwise reproducible on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.424 ms |
| 512 | 0.647 ms |
| 2048 | 1.48 ms |
| 4093 | 2.68 ms |
| 8192 | 4.91 ms |
| 16384 | 9.75 ms |
| 32768 | 19.2 ms |

## Workloads

`n_tokens` is a training micro-batch of Gemma 3n E4B's language model on one device, batch x sequence length
flattened (batch 1-64, sequence 128-8192), from 128 to 32768 tokens; the MLP treats every token alone. The 50 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 43 correctness-only cases: every residue modulo 32, and modulo 4 in each power-of-two bucket from 1024 tokens up;
  an odd size in every bucket; an odd multiple of each power of two from 16 to 32768 (of 32 to 2048 in [16384,
  32768], for the weight gradients' sums over tokens); 143, 159, 191 and 255; tails of more than half a 128- and a
  256-token tile in every factor-of-4 span; 19 and 17 past a multiple of 2048 (2067 and 30737).
- Suffixed (see Inputs): `_hardtail` at 32513, 32515 and 32767 tokens (last 64-, 128- and 256-row tiles of 1, 3 and
  63, 127 or 255 rows); `_skewed` at 159 and 16416, `_steady` 191 and 16448, `_cold` 143 and 30737, `_coherent` 148
  and 16409.

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the 100 scored draws.

- `x` (the pre-feedforward RMS norm's output): normal plus a shared mean direction, channel scales `exp(0.25 z)`. One
  token in 256 has 4 fixed channels at 16 times the median scale; one in 1024 is a massive-activation token (the first
  of them at +-3072 to +-12288).
- `w_up`, `w_down`: normal with standard deviation 0.02, the config's `initializer_range` (the checkpoint's license
  does not allow reading its statistics); every gate row gets 0.4 times a shared unit direction. 16 gate rows are 12
  times larger (their `w_down` rows 0.1 times): `a` passes 10.1, where `(exp(2z) - 1) / (exp(2z) + 1)` overflows
  float32, in every draw but the `_cold` cases', and `h` passes 65504 (float16's maximum) in 93 of the 100 draws. 256
  near-dead gate rows sit about 3.5 below the others' mean: their gradient comes only through the statistics.
- The gradient jumps at the cutoff, so each token is moved until its cutoff lies at -0.3 to -0.1 of its gates'
  standard deviation (skewed tokens' stay put) and no gate lies within 0.05 standard deviations below it or 0.15
  above it (measured: cutoffs at -0.33 to +0.05, the nearest gates at least 0.050 below and 0.159 above); then a token
  whose module cutoff changes when its gates' mean or standard deviation moves by up to 1e-4 of their standard
  deviation is scaled by 1 + u, u uniform in [-0.02, 0.02], until none is left.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss) or, on a fair coin per draw, 2^-8 (a token-sum
  loss; 56 of the 100 draws, 17 of the 36 from 16384 tokens up); a massive-activation token's row is scaled by
  `2048 / spike^2`.
- Suffixes: `_skewed`, three groups of 10, 15 and 20% of the units and one token in 16 aligned with a group, which
  keeps about its whole group (`grad_out` row 2^-6 times); `_steady`, 192 units about 4 above the others' mean gate,
  up rows 3 times; `_cold`, no large units or massive-activation tokens, and one token in 32 (none in the last 64)
  with a zero `grad_out` row; `_hardtail`, the last 256 tokens' `grad_out` rows 8 times; `_coherent`, up and `w_down`
  rows gain a row's norm along one shared direction each, so the gradient through the statistics is coherent per
  token.

## Comparison

- `grad_x`: `baseline_relative` with `k = 8` and `max_violation_fraction = 8e-6` (2 elements at 128 tokens, 536, about
  a quarter of one 2048-element token row, at 32768). The baseline rounds every GEMM output and elementwise step to
  bfloat16, so a correct implementation that rounds elsewhere errs at other elements and the default `k = 2` with no
  violation rejects it. The rule takes the smallest integer `k` at which a fraction of at most about 2e-5 keeps every
  measured correct implementation within the bound on every draw with its errors doubled; none up to 8 (the largest
  allowed) does. The fraction admits less than a token row at 32768 tokens, so a row zeroed or scaled by 0.8 fails at
  every size. On both scored draws of every case and 1043 fresh draws, implementations with float32 elementwise steps
  rounding `grad_gate`, `grad_up` and `h` once, float32 throughout, and the module's rounding with other GEMM kernels,
  a stacked `grad_x` product or float32 weight-gradient partials put no element past `k`; with errors doubled each
  passes every draw but four (the stacked product, fresh 128- and 148-token draws, 2 to 5 elements of a row).
- `grad_w_up`: `sqnr` with `min_db = 38.3`; `grad_w_down`: `sqnr` with `min_db = 36.0`. A weight-gradient row sums one
  unit's terms over the tokens, and at 128 tokens many units are active in one or two tokens, so a per-row bound would
  compare one or two roundings. Each floor is 3 dB below the least accurate of those implementations on every draw
  (41.35 and 39.08 dB). In the `_hardtail` cases either gradient summed without the partial last tile of tokens reads
  at most 29.6 dB (`grad_w_up`) and 32.9 dB (`grad_w_down`); in the `_coherent` cases `grad_w_up` without the gradient
  through the statistics reads at most 20.0 dB, and without it only in the never-active units' rows at most 30.3 dB,
  on both draws.
