# Backward of the Nemotron-H 8B squared-ReLU MLP (bf16, hidden 4096, intermediate 21504)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `nemotron_h_8b`: `nvidia/Nemotron-H-8B-Base-8K` at
  revision `94ea861e008c2dfced3e8e1302094024077aa04e`, whose `config.json` gives `hidden_size` 4096,
  `intermediate_size` 21504, `mlp_hidden_act` "relu2" and `mlp_bias` false. 24 of its 52 decoder layers (the `-`
  entries of `hybrid_override_pattern`) are this MLP.
- Block `NemotronHMLP` (`model.layers.1.mixer` and the other MLP layers' mixers),
  `src/transformers/models/nemotron_h/modeling_nemotron_h.py` lines 639-650 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, with `ACT2FN["relu2"]`, `ReLUSquaredActivation`
  (`src/transformers/activations.py` lines 206-214); this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `NemotronHMLP` holds 18.3% of Nemotron-H 8B's
  training floor, 67% of it in the backward.

## Interface

```text
forward:  pre = x @ w_up^T,  h = relu(pre)^2,  out = h @ w_down^T
inputs:   x [n_tokens, 4096], w_up [21504, 4096], w_down [4096, 21504], grad_out [n_tokens, 4096]
outputs:  grad_h = grad_out @ w_down,  grad_pre = 2 relu(pre) * grad_h
          grad_x = grad_pre @ w_up                [n_tokens, 4096]
          grad_w_up = grad_pre^T @ x              [21504, 4096]
          grad_w_down = grad_out^T @ h            [4096, 21504]
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_ungated`'s (`w_up` is `up_proj.weight`,
`w_down` is `down_proj.weight`, as Transformers stores them), followed by `grad_out`. Nothing the forward saved is
given: `pre` and `h` are recomputed from `x`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `NemotronHMLP.forward` (lines 649-650, with
`ReLUSquaredActivation.forward`, lines 211-214 of `activations.py`) in float64 from the bfloat16 inputs, 8192 tokens
at a time (the weight gradients summed in float64 over the chunks), with no intermediate rounding. Checked once
against the pinned Transformers `NemotronHMLP` built from the Nemotron-H config in float64 with this task's weights
and `.backward()`: equal to within 1e-14 of each gradient's largest value on every scored draw, and exactly up to
8192 tokens.

## Baseline

`baseline/kernel.py` is the backward of `NemotronHMLP.forward` from the pinned Transformers file, in eager PyTorch.
No production kernel computes this backward at the block's granularity, so the port is the baseline and **the score
is the speedup over it**. `run()` recomputes what the backward reads and the task does not give, `up_proj`'s product
and `h` (line 650), and not the down projection's output, which no gradient needs. It forms
`grad_h = grad_out @ w_down` and `grad_w_down = grad_out^T @ h` as autograd's matrix-product backward does and takes
`grad_x` and `grad_w_up` with `torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation, `pre`,
`h` and `grad_h` rounded to bfloat16 and `grad_pre` rounded once, as a training step with activation recomputation
runs the block. Its outputs are bitwise those of the bfloat16 Transformers module's `.backward()` given the same
weights, and bitwise reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.469 ms |
| 512 | 0.710 ms |
| 2048 | 1.74 ms |
| 4093 | 3.29 ms |
| 8192 | 6.15 ms |
| 16384 | 11.9 ms |
| 32768 | 23.8 ms |

## Workloads

`n_tokens` is a training micro-batch of Nemotron-H 8B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 44 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 37 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768; odd multiples of
  32 to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; sizes one past
  128 and 4096, one short of 256, 31 past a multiple of 2048 (2079 and 20511), tails of more than half a 128- and a
  256-token tile, and 32741 (37 past a multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`w_down` is drawn by the evaluator first (normal, standard deviation 1/sqrt(21504)); `inputs.py` then draws `x`,
`w_up` and `grad_out`. The checkpoint's license is not Apache-2.0 or MIT, so every distribution is synthetic.

- `x`, standing for the block's RMS norm output: normal plus a mean direction shared by every token (0.3 times a
  normal vector), each channel scaled by `exp(0.25 z)` and each token by `exp(0.2 z)` (z standard normal; channel
  scales normalized to a unit mean square). One token in 512 (at least two) is a hot token, scaled as a whole by 24
  or 80 instead, alternately: a synthetic range stress that drives `relu^2` far along its range, beyond what a
  norm's output holds. One token in 256 (at least one) is a spike token whose values in 4 random channels, the same
  for every spike token, are 16 times the channel's scale with a fixed sign per channel.
- `w_up`: normal with standard deviation 1/sqrt(4096), each row scaled by `exp(0.1 z)`, so a pre-activation's
  standard deviation is about its token's scale and about half of `h` and `grad_pre` is exactly zero. Per draw, the
  largest pre-activation of a token at 24 is 95.07 to 142.99, of a token at 80 304.94 to 519.57 (19 to 1098
  pre-activations above 256, where `h` passes 65536), and of the other tokens 7.07 to 13.05 (`x @ w_up^T` in float64
  from the bfloat16 inputs, over every token of every scored draw). A block of 384 consecutive units at a random
  position has its rows pointed against the mean direction, so its pre-activations are negative for every token (at
  most -1.03): its columns of `h` and `grad_pre`, rows of `grad_w_up` and columns of `grad_w_down` are exactly zero,
  in whole tiles.
- `grad_out`: normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bfloat16 training without
  loss scaling, in every draw. A hot token's row is its scale squared (576 or 6400) times smaller, a choice of the
  task rather than a measured gradient pattern, so its terms in the weight gradients are as large as any other
  token's.

## Comparison

The baseline rounds every GEMM output and `pre`, `h`, `grad_h` and `grad_pre` to bfloat16 and is bitwise repeatable
(SQNR against the bf16-rounded reference 48.80 to 48.89 dB for `grad_x`, 48.75 to 48.86 for `grad_w_up` and 47.15 to
47.30 for `grad_w_down` over the 88 scored and 968 fresh draws). A correct implementation that rounds at other points
has errors of the same size at other elements, so `k = 2` with no violation rejects it. Six such implementations ran
on every draw: float32 GEMMs with the module's four bfloat16 roundings, bfloat16 GEMMs with the elementwise steps in
float32, `pre` and `grad_h` kept in float32 with `h` and `grad_pre` rounded once, every step in float32, the weight
gradients summed over 4096-token chunks in float32, and `grad_x` and `grad_h` each as two float32 halves of its
reduction. Without a fraction they need `k` up to 3.68 for `grad_x` (at 4093 tokens), 11.2 for `grad_w_up` and 11.0
for `grad_w_down` (at 128 and 132 tokens, where a weight-gradient element sums the fewest products). The bounds below
hold two margins for all six on every draw: at most half of the admitted elements exceed `k`, and outside the admitted
elements none needs more than `k / 2`. The elementwise check would therefore still pass every one of them with its
errors doubled.

- `grad_x`: `k = 5`, `max_violation_fraction = 2e-6` (1 element at 128 tokens, 268, a fifteenth of one 4096-element
  token row, at 32768). No element exceeds `k`; outside the admitted ones none needs more than 2.42.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 1e-5`; `grad_w_down`: `k = 7`, `max_violation_fraction = 5e-6`.
  Their sizes do not grow with `n_tokens`, so each fraction admits a fixed number of elements in every case (880 and
  440: about a fifth of one 4096-element row of `grad_w_up`, a fiftieth of one 21504-element row of `grad_w_down`). At
  most 1 and 23 elements exceed `k` (the 23 at 132 tokens; peaks under 1.5 times the bound); outside the admitted ones
  none needs more than 2.71 and 2.93.
