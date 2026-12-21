# Backward of the Gemma 3n E4B GELU MLP, dense layers (bf16, hidden 2048, intermediate 16384)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `gemma_3n_e4b`: `google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, whose `config.json` (`text_config`) gives `hidden_size` 2048,
  `intermediate_size` 16384 in all 35 decoder layers, `hidden_activation` "gelu_pytorch_tanh" and
  `activation_sparsity_pattern` 0.95 in layers 0-9 and 0.0 in layers 10-34.
- Block `Gemma3nTextMLP` (`model.layers.*.mlp`), `src/transformers/models/gemma3n/modeling_gemma3n.py` lines 950-985
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`, in the dense layers 10-34, whose
  `activation_sparsity` is 0; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the MLP of layers 10-34 holds 20.9% of Gemma 3n
  E4B's training floor, 66.4% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:16384]^T,  up = x @ w_up[16384:]^T,  h = gelu_tanh(gate) * up,  out = h @ w_down
          gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
inputs:   x [n_tokens, 2048], w_up [32768, 2048], w_down [16384, 2048], grad_out [n_tokens, 2048]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * gelu_tanh(gate),  grad_gate = grad_h * up * gelu_tanh'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 2048]
          grad_w_up = [grad_gate | grad_up]^T @ x          [32768, 2048]
          grad_w_down = h^T @ grad_out                     [16384, 2048]
```

All tensors are bfloat16. `gelu_tanh` is Transformers' `gelu_pytorch_tanh`, the tanh approximation of GELU, not the
erf form, and `gelu_tanh'` its exact derivative; the task's function is the tanh form. The inputs are the forward
operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up` stacks `gate_proj.weight` over `up_proj.weight`; `w_down`
is `down_proj.weight` transposed), then `grad_out`. Nothing the forward saved is given; `n_tokens` is the only varying
axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Gemma3nTextMLP.forward` (lines 962-969, without the Gaussian top-k
branch of lines 964-965, which layers 10-34 skip, and with the tanh form of GELU written out) in float64 from the
bfloat16 inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate
rounding. Checked against the pinned `Gemma3nTextMLP` (built from the Gemma 3n E4B text config for layer 10) in
float64 with this task's weights and `.backward()`: equal to within 1e-15 of each gradient's largest value on every
scored draw.

## Baseline

`baseline/kernel.py` is the backward of `Gemma3nTextMLP.forward` from the pinned Transformers file, in eager PyTorch.
No production kernel computes this backward at the block's granularity, so the port is the baseline and **the score is
the speedup over it**. `run()` recomputes what the backward reads and the task does not give, `gate_proj`, `up_proj`
and `h` (the argument of `down_proj` on line 968), not the down projection's output. It forms
`grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and the
rest with `torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation, bfloat16 elementwise steps
(GELU's derivative in float32, rounded once) and `grad_x` the bfloat16 sum of the two branches' products, as a
training step with activation recomputation runs the block. Its outputs are bitwise those of autograd through the
whole bfloat16 module (the halves of `w_up` and the transposed view of `w_down` as its weights), and bitwise
reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.309 ms |
| 512 | 0.491 ms |
| 2048 | 1.17 ms |
| 4093 | 2.13 ms |
| 8192 | 3.86 ms |
| 16384 | 7.82 ms |
| 32768 | 15.5 ms |
| 65536 | 30.7 ms |

## Workloads

`n_tokens` is a training micro-batch of Gemma 3n E4B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 65536 tokens (for example 8 x 8192); the MLP treats every token alone. The 62 cases:

- Eight performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384, 32768 and 65536
  tokens, which are also checked.
- 54 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 65536, and of each from 32
  to 2048 both in [4096, 8192) and in [32768, 65536], for the weight gradients' sums over tokens; one-token tails past
  128, 4096 and 8192; 2079 (31 past 2048); tails of more than half a 128- and a 256-token tile in every factor-of-4
  span of the performance sizes; and, next to the axis maximum, last tiles of 1, 2, 63, 127 and 255 tokens past a
  multiple of 256 (63489 and 63490, 1 and 2 past a multiple of 2048, then 65343, 65407 and 65535).
- Two of them, 2058 and 63490 tokens (suffix `_masked`), hold exactly zero `grad_out` rows (see Inputs).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

Statistics are in float64 from the bfloat16 inputs, over the scored draws.

- `x`, standing for `pre_feedforward_layernorm`'s output: normal plus a mean direction shared by every token (0.3
  times a normal vector), each channel scaled by `exp(0.25 z)` (z standard normal), scales normalized to a unit mean
  square. One token in 256 (at least one) is a spike token: 4 random channels, the same for every spike token, hold 16
  times the median channel scale with a fixed sign each. One token in 1024 (at least one) is a massive-activation
  token: the first spike channel holds +-3072 to +-12288 (log-uniform, random sign); its gates reach the thousands and
  its `h` passes 65504, the float16 maximum.
- `w_up` and `w_down`: normal with standard deviation 0.02, the config's `initializer_range` (the checkpoint's license
  does not allow reading its statistics); `gate` and `up` have a standard deviation of about 0.95. Two groups of units
  differ:
  - 32 large units (1/512 of the gate rows, 16 times larger, their rows of `w_down` 0.25 times the others): their
    gates pass |gate| = 13.1, where the tanh's argument passes 90, in every scored draw (largest |gate| 52.90 to 88.03
    per draw), so GELU and its derivative are exercised in both saturated tails. They carry 3.07 to 4.33% of
    `grad_x`'s energy per draw and at most 27.4% of any row's, so the per-row bound of `grad_x` is set by the ordinary
    units.
  - 256 near-dead units, drawn last, whose gate rows point against the mean direction of `x` (spike channels
    excluded): gate about -3.5 on every token (median -3.54 to -3.47 per draw), where GELU's derivative is small but
    not zero.
- `grad_out`: normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bfloat16 training without
  loss scaling, or, on a fair coin per draw, 2^-8 (a token-sum loss's magnitude; 59 of the 124 scored draws, 24 of the
  50 from 16384 tokens up). A massive-activation token's row is scaled by 2048 / (its massive value)^2, so that its
  terms in `grad_w_down` are about an ordinary token's. One other token in 8 (a confidently predicted token) has its
  row 2^-20 times that. In the `_masked` cases floor(n_tokens / 32) ordinary tokens' rows (tokens left out of the
  loss) are exactly zero, drawn last; other cases have none. No quiet or zero row lies among the last 256 tokens (the
  last half, below 512 tokens).

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16; its SQNR against the bf16-rounded reference is
46.89 to 46.96 dB for `grad_x`, 47.71 to 47.78 for `grad_w_up` and 47.91 to 48.15 for `grad_w_down` over the scored
draws. A correct kernel may round at fewer or other points. Seven such implementations ran on both scored draws of
every case and on 1117 named fresh draws, the four that need the most on 1600 more of 128, 129, 255 and 291 tokens: a
fused GELU backward forming the activation, its derivative and the products in float32 from the bfloat16 `gate`, `up`
and `grad_h` and rounding `grad_gate`, `grad_up` and `h` once (`grad_x` as one stacked product or as the bfloat16 sum
of the two paths', `tanh` also as a sigmoid), `gate`, `up` and `grad_h` kept in float32, every step in float32, and
the module's rounding with every output GEMM accumulated in float32, in one pass or with the token sums in four
partials. Every output takes `k = 8` and the smallest fraction that keeps all of them within the bound on every draw
with their errors doubled (at most half of the admitted elements need more than `k`; no other element needs more than
`k / 2 = 4`).

- `grad_x`: `max_violation_fraction = 4e-6` (1 element at 128 tokens, 536, a quarter of a token row, at 65536). The
  two-path fused backward needs the most, `k` = 5.25. `k = 7` would need 1.52e-5, which at 65536 tokens admits more
  elements than a token row scaled by 0.8 puts over the bound.
- `grad_w_up` and `grad_w_down`: `max_violation_fraction = 3.1e-5` and `1.61e-5` (2080 elements of 67108864, about one
  2048-element row, and 540 of 33554432, about a quarter of one). Their sizes do not grow with `n_tokens`. At 128 and
  129 tokens an element sums few tokens, and one token's rounding of `grad_gate` or `grad_up` times a large `x` sets
  its error: there the fused backward puts up to 2059 elements of `grad_w_up` and 537 of `grad_w_down` over `k / 2` on
  one draw, which sets the fractions, and needs `k` up to 40.7 on single elements (10.2 times the bound with its
  errors doubled, within the 16 times admitted elements may reach). No `k` up to 8 brings `grad_w_up`'s need below one
  row.