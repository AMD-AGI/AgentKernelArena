# Backward of the Gemma 4 12B gated GELU MLP (bf16, hidden 3840, intermediate 15360)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `gemma_4_12b`: `google/gemma-4-12B` at revision
  `1a2c7729392586f5ecddae8807ee2ef741eabb9a` (`config.json`, `text_config`: `hidden_size` 3840, `intermediate_size`
  15360, `hidden_activation` "gelu_pytorch_tanh"; `use_double_wide_mlp` false, so all 48 layers' MLPs have these sizes).
- Block `Gemma4UnifiedTextMLP` (the language model's `model.layers.*.mlp`),
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 443-459 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Gemma4UnifiedTextMLP` holds 37.0% of Gemma 4
  12B's training floor (30.8% in the 40 sliding-window layers, 6.2% in the 8 full-attention layers), 66.6% of it in
  the backward.

## Interface

```text
forward:  gate = x @ w_up[:15360]^T,  up = x @ w_up[15360:]^T,  h = gelu_tanh(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 3840], w_up [30720, 3840], w_down [15360, 3840], grad_out [n_tokens, 3840]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * gelu_tanh(gate),  grad_gate = grad_h * up * gelu_tanh'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 3840]
          grad_w_up = [grad_gate | grad_up]^T @ x          [30720, 3840]
          grad_w_down = h^T @ grad_out                     [15360, 3840]
gelu_tanh(g)  = 0.5 g (1 + t),  t = tanh(sqrt(2 / pi) (g + 0.044715 g^3))
gelu_tanh'(g) = 0.5 (1 + t) + 0.5 g (1 - t^2) sqrt(2 / pi) (1 + 3 * 0.044715 g^2)
```

All tensors are bfloat16. The activation is part of the contract: Transformers' `gelu_pytorch_tanh`, the tanh
approximation of GELU, and its derivative, not the erf form. The inputs are the forward operator
`ff_a16w16_fused_gated`'s in its layouts (`w_up` stacks `gate_proj.weight` over `up_proj.weight`; `w_down` is
`down_proj.weight` transposed), then `grad_out`. Nothing the forward saved is given. `n_tokens` is the only varying
axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Gemma4UnifiedTextMLP.forward` (lines 457-459), GELU's tanh form
written out, in float64 from the bfloat16 inputs, 8192 tokens at a time (weight gradients summed in float64), with no
intermediate rounding. Checked against the pinned Transformers module built from the Gemma 4 12B text config, run in
float64 with `.backward()`: within 1e-15 of each gradient's largest value on every scored draw.

## Baseline

`baseline/kernel.py` is the backward of `Gemma4UnifiedTextMLP.forward` from the pinned Transformers file, in eager
PyTorch. No production kernel computes this backward at the block's granularity: **the score is the speedup over this
port**. `run()` recomputes the `gate_proj` and `up_proj` products and `h` (the argument of `down_proj` on line 458),
not the down projection's output, which no gradient needs; it forms `grad_h = grad_out @ w_down^T` and
`grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and the rest with `torch.autograd.grad` from
`h`: bfloat16 GEMM outputs with float32 accumulation, bfloat16 elementwise steps (GELU's derivative applied in float32
and rounded once) and `grad_x` the bfloat16 sum of the gate and up branches' products. Its outputs are bitwise those
of autograd through the whole bfloat16 module given the weights as views of `w_up` and `w_down`, and bitwise
reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.518 | 0.813 | 1.84 | 3.34 | 6.43 | 12.8 | 25.4 |

## Workloads

`n_tokens` is a per-device training micro-batch of Gemma 4 12B, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (4 x 8192); the MLP treats every token alone. The 56 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 49 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 8 to 32768, and of each from 32
  to 2048 in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; 31 past a multiple of
  2048 (2079, 20511); tails of more than half a 128- and a 256-token tile; and 32513, 32514 and 32767 tokens, 1, 2
  and 255 past a multiple of 256 (1, 2 and 63 past a multiple of 64).
- `t2058_masked` and `t32514_masked` have exactly zero `grad_out` rows (see Inputs).

The largest timed and checked case, 32768 tokens, runs first.

## Inputs

`inputs.py` draws every input; statistics are in float64 from the bfloat16 inputs, over the 112 scored draws.

- `x`, the pre-feedforward RMS norm's output: normal plus a mean direction (0.3 times a normal vector), channels
  scaled by `exp(0.25 z)` (z standard normal) to unit mean square. One token in 256 (at least one) is a spike token: 4
  random channels, the same for every spike token, hold 16 times the median channel scale with a fixed sign each. One
  token in 1024 (at least one) is a massive-activation token: the first spike channel holds +-4096 to +-16384
  (log-uniform), so its `h` passes 65504, the float16 maximum (at least 2 elements per draw). The last 64 tokens hold
  no spike, massive-activation or quiet token and no zero row.
- `w_up`: normal with standard deviation 1/sqrt(3840), gate rows scaled by `exp(0.2 z)` and up rows by `exp(0.15 z)`,
  a unit's two z correlated at 0.3. 30 large units (1/512 of the gate rows) are 16 times larger: on the tokens other
  than the massive-activation ones each reaches |gate| 24, and at least 695 of their gates pass +13.1 and as
  many -13.1 (where the tanh's argument passes 90) in every draw (largest |gate| 60.2 to 140.9 per draw). 256
  near-dead units, drawn after the other inputs but the zero rows, are 0.3 times an ordinary row minus a multiple of
  the mean direction of `x` (both without the spike channels): their gates center near -3.5 (median -3.52 to -3.47 per
  draw, 88.2 to 92.0% between -5 and -3, all below -0.5), where GELU's derivative is small but not zero (-0.012
  at -3, -0.0024 at -3.5, -3.4e-4 at -4).
- `w_down`: normal with standard deviation 1/sqrt(15360), rows scaled by `exp(0.15 z)`, the large units' rows 4 times
  smaller. The ordinary units carry 95.2 to 97.8% of `grad_x`'s sum of squares per draw and at least 51.3% of every
  nonzero row's.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling; below
  float16's normal range) or, on a fair coin per draw, 2^-8 (a token-sum loss; 63 of the 112 scored draws, 22 of the
  38 from 16384 tokens up). A quiet token's row (one token in 8) is 2^-20 times that, and a massive-activation token's
  row is scaled by 3840 / m^2 for its massive value m. In the `_masked` cases the rows of floor(n_tokens / 32)
  ordinary tokens (tokens left out of the loss) are exactly zero, drawn last; other cases have no zero row.

The row spreads follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the pinned revision; the
special units and tokens and the activations are synthetic. No weight values are in the task.

## Comparison

The baseline's SQNR against the bf16-rounded reference is 46.91 to 47.03 dB for `grad_x`, 47.74 to 47.84 for
`grad_w_up` and 47.73 to 48.42 for `grad_w_down` over the 112 scored and 760 fresh draws. Nine implementations that
round at fewer or other points ran on every draw: a fused GELU backward forming `h`, `grad_up` and `grad_gate` in
float32 from the bfloat16 products, each rounded once (five variants), float32 products, float32 throughout, the
module's rounding with float32-accumulated GEMMs, and the module with contiguous weights. An element needs `k` =
(|err| - 2^-8 |y|) / max(|baseline err|, the RMS of the baseline's error over its row). None of them fails a draw or
passes the bias test's threshold, 5/sqrt(n) for n elements (0.81 of it at most).

- `grad_x`: `k = 7`, `max_violation_fraction = 1.25e-5` (6 elements at 128 tokens, 1572, two fifths of a token row,
  at 32768). The largest need is 5.63; outside the admitted elements none exceeds `k / 2 = 3.5`, so each would pass
  with its error beyond one output rounding doubled. `k = 7` is the smallest integer `k` at which a fraction of at
  most 2e-5 gives this margin (`k = 6` needs 2.87e-5).
- `grad_w_up`, `grad_w_down`: `k = 8` with 1e-5 and 1.3e-5 (1179 and 766 elements in every case, under a third and
  a fifth of a 3840-element row). Each element sums every token, and correct implementations differ most where few
  tokens are summed: on 128- and 136-token draws the fused backward has up to 29 elements of `grad_w_up` and 4 of
  `grad_w_down` over `k`. Outside the admitted elements none needs more than `k / 2 = 4` in `grad_w_down` and 5 in
  `grad_w_up`, so each would pass with its error beyond one output rounding doubled in `grad_w_down` and scaled by
  1.6 in `grad_w_up`. Doubling there would need a fraction of 2.73e-5, most of a row; the fraction is kept under a
  third of a row.
