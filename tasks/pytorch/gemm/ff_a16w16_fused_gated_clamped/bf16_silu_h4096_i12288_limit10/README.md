# Forward of the GLM-5.3-Flash dense-layer clamped SwiGLU MLP (bf16, hidden 4096, intermediate 12288, limit 10)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `glm_5_3_flash`: `zai-org/GLM-5.3-Flash` at revision
  `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, whose `config.json` (`text_config`) gives `hidden_size` 4096,
  `intermediate_size` 12288, `hidden_act` "silu", `swiglu_limit` 10.0 and dense MLPs in layers 0-2
  (`first_k_dense_replace` 3) of its 45 decoder layers.
- Block `Glm5NextTextMLP` (`model.layers.{0,1,2}.mlp`), `src/transformers/models/glm5_next/modeling_glm5_next.py`
  lines 86-104 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the three dense layers' `Glm5NextTextMLP` hold
  0.18% of GLM-5.3-Flash's training floor, 67% of it in the backward.

## Interface

```text
gate = x @ w_up[:12288]^T,  up = x @ w_up[12288:]^T    x [n_tokens, 4096], w_up [24576, 4096]
h    = silu(min(gate, 10)) * clamp(up, -10, 10)          the gate clamped from above only, up on both sides
out  = h @ w_down                                        w_down [12288, 4096], out [n_tokens, 4096]
```

All tensors are bfloat16 and the projections have no biases. `w_up` stacks `gate_proj.weight` over `up_proj.weight`
and `w_down` is the transpose of `down_proj.weight`. The limit 10 is the config's `swiglu_limit`, a constant of the
scenario. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Glm5NextTextMLP.forward` (lines 98-104) in float64 from the bfloat16 inputs, with no
intermediate rounding, 8192 tokens at a time. Checked once against the pinned Transformers `Glm5NextTextMLP` built from
the GLM-5.3-Flash config in float64 with this task's weights: equal to within 9e-16 of the largest output on both
draws of 128, 4093 and 32768 tokens.

## Baseline

`baseline/kernel.py` is `Glm5NextTextMLP.forward` of the pinned Transformers file as a function of the input and the
three weights (`nn.Linear` calls as `F.linear`, `ACT2FN["silu"]` as `F.silu`, `swiglu_limit` as the constant 10.0),
in eager PyTorch. No production kernel computes this block: AITER's fused gated feed-forward kernel
(`ff_a16w16_fused_gated`) applies its activation to the gate accumulator only and multiplies it by the unclamped up
accumulator, so it cannot clamp `up` to [-10, 10], and AITER's `clamp_silu_and_mul` is only the activation between
separate GEMMs. So the port is the baseline and **the score is the speedup over it**. It runs three bfloat16 GEMMs
with float32 accumulation, clamps the bfloat16 `gate` and `up` (10 is exact there), and rounds SiLU (evaluated in
float32) and the product to bfloat16. It is bitwise equal to the bfloat16 module given the two halves of `w_up` and
the transposed view of `w_down` as its weights, and bitwise reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.123 ms |
| 512 | 0.231 ms |
| 2048 | 0.582 ms |
| 4093 | 1.00 ms |
| 8192 | 2.08 ms |
| 16384 | 4.14 ms |
| 32768 | 8.28 ms |

## Workloads

`n_tokens` is a training micro-batch of GLM-5.3-Flash on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. Seven of the 39
cases are performance cases, which are also checked: 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093),
8192, 16384 and 32768 tokens. The other 32 are correctness-only. Together the cases hold:

- every residue modulo 16, every residue modulo 4 in each power-of-two bucket from 1024 tokens up, and an odd size in
  every bucket;
- an odd multiple of each power of two from 16 to 512 above 4096 tokens (4112 to 4608);
- 143, 159, 191 and 255, one short of multiples of 144, 160, 192 and 256; 129, 257, 1025 and 8193, one past 128, 256,
  1024 and 8192; 2059 and 16387, 11 and 3 past multiples of 2048; 553 and 2148, 41 and 100 past 256-token blocks;
- in each factor-of-4 span of the performance sizes a tail of more than half a 128- and a 256-token tile; and 32742,
  26 below the axis maximum.

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; figures are over both scored draws of every case.

- `x` stands for the post-attention RMS norm's output: normal, plus a mean direction shared by all tokens (0.3 times a
  normal vector), each channel scaled by `exp(0.5 z)` (z standard normal) except 4 random outlier channels at 16 times
  the median scale, the scales normalized to a unit mean square, then rounded to bfloat16.
- `w_up` is normal with standard deviation 1/sqrt(4096), each gate row scaled by `exp(0.3 z)` and each up row by
  `exp(0.25 z)`, a unit's two z correlated at -0.6, so `gate` and `up` have about unit variance. Two groups of units
  reach the clamps:
  - 96 units with gate and up rows 16 times larger: their gates pass 10 in 24.5 to 29.7% of their elements and their
    |up| passes 10 in 51.8 to 57.1%, so the clamps act on 0.339 to 0.368% of all gate and up elements in every draw;
  - 24 units with gate rows 32 times larger: the largest |gate| of a draw lies between 138.75 and 414.70, past 88.7
    in every draw, so SiLU is exercised deep in both saturated tails, and above 10 the clamp leaves SiLU(10).
- `w_down` is normal with standard deviation 1/sqrt(12288), each row scaled by `exp(0.09 z)`; the rows of the two
  groups above are 0.12 and 0.25 times as large, so that those 120 units carry 31.8 to 36.8% of the output's energy
  (in float64, per draw).
- The row spreads and the gate/up correlation lie within the per-layer statistics of the trained checkpoint (MIT) at
  the pinned revision, from 512 gate and up rows and 256 `down_proj` rows of each dense layer read by HTTP range and
  dequantized with their FP8 block scales: standard deviations of ln(row RMS) 0.12 to 0.40 (gate) and 0.11 to 0.35
  (up), their correlation -0.29 to -0.87, and 0.07 to 0.10 for ln(column RMS) of `down_proj` after removing the
  sampling noise. The weights' overall scale is normalized to unit-variance projections; the two groups of units are
  synthetic, there so that the clamps and SiLU's tails act.

## Comparison

`out` uses `baseline_relative` with `k = 3` and `max_violation_fraction = 1.25e-5`: 6 elements at 128 tokens and 1677,
0.41 of one 4096-element token row, at 32768. The baseline rounds the gate and up products, SiLU, the product and the
output to bfloat16 (SQNR against the bf16-rounded reference 48.47 to 48.65 dB over the scored draws). A correct
implementation that rounds at other points than the module errs by as much at other elements, so `k = 2` with no
violation rejects it. The fraction is about twice the largest need of such implementations at `k = 3`, 4 elements of
a 159-token case, over the scored draws and 2792 named fresh draws.
