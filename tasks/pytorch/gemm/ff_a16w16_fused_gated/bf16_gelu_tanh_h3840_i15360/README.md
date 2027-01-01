# Forward of the Gemma 4 12B gated GELU MLP (bf16, hidden 3840, intermediate 15360)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `gemma_4_12b`: `google/gemma-4-12B` at revision
  `1a2c7729392586f5ecddae8807ee2ef741eabb9a`, whose `config.json` (`text_config`) gives `hidden_size` 3840,
  `intermediate_size` 15360 and `hidden_activation` "gelu_pytorch_tanh"; `use_double_wide_mlp` is false, so the MLPs
  of all 48 decoder layers have these sizes.
- Block `Gemma4UnifiedTextMLP` (the language model's `model.layers.*.mlp`),
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 443-459 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. In training each decoder layer applies it to the output of
  `pre_feedforward_layernorm`; the post-feedforward norm and the residual add are outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Gemma4UnifiedTextMLP` holds 37.0% of Gemma 4
  12B's training floor (30.8% in the 40 sliding-window layers, 6.2% in the 8 full-attention layers), 66.6% of it in
  the backward.

## Interface

```text
gate = x @ w_up[:15360]^T,  up = x @ w_up[15360:]^T    x [n_tokens, 3840], w_up [30720, 3840]
out  = (gelu_tanh(gate) * up) @ w_down                  w_down [15360, 3840], out [n_tokens, 3840]
gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
```

All tensors are bfloat16. The activation is part of the contract: Transformers' `gelu_pytorch_tanh`, the tanh
approximation of GELU, not the exact erf form. `Gemma4UnifiedTextMLP` holds `gate_proj` and `up_proj` as two
weights; `w_up` stacks `gate_proj.weight` (rows `w_up[:15360]`) over `up_proj.weight` (rows `w_up[15360:]`), and
`w_down` is the transpose of `down_proj.weight`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Gemma4UnifiedTextMLP.forward` (lines 457-459), with GELU's tanh form written out, in
float64 from the bfloat16 inputs, with no intermediate rounding, 8192 tokens at a time. Checked against the pinned
Transformers `Gemma4UnifiedTextMLP` built from the Gemma 4 12B text config and run in float64 with this task's
weights: equal to within 1.5e-15 of the largest output on every scored draw.

## Baseline

`baseline/kernel.py` is `Gemma4UnifiedTextMLP.forward` of the pinned Transformers file as a function of the input and
the three weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_proj.weight`
and `up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`, and bitwise
repeatable. It runs what a training step runs: the three projections as bfloat16 GEMMs with float32 accumulation, and
GELU (`F.gelu(..., approximate="tanh")`) and the product as elementwise kernels, each rounding to bfloat16. No
production kernel for this block is vendored, so this port is the baseline and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.119 | 0.230 | 0.615 | 1.16 | 2.33 | 4.68 | 9.32 |

## Workloads

`n_tokens` is a training micro-batch of Gemma 4 12B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 52 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 45 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 512; one short of a
  multiple of 144, 160, 192 and 256 (143, 159, 191, 255); one past 4096 and 5 past 8192; 31 past a multiple of 2048
  (2079 and 20511); tails of more than half a 128- and a 256-token tile (460, 1225, 4093, 12279); and, near the axis
  maximum, 32513, 32515 and 32767 tokens, 1, 3 and 255 past a multiple of 256 (1, 3 and 63 past a multiple of 64),
  and 32741.
- Two of them, `t1032_cold` and `t32515_cold`, have no massive-activation tokens (see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first. The `[n_tokens, 30720]` stacked
gate/up product stays below 2^31 elements throughout the domain.

## Inputs

`inputs.py` draws, in this order (statistics in float64 from the bfloat16 inputs, over the 104 scored draws; "ordinary
tokens" are all but the massive-activation ones):

- `x`, the pre-feedforward RMS norm's output: normal plus a mean direction shared by all tokens (0.3 times a normal
  vector), each of the 3840 channels scaled by `exp(0.8 z)` (z standard normal), except 4 random outlier channels at
  32 times the median scale, the scales normalized to unit mean square. The RMS of the ordinary tokens' mean is
  24.7 to 36.3% per draw of their RMS; their values reach 43.75 to 82 per draw.
- `w_up`: normal with standard deviation 1/sqrt(3840), each gate row scaled by `exp(0.2 z)` and each up row by
  `exp(0.15 z)`, the gate and up rows of one unit sharing their z with correlation 0.3, so `gate` and `up` have about
  unit variance. Two groups of gate rows differ:
  - 30 large units (1/512 of the gate rows, 32 times larger): on the ordinary tokens alone their gates pass +90
    and -90 in every scored draw (at least 15 and 13 elements; largest |gate| 118.5 to 285.5 per draw), so GELU is
    exercised deep in both saturated tails, past |gate| = 10.1, where `exp(2 z)` of the tanh's argument z overflows
    float32.
  - 256 near-dead units, drawn last: 0.3 times an ordinary row minus a multiple of the mean direction of `x` (both
    without the outlier channels), so their gates center near -3.5 (median -3.63 to -3.40 per draw, 51.0 to 82.8% of
    them between -5 and -3), in GELU's near negative tail (-0.0036 at -3, -6.2e-4 at -3.5, -7.0e-5 at -4).
- `w_down`: normal with standard deviation 1/sqrt(15360), each row scaled by `exp(0.15 z)`; the large units' rows
  are 4 times smaller, so those units carry 8.5 to 18.0% of the ordinary tokens' output sum of squares. The ordinary
  tokens' output RMS is 0.81 to 0.92 per draw.
- Massive-activation tokens, in every case but the two `_cold` ones: one token in 1024 (at least one) has +-4096
  to +-16384 (log-uniform, random sign) in the first outlier channel. Per draw their largest |gate| is 4696 to 28753,
  |up| 313 to 1542 and gated intermediate |h| 2.2e5 to 2.0e7, so every such draw has elements of `h` past 65504, the
  float16 maximum (at least 4), and 68 of the 100 have outputs past it; their rows hold more than 99.99% of the
  output's sum of squares. The `_cold` cases draw the same random numbers and leave them unused.

The row spreads and the gate/up correlation follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the
pinned revision (rows of layers 0, 5, 17, 29, 41 and 47 read from the safetensors by byte range: standard deviations
of the rows' log RMS of 0.13 to 0.22 for `gate_proj`, 0.07 to 0.26 for `up_proj` and 0.06 to 0.19 for the columns of
`down_proj`, gate/up row RMS correlations of 0.09 to 0.54); the large and near-dead units and the activations are
synthetic. No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 6e-6` (2 elements at 128 tokens, 754, a
fifth of one 3840-element token row, at 32768). The baseline rounds `gate`, `up`, `gelu_tanh(gate)`, their product and
`out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 44.57 to 50.61 dB over the
104 scored and 2284 fresh draws. A correct kernel may round at fewer or other points. Nine such implementations ran on
every draw: a fused epilogue that forms `gelu_tanh(gate) * up` in float32 from the bfloat16 `gate` and `up` and rounds
it once (with GELU in its tanh or its equal sigmoid form, and with the down projection summed as four float32
partials), `gate` and `up` kept in float32, every step in float32, the module's rounding with the down projection
accumulated in float32 in one pass or in four, one stacked gate/up GEMM, and the module itself with contiguous weights
(other GEMM kernels). An element needs `k` = (|err| - 2^-8 |y|) / max(|baseline err|, the RMS of the baseline's error
over its row). The fused epilogue needs the most, `k` = 3.93, and no implementation has an element over the bound.
Outside the elements the fraction admits, none of them needs more than `k / 2 = 3`, so the elementwise check would
still pass every one of them with its error beyond one output rounding doubled. `k = 6` is the smallest integer `k` at
which a fraction of at most 2e-5 gives this margin (`k = 5` needs 4.68e-5). On every draw each of them stays below the
bias test's threshold, 5/sqrt(n) for n elements (0.80 of it at most).
