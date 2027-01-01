# Fused gated bf16 feed-forward block (Gemma 3n E4B's GELU MLP, dense layers), hidden 2048, intermediate 16384

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `gemma_3n_e4b`: `google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, whose `config.json` (`text_config`) gives `hidden_size` 2048,
  `intermediate_size` 16384 in all 35 decoder layers, `hidden_activation` "gelu_pytorch_tanh" and
  `activation_sparsity_pattern` 0.95 in layers 0-9 and 0.0 in layers 10-34.
- Block `Gemma3nTextMLP` (`model.layers.*.mlp`), `src/transformers/models/gemma3n/modeling_gemma3n.py` lines 950-985
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`, in the dense layers 10-34, whose
  `activation_sparsity` is 0. In training the decoder layer applies it to `pre_feedforward_layernorm`'s output; the
  post-feedforward norm, the residual add, AltUp and LAuReL are outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the MLP of layers 10-34 holds 20.9% of Gemma 3n
  E4B's training floor, 66.4% of it in the backward.

## Interface

```text
gate = x @ w_up[:16384]^T,  up = x @ w_up[16384:]^T    x [n_tokens, 2048], w_up [32768, 2048]
out  = (gelu_tanh(gate) * up) @ w_down                  w_down [16384, 2048], out [n_tokens, 2048]
gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
```

All tensors are bfloat16. `gelu_tanh` is Transformers' `gelu_pytorch_tanh` (`F.gelu(..., approximate="tanh")`), the
tanh approximation of GELU, not the erf form; the task's function is the tanh form. `Gemma3nTextMLP` holds `gate_proj`
and `up_proj` as two weights; `w_up` stacks `gate_proj.weight` (rows `w_up[:16384]`) over `up_proj.weight` (rows
`w_up[16384:]`), and `w_down` is the transpose of `down_proj.weight`. There are no biases and no mutable state;
`n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Gemma3nTextMLP.forward` (lines 962-969, without the Gaussian top-k branch of lines 964-965,
which layers 10-34 skip) in float64 from the bfloat16 inputs, with the tanh form of GELU written out and no
intermediate rounding, 8192 tokens at a time. Checked against the pinned `Gemma3nTextMLP` (built from the Gemma 3n E4B
text config for layer 10) run in float64 on the same inputs: equal to within 1e-15 of the largest output on every
scored draw.

## Baseline

`baseline/kernel.py` is `Gemma3nTextMLP.forward` of the pinned Transformers file for a layer whose
`activation_sparsity` is 0, as a function of the input and the three weights (source and changes in `task.yaml`). It
is bitwise equal to the bfloat16 module given `gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and
`down_proj.weight` as the transposed view of `w_down`, and bitwise repeatable. It runs what a training step runs for
this block: the gate, up and down projections as bfloat16 GEMMs with float32 accumulation, and GELU and the product as
elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into the preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused pair of GEMMs is faster, and
every case here has 128 tokens or more. The module is the baseline, and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`Gemma3nTextMLP`) |
| ---: | ---: |
| 128 | 0.0809 ms |
| 512 | 0.155 ms |
| 2048 | 0.415 ms |
| 4093 | 0.769 ms |
| 8192 | 1.43 ms |
| 16384 | 2.97 ms |
| 32768 | 5.93 ms |
| 65536 | 11.8 ms |

## Workloads

`n_tokens` is a training micro-batch of Gemma 3n E4B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 65536 tokens (for example 8 x 8192); the MLP treats every token alone. The 53 cases:

- Eight performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384, 32768 and 65536
  tokens, which are also checked.
- 45 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 512 above 4096 tokens; sizes
  one short of a multiple of 144, 160, 192 and 256; one-token tails past 128, 4096 and 8192; 2079 (31 past 2048);
  tails of more than half a 128- and a 256-token tile in every factor-of-4 span of the performance sizes; and, next to
  the axis maximum, last tiles of 1, 2, 63, 127 and 255 tokens past a multiple of 256 (63489 and 63490, 1 and 2 past a
  multiple of 2048, then 65343, 65407 and 65535).
- Three of them, 1030, 12279 and 49216 tokens (suffix `_plain`), hold no massive-activation token (see Inputs).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

`inputs.py` draws, in this order (statistics in float64 from the bfloat16 inputs, over the scored draws; "ordinary
tokens" are all but the massive-activation tokens):

- `x`, standing for `pre_feedforward_layernorm`'s output: normal plus a mean direction shared by every token (0.3
  times a normal vector), each of the 2048 channels scaled by `exp(0.8 z)` (z standard normal), except 4 random
  outlier channels at 32 times the median scale; scales normalized to a unit mean square.
- `w_up` and `w_down`: normal with standard deviation 0.02, the config's `initializer_range` (the checkpoint's license
  does not allow reading its statistics), so `gate` and `up` have a standard deviation of about 0.95. A random 1/512
  of the gate rows (32 of 16384) are 40 times larger: in the ordinary tokens their gates pass |gate| = 90 in every
  scored draw (largest |gate| 137.74 to 268.60 per draw), so GELU is exercised deep in both saturated tails, and past
  10.1, where a tanh written as `(exp(2z) - 1) / (exp(2z) + 1)` overflows float32. Their rows of `w_down` are 0.15
  times the others. The other units' gates stay within |gate| 9.8.
- 256 other gate rows, drawn last, are near-dead units: 0.3 times an ordinary row minus a multiple of the mean
  direction of `x` (outlier channels excluded), so their gates sit in GELU's near negative tail for every token
  (median -3.70 to -3.38 per draw), where its value is small but not zero.
- One token in 1024 (at least one per case, at random positions) is a massive-activation token: the first outlier
  channel holds +-3072 to +-12288 (log-uniform, random sign), as language models carry on a few tokens (a token whose
  residual is one channel normalizes to sqrt(2048) times that channel's norm weight). Their gates reach the thousands
  and their gated intermediate `h` passes 65504, the float16 maximum, in every draw that has them (up to 1.3e7). The
  `_plain` cases draw the same random numbers but write no such token.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 1.2e-5` (3 elements at 128 tokens, 1610,
under one 2048-element token row, at 65536). The baseline rounds `gate`, `up`, `gelu_tanh(gate)`, their product and
`out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.61 to 47.92 dB over the
ordinary tokens of the scored draws (47.69 to 49.45 over whole outputs). A correct kernel may round at fewer or other
points. Nine such implementations ran on both scored draws of every case and on 1340 named fresh draws, the three that
need the most also on 7000 more of seven sizes from 128 to 291 tokens, where one element weighs most: the module with
other GEMM kernels (a contiguous `down_proj.weight`, or gate and up as one stacked product), GELU and the product in
float32 from the bfloat16 `gate` and `up` with their product rounded once (a fused epilogue, with `tanh` also written
as a sigmoid, and with the down projection summed as four float32 partials), `gate` and `up` kept in float32, every
step in float32, and the module's rounding with the down projection accumulated in float32 in one pass or in four. The
fused epilogue needs the most: `k` = 4.26 to have no violation. None of them needs more than `k` on any draw, and on
every draw the elements that need more than `k / 2 = 3` are no more than the fraction admits (three at 128 tokens,
which set the fraction), so the elementwise check would still pass every one of them with its errors doubled; their
`bias_z_score` stays below 0.72 of its threshold. `k = 6` is the smallest integer `k` at which a fraction of at most
2e-5 gives this margin (`k = 5` would need more than 3.4e-5). At 65536 tokens the fraction admits fewer elements than
one token row scaled by 0.8 puts over the bound.
