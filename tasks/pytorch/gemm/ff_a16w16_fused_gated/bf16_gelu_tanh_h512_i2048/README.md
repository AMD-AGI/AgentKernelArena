# Fused gated bf16 feed-forward block (EmbeddingGemma 2's gated GELU MLP), hidden 512, intermediate 2048

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `embeddinggemma_2`: `google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, whose `config.json` (`text_config`) gives `hidden_size` 512,
  `intermediate_size` 2048 and `hidden_activation` "gelu_pytorch_tanh" for its 24 bidirectional encoder layers.
- Block `EmbeddingGemma2MLP` (the text encoder's `layers.*.mlp`),
  `src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines 156-169 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. In training each encoder layer applies it to the output of
  `pre_feedforward_layernorm` (lines 431-433 of `EmbeddingGemma2EncoderLayer.forward` at 410-439);
  `post_feedforward_layernorm` and the residual add are outside the block.
- In the Census v2 training inventory (MI355X, encoders at batch 32 x 512 tokens) the block holds 11.6% of
  EmbeddingGemma 2's training floor (`layers.0.mlp` for the 20 sliding-window layers, 9.7%, and `layers.5.mlp` for the
  4 global layers, 1.9%: the same module at the same sizes), 66.4% of it in the backward.

## Interface

```text
gate = x @ w_up[:2048]^T,  up = x @ w_up[2048:]^T      x [n_tokens, 512], w_up [4096, 512]
out  = (gelu_tanh(gate) * up) @ w_down                  w_down [2048, 512], out [n_tokens, 512]
gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
```

All tensors are bfloat16. The activation is Transformers' `gelu_pytorch_tanh` (`F.gelu(..., approximate="tanh")`),
the tanh approximation of GELU, not the erf form. `EmbeddingGemma2MLP` holds `gate_proj` and `up_proj` as two
bias-free weights; `w_up` stacks `gate_proj.weight` (rows `w_up[:2048]`) over `up_proj.weight` (rows `w_up[2048:]`),
and `w_down` is the transpose of `down_proj.weight`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `EmbeddingGemma2MLP.forward` (lines 167-169) in float64 from the bfloat16 inputs, with the
tanh form of GELU written out and no intermediate rounding, 8192 tokens at a time. Checked against Transformers' own
`EmbeddingGemma2MLP`, built from the EmbeddingGemma 2 text config and run in float64 on the same inputs: equal to within
4.4e-15 of the largest output on every scored draw.

## Baseline

`baseline/kernel.py` is `EmbeddingGemma2MLP.forward` of the pinned Transformers file as a function of the input and the
three weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_proj.weight` and
`up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`, and bitwise
repeatable. It runs what a training step runs for this block: the gate, up and down projections as bfloat16 GEMMs
with float32 accumulation, and GELU and the product as elementwise kernels, each rounding its result to bfloat16.
`run()` copies the result into the preallocated output. **The score is the speedup over this eager module.** No
production kernel computes this block at training sizes: AITER's fused `ff_a16w16_fused_gated` Triton kernel is a
decode kernel (its wrapper warns above 64 rows).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`EmbeddingGemma2MLP`) |
| ---: | ---: |
| 128 | 0.0252 ms |
| 512 | 0.0351 ms |
| 2048 | 0.0498 ms |
| 8192 | 0.111 ms |
| 16384 | 0.193 ms |
| 32768 | 0.344 ms |

## Workloads

`n_tokens` is a training micro-batch of the EmbeddingGemma 2 encoder on one device, batch x sequence length flattened
(batch 1-64, sequence 128-8192), from 128 to 32768 tokens (64 x 512 or 4 x 8192); the MLP treats every token alone.
The 49 cases:

- Six performance cases, 128, 512, 2048, 8192, 16384 (the inventory point, batch 32 x 512) and 32768 tokens, which
  are also checked.
- 43 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket from 128 up; an odd multiple of each power of two from 16 to 32768; one past
  128 and 8192; one short of 144, 160, 192 and 256; 31 past a multiple of 2048 (2079 and 30751); tails of more than
  half a 128- and a 256-token tile in every factor-of-4 span of the timed sizes; and, just below the axis maximum,
  32513, 32514, 32515 and 32767 tokens (1, 2, 3 and 255 past a multiple of 256: partial last tiles of 64, 128 and 256
  rows that hold 1, 2, 3 rows or one row short of a whole tile), 32722 and 32741.

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x`, standing for the pre-feedforward RMS norm's output: normal, plus a mean direction shared by all tokens (0.3
  times a normal vector), each channel scaled by `exp(0.6 z)` (z standard normal), except 4 random outlier channels at
  16 times the median scale; scales normalized to unit mean square. Values reach 21.25 to 45.25 per draw.
- `w_up`: normal with standard deviation 1/sqrt(512), each gate row scaled by `exp(0.14 z)` and each up row by
  `exp(0.08 z)`, the gate and up rows of one unit sharing their z with correlation 0.2, so `gate` and `up` have about
  unit variance. Two groups of units differ:
  - 8 large units (1/256 of the gate rows, 40 times larger): their gates pass |gate| = 90 in every scored draw
    (largest |gate| 130.7 to 292.2 per draw), and every draw holds 816 or more gates past |gate| = 10.1, where the
    tanh's argument passes 44 and `exp` of twice it overflows float32: GELU is exercised deep in both saturated tails.
  - 32 near-dead units, drawn last: 0.3 times an ordinary gate row minus a multiple of the mean direction of `x`
    (both without the outlier channels), so their gates sit near -3.5 on every token (median -3.66 to -3.33 per
    draw, 29 to 72% of them between -5 and -3), in GELU's negative near tail, where it is small but not zero.
  The other units' gates stay within |gate| 11.15.
- `w_down`: normal with standard deviation 1/sqrt(2048), each row scaled by `exp(0.07 z)`; the large units' rows are
  0.15 times the others, so those units carry 6.5 to 23.9% of the output's variance per draw instead of most of it.
  The output's RMS is 0.78 to 0.95.

The row spreads and the gate/up correlation follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the
pinned revision, read by byte range from the safetensors for layers 0, 5, 11, 17 and 23: the standard deviation of the
log row RMS is 0.09 to 0.19 for `gate_proj`, 0.06 to 0.11 for `up_proj` and 0.05 to 0.10 for the columns of
`down_proj` (the sampling noise of 256 rows removed), and a unit's gate and up row RMS correlate at -0.55 to 0.78. The
trained gate rows' largest RMS is 1.2 to 2.9 times their median, so the 40-times units are synthetic, as are the
near-dead units and the activations; the weights' overall scale is normalized to unit-variance projections. No weight
values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 7` and `max_violation_fraction = 1.6e-5` (1 element at 128 tokens, 268, about
half of one 512-element token row, at 32768). The baseline rounds `gate`, `up`, `gelu_tanh(gate)`, their product and
`out` to bfloat16; its SQNR against the bf16-rounded reference is 47.35 to 48.31 dB over the scored and 1104 fresh
draws (128 to 32768 tokens). A correct kernel may round at fewer or other points, and its errors then fall on other
elements than the baseline's. The bound follows one rule: `k` is the smallest integer at which a fraction of at most
2e-5 keeps every measured correct implementation within the bound on every draw with its errors doubled, that is, at
most half of the admitted elements exceed `k` and no other element needs more than `k / 2`. Measured on every scored
and fresh draw: GELU and the product in float32 from bfloat16 `gate` and `up` with one rounding of their product (a
fused epilogue, also with GELU written as `g sigmoid(2 z)` and with the down projection summed as float32 partials),
`gate` and `up` kept in float32, every step in float32, the module's rounding with the down projection in float32 in
one pass or in four partials, one stacked gate/up product, and the module with contiguous weights. The fused epilogue
needs the most, `k` = 4.315 (at 32767 tokens) to have no violation, the others at most 2.97; outside the elements the
fraction admits none of them needs more than `k / 2 = 3.5`, and none needs more than 7. At `k = 6` the fused epilogue
puts two elements above 3 in 5 of the fresh draws at 128 to 191 tokens, where a fraction of 2e-5 admits one.
