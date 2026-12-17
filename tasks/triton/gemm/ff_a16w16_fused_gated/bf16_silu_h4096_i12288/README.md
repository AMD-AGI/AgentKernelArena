# Fused gated bf16 feed-forward block (Qwen3-VL-8B's SwiGLU MLP), hidden 4096, intermediate 12288

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_vl_8b`: `Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, whose `config.json` (`text_config`) gives `hidden_size` 4096,
  `intermediate_size` 12288 and `hidden_act` "silu".
- Block `Qwen3VLTextMLP` (the language model's `model.layers.*.mlp`),
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` lines 538-551 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. In training the decoder layer applies it to the post-attention RMS
  norm's output; the residual add is outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3VLTextMLP` holds 48.3% of Qwen3-VL-8B's
  training floor, 67% of it in the backward.

## Interface

```text
gate = x @ w_up[:12288]^T,  up = x @ w_up[12288:]^T    x [n_tokens, 4096], w_up [24576, 4096]
out  = (silu(gate) * up) @ w_down                       w_down [12288, 4096], out [n_tokens, 4096]
```

All tensors are bfloat16. `Qwen3VLTextMLP` holds `gate_proj` and `up_proj` as two weights; `w_up` stacks
`gate_proj.weight` (rows `w_up[:12288]`) over `up_proj.weight` (rows `w_up[12288:]`), and `w_down` is the transpose
of `down_proj.weight`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Qwen3VLTextMLP.forward` (lines 549-551) in float64 from the bfloat16 inputs, with no
intermediate rounding, 8192 tokens at a time. Checked once against the pinned Transformers `Qwen3VLTextMLP` built
from the Qwen3-VL-8B text config in float64 with this task's weights: equal to within 2e-15 of the largest output
on every scored draw.

## Baseline

`baseline/` is AITER's `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes in `task.yaml`). One kernel computes, per program,
a 64 x 128 tile of `gate` and of `up` over the whole hidden axis with float32 accumulation, applies SiLU and the
product in float32, rounds the tile to bfloat16 and multiplies it by the matching 128 rows of `w_down`, adding the
partial result into `out` with bfloat16 atomic adds: every output element is the sum of 96 such partial products in
an order that changes from run to run. At these sizes AITER's tuned gfx950 table always gives its default row
(64 x 256 x 256 tiles, one stage); `run()` zero-fills `out` before the launch, inside the timed call. AITER's
launcher warns that the fused kernel is slower than the unfused equivalent above 64 rows; every case here has 128 or
more, as training batches do.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is `Qwen3VLTextMLP.forward` of the
pinned Transformers file as a function of the input and the three weights (bitwise equal to the bfloat16 module given
`gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of
`w_down`); it is timed beside the baseline for the reported second speedup.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (AITER) | `pytorch_baseline` (`Qwen3VLTextMLP`) |
| ---: | ---: | ---: |
| 128 | 0.154 ms | 0.112 ms |
| 512 | 0.513 ms | 0.208 ms |
| 2048 | 1.82 ms | 0.531 ms |
| 4093 | 3.54 ms | 0.920 ms |
| 8192 | 6.85 ms | 1.92 ms |
| 16384 | 13.3 ms | 3.81 ms |
| 32768 | 26.4 ms | 7.63 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3-VL-8B's language model on one device, batch x sequence length
flattened (batch 1-64, sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every
token alone. The 34 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 27 correctness-only cases: every residue modulo 16 below 8200 tokens; every residue modulo 4 in each power-of-two
  bucket from 1024 tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 512;
  sizes one past 128 and 4096, one short of a multiple of 16, 31 past a multiple of 2048 (2079 and 20511), tails of
  more than half a 128- and a 256-token tile, tails of 107 and 102 tokens past a multiple of 256 (1131 and 24678),
  and 32741 (37 past a multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws, in this order (statistics in float64 from the bfloat16 inputs, over the scored draws):

- `x`, standing for the post-attention RMS norm's output: normal, each of the 4096 channels scaled by `exp(0.5 z)`
  (z standard normal), except 4 random outlier channels set to 16 times the median scale; scales normalized to a
  unit mean square; rounded to bfloat16.
- `w_up`: normal with standard deviation 1/sqrt(4096), each gate row scaled by `exp(0.12 z)` and each up row by
  `exp(0.08 z)`, the gate and up rows of one unit sharing their z with correlation 0.6, so `gate` and `up` have about
  unit variance. A random 1/512 of the gate rows (24 of 12288) are 32 times larger: their pre-activations pass +88.7
  and -88.7, where `exp` of their magnitude overflows float32, in every scored draw (largest |gate| 115.95 to 210.43
  per draw), so SiLU is exercised through its range and deep in both saturated tails. The other units' gates stay
  within |gate| 8.32.
- `w_down`: normal with standard deviation 1/sqrt(12288), each row scaled by `exp(0.1 z)`; the 24 large units' rows
  are 4 times smaller, so those units carry 11.8 to 18.0% of the output's energy per draw instead of most of it.

The row spreads and the gate/up correlation follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the
pinned revision, from rows of layers 0, 9, 18, 27 and 35 read from the safetensors by byte range: log spreads
((ln P90 - ln P10) / 2.563 of the rows' RMS) of 0.07 to 0.17 for `gate_proj`, 0.04 to 0.10 for `up_proj` and 0.03 to
0.23 for the columns of `down_proj` (sampling noise removed), and a correlation of 0.36 to 0.72 between the log RMS of
a unit's gate and up rows. The trained gate rows' largest RMS is at most 2.4 times their median, so the 32-times
units are synthetic, as are the activations; the weights' overall scale is normalized to unit-variance projections.
No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 1.8e-5` (9 elements at 128 tokens, 2415,
under three fifths of one 4096-element token row, at 32768). The baseline accumulates 96 partial products per element
in bfloat16 atomic adds in a run-dependent order, so its error is large (SQNR against the bf16-rounded reference 38.21
to 38.56 dB over four runs of each scored draw) and differs from run to run, and a correct kernel is compared against
one sample of it: another run of the baseline itself exceeds `k = 8` on up to 7.8e-6 of the elements of a draw (peak
2.13 times the bound) over the scored and fresh draws, and needs `k` up to 18.5 to have no violation. The fraction is
2.3 times that need.
