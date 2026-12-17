# Fused gated bf16 feed-forward block (Qwen3-32B's SwiGLU MLP), hidden 5120, intermediate 25600

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_32b`: `Qwen/Qwen3-32B` at revision
  `9216db5781bf21249d130ec9da846c4624c16137`, whose `config.json` gives `hidden_size` 5120, `intermediate_size`
  25600 and `hidden_act` "silu".
- Block `Qwen3MLP` (`model.layers.*.mlp`), `src/transformers/models/qwen3/modeling_qwen3.py` lines 70-83 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3MLP` holds 60.7% of Qwen3-32B's
  training floor, 67% of it in the backward.

## Interface

```text
gate = x @ w_up[:25600]^T       x [n_tokens, 5120], w_up [51200, 5120]: gate_proj.weight over up_proj.weight
up   = x @ w_up[25600:]^T
out  = (silu(gate) * up) @ w_down          w_down [25600, 5120], out [n_tokens, 5120]
```

All tensors are bfloat16. `Qwen3MLP` holds `gate_proj` and `up_proj` as two weights; they are the two halves of the
stacked `w_up`. `w_down` is the transpose of `down_proj.weight`. There is no mutable state; `n_tokens` is the only
varying axis.

## Reference

`reference.py` computes `Qwen3MLP.forward` (lines 81-83) in float64 from the bfloat16 inputs, with no intermediate
rounding, 8192 tokens at a time. Checked once against the pinned Transformers `Qwen3MLP` built from the Qwen3-32B
config in float64 with this task's weights: equal to within 3e-15 of the largest output on both draws of 128,
4093 and 32768 tokens.

## Baseline

`baseline/` is AITER's `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes in `task.yaml`). One kernel computes, per program,
a 64 x 128 tile of `gate` and of `up` over the whole hidden axis with float32 accumulation, applies SiLU and the
product in float32, rounds the tile to bfloat16 and multiplies it by the matching 128 rows of `w_down`, adding the
partial result into `out` with bfloat16 atomic adds: every output element is the sum of 200 such partial products
in an order that changes from run to run. At these sizes AITER's tuned gfx950 table always gives its default row
(64 x 256 x 256 tiles, one stage); `run()` zero-fills `out` before the launch, inside the timed call. AITER's wrapper
warns above 64 rows that the fused kernel is slower than the unfused pair of GEMMs (`run()` leaves that warning out),
and at every size here the eager module timed beside it is faster.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is `Qwen3MLP.forward` of the pinned
Transformers file as a function of the input and the three weights (bitwise equal to the bfloat16 module given
`gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of
`w_down`, on both draws of 128, 4093 and 32768 tokens); it is timed beside the baseline for the reported
second speedup.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (AITER) | `pytorch_baseline` (`Qwen3MLP`) |
| ---: | ---: | ---: |
| 128 | 0.418 ms | 0.212 ms |
| 512 | 1.51 ms | 0.408 ms |
| 2048 | 5.21 ms | 1.32 ms |
| 4093 | 9.97 ms | 2.58 ms |
| 8192 | 19.6 ms | 5.08 ms |
| 16384 | 38.9 ms | 9.96 ms |
| 32768 | 77.0 ms | 20.6 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3-32B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 40 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 33 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; odd multiples of 16 to 512 below 1024 and again from 4112 to 4608; sizes
  one past 128 and 4096, one short of a multiple of 16 (143) and of every power of two to 256 (255), 31 past a
  multiple of 2048 (2079 and 20511), tails of more than half a 128- and a 256-token tile, and 32741 (37 past a
  multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws, in this order:

- `x`, standing for the post-attention RMS norm's output: normal, each of the 5120 channels scaled by `exp(0.5 z)`
  (z standard normal), except 4 random outlier channels set to 16 times the median scale; scales normalized to a
  unit mean square; rounded to bfloat16.
- `w_up`: normal with standard deviation 1/sqrt(5120), each row scaled by `exp(0.15 z)`, the gate row and the up row
  of one unit sharing their z with correlation 0.7, so `gate` and `up` have about unit variance. A random 1/512 of the
  gate rows (50 of 25600) are 32 times larger: their pre-activations pass +88.7 and -88.7, where `exp` of their
  magnitude overflows float32, in every scored draw (largest |gate| 129.10 to 270.68 per draw, in float64 from the
  bfloat16 inputs), so SiLU is exercised through its range and deep in both saturated tails.
- `w_down`: normal with standard deviation 1/sqrt(25600), each row scaled by `exp(0.15 z)`; the 50 large units' rows
  are 4 times smaller, so those units carry 12.5% to 17.9% of the output's energy instead of most of it.

The row spreads and the gate/up correlation follow per-layer summary statistics of the trained checkpoint
(Apache-2.0) at the pinned revision, read by HTTP range from 768 rows of `gate_proj` and `up_proj` (the same units)
and 256 rows of `down_proj` in each of layers 0, 16, 32, 48 and 63: the log of a gate or up row's RMS has a standard
deviation of 0.07 to 0.14 (0.33 to 0.35 in layer 0), a unit's gate and up row RMS correlate at 0.68 to 0.99, and the
log of a `down_proj` column's RMS has a standard deviation of 0.08 to 0.22 (0.33 in layer 0). The task takes 0.15
and 0.7. The weights' overall scale is normalized to unit-variance projections; the 32-times units and the
activations are synthetic. No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 2.1e-5` (13 elements at 128 tokens and
3523, about two thirds of one 5120-element token row, at 32768). The baseline accumulates 200 partial products per
element in bfloat16 atomic adds in a run-dependent order, so its error is large (SQNR against the bf16-rounded
reference 35.32 to 35.49 dB over the scored draws) and differs from run to run, and a correct kernel is compared
against one sample of it: a second run of the baseline itself exceeds `k = 8` on up to 7.6e-6 of the elements of a
draw (peaks up to 2.46 times the bound) over the scored and fresh draws, and needs `k` up to 20.8 to have no
violation. The fraction is about 2.8 times that need; at `k = 7` twice the need would exceed one token row at 32768
tokens.
