# Fused gated bf16 feed-forward block (Qwen3.8-27B's SwiGLU MLP), hidden 5120, intermediate 17408

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_8_27b`: `Qwen/Qwen3.8-27B` at revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, whose `config.json` (`text_config`) gives `hidden_size` 5120,
  `intermediate_size` 17408 and `hidden_act` "silu".
- Block `Qwen3_5MLP` (`model.layers.*.mlp`, in all 64 decoder layers), `src/transformers/models/qwen3_5/modeling_qwen3_5.py`
  lines 816-829 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3_5MLP` holds 26.6% of Qwen3.8-27B's
  training floor (19.9% in the 48 Gated DeltaNet layers, 6.6% in the 16 full-attention layers), 67% of it in the
  backward.

## Interface

```text
gate = x @ w_up[:17408]^T,  up = x @ w_up[17408:]^T     x [n_tokens, 5120], w_up [34816, 5120]
out  = (silu(gate) * up) @ w_down                        w_down [17408, 5120], out [n_tokens, 5120]
```

All tensors are bfloat16. `w_up` stacks `gate_proj.weight` over `up_proj.weight` (Transformers holds them as two
modules); `w_down` is the transpose of `down_proj.weight`. The projections have no biases. There is no mutable state;
`n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Qwen3_5MLP.forward` (lines 827-829) in float64 from the bfloat16 inputs, with no
intermediate rounding, 8192 tokens at a time. Checked once against the pinned Transformers `Qwen3_5MLP` built from the
Qwen3.8-27B config in float64 with this task's weights: equal to within 2e-15 of the largest output on both draws of
128, 4093 and 32768 tokens.

## Baseline

`baseline/` is AITER's `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes in `task.yaml`). One kernel computes, per program,
a 64 x 128 tile of `gate` and of `up` over the whole hidden axis with float32 accumulation, applies SiLU and the
product in float32, rounds the tile to bfloat16 and multiplies it by the matching 128 rows of `w_down`, adding the
partial result into `out` with bfloat16 atomic adds: every output element is the sum of 136 such partial products
in an order that changes from run to run. At these sizes AITER's tuned gfx950 table always gives its default row
(64 x 256 x 256 tiles, one stage); `run()` zero-fills `out` before the launch, inside the timed call.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is `Qwen3_5MLP.forward` of the pinned
Transformers file as a function of the input and the three weights (bitwise equal to the bfloat16 module given
`gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of
`w_down`); it is timed beside the baseline for the reported second speedup.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (AITER) | `pytorch_baseline` (`Qwen3_5MLP`) |
| ---: | ---: | ---: |
| 128 | 0.368 ms | 0.170 ms |
| 512 | 1.03 ms | 0.301 ms |
| 2048 | 3.48 ms | 0.893 ms |
| 4093 | 6.48 ms | 1.81 ms |
| 8192 | 12.6 ms | 3.47 ms |
| 16384 | 24.8 ms | 6.87 ms |
| 32768 | 49.0 ms | 13.9 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3.8-27B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 34 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 27 correctness-only cases: every residue modulo 16 below 8200 tokens; every residue modulo 4 in each power-of-two
  bucket from 1024 tokens up; an odd size in every bucket; odd multiples of 16 to 512; sizes one past 128 and 4096,
  one short of a multiple of 16, 31 past a multiple of 2048 (2079 and 20511), tails of more than half a 128- and a
  256-token tile, and 32741 (37 past a multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws, in this order:

- `x`, standing for the post-attention RMS norm's output: normal plus a mean direction shared by every token (0.3
  times a normal vector), each of the 5120 channels scaled by `exp(0.5 z)` (z standard normal), except 4 random
  outlier channels set to 16 times the median scale; scales normalized to a unit mean square; rounded to bfloat16. The
  mean direction carries 7.3 to 9.9% of `x`'s energy over the scored draws.
- `w_up`: normal with standard deviation 1/sqrt(5120), each gate row scaled by `exp(0.08 z)` and each up row by
  `exp(0.06 z)`, the two rows of one unit sharing their z with correlation 0.7, so `gate` and `up` have about unit
  variance. A random 1/512 of the gate rows (34 of 17408, the large units) are 32 times larger: their
  pre-activations pass +88.7 and -88.7, where `exp` of their magnitude overflows float32, in every scored draw
  (largest |gate| 123.3 to 211.1 per draw, in float64 from the bfloat16 inputs), so SiLU is exercised deep in both
  saturated tails. Another random 1/64 (272, the moderate units) are 5 times larger: 43.4 to 44.4% of their gates lie
  in SiLU's moderate negative tail and its approach to the identity, 3 <= |gate| <= 8.
- `w_down`: normal with standard deviation 1/sqrt(17408), each row scaled by `exp(0.06 z)`; the large units' rows are
  4 times smaller, so those units carry a minor share of the output.

The row spreads (log standard deviations 0.08, 0.06 and 0.06) and the gate/up correlation are values within the ranges
of per-tensor summary statistics of Qwen3.8-27B's trained checkpoint (Apache-2.0, the pinned revision: the RMS of
`gate_proj`, `up_proj` and `down_proj` rows in five layers, read by HTTP range); no weight values are in the task. The
large and moderate units, the outlier channels and the mean direction are synthetic.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 2e-5` (13 elements at 128 tokens, 3355,
0.66 of one 5120-element token row, at 32768). The baseline accumulates 136 partial products per element in
bfloat16 atomic adds in a run-dependent order, so its error is large (SQNR against the bf16-rounded reference 36.88
to 37.10 dB over the scored and fresh draws) and differs from run to run, and a correct kernel is compared against
one sample of it: a second run of the baseline itself exceeds `k = 8` on at most 14 elements of a 291-token draw
(9.396e-6 of them; peak 1.854 times the bound) over the scored draws and 3818 fresh ones. The fraction is about
twice that need.
