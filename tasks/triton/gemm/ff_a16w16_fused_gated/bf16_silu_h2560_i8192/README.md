# Fused gated bf16 feed-forward block (Jamba Reasoning 3B's SwiGLU MLP), hidden 2560, intermediate 8192

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `jamba_reasoning_3b`: `ai21labs/AI21-Jamba-Reasoning-3B`
  at revision `7524370414253301341370beba35e3d549cbf5f3`, whose `config.json` gives `hidden_size` 2560,
  `intermediate_size` 8192, `hidden_act` "silu" and `num_experts` 1, so every decoder layer's feed-forward block is
  this MLP.
- Block `JambaMLP` (`model.layers.*.feed_forward`), `src/transformers/models/jamba/modeling_jamba.py` lines 627-640 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The decoder layers apply it to the output of
  `pre_ff_layernorm`; the residual add is outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `JambaMLP` holds 7.7% of Jamba Reasoning 3B's
  training floor (its 26 Mamba layers and 2 attention layers), 67% of it in the backward.

## Interface

```text
gate = x @ w_up[:8192]^T,  up = x @ w_up[8192:]^T      x [n_tokens, 2560], w_up [16384, 2560]
out  = (silu(gate) * up) @ w_down                      w_down [8192, 2560], out [n_tokens, 2560]
```

All tensors are bfloat16. `w_up` stacks `gate_proj.weight` over `up_proj.weight`; `w_down` is the transpose of
`down_proj.weight`. The projections have no biases. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `JambaMLP.forward` (lines 638-640) in float64 from the bfloat16 inputs, with no intermediate
rounding, 8192 tokens at a time; SiLU is `g * sigmoid(g)`. Checked once against the pinned Transformers `JambaMLP`
built from the Jamba Reasoning 3B config in float64 with this task's weights: equal to within 6e-15 of the largest
output on both draws of 128, 4093, 12279, 65505 and 65536 tokens.

## Baseline

`baseline/` is AITER's `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes in `task.yaml`). One kernel computes, per program,
a 64 x 128 tile of `gate` and of `up` over the whole hidden axis with float32 accumulation, applies SiLU and the
product in float32, rounds the tile to bfloat16 and multiplies it by the matching 128 rows of `w_down`, adding the
partial result into `out` with bfloat16 atomic adds: every output element is the sum of 64 such partial products in an
order that changes from run to run. At these sizes AITER's tuned gfx950 table always gives its default row
(64 x 256 x 256 tiles, one stage); `run()` zero-fills `out` before the launch, inside the timed call. AITER's wrapper
warns above 64 rows that the fused kernel is slower than the unfused pair of GEMMs (`run()` leaves that warning out),
and at every size here the eager module timed beside it is faster.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is `JambaMLP.forward` of the pinned
Transformers file as a function of the input and the three weights (bitwise equal to the bfloat16 module given the
halves of `w_up` and the transposed view of `w_down` as its weights); it is timed beside the baseline for the reported
second speedup.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (AITER) | `pytorch_baseline` (`JambaMLP`) |
| ---: | ---: | ---: |
| 128 | 0.0883 ms | 0.0735 ms |
| 512 | 0.215 ms | 0.117 ms |
| 2048 | 0.815 ms | 0.257 ms |
| 4093 | 1.57 ms | 0.463 ms |
| 8192 | 3.21 ms | 0.882 ms |
| 16384 | 6.40 ms | 1.80 ms |
| 32768 | 12.8 ms | 3.57 ms |
| 65536 | 25.5 ms | 7.01 ms |

## Workloads

`n_tokens` is a training micro-batch of Jamba Reasoning 3B on one device, batch x sequence length flattened (batch
1-64, sequence 128-8192), from 128 to 65536 tokens (for example 8 x 8192); the MLP treats every token alone. The 41
cases:

- Eight performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384, 32768 and 65536
  tokens, which are also checked.
- 33 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; odd multiples of 16 to 512 above 4096 tokens (and of 8 below); sizes one
  past 128, 4096 and 16384, one short of a multiple of 144, 160, 192 and 256, 31 past a multiple of 2048 (2079, 20511
  and 36895), tails of more than half a 128- and a 256-token tile in every factor-of-4 span of the performance sizes,
  and 65505 (33 past a multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

`inputs.py` draws, in this order:

- `x`, standing for `pre_ff_layernorm`'s output: normal plus a mean direction shared by every token (0.3 times a
  normal vector), each of the 2560 channels scaled by `exp(0.5 z)` (z standard normal), except 4 random outlier
  channels set to 16 times the median scale; scales normalized to a unit mean square; rounded to bfloat16. Over the
  scored draws the RMS over channels of the mean over tokens is 26.0 to 33.9% of the RMS of `x`, and `|x|` reaches
  32.75 to 56.25.
- `w_up`: normal with standard deviation 1/sqrt(2560), each gate row scaled by `exp(0.1 z)` and each up row by
  `exp(0.05 z)`, a unit's gate and up rows sharing their z with correlation 0.4, so `gate` and `up` have about unit
  variance. A random 1/512 of the gate rows (16 of 8192) are 32 times larger: their pre-activations pass +88.7 and
  -88.7, where `exp` of their magnitude overflows float32 (float16 from 11.1), in every scored draw (largest |gate|
  106.23 to 218.94 per draw, in float64 from the bfloat16 inputs), so SiLU is exercised deep in both saturated tails.
  Another random 1/64 (128 rows) are 5 times larger: 43.0 to 44.3% of those units' gates lie in SiLU's moderate
  negative tail and its approach to the identity, 3 <= |gate| <= 8.
- `w_down`: normal with standard deviation 1/sqrt(8192), each row scaled by `exp(0.07 z)`; the 16 large units' rows
  are 4 times smaller, so those units carry 6.2 to 13.2% of the output's energy. The output's RMS is 0.837 to 0.926.

The row spreads and the gate/up correlation follow per-tensor summary statistics of the trained checkpoint
(Apache-2.0; rows of `gate_proj`, `up_proj` and `down_proj` of layers 0, 7, 13, 20 and 27 read at the pinned
revision); the task holds no weight values. The weights' overall scale is normalized to unit-variance projections, and
the 32- and 5-times units, the channel spread and the outlier channels are synthetic.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 5e-5` (16 elements at 128 tokens, 8388, 3.3
token rows of 2560 elements, at 65536). The baseline adds 64 partial products per element in bfloat16 atomic adds in a
run-dependent order, so its error is large (SQNR against the bf16-rounded reference 39.90 to 40.05 dB over the scored
and fresh draws) and differs from run to run. A correct kernel that rounds at the same points in another order is an
independent sample of that error: such sums exceed `k = 8` on up to 2.44e-5 of a draw's elements (8 elements at 128
tokens, the most over the scored and 6212 fresh draws; 6.3e-6 at 16384 tokens and more), with peaks below 1.95 times
the bound, and need `k` up to 16.9 to have no violation. The fraction is twice the largest need.
