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
rounding, 8192 tokens at a time. Checked against the baseline's `Qwen3MLP.forward` run in float64 on the same inputs:
equal to within 4e-15 of the largest output on both scored draws of all 40 cases.

## Baseline

`baseline/kernel.py` is `Qwen3MLP.forward` of the pinned Transformers file as a function of the input and the three
weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_proj.weight` and
`up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`. It runs what a
training step runs for this block: the gate, up and down projections as bfloat16 GEMMs with float32 accumulation, and
SiLU and the product as elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into the
preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused GEMMs are faster, and at these
sizes it took 2.0 to 4.0 times this baseline's time (the evaluator's timing on MI355X, before the task moved to this
baseline). It also adds 200 partial products into every output element with bfloat16 atomics in an order that changes
from run to run, which this task's bound rejects (see Comparison).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`Qwen3MLP`) |
| ---: | ---: |
| 128 | 0.212 ms |
| 512 | 0.408 ms |
| 2048 | 1.32 ms |
| 4093 | 2.58 ms |
| 8192 | 5.08 ms |
| 16384 | 9.96 ms |
| 32768 | 20.6 ms |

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
  gate rows (50 of 25600) are 32 times larger: their pre-activations reach past 88.7 in magnitude, where `exp` of it
  overflows float32, in every scored draw (largest |gate| 113.93 to 242.07 per draw, in float64 from the bfloat16
  inputs), so SiLU is exercised through its range and deep in its saturated tails.
- `w_down`: normal with standard deviation 1/sqrt(25600), each row scaled by `exp(0.15 z)`; the 50 large units' rows
  are 4 times smaller, so those units carry 12.4% to 18.2% of the output's energy instead of most of it.

The row spreads and the gate/up correlation follow per-layer summary statistics of the trained checkpoint
(Apache-2.0) at the pinned revision, read by HTTP range from 768 rows of `gate_proj` and `up_proj` (the same units)
and 256 rows of `down_proj` in each of layers 0, 16, 32, 48 and 63: the log of a gate or up row's RMS has a standard
deviation of 0.07 to 0.14 (0.33 to 0.35 in layer 0), a unit's gate and up row RMS correlate at 0.68 to 0.99, and the
log of a `down_proj` column's RMS has a standard deviation of 0.08 to 0.22 (0.33 in layer 0). The task takes 0.15
and 0.7. The weights' overall scale is normalized to unit-variance projections; the 32-times units and the
activations are synthetic. No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 5e-6` (3 elements at 128 tokens, 838, a
sixth of one 5120-element token row, at 32768). The baseline rounds `gate`, `up`, `silu(gate)`, their product and
`out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.54 to 47.80 dB over the
80 scored and 1024 fresh draws. A correct kernel may round at fewer or other points. Six such implementations ran on
every draw: SiLU and the product in float32 from the bfloat16 `gate` and `up` with their product rounded once (a fused
epilogue), the same with the down projection summed as four float32 partials, `gate` and `up` kept in float32, every
step in float32, and the module's rounding with the down projection accumulated in float32 in one pass or in four. The
fused epilogue, in both forms, needs the most: `k` = 4.31 (at 2079 tokens) to have no violation; the others need at
most 3.29. Outside the elements the fraction admits, none of them needs more than `k / 2 = 3` (2.96 at most), so the
elementwise check would still pass every one of them with its errors doubled. `k = 6` is the smallest integer `k` at
which a fraction of at most 2e-5 gives this margin (`k = 5` needs 5e-5). AITER's fused kernel (see Baseline) fails the
bound: its bfloat16 atomic sums exceed `k = 8` on up to 3.9% of a draw's elements and need `k` up to 87.5.
