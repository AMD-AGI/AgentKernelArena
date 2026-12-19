# Fused gated bf16 feed-forward block (Qwen3.8-27B's SwiGLU MLP), hidden 5120, intermediate 17408

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_8_27b`: `Qwen/Qwen3.8-27B` at revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, whose `config.json` (`text_config`) gives `hidden_size` 5120,
  `intermediate_size` 17408 and `hidden_act` "silu".
- Block `Qwen3_5MLP` (`model.layers.*.mlp`, in all 64 decoder layers),
  `src/transformers/models/qwen3_5/modeling_qwen3_5.py` lines 816-829 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`.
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

`reference.py` computes `Qwen3_5MLP.forward` (lines 827-829) in float64 from the bfloat16 inputs, with no intermediate
rounding, 8192 tokens at a time. Checked against the baseline's `Qwen3_5MLP.forward` run in float64 on the same
inputs: equal to within 2.8e-15 of the largest output on both scored draws of all 34 cases.

## Baseline

`baseline/kernel.py` is `Qwen3_5MLP.forward` of the pinned Transformers file as a function of the input and the three
weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_proj.weight` and
`up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`. It runs what a
training step runs for this block: the gate, up and down projections as bfloat16 GEMMs with float32 accumulation, and
SiLU and the product as elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into the
preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused GEMMs are faster, and at these
sizes it took 2.2 to 3.9 times this baseline's time (the evaluator's timing on MI355X, before the task moved to this
baseline). It also adds 136 partial products into every output element with bfloat16 atomics in an order that changes
from run to run, which this task's bound rejects (see Comparison).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`Qwen3_5MLP`) |
| ---: | ---: |
| 128 | 0.170 ms |
| 512 | 0.301 ms |
| 2048 | 0.893 ms |
| 4093 | 1.81 ms |
| 8192 | 3.47 ms |
| 16384 | 6.87 ms |
| 32768 | 13.9 ms |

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
  mean direction carries 7.4 to 10.3% of `x`'s energy over the scored draws.
- `w_up`: normal with standard deviation 1/sqrt(5120), each gate row scaled by `exp(0.08 z)` and each up row by
  `exp(0.06 z)`, the two rows of one unit sharing their z with correlation 0.7, so `gate` and `up` have about unit
  variance. A random 1/512 of the gate rows (34 of 17408, the large units) are 32 times larger: their pre-activations
  reach past 88.7 in magnitude, where `exp` of it overflows float32, in every scored draw (largest |gate| 110.5 to
  213.5 per draw, in float64 from the bfloat16 inputs), so SiLU is exercised deep in its saturated tails. Another
  random 1/64 (272, the moderate units) are 5 times larger: 43.3 to 44.1% of their gates lie in SiLU's moderate
  negative tail and its approach to the identity, 3 <= |gate| <= 8.
- `w_down`: normal with standard deviation 1/sqrt(17408), each row scaled by `exp(0.06 z)`; the large units' rows are
  4 times smaller, so those units carry a minor share of the output.

The row spreads (log standard deviations 0.08, 0.06 and 0.06) and the gate/up correlation are values within the ranges
of per-tensor summary statistics of Qwen3.8-27B's trained checkpoint (Apache-2.0, the pinned revision: the RMS of
`gate_proj`, `up_proj` and `down_proj` rows in five layers, read by HTTP range); no weight values are in the task. The
large and moderate units, the outlier channels and the mean direction are synthetic.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 5e-6` (3 elements at 128 tokens, 838, a
sixth of one 5120-element token row, at 32768). The baseline rounds `gate`, `up`, `silu(gate)`, their product and
`out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.82 to 48.04 dB over the
68 scored and 844 fresh draws. A correct kernel may round at fewer or other points. Six such implementations ran on
every draw: SiLU and the product in float32 from the bfloat16 `gate` and `up` with their product rounded once (a fused
epilogue), the same with the down projection summed as four float32 partials, `gate` and `up` kept in float32, every
step in float32, and the module's rounding with the down projection accumulated in float32 in one pass or in four. The
fused epilogue, in both forms, needs the most: `k` = 4.50 (at 32768 tokens) to have no violation; the others need at
most 3.25. Outside the elements the fraction admits, none of them needs more than `k / 2 = 3` (2.89 at most), so the
elementwise check would still pass every one of them with its errors doubled. `k = 6` is the smallest integer `k` at
which a fraction of at most 2e-5 gives this margin (`k = 5` needs 5e-5). AITER's fused kernel (see Baseline) fails the
bound: its bfloat16 atomic sums exceed `k = 8` on up to 2.2% of a draw's elements and need `k` up to 68.9.
