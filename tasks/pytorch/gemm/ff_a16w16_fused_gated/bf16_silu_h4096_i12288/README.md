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
intermediate rounding, 8192 tokens at a time. Checked against the baseline's `Qwen3VLTextMLP.forward` run in float64
on the same inputs: equal to within 1.5e-15 of the largest output on every scored draw.

## Baseline

`baseline/kernel.py` is `Qwen3VLTextMLP.forward` of the pinned Transformers file as a function of the input and the
three weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_proj.weight` and
`up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`. It runs what a
training step runs for this block: the gate, up and down projections as bfloat16 GEMMs with float32 accumulation, and
SiLU and the product as elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into the
preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused GEMMs are faster, and at these
sizes it took 1.4 to 3.9 times this baseline's time (the evaluator's timing on MI355X, before the task moved to this
baseline). It also adds 96 partial products into every output element with bfloat16 atomics in an order that changes
from run to run, which this task's bound rejects (see Comparison).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`Qwen3VLTextMLP`) |
| ---: | ---: |
| 128 | 0.112 ms |
| 512 | 0.208 ms |
| 2048 | 0.531 ms |
| 4093 | 0.920 ms |
| 8192 | 1.92 ms |
| 16384 | 3.81 ms |
| 32768 | 7.63 ms |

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
  unit variance. A random 1/512 of the gate rows (24 of 12288) are 32 times larger: their pre-activations reach past
  88.7 in magnitude, where `exp` of it overflows float32, in every scored draw (largest |gate| 114.73 to 206.19 per
  draw), so SiLU is exercised through its range and deep in its saturated tails. The other units' gates stay within
  |gate| 8.66.
- `w_down`: normal with standard deviation 1/sqrt(12288), each row scaled by `exp(0.1 z)`; the 24 large units' rows
  are 4 times smaller, so those units carry 12.1 to 18.1% of the output's energy per draw instead of most of it.

The row spreads and the gate/up correlation follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the
pinned revision, from rows of layers 0, 9, 18, 27 and 35 read from the safetensors by byte range: log spreads
((ln P90 - ln P10) / 2.563 of the rows' RMS) of 0.07 to 0.17 for `gate_proj`, 0.04 to 0.10 for `up_proj` and 0.03 to
0.23 for the columns of `down_proj` (sampling noise removed), and a correlation of 0.36 to 0.72 between the log RMS of
a unit's gate and up rows. The trained gate rows' largest RMS is at most 2.4 times their median, so the 32-times
units are synthetic, as are the activations; the weights' overall scale is normalized to unit-variance projections.
No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 6e-6` (3 elements at 128 tokens, 805, a
fifth of one 4096-element token row, at 32768). The baseline rounds `gate`, `up`, `silu(gate)`, their product and
`out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.57 to 47.80 dB over the
68 scored and 844 fresh draws. A correct kernel may round at fewer or other points. Six such implementations ran on
every draw: SiLU and the product in float32 from the bfloat16 `gate` and `up` with their product rounded once (a fused
epilogue), the same with the down projection summed as four float32 partials, `gate` and `up` kept in float32, every
step in float32, and the module's rounding with the down projection accumulated in float32 in one pass or in four. The
fused epilogue, in both forms, needs the most: `k` = 4.26 (at 20511 tokens) to have no violation; the others need at
most 3.16. Outside the elements the fraction admits, none of them needs more than `k / 2 = 3` (2.96 at most), so the
elementwise check would still pass every one of them with its errors doubled. `k = 6` is the smallest integer `k` at
which a fraction of at most 2e-5 gives this margin (`k = 5` needs 5e-5). AITER's fused kernel (see Baseline) fails the
bound: its bfloat16 atomic sums exceed `k = 8` on up to 1.1% of a draw's elements and need `k` up to 63.2.
