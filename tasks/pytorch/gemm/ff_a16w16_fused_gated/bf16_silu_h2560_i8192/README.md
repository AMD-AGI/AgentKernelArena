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
rounding, 8192 tokens at a time; SiLU is `g * sigmoid(g)`. Checked against the baseline's `JambaMLP.forward` run in
float64 on the same inputs: equal to within 1.6e-15 of the largest output on both scored draws of all 41 cases.

## Baseline

`baseline/kernel.py` is `JambaMLP.forward` of the pinned Transformers file as a function of the input and the three
weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given the halves of `w_up` and the
transposed view of `w_down` as its weights. It runs what a training step runs for this block: the gate, up and down
projections as bfloat16 GEMMs with float32 accumulation, and SiLU and the product as elementwise kernels, each
rounding its result to bfloat16. `run()` copies the result into the preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused GEMMs are faster, and at these
sizes it took 1.2 to 3.6 times this baseline's time (the evaluator's timing on MI355X, before the task moved to this
baseline). It also adds 64 partial products into every output element with bfloat16 atomics in an order that changes
from run to run, which this task's bound rejects (see Comparison).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`JambaMLP`) |
| ---: | ---: |
| 128 | 0.0735 ms |
| 512 | 0.117 ms |
| 2048 | 0.257 ms |
| 4093 | 0.463 ms |
| 8192 | 0.882 ms |
| 16384 | 1.80 ms |
| 32768 | 3.57 ms |
| 65536 | 7.01 ms |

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
  scored draws the RMS over channels of the mean over tokens is 25.7 to 33.4% of the RMS of `x`, and `|x|` reaches
  34.25 to 59.5.
- `w_up`: normal with standard deviation 1/sqrt(2560), each gate row scaled by `exp(0.1 z)` and each up row by
  `exp(0.05 z)`, a unit's gate and up rows sharing their z with correlation 0.4, so `gate` and `up` have about unit
  variance. A random 1/512 of the gate rows (16 of 8192) are 32 times larger: their pre-activations reach past 88.7 in
  magnitude, where `exp` of it overflows float32 (float16 from 11.1), in every scored draw (largest |gate| 110.37 to
  233.62 per draw, in float64 from the bfloat16 inputs), so SiLU is exercised deep in its saturated tails. Another
  random 1/64 (128 rows) are 5 times larger: 42.9 to 44.2% of those units' gates lie in SiLU's moderate negative tail
  and its approach to the identity, 3 <= |gate| <= 8.
- `w_down`: normal with standard deviation 1/sqrt(8192), each row scaled by `exp(0.07 z)`; the 16 large units' rows
  are 4 times smaller, so those units carry 6.8 to 16.2% of the output's energy. The output's RMS is 0.841 to 0.959.

The row spreads and the gate/up correlation follow per-tensor summary statistics of the trained checkpoint
(Apache-2.0; rows of `gate_proj`, `up_proj` and `down_proj` of layers 0, 7, 13, 20 and 27 read at the pinned
revision); the task holds no weight values. The weights' overall scale is normalized to unit-variance projections, and
the 32- and 5-times units, the channel spread and the outlier channels are synthetic.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 1.25e-5` (4 elements at 128 tokens, 2097,
under one 2560-element token row, at 65536). The baseline rounds `gate`, `up`, `silu(gate)`, their product and `out`
to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.80 to 48.07 dB over the 82
scored and 900 fresh draws. A correct kernel may round at fewer or other points. Six such implementations ran on every
draw: SiLU and the product in float32 from the bfloat16 `gate` and `up` with their product rounded once (a fused
epilogue), the same with the down projection summed as four float32 partials, `gate` and `up` kept in float32, every
step in float32, and the module's rounding with the down projection accumulated in float32 in one pass or in four. The
fused epilogue, in both forms, needs the most: `k` = 4.85 (at 460 tokens) to have no violation; the others need at
most 3.26. Outside the elements the fraction admits, none of them needs more than `k / 2 = 3` (2.92 at most), so the
elementwise check would still pass every one of them with its errors doubled. `k = 6` is the smallest integer `k` at
which a fraction of at most 2e-5 gives this margin (`k = 5` needs 1e-4). AITER's fused kernel (see Baseline) fails the
bound: its bfloat16 atomic sums exceed `k = 8` on up to 0.46% of a draw's elements and need `k` up to 49.5.
