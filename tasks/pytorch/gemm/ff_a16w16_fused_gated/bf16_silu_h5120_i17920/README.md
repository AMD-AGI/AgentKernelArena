# Fused gated bf16 feed-forward block (Phi-4's SwiGLU MLP), hidden 5120, intermediate 17920

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `phi_4`: `microsoft/phi-4` at revision
  `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, whose `config.json` gives `hidden_size` 5120, `intermediate_size`
  17920 and `hidden_act` "silu".
- Block `Phi3MLP` (`model.layers.*.mlp`), `src/transformers/models/phi3/modeling_phi3.py` lines 49-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Phi3MLP` holds 62.8% of Phi-4's training
  floor, 67% of it in the backward.

## Interface

```text
[gate | up] = x @ w_up^T          x [n_tokens, 5120], w_up [35840, 5120]: gate rows w_up[:17920], up rows w_up[17920:]
out         = (silu(gate) * up) @ w_down          w_down [17920, 5120], out [n_tokens, 5120]
```

All tensors are bfloat16. `w_up` is `gate_up_proj.weight`, whose output `Phi3MLP` splits with `chunk(2, dim=-1)`;
`w_down` is the transpose of `down_proj.weight`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `Phi3MLP.forward` (lines 58-64) in float64 from the bfloat16 inputs, with no intermediate
rounding, 8192 tokens at a time. Checked against the baseline's `Phi3MLP.forward` run in float64 on the same inputs:
equal to within 3.3e-15 of the largest output on both scored draws of all 34 cases.

## Baseline

`baseline/kernel.py` is `Phi3MLP.forward` of the pinned Transformers file as a function of the input and the two
weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `gate_up_proj.weight` as
`w_up` and `down_proj.weight` as the transposed view of `w_down`. It runs what a training step runs for this block:
the stacked gate and up projection and the down projection as bfloat16 GEMMs with float32 accumulation, and SiLU and
the product as elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into the
preallocated output.

AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`) is not
the baseline: it is a decode kernel, whose wrapper warns above 64 rows that the unfused GEMMs are faster, and at these
sizes it took 2.6 to 3.9 times this baseline's time (the evaluator's timing on MI355X, before the task moved to this
baseline). It also adds 140 partial products into every output element with bfloat16 atomics in an order that changes
from run to run, which this task's bound rejects (see Comparison).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`Phi3MLP`) |
| ---: | ---: |
| 128 | 0.147 ms |
| 512 | 0.294 ms |
| 2048 | 0.950 ms |
| 4093 | 1.84 ms |
| 8192 | 3.67 ms |
| 16384 | 7.05 ms |
| 32768 | 14.2 ms |

## Workloads

`n_tokens` is a training micro-batch of Phi-4 on one device, batch x sequence length flattened (batch 1-64,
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

- `x`, standing for the post-attention RMS norm's output: normal, each of the 5120 channels scaled by `exp(0.5 z)`
  (z standard normal), except 4 random outlier channels set to 16 times the median scale; scales normalized to a
  unit mean square; rounded to bfloat16.
- `w_up`: normal with standard deviation 1/sqrt(5120), each row scaled by `exp(0.2 z)`, so `gate` and `up` have about
  unit variance. A random 1/512 of the gate rows (35 of 17920) are 32 times larger: their pre-activations reach past
  88.7 in magnitude, where `exp` of it overflows float32, in every scored draw (largest |gate| 128.13 to 298.23 per
  draw, in float64 from the bfloat16 inputs), so SiLU is exercised through its range and deep in its saturated tails.
- `w_down`: normal with standard deviation 1/sqrt(17920); the 35 large units' rows are 4 times smaller.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 5e-6` (3 elements at 128 tokens, 838, a
sixth of one 5120-element token row, at 32768). The baseline rounds `gate` and `up` (one stacked GEMM), `silu(gate)`,
their product and `out` to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 47.61 to
47.83 dB over the 68 scored and 844 fresh draws. A correct kernel may round at fewer or other points. Six such
implementations ran on every draw: SiLU and the product in float32 from the bfloat16 `gate` and `up` with their
product rounded once (a fused epilogue), the same with the down projection summed as four float32 partials, `gate` and
`up` kept in float32, every step in float32, and the module's rounding with the down projection accumulated in float32
in one pass or in four. The fused epilogue, in both forms, needs the most: `k` = 4.15 (at 2048 tokens) to have no
violation; the others need at most 3.61. Outside the elements the fraction admits, none of them needs more than `k / 2
= 3` (2.94 at most), so the elementwise check would still pass every one of them with its errors doubled. `k = 6` is
the smallest integer `k` at which a fraction of at most 2e-5 gives this margin (`k = 5` needs 5e-5). AITER's fused
kernel (see Baseline) fails the bound: its bfloat16 atomic sums exceed `k = 8` on up to 2.2% of a draw's elements and
need `k` up to 74.6.
