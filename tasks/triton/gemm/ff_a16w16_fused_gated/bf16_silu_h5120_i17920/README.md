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
rounding, 8192 tokens at a time. Checked once against the pinned Transformers `Phi3MLP` built from the Phi-4 config
in float64 with this task's weights: equal to within 2e-15 of the largest output on both draws of 128, 4093 and
32768 tokens.

## Baseline

`baseline/` is AITER's `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes in `task.yaml`). One kernel computes, per program,
a 64 x 128 tile of `gate` and of `up` over the whole hidden axis with float32 accumulation, applies SiLU and the
product in float32, rounds the tile to bfloat16 and multiplies it by the matching 128 rows of `w_down`, adding the
partial result into `out` with bfloat16 atomic adds: every output element is the sum of 140 such partial products
in an order that changes from run to run. At these sizes AITER's tuned gfx950 table always gives its default row
(64 x 256 x 256 tiles, one stage); `run()` zero-fills `out` before the launch, inside the timed call.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is `Phi3MLP.forward` of the pinned
Transformers file as a function of the input and the two weights (bitwise equal to the bfloat16 module given
`down_proj.weight` as the transposed view of `w_down`); it is timed beside the baseline for the reported second
speedup.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (AITER) | `pytorch_baseline` (`Phi3MLP`) |
| ---: | ---: | ---: |
| 128 | 0.386 ms | 0.147 ms |
| 512 | 1.07 ms | 0.294 ms |
| 2048 | 3.74 ms | 0.950 ms |
| 4093 | 7.00 ms | 1.84 ms |
| 8192 | 14.1 ms | 3.67 ms |
| 16384 | 27.4 ms | 7.05 ms |
| 32768 | 54.8 ms | 14.2 ms |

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
- `w_up`: normal with standard deviation 1/sqrt(5120), each row scaled by `exp(0.2 z)`, so `gate` and `up` have
  about unit variance. A random 1/512 of the gate rows (35 of 17920) are 32 times larger: their pre-activations pass
  +88.7 and -88.7, where `exp` of their magnitude overflows float32, in every scored draw (largest |gate| 140.50 to
  248.69 per draw, in float64 from the bfloat16 inputs), so SiLU is exercised through its range and deep in both
  saturated tails.
- `w_down`: normal with standard deviation 1/sqrt(17920); the 35 large units' rows are 4 times smaller.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 1e-5` (6 elements at 128 tokens, 1677,
a third of one 5120-element token row, at 32768). The baseline accumulates 140 partial products per element in
bfloat16 atomic adds in a run-dependent order, so its error is large (SQNR against the bf16-rounded reference 36.76
to 36.99 dB over the scored draws) and differs from run to run, and a correct kernel is compared against one sample
of it: a second run of the baseline itself exceeds `k = 8` on up to 4.4e-6 of the elements of a draw (peak 1.98
times the bound) over the scored and fresh draws, and needs `k` up to 17 to have no violation. The fraction is about
twice that need.
