# Ungated squared-ReLU bf16 feed-forward block (Nemotron-H 8B's MLP), hidden 4096, intermediate 21504

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `nemotron_h_8b`: `nvidia/Nemotron-H-8B-Base-8K` at
  revision `94ea861e008c2dfced3e8e1302094024077aa04e`, whose `config.json` gives `hidden_size` 4096,
  `intermediate_size` 21504, `mlp_hidden_act` "relu2" and `mlp_bias` false. 24 of its 52 decoder layers (the `-`
  entries of `hybrid_override_pattern`) are this MLP.
- Block `NemotronHMLP` (`model.layers.1.mixer` and the other MLP layers' mixers),
  `src/transformers/models/nemotron_h/modeling_nemotron_h.py` lines 639-650 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, with `ACT2FN["relu2"]`, `ReLUSquaredActivation`
  (`src/transformers/activations.py` lines 206-214). In training the decoder layer applies it to its RMS norm's
  output and adds the residual outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `NemotronHMLP` holds 18.3% of Nemotron-H 8B's
  training floor, 67% of it in the backward.

## Interface

```text
pre = x @ w_up^T          x [n_tokens, 4096], w_up [21504, 4096] = up_proj.weight
h   = relu(pre)^2         [n_tokens, 21504]
out = h @ w_down^T        w_down [4096, 21504] = down_proj.weight, out [n_tokens, 4096]
```

All tensors are bfloat16; the module has no biases. The inputs are those of the operator `ff_a16w16_ungated`, both
weights as Transformers stores them. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `NemotronHMLP.forward` (lines 649-650) and `ReLUSquaredActivation.forward` (lines 211-214 of
`activations.py`) in float64 from the bfloat16 inputs, 8192 tokens at a time, with no intermediate rounding. Checked
once against the pinned Transformers `NemotronHMLP` built from the Nemotron-H config in float64 with this task's
weights: equal to within 2e-16 of the largest output on every scored draw, and exactly up to 8192 tokens.

## Baseline

`baseline/kernel.py` is `NemotronHMLP.forward` of the pinned Transformers file as a function of the input and the
two weights (`nn.Linear` calls as `F.linear`, `ReLUSquaredActivation.forward` inlined); `run()` copies the result into
`out`. It is eager PyTorch in bfloat16, as the model runs: two GEMMs with float32 accumulation and bfloat16 outputs,
the ReLU and the square rounded to bfloat16. Its output is bitwise that of the bfloat16 Transformers module given the
same weights on every scored draw.

The operator's production kernel, AITER's `ff_a16w16_nogate` (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, `aiter/ops/triton/gemm/feed_forward/ff_a16w16.py`), fuses one activation
into its first GEMM, chosen from `gelu`, `gelu_tanh`, `silu`, `silu_exp2`, `relu` and `relu6`
(`aiter/ops/triton/_triton_kernels/activation.py`); none of them squares, so no production kernel computes this
block, and the Transformers port is the baseline. **The score is the speedup over this PyTorch port**, and the
`baseline_relative` bound is relative to its error.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.100 ms |
| 512 | 0.201 ms |
| 2048 | 0.601 ms |
| 4093 | 1.09 ms |
| 8192 | 2.20 ms |
| 16384 | 4.27 ms |
| 32768 | 8.93 ms |

## Workloads

`n_tokens` is a training micro-batch of Nemotron-H 8B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 37 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 30 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; odd multiples of 16 to 512, and of 32 to 512 above 4096 tokens; sizes one
  past 128 and 4096, one short of a multiple of 16, 32, 64 and 128 (143, 159, 191, 255), 31 past a multiple of 2048
  (2079 and 20511), tails of more than half a 128- and a 256-token tile, and 32741 (37 past a multiple of 64, below
  the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first. The `[n_tokens, 21504]`
intermediate stays below 2^31 elements throughout the domain.

## Inputs

`inputs.py` draws, in this order (the checkpoint's license is not Apache-2.0 or MIT, so every distribution is
synthetic):

- `x`, standing for the block's RMS norm output: normal, each of the 4096 channels scaled by `exp(0.5 z)`
  (z standard normal), except 4 random outlier channels set to 16 times the median scale; scales normalized to a
  unit mean square; rounded to bfloat16. The outlier channels' standard deviations over a draw's tokens are 9.90 to
  13.76.
- `w_up`: normal with standard deviation 1/sqrt(4096), each row scaled by `exp(0.2 z)`, so ordinary units'
  pre-activations have about unit variance (their largest 6.68 to 10.91 per draw); about half of all
  pre-activations are negative, so about half of `h` is exactly zero. A random 1/512 of the units (42 of 21504) have
  rows of standard deviation 32/sqrt(4096), without the spread: their pre-activations pass 90, where the square
  passes 8100, in every scored draw (at least 12 such elements per draw; their largest 105.81 to 181.07), and `h`
  stays below 32785 (32768 at most as the module's bfloat16 `h`). Pre-activations here are `x @ w_up^T` in float64
  from the bfloat16 inputs, over every token of every scored draw.
- `w_down`: normal with standard deviation 1/sqrt(21504), except the 42 large units' columns, which are 96 times
  smaller, so those units carry 12.5% to 15.6% of the output's sum of squares. The output's RMS is 1.52 to 1.58.

## Comparison

`out` uses `baseline_relative` with `k = 3` and `max_violation_fraction = 1.2e-5` (6 elements at 128 tokens, 1610,
about two fifths of one 4096-element token row, at 32768). The baseline rounds the up product, the square and the
output to bfloat16 (SQNR against the bf16-rounded reference 47.17 to 47.35 dB over the scored draws); a correct
implementation that rounds at other points (other GEMM kernels or accumulation orders, a float32 up product squared
before one rounding) has errors of the same size at other elements, which exceed twice the baseline's local error
on up to 9.2e-5 of the elements of a small draw. At `k = 3` they need at most 5.2e-6 over the scored draws and 2208
fresh ones; the fraction is about twice that need.
