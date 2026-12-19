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
weights: equal to within 1e-17 of the largest output on every scored draw with hot tokens and within 1.6e-16 on
the `_cold` ones, and exactly up to 8192 tokens.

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
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 39 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 30 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; odd multiples of 16 to 512, and of 32 to 512 above 4096 tokens; sizes one
  past 128 and 4096, one short of a multiple of 16, 32, 64 and 128 (143, 159, 191, 255), 31 past a multiple of 2048
  (2079 and 20511), tails of more than half a 128- and a 256-token tile, and 32741 (37 past a multiple of 64, below
  the axis maximum).
- Two more correctness-only cases without hot tokens (see Inputs), `t27646_cold` (batch 23 x sequence 1202) and
  `t27581_cold` (27581 tokens), where the ordinary tokens carry the whole output and its mean error.

The largest timed and the largest checked case is 32768 tokens; it runs first. The `[n_tokens, 21504]`
intermediate stays below 2^31 elements throughout the domain.

## Inputs

`inputs.py` draws, in this order (the checkpoint's license is not Apache-2.0 or MIT, so every distribution is
synthetic):

- `x`, standing for the block's RMS norm output: normal, each of the 4096 channels scaled by `exp(0.5 z)`
  (z standard normal), except 4 random outlier channels set to 16 times the median scale; scales normalized to a
  unit mean square. The outlier channels' standard deviations over a draw's ordinary (not hot) tokens are 9.91 to
  13.82.
- `w_up`: normal with standard deviation 1/sqrt(4096), each row scaled by `exp(0.2 z)`, so ordinary units'
  pre-activations have about unit variance (on ordinary tokens their largest is 6.68 to 12.08 per draw); about half
  of all pre-activations are negative, so about half of `h` is exactly zero. A random 1/512 of the units (42 of
  21504) have rows of standard deviation 32/sqrt(4096), without the spread: their pre-activations pass 90, where the
  square passes 8100, on ordinary tokens in every scored draw (at least 11 such elements per draw; their largest
  105.81 to 181.07).
- `w_down`: normal with standard deviation 1/sqrt(21504), except the 42 large units' columns, which are 96 times
  smaller, so those units carry 12.6% to 15.7% of the ordinary tokens' output sum of squares. The ordinary tokens'
  output RMS is 1.52 to 1.58.
- Hot tokens, drawn after everything else, in every case but the two `_cold` ones, which have none: one token in
  512 (at least two) has its row of `x` scaled as a whole by 24 or 80, alternately, before `x` is rounded to
  bfloat16, so every such draw has a token at each scale. This is a synthetic range stress, beyond what a norm's
  output holds. Per draw with hot tokens, the largest pre-activation of the tokens at 24 is 101.70 to 189.11 in the
  ordinary units and 1013.78 to 2796.39 in the large units, of the tokens at 80 337.12 to 675.82 and 3218.32 to
  9944.35; 51 to 2844 pre-activations per such draw pass 256, where `h` passes float16's largest value, and the
  largest `h` is 1.03e7 to 9.89e7, finite in bfloat16. A hot token's output row has an RMS 439 to 834 (at 24) and
  5085 to 8774 (at 80) times the ordinary tokens', so the hot rows hold more than 99.99% of such a draw's output
  sum of squares.

Pre-activations here are `x @ w_up^T` in float64 from the bfloat16 inputs, over every token of every scored draw.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 2e-5` (10 elements at 128 tokens, 2684,
about two thirds of one 4096-element token row, at 32768). The baseline rounds the up product, the square and the
output to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 43.74 to 49.77 dB over
the 78 scored and 22780 fresh draws, set by the hot rows where a draw has them. A correct kernel may round at fewer or
other points. Eight such implementations ran on every draw: the square in float32 from a float32 up product, rounded
once (a fused epilogue), the same with the down projection summed as four float32 partials, the up product rounded
to float16 before a float32 square, every step in float32, the module's rounding with the down projection
accumulated in float32 in one pass or in four, the up product summed as eight float32 partials before its rounding,
and the module's chain on transposed weights (other GEMM kernels). An element needs `k` = (|err| - 2^-8 |y|) /
max(|baseline err|, the RMS of the baseline's error over its row). The last two need the most: `k` = 4.88 (on a
27581-token `_cold` draw) to have no violation; the others need at most 3.65. Outside the elements the fraction
admits, none of them needs more than `k / 2 = 3` (2.75 at most), and none exceeds `k`, so the elementwise check would
still pass every one of them with its error beyond one output rounding doubled. `k = 6` is the smallest integer `k`
at which a fraction of at most 2e-5 gives this margin (`k = 5` needs 4.19e-5). On every draw each of them stays below
the bias test's threshold, 5/sqrt(n) for n elements, or within 0.15 of its fallback allowance (6 times the
baseline's mean error plus 5 times the candidate's error RMS over sqrt(n)); only those keeping the module's rounded
square exceed the threshold, on some `_cold` draws, their mean error following the baseline's.
