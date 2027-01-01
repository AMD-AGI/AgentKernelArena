# Fused gated bf16 feed-forward block (ModernBERT-large's gated GELU MLP), hidden 1024, intermediate 2624

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `modernbert_large`: `answerdotai/ModernBERT-large` at
  revision `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, whose `config.json` gives `hidden_size` 1024, `intermediate_size`
  2624, `hidden_activation` "gelu", `mlp_bias` false and `mlp_dropout` 0.
- Block `ModernBertMLP` (`layers.*.mlp`, in all 28 layers), `src/transformers/models/modernbert/modeling_modernbert.py`
  lines 73-90 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`, with `ACT2FN["gelu"]`
  (`GELUActivation`, `src/transformers/activations.py` lines 69-89, which calls `F.gelu`). In training the encoder layer
  applies it to the output of the `mlp_norm` LayerNorm; the norm and the residual add are outside the block.
- In the Census v2 training inventory (MI355X, encoders at batch 32 x 512 tokens) `ModernBertMLP` holds 38.8% of
  ModernBERT-large's training floor (25.0% in the 18 local-attention layers, 12.5% in the 9 global ones, 1.4% in layer
  0), 69% of it in the backward.

## Interface

```text
gate = x @ w_up[:2624]^T,  up = x @ w_up[2624:]^T      x [n_tokens, 1024], w_up [5248, 1024]
out  = (gelu(gate) * up) @ w_down                       w_down [2624, 1024], out [n_tokens, 1024]
gelu(g) = g Phi(g) = 0.5 g (1 + erf(g / sqrt(2)))       the exact (erf) GELU
```

All tensors are bfloat16; the block has no biases. `w_up` is `Wi.weight` as stored: Transformers computes
`input, gate = Wi(x).chunk(2, dim=-1)` and `act(input) * gate`, so its `input` is this task's `gate` (rows
`w_up[:2624]`, the GELU's argument) and its `gate` is this task's `up` (rows `w_up[2624:]`). `w_down` is the transpose
of `Wo.weight`. The GELU is part of the contract: ModernBERT's "gelu" is the erf form, not the tanh approximation. There
is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes `ModernBertMLP.forward` (lines 88-90) in float64 from the bfloat16 inputs, 8192 tokens at a
time, with no intermediate rounding; GELU is the erf form, written `0.5 g erfc(-g / sqrt(2))` so that its negative tail
keeps its relative accuracy. Checked against the pinned Transformers `ModernBertMLP` built from the ModernBERT-large
config in float64 with this task's weights: equal to within 5.9e-15 of the largest output on every scored draw.

## Baseline

`baseline/kernel.py` is `ModernBertMLP.forward` of the pinned Transformers file as a function of the input and the two
weights (source and changes in `task.yaml`), bitwise equal to the bfloat16 module given `Wi.weight` = `w_up` and
`Wo.weight` as the transposed view of `w_down`, and bitwise repeatable. It runs what a training step runs for this
block: the `Wi` and `Wo` products as bfloat16 GEMMs with float32 accumulation, GELU (computed in float32 inside
`F.gelu`) and the product as elementwise kernels, each rounding its result to bfloat16. `run()` copies the result into
the preallocated output. AITER's fused `ff_a16w16_fused_gated` Triton kernel, this operator's production kernel, is
meant for decode batches (its wrapper warns above 64 rows that the unfused pair of GEMMs is faster), so at training
sizes the port is the baseline and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline (`ModernBertMLP`) |
| ---: | ---: |
| 128 | 0.0355 ms |
| 512 | 0.0480 ms |
| 2048 | 0.0807 ms |
| 8192 | 0.215 ms |
| 16384 | 0.366 ms |
| 32768 | 0.753 ms |
| 65536 | 1.47 ms |

## Workloads

`n_tokens` is a training micro-batch of the ModernBERT-large encoder on one device, batch x sequence length flattened
(batch 1-64, sequence 128-8192, the model's context), from 128 to 65536 tokens (for example 8 x 8192); the MLP treats
every token alone. The 39 cases:

- Seven performance cases, 128, 512, 2048, 8192 (1 x 8192, the inventory's long-encode point), 16384 (32 x 512, its
  training point), 32768 and 65536 tokens, which are also checked.
- 32 correctness-only cases: every residue modulo 16 below 8200 tokens; every residue modulo 4 in each power-of-two
  bucket from 1024 tokens up; an odd size in every bucket; an odd multiple of each power of two from 8 to 512; one past
  128 and 4096; 31 past a multiple of 2048 (2079, 20511 and 49183); tails of more than half a 128- and a 256-token tile
  in every factor-of-4 span of the performance sizes; and, at the largest sizes, partial last tiles of 1, 2 and 255 rows
  past a multiple of 256 (63489, 63490 and 65535 tokens).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x` is the `mlp_norm` LayerNorm (no bias, epsilon 1e-5) of a synthetic residual stream: normal, each channel scaled by
  `exp(0.5 z)` (z standard normal) with 4 random outlier channels at 8 times the median scale, normalized to unit mean
  square, plus a component of norm 16 along a direction shared by every token (the residual stream's mean direction).
  The norm weight is normal with mean 0.45 and standard deviation 0.05, with 2 channels at 0.02 and 2 at 1.2. RMS of
  `x`: 0.448 to 0.466.
- `w_up` (`Wi.weight`): gate rows normal with standard deviation 0.068, each scaled by `exp(0.15 z)`, up rows 0.072,
  each scaled by `exp(0.1 z)`. 16 random detector units have gate rows of norm 4.4; 32 other units have their gate rows'
  component along the mean direction of `x` set for a mean gate of 3.5 to 4.5 in magnitude (16 on each side; measured
  means 3.3 to 4.7), and 66% to 73% of their pre-activations lie between 3 and 5 in magnitude, where GELU is near 0 or
  near `g` but equals neither.
- `w_down` (`Wo.weight^T`): normal with standard deviation 0.072, each row scaled by `exp(0.1 z)` and each column by
  `exp(0.05 z)`.
- One token in 128 (at least two per case) is a spike token: a share uniform on [0.6, 1] of its residual's norm lies
  along one detector's gate row, with alternating signs, so its detector pre-activation is 35.3 to 64.6 in magnitude, of
  alternating sign, while `x` keeps a LayerNorm output's norm. No other pre-activation passes 10.7. GELU is thus
  exercised in both saturated tails as well as through its range.
- The largest `|gelu(gate) * up|` of a draw is at most 206.1: `x` is a LayerNorm output, and no intermediate of the
  block nears float16's range (65504).

The weight scales and spreads follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the pinned
revision, read from sampled rows of `Wi`, `Wo` and the `mlp_norm` weights; the activations are synthetic, and no weight
values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 8e-6` (one element at 128 tokens, 536, about
half of one 1024-element token row, at 65536). The baseline rounds `gate`, `up`, GELU, the product and `out` to bfloat16
and is bitwise repeatable; its SQNR against the bf16-rounded reference is 46.7 to 48.5 dB over the scored and fresh
draws. A correct kernel may round at fewer or other points: the bound was measured on ten implementations that do (a
fused epilogue rounding GELU and the product once, `gate` and `up` kept in float32, float32 throughout, the down
projection accumulated in float32 in one pass or as partial sums, other GEMM layouts and token chunks), on both scored
draws of every case, on 2070 fresh draws of 128 to 65536 tokens and, for seven of them, on 7000 more of 128 to 192
tokens. The rule: `k` is the smallest integer at which a fraction that admits less than one token row at the largest
size keeps every such implementation within the bound with its errors doubled (on every draw at most half of the
admitted elements exceed `k`, and no other element needs more than `k / 2`). The fused epilogue needs the most, `k` =
4.6 to have no violation, the others at most 3.7; on every draw at most the admitted elements (one below 256 tokens, two
above) need more than `k / 2 = 4`. At `k = 7` one 136-token draw had two elements above 3.5, which would take a fraction
admitting 963 elements, nearly a whole token row, at 65536 tokens. A token row of `out` that is zeroed or scaled by 0.8
exceeds the bound on more elements than the fraction admits at every size.
