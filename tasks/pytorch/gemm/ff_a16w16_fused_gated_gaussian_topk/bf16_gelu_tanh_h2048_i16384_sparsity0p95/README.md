# Gemma 3n E4B activation-sparse gated GELU MLP, forward (bf16, hidden 2048, intermediate 16384, sparsity 0.95)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `gemma_3n_e4b`: `google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10` (`text_config`: `hidden_size` 2048, `intermediate_size` 16384,
  `hidden_activation` "gelu_pytorch_tanh", `activation_sparsity_pattern` 0.95 for layers 0-9).
- Block `Gemma3nTextMLP` of layers 0-9 (`model.layers.*.mlp`), `src/transformers/models/gemma3n/modeling_gemma3n.py`
  lines 950-985 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`: `forward` (lines 962-969)
  applies `_gaussian_topk` (lines 971-985) to the gate projection, then `down_proj(act_fn(gate) * up_proj(x))`. In
  training the decoder layer applies it to the output of `pre_feedforward_layernorm`; the residual add is outside the
  block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the activation-sparse layers' MLP
  (`model.layers.0.mlp` x8 and `model.layers.4.mlp` x2) holds 11.2% of Gemma 3n E4B's training floor, 68.8% of it in
  the backward.

## Interface

```text
gate = x @ w_up[:16384]^T,  up = x @ w_up[16384:]^T      x [n_tokens, 2048], w_up [32768, 2048]
cut  = mean(gate) + 1.6484375 * std(gate)               per token, over its 16384 gates; std divides by 16384
a    = relu(gate - cut)
out  = (gelu_tanh(a) * up) @ w_down                     w_down [16384, 2048], out [n_tokens, 2048]
gelu_tanh(a) = 0.5 a (1 + tanh(sqrt(2 / pi) (a + 0.044715 a^3)))
```

All tensors are bfloat16. `w_up` stacks `gate_proj.weight` (rows `w_up[:16384]`) over `up_proj.weight`, and `w_down`
is the transpose of `down_proj.weight`. GELU is the tanh approximation (`gelu_pytorch_tanh`), not the erf form.
1.6484375 is the module's `std_multiplier`: `Normal(0, 1).icdf(0.95)`, 1.6448536 in float32, cast to bfloat16. The
reference takes the mean and the standard deviation in float64; the baseline, as the bfloat16 module, accumulates
them in float32 and rounds each to bfloat16, then rounds their product with the multiplier and the cutoff. A kernel
may take them in any precision and order (see Comparison). There is no mutable state; `n_tokens` is the only varying
axis.

## Reference

`reference.py` computes `Gemma3nTextMLP.forward` with `_gaussian_topk` in float64 from the bfloat16 inputs, 4096
tokens at a time, with no intermediate rounding. Checked against Transformers' `Gemma3nTextMLP` (layer 0) run in
float64 with the task's weights: a float64 module keeps the float32 `icdf`, 1.6448536, as its multiplier (a bfloat16
module casts it to 1.6484375), and with that multiplier `reference.py` matches it to within 1.8e-15 of the largest
output on every scored draw.

## Baseline

`baseline/kernel.py` is `Gemma3nTextMLP.forward` and `_gaussian_topk` of the pinned file as functions of the input and
the three weights (source and changes in `task.yaml`): `nn.Linear` calls as `F.linear`, `ACT2FN["gelu_pytorch_tanh"]`
as `F.gelu(..., approximate="tanh")`, and the float32 sparsity target filled on the device with `torch.full` (the
module's `torch.tensor` copies from the host, which CUDA-graph capture rejects; the value is the same). It runs the
three projections as bfloat16 GEMMs with float32 accumulation and the cutoff, GELU and the product as bfloat16
elementwise kernels. Its output is bitwise that of the bfloat16 module given `gate_proj.weight` and `up_proj.weight` as
the two halves of `w_up` and `down_proj.weight` as the transposed view of `w_down`, and bitwise reproducible, on every
scored draw. No production kernel computes this block with its cutoff, so the port is the baseline and **the score is
the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.134 ms |
| 512 | 0.219 ms |
| 2048 | 0.529 ms |
| 4093 | 0.952 ms |
| 8192 | 1.73 ms |
| 16384 | 3.53 ms |
| 32768 | 6.98 ms |

## Workloads

`n_tokens` is a training micro-batch of Gemma 3n E4B's language model on one device, batch x sequence length
flattened (batch 1-64, sequence 128-8192), from 128 to 32768 tokens; the MLP treats every token alone. The 46
cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 39 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 512 above 4096 tokens; sizes
  one short of a multiple of 16, 32, 64 and 128 just above 128; tails of more than half a 128- and a 256-token tile in
  every factor-of-4 span; 19 and 17 past a multiple of 2048 (2067 and 30737); and 32513, 32515 and 32767 tokens, whose
  last 64-, 128- and 256-row tiles hold 1, 3 and 63, 127 or 255 rows.
- Two of them, 276 and 24578 tokens (suffix `_skewed`), add skewed tokens (see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the 92 scored draws.

- `x`, standing for the pre-feedforward RMS norm's output: normal plus a mean direction shared by every token (0.3
  times a normal vector), each channel scaled by `exp(0.8 z)` (z standard normal), 4 random outlier channels at 32
  times the median scale, the scales normalized to unit mean square. One token in 1024 (at least one per case) is a
  massive-activation token: its first outlier channel holds +-3072 to +-12288 (log-uniform).
- `w_up` and `w_down`: normal with standard deviation 0.02, the config's `initializer_range` (the checkpoint's license
  does not allow reading its statistics), so `gate` and `up` have a standard deviation of about 0.95 over a token's
  units. Every gate row also gets 0.4 times one random unit direction outside the outlier channels, so a token's gates
  share a mean that varies from token to token. A random 16 of the 16384 gate rows are 12 times larger, and their rows
  of `w_down` 0.1 times the others.
- The cutoff keeps a median of 3.8 to 4.2% of a token's units per draw. Every draw has values of `a` past 10.1, where a
  tanh written as `(exp(2z) - 1) / (exp(2z) + 1)` overflows float32 (730 or more), and between 3 and 5 (129 or more);
  in the massive-activation tokens the largest `a` of a draw is 770 to 8641, and `gelu_tanh(a) * up` passes 65504,
  the float16 maximum, in 90 of the 92 draws.
- `_skewed` cases: three disjoint groups of 10, 15 and 20% of the units get 0.5 times a direction of their own in
  their gate rows, and one token in 16 is made 0.4, 0.56 or 0.88 of its norm along one group's direction, so that it
  keeps about its whole group: up to 3278 units, where other tokens keep at most 841.
- Last, a token whose module cutoff changes when its gates' mean or standard deviation moves by up to 1e-4 of their
  standard deviation (in float64 from the bfloat16 gates) is scaled by 1 + u, u uniform in [-0.02, 0.02], until none
  is left, so that the cutoff's bfloat16 rounding is not a near-tie (3.0 to 7.0% of a draw's tokens).

## Comparison

`out` uses `baseline_relative` with `k = 7` and `max_violation_fraction = 8e-6` (2 elements at 128 tokens, 536, about
a quarter of one 2048-element token row, at 32768). The baseline rounds `gate`, `up`, the cutoff's four steps, `a`,
GELU, its product with `up` and `out` to bfloat16 (SQNR against the bf16-rounded reference 34.9 to 43.4 dB over the
scored draws), so a correct implementation that rounds at other points has errors of the same size at other elements,
and the default `k = 2` with no violation rejects it. The bound is set by one rule: `k` is the smallest integer at
which a fraction of at most about 2e-5 keeps every measured correct implementation within the bound on every draw with
its errors doubled (at most half of the admitted elements exceed `k`, and no other element needs more than `k / 2`),
and the fraction admits less than one token row of the largest case, so that a token row zeroed or scaled by 0.8 fails
at every size. Measured on both scored draws of every case and 1225 fresh draws (128 to 32768 tokens), with
implementations that keep the cutoff in float32 (a fused epilogue rounding `gelu_tanh(a) * up` once, from bfloat16 or
float32 projections; float32 throughout), that round where the module rounds with the statistics summed in other
orders and precisions, with other GEMM kernels, the stacked gate and up product or float32 partial sums for the down
product: no element exceeds `k`, and at most 8 elements of a draw need more than `k / 2`, never more than half of
those the fraction admits. One kind is left out:
the module's bfloat16 cutoff steps taken from the statistics of an unrounded float32 gate can round the mean one
bfloat16 step from the module's in a token, which moves that token's active units together; it fails 11 of the 1225
fresh draws (128 to 2048 tokens, 3 to 39 elements past the bound) and passes every scored draw.
