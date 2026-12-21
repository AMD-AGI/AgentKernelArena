# Fused gated bf16 feed-forward block (Gemma 3 27B's and Gemma 4 31B's GELU-tanh MLP), hidden 5376, intermediate 21504

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `gemma_3_27b` (`google/gemma-3-27b-it` at revision
  `005ad3404e59d6023443cb575daa05336842228a`) and `gemma_4_31b` (`google/gemma-4-31B-it` at revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`): both `config.json`s (`text_config`) give `hidden_size` 5376 and
  `intermediate_size` 21504, and GELU's tanh form ("gelu_pytorch_tanh", set in Gemma 4's, the class default in Gemma
  3's).
- Blocks `Gemma3MLP` (`src/transformers/models/gemma3/modeling_gemma3.py` lines 120-133) and `Gemma4TextMLP`
  (`src/transformers/models/gemma4/modeling_gemma4.py` lines 1060-1076) of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, the language models' `model.layers.*.mlp`: the same code with the same
  constants. In training each decoder layer applies the block to the output of `pre_feedforward_layernorm`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the block holds 50.3% of Gemma 3 27B's and 38.5%
  of Gemma 4 31B's training floor, 66.6% of it in the backward.

## Interface

```text
gate = x @ w_up[:21504]^T       x [n_tokens, 5376], w_up [43008, 5376]: gate_proj.weight over up_proj.weight
up   = x @ w_up[21504:]^T
out  = (gelu_tanh(gate) * up) @ w_down           w_down [21504, 5376], out [n_tokens, 5376]
gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
```

All tensors are bfloat16. The activation is GELU's tanh approximation (Transformers' "gelu_pytorch_tanh",
`F.gelu(..., approximate="tanh")`), not the erf form: the form is part of the contract. `w_up` stacks the module's two
weights; `w_down` is the transpose of `down_proj.weight`. There is no mutable state; `n_tokens` is the only varying
axis.

## Reference

`reference.py` computes the module's forward (`Gemma4TextMLP.forward`, lines 1074-1076) in float64 from the bfloat16
inputs, with `gelu_tanh` written out in its tanh form and no intermediate rounding, 8192 tokens at a time. Checked
against Transformers' `Gemma3MLP` and `Gemma4TextMLP` built from the two configs and run in float64 with the task's
weights: within 1.2e-15 of the largest output on both scored draws of every case.

## Baseline

`baseline/kernel.py` is `Gemma4TextMLP.forward` of the pinned Transformers file (`Gemma3MLP.forward` is the same code)
as a function of the input and the three weights (source and changes in `task.yaml`). It is bitwise equal to both
bfloat16 modules given `gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and `down_proj.weight` as the
transposed view of `w_down`, and bitwise repeatable. It runs what a training step runs for this block: the gate, up and
down projections as bfloat16 GEMMs with float32 accumulation, and GELU and the product as elementwise kernels, each
rounding its result to bfloat16. `run()` copies the result into the preallocated output.

The operator's production kernel, AITER's fused `ff_a16w16_fused_gated` Triton kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`), is a decode kernel: its wrapper warns above 64 rows that the unfused GEMMs
are faster, and it adds its partial products into the output with bfloat16 atomics. At these training sizes the eager
module is therefore the baseline, and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.180 ms |
| 512 | 0.342 ms |
| 2048 | 1.17 ms |
| 4093 | 2.29 ms |
| 8192 | 4.46 ms |
| 16384 | 8.91 ms |
| 32768 | 17.5 ms |

## Workloads

`n_tokens` is a training micro-batch of either model on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 46 cases:

- Seven performance cases (also checked): 128, 512, 2048, 4093 (the inventory point), 8192, 16384 and 32768 tokens.
- 39 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 512; sizes one past 128 and
  4096 and 5 past 8192, one short of a multiple of 16, 31 past a multiple of 2048 (2079 and 30751), and tails of more
  than half a 128- and a 256-token tile. At the largest sizes the token count ends 1, 3, 31 and 255 rows past a multiple
  of 256 (32513, 32515, 30751 and 32767), so that the last 64-, 128- or 256-row tile of a long input holds 1, 3, 31, 63,
  127 or 255 rows.
- Two of them, 2058 and 24678 tokens (suffix `_cold`), hold no massive-activation token (see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x`, standing for the pre-feedforward RMS norm's output: normal plus a mean direction shared by every token (0.3 times
  a normal vector), each channel scaled by `exp(0.8 z)` (z standard normal) and 4 random outlier channels set to 32
  times the median scale, the scales normalized to unit mean square.
- Massive-activation tokens: one token in 1024 (at least one per case) carries +-4096 to +-16384 (log-uniform, random
  sign) in the first outlier channel, as trained language models carry a few such tokens and Gemma 4's trained
  `pre_feedforward_layernorm` weights reach the hundreds. Their gated intermediate `h` passes 65504, the float16
  maximum, in every draw that has them (5 to 11072 elements per draw). The `_cold` cases draw the same random numbers
  but leave these tokens ordinary, so that the ordinary rows carry the output's energy and its mean error.
- `w_up`: normal with standard deviation 1/sqrt(5376), each row scaled by `exp(0.15 z)`, so `gate` and `up` have about
  unit variance. A random 1/512 of the gate rows (42 of 21504) are 32 times larger: outside the massive-activation
  tokens their gates pass +-88.7 in every draw (largest |gate| 121.4 to 294.8 per draw), so GELU is exercised deep in
  both saturated tails, past the |gate| of 10.1 where a tanh written with `exp(2 z)` overflows float32. 256 other gate
  rows, drawn last, are near-dead units: 0.3 times an ordinary row minus a multiple of the mean direction of `x` (both
  without the outlier channels), so that their gates sit near -3.5 for every token (mean -3.57 to -3.44 per draw), in
  GELU's near negative tail.
- `w_down`: normal with standard deviation 1/sqrt(21504), each row scaled by `exp(0.2 z)`; the 42 large units' rows are
  4 times smaller.

The row spreads follow per-tensor statistics of Gemma 4 31B's trained checkpoint (Apache-2.0) at the pinned revision,
read by byte range from the safetensors for layers 0, 5, 20, 35 and 59: standard deviations of the log row RMS of 0.11
to 0.18 for `gate_proj` and 0.09 to 0.18 for `up_proj`, and of the log column RMS of `down_proj` 0.09 to 0.27. The large
and near-dead units, the outlier channels and the activations are synthetic; the weights' overall scale is normalized to
unit-variance projections. Gemma 3 27B's checkpoint (Gemma license) was not read. No weight values are in the task.

## Comparison

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 1e-5` (6 elements at 128 tokens, 1761, a third
of one 5376-element token row, at 32768). The baseline rounds `gate`, `up`, `gelu_tanh(gate)`, their product and `out`
to bfloat16 and is bitwise repeatable; its SQNR against the bf16-rounded reference is 45.6 to 50.5 dB over the 92 scored
and 2598 other draws. A correct kernel may round at fewer or other points, so its errors fall on other elements than the
baseline's, and `k = 2` with no violation rejects it. Implementations of that kind ran on every draw: fused epilogues
that apply GELU and the product in float32 to the bfloat16 `gate` and `up` and round `h` once (with the tanh written
either way, and with the down projection summed as float32 partials), `gate` and `up` kept in float32, every step in
float32, and the module's roundings with other GEMM kernels or float32 accumulation of the down projection. The fused
epilogues need the most: `k` = 3.947 to have no violation. The bound holds two margins for all of them on every draw: at
most half of the admitted elements exceed `k` (none does), and outside the admitted elements none needs more than
`k / 2` (2.86 at most), so the elementwise check would still pass every one of them with its errors doubled. `k = 6` is
the smallest integer at which a fraction of at most 2e-5 gives these margins (`k = 5` needs 4.08e-5). Summing the down
projection from 168 bfloat16 partial products of 128 units each, added into a bfloat16 output as that AITER kernel's
atomics add them, fails the bound on every scored draw: it exceeds `k = 6` on 6.1 to 7.0% of a draw's elements.
