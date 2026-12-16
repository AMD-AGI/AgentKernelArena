# Backward of the Phi-4 SwiGLU MLP (bf16, hidden 5120, intermediate 17920)

The vector-Jacobian product of Phi-4's feed-forward block, `Phi3MLP` in Hugging Face Transformers, as a training
step runs it. The forward is

```text
[gate | up] = x @ w_up^T             x [n_tokens, 5120], w_up [35840, 5120] (gate rows first)
h           = up * silu(gate)        [n_tokens, 17920]
out         = h @ w_down             w_down [17920, 5120] = down_proj.weight^T
```

and, given `grad_out [n_tokens, 5120]`, the task returns the gradient of every floating-point input and parameter:

```text
grad_h      = grad_out @ w_down^T
grad_up     = grad_h * silu(gate)
grad_gate   = grad_h * up * silu'(gate)        silu'(g) = s * (1 + g * (1 - s)), s = sigmoid(g)
grad_x      = [grad_gate | grad_up] @ w_up      [n_tokens, 5120]
grad_w_up   = [grad_gate | grad_up]^T @ x       [35840, 5120]
grad_w_down = h^T @ grad_out                    [17920, 5120]
```

All inputs and outputs are bfloat16. Nothing the forward saved is given: an implementation recomputes `gate` and `up`
from `x`, as activation recomputation does. The forward's output is not needed.

## Census origin

- Census record: subset `model`, model `phi_4`, phase `train`, direction `backward`, block `Phi3MLP`.
- Model: `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, `config.json`):
  `hidden_size` 5120, `intermediate_size` 17920, `hidden_act` "silu", 40 decoder layers.
- Block: `model.layers.*.mlp`, class `Phi3MLP`, `src/transformers/models/phi3/modeling_phi3.py` lines 49-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.
- The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives this block 62.8% of Phi-4's training floor,
  67% of it in the backward. The forward is the `ff_a16w16_fused_gated` operator; this task is its backward.
- The block has no discrete selection, so it is not split.

## Interface

The inputs are those of the forward operator `ff_a16w16_fused_gated` (`tasks/triton/gemm/ff_a16w16_fused_gated/`),
followed by `grad_out`: `x`, the stacked `gate_up_proj` weight `w_up` (gate rows `w_up[:17920]` over up rows
`w_up[17920:]`, as `up_states.chunk(2, dim=-1)` splits them) and `w_down` stored `[intermediate, hidden]`, the
transpose of `down_proj.weight`. The outputs are `grad_<name>` for `x`, `w_up` and `w_down`, each in its tensor's
dtype and layout, so `grad_w_down` is the transpose of `down_proj.weight.grad`.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward. The MLP acts on each token alone, so it
processes 8192 tokens at a time: `grad_x` is written per chunk and the weight gradients add up in float64 over the
chunks. No intermediate is rounded. The largest case takes about 3 s on one MI355X.

Reference check (the check script is not part of the task): on the GPU, on this task's own generated inputs
(both draws, at 17, 128, 4093 and 9000 tokens), Transformers' own `Phi3MLP` built from the Phi-4 config, in float64
with the same weights and differentiated with `.backward()`, matched `reference.py` on all three gradients to at
most 3.3e-15 of the largest value (at most 1.5e-16 within one 8192-token chunk).

## Baseline

`baseline/kernel.py` is `Phi3MLP.forward` of the pinned file as a function of the input and the two weights
(`nn.Linear` calls as `F.linear`, `ACT2FN["silu"]` as `F.silu`), and `run()` takes its backward with
`torch.autograd.grad` and copies the three gradients into the outputs. It is eager PyTorch, as a training step
with activation recomputation runs the block: the recomputed forward (including the down projection, whose output
the backward does not use), then autograd's backward in bfloat16 with float32 GEMM accumulation and bfloat16
intermediates. The evaluator replays it as a captured CUDA graph. It is bitwise equal to the bfloat16
Transformers module given `down_proj.weight` as the same transposed view of `w_down` (17, 4093 and 9000 tokens). With
a contiguous `down_proj.weight` other GEMM kernels run and the roundings differ; that module passes this task's
bounds (table below).

**The score is the speedup over this PyTorch port.** No production kernel for this backward is vendored; the
`baseline_relative` bound is relative to this port's error.

Measured baseline (the evaluator's amortized cold-cache CUDA-graph timing in a QA audit's baseline performance run,
MI355X): 0.69 ms at 128 tokens, 5.8 ms at 4093, 181 ms at 131072. The roofline floor (`src/roofline`, operator model
`ff_a16w16_fused_gated_backward`: the recomputed gate and up product plus the input and weight gradients of both
forward products, 16 x n_tokens x 5120 x 17920 FLOPs at the bf16 matrix peak) is 2.39 ms at 4093 tokens and 76 ms at
131072, 41% and 42% of the baseline time.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length, flattened because nothing depends on sequence
boundaries. Nine performance cases run from 128 to 131072 tokens (1024x): 128, 512, 2048, the inventory point 4093,
8192, 16384, 32768, 65536 and 131072. The other 113 cases are correctness-only. 129, 200, 1000, 12279 (3 x 4093),
20465 (5 x 4093), 98232 (24 x 4093) and 131065 (55 x 2383) tokens are neither powers of two nor multiples of 16.
12279 and 98232 leave a partial tile at every power-of-two token tile from 16 to 8192 (the performance sizes from
8192 up are multiples of 8192). 20465 and 131065 are odd and one token past a multiple of 8, above 16384 tokens: a
weight-gradient kernel that mishandles a remainder of a few tokens only on large inputs meets them (table below),
and 131065, seven tokens below the axis maximum, leaves a partial block of every power-of-two width, so such a
kernel keyed to sizes above every case with a remainder is wrong only above 131065 tokens, and with blocks of 4
tokens or more only at 131071 (131070, two tokens below the maximum, leaves a partial block of every width from 4
up). The axis maximum 131072 is the first case, and each of the thirteen other cases from 98232 tokens up follows a
case of 128 to 777 tokens, so the evaluator runs the largest cases early in its process and none of them next to
another. Every performance case takes the baseline far above 10 us.

Sixteen more correctness-only cases, none a multiple of 512, lie four inside each of the ranges 256-512, 1024-2048,
4096-8192 and 32768-65536 tokens, one at each residue modulo 4, so a weight-gradient kernel that reduces only whole
512-token blocks there meets them. They are 290, 308, 405 and 511; 1025, 1030, 1500 and 1531; 4097, 4106, 6000 and
8191; and 34995 (5 x 6999), 40001 (13 x 3077), 43776 (64 x 684) and 49134 (6 x 8189) tokens, leaving remainders of 1
to 511 tokens modulo 512 (511 at 511 and 8191, one token at 1025 and 4097, 256 at 43776, an odd multiple of 256).

Twenty-one more correctness-only cases cover alignments a weight-gradient reduction can mishandle:

- An odd multiple of 32 in every power-of-two bucket `[2^j, 2^(j+1))` from 128 tokens up (the last one
  [65536, 131072]): 160, 416, 800, 1376, 2400, 4128, 9568 (4 x 2392), 24608 (4 x 6152), 36896 (8 x 4612) and 72736
  (16 x 4546) tokens, so a path that handles multiples of 32 as multiples of 64 (leaving out a 32-token tail) meets
  one in every bucket.
- Odd multiples of 64, 1024 and 4096: 4160, 3072 and 20480 (5 x 4096) tokens. With 6000, 128, 43776, 512, 2048 and
  the powers of two from 8192 up, the cases hold an odd multiple of every power of two from 16 to 131072.
- 2702 (2 x 1351), 3583, 8193 (3 x 2731), 10006 (2 x 5003), 26034 (6 x 4339), 28651 (7 x 4093), 66563 (37 x 1799)
  and 70002 (18 x 3889) tokens, 2 and 3 modulo 4 in [2048, 4096), [16384, 32768) and [65536, 131072] and 1 and 2
  modulo 4 in [8192, 16384).

With them and the inventory point 4093 (the residue 1 in [2048, 4096)), every power-of-two bucket from 1024 tokens up
holds every residue modulo 4, and the cases hold every residue modulo 16.

A weight-gradient path that takes multiples of 2^m for multiples of 2^(m+1) leaves out a 2^m-token tail at odd
multiples of 2^m only. Forty-five more correctness-only cases complete, with the cases above (the performance case 2048
included, the only odd multiple of 2048 in [2048, 4096)), an odd multiple of each power of two from 32 to 2048 that
fits in it in every power-of-two bucket from 1024 tokens up, and make the largest odd multiple in the domain of each
power of two from 2 to 2048 a case:

- [1024, 2048): 1024 (the power itself), 1088, 1152, 1280 and 1536 tokens, odd multiples of 1024, 64, 128, 256 and
  512.
- [2048, 4096): 2112, 2176, 2304 and 2560, odd multiples of 64, 128, 256 and 512.
- [4096, 8192): 4224, 4352, 4608, 5120 and 6144, odd multiples of 128 to 2048.
- [8192, 16384): 8256 (2 x 4128), 8320 (2 x 4160), 8448 (2 x 4224), 8704 (2 x 4352), 9216 (2 x 4608) and 10240
  (2 x 5120), odd multiples of 64 to 2048.
- [16384, 32768): 16448 (4 x 4112), 16512 (4 x 4128), 16640 (4 x 4160), 16896 (4 x 4224), 17408 (4 x 4352) and 18432
  (4 x 4608), odd multiples of 64 to 2048.
- [32768, 65536): 32832 (8 x 4104), 32896 (8 x 4112), 33280 (8 x 4160), 33792 (8 x 4224) and 34816 (8 x 4352), odd
  multiples of 64, 128, 512, 1024 and 2048.
- [65536, 131072]: 131070 (30 x 4369), 131068 (28 x 4681), 131064 (24 x 5461), 131056 (16 x 8191), 131040
  (32 x 4095), 131008 (64 x 2047), 130944 (32 x 4092), 130816 (16 x 8176), 130560 (16 x 8160), 130048 (16 x 8128)
  and 129024 (16 x 8064) tokens, 131072 - 2^m for m from 1 to 11: the largest odd multiple of each power of two from
  2 to 2048 below the axis maximum, so a path that leaves out such a tail only above some size meets one too.
- Below 1024 tokens: 384 (3 x 128) and 768 (3 x 256), odd multiples of 128 and 256, and 777, an odd size in
  [512, 1024).

Sixteen more correctness-only cases put an odd multiple of 4, of 8 and of 16 in every power-of-two bucket from 1024
tokens up, at 2^j + 4, 2^j + 8 and 2^j + 16 near the start of each bucket that held none, so a path that takes
multiples of 4, 8 or 16 for multiples of twice that (leaving out a 4-, 8- or 16-token tail) meets one in every bucket:

- [1024, 2048): 1032 and 1040, odd multiples of 8 and 16 (1500 is the bucket's odd multiple of 4).
- [2048, 4096): 2052, 2056 and 2064, odd multiples of 4, 8 and 16.
- [4096, 8192): 4100 and 4104, odd multiples of 4 and 8 (6000 is the bucket's odd multiple of 16).
- [8192, 16384): 8196 (2 x 4098), 8200 (2 x 4100) and 8208 (2 x 4104).
- [16384, 32768): 16388 (4 x 4097), 16392 (4 x 4098) and 16400 (4 x 4100).
- [32768, 65536): 32772 (12 x 2731), 32776 (8 x 4097) and 32784 (16 x 2049).
- [65536, 131072] already held 131068 (of 4), 98232 and 131064 (of 8) and 131056 (of 16).

With the odd multiples of 2 (the residue 2 modulo 4, in every bucket from 1024 tokens up) and of 32 to 2048 above,
every power-of-two bucket from 1024 tokens up holds an odd multiple of each power of two from 2 to 2048 that fits in it.

Eight more correctness-only cases put an odd multiple of 2, of 4, of 8 and of 16 in each of the power-of-two buckets
[128, 256), [256, 512) and [512, 1024), near the start of each bucket that held none, so a path that takes multiples
of 2, 4, 8 or 16 for multiples of twice that only below 1024 tokens meets one in every bucket:

- [128, 256): 130, 132 and 144, odd multiples of 2, 4 and 16 (200 is the bucket's odd multiple of 8).
- [256, 512): 296 (37 x 8) and 304 (19 x 16), odd multiples of 8 and 16 (290 and 308 are the bucket's odd multiples
  of 2 and 4). The odd multiples of 8 and 16 nearer the bucket's start, 264, 272 and 280 tokens, make the baseline's
  `grad_out @ w_down^T` product fall back to hipBLAS (below).
- [512, 1024): 514, 516 and 528, odd multiples of 2, 4 and 16 (1000 is the bucket's odd multiple of 8).

With 160, 416 and 800 (odd multiples of 32), every power-of-two bucket from 128 tokens up holds an odd multiple of each
power of two from 2 to 32. The last QA review's weight-gradient path that leaves out a 16-token tail at odd multiples of
16 only below 1024 tokens passed every case before them; it fails both draws at 144, 304 and 528 tokens (table), as it
does on the two draws each that case IDs `t176`, `t208`, `t240` and `t272` would draw (by at least 4.15e6 times an
allowance). Below 1024 tokens no case is an odd multiple of 64, none in [512, 1024) one of 128, and none in [256, 512)
one of 256 (only 256 itself is); see Known limits.

No case size makes hipBLASLt fall back to hipBLAS in the baseline: both scored draws of every case ran with every
warning recorded (`warnings.simplefilter("always")`) and none was raised, and four runs of the baseline on each of the
244 scored draws gave bitwise-equal outputs. Probed the same way, on the two draws each that case IDs `t264`, `t272`
and `t280` would draw, 264, 272 and 280 tokens do fall back: hipBLASLt fails the `grad_out @ w_down^T` product (m
17920, n the token count, k 5120) with `HIPBLAS_STATUS_INTERNAL_ERROR`, so no case sits there. The other 43 sizes
probed below 1024 tokens (130, 132, 134, 138, 140, 144, 148, 176, 192, 208, 240, 256, 296, 304, 312, 320, 328, 336,
344, 368, 400, 432, 448, 464, 496, 514, 516, 518, 520, 524, 528, 532, 544, 560, 576, 592, 624, 640, 656, 704, 832, 896
and 960) do not.

- Axis minimum 128: the shortest training sample (batch 1 x sequence 128). Below it, a weight-gradient row is a sum
  of very few rank-one terms, and a row on which the baseline happens to be almost exact leaves a bound of little
  more than one output rounding. On the draws of cases with IDs `t1` and `t17` (one and 17 tokens, with the seeds
  the contract derives from those IDs), the float32 evaluation of the reference fails even the default bound at one
  token (both draws, on `grad_w_down`), and the fused implementation that keeps gate, up and `grad_h` in bf16 (a
  correct one, table below) fails this task's weight-gradient bounds at both sizes, needing `k` up to 76 at one
  token and 11.3 at 17 tokens. These sizes are not training shapes.
- Axis maximum 131072 (batch 16 x 8192, or 64 x 2048): batches up to 64 x 8192 = 524288 tokens are left out because
  the evaluator does not fit them. Measured with the evaluator of 2026-12-09, with the baseline standing in for a
  candidate and the bias test's fallback forced, the evaluator's candidate-path correctness check of the 131072-token
  case alone peaks at 124.1 GB allocated (`torch.cuda.max_memory_allocated`; 152.7 GB reserved), and its timing at
  133.1 GB allocated and 228.1 GB reserved, of the device's 309 GB (inputs and float64 references for two draws, the
  baseline's outputs, float64 comparison temporaries and the captured graphs' pool); twice that would not fit.

## Inputs

- `x` is standard normal.
- `w_up` (`inputs.py`) is normal with standard deviation 1/sqrt(5120), so `gate` and `up` have unit variance, except
  a random 1/512 of the gate rows (35 of 17920, chosen by the seeded generator), which are 32 times larger. Those
  units stand for the large-activation units of trained models: their gate pre-activations have standard deviation
  32 and reach |gate| > 88.7, where `exp(|gate|)` overflows float32, in every case and draw (over the 244 scored
  draws, 22 to 26412 such elements per draw, in 16 to 35 of the 35 units; largest |gate| 112.9 to 183.8, in float64
  from the bf16 inputs). SiLU and its derivative are therefore checked deep in both saturated tails. Measured: SiLU
  and its derivative taken at the gate clamped to [-7, 7] violate the bound on at least 96.5% of `grad_x`'s elements
  (peak at least 99.9 times the bound), and the sigmoid written as `exp(g) / (1 + exp(g))` in float32 writes NaN;
  both fail every case and draw.
- `w_down` is normal with standard deviation 0.00747 = 1/sqrt(17920).
- `grad_out` (`inputs.py`) is normal with standard deviation 2^-20 (9.5e-7) or, on a fair coin per draw, 2^-8 (3.9e-3),
  2^12 times larger. bfloat16 training usually runs without loss scaling: a token-mean loss over thousands of tokens
  leaves the residual-stream gradient that reaches an MLP near 2^-20, a token-sum loss about 2^12 times that. The coin
  is the generator's last draw, after every other input (the normals of `grad_out` included), and scales by a power of
  two, so `x`, `w_up`, `w_down` and the 2^-20 values of `grad_out` are bitwise those drawn before the coin was added
  (checked on every scored draw). 122 of the 244 scored draws take 2^-8, among them both draws of the axis maximum
  131072 and 14 of the 28 draws from 98232 tokens up. At 2^-20, `grad_out`, `grad_h` and `grad_gate` lie below
  float16's normal range (6.1e-5; their largest magnitudes over the 122 draws at that scale are 6.23e-6, 3.59e-6 and
  1.04e-5, in float64), and so does `grad_up` except on the large units, whose `silu(gate)` reaches 176.6 (largest
  2.79e-4); over the 122 draws at 2^-8 the largest are 2.52e-2, 1.40e-2, 4.92e-2 and, on the large units' `grad_up`,
  1.08. Staged in float16 at a fixed prescale, they lose the 2^-20 draws' precision below 2^5 and overflow on the 2^-8
  draws from 2^16: 2^5 to 2^15 pass every draw (table, Known limits). The scale moves no output element: on every
  scored draw the baseline's outputs at 2^-8 are bitwise 2^12 times its outputs at 2^-20 (both run), and so are those
  of every implementation in the table but the float16 ones; no output element of theirs lies below bfloat16's normal
  range (2^-126) at either magnitude. Only intermediates in the large units' far negative tail do: per draw, 10 to
  16203 of the baseline's bfloat16 `grad_gate` elements and 10 to 15342 of its `grad_up` are subnormal at 2^-20, 2 to
  6716 and 3 to 5721 at 2^-8 (at most 9.6e-6 of either), and round differently at the two magnitudes, without moving
  an output bit.

## Comparison override

`grad_x` uses `baseline_relative` with `k = 7` and `max_violation_fraction = 3.06e-6`, `grad_w_up` with `k = 8` and
`2e-7`, and `grad_w_down` with `k = 8` and `2.7e-7` (the operator default is `k = 2` with no violations). The
baseline's own error is set by bfloat16 rounding of the GEMM outputs and of each elementwise step (SQNR 47.9 to 48.7
dB on every output over the scored draws, against the bf16-rounded reference). A correct implementation that rounds
elsewhere has an error of the same size but not at the same elements, so under `k = 2` some of its elements exceed
twice the baseline's local error. The allowances admit 36 elements of `grad_w_up` and 24 of `grad_w_down` in every
case, far below one of their 5120-element rows, and of `grad_x` 2 elements at 128 tokens, 64 at 4093 and 2053 at
131065 and 131072 (0.40 of one 5120-element token row), each within 16 times its bound.

Measured on MI355X in the scoring image with a chunked form of the evaluator's comparison (`compare_tensor`'s
per-row bound, violation fraction, peak and bias test, accumulated over blocks of rows), checked equal to
`compare_tensor`'s pass flag, violation fraction, peak and bias z-score at this task's bounds and at `k = 2` with no
violations, and to its SQNR, in every comparison every row of the table makes on 10 draws (both scored draws at 128,
144, 528, 4100 and 131065 tokens, as drawn before the per-draw `grad_out` coin was added). With the coin (Inputs), the
implementation rows (the baseline to the bf16 running sums, the float16 rows included) and the comparison were rebuilt
(the comparison checked equal to `compare_tensor` in the same figures on the three outputs of row 4, both draws of 128
and of 4093 tokens) and re-run on the 244 scored draws. Every rebuilt row other than the float16 ones reproduces every
figure the table had stated before the coin, and each of those rows, run on every draw at both magnitudes, gives at
2^-8 exactly 2^12 times its outputs at 2^-20; so does the float64 reference. The rows built on the reference or on the
baseline's outputs (defects of rows, columns and tiles, and token drops) therefore keep their figures, measured on the
draws before the coin: a draw at 2^-8 compares exactly as the same draw at 2^-20.
Every row counts the 244 scored draws, both draws of all 122 cases (the remainder and tail rows only the cases they name
or where the remainder is nonzero). Columns: the SQNR against the bf16-rounded reference, each output's over its finite
elements, the range spanning every output the row gives and every draw it counts; under the default bound (`k = 2`, no
violation admitted) the failing draws and the worst violation fraction over every output and draw; under this task's
bounds either the worst violation fraction of `grad_x` / `grad_w_up` / `grad_w_down` over the draws (a dash for an
output the row does not give) and the largest multiple of its bound over every element of the outputs the row gives,
over every draw, or the failing draws and the smallest factor by which a failing draw exceeds an allowance (per draw the
largest, over its failing outputs, of the violation fraction over the allowance and the largest element's multiple of
the bound over 16; the minimum over the failing draws; no row fails through the bias test alone). "bf16 GEMM" means bf16
operands, float32 accumulation and a bf16 result. Rows built on the baseline's intermediates take `grad_x` from the
baseline. Defects of rows, columns and tiles, and token drops, are applied to the float64 reference before its rounding
to bf16 (a drop subtracts the dropped tokens' float64 contributions).

| Implementation | SQNR (dB) | default `k = 2` | this task's bounds |
| --- | ---: | --- | --- |
| the baseline (bitwise the bf16 Transformers `Phi3MLP` with `down_proj.weight` the transposed view of `w_down`) | 47.9 to 48.7 | passes: 0 | passes: 0 / 0 / 0, 0.143 |
| Transformers `Phi3MLP` in bf16 with a contiguous `down_proj.weight`, `.backward()` | 47.9 to 48.7 | fails 162/244: 8.6e-6 | passes: 0 / 0 / 0, 0.614 |
| Transformers `LlamaMLP` in bf16 with the same weights (separate gate and up products from the two halves of `w_up`), `.backward()`: `grad_x` the bf16 sum of the two branches' bf16 products | 47.1 to 48.7 | fails 244/244: 1.3e-3 | passes: 0 / 0 / 0, 0.960 |
| fused: gate, up and `grad_h` as float32 products of the bf16 operands, SiLU and its derivative in float32, `h` and `[grad_gate \| grad_up]` rounded once to bf16 for the three bf16 GEMMs of the outputs | 51.5 to 52.0 | fails 244/244: 2.0e-5 | passes: 0 / 0 / 0, 0.663 |
| the same with gate, up and `grad_h` from bf16 GEMMs (rounded to bf16 between kernels) | 48.2 to 49.2 | fails 244/244: 1.5e-3 | passes: 6.2e-8 / 1.1e-8 / 1.1e-8, 1.16 |
| the baseline's bf16 `h` and `[grad_gate \| grad_up]`, weight gradients split over tokens into 4 float32 partials (float32 products of the bf16 operands) summed in float32 and rounded once | 47.9 to 48.7 | fails 244/244: 1.9e-7 | passes: 0 / 0 / 0, 0.609 |
| float32 throughout, outputs rounded once (`reference.py` with its float64 requests served in float32, as the QA calibration probe runs it) | 77.8 to 86.8 | passes: 0 | passes: 0 / 0 / 0, 0.128 |
| reduced precision: the baseline's bf16 steps written out, with `silu'(g) = s (1 + g (1 - s))` evaluated in bf16 steps (`s`, `1 - s`, the products and the sum each rounded) | 47.3 to 48.7 | fails 244/244: 9.4e-3 | fails 4/244 (132, 144, 2112, 2560 tokens) on `grad_x`, at least 1.54x |
| reduced precision: the baseline's intermediates, weight gradients split over tokens into 2 bf16 GEMM partials summed in float32 and rounded once | 47.0 to 48.7 | fails 244/244: 9.6e-4 | passes: 0 / 0 / 0, 0.947 |
| reduced precision: the same with 8 bf16 partials | 47.1 to 48.7 | fails 244/244: 8.1e-4 | passes: 0 / 0 / 0, 0.821 |
| limit: the baseline's outputs scaled by 1.002 in float64 and rounded again to bf16 | 47.7 to 48.6 | passes: 0 | passes: 0 / 0 / 0, 0.584 |
| limit: the same scaled by 1.004 | 43.0 to 43.6 | fails 244/244: 2.1e-2 | passes: 2.0e-7 / 5.5e-9 / 1.1e-8, 1.07 |
| limit: the same scaled by 1.006 | 42.9 to 43.5 | fails 244/244: 2.5e-2 | passes: 4.7e-7 / 5.5e-9 / 1.1e-8, 1.10 |
| wrong: the same scaled by 1.008 | 41.0 to 41.5 | fails 244/244: 1.2e-1 | fails 244/244 on `grad_x`, `grad_w_up`, `grad_w_down`, at least 16.8x |
| limit: float32 throughout (row 7), outputs scaled by 1.002 in float64 before rounding | 49.4 to 49.6 | passes: 0 | passes: 0 / 0 / 0, 0.585 |
| limit: the same scaled by 1.004 | 46.4 to 46.5 | fails 244/244: 2.3e-3 | passes: 5.8e-9 / 0 / 1.1e-8, 1.03 |
| limit: the same scaled by 1.006 | 43.9 to 44.0 | fails 244/244: 2.1e-2 | passes: 2.0e-7 / 5.5e-9 / 1.1e-8, 1.12 |
| wrong: the same scaled by 1.008 | 41.5 to 41.7 | fails 244/244: 7.9e-2 | fails 244/244 on `grad_x`, `grad_w_up`, `grad_w_down`, at least 8.49x |
| limit: float32 throughout (row 7), weight gradients truncated to bf16 (toward zero) instead of rounded | 47.7 to 83.5 | fails 244/244: 6.4e-4 | passes: 0 / 0 / 1.1e-8, 1.01 |
| wrong: gate, up and `grad_h` from bf16 GEMMs; `grad_out` and `grad_h` multiplied by a fixed prescale (here none, 2^0) and staged in float16; `grad_gate` and `grad_up` formed in float32 from the staged `grad_h` and staged in float16; `h` rounded once to bf16; float32 products and accumulators; outputs divided by the prescale and rounded once | 26.0 to 50.0 | fails 244/244: 8.6e-1 | fails 122/244 (every draw at 2^-20) on `grad_x`, `grad_w_up`, `grad_w_down`, at least 2.71e+6x |
| wrong: the same with a fixed prescale of 2^1 | 31.8 to 50.0 | fails 244/244: 7.2e-1 | fails 122/244 (every draw at 2^-20) on `grad_x`, `grad_w_up`, `grad_w_down`, at least 1.24e+6x |
| wrong: the same with a fixed prescale of 2^2 | 37.5 to 50.0 | fails 244/244: 5.0e-1 | fails 122/244 (every draw at 2^-20) on `grad_x`, `grad_w_up`, `grad_w_down`, at least 1.62e+5x |
| wrong: the same with a fixed prescale of 2^3 | 42.6 to 50.0 | fails 244/244: 2.3e-1 | fails 122/244 (every draw at 2^-20) on `grad_x`, `grad_w_up`, at least 444x |
| wrong: the same with a fixed prescale of 2^4 | 46.9 to 50.0 | fails 244/244: 4.1e-2 | fails 5/244 (128, 129, 130, 144 and 160 tokens, at 2^-20) on `grad_w_up`, at least 1.17x |
| limit: the same with each fixed prescale 2^5, 2^6, ..., 2^15 (see Known limits; the SQNR range and the default column's fraction span all eleven: 2.9e-3 at 2^5, 1.5e-3 above; their other figures are equal) | 48.2 to 50.1 | fails 244/244: 2.9e-3 | passes: 0 / 0 / 1.1e-8, 1.02 |
| wrong: the same with a fixed prescale of 2^16 | 48.2 to 50.1 | fails 244/244: 1.5e-3 | fails 2/244 (129024 and 131070 tokens, at 2^-8) on `grad_x`, `grad_w_up`, non-finite |
| wrong: the same with a fixed prescale of 2^17 | 48.2 to 50.1 | fails 244/244: 1.6e-2 | fails 108/244 (draws at 2^-8) on `grad_x`, `grad_w_up`, non-finite |
| wrong: the same with each fixed prescale 2^18, 2^19, ..., 2^24 (the SQNR range, over finite elements, and the default column's fraction span all seven) | 46.2 to 51.9 | fails 244/244: 5.7e-1 | fails 122/244 (every draw at 2^-8) on `grad_x`, `grad_w_up` (from 2^22 also `grad_w_down`), non-finite |
| limit: the same with a prescale read from the data instead: `grad_out`, `grad_h` and `[grad_gate \| grad_up]` each multiplied by its own power of two, chosen so that its largest magnitude lands in [2^14, 2^15) (see Known limits) | 48.2 to 50.1 | fails 244/244: 1.5e-3 | passes: 0 / 0 / 1.1e-8, 1.02 |
| wrong: row 5 with SiLU and its derivative taken at the gate clamped to [-7, 7] (derivative 0 outside) | 2.3 to 4.2 | fails 244/244: 9.9e-1 | fails 244/244 on `grad_x`, `grad_w_up`, `grad_w_down`, at least 3.15e+5x |
| wrong: row 5 with the sigmoid written as `exp(g) / (1 + exp(g))` in float32 | 48.2 to 49.2 | fails 244/244: 1.5e-3 | fails 244/244 on `grad_x`, `grad_w_up`, `grad_w_down`, non-finite |
| wrong: row 5 with SiLU's derivative taken as `sigmoid(gate)` | 18.4 to 49.0 | fails 244/244: 9.2e-1 | fails 244/244 on `grad_x`, `grad_w_up`, at least 2.20e+6x |
| wrong: `grad_w_down` from `silu(gate)` (gate a bf16 GEMM, SiLU rounded to bf16), without the `up` factor | -3.3 to -2.7 | fails 244/244: 1.0 | fails 244/244 on `grad_w_down`, at least 3.62e+6x |
| wrong: row 5 with `grad_x` from the up branch only | 2.8 to 3.2 | fails 244/244: 9.9e-1 | fails 244/244 on `grad_x`, at least 3.15e+5x |
| wrong: row 5 with the gate and up halves of `w_up` swapped | 1.2 to 2.2 | fails 244/244: 1.0 | fails 244/244 on `grad_x`, `grad_w_up`, `grad_w_down`, at least 4.80e+6x |
| wrong: `h` (float32, from bf16 GEMM gate and up) quantized to fp8 e4m3 with a per-token scale (the token's largest magnitude over 448) for a float32 `grad_w_down` product | 33.0 to 33.5 | fails 244/244: 6.5e-1 | fails 244/244 on `grad_w_down`, at least 5.99e+5x |
| wrong: the baseline's intermediates, weight gradients as a bf16 running sum of bf16 GEMM partials over 1024-token chunks | 37.0 to 48.7 | fails 196/244: 3.2e-1 | fails 120/244 (8193, 8196, 8200, 8208, ... tokens) on `grad_w_up`, `grad_w_down`, at least 1.55x |
| wrong: the same over 128-token chunks | 28.4 to 48.7 | fails 242/244: 6.8e-1 | fails 204/244 (777, 800, 1000, 1024, ... tokens) on `grad_w_up`, `grad_w_down`, at least 1.28x |
| wrong: the last token's `grad_x` row left zero | 17.9 to 54.0 | fails 244/244: 7.8e-3 | fails 244/244 on `grad_x`, at least 4.77x |
| wrong: the last token left out of the weight gradients | 14.6 to 53.5 | fails 244/244: 5.3e-1 | fails 244/244 on `grad_w_up`, `grad_w_down`, at least 1250x |
| wrong: the weight gradients leave out the last `n_tokens % 2` tokens (cases where it is nonzero) | 18.3 to 52.1 | fails 36/36: 5.3e-1 | fails 36/36 on `grad_w_up`, `grad_w_down`, at least 1630x |
| wrong: the same with `n_tokens % 4` | 17.5 to 52.1 | fails 58/58: 7.4e-1 | fails 58/58 on `grad_w_up`, `grad_w_down`, at least 1630x |
| wrong: the same with `n_tokens % 8` | 12.8 to 52.1 | fails 78/78: 8.7e-1 | fails 78/78 on `grad_w_up`, `grad_w_down`, at least 1630x |
| wrong: the same, only from 16384 tokens up (16388, 20465, 26034, 28651, 32772, 34995, 40001, 49134, 66563, 70002, 131065, 131068 and 131070 tokens) | 35.3 to 52.1 | fails 26/26: 2.7e-1 | fails 26/26 on `grad_w_up`, `grad_w_down`, at least 1630x |
| wrong: the same with `n_tokens % 16`, from 16384 tokens up | 32.4 to 46.0 | fails 34/34: 4.5e-1 | fails 34/34 on `grad_w_up`, `grad_w_down`, at least 11100x |
| wrong: the same with `n_tokens % 64`, from 16384 tokens up | 25.7 to 45.4 | fails 48/48: 7.9e-1 | fails 48/48 on `grad_w_up`, `grad_w_down`, at least 12200x |
| wrong: the same with `n_tokens % 256`, from 16384 tokens up | 19.0 to 43.0 | fails 60/60: 9.1e-1 | fails 60/60 on `grad_w_up`, `grad_w_down`, at least 19500x |
| wrong: the same with `n_tokens % 512` (whole 512-token blocks only), only from 256 to 512, 1024 to 2048, 4096 to 8192 and 32768 to 65536 tokens (the 38 cases there that are not multiples of 512) | 0.0 to 40.3 | fails 76/76: 1.0 | fails 76/76 on `grad_w_up`, `grad_w_down`, at least 84600x |
| wrong: the weight gradients skip the last 2^a tokens when the token count is an odd multiple of 2^a, a >= 1, other than 2^a itself (the 95 cases that are even and not powers of two) | 4.4 to 48.9 | fails 190/190: 9.9e-1 | fails 190/190 on `grad_w_up`, `grad_w_down`, at least 3720x |
| wrong: the weight gradients leave out the last 32 tokens when the token count is an odd multiple of 32, as a path that takes multiples of 32 for multiples of 64 (160, 416, 800, 1376, 2400, 4128, 9568, 24608, 36896, 72736 and 131040 tokens) | 6.8 to 36.6 | fails 22/22: 9.8e-1 | fails 22/22 on `grad_w_up`, `grad_w_down`, at least 1.65e+5x |
| wrong: the weight gradients leave out the last 4 tokens when the token count is an odd multiple of 4, as a path that takes multiples of 4 for multiples of 8 (132, 308, 516, 1500, 2052, 4100, 8196, 16388, 32772 and 131068 tokens) | 12.8 to 45.8 | fails 20/20: 8.7e-1 | fails 20/20 on `grad_w_up`, `grad_w_down`, at least 8380x |
| wrong: the weight gradients leave out the last 8 tokens when the token count is an odd multiple of 8 (200, 296, 1000, 1032, 2056, 4104, 8200, 16392, 32776, 98232 and 131064 tokens) | 13.3 to 42.7 | fails 22/22: 9.2e-1 | fails 22/22 on `grad_w_up`, `grad_w_down`, at least 17800x |
| wrong: the weight gradients leave out the last 16 tokens when the token count is an odd multiple of 16 (144, 304, 528, 1040, 2064, 6000, 8208, 16400, 32784 and 131056 tokens) | 9.5 to 38.8 | fails 20/20: 9.7e-1 | fails 20/20 on `grad_w_up`, `grad_w_down`, at least 55100x |
| wrong: the weight gradients leave out the last 4 tokens when the token count is an odd multiple of 4 from 2048 to 65535 tokens, an earlier QA review's counterexample (2052, 4100, 8196, 16388 and 32772 tokens) | 25.7 to 40.3 | fails 10/10: 5.8e-1 | fails 10/10 on `grad_w_up`, `grad_w_down`, at least 84600x |
| wrong: the weight gradients leave out the last `n_tokens % 4` tokens, only in [2048, 4096), [8192, 16384), [16384, 32768) and [65536, 131072] (2702, 3583, 4093, 8193, 10006, 12279, 20465, 26034, 28651, 66563, 70002, 131065 and 131070 tokens; a 3-token remainder at 3583, 12279, 28651 and 66563) | 29.8 to 52.1 | fails 26/26: 4.1e-1 | fails 26/26 on `grad_w_up`, `grad_w_down`, at least 1630x |
| wrong: the weight gradients leave out the last 16 tokens when the token count is an odd multiple of 16 below 1024 tokens, the last QA review's counterexample (144, 304 and 528 tokens) | 9.5 to 15.2 | fails 6/6: 9.7e-1 | fails 6/6 on `grad_w_up`, `grad_w_down`, at least 3.82e+6x |
| wrong: the weight gradients leave out the last 2^a tokens when the token count is an odd multiple of 2^a, a from 1 to 4, only below 1024 tokens (130, 132, 144, 200, 290, 296, 304, 308, 514, 516, 528 and 1000 tokens) | 9.5 to 26.8 | fails 24/24: 9.7e-1 | fails 24/24 on `grad_w_up`, `grad_w_down`, at least 1.25e+6x |
| limit: row 7 of `grad_w_up` scaled by 1.005 | 92.4 to 97.0 | fails 244/244: 6.0e-7 | passes: - / 0 / -, 0.744 |
| limit: the same scaled by 1.01 | 86.9 to 91.5 | fails 244/244: 8.6e-6 | passes: - / 3.3e-8 / -, 1.19 |
| wrong: the same scaled by 1.02 | 81.1 to 85.7 | fails 244/244: 2.0e-5 | fails 244/244 on `grad_w_up`, at least 2.56x |
| limit: row 7 of `grad_w_down` scaled by 1.005 | 62.3 to 97.0 | fails 243/244: 1.5e-6 | passes: - / - / 0, 0.711 |
| limit: the same scaled by 1.01 | 56.8 to 91.5 | fails 244/244: 1.8e-5 | passes: - / - / 1.1e-7, 1.26 |
| wrong: the same scaled by 1.02 | 51.0 to 85.7 | fails 244/244: 4.1e-5 | fails 244/244 on `grad_w_down`, at least 1.45x |
| wrong: column 7 of `grad_w_up` scaled by 1.02 | 69.0 to 72.6 | fails 244/244: 1.3e-4 | fails 244/244 on `grad_w_up`, at least 30.0x |
| wrong: column 7 of `grad_w_down` scaled by 1.02 | 68.8 to 73.8 | fails 244/244: 1.2e-4 | fails 244/244 on `grad_w_down`, at least 19.2x |
| wrong: column 7 of `grad_x` scaled by 1.02 | 69.3 to 72.5 | fails 244/244: 1.5e-4 | fails 244/244 on `grad_x`, at least 3.46x |
| wrong: the first 64 x 64 tile of `grad_w_up` (rows and columns 0-63) scaled by 1.08 | 71.6 to 72.7 | fails 244/244: 2.1e-5 | fails 244/244 on `grad_w_up`, at least 71.4x |
| wrong: the first 64 x 64 tile of `grad_w_down` scaled by 1.08 | 54.1 to 72.1 | fails 244/244: 4.2e-5 | fails 244/244 on `grad_w_down`, at least 103x |
| wrong: the first 64 x 128 tile of `grad_x` (tokens 0-63, columns 0-127) scaled by 1.05 | 44.8 to 75.6 | fails 244/244: 1.1e-2 | fails 244/244 on `grad_x`, at least 2.14x |
| limit: the last token's `grad_x` row scaled by 1.005 (see Known limits) | 63.3 to 99.3 | fails 242/244: 1.1e-4 | passes: 0 / - / -, 0.861 |
| wrong: the same scaled by 1.01 | 57.7 to 93.8 | fails 244/244: 1.9e-3 | fails 15/244 (129, 130, 132, 144, ... tokens) on `grad_x`, at least 1.11x |
| wrong: the same scaled by 1.02 | 51.9 to 88.0 | fails 244/244: 5.4e-3 | fails 185/244 (128, 129, 130, 132, ... tokens) on `grad_x`, at least 1.08x |
| wrong: the same scaled by 1.05 | 43.9 to 80.0 | fails 244/244: 7.0e-3 | fails 244/244 on `grad_x`, at least 1.24x |
| wrong: the same scaled by 1.1 | 37.9 to 74.0 | fails 244/244: 7.4e-3 | fails 244/244 on `grad_x`, at least 1.85x |

- Fresh draws. An earlier calibration ran the first seven rows on 2708 fresh draws: 300 at 128 tokens (seeds 1000000 +
  i, i counting from 0), 1000 at 129 (2000000 + i), 1000 at 200 (3000000 + i), 200 at 512 (6000000 + i), 200 at 1000
  (7000000 + i), 4 at 131072 (4000000 + i) and 4 at 118697 (seeds 5000000 and 5000001, and the two the contract derives
  for a case ID `t118697`), each seed given to the evaluator's `make_inputs` with a case of that size; and the
  reduced-precision rows on the first 300 of those at each of 128, 129 and 200 tokens and on those at 118697 and 131072
  tokens (908 draws). The inputs are unchanged since; the bounds changed (below), and the needs those draws showed at
  the new bounds' `k` lie within the new allowances, so the correct implementations' passes stand; they were not re-run.
  The current rows 1 to 10 were run on 40 of those seeds (2000830 to 2000839 at 129 tokens, 1000000 to 1000009 at 128,
  3000000 to 3000009 at 200, 6000000 to 6000004 at 512 and 7000000 to 7000004 at 1000), reproducing seed 2000832's
  figures below, and on 100 new fresh draws at 290 tokens (seeds 8000000 + i). The implementations were rebuilt for the
  cases added since: they reproduce seed 2000832's figures and every figure the table had stated for the 64 earlier
  scored draws, and rows 1 to 10 ran on 100 more fresh draws at 160 tokens, the smallest added size (seeds 8100000 + i).
  Rebuilt again for the 45 cases added next (384 to 131070 tokens), they reproduce seed 2000832's figures and every
  figure the table had stated for the 106 earlier scored draws, and rows 1 to 10 ran on 474 more fresh draws: 100 at 384
  tokens, the smallest size added then (seeds 8200000 + i), 10 at each of the other 33 sizes added then below 65536
  tokens and 4 at each of the 11 from 129024 up (seeds 100 n + i at n tokens). Rebuilt once more for the 16 cases added
  after those (1032 to 32784 tokens), they reproduce seed 2000832's figures (2 and 11 elements of `grad_x` over the
  bound at `k = 6` and `k = 5`, row 5) and every figure the table had stated for the 196 earlier scored draws, and rows
  1 to 10 ran on 340 more fresh draws: 100 at 1032 tokens, the smallest of those 16, 100 at 2064, the one whose scored
  draws took the largest share of `grad_x`'s allowance (2 of its 64 elements), and 10 at each of the other 14 (seeds 100
  n + i at n tokens, i from 0). Rebuilt again for the 8 cases added last (130 to 528 tokens), they reproduce seed
  2000832's figures and every figure the table had stated for the 228 earlier scored draws, and rows 1 to 10 ran on 2100
  more fresh draws: 800 at 128 tokens (seeds 1000300 + i), 500 at 129 (seeds 2001000 + i) and 100 at each of the 8 added
  sizes (seeds 100 n + i at n tokens), i counting from 0. Row 5, the least accurate correct implementation, then ran
  alone on 8000 more: 200 at each of the 18 sizes below 1024 tokens that had had fewer than 200 fresh draws (130, 132,
  144, 160, 290, 296, 304, 308, 384, 405, 416, 511, 514, 516, 528, 768, 777 and 800 tokens; seeds 9000000 + 1000 n + i
  at n tokens, i from 0), then 1000 more at each of 128 and 129 tokens and 800 more at each of 130, 132 and 144 (the
  same formula, i from 0 at 128 and 129 and from 200 at the others). The per-draw `grad_out` coin, added after these
  calibrations, draws 2^-8 for about half of those seeds. Rows 1 to 10, rebuilt with it, ran on 310 of them at both
  magnitudes: 150 at 128 tokens (seeds 1000000 to 1000149), 150 at 129 (2000000 to 2000149) and the ten this section
  names (1001034, 9128279, 9129258, 2000832, 9130025, 9132591, 9514174, 9405031, 8200002 and 870406), 146 of which now
  draw 2^-8. On every one each row's outputs at 2^-8 are bitwise 2^12 times its outputs at 2^-20, so the fresh-draw
  results stand at either magnitude, and the rebuilt rows reproduce the needs and bias figures this section states for
  the named seeds.
- The bounds pass every correct implementation (the first seven rows) on every scored and fresh draw. On the scored
  draws their worst violation fractions are 6.2e-8 of `grad_x` (3 elements at 9568 tokens), 1.1e-8 of `grad_w_up` (2
  elements at 129 tokens) and 1.1e-8 of `grad_w_down` (1 element at 128 tokens), all from row 5, and no element exceeds
  1.16 times its bound. Over the 10100 fresh draws of this revision the worst, also all from row 5, were 1.53e-6 of
  `grad_x` (one of the 655360 elements of a draw at 128 tokens, seed 1001034), half its allowance, 6.54e-8 of
  `grad_w_up` (12 elements, at 132 tokens, seed 9132591) and 8.72e-8 of `grad_w_down` (8 elements, at 129 tokens, seed
  9129258), a third of theirs; no element exceeded 1.42 times its bound. Those three draws and the two below that set
  the other needs (seeds 9514174 at 514 tokens and 9130025 at 130), re-run alone, gave the same counts, and the other
  correct implementations put no element over the bounds on them. The earlier calibrations' fresh draws (above) needed
  at most 6.8e-8 of `grad_x` at `k = 7` (3 elements of a draw at 8704 tokens, seed 870406) and 5 elements of `grad_w_up`
  and 4 of `grad_w_down` at `k = 8` (at 129 tokens), and no element there exceeded 1.48 times the bounds of the time
  (`k = 6` for `grad_x`).
- How `k` was chosen. `grad_x` grows with the token axis, so its allowance, at twice the correct implementations' need,
  must stay below one token row at the axis maximum (1/131072 = 7.6e-6): `k = 7` is the smallest `k` that allows it. At
  `k = 7` they need 1.53e-6 (one of the 655360 elements of seed 1001034's draw at 128 tokens), twice which the 3.06e-6
  admits (2 elements at 128 tokens; 2053, 0.40 of a token row, at 131072). At `k = 6` they need 4.56e-6 (12 elements of
  a draw at 514 tokens, seed 9514174), twice which would admit about 1.2 token rows at 131072 (the former 6.1e-6 at
  `k = 6` admitted 16 elements at 514 tokens, so that draw passed it without the margin); at `k = 5` 1.67e-5 (11
  elements of seed 2000832's draw at 129 tokens), and at `k = 4` 8.09e-5 (53 elements of a draw at 128 tokens, seed
  9128279). The weight gradients do not grow with the token axis, and `k = 8` keeps their allowances at a few elements,
  three times the need: the correct implementations need 12 elements of `grad_w_up` and 8 of `grad_w_down` at `k = 8`,
  38 and 23 at `k = 7`, 110 and 65 at `k = 6`, and 308 and 219 at `k = 5` (all in row 5's fresh draws at 128 to 132
  tokens; on the scored draws 2 and 1, 5 and 2, 21 and 14, and 136 and 76).
- Bias test: on the scored draws the largest `bias_z_score` of a correct implementation is 0.75 of its threshold
  (`grad_w_up` at 131065 tokens, rows 1 and 2; row 3 0.74); over the fresh draws it reached 0.89 at 128 tokens
  (`grad_w_up` of the float32 one) and 0.90 at 384 (`grad_w_down` of row 6, seed 8200002, where the baseline's own is
  0.89); over the 340 fresh draws of the 16 sizes from 1032 to 32784 tokens it stayed at or below 0.81, and over the
  10100 of this revision at or below 0.96 (`grad_w_up` of row 5 at 405 tokens, seed 9405031). The test's fallback
  allowance is never used.
- The top singular component of a correct implementation's error carries at most 12.5% of its energy in `grad_w_up`
  and 8.9% in `grad_w_down` (the baseline's own: 11.5% and 8.4%; 40-step power iteration on the 244 scored draws), so
  no rank-one error dominates a row.
- Implementations that add bfloat16 roundings the module does not do compute at reduced precision; the table reports
  them, and they need not pass. The hand-written backward that evaluates `silu'` in bf16 steps fails 4 of the 244 scored
  draws (at 132, 144, 2112 and 2560 tokens), and 49 of the 1300 fresh draws of this revision at 128 and 129 tokens and
  39 of the 800 at the 8 sizes added last (3 to 7 of each 100); at the former bounds (`grad_x` `k = 6` with 6.1e-6,
  `grad_w_up` 8e-8, `grad_w_down` 1.3e-7) it failed 214 of the 908 earlier fresh draws (at 128 to 200 tokens), 10 of the
  100 at 290 tokens, 10 of the 100 at 160 tokens, 5 of the 100 at 384 tokens, 11 of the 374 at the other 44 of the 45
  sizes from 384 tokens up (at 768 to 16448 tokens), 4 of the 100 at 1032 tokens, 9 of the 100 at 2064 tokens and 6 of
  the 140 at the other 14 of the 16 sizes from 1032 to 32784 tokens (at 1040 to 16392 tokens). PyTorch's own
  `silu_backward` on bfloat16 tensors evaluates in float32 and rounds once. Splitting the weight gradients over tokens
  into bf16 partials passes.
- The default bound rejects every correct implementation but the baseline itself and the float32 one.
- The bounds reject every wrong implementation in the table: each fails some draw, the float16 staging at a prescale of
  2^4 only at 128 to 160 tokens, at 2^16 only two draws at 2^-8 (129024 and 131070 tokens), and the bf16 running sums
  only from 777 or 8193 tokens up. The running sums' weakest failing draws exceed an allowance by 1.28 times (over
  128-token chunks, 47 elements of `grad_w_up` against the 36 admitted at 800 tokens) and 1.55 times (over 1024-token
  chunks, 57 of `grad_w_up` against 36 at 8193 tokens), which another kernel's rounding could pass. Every case from 256
  to 512, 1024 to 2048, 4096 to 8192 and 32768 to 65536 tokens that is not a multiple of 512 rejects the reduction over
  whole 512-token blocks on both of its draws; each case in [2048, 4096), [8192, 16384), [16384, 32768) and [65536,
  131072] that is not a multiple of 4 rejects leaving out its remainder on both draws (the 3-token remainder at 3583,
  12279, 28651 and 66563 tokens); and each odd multiple of 2^m rejects leaving out its last 2^m tokens (a path that
  takes multiples of 2^m for multiples of 2^(m+1)) on both draws, by at least 3720 times an allowance: 2 tokens at 130,
  290, 514, 1030, 2702, 4106, 10006, 26034, 49134, 70002 and 131070; 4 at 132, 308, 516, 1500, 2052, 4100, 8196, 16388,
  32772 and 131068; 8 at 200, 296, 1000, 1032, 2056, 4104, 8200, 16392, 32776, 98232 and 131064; 16 at 144, 304, 528,
  1040, 2064, 6000, 8208, 16400, 32784 and 131056; 32 at the eleven odd multiples of 32 (table); 64 at 1088, 2112, 4160,
  8256, 16448, 32832 and 131008; 128 at 128, 384, 1152, 2176, 4224, 8320, 16512, 32896 and 130944; 256 at 768, 1280,
  2304, 4352, 8448, 16640, 43776 and 130816; 512 at 512, 1536, 2560, 4608, 8704, 16896, 33280 and 130560; 1024 at 1024,
  3072, 5120, 9216, 17408, 33792 and 130048; 2048 at 2048, 6144, 10240, 18432, 34816 and 129024; 4096 at 20480; and the
  powers of two from 8192 up, whose drop leaves out every token. The rows marked "limit" pass (see Known limits).

## Known limits

- A uniform scale error of about one bf16 rounding passes: the baseline's outputs scaled by 1.004 or 1.006 and
  rounded again pass every scored draw (1.008 fails every draw), and so do the float32 implementation's outputs
  scaled by 1.004 or 1.006 before rounding (1.008 fails every draw). The gradients are zero-mean, so the bias test
  does not see a scale.
- A rounding-mode change in the weight gradients passes: truncating them to bf16 instead of rounding to nearest
  passes every scored draw.
- float16 staging: each draw holds one `grad_out` magnitude, 2^-20 or 2^-8, and within a draw the staged gradients
  span fewer binades than float16's range, so staging `grad_out`, `grad_h`, `grad_gate` and `grad_up` in float16 with
  any fixed prescale from 2^5 to 2^15 passes every scored draw (every exponent from 0 to 24 measured, table). Below
  2^5 the draws at 2^-20 lose precision (2^0 to 2^3 fail all 122 of them, 2^4 five, at 128 to 160 tokens); from 2^16
  the large units' `grad_up` overflows on draws at 2^-8 (2^16 fails two of them, 2^17 108 and 2^18 to 2^24 all 122). A
  prescale read from the data passes too: each staged tensor multiplied by its own power of two, chosen so that its
  largest magnitude lands in [2^14, 2^15), passes every scored draw.
- The weight-gradient allowances do not shrink with the token count: they admit 36 elements of `grad_w_up` and 24 of
  `grad_w_down` in every case, each within 16 times its bound, so a defect confined to that many elements passes,
  and so does a whole row of either 1% off (every scored draw; 2% off fails every draw).
- `grad_x`'s allowance admits 2021 elements at 129024 tokens and 2053 at each case from 131056 to 131072 tokens, 0.394
  to 0.401 of one 5120-element token row, so a defect confined to one token row passes there while it puts fewer
  elements than that over the bound: the last token's row scaled by 1.02 passes 53 of the 64 scored draws from 32768
  tokens up (and 6 below, at 16392 to 28651 tokens); scaled by 1.05 or 1.1 it fails every draw. Scaled by 1.005 it
  passes every draw, by 1.01 every draw but 15 at 129 to 1030 tokens.
- Remainders: the cases hold every residue modulo 16, every residue modulo 4 in each power-of-two bucket from 1024
  tokens up (`[2^j, 2^(j+1))`, the last one [65536, 131072]), an odd size in each bucket from 128 tokens up, an odd
  multiple of each power of two from 2 to 32 in each bucket from 128 tokens up, an odd multiple of each power of two
  from 2 to 2048 that fits in each bucket from 1024 tokens up (and of 128 and 256 below 1024: 128, 384 and 768), an
  odd multiple of every power of two from 16 to 131072, and the largest odd multiple of each power of two from 2 to
  2048 below the axis maximum (131072 - 2^m). A weight-gradient path that leaves out a 2^m-token tail at odd
  multiples of 2^m only in a range of sizes that holds no such case meets none (from 128 tokens up for tails of 2 to
  32 tokens, and from 1024 up for tails to 2048, such a range lies within one bucket); every case that is such a
  multiple rejects the drop on both draws (above). Below 1024 tokens no case is an odd multiple of 64, none in
  [512, 1024) one of 128 and none in [256, 512) one of 256, so a path that leaves out a 64-token tail at odd
  multiples of 64 only below 1024 tokens, a 128-token tail at odd multiples of 128 only in [512, 1024) or the whole
  input at 256 tokens passes every case. Each fails both draws where it applies: on the two draws each that case IDs
  `t192`, `t320`, `t448`, `t576`, `t704`, `t832` and `t960` would draw the 64-token drop fails by at least 4.34e6
  times an allowance, on those of `t640` and `t896` the 128-token drop by at least 4.57e6, and on those of `t256` the
  whole-input drop. Every case rejects a weight-gradient path that drops its last token (table).
- SiLU's near tails were not measured: no cut of SiLU or its derivative where they are small but not zero (gates
  between about -10 and -3, or SiLU approaching the identity from 4 to 7) was tested. The ordinary units' gates are
  standard normal and the large units' have standard deviation 32, so no unit keeps a whole weight-gradient row in a
  near tail.
- The weight gradients are noise-dominated, as below the critical batch size: `grad_out` is independent of `x`.
- Correctness and timing stop at 131072 tokens (see Workloads).
