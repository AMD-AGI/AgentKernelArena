# Backward of the Qwen3.8-27B SwiGLU MLP (bf16, hidden 5120, intermediate 17408)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_8_27b`: `Qwen/Qwen3.8-27B` at revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, whose `config.json` (`text_config`) gives `hidden_size` 5120,
  `intermediate_size` 17408 and `hidden_act` "silu".
- Block `Qwen3_5MLP` (`model.layers.*.mlp`, in all 64 decoder layers), `src/transformers/models/qwen3_5/modeling_qwen3_5.py`
  lines 816-829 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its
  vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3_5MLP` holds 26.6% of Qwen3.8-27B's
  training floor (19.9% in the 48 Gated DeltaNet layers, 6.6% in the 16 full-attention layers), 67% of it in the
  backward.

## Interface

```text
forward:  gate = x @ w_up[:17408]^T,  up = x @ w_up[17408:]^T,  h = silu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 5120], w_up [34816, 5120] (gate rows first), w_down [17408, 5120], grad_out [n_tokens, 5120]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * silu(gate),  grad_gate = grad_h * up * silu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 5120]
          grad_w_up = [grad_gate | grad_up]^T @ x          [34816, 5120]
          grad_w_down = h^T @ grad_out                     [17408, 5120]
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up`
stacks `gate_proj.weight` over `up_proj.weight`, as `grad_w_up` stacks their gradients; `w_down` is the transpose of
`down_proj.weight`), followed by `grad_out`. No biases. Nothing the forward saved is given: `gate` and `up` are
recomputed from `x`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Qwen3_5MLP.forward` (lines 827-829) in float64 from the bfloat16
inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate
rounding. Checked once against the pinned Transformers `Qwen3_5MLP` built from the Qwen3.8-27B config in float64 with
this task's weights and `.backward()`: equal to within 8e-15 of each gradient's largest value on both draws of 128,
2458, 4093 and 32768 tokens.

## Baseline

`baseline/kernel.py` is the backward of `Qwen3_5MLP.forward` from the pinned Transformers file (`ACT2FN["silu"]`,
`SiLUActivation.forward` of `src/transformers/activations.py` lines 102-103, as `F.silu`) in eager PyTorch. No
production kernel computes this backward at the block's granularity, so the port is the baseline and **the score is
the speedup over it**. `run()` recomputes only what the backward reads and the task does not give, the gate and up
products and `h` (line 828), not the down projection's output. It forms `grad_h = grad_out @ w_down^T` and
`grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and takes `grad_x` and `grad_w_up` with
`torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation, bfloat16 elementwise steps (SiLU's
derivative applied in float32 and rounded once) and `grad_x` the bfloat16 sum of the gate and up paths' products.
Its outputs are bitwise those of autograd through the whole bfloat16 module (views of `w_up` and `w_down` as its
weights), and bitwise reproducible over four runs, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.705 ms |
| 512 | 1.13 ms |
| 2048 | 2.69 ms |
| 4093 | 5.18 ms |
| 8192 | 9.67 ms |
| 16384 | 19.0 ms |
| 32768 | 38.5 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3.8-27B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 (4 x 8192) tokens; the MLP treats every token alone. The 46 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, 1 x 4093), 8192, 16384 and 32768 tokens,
  also checked.
- 39 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768; odd multiples of
  32 to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; sizes one past
  128 and 4096, 31 past a multiple of 2048 (2079 and 20511), tails of more than half a 128- and a 256-token tile,
  and 32741 (37 past a multiple of 64, below the axis maximum). Two of them, 2458 (2 x 1229) and 28658 (7 x 4094)
  tokens, hold exactly zero `grad_out` rows (`_masked`, see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

All drawn by `inputs.py`; statistics are over the scored draws, in float64 from the bfloat16 inputs.

- `x`, standing for the post-attention RMS norm's output: each channel is `scale_c * n + mean_c`, n standard normal
  per token, `scale_c = exp(0.15 z)` normalized to unit mean square and `mean_c = 0.3 scale_c z'` (z, z' standard
  normal): a mean direction shared by every token, 7.88 to 9.11% of `x`'s energy. One token in 256 (at
  least two) is a spike token, set to 32 with a fixed sign in 4 random channels shared by every spike token.
- `w_up`: normal with standard deviation 1/sqrt(5120), each gate row scaled by `exp(0.08 z)` and each up row by
  `exp(0.06 z)`, the two rows of one unit sharing their z with correlation 0.7. A random 1/512 of the gate rows (34,
  the large units) are 32 times larger: their gates pass +88.7 and -88.7 (`exp` overflows float32) in every scored
  draw (largest |gate| 114.4 to 211.0 per draw), so SiLU and its derivative are exercised deep in both saturated
  tails. Another 1/64 (272, the moderate units) are 5 times larger: 21.1 to 23.2% of their gates lie in [-8, -3]
  and 20.6 to 22.7% in [3, 8]. Of the other units, 272 (the off units) have their gate rows turned against
  the mean direction of `x`, so their gate is about -7 on every token (95.3 to 96.5% of their gates in [-10, -5]),
  in SiLU's negative tail, and 272 (the on units) along it, so their gate is about 5.5 (82.7 to 84.4% in [4, 7]),
  where SiLU and its derivative approach `gate` and 1 without reaching them. The remaining units' gates stay within
  |gate| 8.75.
- `w_down`: normal with standard deviation 1/sqrt(17408), each row scaled by `exp(0.06 z)`; the rows of the large,
  moderate and on units are divided by 32, 5 and 5.5. A unit's terms in `grad_x` grow with its gate row and its
  `silu(gate)`, so this keeps each of those units near an ordinary unit's share of `grad_x`: the other units carry
  95.4 to 95.9% of its energy in every scored draw.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient, no loss scaling) or 2^-8 (a
  token-sum loss's) on a fair coin per draw (47 of the 92 scored draws, 16 of the 30 from 16384 tokens up); a spike
  token's row is 32 times smaller, and one other token in 8 (a confidently predicted token) has its row 2^20 times
  smaller. In the `_masked` cases the rows of the ordinary tokens (neither spike nor quiet) among
  the last floor(n_tokens / 32) and of floor(n_tokens / 64) earlier ordinary tokens are exactly zero (right padding,
  tokens left out of the loss), picked after every other draw.

The row spreads and the gate/up correlation lie within per-tensor statistics of Qwen3.8-27B's trained checkpoint
(Apache-2.0, the pinned revision: the RMS of `gate_proj`, `up_proj` and `down_proj` rows in five layers); no weight
values are in the task. The unit groups, the spike and quiet tokens, the mean direction and the gradient magnitudes
are synthetic.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference
46.85 to 48.52 dB on every output over the scored draws), and a correct implementation that rounds at other points
has errors of the same size at other elements, so `k = 2` with no violation rejects them. The bounds come from the
needs of correct implementations on the scored draws and on named fresh draws, with a twofold margin:

- `grad_x`: `k = 4`, `max_violation_fraction = 1e-5`: 6 elements at 128 tokens and 1677, a third of one
  5120-element token row, at 32768. `grad_x` is the bfloat16 sum of a gate path and an up path, each a bfloat16
  product, so a correct implementation that rounds the gate and up gradients at other points (a fused SwiGLU
  backward from bfloat16 products) differs from the baseline at a few elements by several times its local error.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 2e-7`; `grad_w_down`: `k = 8`, `max_violation_fraction = 2.5e-7`.
  Their sizes do not grow with `n_tokens`, so each fraction admits a fixed few elements in every case (35 and 22,
  far below one 5120-element row).
