# Backward of the Qwen3-VL-8B text SwiGLU MLP (bf16, hidden 4096, intermediate 12288)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_vl_8b`: `Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, whose `config.json` (`text_config`) gives `hidden_size` 4096,
  `intermediate_size` 12288 and `hidden_act` "silu".
- Block `Qwen3VLTextMLP` (the language model's `model.layers.*.mlp`),
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` lines 538-551 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3VLTextMLP` holds 48.3% of Qwen3-VL-8B's
  training floor, 67% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:12288]^T,  up = x @ w_up[12288:]^T,  h = silu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 4096], w_up [24576, 4096], w_down [12288, 4096], grad_out [n_tokens, 4096]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * silu(gate),  grad_gate = grad_h * up * silu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 4096]
          grad_w_up = [grad_gate | grad_up]^T @ x          [24576, 4096]
          grad_w_down = h^T @ grad_out                     [12288, 4096]
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up`
stacks `gate_proj.weight` over `up_proj.weight`; `w_down` is the transpose of `down_proj.weight`), followed by
`grad_out`. Nothing the forward saved is given: `gate` and `up` are recomputed from `x`. There is no mutable state;
`n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Qwen3VLTextMLP.forward` (lines 549-551) in float64 from the
bfloat16 inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate
rounding. Checked once against the pinned Transformers `Qwen3VLTextMLP` built from the Qwen3-VL-8B text config in
float64 with this task's weights and `.backward()`: equal to within 1.2e-14 of each gradient's largest value on
every scored draw.

## Baseline

`baseline/kernel.py` is the backward of `Qwen3VLTextMLP.forward` from the pinned Transformers file, in eager
PyTorch. No production kernel computes this backward at the block's granularity, so the port is the baseline and
**the score is the speedup over it**. `run()` recomputes what the backward reads and the task does not give, the
`gate_proj` and `up_proj` products and `h` (the argument of `down_proj` on line 550), and not the down projection's
output, which no gradient needs. It forms `grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as
autograd's matrix-product backward does and takes `grad_x` and the gate and up weights' gradients with
`torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation, bfloat16 elementwise steps (SiLU's
derivative applied in float32 and rounded once), and `grad_x` the bfloat16 sum of the gate and up branches' products,
as a training step with activation recomputation runs the block. Its outputs are bitwise those of autograd through
the whole bfloat16 module given `gate_proj.weight` and `up_proj.weight` as the two halves of `w_up` and
`down_proj.weight` as the transposed view of `w_down`, and bitwise reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.415 ms |
| 512 | 0.660 ms |
| 2048 | 1.55 ms |
| 4093 | 2.67 ms |
| 8192 | 5.13 ms |
| 16384 | 10.2 ms |
| 32768 | 20.3 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3-VL-8B's language model on one device, batch x sequence length
flattened (batch 1-64, sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every
token alone. The 44 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 37 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768, and of each from
  32 to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; sizes one past
  128 and 4096, 31 past a multiple of 2048 (2079 and 20511), tails of more than half a 128- and a 256-token tile,
  tails of 107 and 98 tokens past a multiple of 256 (1131 and 25954), and 32741 (37 past a multiple of 64, below the
  axis maximum).
- Two of them, 2058 and 25954 tokens (suffix `_masked`), hold exactly zero `grad_out` rows (see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x`, standing for the post-attention RMS norm's output: each channel is `scale_c * n + mean_c` with n standard
  normal per token, `scale_c = exp(0.15 z)` normalized to unit mean square and `mean_c = 0.3 scale_c z'` (z, z'
  standard normal), a mean direction the residual stream keeps. One token in 256 (at least two per case) is a spike
  token: its values in 4 random channels, the same for every spike token, are 32 with a fixed sign per channel.
  The last 64 tokens of every case hold no spike token, quiet token or zero row (below).
- `w_up`: normal with standard deviation 1/sqrt(4096), each gate row scaled by `exp(0.12 z)` and each up row by
  `exp(0.08 z)`, the two rows of one unit sharing their z with correlation 0.6. Three groups of units differ:
  - 24 large units (1/512 of the gate rows, 32 times larger): their gates pass +88.7 and -88.7, where `exp` of their
    magnitude overflows float32, in every scored draw (largest |gate| 120.78 to 232.30 per draw), so SiLU and its
    derivative are exercised deep in both saturated tails.
  - 192 off units, whose gate rows point against the mean direction of `x`: gate about -7 on every token (median
    -7.07 to -6.90 per draw), in SiLU's negative tail, where SiLU and its derivative are small but not zero.
  - 192 on units, pointing along it: gate about 5.5 (median 5.39 to 5.56), where SiLU and its derivative approach
    the gate and 1 without reaching them.
- `w_down`: normal with standard deviation 1/sqrt(12288), each row scaled by `exp(0.1 z)`; the large units' rows are
  32 times smaller and the on units' 8 times smaller, so that each such unit adds about what an ordinary unit adds to
  a token's `grad_x` (their `silu(gate)` is about 32 and 5.5 times an ordinary unit's). The ordinary units, whose
  gates stay within |gate| 10.10, carry 98.67 to 98.90% of `grad_x`'s energy per draw and at least 94.3% of every
  nonzero row's.
- `grad_out`: normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bfloat16 training without
  loss scaling, or, on a fair coin per draw, 2^-8 (a token-sum loss's magnitude; 41 of the 88 scored draws, 12 of the
  28 from 16384 tokens up). A spike token's row is 2^-5 times that, and one other token in 8 (a confidently predicted
  token, a quiet token) has its row 2^-20 times that. In the `_masked` cases the rows of floor(n_tokens / 32)
  ordinary tokens (tokens left out of the loss) are exactly zero, drawn after everything else; other cases have no
  zero row.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference
46.85 to 46.90 dB for `grad_x`, 47.65 to 47.72 for `grad_w_up` and 48.17 to 48.47 for `grad_w_down` over the scored
draws), and a correct implementation that rounds at other points has errors of the same size at other elements, so
`k = 2` with no violation rejects it. The bounds come from the needs of correct implementations on the scored draws
and on named fresh draws, with at least a twofold margin:

- `grad_x`: `k = 4` and `max_violation_fraction = 4e-6` (2 elements at 128 tokens and 536, 13% of one 4096-element
  token row, at 32768): `k = 4` is the smallest `k` whose need, with that margin, admits less than one token row at
  32768 tokens; correct implementations exceed it on single elements.
- `grad_w_up` and `grad_w_down`: `k = 8` and `max_violation_fraction = 3.6e-7`. Their sizes do not grow with
  `n_tokens`, so the fraction admits a fixed few elements in every case (36 and 18, far below one 4096-element row);
  each element sums every token, and correct implementations differ most where few tokens are summed.
