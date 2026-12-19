# Backward of the Qwen3-32B SwiGLU MLP (bf16, hidden 5120, intermediate 25600)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_32b`: `Qwen/Qwen3-32B` at revision
  `9216db5781bf21249d130ec9da846c4624c16137`, whose `config.json` gives `hidden_size` 5120, `intermediate_size`
  25600 and `hidden_act` "silu".
- Block `Qwen3MLP` (`model.layers.*.mlp`), `src/transformers/models/qwen3/modeling_qwen3.py` lines 70-83 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3MLP` holds 60.7% of Qwen3-32B's
  training floor, 67% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:25600]^T,  up = x @ w_up[25600:]^T,  h = silu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 5120], w_up [51200, 5120] (gate_proj.weight over up_proj.weight), w_down [25600, 5120],
          grad_out [n_tokens, 5120]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * silu(gate),  grad_gate = grad_h * up * silu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 5120]
          grad_w_up = [grad_gate | grad_up]^T @ x          [51200, 5120]
          grad_w_down = h^T @ grad_out                     [25600, 5120]
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up`
stacks the gate and up weights, which `Qwen3MLP` holds as two; `w_down` is the transpose of `down_proj.weight`),
followed by `grad_out`. `grad_w_up` stacks `gate_proj.weight.grad` over `up_proj.weight.grad`. Nothing the forward
saved is given: `gate` and `up` are recomputed from `x`. There is no mutable state; `n_tokens` is the only varying
axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Qwen3MLP.forward` (lines 81-83) in float64 from the bfloat16
inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate
rounding. Checked once against the pinned Transformers `Qwen3MLP` built from the Qwen3-32B config in float64 with this
task's weights and `.backward()`: equal to within 1e-15 of each gradient's largest value on both draws of 128,
4093 and 32768 tokens.

## Baseline

`baseline/kernel.py` is the backward of `Qwen3MLP.forward` from the pinned Transformers file, in eager PyTorch.
No production kernel computes this backward at the block's granularity, so the port is the baseline and **the score
is the speedup over it**. `run()` recomputes what the backward reads and the task does not give, `gate_proj`'s and
`up_proj`'s products and `h` (the argument of `down_proj` on line 82), and not the down projection's output, which no
gradient needs. It forms `grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as autograd's
matrix-product backward does and takes `grad_x` and the gate and up weights' gradients with `torch.autograd.grad` from
`h`: bfloat16 GEMM outputs with float32 accumulation and bfloat16 elementwise steps, `grad_x` the bfloat16 sum of the
gate and up paths, as a training step with activation recomputation runs the block. Its outputs are bitwise those of
autograd through the whole bfloat16 module given `gate_proj.weight` and `up_proj.weight` as the two halves of `w_up`
and `down_proj.weight` as the transposed view of `w_down`, and bitwise reproducible over four runs, on every scored
draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.894 ms |
| 512 | 1.44 ms |
| 2048 | 3.84 ms |
| 4093 | 7.11 ms |
| 8192 | 13.6 ms |
| 16384 | 26.7 ms |
| 32768 | 54.1 ms |

## Workloads

`n_tokens` is a training micro-batch of Qwen3-32B on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 44 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 37 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768 (16 at 4112);
  odd multiples of 32 to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over
  tokens; sizes one past 128 and 4096, 255 (one short of a multiple of every power of two to 256), 31 past a
  multiple of 2048 (2079 and 20511), tails of more than half a 128- and a 256-token tile, and 32741 (37 past a
  multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

All drawn by `inputs.py`, in the order below; the generator's structure keeps each weight-gradient row and each
`grad_x` row a sum of many comparable terms.

- `x` stands for the post-attention RMS norm's output: normal plus a mean direction shared by every token (0.3 times
  a normal vector), each channel scaled by `exp(0.15 z)` (z standard normal; scales normalized to unit mean square).
  One token in 256 (at least two) is a spike token: its values in 4 random channels, the same for every spike token,
  are 32 with a fixed sign per channel.
- `w_up`: normal with standard deviation 1/sqrt(5120), each row scaled by `exp(0.15 z)`, a unit's gate and up rows
  sharing their z with correlation 0.7 (between the per-layer values of Qwen3-32B's trained `gate_proj` and
  `up_proj` at the pinned revision). Unit populations:
  - 50 large units (a random 1/512): gate rows 32 times larger, so their gates pass +88.7 and -88.7, where `exp` of
    the magnitude overflows float32, in every scored draw (largest |gate| of a large unit 124.55 to 250.98 per draw,
    in float64 from the bfloat16 inputs): SiLU and its derivative are exercised deep in both saturated tails.
  - 400 off units (1/64): gate rows pointed against the mean direction, so their gate sits near -7 on every token,
    in SiLU's negative tail (per draw, median -7.06 to -6.95, and 96% of the values between -9.43 and -4.61).
  - 400 on units (1/64): gate rows pointed along it, gate near 5.5 (per draw, median 5.45 to 5.56, and 96% of the
    values between 3.16 and 7.90), where SiLU and its derivative approach but do not reach the gate and 1.
  - One spike unit: its gate and up rows add 2.75, signed like the spike, on the spike channels, and its gate row
    points against the mean direction: on a spike token `|h|` is 1.02e5 to 1.11e5, past float16's largest value 65504;
    on every other token its gate is at most -12.5.
- `w_down`: normal with standard deviation 1/sqrt(25600), each row scaled by `exp(0.15 z)`; the rows of the units
  whose `h` is large are smaller (the large units' by 32, the on units' by 4, the spike unit's by 256), so that these
  units carry only a few percent of `grad_x`'s energy: on both draws of 128, 4093 and 32768 tokens the units other
  than the ordinary ones carry 3.5% to 3.8% of it, and at most 7.9% of any token row's.
- `grad_out`: normal with standard deviation 2^-20 (9.5e-7), the gradient a token-mean loss leaves in bfloat16
  training without loss scaling, a spike token's row 64 times smaller; a fair coin per draw, the generator's last
  draw, multiplies it by 2^12 (a token-sum loss's magnitude) on 39 of the 88 scored draws (14 of the 26 from 16384
  tokens up).

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference
46.86 to 46.90 dB for `grad_x`, 47.68 to 47.73 dB for `grad_w_up` and 47.20 to 49.76 dB for `grad_w_down` over the
scored draws), and a correct implementation that rounds at other points has errors of the same size at other
elements, so `k = 2` with no violation rejects them. The bounds come from the needs of correct implementations on
the scored draws and on named fresh draws, with at least a twofold margin:

- `grad_x`: `k = 4`, `max_violation_fraction = 6.11e-6`: 4 elements at 128 tokens and 1025, a fifth of one
  5120-element token row, at 32768. Correct implementations that round the gate and up paths elsewhere put up to two
  elements of a 128-token draw just past `k = 4`.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 2.29e-7`; `grad_w_down`: `k = 8`,
  `max_violation_fraction = 2.06e-7`. Their sizes do not grow with `n_tokens`, so each fraction admits a fixed few
  elements in every case (60 and 27, far below one 5120-element row), about three times the most a correct
  implementation needed: at 128 to 132 tokens each element sums few tokens, and a float32 accumulation in another
  order puts a few elements past `k = 8` times the baseline's local error.
