# Backward of the Jamba Reasoning 3B SwiGLU MLP (bf16, hidden 2560, intermediate 8192)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `jamba_reasoning_3b`: `ai21labs/AI21-Jamba-Reasoning-3B`
  at revision `7524370414253301341370beba35e3d549cbf5f3`, whose `config.json` gives `hidden_size` 2560,
  `intermediate_size` 8192, `hidden_act` "silu" and `num_experts` 1, so every decoder layer's feed-forward block is
  this MLP.
- Block `JambaMLP` (`model.layers.*.feed_forward`), `src/transformers/models/jamba/modeling_jamba.py` lines 627-640 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `JambaMLP` holds 7.7% of Jamba Reasoning 3B's
  training floor (its 26 Mamba layers and 2 attention layers), 67% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:8192]^T,  up = x @ w_up[8192:]^T,  h = silu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 2560], w_up [16384, 2560] (gate rows first), w_down [8192, 2560], grad_out [n_tokens, 2560]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * silu(gate),  grad_gate = grad_h * up * silu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 2560]
          grad_w_up = [grad_gate | grad_up]^T @ x          [16384, 2560]
          grad_w_down = h^T @ grad_out                     [8192, 2560]
```

All tensors are bfloat16; the projections have no biases. The inputs are the forward operator
`ff_a16w16_fused_gated`'s, in its layouts (`w_up` stacks `gate_proj.weight` over `up_proj.weight`; `w_down` is the
transpose of `down_proj.weight`), followed by `grad_out`. Nothing the forward saved is given: `gate` and `up` are
recomputed from `x`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `JambaMLP.forward` (lines 638-640) in float64 from the bfloat16
inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate rounding.
Checked once against the pinned Transformers `JambaMLP` built from the Jamba Reasoning 3B config in float64 with this
task's weights and `.backward()`: equal to within 9e-15 of each gradient's largest value on both draws of 128, 4093,
12279, 65505 and 65536 tokens.

## Baseline

`baseline/kernel.py` is the backward of `JambaMLP.forward` from the pinned Transformers file, in eager PyTorch. No
production kernel computes this backward at the block's granularity, so the port is the baseline and **the score is
the speedup over it**. `run()` recomputes what the backward reads and the task does not give, the gate and up
projections and `h` (line 639), and not the down projection's output, which no gradient needs. It forms
`grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and takes
`grad_x` and the gate and up weights' gradients with `torch.autograd.grad` from `h`: bfloat16 GEMM outputs with
float32 accumulation, `silu_backward` evaluated in float32 and rounded once, the other elementwise steps in bfloat16
and `grad_x` the bfloat16 sum of the gate and up paths' products, as a training step with activation recomputation
runs the block. Its outputs are bitwise those of autograd through the whole bfloat16 module given the halves of `w_up`
and the transposed view of `w_down` as its weights, and bitwise equal across four runs, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.256 ms |
| 512 | 0.356 ms |
| 2048 | 0.758 ms |
| 4093 | 1.33 ms |
| 8192 | 2.52 ms |
| 16384 | 4.99 ms |
| 32768 | 9.78 ms |
| 65536 | 19.4 ms |

## Workloads

`n_tokens` is a training micro-batch of Jamba Reasoning 3B on one device, batch x sequence length flattened (batch
1-64, sequence 128-8192), from 128 to 65536 tokens (for example 8 x 8192); the MLP treats every token alone. The 47
cases:

- Eight performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384, 32768 and 65536
  tokens, which are also checked.
- 39 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 65536; odd multiples of 32
  to 2048 both in [4096, 8192) and in [32768, 65536], for the weight gradients' sums over tokens; sizes one past 128,
  4096 and 16384, 31 past a multiple of 2048 (2079, 20511 and 36895), tails of more than half a 128- and a 256-token
  tile in every factor-of-4 span of the performance sizes, and 65505 (33 past a multiple of 64, below the axis
  maximum).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

`inputs.py` draws every input, in this order:

- `x`, standing for `pre_ff_layernorm`'s output: normal plus a mean direction shared by every token (0.3 times a
  normal vector), each channel scaled by `exp(0.25 z)` (z standard normal), scales normalized to a unit mean square.
  One token in 256 (at least one) is a spike token: its values in 4 random channels, the same for every spike token,
  are 16 times the median channel scale with a fixed sign per channel.
- `w_up`: normal with standard deviation 1/sqrt(2560), each gate row scaled by `exp(0.1 z)` and each up row by
  `exp(0.05 z)`, a unit's gate and up rows sharing their z with correlation 0.4 (per-tensor statistics of the trained
  checkpoint, Apache-2.0, read at the pinned revision; the task holds no weight values). Four kinds of special units
  cover SiLU and its derivative across their range:
  - 16 large units (1/512), gate rows 32 times larger: their gates pass +88.7 and -88.7, where `exp` of their
    magnitude overflows float32, in every scored draw (largest |gate| 100.84 to 204.44 per draw, in float64 from the
    bfloat16 inputs);
  - 128 moderate units (1/64), gate rows 5 times larger: 42.4 to 44.2% of their gates lie in 3 <= |gate| <= 8;
  - 128 off units, gate rows shifted against `x`'s mean direction so that their gate is about -7 (mean -7.09 to -6.91
    per draw, 90.0 to 92.0% of them between -9 and -5), where `silu'` is small but not zero;
  - 128 on units, shifted along it so that their gate is about 5.5 (mean 5.42 to 5.57 per draw, 80.5 to 82.7% of them
    between 4 and 7), where `silu` and `silu'` approach but do not reach `g` and 1.
- `w_down`: normal with standard deviation 1/sqrt(8192), each row scaled by `exp(0.07 z)`; the rows of the large,
  moderate and on units are divided by 32, 5 and 5.5. Their `grad_h` shrinks by the factor by which their gate row or
  activation grows, so each special unit adds about as much to `grad_x` as an ordinary unit: the 7792 ordinary units
  carry 95.4 to 95.9% of `grad_x`'s energy.
- `grad_out`: normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bfloat16 training without
  loss scaling, one token in 8 (a confidently predicted token) 2^-20 smaller still; a fair coin multiplies it by 2^12
  (a token-sum loss's magnitude) on 58 of the 94 scored draws, both of 65505 tokens among them (both of 65536 and
  49154 tokens take 2^-20). Then one token in 512 (at least one, never a spike token or the last token) gets an
  exactly zero row, as a token left out of the loss has.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference 46.86
to 48.64 dB over the scored draws), and a correct implementation that rounds at other points has errors of the same
size at other elements, so `k = 2` with no violation rejects them. The bounds come from the needs of correct
implementations on the scored draws and on named fresh draws:

- `grad_x`: `k = 7`, `max_violation_fraction = 1e-7` (no element admitted below 3907 tokens, 16, a 160th of one
  2560-element token row, at 65536). The module forms `grad_x` as the bfloat16 sum of the gate and up paths' products;
  correct implementations that round the intermediates at other points needed `k` up to 5.18 (0.74 of the bound) over
  the scored and 1766 fresh draws, with no element past `k = 6` in any draw.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 9e-7` (37 elements, a seventieth of one 2560-element row).
- `grad_w_down`: `k = 8`, `max_violation_fraction = 4.3e-7` (9 elements).

The weight gradients' sizes do not grow with `n_tokens`, so their fractions admit those few elements in every case:
about three times the most that a correct implementation put past `k = 8` in any draw (12 and 3 elements, at 128 to
159 tokens).
