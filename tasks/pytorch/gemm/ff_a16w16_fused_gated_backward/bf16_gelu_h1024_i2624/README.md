# Backward of the ModernBERT-large gated GELU MLP (bf16, hidden 1024, intermediate 2624)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `modernbert_large`: `answerdotai/ModernBERT-large` at
  revision `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, whose `config.json` gives `hidden_size` 1024, `intermediate_size`
  2624, `hidden_activation` "gelu", `mlp_bias` false and `mlp_dropout` 0.
- Block `ModernBertMLP` (`layers.*.mlp`, in all 28 layers), `src/transformers/models/modernbert/modeling_modernbert.py`
  lines 73-90 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`, with `ACT2FN["gelu"]`
  (`GELUActivation`, `src/transformers/activations.py` lines 69-89); this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, encoders at batch 32 x 512 tokens) `ModernBertMLP` holds 38.8% of
  ModernBERT-large's training floor, 69% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:2624]^T,  up = x @ w_up[2624:]^T,  h = gelu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 1024], w_up [5248, 1024], w_down [2624, 1024], grad_out [n_tokens, 1024]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * gelu(gate),  grad_gate = grad_h * up * gelu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 1024]
          grad_w_up = [grad_gate | grad_up]^T @ x          [5248, 1024]
          grad_w_down = h^T @ grad_out                     [2624, 1024]
gelu(g) = g Phi(g) = 0.5 g (1 + erf(g / sqrt(2))),  gelu'(g) = Phi(g) + g phi(g)
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up` is
`Wi.weight`, its first half the GELU's argument; `w_down` the transpose of `Wo.weight`), then `grad_out`. The erf GELU
is part of the contract, in `h` and in its derivative. Nothing the forward saved is given: `gate` and `up` are
recomputed from `x`. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `ModernBertMLP.forward` (lines 88-90) in float64 from the bfloat16
inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate rounding;
GELU is the erf form, written `0.5 g erfc(-g / sqrt(2))`. Checked against the pinned Transformers `ModernBertMLP` built
from the ModernBERT-large config in float64 with this task's weights and `.backward()`: equal to within 1.1e-15 of each
gradient's largest value on every scored draw.

## Baseline

`baseline/kernel.py` is the backward of `ModernBertMLP.forward` from the pinned Transformers file, in eager PyTorch; no
production kernel computes it, so the port is the baseline and **the score is the speedup over it**. `run()` recomputes
only what the backward reads, the `Wi` product and `h` (lines 89-90), not `Wo`'s output; it forms
`grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and takes
`grad_x` and `grad_w_up` with `torch.autograd.grad` from `h`: bfloat16 GEMMs with float32 accumulation and bfloat16
elementwise steps, as a training step with activation recomputation runs the block. Its outputs are bitwise those of
autograd through the whole bfloat16 module (`Wo.weight` the transposed view of `w_down`), and bitwise repeatable, on
every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.108 ms |
| 512 | 0.141 ms |
| 2048 | 0.240 ms |
| 8192 | 0.626 ms |
| 16384 | 1.12 ms |
| 32768 | 2.14 ms |
| 65536 | 4.07 ms |

## Workloads

`n_tokens` is a training micro-batch of the ModernBERT-large encoder on one device, batch x sequence length flattened
(batch 1-64, sequence 128-8192), from 128 to 65536 tokens (8 x 8192); the MLP treats every token alone. The 49 cases:

- Seven performance cases, 128, 512, 2048, 8192 (1 x 8192, the inventory's long-encode point), 16384 (32 x 512, its
  training point), 32768 and 65536 tokens, which are also checked.
- 42 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 65536, and of 32 to 2048 both
  in [4096, 8192) and in [32768, 65536] for the weight gradients' sums over tokens; one past 128 and 4096; 31 past a
  multiple of 2048 (2079, 20511 and 49183); tails of more than half a 128- and a 256-token tile in every factor-of-4
  span of the performance sizes; and partial last tiles of 1, 2 and 255 rows past a multiple of 256 at the largest sizes
  (63489, 63490 and 65535 tokens).

The largest timed and the largest checked case is 65536 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x` is the `mlp_norm` LayerNorm (no bias, epsilon 1e-5) of a synthetic residual stream: normal, each channel scaled by
  `exp(0.2 z)` (z standard normal), normalized to unit mean square, plus a shared component of norm 16 (the residual
  stream's mean direction). The norm weight is normal, mean 0.45 and standard deviation 0.05, with 2 channels at 0.02
  and 2 at 1.2.
- `w_up` (`Wi.weight`): gate rows normal with standard deviation 0.068, each scaled by `exp(0.15 z)`, up rows 0.072,
  each scaled by `exp(0.1 z)`. 16 random detector units have gate rows of norm 4.4; 32 near-tail units have their gate
  rows' component along the mean direction of `x` set for a mean gate of 3.5 to 4.5 in magnitude (16 on each side;
  measured means 3.2 to 4.6), where GELU and its derivative are close to 0 or to `g` and 1 but equal to neither.
- `w_down` (`Wo.weight^T`): normal with standard deviation 0.072, each row scaled by `exp(0.1 z)` and each column by
  `exp(0.05 z)`; the detectors' rows are 1/32 of that and the positive near-tail units' 1/4, so that the ordinary units
  carry at least 98.8% of `grad_x`'s energy on every scored draw and at least 83.3% of every nonzero row's.
- One token in 128 (at least two per case) is a spike token: a share of 0.6 to 1 of its residual's norm lies along one
  detector's gate row, with alternating signs, so that detector's pre-activation is 35.0 to 64.5 in magnitude, in GELU's
  saturated tails; no other pre-activation passes 10.8.
- `grad_out` is normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling); a
  fair coin per draw multiplies it by 2^12, a token-sum loss's magnitude (45 of the 98 scored draws, 12 of the 26 from
  32768 tokens up). A spike token's row is 2^-8 times that; one other token in 8 (a quiet, confidently predicted token)
  has its row 2^-20 times that; the last 256 tokens' rows are 8 times larger, so that every case's last tokens show in
  the weight gradients; and one token in 512 (at least one; drawn last) has a zero row, as tokens left out of the loss
  do. The last 64 tokens hold no spike, quiet or zero-row token.

The weight scales and spreads follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the pinned
revision; the activations and gradients are synthetic, and no weight values are in the task.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference 47.6 to
48.0 dB for each output over the scored and fresh draws) and is bitwise repeatable. A correct kernel may round at fewer
or other points: the bounds were measured on nine implementations that do (a fused GeGLU backward rounding `h`,
`grad_gate` and `grad_up` once each, float32 `gate` and `up` or float32 throughout, weight gradients accumulated in
float32 in one pass or in partial sums over the tokens, `grad_x` as two float32 products, a contiguous `Wo.weight`), on
both scored draws of every case, on 1061 fresh draws and, for four of them, on 3000 more of 128 to 160 tokens. Each `k`
is the smallest integer at which a fraction below one row (for `grad_x`, at the largest size) keeps every such
implementation within the bound with its errors doubled: on every draw at most half of the admitted elements exceed `k`,
and no other element needs more than `k / 2`. The fused GeGLU backward sets each bound:

- `grad_x`: `k = 7`, `max_violation_fraction = 8e-6` (one element at 128 tokens, 536, about half of one 1024-element
  token row, at 65536). It needs `k` = 4.4 to have no violation, the others at most 3.1, and no draw has more elements
  above 3.5 than the fraction admits. A token row zeroed or scaled by 0.8 fails at every size.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 8e-5` (429 elements in every case, under half of one 1024-element
  row). Its columns follow the channels of `x`, whose largest RMS reaches 4.9 times the median channel's; the fused
  backward errs most there, while the baseline's row RMS follows the other columns: up to 337 elements of a draw need
  more than 4 and up to 10 more than 8 (at most 2.3 times the bound).
- `grad_w_down`: `k = 8`, `max_violation_fraction = 5e-5` (134 elements in every case): up to 95 elements of a draw
  above 4 and 4 above 8.

Leaving the tokens past the last multiple of 64, 128 or 256 out of one output alone (`grad_x`'s rows or either weight
gradient's sum) fails every draw that has such tokens.
