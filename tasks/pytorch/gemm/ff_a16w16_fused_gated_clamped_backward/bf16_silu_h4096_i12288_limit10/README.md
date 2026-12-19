# Backward of the GLM-5.3-Flash dense-layer clamped SwiGLU MLP (bf16, hidden 4096, intermediate 12288, limit 10)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `glm_5_3_flash`: `zai-org/GLM-5.3-Flash` at revision
  `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, whose `config.json` (`text_config`) gives `hidden_size` 4096,
  `intermediate_size` 12288, `hidden_act` "silu", `swiglu_limit` 10.0 and dense MLPs in layers 0-2
  (`first_k_dense_replace` 3) of its 45 decoder layers.
- Block `Glm5NextTextMLP` (`model.layers.{0,1,2}.mlp`), `src/transformers/models/glm5_next/modeling_glm5_next.py`
  lines 86-104 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its
  vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the three dense layers' `Glm5NextTextMLP` hold
  0.18% of GLM-5.3-Flash's training floor, 67% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:12288]^T,  up = x @ w_up[12288:]^T
          h = silu(min(gate, 10)) * clamp(up, -10, 10),  out = h @ w_down
inputs:   x [n_tokens, 4096], w_up [24576, 4096] (gate rows first), w_down [12288, 4096], grad_out [n_tokens, 4096]
outputs:  grad_h      = grad_out @ w_down^T
          grad_up     = grad_h * silu(min(gate, 10))                where |up| <= 10, else 0
          grad_gate   = grad_h * clamp(up, -10, 10) * silu'(gate)   where gate <= 10, else 0
          grad_x      = [grad_gate | grad_up] @ w_up                [n_tokens, 4096]
          grad_w_up   = [grad_gate | grad_up]^T @ x                 [24576, 4096]
          grad_w_down = h^T @ grad_out                              [12288, 4096]
```

All tensors are bfloat16. `w_up` stacks `gate_proj.weight` over `up_proj.weight` and `w_down` is the transpose of
`down_proj.weight`; the gradients take the same layouts. The limit 10 is the config's `swiglu_limit`, a constant.
Nothing the forward saved is given. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `Glm5NextTextMLP.forward` (lines 98-104) in float64 from the
bfloat16 inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate
rounding. Checked once against the pinned Transformers `Glm5NextTextMLP` built from the GLM-5.3-Flash config in
float64 with this task's weights and `.backward()`: equal to within 9e-15 of each gradient's largest value on both
draws of 128, 268, 4093 and 32768 tokens.

## Baseline

`baseline/kernel.py` is the backward of `Glm5NextTextMLP.forward` from the pinned Transformers file, with
`ACT2FN["silu"]` (`SiLUActivation.forward`, `src/transformers/activations.py` lines 102-103), in eager PyTorch. No
production kernel computes this backward at the block's granularity, so the port is the baseline and **the score is
the speedup over it**. `run()` recomputes what the backward reads and the task does not give, the gate and up
projections, their clamps and `h` (lines 99-104 up to `down_proj`'s input), not the down projection's output. It
forms `grad_h` and `grad_w_down` as autograd's matrix-product backward does and takes `grad_x` and `grad_w_up` with
`torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation and bfloat16 elementwise steps (SiLU
and its derivative evaluated in float32, each rounded once). Its outputs are bitwise those of autograd through the
whole bfloat16 module given `down_proj.weight` as the transposed view of `w_down`, and bitwise reproducible, on every
scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.453 ms |
| 512 | 0.715 ms |
| 2048 | 1.71 ms |
| 4093 | 2.95 ms |
| 8192 | 5.77 ms |
| 16384 | 11.3 ms |
| 32768 | 22.4 ms |

## Workloads

`n_tokens` is a training micro-batch of GLM-5.3-Flash on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens; the MLP treats every token alone and the weight gradients sum over all
of them. Seven of the 43 cases are performance cases, which are also checked: 128, 512, 2048, 4093 (the inventory
point, batch 1 x 4093), 8192, 16384 and 32768 tokens. The other 36 are correctness-only. Together the cases hold:

- every residue modulo 16, every residue modulo 4 in each power-of-two bucket from 1024 tokens up, and an odd size in
  every bucket;
- an odd multiple of each power of two from 16 to 32768, and odd multiples of 32 to 2048 both in [4096, 8192) and in
  [16384, 32768], for the weight gradients' sums over tokens;
- 129, 4097 and 8193, one past 128, 4096 and 8192; 8191; 11519, one short of multiples of 144, 160, 192 and 256; 2059
  and 16387, 11 and 3 past multiples of 2048; 553, 41 past a 256-token block; in each factor-of-4 span of the
  performance sizes a tail of more than half a 128- and a 256-token tile; and 32741, 27 below the axis maximum;
- deep-off units (Inputs) in two cases, 268 and 18432 tokens (ids ending in `_deepoff`).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; figures are over both scored draws of every case.

- `x` stands for the post-attention RMS norm's output: per channel `s_c n + m_c`, `n` standard normal per token,
  `s_c = exp(0.15 z)` normalized to a unit mean square, a mean direction `m_c = 0.3 s_c z'` (z, z' standard normal).
  One token in 256 (at least two) is a spike token: +-32 in 4 fixed channels.
- `w_up` is normal with standard deviation 1/sqrt(4096), each gate row scaled by `exp(0.3 z)` and each up row by
  `exp(0.25 z)`, a unit's two z correlated at -0.6, with four groups of units:
  - 96 clamped units with gate and up rows 16 times larger: their gates pass 10 in 24.0 to 29.2% of their elements
    and their |up| passes 10 in 51.4 to 57.0%, so the clamps act on 0.343 to 0.368% of all gate and up elements in
    every draw;
  - 24 large units with gate rows 32 times larger: the largest |gate| of a draw lies between 135.10 and 541.75, past
    88.7 in every draw;
  - 192 off units and 192 on units whose gate rows point against or along the mean direction of `x`, so their gates
    sit near -7 and 5.5 on every token (medians -7.08 to -6.94 and 5.44 to 5.57 per draw): SiLU's near tails carry
    their whole rows of the weight gradients;
  - in the two `_deepoff` cases, 24 deep-off units with gates near -14 (medians -14.04 to -13.95 per draw).
- `w_down` is normal with standard deviation 1/sqrt(12288), each row scaled by `exp(0.09 z)`; the clamped, large and
  on units' rows are 0.02, 0.125 and 0.3 times as large, so those units carry a small share of every `grad_x` row
  (a row's RMS over that of the other units' part: median 1.040 to 1.047 per draw, at most 1.34).
- The row spreads and the gate/up correlation lie within the per-layer statistics of the trained checkpoint (MIT) at
  the pinned revision (512 gate and up rows and 256 `down_proj` rows of each dense layer, read by HTTP range and
  dequantized with their FP8 block scales): SDs of ln(row RMS) 0.12 to 0.40 (gate) and 0.11 to 0.35 (up), correlation
  -0.29 to -0.87, SD of ln(column RMS) of `down_proj` 0.07 to 0.10. The groups of units above are synthetic.
- `grad_out` is normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
  scaling, or 2^-8, a token-sum loss's (34 of the 86 scored draws, 11 of the 26 from 16384 tokens up), chosen per
  draw. Spike tokens' rows are 32 times smaller, one other token in 8 has its row a further 2^-20 smaller, and one
  token in 64 (not a spike token and not the last token) has an all-zero row.
- Last, every token with a gate within 0.0625 of 10 or an up within 0.0625 of -10 or 10 (in float64 from the bfloat16
  inputs) has its row of `x` redrawn until none has, since the clamps' derivative jumps there; every gate and up value
  then lies at least 0.0625 from a limit, so the clamps' convention at the limit never matters.

## Comparison

- `grad_x`: `k = 3`, `max_violation_fraction = 1.15e-5`: 6 elements at 128 tokens and 1543, 0.38 of one
  4096-element token row, at 32768; twice the largest need at `k = 3`, 3 elements at 128 tokens.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 6.6e-7`; `grad_w_down`: `k = 8`, `max_violation_fraction = 3e-7`.
  Their sizes do not grow with `n_tokens`, so the fractions admit a fixed 66 and 15 elements in every case, far below
  one 4096-element row: about three times the largest need at `k = 8`, 22 and 5 elements at 128 tokens, where each
  element sums the fewest tokens.

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference 46.89
to 46.95 dB for `grad_x`, 47.68 to 47.76 for `grad_w_up`, 51.38 to 51.68 for `grad_w_down` over the scored draws). A
correct implementation that rounds at other points errs by as much at other elements, so `k = 2` with no violation
rejects it. The needs are those of such implementations over the scored draws and 2710 named fresh draws.
