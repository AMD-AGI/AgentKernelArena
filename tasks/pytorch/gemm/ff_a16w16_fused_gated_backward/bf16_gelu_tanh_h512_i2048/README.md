# Backward of the EmbeddingGemma 2 gated GELU MLP (bf16, hidden 512, intermediate 2048)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `embeddinggemma_2`: `google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, whose `config.json` (`text_config`) gives `hidden_size` 512,
  `intermediate_size` 2048 and `hidden_activation` "gelu_pytorch_tanh" for its 24 bidirectional encoder layers.
- Block `EmbeddingGemma2MLP` (the text encoder's `layers.*.mlp`),
  `src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines 156-169 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; this task is its vector-Jacobian product.
- In the Census v2 training inventory (MI355X, encoders at batch 32 x 512 tokens) the block holds 11.6% of
  EmbeddingGemma 2's training floor (`layers.0.mlp`, 20 sliding-window layers, 9.7%; `layers.5.mlp`, 4 global layers,
  1.9%; the same module), 66.4% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:2048]^T,  up = x @ w_up[2048:]^T,  h = gelu_tanh(gate) * up,  out = h @ w_down
          gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
inputs:   x [n_tokens, 512], w_up [4096, 512], w_down [2048, 512], grad_out [n_tokens, 512]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * gelu_tanh(gate),  grad_gate = grad_h * up * gelu_tanh'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 512]
          grad_w_up = [grad_gate | grad_up]^T @ x          [4096, 512]
          grad_w_down = h^T @ grad_out                     [2048, 512]
```

All tensors are bfloat16. The activation is Transformers' `gelu_pytorch_tanh`, the tanh approximation of GELU, not the
erf form; `gelu_tanh'` is its derivative. The inputs are the forward operator `ff_a16w16_fused_gated`'s (`w_up` stacks
`gate_proj.weight` over `up_proj.weight`; `w_down` is the transpose of `down_proj.weight`), then `grad_out`. Nothing
the forward saved is given; there is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `EmbeddingGemma2MLP.forward` (lines 167-169), with the tanh form of
GELU written out, in float64 from the bfloat16 inputs, 8192 tokens at a time, with no intermediate rounding. Checked
against Transformers' own `EmbeddingGemma2MLP` (EmbeddingGemma 2 text config, float64, this task's weights,
`.backward()`): equal to within 1.1e-14 of each gradient's largest value on every scored draw.

## Baseline

`baseline/kernel.py` is the backward of `EmbeddingGemma2MLP.forward` from the pinned Transformers file, in eager
PyTorch. No production kernel computes this backward at the block's granularity, so the port is the baseline and
**the score is the speedup over it**. `run()` recomputes `gate`, `up` and `h` (the argument of `down_proj` on line
168), not the down projection's output, which no gradient needs; it forms `grad_h` and `grad_w_down` as autograd's
matrix-product backward does and takes the other gradients with `torch.autograd.grad` from `h`: bfloat16 GEMM outputs
with float32 accumulation, bfloat16 elementwise steps (GELU's derivative applied in float32 and rounded once), and
`grad_x` the bfloat16 sum of the gate and up branches' products. Its outputs are bitwise those of autograd through
the whole bfloat16 module (given the views of `w_up` and `w_down` as weights), and bitwise repeatable, on every
scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.0728 ms |
| 512 | 0.0976 ms |
| 2048 | 0.143 ms |
| 8192 | 0.330 ms |
| 16384 | 0.605 ms |
| 32768 | 0.938 ms |

## Workloads

`n_tokens` is a training micro-batch of the EmbeddingGemma 2 encoder on one device, batch (1-64) x sequence length
(128-8192) flattened, from 128 to 32768 tokens (64 x 512 or 4 x 8192). The 58 cases:

- Six performance cases (also checked): 128, 512, 2048, 8192, 16384 (the inventory point, 32 x 512) and 32768.
- 52 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket from 128 up; an odd multiple of each power of two from 16 to 32768, and of
  each from 32 to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; one
  short of 144, 160, 192 and 256; one past 8192; 31 past a multiple of 2048 (2079 and 30751); tails of more than half
  a 128- and a 256-token tile in every factor-of-4 span of the timed sizes; and, just below the axis maximum, 32513,
  32514, 32515 and 32767 tokens (1, 2, 3 and 255 past a multiple of 256).
- Cases with suffixes carry input structure (see Inputs): `_masked` (300 and 30751 tokens) and `_hardtail` (32513,
  32515 and 32767 tokens).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x` (the pre-feedforward RMS norm's output): normal, plus a mean direction shared by all tokens (0.3 times a normal
  vector), each channel scaled by `exp(0.25 z)` (z standard normal), scales normalized to unit mean square. One token
  in 256 (at least one) is a spike token, its values in 4 fixed channels 16 times the median channel scale with a
  fixed sign per channel (14.625 to 15.375).
- `w_up`: normal with standard deviation 1/sqrt(512), each gate row scaled by `exp(0.14 z)` and each up row by
  `exp(0.08 z)`, the gate and up rows of one unit sharing their z with correlation 0.2. Two groups of units differ:
  - 8 large units (1/256 of the gate rows, 16 times larger): 37.5 to 48.9% of their gates per draw lie past
    |gate| = 13.1, where the tanh's argument passes 90 (largest |gate| 43.6 to 130.8 per draw), so GELU and its
    derivative are exercised deep in both saturated tails.
  - 32 near-dead units: 0.3 times an ordinary gate row minus a multiple of the mean direction of `x`, so their gates sit
    near -3.5 on every token (median -3.58 to -3.42 per draw, 70.0 to 80.4% of them between -5 and -3), where GELU's
    derivative is small but not zero.
  The other units' gates stay within |gate| 12.3.
- `w_down`: normal with standard deviation 1/sqrt(2048), each row scaled by `exp(0.07 z)`; the large units' rows are
  0.25 times the others, so the ordinary units carry 89.1 to 96.5% of `grad_x`'s energy per draw.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling) or, on
  a fair coin per draw, 2^-8 (a token-sum loss; 53 of the 116 scored draws, 20 of the 38 from 16384 tokens up). One
  token in 8 (a quiet token) has its row 2^-20 times that. The last min(256, n_tokens // 2) tokens hold no spike token,
  no quiet token and no zero row. In the `_masked` cases the rows of floor(n_tokens / 32) other ordinary tokens (tokens
  left out of the loss) are exactly zero, drawn last; in the `_hardtail` cases the last 256 tokens' rows are 16 times
  larger. Other cases have neither.

The row spreads and the gate/up correlation follow per-tensor statistics of the trained checkpoint (Apache-2.0) at the
pinned revision; the special units and tokens and the activations are synthetic. No weight values are in the task.

## Comparison

All three outputs use `baseline_relative` with `k = 8` and `max_violation_fraction` 1.6e-5 for `grad_x` (1 element at
128 tokens, 268, about half a 512-element token row, at 32768), 1e-4 for `grad_w_up` (209 of 2097152 elements, 0.41 of a
row) and 5e-5 for `grad_w_down` (52 of 1048576). The baseline rounds every GEMM output and elementwise step to bfloat16;
its SQNR against the bf16-rounded reference is 46.83 to 47.12 dB (`grad_x`), 47.65 to 47.91 (`grad_w_up`) and 47.25 to
49.16 (`grad_w_down`) over the scored and 848 fresh draws (128 to 32768 tokens). A correct kernel may round at fewer or
other points, and its errors then fall on other elements. The rule is the smallest integer `k` at which a fraction of at
most 2e-5 keeps every measured correct implementation within the bound on every draw with its errors doubled (at most
half of the admitted elements exceed `k`, no other element needs more than `k / 2`); no `k` up to 8 does here, so
`k = 8` (below). Measured on every scored and fresh draw: the module with contiguous weights; GELU, its derivative and
the products in float32 from the bfloat16 `gate`, `up` and `grad_h`, each GEMM operand rounded once (`grad_x` as one
GEMM or as the module's two GEMMs added in bfloat16); `gate`, `up` and `grad_h` kept in float32; every step in float32;
weight gradients summed as four float32 partials over tokens.

- `grad_x`: the module's two-GEMM form with float32 elementwise steps needs the most, 5.48; at `k = 8` no other
  element needs more than 4 on every draw but one fresh 128-token draw, which puts two elements above 4 where the
  fraction admits one. The fraction stays below one token row at every size.
- `grad_w_up` and `grad_w_down`: at 128 to 255 tokens a unit's row sums few tokens with heavy-tailed weights, and
  implementations that round `grad_gate`, `grad_up` and `h` once put up to 111 and 33 elements of a draw above 4
  (largest needs 18.93 and 7.81). The fractions admit those counts, with at most 4 and 0 elements above `k`.
