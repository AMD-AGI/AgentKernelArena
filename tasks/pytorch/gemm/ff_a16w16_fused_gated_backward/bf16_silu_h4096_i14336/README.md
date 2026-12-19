# Backward of the Llama 3.1 8B SwiGLU MLP (bf16, hidden 4096, intermediate 14336)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `llama_3_1_8b` (`meta-llama/Llama-3.1-8B-Instruct` at
  revision `0e9e39f249a16976918f6564b8830bc894c89659`) and `llama_3_2_11b_vision`
  (`meta-llama/Llama-3.2-11B-Vision-Instruct` at revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`, its
  `text_config`): both give `hidden_size` 4096, `intermediate_size` 14336 and `hidden_act` "silu", without MLP biases.
- Block `LlamaMLP` (`model.layers.*.mlp`), `src/transformers/models/llama/modeling_llama.py` lines 152-165 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`, with `ACT2FN["silu"]` (`SiLUActivation`,
  `src/transformers/activations.py` lines 92-103). Llama 3.2 11B Vision's `MllamaTextMLP`
  (`src/transformers/models/mllama/modeling_mllama.py` lines 578-592) computes the same function. This task is the
  block's vector-Jacobian product.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the block holds 57.6% of each model's training
  floor, 66.6% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:14336]^T,  up = x @ w_up[14336:]^T,  h = silu(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 4096], w_up [28672, 4096] (gate rows first), w_down [14336, 4096], grad_out [n_tokens, 4096]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * silu(gate),  grad_gate = grad_h * up * silu'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 4096]
          grad_w_up = [grad_gate | grad_up]^T @ x          [28672, 4096]
          grad_w_down = h^T @ grad_out                     [14336, 4096]
```

All tensors are bfloat16. The inputs are the forward operator `ff_a16w16_fused_gated`'s, in its layouts (`w_up` is
`gate_proj.weight` over `up_proj.weight`; `w_down` is the transpose of `down_proj.weight`), followed by `grad_out`; the
weight gradients take the same layouts. Nothing the forward saved is given: `gate` and `up` are recomputed from `x`.
There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through `LlamaMLP.forward` (lines 163-165) in float64 from the bfloat16
inputs, 8192 tokens at a time (the weight gradients summed in float64 over the chunks), with no intermediate rounding.
Checked once against the pinned Transformers `LlamaMLP` and `MllamaTextMLP` built in float64 with this task's weights
and `.backward()`: equal to within 1e-14 of each gradient's largest value on both draws of 128, 4093 and 32768 tokens.

## Baseline

`baseline/kernel.py` is the backward of `LlamaMLP.forward` from the pinned Transformers file, in eager PyTorch. No
production kernel computes this backward at the block's granularity, so the port is the baseline and **the score is the
speedup over it**. `run()` recomputes what the backward reads and the task does not give, the `gate_proj` and `up_proj`
products and `h` (line 164), and not the down projection's output, which no gradient needs. It forms
`grad_h = grad_out @ w_down^T` and `grad_w_down = h^T @ grad_out` as autograd's matrix-product backward does and takes
`grad_x` and `grad_w_up` with `torch.autograd.grad` from `h`: bfloat16 GEMM outputs with float32 accumulation,
bfloat16 elementwise steps (SiLU's derivative applied in float32 and rounded once), and `grad_x` the bfloat16 sum of
the gate and up branches, as a training step with activation recomputation runs the block. Its outputs are bitwise
those of the bfloat16 `LlamaMLP` and `MllamaTextMLP` differentiated with `.backward()` (the halves of `w_up` and the
transposed view of `w_down` as their weights), and bitwise reproducible, on every scored draw.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.479 ms |
| 512 | 0.816 ms |
| 2048 | 1.92 ms |
| 4093 | 3.33 ms |
| 8192 | 6.18 ms |
| 16384 | 12.1 ms |
| 32768 | 24.5 ms |

## Workloads

`n_tokens` is a training micro-batch of either model on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens (for example 4 x 8192); the MLP treats every token alone. The 44 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked.
- 37 correctness-only cases: every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768; odd multiples of 32
  to 2048 both in [4096, 8192) and in [16384, 32768], for the weight gradients' sums over tokens; one token past 128
  and 4096, 5 past 8192, one short of 256, 31 past a multiple of 2048 (2079 and 20511), tails of more than half a
  128- and a 256-token tile, and 32741 (37 past a multiple of 64, below the axis maximum).

The largest timed and the largest checked case is 32768 tokens; it runs first, and large and small cases alternate.

## Inputs

All inputs are synthetic, drawn by `inputs.py`; no checkpoint statistics were read. Figures are over the 88 scored
draws, in float64 from the bfloat16 inputs.

- `x` is the post-attention RMS norm's output: channel c is `scale_c * (mean_c + n)` with n standard normal per token,
  `scale_c = exp(0.15 z)` and `mean_c = 0.5 z'`, normalized to unit mean square. The shared mean carries 19.1 to 21.0%
  of `x`'s energy (n_tokens times the squared norm of the mean over tokens, over the squared norm of `x`). One token in
  256 (at least two) is a spike token, whose values in 4 random channels are 32, with a fixed sign per channel.
- `w_up` is normal with standard deviation 1/sqrt(4096), each gate row scaled by `exp(0.12 z)` and each up row by
  `exp(0.08 z)`, a unit's two z correlated 0.6. Four disjoint random groups of units exercise SiLU's ranges:
  - 28 large units, whose gate rows are 32 times larger: their largest |gate| is 111.19 to 221.71 per draw, and in
    every draw some pass +88.7 and some -88.7, where `exp` of their magnitude overflows float32;
  - 224 moderate units, gate rows 5 times larger: 19.9 to 23.8% of their gates lie in [-8, -3] and 19.7 to 23.3% in
    [3, 8];
  - 224 off units, whose gate rows point against `x`'s mean direction: gate about -7 on every token (median -7.08 to
    -6.90, 96.3 to 97.5% in [-10, -5]), where SiLU and its derivative are small but not zero;
  - 224 on units, pointed along it: gate about 5.5 (median 5.41 to 5.61, 84.6 to 86.8% in [4, 7]), where SiLU and its
    derivative approach the gate and 1 without reaching them.

  The other units' gates stay within |gate| 9.2.
- `w_down` is normal with standard deviation 1/sqrt(14336), each row scaled by `exp(0.1 z)`. The rows of the large
  units are 32 times smaller and those of the moderate and on units 6 times smaller, so that each of those units adds
  to `grad_x` about as much as an ordinary unit: the units outside the four groups carry 96.1 to 96.7% of `grad_x`'s
  energy, and its per-row bound scales with their part.
- `grad_out` is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in bfloat16 training
  without loss scaling, at which every element of `grad_h`, `grad_gate` and `grad_up` lies below float16's normal
  range. A fair coin, the generator's last draw, multiplies it by 2^12 (a token-sum loss's magnitude) on 43 of the 88
  scored draws, 10 of the 26 from 16384 tokens up. A spike token's row is 32 times smaller, so that its terms in the
  spike channels of `grad_w_up` are an ordinary token's size.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference 46.86
to 48.49 dB over the outputs and scored draws). A correct implementation that rounds at other points has errors of the
same size at other elements, so `k = 2` with no violation rejects it. The bounds come from the needs of correct
implementations on the scored draws and on named fresh draws, with a twofold margin:

- `grad_x`: `k = 4`, `max_violation_fraction = 8e-6`: 4 elements at 128 tokens and 1073, about a quarter of one
  4096-element token row, at 32768.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 6e-7`; `grad_w_down`: `k = 8`, `max_violation_fraction = 4.1e-7`.
  Each element sums over every token, and at the shortest cases a few tokens set some elements, so correct roundings
  need `k = 8` with a few elements past it. The sizes do not grow with `n_tokens`, so each fraction admits a fixed
  few elements in every case (70 and 24, far below one 4096-element row).
