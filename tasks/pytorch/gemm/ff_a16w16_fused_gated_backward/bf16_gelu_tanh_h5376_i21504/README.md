# Backward of the Gemma 3 27B and Gemma 4 31B GELU-tanh MLP (bf16, hidden 5376, intermediate 21504)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `gemma_3_27b` (`google/gemma-3-27b-it` at revision
  `005ad3404e59d6023443cb575daa05336842228a`) and `gemma_4_31b` (`google/gemma-4-31B-it` at revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`): both `config.json`s (`text_config`) give `hidden_size` 5376 and
  `intermediate_size` 21504, and GELU's tanh form ("gelu_pytorch_tanh", set in Gemma 4's, the class default in Gemma
  3's).
- Blocks `Gemma3MLP` (`src/transformers/models/gemma3/modeling_gemma3.py` lines 120-133) and `Gemma4TextMLP`
  (`src/transformers/models/gemma4/modeling_gemma4.py` lines 1060-1076) of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, the same code with the same constants; this task is their vector-Jacobian
  product.
- In the Census v2 training inventory (MI355X, 1 x 4093 tokens) the block holds 50.3% of Gemma 3 27B's and 38.5% of
  Gemma 4 31B's training floor, 66.6% of it in the backward.

## Interface

```text
forward:  gate = x @ w_up[:21504]^T,  up = x @ w_up[21504:]^T,  h = gelu_tanh(gate) * up,  out = h @ w_down
inputs:   x [n_tokens, 5376], w_up [43008, 5376], w_down [21504, 5376], grad_out [n_tokens, 5376]
outputs:  grad_h = grad_out @ w_down^T
          grad_up = grad_h * gelu_tanh(gate),  grad_gate = grad_h * up * gelu_tanh'(gate)
          grad_x = [grad_gate | grad_up] @ w_up            [n_tokens, 5376]
          grad_w_up = [grad_gate | grad_up]^T @ x          [43008, 5376]
          grad_w_down = h^T @ grad_out                     [21504, 5376]
gelu_tanh(g) = 0.5 g (1 + t),  t = tanh(sqrt(2 / pi) (g + 0.044715 g^3))
gelu_tanh'(g) = 0.5 (1 + t) + 0.5 g (1 - t^2) sqrt(2 / pi) (1 + 3 * 0.044715 g^2)
```

All tensors are bfloat16. GELU is its tanh approximation ("gelu_pytorch_tanh"), not the erf form: the form and its
derivative are part of the contract. The inputs are the forward operator `ff_a16w16_fused_gated`'s (`w_up` stacks
`gate_proj.weight` over `up_proj.weight`; `w_down` is the transpose of `down_proj.weight`) and `grad_out`; nothing the
forward saved is given. There is no mutable state; `n_tokens` is the only varying axis.

## Reference

`reference.py` runs `torch.autograd.grad` through the module's forward (lines 1074-1076) in float64 from the bfloat16
inputs, with `gelu_tanh` written out in its tanh form and no intermediate rounding, 8192 tokens at a time. Checked
against Transformers' `Gemma3MLP` and `Gemma4TextMLP` in float64 with the task's weights (`.backward()`): within 8.2e-15
of each gradient's largest value on both scored draws of every case.

## Baseline

`baseline/kernel.py` is the backward of `Gemma4TextMLP.forward` in eager PyTorch. No production kernel computes this
backward at the block's granularity, so the port is the baseline and **the score is the speedup over it**. `run()`
recomputes only what the backward reads, `gate`, `up` and `h` (the argument of `down_proj` on line 1075), not the down
projection's output, and takes the gradients as autograd does (`grad_h` and `grad_w_down` as the down projection's two
products, the rest with `torch.autograd.grad` from `h`): bfloat16 GEMM outputs with float32 accumulation, bfloat16
elementwise steps (GELU's derivative evaluated in float32 and rounded once), and `grad_x` the bfloat16 sum of the gate
and up branches' products. Its outputs are bitwise those of both bfloat16 modules' `.backward()` (with
`down_proj.weight` the transposed view of `w_down`) and bitwise repeatable.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 0.790 ms |
| 512 | 1.25 ms |
| 2048 | 3.38 ms |
| 4093 | 6.30 ms |
| 8192 | 12.1 ms |
| 16384 | 24.0 ms |
| 32768 | 47.5 ms |

## Workloads

`n_tokens` is a training micro-batch of either model on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192), from 128 to 32768 tokens; the MLP treats every token alone. The 56 cases:

- Seven performance cases (also checked): 128, 512, 2048, 4093 (the inventory point), 8192, 16384 and 32768 tokens.
- 49 correctness-only cases: every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 1024
  tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768, and of each from 32 to
  2048 in [4096, 8192) and in [16384, 32768] (the weight gradients sum over tokens); sizes one past 128 and 4096, 5 past
  8192, and 31 past a multiple of 2048 (2079, 30751). At the largest sizes the token count ends 1, 3, 31 and 255 rows
  past a multiple of 256 (32513, 32515, 30751, 32767): the last 64-, 128- or 256-row tile of a long input holds 1, 3,
  31, 63, 127 or 255 rows.
- Two of them, 2058 and 25954 tokens (suffix `_masked`), hold exactly zero `grad_out` rows (see Inputs).

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the scored draws.

- `x`, standing for the pre-feedforward RMS norm's output: normal plus a mean direction shared by every token (0.3 times
  a normal vector), each channel scaled by `exp(0.25 z)` (z standard normal; unit mean square). One token in 256 (at
  least one) is a spike token, 16 times the median channel scale in 4 fixed channels with fixed signs. One other token
  in 1024 (at least one) is a massive-activation token, +-4096 to +-16384 (log-uniform) in the first spike channel: its
  `h` passes 65504, the float16 maximum, in every draw (1 to 9871 elements per draw).
- `w_up`: normal with standard deviation 1/sqrt(5376), each row scaled by `exp(0.15 z)`. A random 1/512 of the gate rows
  (42 of 21504) are 16 times larger: their gates pass +-14 in every draw (largest |gate| 65.6 to 116.5 per draw outside
  the massive-activation tokens), so GELU and its derivative are exercised in both saturated tails. 256 other gate rows
  are near-dead units: 0.3 times an ordinary row minus a multiple of the mean direction of `x` (both without the spike
  channels), so that their gates sit near -3.5 for every token (mean -3.54 to -3.45 per draw), where GELU's derivative
  is small but not zero; their rows of `grad_w_up` and `grad_w_down` depend on its tail.
- `w_down`: normal with standard deviation 1/sqrt(21504), each row scaled by `exp(0.2 z)`; the large units' rows are 4
  times smaller, so that they carry 2.5 to 4.4% of `grad_x`'s energy per draw.
- `grad_out`: normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
  scaling, or, on a fair coin per draw, 2^-8 (a token-sum loss's; 58 of the 112 scored draws, 12 of the 36 from 16384
  tokens up). A massive-activation token's row is scaled by 5376 / spike^2, so that its terms in `grad_w_down` are as
  large as an ordinary token's, and one other token in 8 (a quiet token) has its row 2^-20 times that. In the `_masked`
  cases the rows of floor(n_tokens / 32) ordinary tokens (tokens left out of the loss) are exactly zero, drawn last;
  other cases have no zero row. The last 64 tokens of every case are ordinary tokens.

The row spreads follow per-tensor statistics of Gemma 4 31B's trained checkpoint (Apache-2.0) at the pinned revision;
the large and near-dead units, the special tokens and the activations are synthetic. No weight values are in the task.

## Comparison

The baseline rounds every GEMM output and elementwise step to bfloat16 (SQNR against the bf16-rounded reference 46.9 to
47.1 dB for `grad_x`, 47.7 to 47.9 for `grad_w_up` and 47.8 to 48.4 for `grad_w_down` over the 112 scored and 900 other
draws). A correct implementation that rounds at other points errs as much at other elements, so `k = 2` with no
violation rejects it. Implementations of that kind ran on every draw: fused epilogues that apply GELU, its derivative
and the products in float32 to the bfloat16 GEMM outputs and round `h`, `grad_gate` and `grad_up` once (also with the
weight gradients summed over 4096-token chunks in float32, and with `grad_x` and `grad_h` each as two float32 halves of
their reductions), `gate`, `up` and `grad_h` kept in float32, every step in float32, and the module's roundings with
float32 GEMMs or other GEMM kernels. Each bound holds two margins for all of them on every draw: at most half of the
admitted elements exceed `k`, and outside the admitted elements none needs more than `k / 2`, so the elementwise check
would still pass every one of them with its errors doubled. Each `k` is the smallest integer at which a fraction of at
most 2e-5 gives these margins, except for `grad_w_up`, which needs more at any `k`.

- `grad_x`: `k = 6`, `max_violation_fraction = 1e-5` (6 elements at 128 tokens, 1761, a third of one 5376-element token
  row, at 32768). `k = 5` needs 2.16e-5.
- `grad_w_up`: `k = 8`, `max_violation_fraction = 3.5e-5`; `grad_w_down`: `k = 8`, `max_violation_fraction = 2e-5`
  (`k = 7` needs 3.88e-5). These fractions admit 8092 and 2312 elements in every case; correct implementations differ
  most at 128 tokens, where each element sums the fewest tokens, and there the fused epilogues put up to 6823 elements
  of `grad_w_up` past `k / 2 = 4` (`k = 8` is the largest `k` a bound may take).
