# RMSNorm backward of Gemma 3 27B in training (bfloat16, hidden size 5376, scale `1 + weight`)

The vector-Jacobian product of the decoder layers' RMSNorm `out = (1 + weight) * x * rsigma`,
`rsigma = rsqrt(mean(x^2) + 1e-6)` per token. With `s = 1 + weight` and `x_hat = x * rsigma`:

```text
grad_x      = rsigma * (grad_out * s - x_hat * mean(grad_out * s * x_hat))   over the hidden axis, rounded to bfloat16
grad_weight = sum over tokens of grad_out * x_hat                             rounded to bfloat16
```

The module forms `1 + weight`, `x_hat` and both gradients in float32 and rounds each output once. `rsigma` is not an
input: an implementation recomputes it from `x`.

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  `config.json` `text_config`: `hidden_size` 5376, 62 decoder layers, bfloat16). The config does not set `rms_norm_eps`,
  so `Gemma3TextConfig`'s default of 1e-6 applies.
- Phase `train`, direction backward. Block: `Gemma3RMSNorm`, the decoder layers' `input_layernorm`,
  `post_attention_layernorm`, `pre_feedforward_layernorm` and `post_feedforward_layernorm`.
- Inventory (MI355X, batch 1 x 4093 tokens): the four norms are 5.62%, 5.62%, 5.40% and 5.40% of the model's training
  floor, 22.0% together; 73.5% of that is this backward.

## Interface

- Inputs: the forward's input `x [n_tokens, 5376]` bfloat16, the stored norm weight `weight [5376]` bfloat16 (the module
  scales by `1 + weight`) and the output gradient `grad_out [n_tokens, 5376]` bfloat16.
- Outputs: `grad_x [n_tokens, 5376]` bfloat16 and `grad_weight [5376]` bfloat16, the weight's dtype. No state is
  updated.
- The epsilon is a constant of the task, 1e-6, not an input.

## Reference

`reference.py` computes `rsigma` from `x` and both gradients in float64, 16384 tokens at a time (`grad_weight` summed in
float64 over the chunks), with nothing rounded. It is the gradient of `Gemma3RMSNorm._norm` and `forward` (lines 142-143
and 145-150 of the class at lines 136-153 of `src/transformers/models/gemma3/modeling_gemma3.py`,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). Check: `torch.autograd.grad` through the pinned
module run in float64 (its `.float()` casts promoted) agreed within 2.2e-16 (`grad_x`) and 7.3e-16 (`grad_weight`) of
the largest element on every scored draw on MI355X.

## Baseline

`baseline/kernel.py` is the backward of `Gemma3RMSNorm._norm` and `forward` of the pinned file, written out in the order
and at the rounding points of the module's autograd graph, with the epsilon as a constant. It recomputes the mean
square, `rsigma` and `x_hat`, which the backward reads, and does not compute the forward output. Both outputs are
bitwise equal to `torch.autograd.grad` through the pinned module in bfloat16 on every scored draw. No production kernel
on `main` computes this block alone: its RMSNorm backward kernels multiply by the weight itself. **The score is the
speedup over this port.**

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing); the bytes are
`x` and `grad_out` read and `grad_x` written once:

| Tokens | Bytes | Baseline |
| ---: | ---: | ---: |
| 128 | 4.13 MB | 84.6 us |
| 2048 | 66.1 MB | 293.9 us |
| 4093 | 132.0 MB | 480.8 us |
| 8192 | 264.2 MB | 959.0 us |
| 16384 | 528.5 MB | 1.883 ms |
| 32768 | 1.06 GB | 3.644 ms |
| 65536 | 2.11 GB | 7.196 ms |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (batch 1-64, sequence 128-8192), flattened because the
norm acts on each token alone; the axis runs from 128 to 65536 tokens (8 x 8192).

- Seven performance cases: 128, 2048, 4093 (the inventory point), 8192, 16384, 32768 and 65536 tokens. The largest timed
  and checked size is 65536.
- 49 correctness-only cases. Together with the performance cases they cover every residue of the token count modulo 32,
  every residue modulo 4 in each power-of-two bucket from 1024 up, an odd size in each bucket from 128 up, an odd
  multiple of every power of two from 16 to the axis maximum, odd multiples of 32 to 2048 both in `[4096, 8192)` and in
  `[32768, 65536]` (`grad_weight` sums over the tokens), tails past half a 128- and a 256-token tile in each factor-of-4
  span of the timed sizes, 31 past a multiple of 2048 (2079, 49183), and 65281, 65283 and 65535 (1, 3 and 255 past a
  multiple of 256) and 65522 (18 past a multiple of 32) next to the axis maximum.
- Cases are listed largest first, large and small alternating.

## Inputs

All three come from `inputs.py`.

- `x`: per token a scale `2^U(-9, 6)`, stratified over the tokens (one exponent in each of `n_tokens` equal slices of
  the range, in random order), times a per-channel scale `exp(0.25 z)` times (a per-channel mean `m_c` plus a standard
  normal), `m_c = 0.5 z` (8 channels `+-1`): a mean direction every token shares. One token in 256 (at least one)
  carries a massive activation of `2^U(7, 11)` times its scale in two channels.
- `weight` is drawn through its scale `1 + weight`: a median of `2^U(-5, 6)` with a log-normal spread `exp(z)`; 84
  channels near zero (`U(-0.02, 0.02)` times their value), 42 negative and 21 `2^U(3, 6)` times larger; `weight` is the
  scale minus one, rounded to bfloat16. The weight is synthetic: the Gemma license rules out reading the checkpoint's
  values, and the config's initialization (zeros) would hide the offset.
- `grad_out`: normal with standard deviation `g` times a per-token scale `2^U(-2, 2)`. `g` is a fair coin per draw:
  `2^-20` (a token-mean loss) or `2^-8` (a token-sum loss). One row in 8 (not a massive token) adds a component of its
  size along `x_hat`, so the projection term of `grad_x` is as large as the direct term there; another row in 8 is
  `2^-20` times smaller (a confidently predicted token). After the coin, one row in 128 (at least one) is set to zero (a
  token left out of the loss). The last 256 tokens (the last half below 512 tokens) hold no small or zero row and take
  the per-token scale `2^U(1, 2)`.
- On the scored draws the epsilon moves `rsigma` by more than 2^-9 in 17.4 to 19.0% of each draw's rows and by more than
  1% in 9.61 to 11.2%; `rsigma` runs from 0.000486 to 406. `x` passes float16's 65504 in both draws of 20 cases (6144,
  8193, 8206, 16405, 20480, 24563 and every case from 32768 tokens up) and in one draw of 8 more. 55 of the 112 draws
  take the token-sum magnitude, 11 of the 28 from 32768 tokens up; the 65536-token case takes one of each.

## Comparison

Both outputs keep the default bound, `baseline_relative` with `k` 2 and no violation admitted. The baseline rounds each
output once from float32, so the bound at an element is at least `k` times its distance to the nearest bfloat16 value,
plus `2^-8` of its magnitude. The implementations measured round each output once from float32 or float64 arithmetic, in
the fused form `rsigma * (grad_out * s - x_hat * mean(grad_out * s * x_hat))` or in autograd's order, with `rsqrt` or a
division, statistics in float32 or float64, and the token sum of `grad_weight` in several orders (sequential per-program
partials over a grid stride, contiguous blocks, a matrix product, float64); on the scored draws and 579 fresh ones they
stayed within 0.333 of the bound in both outputs, within 0.666 with their errors doubled, and their bias statistic below
0.84 of the bias test's threshold. Forming `1 + weight` in bfloat16, or rounding `grad_out * (1 + weight)`, `x_hat`,
`rsigma` or partial sums of `grad_weight` to bfloat16, adds a rounding the module does not do: such implementations fail
on every scored draw.
