# Backward of the Phi-4 SwiGLU MLP (bf16, hidden 5120, intermediate 17920)

The vector-Jacobian product of Phi-4's feed-forward block, `Phi3MLP` in Hugging Face Transformers, as a training
step runs it. The forward is

```text
[gate | up] = x @ w_up^T             x [n_tokens, 5120], w_up [35840, 5120] (gate rows first)
h           = up * silu(gate)        [n_tokens, 17920]
out         = h @ w_down             w_down [17920, 5120] = down_proj.weight^T
```

and, given `grad_out [n_tokens, 5120]`, the task returns the gradient of every floating-point input and parameter:

```text
grad_h      = grad_out @ w_down^T
grad_up     = grad_h * silu(gate)
grad_gate   = grad_h * up * silu'(gate)        silu'(g) = s * (1 + g * (1 - s)), s = sigmoid(g)
grad_x      = [grad_gate | grad_up] @ w_up      [n_tokens, 5120]
grad_w_up   = [grad_gate | grad_up]^T @ x       [35840, 5120]
grad_w_down = h^T @ grad_out                    [17920, 5120]
```

All inputs and outputs are bfloat16. Nothing the forward saved is given: an implementation recomputes `gate` and `up`
from `x`, as activation recomputation does. The forward's output is not needed.

## Census origin

- Census record: subset `model`, model `phi_4`, phase `train`, direction `backward`, block `Phi3MLP`.
- Model: `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, `config.json`):
  `hidden_size` 5120, `intermediate_size` 17920, `hidden_act` "silu", 40 decoder layers.
- Block: `model.layers.*.mlp`, class `Phi3MLP`, `src/transformers/models/phi3/modeling_phi3.py` lines 49-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`.

## Interface

The inputs are those of the forward operator `ff_a16w16_fused_gated` (Phi-4's forward is
`tasks/pytorch/gemm/ff_a16w16_fused_gated/bf16_silu_h5120_i17920/`), followed by `grad_out`: `x`, the stacked
`gate_up_proj` weight `w_up` (gate rows `w_up[:17920]` over up rows `w_up[17920:]`, as `up_states.chunk(2, dim=-1)`
splits them) and `w_down` stored `[intermediate, hidden]`, the transpose of `down_proj.weight`. The outputs are
`grad_<name>` for `x`, `w_up` and `w_down`, each in its tensor's dtype and layout, so `grad_w_down` is the transpose
of `down_proj.weight.grad`.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward. The MLP acts on each token alone, so it
processes 8192 tokens at a time: `grad_x` is written per chunk and the weight gradients add up in float64 over the
chunks. No intermediate is rounded.

## Baseline

`baseline/kernel.py` is `Phi3MLP.forward` of the pinned file as a function of the input and the two weights
(`nn.Linear` calls as `F.linear`, `ACT2FN["silu"]` as `F.silu`), and `run()` takes its backward with
`torch.autograd.grad` and copies the three gradients into the outputs. It is eager PyTorch, as a training step
with activation recomputation runs the block: the recomputed forward (including the down projection, whose output
the backward does not use), then autograd's backward in bfloat16 with float32 GEMM accumulation and bfloat16
intermediates. The evaluator replays it as a captured CUDA graph. It is bitwise equal to the bfloat16
Transformers module given `down_proj.weight` as the same transposed view of `w_down` (17, 4093 and 9000 tokens). With
a contiguous `down_proj.weight` other GEMM kernels run and the roundings differ.

No production kernel for this backward is vendored: this PyTorch port is the task's baseline, and the
`baseline_relative` bounds are relative to this port's error.

Measured baseline (the evaluator's amortized cold-cache CUDA-graph timing, MI355X): 0.69 ms at 128 tokens, 5.8 ms at
4093, 181 ms at 131072.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length, flattened because nothing depends on sequence
boundaries. Of the 122 cases, nine are performance cases and the other 113 are correctness-only.

- The performance cases run from 128 to 131072 tokens (1024x): 128, 512, 2048, the inventory point 4093 and the
  powers of two from 8192 to 131072.
- Sizes that are neither powers of two nor multiples of 16, odd ones among them, from 129 tokens to seven tokens
  below the axis maximum: a partial tile at every power-of-two token tile from 16 up, and remainders of a few tokens
  on small and on large inputs.
- Sizes that are not multiples of 512, at each residue modulo 4, in ranges from 256 to 65536 tokens: remainders of 1
  to 511 tokens after whole 512-token blocks.
- Odd multiples of every power of two up to the axis maximum, spread over the power-of-two buckets `[2^j, 2^(j+1))`,
  with 131072 - 2^m for m from 1 to 11 just below the maximum: a 2^m-token tail after the last whole block of
  2^(m+1) tokens. The cases hold every residue modulo 16.
- Axis minimum 128: the shortest training sample (batch 1 x sequence 128); smaller sizes are not training shapes.
- Axis maximum 131072 (batch 16 x 8192, or 64 x 2048): batches up to 64 x 8192 = 524288 tokens are left out because
  the evaluator does not fit them. With the baseline standing in for a candidate, its timing of the 131072-token case
  alone reserves 228.1 GB of the device's 309 GB.

No case sits at 264, 272 or 280 tokens, where hipBLASLt fails the baseline's `grad_out @ w_down^T` product
(`HIPBLAS_STATUS_INTERNAL_ERROR`) and falls back to hipBLAS; no case size makes the baseline fall back.

## Inputs

- `x` is standard normal.
- `w_up` (`inputs.py`) is normal with standard deviation 1/sqrt(5120), so `gate` and `up` have unit variance, except
  a random 1/512 of the gate rows (35 of 17920, chosen by the seeded generator), which are 32 times larger. Those
  units stand for the large-activation units of trained models: their gate pre-activations have standard deviation
  32 and reach |gate| > 88.7, where `exp(|gate|)` overflows float32, in every case and draw. SiLU and its derivative
  are therefore checked deep in both saturated tails.
- `w_down` is normal with standard deviation 0.00747 = 1/sqrt(17920).
- `grad_out` (`inputs.py`) is normal with standard deviation 2^-20 (9.5e-7), the gradient a token-mean loss leaves in
  bfloat16 training without loss scaling, or, on a fair coin per draw, 2^-8 (3.9e-3), 2^12 times larger, a token-sum
  loss's magnitude. At 2^-20, `grad_out`, `grad_h` and `grad_gate` lie below float16's normal range (6.1e-5), and so
  does `grad_up` except on the large units.

## Comparison

```yaml
compare:
  grad_x: {bound: baseline_relative, k: 7, max_violation_fraction: 0.00000306}
  grad_w_up: {bound: baseline_relative, k: 8, max_violation_fraction: 0.0000002}
  grad_w_down: {bound: baseline_relative, k: 8, max_violation_fraction: 0.00000027}
```

The operator default is `baseline_relative` with `k: 2` and no violations. The baseline's own error is set by bfloat16
rounding of the GEMM outputs and of each elementwise step. A correct implementation that rounds elsewhere (other GEMM
kernels, as the Transformers module itself runs with a contiguous `down_proj.weight`) has an error of the same size
but not at the same elements, so under `k: 2` some of its elements exceed twice the baseline's local error.
