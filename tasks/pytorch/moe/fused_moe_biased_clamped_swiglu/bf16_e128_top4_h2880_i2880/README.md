# Routed experts of the GPT-OSS-120B MoE block, forward (bf16, 128 experts, top-4, hidden 2880, intermediate 2880, biased clamped SwiGLU)

The routed-expert computation of GPT-OSS-120B's MoE block, `GptOssExperts` in Hugging Face Transformers, in the
forward of a training step. The router's decisions are inputs. For every token `t` and each of its 4 selected
experts `e = topk_ids[t, k]`:

```text
g      = hidden_states[t] @ gate_up_proj[e] + gate_up_proj_bias[e]
gate   = min(g[0::2], 7)                             even outputs: gate units
up     = clamp(g[1::2], -7, 7)                       odd outputs: up units
a      = (up + 1) * gate * sigmoid(1.702 * gate)
y      = (a @ down_proj[e] + down_proj_bias[e]) * topk_weights[t, k]
out[t] = sum over k of y, rounded to bfloat16
```

The constants 1.702 (`swiglu_alpha`) and 7 (`swiglu_limit`) are part of the operator. How a kernel computes it is
free: sorted or padded grouped GEMMs, fused or separate projections, biases and gate, any accumulation order.

## Census origin

- Census record: subset `model`, model `gpt_oss_120b`, phase `train`, direction `forward`, block `GptOssExperts`.
- Model: `openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. `swiglu_limit` 7.0 is in its
  `config.json`; `swiglu_alpha` is not, and `GptOssConfig` defaults it to 1.702. The checkpoint stores the experts in
  MXFP4; the training path the Census inventory recorded (batch 1, 4093 tokens) runs them in bfloat16, as this task
  does.
- Block: `GptOssExperts`, `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 68-114 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The router's top-4 choice can flip under
  rounding, so the router is not part of this task. The backward is a separate operator.
- Operator: `fused_moe_biased_clamped_swiglu`, new. Unlike `fused_moe`, GPT-OSS's experts add a bias to both
  projections, clamp the gate (above only) and the up projection, use `gate * sigmoid(1.702 gate) * (up + 1)` and
  store the weights transposed with gate and up interleaved. The operator takes `topk_weights` in float32, as every
  `fused_moe` operator does.

## Interface

`num_tokens` (128 to 262144) is the only variable axis. The weights and biases are in Transformers' own layout.

- `hidden_states[num_tokens, 2880]`, bfloat16.
- `gate_up_proj[128, 2880, 5760]` and `gate_up_proj_bias[128, 5760]`, bfloat16: input-major, gate and up interleaved.
- `down_proj[128, 2880, 2880]`, input-major, and `down_proj_bias[128, 2880]`, bfloat16.
- `topk_weights[num_tokens, 4]`, float32, and `topk_ids[num_tokens, 4]`, int32: the router's decisions.
- Output `out[num_tokens, 2880]`, bfloat16.

## Reference

`reference.py` is `GptOssExperts.forward` of the pinned file (its eager per-expert loop) in float64, with an
`index_add_` into a float64 output. Nothing is rounded; the sigmoid is written `1 / (1 + exp(-x))`.

## Baseline

`baseline/kernel.py` ports the experts implementation Transformers selects by default, `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py`), with the `GptOssExperts` configuration and its `_apply_gate`. It sorts the
token-expert pairs by expert and keeps upstream's rounding points: both products, their in-place bias adds, the
clamps and the gate in bfloat16, then the routing weights and the sum of each token's 4 rows in float32, rounded to
bfloat16 once.

It is a block-padded `bmm` port, not the Transformers module itself: `torch._grouped_mm` on ROCm copies its offsets
to the host, so it cannot be captured in a CUDA graph. Here each grouped product is one `torch.bmm` over fixed-size
blocks of the sorted rows, each expert's rows padded to whole blocks (32 rows at 128 tokens to 2048 at 262144); the
results of padding rows are never read. Only the GEMM kernels differ from upstream.

No production kernel is vendored; the `baseline_relative` bound is relative to this port's error. Measured
(cold-cache CUDA graph, MI355X) at 128, 4093, 65536 and 131072 tokens: 3.91, 7.37, 37.9 and 65.2 ms. Transformers'
bfloat16 module itself, run eagerly, took 3.5, 5.7, 26.2 and 48.0 ms: the port copies one expert's weights per block
and computes padding rows, so its time is not Transformers' speed.

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length, flattened because the experts act on each token
alone. There are 20 cases, all checked for correctness; 9 of them are also timed.

- Timed: 128 to 131072 tokens (1024x), eight powers of two and the Census inventory point 4093.
- 129, 1000, 4094 and 12279 tokens: sizes that are not powers of two (129 and 1000 not multiples of 16, 4094 not of 8).
- 93200 and 98232 tokens, just below and above 93207, where a sorted `[pairs, 5760]` buffer (the gate/up product)
  passes 2^31 elements; 186400 and 188278, the same around 186414 for a `[pairs, 2880]` buffer.
- 2731, 65521 and 262144 tokens with a collapsed router (`_collapsed` in the case id; see Inputs): one expert
  receives 17 to 28 times the mean load, 219000 to 226000 rows at 262144 tokens.

At 128 and 129 tokens 9 to 13 experts receive no row, so empty experts are checked. The axis stops at 262144 tokens,
where the evaluator's float64 comparison buffers still fit (about 100 GiB). Timing stops at 131072 tokens: timing the
baseline at 262144 reserved 207 GiB of the 288 GB device, at 131072 it reserved 119 GiB.

## Inputs

All drawn by `inputs.py`. The weight and bias distributions follow summary statistics of the trained checkpoint; the
task holds no weight values. The hidden states are synthetic. `z` is a standard normal draw.

- `hidden_states`: normal, each channel scaled by `exp(0.5 z)` and 4 random outlier channels at 10 times the median
  scale, normalized to unit mean square; values reach 24 to 44.
- `gate_up_proj`: normal columns, scaled so that a unit's pre-activation has a standard deviation of about
  `2.5 exp(0.35 z)` (gate) or `4.5 exp(0.25 z)` (up); 3 random gate units of each expert are 12 times larger.
  `gate_up_proj_bias` is normal with mean -0.3 and standard deviation 0.4. 1.1 to 1.3% of the gate pre-activations
  exceed the clamp at 7, 13.6 to 15.3% of the up pre-activations lie outside [-7, 7], 5e-5 to 1e-4 of the gates are
  below -52, where `exp(-1.702 gate)` overflows float32, and the largest |gate| is 165 to 390.
- `down_proj`: normal with standard deviation `0.03 exp(0.2 z)` per intermediate unit. `down_proj_bias`: normal with
  standard deviation 0.16, except 6 output channels shared by every expert at 6 times that.
- `topk_ids` and `topk_weights` come from `GptOssTopKRouter`'s computation in float64 on the generated hidden states:
  logits `hidden_states @ router.T + bias`, the top 4, softmax over those 4. Outside the `_collapsed` cases the
  busiest expert receives 2.1 to 4.8 times the mean number of rows.
- In the `_collapsed` cases every hidden state also carries a shared component along a random unit vector and a
  random expert's router row points along it, so that expert is in 55 to 86% of the tokens' top 4, usually second to
  fourth, with a mean routing weight of 0.20 to 0.23.

## Comparison

`out` uses `baseline_relative` with `k: 6` and `max_violation_fraction: 0.0001` (the default is `k: 2` with no
violations). The baseline rounds at nine points in bfloat16 before the float32 weighting (both products, both bias
adds and five steps of the gate); a correct implementation that rounds elsewhere, or fewer times, has errors of the
same size at other elements. Adding a bfloat16 bias to a bfloat16 product also rounds the bias the same way for every
token of an expert, so the mean error, which the bound compares with `k` times the baseline's, carries a part shared
by each expert's tokens; an implementation that fuses one of the two bias adds but not the other has a different
shared part than the baseline.
