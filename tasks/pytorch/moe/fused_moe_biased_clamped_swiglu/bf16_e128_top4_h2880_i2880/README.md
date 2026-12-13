# Routed experts of the GPT-OSS-120B MoE block, forward (bf16, 128 experts, top-4, hidden 2880, intermediate 2880, biased clamped SwiGLU)

The routed-expert computation of GPT-OSS-120B's MoE block, `GptOssExperts` in Hugging Face Transformers, in the
forward of a training step. The router's decisions are inputs. For every token `t` and each of its 4 selected
experts `e = topk_ids[t, k]`:

```text
g      = hidden_states[t] @ gate_up_proj[e] + gate_up_proj_bias[e]   gate_up_proj [128, 2880, 5760], bias [128, 5760]
gate   = min(g[0::2], 7)                                             even outputs: gate units
up     = clamp(g[1::2], -7, 7)                                       odd outputs: up units
a      = (up + 1) * gate * sigmoid(1.702 * gate)                     [2880]
y      = (a @ down_proj[e] + down_proj_bias[e]) * topk_weights[t, k] down_proj [128, 2880, 2880], bias [128, 2880]
out[t] = sum over k of y                                             [2880], rounded to bfloat16
```

The weights and biases are bfloat16 in Transformers' own layout (`gate_up_proj` and `down_proj` input-major, gate and
up interleaved), `hidden_states` and `out` bfloat16, `topk_weights` float32 and `topk_ids` int32. The constants 1.702
(`swiglu_alpha`) and 7 (`swiglu_limit`) are part of the operator. How a kernel computes it is free: sorted or padded
grouped GEMMs, fused or separate projections, biases and gate, any accumulation order.

## Census origin

- Model: `gpt_oss_120b` (`openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`,
  `config.json`): `hidden_size` 2880, `intermediate_size` 2880, `num_local_experts` 128, `num_experts_per_tok` 4,
  `swiglu_limit` 7.0 (`swiglu_alpha` is not in the file; `GptOssConfig` defaults it to 1.702), 36 decoder layers, all
  with an MoE block. The checkpoint stores the experts in MXFP4; the training path the Census inventory recorded runs
  them in bfloat16 (`aten._grouped_mm` on `bfloat16[128, 2880, 5760]`), as this task does.
- Block: `model.layers.*.mlp`, class `GptOssMLP`, `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 133-146
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`: the router `GptOssTopKRouter` (lines
  117-130) and the routed experts `GptOssExperts` (lines 68-114). This task is the experts' forward.
- The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives `GptOssExperts` 27.1% of the model's training
  floor (13.5% in the sliding-window and 13.5% in the full-attention layers), 65% of it in the backward; the whole
  `GptOssMLP` block has 27.2% (66% backward), the router 0.15%. The backward is a separate operator.
- Split: the router's top-4 choice can flip under rounding, so the router is its own task and this one takes
  `topk_ids` and `topk_weights` as inputs.
- Operator: `fused_moe_biased_clamped_swiglu`, new. `fused_moe` computes `silu(gate) * up` without biases from
  `w13 [E, 2I, H]` (gate rows first); GPT-OSS's experts add a bias to both projections, clamp the gate (above only) and
  the up projection, use `gate * sigmoid(1.702 gate) * (up + 1)` and store the weights transposed with gate and up
  interleaved, so they are a separate operator. Its inputs keep Transformers' parameter names and layouts.
  In the bfloat16 model the router hands the experts bfloat16 weights (`GptOssTopKRouter`'s softmax runs in the
  logits' dtype); the operator takes them in float32, as every `fused_moe` operator does, and an implementation that
  rounds them to bfloat16 first passes (table below).

## Reference

`reference.py` is `GptOssExperts.forward` of the pinned file (its eager per-expert loop) in float64: for each expert,
the tokens routed to it, the biased gate/up product, the clamps, the gate, the biased down product, the routing weight
and an `index_add_` into a float64 output. Nothing is rounded; the sigmoid is written `1 / (1 + exp(-x))`. The largest
case (262144 tokens) takes about 1 s on one MI355X.

Reference check (the check scripts are not part of the task), on this task's own generated inputs, both draws: at 128,
129, 1000, 2731 (collapsed router), 4093, 12279 and 65521 (collapsed router) tokens, Transformers' own `GptOssExperts`
built from the model's `config.json` (experts implementation "eager"), given the task's weights and run in float64 on
MI355X, agreed with `reference.py` to 6.3e-16 of the largest output (float64 rounding). On the same hidden states,
with a random router (row norm 1.3, bias 0.15), the generator's routing formula selected the same experts in the same
order as Transformers' `GptOssTopKRouter` in float64 for every token, with routing weights within 2.2e-16.

## Baseline

`baseline/kernel.py` ports the experts implementation Transformers selects by default, `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear`, lines 386-421), with the `GptOssExperts`
configuration (transposed weights, biases, interleaved gate and up) and its `_apply_gate` (lines 82-88) copied. This is
the path the Census inventory recorded (`aten._grouped_mm`). It sorts the token-expert pairs by expert and keeps
upstream's rounding points: both products in bfloat16 with bfloat16 outputs, each bias added in place in bfloat16
(`out.add_(bias)`), the clamps and the gate as bfloat16 elementwise operations, then the routing weights (float32
here) and the sum of each token's 4 rows in float32, rounded to bfloat16 once.

One change makes it graph-capturable: `torch._grouped_mm` on ROCm (torch 2.11 in the scoring image) copies its
offsets to the host, so it cannot be captured in a CUDA graph. Here each grouped product is one `torch.bmm` over
fixed-size blocks of the sorted rows. Each expert's rows are padded to whole blocks of B rows, so every block belongs
to one expert and is multiplied by that expert's gathered weights, then gets that expert's bias (the same values
upstream gathers per row). B is the power of two at or above sqrt(2 x pairs), from 32 rows at 128 tokens to 2048 at
262144; at 128, 512, 2048, 4093, 16384 and 65536 tokens it was within 5% of the fastest power of two. The number of
blocks is the most any routing can need, `(pairs + 128 (B - 1)) / B`, so every shape is fixed; padding rows read a
real token and their results are never read. The routing weights multiply the rows after they are restored to token
order: the same products as upstream, with its two gathers composed into one. Only the GEMM kernels differ from
upstream: Transformers' bfloat16 module given the task's float32 routing weights passes this task's bound at no more
than 0.84 of it (table).

**The score is the speedup over this PyTorch port.** No production kernel is vendored; the `baseline_relative`
bound is relative to this port's error: SQNR 46.8 to 46.9 dB against the float64 reference, about 46.3 dB in the
evaluator's baseline sanity check (which compares with the reference rounded to bfloat16).

Measured baseline (cold-cache CUDA graph, MI355X, first QA audit): 3.91 ms at 128 tokens, 7.37 ms at 4093, 37.9 ms at
65536 and 65.2 ms at 131072. Transformers' bfloat16 module itself (grouped_mm, run eagerly with its host
synchronization after a 1 GiB cache flush; it cannot be captured) took 3.5, 5.7, 26.2 and 48.0 ms at the same sizes,
so the port is slower than the eager module: it copies one expert's weights (50 MB) per block, about 7 GB at 128
tokens, more than the 6.4 GB of all 128 experts, and computes padding rows. Its time is not Transformers' speed. The
roofline floor (`src/roofline`, operator model `fused_moe_biased_clamped_swiglu` on the routing generated on the GPU,
`floors --generate`: the longer of `2 x pairs x (5760 x 2880 + 2880 x 2880)` FLOPs at the bf16 matrix peak and the
weights and biases of every expert that receives a row, 117 to 128 of them, at the HBM bandwidth) is 0.71 ms at 128
tokens, 0.78 ms at 4093 and 10.4 ms at 131072 tokens, 8% to 18% of the baseline time. Without the routing data the
model counts only 4 experts' weights (24.5 us at 128 tokens).

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length, flattened because the experts act on each token
alone. Nine performance cases run from 128 to 131072 tokens (1024x): 1 x 128, 1 x 512, 1 x 2048, the inventory point
1 x 4093, 1 x 8192, 4 x 4096, 8 x 4096, 16 x 4096 and 16 x 8192. Every one takes the baseline far above 10 us.
Correctness-only cases:

- 129 and 1000 tokens (neither powers of two nor multiples of 16), 4094 (2 x 2047: even, not a multiple of 8) and
  12279 (3 x 4093).
- 93200 and 98232 (24 x 4093) tokens, just below and with a tail above 93207, where a sorted `[pairs, 5760]` buffer
  (the gate/up product) passes 2^31 elements; 186400 and 188278 (46 x 4093), the same around 186414 for a
  `[pairs, 2880]` buffer (gathered hidden states, activation, down product). The cases just below pass the same
  threshold once each expert's rows are padded to blocks of 2 rows or more. An implementation that loses the rows past
  2^31 elements of either buffer fails the cases above its threshold (measured, table).
- 2731, 65521 (prime) and 262144 tokens with a collapsed router (`_collapsed` in the case id; see Inputs): one expert
  receives 17 to 28 times the mean load, 219000 to 226000 rows at 262144 tokens. A fixed per-expert capacity of up to
  8 times the mean load fails all three.
- 262144 tokens (32 x 8192) is the axis maximum, a collapsed-router case.

The axis minimum, 128, is the shortest training sample (batch 1 x sequence 128); at 128 and 129 tokens 9 to 13
experts receive no row, so empty experts are checked. Sequence 8192 is the census's cap. Batches above 32 x 8192 are
left out because the evaluator's correctness check of a `[524288, 2880]` output would need about twice the 100 GiB
measured at 262144 tokens (two float64 references and the float64 comparison buffers beside four copies of the
inputs), past the 200 GB budget on the 288 GB device. Timing stops at 131072 tokens: timing the baseline at 262144
reserved 207 GiB (the CUDA-graph pool beside those buffers), at 131072 it reserved 119 GiB.

## Inputs

All drawn by `inputs.py`. The weight and bias distributions follow summary statistics of the trained checkpoint
(`openai/gpt-oss-120b` at `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, Apache-2.0): byte ranges of the safetensors for
layers 0, 17 and 35 were read (router weight and bias, post-attention norm weight, both expert biases and MXFP4 scales,
and the MXFP4 blocks of experts 0, 37, 64 and 127, dequantized as Transformers does), and only percentiles, medians and
spreads were kept, outside the repository; the task holds no weight values. "Pre-activation spread" below is a unit's
column norm in `gate_up_proj` times the norm weight, the standard deviation it gives for unit-variance normalized
hidden states. The hidden states themselves are synthetic.

- `hidden_states` is the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 4 random
  outlier channels at 10 times the median scale, normalized to unit mean square; values reach 24 to 44.
- `gate_up_proj`: each gate column (even) is normal with a pre-activation spread of `2.5 exp(0.35 z)` and each up
  column (odd) `4.5 exp(0.25 z)` (checkpoint medians 0.75 to 3.4 for gate and 2.1 to 5.7 for up units, 99th
  percentiles 3.1 to 6.0 and 5.4 to 7.5); 3 gate units of each expert are 12 times larger, about 30, as the largest
  units of the checkpoint are (7.8 to 32). The biases are normal with mean -0.3 and standard deviation 0.4 (checkpoint
  means -0.05 to -0.6, standard deviations 0.16 to 0.48). Measured on every draw: 1.1% of the gate pre-activations
  exceed the clamp at 7 (1.3% in the collapsed cases), 13.6 to 15.3% of the up pre-activations lie outside [-7, 7],
  5e-5 to 1e-4 of the gates are below -52, where `exp(-1.702 gate)` overflows float32, and the largest |gate| is 165
  to 390. A missing or one-sided clamp, a missing `+ 1`, gate and up taken as halves instead of interleaved, plain
  SiLU, or a hard sigmoid all fail every draw tried (table).
- `down_proj` is normal with standard deviation `0.03 exp(0.2 z)` per intermediate unit (checkpoint layer 0: 0.027 to
  0.035 per expert; later layers are larger together with their biases). `down_proj_bias` is normal with standard
  deviation 0.16 (layer 0: 0.16) except 6 output channels shared by every expert at 6 times that: the checkpoint's down
  biases have a few channels whose RMS over the experts is 3.8 to 7.7 times the overall standard deviation. The output
  has an RMS of about 7, its bias about 1% of that outside those channels.
- `topk_ids` and `topk_weights` come from `GptOssTopKRouter`'s computation in float64 on the generated hidden states:
  logits `hidden_states @ router.T + bias`, the top 4, softmax over those 4. Each router row is normal with norm
  `1.3 exp(0.1 z)` (checkpoint medians 0.5 to 1.3) and the bias normal with standard deviation 0.15 (checkpoint 0.09 to
  0.11), so the logits have a standard deviation of about 1.3. The checkpoint's row-norm spread (0.2 to 0.4 in log)
  would leave experts empty at 4093 synthetic tokens; the aux-loss-trained router (`router_aux_loss_coef` 0.9) is more
  even on real data, so 0.1 is used: the busiest expert receives 2.1 to 4.8 times the mean number of rows (4.8 at 128
  tokens) and the least used one at most 0.25 of it. The mean top-1 weight is 0.40 to 0.42 and the mean 4th 0.15 to
  0.16; at most 0.2% of the weights are below 0.02, and almost none (at most 0.012%) is exact in bfloat16.
- In the `_collapsed` cases every hidden state also carries a shared component of norm 16.7 along a random unit
  vector `u`, and a random expert's router row is `0.18 u`: its logit is about 3 for every token, so it is in 55 to 86%
  of the tokens' top 4 (83 to 86% at 262144 tokens), usually second to fourth, with a mean routing weight of 0.20 to
  0.23. A stronger collapse (the expert in every token's top 4 at weight 0.65) makes one expert's bias rounding (see
  Comparison override) dominate the mean error, and the bias check then rejected correct implementations on one draw.

## Comparison override

`out` uses `baseline_relative` with `k = 6` and `max_violation_fraction = 1e-4` (the default is `k = 2` with no
violations). The baseline rounds at nine points in bfloat16 before the float32 weighting (the gate/up product, its
bias add, five steps of the gate, the down product and its bias add). A correct implementation that rounds elsewhere,
or fewer times, has errors of the same size at other elements, so under `k = 2` some of its elements exceed twice the
baseline's local error: Transformers' own bfloat16 module, given the bfloat16 routing weights its router hands it,
fails every draw tried there.

The binding constraint is the bias check (the candidate's mean error against `k` times the baseline's). Adding a
bfloat16 bias to a bfloat16 product rounds the bias to the output's grid the same way for every token of an expert,
so the mean error carries a part shared by each expert's tokens, large where one expert holds most tokens (the
collapsed cases). An implementation that fuses one of the two bias adds but not the other has a different shared part
than the baseline. With `k = 6` the thinnest bias-check margin found is 1.5 (such implementations on the 65521-token
collapsed case); `k = 5` would leave 1.3 there and 11 times on the violation fraction. The extra room is kept because
that margin depends on how the baseline's shared parts happen to cancel in a draw: with a stronger collapse (below in
Inputs) it fell to 0.92 at `k = 6`.

Measured on MI355X with the evaluator's comparison on the task's own inputs, both draws of every case (40 draws),
except where a count is given, as failing draws and, for passing draws, the largest violation fraction and peak
multiple of the bound:

| Implementation | SQNR (dB) | default `k = 2` | `k = 6`, `max_violation_fraction = 1e-4` |
| --- | ---: | --- | --- |
| Transformers `GptOssExperts` in bf16, grouped_mm (its default), bf16 routing weights (as its router hands them) | 45.7-45.9 | fails 12/12 | passes: 1.1e-8, 1.15 |
| as above, the task's float32 routing weights | 46.8-46.9 | passes 12/12 | passes: 0, 0.84 |
| Transformers `GptOssExperts` in bf16, eager loop (bf16 `index_add_` over the 4 experts), bf16 routing weights | 45.1-45.2 | fails 12/12 | passes: 2.7e-6, 1.53 |
| as above, float32 routing weights (the same as the baseline with a bf16 sum over k) | 45.5-45.6 | fails 12/12 | passes: 6.4e-7, 1.41 |
| float32 products, activation rounded once to bf16 before the down product | 52.7-52.8 | passes 18/18 | passes: 0, 0.49 |
| bf16 products, both biases added in float32 without rounding again, gate in float32, activation rounded once | 49.0-49.1 | fails 12/12 | passes: 0, 0.81 |
| as above with a float32 down product, the routing weight applied in float32 and each pair's row stored in bf16 (SGLang-style) | 49.0-49.1 | fails 6/6 | passes 10/10: 0, 0.77 |
| as two rows above, the down product plus bias rounded to bf16, bf16 routing weight and row, float32 sum | 46.7-46.9 | fails 12/12 | passes: 1.4e-6, 1.47 |
| first bias added in float32 (fused), the second added to the bf16 down product and rounded, float32 gate | 48.2 | fails 6/6 | passes 10/10: 0, 0.97 |
| first bias added in bf16 to the bf16 product, the second fused into a float32 down product, float32 or bf16 gate | 48.1-48.8 | fails 1/6 each | passes 10/10 each: 0, 0.71 |
| the baseline with routing weights rounded to bf16 first | 46.2-46.4 | fails 12/12 | passes: 0, 0.98 |
| wrong: no gate clamp | 7.2-9.3 | fails | fails 40/40: at least 0.88, peak at least 155 |
| wrong: no up clamp / up clamped above only | 8.9-12.4 | fails | fails 40/40: at least 0.88, peak at least 43 |
| wrong: no `+ 1` on up | 12.3-12.5 | fails | fails 40/40: at least 0.88, peak at least 37 |
| wrong: gate and up as halves instead of interleaved | -3.9 | fails | fails 40/40: at least 0.98, peak at least 202 |
| wrong: plain SiLU (alpha 1) | 23.8-24.2 | fails | fails 40/40: at least 0.58, peak at least 9.3 |
| wrong: hard sigmoid `clamp(x / 6 + 0.5, 0, 1)` | 33.0-33.5 | fails | fails 12/12: at least 0.12 |
| wrong: no gate/up bias | 13.0-13.4 | fails | fails 40/40: at least 0.87, peak at least 34 |
| wrong: no down bias | 36.8-37.5 | fails | fails 40/40: at least 1.7e-2, peak at least 7.6 |
| wrong: down bias added after the routing weight (unweighted) | 28.4-29.1 | fails | fails 40/40: at least 0.33, peak at least 23 |
| wrong: the gate/up product accumulated in bf16 over chunks of 64 | 38.4-38.5 | fails | fails 12/12: at least 8.3e-3 |
| wrong: the 4th expert of each token left out | 10.3-11.1 | fails | fails 40/40: at least 0.88, peak at least 57 |
| wrong: an expert's rows beyond 2 times the mean load dropped | 5.4-27.4 | fails | fails 40/40: at least 5.7e-3, peak at least 75 |
| wrong: the same beyond 8 times the mean load | 9.2-46.8 | fails | fails all 6 collapsed draws (at least 0.27, peak at least 81); exact elsewhere |
| wrong: the last row of each expert dropped | 6.6-39.0 | fails | fails 22/22: at least 3.1e-4, peak at least 85 |
| wrong: rows past 2^31 elements of a sorted `[pairs, 5760]` buffer lost | down to 1.7 | fails | fails the 10 draws above 93207 tokens (peak at least 100); exact below |
| wrong: rows past 2^31 elements of a sorted `[pairs, 2880]` buffer lost | down to 5.0 | fails | fails the 4 draws above 186414 tokens (peak at least 100); exact below |
| wrong: output scaled by 1.008 | 40.6 | fails | fails 40/40: at least 1.0e-4, peak at least 1.1 |
| wrong: pairs with routing weight below 0.02 skipped (at most 0.2% of the pairs) | 45.2-46.9 | fails | fails 4/40 (128, 2048, 4094 and a collapsed case) |
| wrong: alpha 1.65 / alpha 1.6 / gate limit 6.9 (float32 otherwise) | 43.8-49.1 | fails | fails 1/16, 2/18 and 1/18, on the bias check only (see Known limits) |
| wrong: alpha 1.5 / gate limit 6.5 / up limit 6.9 | 29.7-40.5 | fails | fails every draw tried (14/14) |
| gate also clamped below at -7 (changes the activation by at most 4.7e-5 x \|up + 1\|) | 46.8-46.9 | | passes: 0, 0.84 |

The QA float32 calibration probe (the reference evaluated in float32) passes every case with a peak multiple of
0.14. The chosen bound passes every correct implementation tried with at least 37 times margin on the violation
fraction (the least accurate is Transformers' own eager module, which accumulates the 4 expert rows in bf16 with
bf16 routing weights) and every peak below 1.6 times the bound. Every wrong implementation in the table fails at
least one case, most of them every case.

## Known limits

- Constants changed by a few percent are at the edge of the bound. alpha 1.7 instead of 1.702 changes the output less
  than float32 rounding does (SQNR 52.7 dB, as an exact float32 implementation) and passes every case. alpha 1.65 or
  1.6, or the gate clamped at 6.9, in an otherwise float32 implementation are about as accurate as Transformers' own
  bfloat16 module (44 to 49 dB against 45.1 to 45.9 dB): they pass every per-element check and fail only the bias
  check, on the 65521-token collapsed case (and alpha 1.6 also at 131072 tokens), by as little as 8%. alpha 1.5 and
  limits of 6.5 (gate) or 6.9 (up) fail every draw tried. No per-element bound that admits Transformers' module can
  reject the smaller changes.
- The bias check compares the candidate's mean error with k times the baseline's. In the collapsed cases most tokens
  share one expert, whose bias adds round to the same per-channel error for every token, so the means are dominated by
  such shared parts; an implementation with a different rounding structure passes with a margin of 1.5 at the
  thinnest (measured above), and others not tried could fall below it.
- `max_violation_fraction` is a fraction of all elements, so the number of admitted elements grows with the size
  (about 38000 at 131072 tokens). A defect confined to a few tokens passes at large sizes as long as its elements stay
  within 16 times the bound; dropping pairs whose routing weight is below 0.02 (at most 0.2% of the pairs) fails only
  4 of the 40 draws.
- A gate also clamped from below at -7 passes: it differs from the operator by at most 4.7e-5 x |up + 1| per
  activation, below bf16 resolution.
- Timing stops at 16 x 8192 tokens and the axis at 32 x 8192 (see Workloads).
