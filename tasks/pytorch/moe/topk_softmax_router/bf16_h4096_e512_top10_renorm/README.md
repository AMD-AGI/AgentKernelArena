# Qwen3.5-397B-A17B MoE router, forward (bf16, hidden 4096, 512 experts, top-10, renormalized)

## Census origin

- Subset `model`, model `qwen3_5_397b_a17b` (`Qwen/Qwen3.5-397B-A17B` at revision
  `8472618112abcbd45acbcdc58436aff4233c23f7`, `text_config`: hidden 4096, 512 experts, top 10, always renormalized),
  phase `train`, direction `forward`.
- Block: `Qwen3_5MoeTopKRouter` (`model.language_model.layers.*.mlp.gate`, all 60 layers), the router of
  `Qwen3_5MoeSparseMoeBlock`: 0.28% of the model's training floor in the Census v2 inventory (MI355X, batch 1 x 4093
  tokens), 75% of it in the backward; the whole MoE block 39.8%. The routed experts take its indices and weights as
  inputs; the shared expert and its gate are separate modules.

## Interface

- Inputs: `hidden_states [T, 4096]` and the gate's `weight [512, 4096]`, bfloat16 (T = `n_tokens`). Outputs:
  `topk_weights [T, 10]` bfloat16 and `topk_ids [T, 10]` int64; the `router_logits` the module also returns are
  discarded (training without the auxiliary load-balancing loss, `output_router_logits` false, the config's default).
  No float constant.

```text
router_logits[t] = hidden_states[t] @ weight^T     bf16 operands, float32 accumulation, rounded to bf16, [512]
probs            = softmax(router_logits[t])         float32
topk_ids[t]      = the 10 experts with the largest probs, in ascending expert id
topk_weights[t]  = probs[topk_ids[t]] / (sum of those 10 probs), rounded to bf16
```

- A candidate must return each row's 10 experts in ascending expert id, each weight beside its expert (the module's
  `torch.topk` returns them by decreasing probability; ascending ids are unique and pair every weight with its id).
- How a kernel computes it is free: logits rounded to bfloat16 or kept in float32, the softmax over all 512 experts or
  over the chosen 10 (the renormalized weights are their softmax), any accumulation order.

## Reference

`reference.py` is `Qwen3_5MoeTopKRouter.forward` (`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` lines
879-887 of the class at 870-887, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64,
nothing rounded (the product in chunks of 32768 rows, the softmax as `exp(x - max) / sum`), with each row's ids
sorted. Check: Transformers' own module in float64 (its softmax's float32 `dtype` promoted) chose the same experts on
two CPU draws each of 128, 255, 409 (`_collapsed`), 717 (`_saturated`), 1041 (`_chunks`) and 4093 tokens, its weights
within 4.5e-16 of the reference's.

## Baseline

`baseline/kernel.py` is `Qwen3_5MoeTopKRouter.forward` as Transformers runs it, with the module's weight passed in and
the top-k as a constant (its `use_kernel_forward_from_hub("SoftmaxTopKRouter")` decorator leaves this forward in
place: the pinned Hub kernel mapping has no entry of that name); `run()` sorts each row's (id, weight) pairs by expert
id and copies them into the outputs. This repository has no production kernel for the router at this granularity (gate
product, softmax, top-10, renormalization), so the score is the speedup over this PyTorch port. Its outputs were
bitwise equal over eight runs of every scored draw.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 14336 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.077 | 0.092 | 0.148 | 0.158 | 0.191 | 0.288 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened: 128 to 16384 tokens (2 x
8192). Six timed cases: 1 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 1 x 8192 and 2 x 7168 (the largest);
44 more are correctness-only, the axis maximum among them (2 x 8192, `_collapsed`). Across all 50:

- every residue of the token count modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 (the
  last, 8192-16384, includes the maximum);
- odd multiples of 16 to 2048, short (144, 160, 192, 128, 768, 512, 3072, 2048) and from 14336 up (16320, 16256,
  15104, 15872, 15360, 14336); 1, 2 and 3 tokens past a multiple of 4096 (so of 512 to 2048 too) at 4097-4099 and
  12289-12291; 16383 (a last tile of 255, 127, 63, 31 or 15 tokens) and 255; 16181 (53 past a multiple of 256);
- stress cases, small and large (see Inputs): `_collapsed` at 409 and 16384, `_saturated` at 717 and 15872, `_chunks`
  at 1041 and 15360.

## Inputs

All drawn by `inputs.py`; figures are over the evaluator's two draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.086 z)` and 8 outlier
  channels at 8 times the median scale, unit mean square, plus the residual stream's mean direction (norm `0.35
  sqrt(4096)`, 11% of the power), to which the experts' own rows are orthogonal.
- `weight`: a common row `m` (0.736 times the median row norm) plus each expert's own part: normal, one column in 5
  wide (`2.5 exp(0.65 z)`, the others `exp(0.1 z)`), rows scaled by `exp(0.167 z)`, so that a token's logits have a
  standard deviation of 2.0 across the experts. These shape statistics, and the norm scales above, were read from byte
  ranges of the `mlp.gate.weight` and `post_attention_layernorm.weight` tensors of the checkpoint above (Apache-2.0);
  the task holds no weight values. `m` adds one value to a token's logits, which leaves the softmax unchanged but sets
  the logits' magnitude and so their bfloat16 rounding.
- Load: outside the stress cases a token's largest logit is 5.5 to 8.9 (median per draw; -5.1 to 25.5 over all rows);
  from 4093 tokens the busiest expert receives 4.1 to 12.7 times the mean load and at most 3 experts none; at 128 to
  160 tokens 95 to 136 experts receive no token.
- Exact ids: a row is redrawn unless every correct implementation chooses the reference's experts and rounds each
  chosen logit to the same bfloat16 value. A logit's accumulation tolerance is `2^-17` times the sum of
  `|hidden_states x weight|` over the channels (over three times the largest float32 accumulation error measured on
  these draws: float32 GEMMs, split sums of 2 to 64 partials, a Triton kernel); its rounding tolerance adds half a
  bfloat16 unit at its magnitude. Each chosen logit minus its rounding tolerance must exceed each other logit plus its
  own, no chosen logit may lie within its accumulation tolerance of a bfloat16 rounding midpoint, and the 10th logit
  must lie within 80 of the largest. The first pass redraws 49 to 78% of a draw's rows.
- `_saturated`: one token in 32 is moved toward 10 random experts' rows, their logits aimed at their own spread below
  a largest one drawn between 96 and 127, another one in 32 likewise and then lowered toward a largest logit between
  -127 and -96 (after the hidden states' bfloat16 rounding, per draw the highest row maximum is 123.78 to 127.03 and
  the lowest -127.01 to -125.09): the rows' maxima span 249.98 to 253.93, so no single constant shift keeps every
  row's `exp` in float32 range.
- `_collapsed`: 4 random experts' rows also read the mean direction, which raises their logits by about 8 to 11 for
  every token: the busiest expert receives 50.3 to 51.2 times the mean load (98.3% or more of the tokens), and the
  chosen 10 hold 98.8 to 99.3% of the softmax (median).
- `_chunks`: every token with `t % 4 == 3` is moved, along the combination of all 512 rows that holds every other
  logit, so that its top 10 (lifted 1 to 4 above its former largest logit before the bfloat16 rounding) are one of 8
  expert sets, by `(t // 4) % 8`: ids 502-511, 0-9, 251-260, ten consecutive ids across a random multiple of 64 or of
  128, ten random ids of one 64-id block, of one 32-id block or of 448-511 (each set held by 32 or more tokens of
  every draw).
- No intermediate nears float16's range: the logits stay within 412.1 and the hidden states within 79 in magnitude.

## Comparison

- `topk_ids`: `exact`. The redraws above leave no near tie and no chosen logit near a bfloat16 rounding midpoint,
  so every correct implementation, whether it rounds the logits to bfloat16 or not, chooses the reference's experts.
- `topk_weights`: `baseline_relative` with `k = 8` and no admitted violation (the default `k` is 2). A row's 10
  weights are compared with that row's error RMS of the baseline, which the module's bfloat16 logits set; where that
  error is small, a correct implementation whose float32 weight rounds to the neighbouring bfloat16 value lies several
  times that RMS from the reference. Correct implementations measured (float32 logits, or bfloat16 logits from float32
  sums in other orders and split over K; the softmax over all experts or over the chosen 10, with `exp` or `exp2` and
  a division or a reciprocal) stayed within 0.82 of the bound, needing `k` 5 or less, on every scored draw and 3480
  more; their bias stayed within 0.81 of the threshold. Logits rounded to float16 instead of bfloat16, a rounding the
  module does not take, put single weights past the bound on 7 of those 3580 draws (cases `t4097`, `t15872_saturated`
  and `t16384_collapsed`).
