# Routed experts of DeepSeek-V4-Pro, backward, one rank of 24-way expert parallelism (bf16, 16 of 384 experts, top-6, hidden 7168, intermediate 3072, clamped SwiGLU)

## Census origin

- Subset `model`, model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at revision
  `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `moe_intermediate_size` 3072,
  `n_routed_experts` 384, `num_experts_per_tok` 6, `swiglu_limit` 10.0, `routed_scaling_factor` 2.5), phase `train`,
  direction `backward`.
- Block: the routed experts `DeepseekV4Experts` of `DeepseekV4SparseMoeBlock`. In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) they hold 35.0% of the model's training floor, 67.4% of that in their backward.
- The router is its own task. All 384 experts' `grad_w13` (1.7e10 elements) would not fit the evaluator: the task is
  one rank of 24-way expert parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 7168]`,
  `w13 [16, 6144, 7168]` (`gate_up_proj`, gate rows first), `w2 [16, 7168, 3072]` (`down_proj`), `grad_out [T, 7168]`
  in bfloat16; `topk_weights [T, 6]` float32 (summing to 2.5); `topk_ids [T, 6]` int32: 0 to 15 for the rank's
  experts (distinct within a token), 16 (`num_experts`, the declared `empty_id`) for a slot routed to another rank.
- Outputs: `grad_hidden_states`, `grad_w13`, `grad_w2` (bfloat16) and `grad_topk_weights` (float32). Per on-rank pair,
  `e = topk_ids[t, k]`, `w = topk_weights[t, k]`, `[g | u] = hidden_states[t] @ w13[e]^T`,
  `a = silu(min(g, 10)) * clamp(u, -10, 10)`, `silu'(x) = s (1 + x (1 - s))` with `s = sigmoid(x)`:

```text
d                        = grad_out[t] @ w2[e] * w
dg                       = d * clamp(u, -10, 10) * silu'(g)    where g <= 10, else 0
du                       = d * silu(min(g, 10))                where -10 <= u <= 10, else 0
grad_hidden_states[t]   += [dg | du] @ w13[e]
grad_w13[e]             += [dg | du]^T hidden_states[t]
grad_w2[e]              += w grad_out[t]^T a
grad_topk_weights[t, k]  = grad_out[t] . (a @ w2[e]^T)
```

- Off-rank slots get a zero `grad_topk_weights`, tokens without an on-rank slot a zero `grad_hidden_states` row,
  experts without rows zero weight gradients; nothing the forward saved is given; the limit 10 is part of the operator.
  A default-router case of T tokens is one rank of a group whose 24 ranks hold T / 24 tokens each.

## Reference

`reference.py` takes `torch.autograd.grad` through `DeepseekV4Experts.forward`
(`src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1050-1065, `_apply_gate` at 1067-1074,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, expert by expert. Check: the
pinned `DeepseekV4Experts` (eager, float64 on MI355X, `torch.autograd.grad`) agreed with it to 4e-15 of each
gradient's largest element (`grad_topk_weights` exactly) on seven draws of 297 to 5120 tokens.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421), Transformers' default
experts implementation, with off-rank slots and `DeepseekV4Experts`' `_apply_gate`. It recomputes the gate/up
product, the gate and the down product (which `grad_topk_weights` reads) and keeps autograd's rounding points with
the task's float32 routing weights: bfloat16 GEMM outputs and elementwise steps, the routing weight's products in
float32, each weight gradient summed per expert in float32 and rounded once, a token's slot rows of
`grad_hidden_states` added in bfloat16. No production kernel computes this backward: **the score is the speedup over this port.** `torch._grouped_mm` cannot be captured in a CUDA
graph on ROCm, so each grouped product is one `torch.bmm` over expert-sorted blocks, padded for every slot on the rank
(the default router puts about one in 24 there). Times (amortized cold-cache CUDA graphs, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 6151 `_onrank` | 2 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 12.52 | 15.96 | 25.21 | 26.59 | 35.85 | 54.09 | 74.49 | 86.03 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 64 cases,
all checked; 8 timed (above); the axis maximum, 8 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 and an odd count in each power-of-two bucket from 128 up; 143,
  159, 191, 255; 4097-4099 and 61441-61443; 2079 and 63519 (31 past a multiple of 2048); 65535; odd multiples of 32 to
  2048 in [4096, 8192) and [32768, 65536], of 128, 512 and 2048 below 4096, of 16 and 4096;
- stress cases, small and large: `_collapsed` (297, 65536), `_peaked` (2730, 32832), `_sparse` (1043, 33024),
  `_onrank` (2053 to 65535), `_tails` (4160, 33280), `_masked` (5120, 34816), `_tailexperts` (61441), `_hardtail`
  (65535).

## Inputs

All drawn by `inputs.py`; synthetic, weights at `initializer_range` 0.02. Counts are per scored draw.

- `hidden_states`: an RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean square, plus a
  common component of norm 24; one token in 256 holds 16 times the median scale in 4 shared channels, one in 1024
  +-84.7 in one massive channel.
- `w13`, `w2`: normal (0.02), except per expert 32 units with gate rows x4.5 and up rows halved, 8 with gate rows x24
  and up rows halved, 8 with up rows x24 and gate rows x0.75, one unit with +-4 in the massive channel. Per on-rank
  pair: 3.3 to 7.0 gates above 10, 2.9 to 3.6 ups above 10 and as many below -10, 0.08 to 0.20 gates below -88.7 (11
  or more per draw), 34.9 to 56.2 gates in each of [-7, -4] and [4, 7]; the largest |pre-activation| is 128 to 345.
- Clamp margin: a token with an on-rank gate within 1/16 (one bfloat16 step from 8 to 16) of 10 or an up value within
  it of +-10 (float64 from the bfloat16 inputs) is redrawn and routed again; a draw without an on-rank gate below
  -88.7 is redrawn whole.
- Routing: `DeepseekV4TopKRouter` in float64 over all 384 experts (sqrt-softplus scores, a correction bias for the
  choice, the chosen scores renormalized and times 2.5), logits about -10 +- 4; the rank holds experts 0 to 15. With
  the default router a token has 0.159 to 0.977 slots on the rank on average, 57.0% to 85.3% of the tokens have none,
  the busiest expert 1.43 to 3.70 times the mean load. Except in `_onrank`, the last 32 tokens take the 3 best biased
  scores among the rank's experts and the 3 best among the others. `_collapsed`: 4 of the rank's experts read the
  common component. `_peaked`: logits -20 +- 7. `_sparse`: 8 of the rank's experts never chosen. `_onrank`: every slot
  on the rank. `_tails`: the x4.5 units' gates near -4.5, -5.5, -6.5 or -7.5 (a quarter each; a ninth of their
  random part plus the common component), their `w2` columns x8, x16, x32 or x64. `_tailexperts`: up to four of the
  rank's experts keep only pairs of weight 0.5 or more, besides the last 32 tokens', until their counts are 1, 3, 31
  and -1 modulo 256 (128 or 64 where fewer pairs exist), their tokens' `grad_out` rows x16.
- `grad_out`: normal, rows scaled by `exp(0.5 z)`, root mean square 2^-20 (a token-mean loss) or, with probability one
  half per draw, 2^-8 (a token-sum loss; 60 of the 128 scored draws, 13 of the 30 from 32768 tokens up); massive
  tokens' rows 2^-6 smaller. `_hardtail`: the last 256 rows x16; `_masked`: the rows of the last `floor(T / 32)`
  tokens and of `floor(T / 64)` earlier tokens with an on-rank slot are zero.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 6e-6`; `grad_w13`, `grad_w2`
and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 43.5, 43.5 and
40 dB (default: `baseline_relative`, `k: 2`, no violations). Every on-rank gate and up value lies at least 1/16 from a
clamp limit (Inputs; 0.0625 at the closest), so correct implementations mask the same elements.

- `grad_hidden_states`: each element within 8 times the larger of the baseline's error there and its row's RMS, plus
  one output rounding, except at most 6e-6 of the elements (5 at 128 tokens, 2818 at 65536, under half a row), which
  must stay within 16 times that; an unbiased mean error. Rows exactly zero in the reference and the baseline use the
  baseline's error RMS pooled over the elements either one makes nonzero. On every scored draw any token row of the
  baseline's output scaled by 0.8 or zeroed puts at least 1.7 times the admitted elements over the bound or exceeds 16
  times it. Rule: correct implementations stay within it. Those rounding at fewer or other points (the gating backward
  in float32 rounded once, the routing weight applied after the down product's input gradient, float32 GEMM outputs,
  float32 throughout) or adding a token's slot rows in bfloat16 (expert order, as the eager module, or slot order) put
  at most 1.1e-6 of a draw's elements over it, none past 5.3 times it, mean errors below 0.77 of the bias threshold;
  over half of it, up to 1.2e-5 and 8.6e-5.
- `grad_w13`, `grad_w2`, `grad_topk_weights`: weight gradients sum each expert's rows over the tokens, and
  `grad_topk_weights`' rows of 6 use the whole output's RMS. Rule: each floor at least 3 dB below the least accurate
  correct implementation on every draw measured: 46.80 dB (`grad_w13`), 46.73 (`grad_w2`), 43.47 (`grad_topk_weights`).
  The baseline reads 45.23 to 47.41, 47.07 to 47.39, 46.85 to 47.23 and 45.49 to 50.76 dB on the four outputs' scored
  draws.

Measured on both scored draws of every case and 743 fresh draws (128 to 65536 tokens).
