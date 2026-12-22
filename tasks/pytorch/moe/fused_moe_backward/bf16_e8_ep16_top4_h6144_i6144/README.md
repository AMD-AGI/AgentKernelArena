# Routed experts of Mistral Large 4, backward, one rank of 16-way expert parallelism (bf16, 8 of 128 experts, top-4, hidden 6144, intermediate 6144)

## Census origin

- Subset `model`, model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `text_config`: hidden 6144, `moe_intermediate_size` 6144, 128 routed
  experts, top-4, SiLU); phase `train`, direction `backward`.
- Block: the routed experts `MistralLarge4TextExperts` (`src/transformers/models/mistral_large4/modeling_mistral_large4.py`
  lines 553-590, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `MistralLarge4TextMoE`.
  In the Census v2 training inventory (MI355X, 1 x 4093 tokens) the routed experts hold 64.8% of the model's training
  floor, 67% of that in their backward. The router is its own task; with all 128 experts `grad_w13` alone would hold
  9.7e9 elements, so the task is one rank of 16-way expert parallelism (8 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 6144]`,
  `w13 [8, 12288, 6144]` (`gate_up_proj`, gate rows first), `w2 [8, 6144, 6144]` (`down_proj`) and
  `grad_out [T, 6144]`, bfloat16; `topk_weights [T, 4]` float32 (a token's 4 router weights, summing to one);
  `topk_ids [T, 4]` int32, the rank's local routing: 0 to 7 for the rank's experts (distinct within a token) and 8
  (`num_experts`, the declared `empty_id`) for a slot routed to another rank, no pair here; slots in no fixed order.
- Outputs: `grad_hidden_states`, `grad_w13`, `grad_w2` (bfloat16) and `grad_topk_weights` (float32). Per on-rank pair,
  `e = topk_ids[t, k]`, `w = topk_weights[t, k]`, `[gate | up] = hidden_states[t] @ w13[e]^T`, `a = silu(gate) * up`:

```text
g                        = grad_out[t] @ w2[e] * w
grad_hidden_states[t]   += [g * up * silu'(gate) | g * silu(gate)] @ w13[e]
grad_w13[e]             += [g * up * silu'(gate) | g * silu(gate)]^T hidden_states[t]
grad_w2[e]              += w grad_out[t]^T a
grad_topk_weights[t, k]  = grad_out[t] . (a @ w2[e]^T)
```

- Off-rank slots get a zero `grad_topk_weights`, tokens without an on-rank slot a zero `grad_hidden_states` row,
  experts without rows zero weight gradients; nothing the forward saved is given. A default-router case of T tokens is
  one rank of a group whose 16 ranks hold T / 16 tokens each (all-to-all expert parallelism gives the rank the same
  pairs); `_onrank` cases put all 4 T pairs on the rank.

## Reference

`reference.py` takes `torch.autograd.grad` through `MistralLarge4TextExperts.forward` (lines 566-590 of the class at
553-590) in float64, expert by expert; off-rank slots belong to no expert. Check: Transformers' own
`MistralLarge4TextExperts` with 8 experts (eager, float64 on MI355X) agreed with it to 2.8e-15 of each gradient's
largest element or better (`grad_topk_weights` exactly) on both draws of seven cases from 128 to 61441 tokens, stress
cases among them.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, `_grouped_linear` 386-421, `_default_apply_gate` 568-579),
Transformers' default experts implementation, with its handling of off-rank slots. It recomputes the gate/up
product, SiLU-and-mul and the down product and keeps autograd's rounding points: bfloat16 GEMM outputs, the routing
weight's products in float32, each weight gradient summed per expert in float32 and rounded once, a token's slot rows
of `grad_hidden_states` added in bfloat16. No production kernel computes this backward: **the score is the speedup
over this port.** `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm, so each grouped product is a
`torch.bmm` over expert-sorted blocks padded for the most any routing needs (every slot on the rank): with the default
router its blocks hold 12.2 to 33.2 times the on-rank pairs of the timed cases, and it computes them all. Times
(amortized cold-cache CUDA graphs, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 12302 `_onrank` | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 14.25 | 19.60 | 31.36 | 26.69 | 37.68 | 62.69 | 73.57 | 84.81 | 152.42 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 70 cases,
all checked; 9 timed (above); the axis maximum, 8 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up and an odd count in each;
  143, 159, 191, 255, 1023; 4097 to 4099 and 61441 to 61443 (1 to 3 past a multiple of 512 to 4096); 2079 and 63519
  (31 past a multiple of 2048); odd multiples of 16 to 2048 in [4096, 8192), of 32 to 2048 at the largest sizes
  (65504 to 63488) and short ones (192 to 3072);
- stress cases, small and large: `_collapsed` (297, 65536), `_peaked` (145, 10267, 63519), `_sparse` (314, 24614),
  `_onrank` (2053, 12302, 49156, 65535), `_tails` (619, 4160, 33820), `_masked` (1043, 5120, 34838),
  `_tailexperts` (4608, 61441), `_hardtail` (61441 to 61443, 65535).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` 0.02. Counts are per scored draw.

- `hidden_states`: post-attention RMS-norm output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a common component of norm 24; one token in 256 (at least one) holds 16 times the median channel scale in 4
  shared channels.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 24 units with gate rows 32 times larger and up
  rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`), |gate| past 88.7 on 178 to 579051
  on-rank values; 48 units with gate rows 5 times larger and up rows 5 times smaller (4368 or more on-rank gates in
  each of [-7, -4] and [4, 7]).
- Routing: `MistralLarge4TextTopkRouter` in float64 over all 128 experts (softmax, top 4, renormalized), router rows
  of standard deviation `2 / sqrt(6144)` scaled by `exp(0.15 z)` per expert; the rank holds experts 0 to 7. Outside
  the stress cases the busiest expert gets 1.22 to 2.93 times the rank's mean load, and outside them and the last 32
  tokens 88.8% to 96.6% of the slots are off the rank and 61.5% to 86.1% of the tokens have no slot on it. The last 32 tokens
  (outside `_onrank`) are routed with the rank's logits raised by 3 and take the rank's 2 and the other ranks' 2 most
  probable experts. `_collapsed`: 2 of the rank's experts read the common component, in nearly every token's top 4.
  `_peaked`: logits of standard deviation 4 (10.9% to 39.8% of the on-rank weights below 0.01). `_sparse`: 4 of the
  rank's experts never chosen. `_onrank`: every slot on the rank. `_tailexperts`: up to four of the rank's experts
  keep only pairs of weight 0.25 or more, besides the last 32 tokens', until their counts are 1, 3, 31 and -1 modulo
  256 (128 or 64 where fewer pairs exist; skipped where too few: 3 and 2 form at 4608), and their tokens' `grad_out`
  rows are 16 times larger.
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss, below float16's
  normal range) or, with probability one half per draw, 2^-8 (a token-sum loss; 64 of the 140 scored draws, 11 of the
  34 from 32768 tokens up). The last 256 rows are 16 times larger in `_hardtail`; in `_masked` the rows of the last
  `floor(T / 32)` tokens and of `floor(T / 64)` earlier tokens with an on-rank slot are zero.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 4` and `max_violation_fraction: 1.5e-4`; `grad_w13`, `grad_w2`
and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 43, 43.5 and
41 dB (default: `baseline_relative`, `k: 2`, no violations).

- `grad_hidden_states`: each element within 4 times the larger of the baseline's error there and that error's RMS
  over the token's row, plus one output rounding, except at most 1.5e-4 of the elements (117 at 128 tokens, 60397 at
  65536), which must stay within 16 times that; an unbiased mean error. A row with fewer than 8 elements that the
  reference or the baseline makes nonzero (a token without an on-rank slot, or with a zero `grad_out` row) takes the
  baseline's error RMS pooled over all such elements. Correct implementations round elsewhere: slot rows added in
  another order or in float32, the gating backward rounded once after float32 products, float32 throughout, or
  Transformers' eager module. Rule: those that round at fewer points stay within the bound with their errors doubled;
  every one stays within it with at most half the admitted fraction over it and peaks below 8. On both scored draws of
  every case and 667 fresh draws, at most 1.1e-6 of a draw's elements are over it, peaks stay below 1.5 and mean errors
  below 0.68 of the bias test's threshold; doubled, the gating backward rounded once needs at most 1.32e-4, float32
  throughout none, and the module's bfloat16 slot rows up to 7.7e-4 (summed in float32) and 4.8e-3 (in bfloat16).
  With `k` this low, any token row of the baseline's output with an on-rank slot and a nonzero `grad_out` row exceeds
  16 times the bound when scaled by 0.8 or zeroed.
- `grad_w13`, `grad_w2`, `grad_topk_weights`: weight gradients sum each expert's rows over the tokens (an expert sums
  9 to 14 rows on average at 128 tokens) and `grad_topk_weights` has rows of 4 elements, fewer than the 8 a row's own error
  RMS needs. Rule: each floor at least 3 dB below the least accurate correct implementation on every draw measured;
  the lowest are 46.37 dB (`grad_w13`), 46.65 (`grad_w2`) and 44.07 (`grad_topk_weights`), each at the
  baseline's own rounding.

The baseline reads 45.71 to 47.13, 46.78 to 47.77, 46.65 to 47.06 and 44.63 to 53.12 dB SQNR on the four outputs'
scored draws.
