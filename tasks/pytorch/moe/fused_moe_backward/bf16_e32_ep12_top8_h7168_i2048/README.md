# Routed experts of Kimi K2, backward, one rank of 12-way expert parallelism (bf16, 32 of 384 experts, top-8, hidden 7168, intermediate 2048)

## Census origin

- Subset `model`, models `kimi_k2` (`moonshotai/Kimi-K2-Instruct` at revision
  `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5` at
  `4d01dfe0332d63057c186e0b262165819efb6611`, `text_config`), with the same expert constants (hidden 7168,
  `moe_intermediate_size` 2048, 384 experts, top-8, SiLU, `routed_scaling_factor` 2.827); phase `train`, direction
  `backward`.
- Block: the routed experts `DeepseekV3Experts` of `DeepseekV3MoE` (60 MoE layers). In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) they hold 76.0% of the model's training floor, 67.9% of that in their
  backward.
- The router is its own task (its top-8 choice can flip under rounding). With all 384 experts `grad_w13` would have
  11.3e9 elements, too many for the evaluator: the task is one rank of 12-way expert parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 65535, the group's tokens): `hidden_states [T, 7168]`, `w13 [32, 4096, 7168]`
  (`gate_up_proj`, gate rows first), `w2 [32, 7168, 2048]` (`down_proj`), `grad_out [T, 7168]`, bfloat16;
  `topk_weights [T, 8]` float32 (a token's 8 router weights, summing to 2.827 with `routed_scaling_factor`);
  `topk_ids [T, 8]` int32: 0 to 31 for the rank's experts (distinct within a token), 32 (`num_experts`, the declared
  `empty_id`) for an off-rank slot.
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
  experts without rows zero weight gradients; nothing the forward saved is given. A default-router case is one rank
  of a group whose 12 ranks hold T / 12 tokens each (about 2 T / 3 pairs here); `_onrank` puts all 8 T on the rank.

## Reference

`reference.py` takes `torch.autograd.grad` through `DeepseekV3Experts.forward`
(`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 174-198 of `DeepseekV3Experts` at 161-198,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, expert by expert; off-rank slots
belong to no expert. Check: Transformers' own `DeepseekV3Experts` (eager, float64 on MI355X, `.backward(grad_out)`)
agreed with it to 4.6e-15 of each gradient's largest element or better (`grad_topk_weights` exactly) on both draws of
the 128-, 2053- (`_onrank`), 4097-, 57376- (`_tailexperts`) and 61442-token (`_hardtail`) cases.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate` at
568-579), Transformers' default experts implementation, with its handling of off-rank slots. It recomputes the gate/up
product, SiLU-and-mul and the down product (`grad_topk_weights` reads it) and keeps autograd's rounding points:
bfloat16 GEMM outputs, the routing weight's products in float32, bfloat16 SiLU-and-mul backward, each weight gradient
summed per expert in float32 and rounded once, a token's slot rows of `grad_hidden_states` added in bfloat16 in expert
order. No production kernel computes this backward: the score is the speedup over this port. `torch._grouped_mm`
cannot be captured in a CUDA graph on ROCm, so each grouped product is one `torch.bmm` over expert-sorted blocks of
rows, padded for every slot on the rank: much of its time is padding.

Times (ms; amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 128 | 512 | 2048 | 2053 `_onrank` | 4093 | 8192 | 12302 `_onrank` | 2 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 16.99 | 20.49 | 30.55 | 31.14 | 40.38 | 60.55 | 79.99 | 91.64 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 54 cases,
all checked; 8 timed (the table), the axis maximum 65535 checked with a collapsed router. Across the cases:

- every residue modulo 32 and, in each power-of-two bucket from 128 up, modulo 4; an odd count in each bucket; odd
  multiples of 16 to 512 above 4096; 143, 159, 191, 255; 1025, 4097, 8193; 1, 2 and 3 past a multiple of 4096 (so
  of 512 to 2048) at 4097-4099 and 61441-61443; 2079 and 53279 (31 past a multiple of 2048); in each factor of 4 of
  the timed sizes a count more than half a 128- and a 256-token tile past a multiple of 256; 65535 (`B - 1` past a
  multiple of every power of two `B` up to 32768);
- 36852 and 40952 with every slot on the rank, on both sides of where a `[pairs, 7168]` buffer passes 2^31
  elements, and 38937 past where a `[T x 8, 7168]` buffer of every slot does;
- stress cases, small and large: `_collapsed` (830, 65535), `_peaked` (653, 38937), `_sparse` (297, 61443),
  `_onrank` (2053 to 40952), `_tails` (1011, 53279), `_masked` (2042, 49664), `_tailexperts` (57376) and
  `_hardtail` (61441 to 65535).

## Inputs

All drawn by `inputs.py`; synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: post-attention RMS-norm output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a common component of norm 24; one token in 256 holds 16 times the median channel scale in 4 shared channels.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger and up
  rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`), |gate| past 88.7 on 70 to 296562
  on-rank elements per scored draw; 16 units with gate rows 5 times larger and up rows 5 times smaller (at least 1726
  on-rank gates per scored draw in each of [4, 7] and [-7, -4]).
- `topk_ids`, `topk_weights`: `DeepseekV3TopkRouter` in float64 over all 384 experts (sigmoid scores, a correction
  bias of standard deviation 0.01 for the choice only, top 8 in descending biased score), router rows of standard
  deviation `2 / sqrt(7168)` scaled by `exp(0.1 z)` per expert, logits' mean near -5; the rank holds experts 0 to 31.
  A token has 0.53 to 0.81 slots on the rank on average, 39.7% to 60.2% of the tokens none, and the busiest expert
  gets 1.77 to 3.56 times the rank's mean load. `_collapsed`: 4 of the rank's experts in nearly every token's top 8
  (4.24 to 4.32 slots on the rank per token). `_peaked`: logits of standard deviation 5 about -12.5. `_sparse`: 8 of
  the rank's experts never chosen. `_onrank`: every slot on the rank. `_tailexperts`: the four experts with the most
  pairs of weight 0.4 or more keep only those (the rest move to the token's next expert) until their counts are 1, 3
  and 31 past a multiple of 256 and one short of one (of 128 or 64 where fewer pairs exist).
- `grad_out`: rows scaled by `exp(0.5 z)`, root mean square 2^-20 (a token-mean loss, below float16's normal range)
  or, with probability one half per draw, 2^-8 (a token-sum loss; 58 of the 108 scored draws). The last 4 tokens
  always have an on-rank slot (one without trades places with the last earlier token that has one); their rows take
  the draw's RMS without the spread, plus 0.05 of their norm (0.05 sqrt(T / 4096) below 4096 tokens) along the sum of
  their on-rank pairs' unit forward outputs `a @ w2[e]^T`. `_hardtail`: the last 256 rows at 16 times the draw's RMS,
  without the spread; `_tailexperts`: rows of tokens with a pair on a tail expert 16 times larger; `_masked`: the rows
  of the last `floor(T / 32)` tokens and of `floor(T / 64)` earlier ones with an on-rank slot zero (padded,
  loss-masked).

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 0.0008` (default `k: 2`, no
violations): each element within 8 times the larger of the baseline's error there and its row RMS, plus one output
rounding, except at most 0.08% of the elements (734 at 128 tokens), each within 16 times that; the mean error
unbiased relative to the baseline's. The baseline adds a token's slot rows in bfloat16 in expert order; correct
implementations add them in float32 or in bfloat16 in another order, compute SiLU-and-mul's backward in float32 and
round once, apply the routing weight after the down projection's input gradient, or keep float32 GEMM outputs. Rule:
each stays within the bound with its errors doubled. Over both scored draws of every case and 580 fresh draws (128 to
65535 tokens) doubled errors put at most 5.8e-4 of a draw's elements over it (bfloat16 slot sums, every slot on the
rank), none beyond 3.1 times it, every mean error below 0.8 of the bias test's threshold.

`grad_w13`, `grad_w2` and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype),
floors 43.5, 43.5 and 40 dB: at 128 tokens an expert sums 2 or 3 rows, so a weight-gradient row is about one product
and correct implementations reach several times an element-wise bound; a routing-weight gradient is one dot product.
Rule: each floor at least 3 dB below the least accurate correct implementation (those above, and the module's rounding
in its own GEMM shapes) on every draw measured (600 more for three of them at 128 to 146 tokens); the lowest are
46.61, 46.57 and 43.20 dB, all at 145 tokens. The baseline reads 44.74 to 46.90 (`grad_hidden_states`), 46.81 to 47.72,
46.88 to 47.09 and 45.92 to 50.11 dB on the scored draws.
