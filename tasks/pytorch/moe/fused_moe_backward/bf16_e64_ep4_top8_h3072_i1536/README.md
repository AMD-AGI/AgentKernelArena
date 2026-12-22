# Routed experts of MiniMax-M2.7, backward, one rank of 4-way expert parallelism (bf16, 64 of 256 experts, top-8)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`): hidden 3072, `intermediate_size` 1536, 256 routed experts, top-8, SiLU,
  an MoE block in each of 62 layers.
- Block: the routed experts `MiniMaxM2Experts` (`src/transformers/models/minimax_m2/modeling_minimax_m2.py` lines
  67-104, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `MiniMaxM2SparseMoeBlock`. In the
  Census v2 training inventory (MI355X, 1 x 4093 tokens) they hold 70.8% of the model's training floor, 68.8% of that
  in their backward. The router is its own task. The task is one rank of 4-way expert parallelism (64 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 32768, the expert-parallel group's tokens): `hidden_states [T, 3072]`,
  `w13 [64, 3072, 3072]` (`gate_up_proj`, gate first), `w2 [64, 3072, 1536]` (`down_proj`) and
  `grad_out [T, 3072]`, bfloat16; `topk_weights [T, 8]` float32 (a token's 8 router weights, summing to one);
  `topk_ids [T, 8]` int32, the rank's local routing: 0 to 63 for the rank's experts (distinct within a token) and 64
  (`num_experts`, the declared `empty_id`) for a slot routed to another rank, which is no pair of this rank.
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
  experts without rows zero weight gradients; nothing the forward saved is given. With the default router a case of T
  tokens is one rank of a group whose 4 ranks hold T / 4 tokens each (all-to-all expert parallelism gives it the same
  pairs).

## Reference

`reference.py` takes `torch.autograd.grad` through `MiniMaxM2Experts.forward` (lines 80-104 of the class at 67-104) in
float64, expert by expert; off-rank slots belong to no expert. Check: the pinned module with 64 experts (eager, float64
on MI355X) agreed with it to 1.6e-14 of each gradient's largest element or better (`grad_topk_weights` exactly) on
both draws of six cases (133 to 32768 tokens).

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate`
at 568-579), Transformers' default experts implementation, with its handling of off-rank slots. It recomputes the
gate/up product, SiLU-and-mul and the down product, with autograd's rounding points: bfloat16 GEMM outputs, float32
routing-weight products, weight gradients summed per expert in float32 and rounded once, a token's slot rows of
`grad_hidden_states` added in bfloat16 in expert order. The task vendors no production kernel for this backward:
**the score is the speedup over this port.** `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm, so each
grouped product is one `torch.bmm` over expert-sorted blocks of a power-of-two height, padded for the most any routing
needs: every slot on the rank. With the default router about 2 of a token's 8 slots are on the rank, so the blocks
hold 8.3 to 52.0 times the on-rank pairs on the default-router timed cases (padding rows carry a zero routing
weight), 2.3 to 4.9 times on the `_onrank` ones. Times (amortized cold-cache CUDA graphs, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 2053 on-rank | 1 x 4093 | 1 x 8192 | 12288 on-rank | 2 x 8192 | 3 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 10.71 | 12.62 | 17.71 | 17.82 | 21.17 | 31.75 | 37.61 | 42.66 | 61.23 |

## Workloads

`num_tokens` is the group's micro-batch, batch x sequence length (sequence 128-8192), flattened. 57 cases, 9 timed
(above); the axis maximum, 4 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last ending at 32768)
  and an odd count in each; 4097 to 4099 and 28673 to 28675 (one to three past a multiple of every power of two to
  4096); 32767; odd multiples of every power of two from 16 to 32768, those of 32 to 2048 both in [4096, 8192) and
  within 2048 of the maximum;
- stress cases, small and large: `_collapsed` (297, 32768), `_peaked` (2730, 32704), `_sparse` (1043, 32640),
  `_onrank` (2053, 12288, 32512), `_tails` (525, 32256), `_masked` (1534, 31744), `_tailexperts` (18456, 26638),
  `_hardtail` (28673 to 28675, 32767).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` default 0.02. Counts per scored draw.

- `hidden_states`: post-attention RMS-norm output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a common component of norm 16; one token in 256 holds 16 times the median scale in 4 shared channels.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger and up
  rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`), |gate| past 88.7 (35 to 34356 on-rank
  values); 16 with gate rows 5 times larger and up rows 5 times smaller (at least 840 on-rank gates in each of [4, 7]
  and [-7, -4]). `_tails` also puts 8 of the 16 in bands of SiLU's near tails (gates near 4.25, 4.75,
  -4.5 to -7.5 on every token), whose gate rows then carry 6.3% to 7.3% of `grad_w13`.
- Routing: `MiniMaxM2TopKRouter` in float64 over all 256 experts (logits of mean -4 and standard deviation about 2,
  scaled by `exp(0.2 z)` per expert), each token's slots in a random order; the rank holds experts 0 to 63. Counting
  back from the last token, the last 32 tokens have 4, 0 and 8 slots on the rank in turn (all 8 in `_onrank`). With
  the default router a token has 1.69 to 2.72 slots on the rank on average, 5.3% to 21.9% of the tokens have none and
  the busiest expert gets 2.56 to 6.72 times the mean load. `_collapsed`: 4 of the rank's experts in nearly
  every token's top 8. `_peaked`: logits of mean -12, standard deviation 4 (2.9% to 30.4% of the on-rank weights
  below 0.01). `_sparse`: 16 of the rank's experts never chosen. `_onrank`: every slot on the rank. `_tailexperts`:
  up to four of the rank's experts keep only pairs of weight 0.1 or more, besides the last 32 tokens', until their
  counts are 1, 3, 31 and -1 modulo 256 (128 or 64 where fewer pairs exist; skipped where too few: four form on every
  draw), their tokens' `grad_out` rows 16 times larger.
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss, below float16's
  normal range) or, with probability one half per draw, 2^-8 (a token-sum loss; 58 of the 114 scored draws). The
  last 256 rows are 16 times larger in `_hardtail`; in `_masked` the rows of the last `floor(T / 32)` tokens and of
  `floor(T / 64)` earlier tokens with an on-rank slot are zero, as padded and loss-masked tokens' are.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 7` and `max_violation_fraction: 2e-5`; `grad_w13`, `grad_w2`
and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 43.5, 43.5 and
42 dB (default: `baseline_relative`, `k: 2`, no violations).

- `grad_hidden_states`: each element within 7 times the larger of the baseline's error there and its row's RMS, plus
  one output rounding, except at most 2e-5 of the elements (7 at 128 tokens, 2013 at 32768, 0.66 of a token row),
  which must stay within 16 times that; an unbiased mean error. A row that the reference and the baseline both make
  exactly zero (no on-rank slot, or a zero `grad_out` row) holds no error sample: its elements are held to 7 times the
  baseline's error RMS pooled over the elements either one makes nonzero. Rule: implementations that round at fewer
  or other points (slot rows added in float32, the gating backward in float32 rounded once, the routing weight
  applied after the down product's input gradient, float32 GEMMs, the module's rounding in per-expert products) stay
  within it with their errors doubled (at most half of the admitted elements need more than `k`, none of the others
  more than `k / 2`), `k` the smallest that allows it with a fraction of at most about 2e-5. Over both scored draws of
  every case and 538 fresh draws (40 per case below 400 tokens down to 2 above 8192) at most 1.56e-5 of a draw's
  elements need more than `k / 2`, none more than `k`, every mean error below 0.80 of the bias threshold; `k: 6`
  would need 6.82e-5. Slot rows added in bfloat16 in another order than the baseline's pass with their own
  errors (at most 2.3e-6 of a draw's elements over the bound), not doubled (9.32e-5). On every scored draw, any
  nonzero token row of the baseline's output zeroed or scaled by 0.8 puts more than 2e-5 of the output over the bound
  (at least 1.21 times the admitted count).
- `grad_w13`, `grad_w2`, `grad_topk_weights`: at 128 tokens an expert sums about 5 pairs, and an element-wise bound
  on a row of a handful of products compares single roundings; `grad_topk_weights` rows of 8, mostly off-rank zeros,
  pool their RMS. Rule: each floor at least 3 dB below the least accurate of the
  implementations above (bfloat16 slot sums in any order included) on every draw measured; the lowest are 46.81 dB
  (`grad_w13`), 46.63 (`grad_w2`) and 45.38 (`grad_topk_weights`), on fresh draws of 146 to 525 tokens. The baseline
  reads 44.72 to 46.40, 46.92 to 47.66, 46.71 to 46.92 and 46.89 to 49.25 dB on the four outputs' scored draws.
