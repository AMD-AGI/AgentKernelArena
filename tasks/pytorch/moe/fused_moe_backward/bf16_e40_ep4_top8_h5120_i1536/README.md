# Routed experts of GLM-4.7, backward, one rank of 4-way expert parallelism (bf16, 40 of 160 experts, top-8)

## Census origin

- Subset `model`, model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`: hidden
  5120, `moe_intermediate_size` 1536, 160 routed experts, top-8, SiLU, `norm_topk_prob`, `routed_scaling_factor` 2.5),
  phase `train`, direction `backward`.
- Block: the routed experts `Glm4MoeExperts` of `Glm4MoeMoE` (89 of the 92 decoder layers). In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) they hold 55.4% of the model's training floor, 69.4% of that in their
  backward.
- The router is its own task. With all 160 experts `grad_w13` would have 2.5e9 elements, too many for the evaluator:
  the task is one rank of 4-way expert parallelism (40 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 5120]`,
  `w13 [40, 3072, 5120]` (`gate_up_proj`, gate rows first), `w2 [40, 5120, 1536]` (`down_proj`) and
  `grad_out [T, 5120]`, bfloat16; `topk_weights [T, 8]` float32 (summing to 2.5 per token, as the router computes
  them); `topk_ids [T, 8]` int32, the rank's local routing: 0 to 39 for the rank's experts (distinct within a token)
  and 40 (`num_experts`, the declared `empty_id`) for a slot routed to another rank, which is no pair of this rank.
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
  experts without rows zero weight gradients. Nothing the forward saved is given. With the default router a case of T
  tokens is one rank of a group whose 4 ranks hold T / 4 tokens each (all-to-all expert parallelism hands the rank the
  same on-rank pairs, about 2 T); `_onrank` cases put all 8 T pairs on the rank.

## Reference

`reference.py` takes `torch.autograd.grad` through `Glm4MoeExperts.forward`
(`src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines 344-368 of `Glm4MoeExperts` at 331-368,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, expert by expert; off-rank slots
belong to no expert. Check: Transformers' own `Glm4MoeExperts` (eager, float64 on MI355X) agreed with it to 2.4e-15 of
each gradient's largest element or better on both draws of six cases (128 to 6150 tokens).

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate` at
568-579), the experts implementation Transformers selects by default, with its expert-parallel handling of off-rank
slots. It recomputes the gate/up product, SiLU-and-mul and the down product (`grad_topk_weights` reads it) and keeps
autograd's rounding points: bfloat16 GEMM outputs, the routing weight's products in float32, bfloat16 SiLU-and-mul
backward, each weight gradient summed per expert in float32 and rounded once, a token's slot rows of
`grad_hidden_states` added in bfloat16 in expert order. No production kernel computes this backward: the score is the
speedup over this port. `torch._grouped_mm` copies its offsets to the host on ROCm and cannot be captured in a CUDA
graph, so each grouped product is one `torch.bmm` over expert-sorted blocks of rows, padded for the most any routing
needs (every slot on the rank). Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance
action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 10.75 | 13.26 | 19.57 | 25.15 | 36.98 | 53.59 | 83.47 |

With every slot on the rank (`_onrank`), 9 x 2731 tokens take 77.32 ms.

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 52 cases,
all checked; 8 timed (above; 4 x 8192 the largest); the axis maximum, 8 x 8192, is checked with a collapsed router.
Across the cases:

- every residue modulo 32 (3, 10 and 13 only with `_hardtail`, at 12291, 28682 and 20493 tokens, the others at 8213
  tokens or fewer); every residue modulo 4 in each power-of-two bucket from 128 (the last 32768-65536), residues 2 and
  3 of the buckets from 16384 with 16 times larger last rows (`_hardtail`); an odd count in every bucket; 143 and 255;
  one, two and three tokens past a multiple of 4096, short (4097, 8194, 12291) and above half the maximum (61441,
  57346, 53251); 65535, `B - 1` past a multiple of every power of two `B` from 4 to 32768;
- 45068 and 53251 tokens with every slot on the rank, below and above 52429, where a buffer of all 8 slots at width
  5120 passes 2^31 elements;
- stress cases, small and large: `_collapsed` (409, 65536), `_peaked` (997, 47108), `_sparse` (3002, 40984), `_onrank`
  (1543 to 53251), `_tails` (521, 49160), `_masked` (2044, 57358), `_tailexperts` (6150, 63518) and `_hardtail` (12291
  to 65535).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean
  square, plus a common component of norm 24 (the mean direction); one token in 256 (at least one) holds 16 times the
  median channel scale in 4 shared channels.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger and up
  rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`), whose |gate| passes 88.7 on 111 to
  223667 on-rank elements per scored draw; 16 units with gate rows 5 times larger and up rows 5 times smaller (at
  least 1847 on-rank gates per scored draw in each of [4, 7] and [-7, -4]).
- `topk_ids`, `topk_weights`: `Glm4MoeTopkRouter` in float64 over all 160 experts (sigmoid scores plus a correction
  bias of standard deviation 0.01 for the choice, top 8, renormalized, times 2.5), router rows of standard deviation
  `2 / sqrt(5120)` scaled by `exp(0.2 z)` per expert, logits of mean about -4; the rank keeps experts 0 to 39. With
  this router a token has 1.66 to 2.47 slots on the rank on average, 3.1% to 20.4% of the tokens have none, and the
  busiest expert gets 1.89 to 4.15 times the rank's mean load. The last 3 tokens always have an on-rank slot: where
  the router gave one none, its lowest-weight slot moves to the rank's expert with the highest biased score.
  `_collapsed`: 4 of the rank's experts in nearly every token's top 8 (4.81 to 4.91 slots on the rank per token).
  `_peaked`: logits of mean about -10 and standard deviation about 5 (up to 0.42% of the on-rank weights below 0.01).
  `_sparse`: 16 of the rank's experts (the first 4, the last 4 and a run of 8) never chosen. `_onrank`: the rank's
  correction bias 1 larger, so every slot is on the rank. `_tailexperts`: up to four of the rank's experts keep only
  pairs of weight 0.4 or more, their row counts 1, 3, 31 and -1 modulo 256 (128 or 64 where fewer pairs exist; three
  form at 6150 tokens), and the last tokens' move above can then add a pair of any weight to one (0.1118 on a
  63518-token draw, giving 1280 rows).
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss) or, with
  probability one half per draw, 2^-8 (a token-sum loss; 57 of the 104 scored draws). The last 256 rows are 16 times
  larger in `_hardtail`, and the rows of tokens with a pair on a tail expert in `_tailexperts`; in `_masked` the rows
  of the last `floor(T / 32)` tokens and of `floor(T / 64)` earlier tokens with an on-rank slot that are not spike
  tokens are zero, as padded and loss-masked tokens' are.

## Comparison

- `grad_hidden_states`: `baseline_relative` with `k: 8` and `max_violation_fraction: 6e-4` (default `k: 2`, no
  violations). Correct implementations round elsewhere: SiLU-and-mul's backward rounded once, float32 GEMM outputs,
  the routing weight applied after the down product's input gradient, and a token's pair rows added in float32 or in
  bfloat16 in slot order or its reverse. Rule: each stays within the bound with its errors doubled. Over both scored
  draws of every case and 1969 fresh draws, doubled errors put at most 4.6e-4 of a draw's elements over the bound
  (bfloat16 sums of 8 pair rows, every slot on the rank), which sets the fraction; none exceeds 2.95 times the bound,
  and every mean error stays below 0.83 of the bias test's threshold. A token row left at zero exceeds 16 times the
  bound.
- `grad_w13`, `grad_w2`: `sqnr`, `min_db: 43.5`. A weight-gradient row sums an expert's rows, a handful at small
  sizes, so a per-row bound compares one or two samples there.
- `grad_topk_weights`: `sqnr`, `min_db: 41.5`. Its rows are a token's 8 slots, mostly off-rank zeros.

Rule for the `sqnr` floors (against the reference rounded to the output's dtype): each floor sits at least 3 dB below
the least accurate correct implementation on every draw measured (Transformers' own modules on the scored draws among
them): 46.75 dB (`grad_w13`, the routing weight applied after the down product's input gradient, 158 tokens), 46.75
(`grad_w2`, the baseline, 128 tokens) and 44.69 (`grad_topk_weights`, the baseline, 128 tokens). The baseline reads
46.99 to 47.81, 46.87 to 47.02 and 46.88 to 50.00 dB on the scored draws.
