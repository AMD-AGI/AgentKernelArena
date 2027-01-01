# Routed experts of DeepSeek-V4-Pro, forward, one rank of 4-way expert parallelism (bf16, 96 of 384 experts, top-6, hidden 7168, intermediate 3072, clamped SwiGLU)

## Census origin

- Subset `model`, model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at revision
  `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `moe_intermediate_size` 3072,
  `n_routed_experts` 384, `num_experts_per_tok` 6, `swiglu_limit` 10.0, `routed_scaling_factor` 2.5), phase
  `train`, direction `forward`.
- Block: the routed experts `DeepseekV4Experts` of `DeepseekV4SparseMoeBlock`. In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) they hold 35.0% of the model's training floor (67.4% of that in their backward), the
  whole MoE block 36.5%.
- The router's top-6 choice can flip under rounding, so it is its own task; this one takes its decisions as inputs.
  All 384 experts' weights (50.7 GB) would not fit the evaluator's copies: the task is one rank of 4-way expert
  parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 32768, the expert-parallel group's tokens): `hidden_states [T, 7168]`,
  `w13 [96, 6144, 7168]` (`gate_up_proj`, gate rows first) and `w2 [96, 7168, 3072]` (`down_proj`), bfloat16;
  `topk_weights [T, 6]` float32 (a token's 6 router weights, on and off the rank, times `routed_scaling_factor`: they
  sum to 2.5); `topk_ids [T, 6]` int32, the rank's local routing: 0 to 95 for the rank's experts (distinct within a
  token), 96 (`num_experts`, the declared `empty_id`) for a slot routed to another rank, no pair here.
- Output: `out [T, 7168]` bfloat16; no mutable state. For each token `t` and on-rank slot `k`, `e = topk_ids[t, k]`:

```text
[g | u] = hidden_states[t] @ w13[e]^T
a       = silu(min(g, 10)) * clamp(u, -10, 10)
out[t]  = sum over on-rank k of topk_weights[t, k] * (a @ w2[e]^T)
```

- The clamp limit 10 is part of the operator. A token without an on-rank slot gets a zero row. A default-router case of
  T tokens is one rank of a group whose 4 ranks hold T / 4 tokens each (all-to-all expert parallelism gives the rank
  the same pairs, about 1.5 T); `_onrank` cases put all 6 T pairs on the rank. The routing weights are float32, as in
  every `fused_moe` operator.

## Reference

`reference.py` is `DeepseekV4Experts.forward` (`src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines
1050-1065, with `_apply_gate` at 1067-1074, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`)
in float64, expert by expert; off-rank slots belong to no expert, as in the module's loop. Check: Transformers' own
`DeepseekV4Experts` (eager, float64 on MI355X) returned exactly its output (largest difference 0) on both draws of the
4093- and 2053-token (`_onrank`) cases and one draw each of the 129- and 32768-token (`_collapsed`) cases.

## Baseline

`baseline/kernel.py` ports `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with
`_grouped_linear` at 386-421), the experts implementation Transformers selects by default, with its handling of
off-rank slots and `DeepseekV4Experts`' `_apply_gate`. It keeps upstream's rounding points for the products: both in
bfloat16 with bfloat16 outputs, the clamps, SiLU and the product as bfloat16 elementwise operations. With the task's
float32 routing weights (the bfloat16 model's router hands bfloat16 ones, with which upstream rounds each weighted row
to bfloat16) each token's 6 weighted rows are float32 and their sum is rounded once to bfloat16.

The baseline is PyTorch because no production kernel in this repository computes this clamped SwiGLU over bfloat16
expert weights. `torch._grouped_mm` copies its offsets to the host on ROCm and cannot be captured in a CUDA graph, so
each grouped product is one `torch.bmm` over blocks of the expert-sorted rows, padded for the most any routing needs
(every slot on the rank): with the default router about a quarter of the slots are on the rank, and the port
multiplies the padding blocks all the same. **The score is the speedup over this port.** Times (ms; amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 8192 | 5 x 3278 `_onrank` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 8.07 | 9.68 | 14.01 | 13.32 | 15.14 | 22.65 | 31.98 | 31.86 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened. 60 cases, all checked;
8 timed (the table), the axis maximum 32768 checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 and an odd count in each power-of-two bucket from 128 up; 143, 159,
  191, 255; 4097-4099 and 28673-28675 (1 to 3 past a multiple of 4096); 2079 and 30751 (31 past a multiple of 2048);
  32767; odd multiples of 64 to 2048 below 4096 and above 16384, of 16, 32 and 4096; in each factor of 4 of the timed
  sizes a count past half a 128- and a 256-token tile;
- four tail experts (Inputs) in every case from 16384 tokens up but the collapsed one, fewer or none below; experts
  without rows in small and `_sparse` cases;
- stress cases, small and large: `_collapsed` (297, 32768), `_peaked` (2730, 16448), `_sparse` (1043, 16640),
  `_onrank` (2053, 16390, 16896, 30751) and `_hardtail` (32767).

## Inputs

All drawn by `inputs.py`; synthetic, the weights at the config's `initializer_range` 0.02.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 24; one token in 1024 (at
  least one) holds +-84.7 in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 32 units with gate and up rows 4.5 times larger,
  8 with gate rows and 8 with up rows 24 times larger, one unit holding +-4 in the massive channel (these 49 units'
  `w2` columns 8 times smaller), and 8 dead units whose gate rows read the common component with weight -30/24 and up
  rows with 16/24 (on the scored draws their gates stay below -18.4 and their ups above 5.6), with positive `w2`
  columns (`0.02 exp(0.25 z)`). Per on-rank pair the scored draws hold 6.4 to 6.9 gates above 10, 6.1 to 6.9 ups below
  -10, 14.3 to 14.8 above 10, 37.9 to 41.6 gates in each of [-7, -4] and [4, 7] and 0.09 to 0.21 gates below -88.7 (at
  least 21 per draw); the largest |pre-activation| per draw is 149 to 345.
- `topk_ids`, `topk_weights`: `DeepseekV4TopKRouter` in float64 over all 384 experts (scores `sqrt(softplus(logit))`,
  a correction bias of standard deviation 0.01 for the choice only, top 6 in descending biased score, the chosen
  scores renormalized and times 2.5), logits of mean about -10 and standard deviation about 4; the rank holds experts
  0 to 95. Outside the stress cases a token has 1.27 to 1.63 slots on the rank on
  average, 13.8% to 23.9% of the tokens have none, the busiest expert gets 1.96 to 5.14 times the rank's mean load and
  the smallest on-rank weight per draw is 0.069 to 0.187. The last 4 tokens always have a slot on the rank.
- Tail experts: up to four of the rank's experts keep only pairs of weight 0.5 or more (the others move to the
  token's next expert), their counts 1, 3 and 31 past a multiple of 256 and one short of one (or of 128 or 64).
- `_collapsed`: 4 of the rank's experts' router rows point along the common component (logits about 10): 4.43 to 4.49
  slots on the rank per token. `_peaked`: logits of standard deviation 7 about -20 (smallest on-rank weight per draw
  below 0.023). `_sparse`: 16 of the rank's experts never chosen. `_onrank`: every slot on the rank.
  `_hardtail`: the tail experts' `w2` 8 times larger.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 1e-5` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and that error's RMS over the token's row, plus one
output rounding, except at most 1e-5 of the elements (9 at 128 tokens, 2348 at 32768, less than half a row), which must
stay within 16 times that; the mean error must be unbiased relative to the baseline's. On every scored draw, the
baseline's output with any one token row scaled by 0.8 or zeroed puts at least 2.4 times the admitted elements over
the bound or exceeds 16 times it.

The rule: implementations that round at the baseline's points, at fewer or at other points stay within the bound with
their errors doubled (at most half of the admitted elements need more than `k`, none of the others more than `k / 2`).
On both scored draws of every case and 984 fresh draws (128 to 32768 tokens), with the module's rounding, a fused
activation rounded once, float32 products and float32 throughout, at most 2.2e-6 of a draw's elements need more than `k / 2` and none more than `k`; every mean error stays
below 0.85 of the bias threshold. Summing a token's rows in bfloat16 (slot order, its reverse, or expert order as
Transformers' eager loop does) adds up to 5 roundings: such sums put up to 2.0e-6 of a draw's elements over the bound,
and up to 4.0e-4 over half of it. The output is continuous at the clamp limits: no margin from them is drawn. The
baseline reads 46.98 to 47.10 dB SQNR on the scored draws (against the reference rounded to bfloat16).
