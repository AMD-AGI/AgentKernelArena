# Routed experts of Kimi K2, forward, one rank of 2-way expert parallelism (bf16, 192 of 384 experts, top-8, hidden 7168, intermediate 2048)

## Census origin

- Subset `model`, models `kimi_k2` (`moonshotai/Kimi-K2-Instruct` at revision
  `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5` at
  `4d01dfe0332d63057c186e0b262165819efb6611`, `text_config`), whose experts share every constant (`hidden_size` 7168,
  `moe_intermediate_size` 2048, `n_routed_experts` 384, `num_experts_per_tok` 8, `hidden_act` silu, `n_group` 1,
  `topk_group` 1, `norm_topk_prob` true, `routed_scaling_factor` 2.827); phase `train`, direction `forward`.
- Block: the routed experts `DeepseekV3Experts` of `DeepseekV3MoE` (60 MoE layers). In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) they hold 76.0% of the model's training floor (67.9% of that in their
  backward), the whole block 81.0%, its router 2.5% and its shared expert 2.3%.
- The router is its own task (its top-8 choice can flip under rounding). All 384 experts' weights (33.8 GB) would
  not fit the evaluator's copies: the task is one rank of 2-way expert parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 36867, the expert-parallel group's tokens): `hidden_states [T, 7168]`,
  `w13 [192, 4096, 7168]` (`gate_up_proj`, gate rows first) and `w2 [192, 7168, 2048]` (`down_proj`), bfloat16;
  `topk_weights [T, 8]` float32 (a token's 8 router weights, on and off the rank, times `routed_scaling_factor`:
  they sum to 2.827); `topk_ids [T, 8]` int32, the rank's local routing: 0 to 191 for the rank's experts (distinct
  within a token), 192 (`num_experts`, the declared `empty_id`) for a slot routed to the other rank, no pair here.
- Output: `out [T, 7168]` bfloat16; no mutable state. For each token `t` and on-rank slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over on-rank k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

- A token without an on-rank slot gets a zero row. A default-router case of T tokens is one rank of a group whose 2
  ranks hold T / 2 tokens each (all-to-all expert parallelism gives the rank the same pairs, about 4 T); `_onrank`
  cases put all 8 T pairs on the rank.

## Reference

`reference.py` is `DeepseekV3Experts.forward` (`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines
174-198 of `DeepseekV3Experts` at 161-198, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in
float64, expert by expert; off-rank slots belong to no expert, as in the module's loop. Check: Transformers' own
`DeepseekV3Experts` (eager, float64 on MI355X) returned exactly its output on both draws of the 128-, 2053-
(`_onrank`), 4093-, 24588- (`_sparse`) and 36867-token (`_collapsed`) cases.

## Baseline

`baseline/` is AITER's Triton MoE (ROCm/aiter at `652f2d4b`, MIT; provenance in `task.yaml`): a token sort that pads
each expert's rows to the GEMM tile (64 rows below 256 tokens, 128 below 1024, 256 from 1024), the gate/up grouped
GEMM with SiLU-and-mul in its epilogue, the down grouped GEMM times each slot's routing weight, and the sum of a
token's 8 slot rows. It sorts over 193 ids, so the off-rank slots form the last run of blocks: the down GEMM's
expert-parallel path (expert id -1, set by a small added kernel) writes their rows as zeros, and the SiLU-fused GEMM
stops at the rank's blocks, because its own expert-parallel path writes zeros over twice its output row's width. It
rounds the gate/up products to bfloat16, SiLU-and-mul once (computed in float32) and each slot's weighted down
product once, and sums the 8 rows in float32. The score is the speedup over this baseline. Its `[T, 8, 7168]` slot
buffer has 32-bit offsets, which overflow from 37450 tokens.

`pytorch_baseline/kernel.py` ports `grouped_mm_experts_forward`, the experts implementation Transformers selects by
default (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579), keeping its rounding points (bfloat16 products, SiLU and the product each
rounded, the float32 routing weights and sum rounded once). `torch._grouped_mm` copies its offsets to the host on
ROCm and cannot be captured in a CUDA graph, so each grouped product is one `torch.bmm` over expert-sorted blocks.

Times (ms; amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 128 | 512 | 2048 | 2053 `_onrank` | 4093 | 8192 | 2 x 8192 | 16390 `_onrank` | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 5.25 | 3.18 | 4.32 | 4.32 | 4.80 | 6.47 | 10.37 | 14.44 | 20.16 |
| PyTorch baseline | 9.78 | 11.18 | 13.50 | 13.35 | 17.04 | 23.12 | 33.75 | 32.62 | 51.47 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened. 55 cases, all
checked; 9 timed (the table), the axis maximum 36867 checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 within each tile band (128-255, 256-1023, 1024-36867 tokens) and in
  each power-of-two bucket from 128 up; an odd count in each bucket; odd multiples of 16 to 512 above 4096; 143, 159,
  191, 255; 1025, 4097, 8193; counts 1, 2 and 3 past a multiple of 4096 (so of 512, 1024 and 2048) at 4097-4099 and
  36865-36867; 2079 and 30751 (31 past a multiple of 2048); in each factor of 4 of the timed sizes a count more than
  half a 128- and a 256-token tile past a multiple of 256;
- up to four experts per case whose row counts end 1, 3 and 31 rows past a multiple of a 64-, 128- or 256-row tile
  or one row short of one; experts without rows in small and `_sparse` cases;
- stress cases, small and large: `_collapsed` (168, 36867), `_peaked` (145, 1538, 34812), `_sparse` (297, 24588),
  `_onrank` (653, 2053, 16390, 34837) and `_hardtail` (20490, 36866).

## Inputs

All drawn by `inputs.py`; synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 24 (7.4% of the power).
  One token in 1024 (at least one) holds +-84.7 (`sqrt(7168)`) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), |gate| past 88.7 (float32 `exp` overflow) on 445 to 255252 on-rank elements per scored
  draw; 16 units with gate rows 5 times larger (`w2` columns halved), over SiLU's near tails; one unit whose gate and
  up rows hold +-4 in the massive channel (`w2` column 256 times smaller): where a massive token meets such a gate of
  its own sign, `silu(gate) * up` passes float16's 65504 (1 to 152 elements per scored draw, the largest 1.126e5 to
  1.183e5; by construction in every draw).
- `topk_ids`, `topk_weights`: `DeepseekV3TopkRouter` in float64 over all 384 experts (sigmoid scores, a correction
  bias of standard deviation 0.01 for the choice only, top 8 in descending biased score), router rows of standard
  deviation `2 / sqrt(7168)` scaled by `exp(0.1 z)` per expert, logits' mean near -5; the rank holds experts 0 to
  191. Outside the stress cases a token has 3.71 to 4.23 slots on the rank on average, up to 2.4% of the tokens have
  none, the busiest expert gets 1.94 to 4.27 times the rank's mean load, and the mean first and eighth weights are
  0.537 to 0.569 and 0.232 to 0.243.
- Tail experts: up to four of the rank's experts (the four with the most pairs of weight 0.4 or more) keep only such
  pairs (the rest move to the token's next expert by biased score) until their counts are 1, 3 and 31 past a multiple
  of 256 and one short of one (of 128 or 64 where fewer pairs exist). On the scored draws all four exist from 8192
  tokens up outside `_collapsed` (287 to 1537 rows from 32768 up), some from 2053, none in `_collapsed`. The last 4
  tokens always have an on-rank slot (a token without one trades places with the last earlier token that has one).
- `_collapsed`: 4 of the rank's experts' router rows point along the common component (logits about 5), so they are
  in nearly every token's top 8 (5.92 to 5.95 slots on the rank per token). `_peaked`: logits of standard deviation 5
  about -12.5 (smallest on-rank weight per draw below 0.015). `_sparse`: 16 of the rank's experts (its first 4, last
  4 and a run of 8) never chosen. `_onrank`: the other rank's experts never chosen. `_hardtail`: the tail experts'
  `w2` 8 times larger (each of their rows several times a token's output power).

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 0.004` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and that error's row RMS, plus one output rounding,
except at most 0.4% of the elements (3670 at 128 tokens), which must stay within 16 times that; the mean error must
be unbiased relative to the baseline's. Correct implementations round elsewhere: at the module's points, once after a
fused activation, once after float32 products, only at the output, or each weighted row and then at every step of a
bfloat16 sum of a token's rows in slot order, its reverse or expert order (the eager loop). Rule: each stays within
the bound with its errors doubled. Over both scored draws of every case and 848 fresh draws (128 to 36867 tokens),
doubled errors put at most 4.1e-5 of a draw's elements over the bound for those summing in float32 and 3.5e-3 for
those adding in bfloat16 (8 rows on the rank), which sets the fraction; none exceeds 3.6 times the bound, and every
mean error stays below 0.85 of the bias test's threshold. The baseline reads 47.41 to 47.93 dB SQNR on the scored
draws (against the reference rounded to bfloat16).
