# Routed experts of Mistral Large 4, forward, one rank of 2-way expert parallelism (bf16, 64 of 128 experts, top-4, hidden 6144, intermediate 6144)

## Census origin

- Subset `model`, model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `text_config`: hidden 6144, `moe_intermediate_size` 6144, 128 routed
  experts, top-4 of one group, `routed_scaling_factor` 1.0, SiLU; 71 MoE layers); phase `train`, direction `forward`.
- Block: the routed experts `MistralLarge4TextExperts` (`src/transformers/models/mistral_large4/modeling_mistral_large4.py`
  lines 553-590, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `MistralLarge4TextMoE`.
  In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the MoE blocks hold 72.2% of the model's
  training floor and the routed experts 64.8% (67% of that in their backward).
- The router is its own task (its top-4 choice can flip under rounding). All 128 experts' weights (29.0 GB) would not
  fit the evaluator's copies of a timed case: the task is one rank of 2-way expert parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 32771, the expert-parallel group's tokens): `hidden_states [T, 6144]`,
  `w13 [64, 12288, 6144]` (`gate_up_proj`, gate rows first) and `w2 [64, 6144, 6144]` (`down_proj`), bfloat16;
  `topk_weights [T, 4]` float32 (a token's 4 router weights, on and off the rank, summing to one); `topk_ids [T, 4]`
  int32, the rank's local routing: 0 to 63 for the rank's experts (distinct within a token), 64 (`num_experts`, the
  declared `empty_id`) for a slot routed to the other rank, no pair here; a token's 4 slots in no particular order.
- Output: `out [T, 6144]` bfloat16; no mutable state. For each token `t` and on-rank slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over on-rank k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

- A token without an on-rank slot gets a zero row. A default-router case of T tokens is one rank of a group whose 2
  ranks hold T / 2 tokens each (all-to-all expert parallelism gives the rank the same pairs); `_onrank` cases put all
  4 T pairs on the rank. The router hands the experts float32 weights, as the operator takes them.

## Reference

`reference.py` is `MistralLarge4TextExperts.forward` (lines 566-590 of the class at 553-590) in float64, expert by
expert; off-rank slots belong to no expert, as in the module's loop. Check: Transformers' own
`MistralLarge4TextExperts` with 64 experts (eager, float64 on MI355X) returned exactly its output on both draws of
the 128-, 159- (`_collapsed`), 297- (`_sparse`), 2053- (`_onrank`), 4093- and 32771-token (`_collapsed`) cases.

## Baseline

`baseline/` is AITER's Triton MoE (ROCm/aiter at `652f2d4b`, MIT; provenance in `task.yaml`): a token sort that pads
each expert's rows to the GEMM tile (64 rows below 256 tokens, 128 below 1024, 256 from 1024), the gate/up grouped
GEMM with SiLU-and-mul in its epilogue, the down grouped GEMM times each slot's routing weight, and the sum of a
token's 4 slot rows. It sorts over 65 ids, so the off-rank slots form the last run of blocks, which the down GEMM's
expert-parallel path (expert id -1, set by a small added kernel) writes as zeros. It rounds the gate/up products to
bfloat16, SiLU-and-mul once (computed in float32) and each slot's weighted down product once, and sums the 4 rows in
float32. The score is the speedup over this baseline.

`pytorch_baseline/kernel.py` ports `grouped_mm_experts_forward`, Transformers' default experts implementation
(`src/transformers/integrations/moe.py` lines 424-537, `_grouped_linear` 386-421, `_default_apply_gate` 568-579),
with its rounding points. `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm (it copies its offsets to
the host), so each grouped product is a `torch.bmm` over expert-sorted blocks padded for the most any routing needs;
its time is not the module's.

Times (ms; amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 8192 | 16390 `_onrank` | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4.77 | 2.72 | 3.75 | 3.70 | 4.53 | 6.68 | 11.30 | 16.72 | 21.59 |
| PyTorch baseline | 9.09 | 11.46 | 15.70 | 15.40 | 23.02 | 24.72 | 41.50 | 35.18 | 59.01 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened. 61 cases, all
checked; 9 timed (the table), the axis maximum 32771 checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 within each tile band and each power-of-two bucket from 128 up; an
  odd count in each bucket; odd multiples of 16 and 32 (4112, 4128) and of each power of two from 64 to 2048, short
  (192 to 6144) and at the largest sizes (32704 to 30720); 143, 159, 191, 255, 1023, 32767; 4097 to 4099 and 32769
  to 32771 (1 to 3 past a multiple of 512 to 4096); 2079 and 30751 (31 past a multiple of 2048);
- experts whose row counts end 1, 3, 31 and 255 rows past a multiple of a tile; experts without rows;
- stress cases, small and large: `_collapsed` (159, 32771), `_peaked` (145, 31744), `_sparse` (297, 32512),
  `_onrank` (2053, 16390, 32704) and `_hardtail` (10267, 32770).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` 0.02. Ranges are over both scored
draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 24 (8.57% of the power).
  One token in 1024 (at least one) holds +-`sqrt(6144)` (78.38) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 24 units with gate rows 32 times larger (`w2`
  columns 8 times smaller; |gate| past 88.7 on 495 to 286529 on-rank values per draw); 48 with gate rows 5 times
  larger (`w2` columns halved), over SiLU's near tails; one whose gate and up rows hold +-4 in the massive channel
  (`w2` column 256 times smaller), so a massive token meeting such a gate of its sign has `silu(gate) * up` past
  float16's 65504 (1 to 84 values per draw, up to 1.007e5; by construction in every draw).
- `topk_ids`, `topk_weights`: `MistralLarge4TextTopkRouter` in float64 over all 128 experts (softmax, top 4,
  renormalized), router rows of standard deviation `2 / sqrt(6144)` scaled by `exp(0.15 z)` per expert; the rank holds
  experts 0 to 63. Outside the stress cases a token has 1.58 to 2.38 slots on the rank on average, 1.56% to 12.42%
  of the tokens have none, the busiest expert gets 1.86 to 4.72 times the rank's
  mean load, up to 8 experts get no row (none from 4096 tokens up), and the mean largest and smallest of a token's
  weights are 0.485 to 0.530 and 0.103 to 0.122.
- Tail experts: up to four of the rank's experts (the four with the most pairs of weight 0.25 or more, `_collapsed`'s 2
  hot experts excepted) keep only such pairs (the rest move to the token's next expert) until their counts are 1, 3, 31
  and -1 modulo 256 (or 128 or 64 where fewer pairs exist; skipped where too few). On the scored draws: none below 1023
  tokens, at most three below 3072, three or four up to 4128, all four from 6144 up, at 256-row residues from 24584 up
  but at 32771 (`_collapsed`). The last 4 tokens always have a slot on the rank and, outside `_onrank` and `_collapsed`,
  one off it.
- `_collapsed`: 2 of the rank's experts read the common component (logits about 7), in nearly every token's top 4
  (32734 to 32744 rows each at 32771 tokens). `_peaked`: logits of standard deviation 4 (the smallest on-rank weight
  reaches 1.441e-7). `_sparse`: 16 of the rank's experts (its first 4, last 4 and a run of 8) never chosen.
  `_onrank`: the other rank's experts never chosen. `_hardtail`: the tail experts' `w2` 8 times larger.

## Comparison

`out` uses `baseline_relative` with `k: 7` and `max_violation_fraction: 1e-5` (default `k: 2`, no violations): each
element within 7 times the larger of the baseline's error there and that error's RMS over the token's row, plus one
output rounding, except at most 1e-5 of the elements (7 at 128 tokens, 2013 at 32771), which must stay within 16
times that; an unbiased mean error. A row with fewer than 8 elements that the reference or the baseline makes nonzero
(a token without an on-rank slot) takes the baseline's error RMS pooled over all such elements.

Correct implementations round elsewhere: at the module's points (SiLU and the product each rounded to bfloat16, two
roundings of the activation where the baseline has one), with a bfloat16 sum of a token's rows (in slot order, its
reverse, or expert order as Transformers' eager loop), once after a fused activation and float32 products, or only at
the output. Rule: those that round at fewer points than the baseline stay within the bound with their errors doubled;
every one stays within it with at most half the admitted fraction over it and peaks below 8. On both scored draws of
every case and 651 fresh draws (128 to 32771 tokens), doubled errors put at most 8.6e-7 of a draw's elements over the
bound (a fused activation; none in float32 throughout); the module's rounding and bfloat16 sums put at most 2.1e-6
over it, peaks below 1.4, and need up to 1.92e-3 with their errors doubled; every mean error stays below 0.80 of the
bias test's threshold. On every measured draw, any token row of the baseline's output with an on-rank slot, scaled by
0.8, either exceeds 16 times the bound or puts at least 2.41 times the admitted count over it, and zeroed exceeds 16
times it. The baseline reads 47.55 to 48.09 dB SQNR on the scored draws (against the reference rounded to bfloat16).
