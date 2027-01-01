# Routed experts of Qwen3-Coder-480B-A35B, forward (bf16, 160 experts, top-8, hidden 6144, intermediate 2560)

## Census origin

- Subset `model`, model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`, `config.json`: `hidden_size` 6144, `moe_intermediate_size` 2560,
  `num_experts` 160, `num_experts_per_tok` 8, `norm_topk_prob` true, `hidden_act` silu), phase `train`, direction
  `forward`.
- Block: the routed experts `Qwen3MoeExperts` of `Qwen3MoeSparseMoeBlock` (all 62 decoder layers). In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) `Qwen3MoeExperts` holds 65.0% of the model's training floor
  (67.6% of that in its backward), the whole block 65.4% and its router 0.4%.
- The router's top-8 choice can flip under rounding, so it is its own task; this one takes its decisions as inputs.

## Interface

- Inputs (T = `num_tokens`, 128 to 40960): `hidden_states [T, 6144]`, `w13 [160, 5120, 6144]` (Transformers'
  `gate_up_proj`, gate rows first) and `w2 [160, 6144, 2560]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32
  and `topk_ids [T, 8]` int32 (a token's 8 ids are distinct; its weights sum to one, largest first). The bfloat16
  model hands the experts bfloat16 weights; the operator takes them in float32.
- Output: `out [T, 6144]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

## Reference

`reference.py` is `Qwen3MoeExperts.forward` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 223-247
of `Qwen3MoeExperts` at 210-247, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64,
expert by expert; nothing is rounded. Check: Transformers' own `Qwen3MoeExperts` (eager, float64 on MI355X) returned
exactly its output on both draws of the 128-, 3002- (dead experts), 4093- and 40960-token (collapsed) cases.

## Baseline

`baseline/` is AITER's Triton MoE (ROCm/aiter at `652f2d4b`, MIT; provenance in `task.yaml`): a token sort that pads
each expert's rows to the GEMM tile, the gate/up grouped GEMM with SiLU-and-mul in its epilogue, the down grouped GEMM
times each slot's routing weight, and the sum of a token's 8 slot rows. AITER's gfx950 table picks the tile by token
count: 64 rows below 256 tokens, 128 below 1024, 256 from 1024. It rounds the gate/up products to bfloat16, computes
SiLU-and-mul in float32 and rounds it once, rounds each slot's weighted down product once and sums the 8 rows in
float32. The score is the speedup over this baseline. Its `[T, 8, 6144]` slot buffer has 32-bit offsets, which
overflow from 43691 tokens.

`pytorch_baseline/kernel.py` ports `grouped_mm_experts_forward`, the experts implementation Transformers selects by
default (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579), keeping its rounding points: bfloat16 products, SiLU and the product each rounded,
then the float32 routing weights and sum, rounded once. None of the pinned implementations captures as a CUDA graph
here (the eager loop synchronizes with the host, `torch._grouped_mm` copies its offsets to the host on ROCm,
`batched_mm` gathers 94 MB of weights per pair), so the port runs each grouped product as one `torch.bmm` over
expert-sorted blocks of rows, the block count fixed by the shapes.

Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 4.99 | 2.89 | 4.03 | 5.29 | 8.41 | 14.88 | 28.63 |
| PyTorch baseline (ms) | 9.11 | 10.34 | 13.31 | 16.86 | 23.78 | 34.29 | 57.35 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts
act on each token alone. 53 cases, all checked; 7 timed (the table; 4 x 8192 the largest), the axis maximum 40960
checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 within each of the baseline's tile bands (128-255, 256-1023 and
  1024-40960 tokens) and in each power-of-two bucket from 1024 up; an odd count in each bucket; odd multiples of 16
  to 512 above 4096; 143, 159, 191, 255; 1025, 5121, 8193; 2079 and 36895 (31 past a multiple of 2048); in each
  factor of 4 of the timed sizes a count more than half a 128- and a 256-token tile past a multiple of 256; 40937,
  just below the maximum;
- each of the baseline's tile sizes, and up to four experts per case whose row counts are 1, 3, 31 and -1 modulo a
  64-, 128- or 256-row tile (see Inputs);
- stress cases, small and large: `_collapsed` (2724, 40960), `_peaked` (1538, 38918), `_sparse` (3002, 24579) and
  `_hardtail` (20490, 40937).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 26 (11% of the power).
  One token in 1024 (at least one) holds +-78.4 (`sqrt(6144)`) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 10 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), whose |gate| passes 88.7, where `exp` overflows float32, on 950 to 311153 routed elements
  per scored draw; 20 units with gate rows 5 times larger (`w2` columns halved), over SiLU's near tails; one unit
  whose gate and up rows hold +-4 in the massive channel (`w2` column 256 times smaller). Where a massive token meets
  such a gate of its own sign, `silu(gate) * up` passes float16's 65504 (2 to 186 elements per scored draw, the
  largest 9.86e4 to 1.010e5); the first massive token's first expert always has one.
- `topk_ids`, `topk_weights`: `Qwen3MoeTopKRouter` in float64 on the hidden states (softmax over 160 logits, top 8,
  renormalized), router rows normal with standard deviation `2 / sqrt(6144)` orthogonal to the common component,
  scaled by `exp(0.2 z)` per expert. Outside the stress cases the busiest expert gets 2.24 to 4.13 times the mean
  load, the mean first and eighth weights are 0.39 to 0.48 and 0.034 to 0.043, 1.80% to 5.95% of the weights are
  below 0.01 and up to 8 experts get no row.
- Tail experts: up to four experts (the four with the most pairs of weight 0.25 or more, `_collapsed`'s 4 hot
  experts excepted) keep only such pairs, and their lowest-weight pairs move to the token's next most probable expert
  (weights renormalized) until their counts are 1, 3, 31 and -1 modulo 256 (at least 257, 259, 287 and 511 rows), or
  128 or 64 where fewer pairs exist (at least 129, 131, 159 and 255, or 65, 67, 95 and 127 rows), else left as drawn.
  On the scored draws all four exist from 5121 tokens up (1023 to 3073 rows from 32768 tokens up outside
  `_collapsed`), up to four from 830 and none below.
- `_collapsed`: 4 experts' router rows point along the common component (logits about 7), so they are in nearly
  every token's top 8. `_peaked`: logits of standard deviation 4; 30.0% to 35.9% of the weights below 0.01, the
  smallest 8.9e-12. `_sparse`: 16 experts (the first 4, the last 4 and a run of 8) never chosen. `_hardtail`: the
  tail experts' `w2` 8 times larger, so each of their rows carries several times a token's output power (output RMS
  2.82 to 4.09, against 1.00 to 1.19 in the cases without a suffix).

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 0.007` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and that error's RMS over the row, plus one output
rounding, except at most 0.7% of the elements (5505 at 128 tokens), which must stay within 16 times that; the mean
error must be unbiased relative to the baseline's. The baseline rounds each slot's weighted row once and sums a
token's 8 rows in float32. Correct implementations round elsewhere: at the module's points (SiLU and the product
apart, the down product before the routing weight), once after a fused activation, once after float32 products, only
at the output, or each weighted row and then at every step of a bfloat16 sum of the 8 rows in slot order, its reverse
or expert order (Transformers' eager loop), seven roundings the baseline does not make. Rule: each stays within the
bound with its errors doubled. Over both scored draws of every case and 1408 fresh draws (128 to 40960 tokens),
doubled errors put at most 1.8e-4 of a draw's elements over the bound for those summing in float32 and 5.8e-3 for
those adding in bfloat16 (largest weight first), which sets the fraction; none exceeds 4.3 times the bound, and every
mean error stays below 0.84 of the bias test's threshold. On the scored draws the baseline reads 46.43 to 48.02 dB
SQNR against the reference rounded to bfloat16.
