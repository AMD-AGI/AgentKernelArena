# Routed experts of GLM-4.7, forward (bf16, 160 experts, top-8, hidden 5120, intermediate 1536)

## Census origin

- Subset `model`, model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`,
  `config.json`: `hidden_size` 5120, `moe_intermediate_size` 1536, `n_routed_experts` 160, `num_experts_per_tok` 8,
  `norm_topk_prob` true, `routed_scaling_factor` 2.5, `hidden_act` silu), phase `train`, direction `forward`.
- Block: the routed experts `Glm4MoeExperts` of `Glm4MoeMoE` (89 of the 92 decoder layers; the first 3 are dense). In
  the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `Glm4MoeExperts` holds 55.4% of the model's
  training floor (69.4% of that in its backward), the whole `Glm4MoeMoE` block 60.7% and its router 2.0%.
- The router's top-8 choice can flip under rounding, so it is its own task; this one takes its decisions as inputs.

## Interface

- Inputs (T = `num_tokens`, 128 to 49152): `hidden_states [T, 5120]`, `w13 [160, 3072, 5120]` (Transformers'
  `gate_up_proj`, gate rows first) and `w2 [160, 5120, 1536]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32
  and `topk_ids [T, 8]` int32 (a token's 8 ids are distinct; its weights sum to 2.5, largest first). The router
  computes its weights in float32 and hands them to the experts as they are.
- Output: `out [T, 5120]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

## Reference

`reference.py` is `Glm4MoeExperts.forward` (`src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines 344-368 of
`Glm4MoeExperts` at 331-368, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64,
expert by expert; nothing is rounded. Check: Transformers' own `Glm4MoeExperts` (eager, float64 on MI355X) returned
exactly its output on both draws of six cases from 128 to 49152 tokens, the stress cases among them.

## Baseline

`baseline/` is AITER's Triton MoE (ROCm/aiter at `652f2d4b`, MIT; provenance in `task.yaml`): a token sort that pads
each expert's rows to the GEMM tile, the gate/up grouped GEMM with SiLU-and-mul in its epilogue, the down grouped GEMM
times each slot's routing weight, and the sum of a token's 8 slot rows. AITER's gfx950 table picks the tile by token
count: 64 rows below 256 tokens, 128 below 1024, 256 from 1024. It rounds the gate/up products to bfloat16, computes
SiLU-and-mul in float32 and rounds it once, rounds each slot's weighted down product once and sums the 8 rows in
float32. The score is the speedup over this baseline. Its `[T, 8, 5120]` slot buffer has 32-bit offsets, which
overflow from 52429 tokens; the axis stops below that.

`pytorch_baseline/kernel.py` ports `grouped_mm_experts_forward`, the experts implementation Transformers selects by
default (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579), keeping its rounding points: bfloat16 products, SiLU and the product each rounded,
then the float32 routing weights and sum, rounded once. None of the pinned implementations captures as a CUDA graph
here (the eager loop synchronizes with the host, `torch._grouped_mm` copies its offsets to the host on ROCm,
`batched_mm` gathers 47 MB of weights per pair), so the port runs each grouped product as one `torch.bmm` over
expert-sorted blocks of rows, the block count fixed by the shapes.

Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 2.59 | 1.47 | 2.12 | 2.80 | 4.57 | 7.97 | 15.85 |
| PyTorch baseline (ms) | 4.64 | 5.43 | 7.01 | 8.75 | 12.81 | 19.27 | 33.17 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts act
on each token alone. 48 cases, all checked; 7 timed (the table; 4 x 8192 the largest), the axis maximum 49152
(6 x 8192) checked with a collapsed router. Across the cases:

- every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 128 (128-255, ..., 32768-49152), so
  in each of the baseline's tile bands; an odd count in each bucket; odd multiples of 16 to 512 above 4096 (4112,
  8224, 16448, 32896, 33024, 4608); 143 and 255; one, two and three tokens past a multiple of 4096 (and so of 512,
  1024 and 2048), both short (4097, 8194, 12291; 2051 past 2048) and above half the maximum (45057, 40962, 36867);
  129; in each factor of 4 of the timed sizes a count more than half a 128- and a 256-token tile past a multiple of
  256; 49144, just below the maximum;
- each of the baseline's tile sizes, and up to four experts per case whose row counts end 1, 3, 31 and 255 rows past a
  multiple of a 64-, 128- or 256-row tile (see Inputs);
- stress cases, small and large: `_collapsed` (409, 49152), `_peaked` (1541, 32896) and `_sparse` (4608, 33024).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 24 (10% of the power). One
  token in 1024 (at least one) holds +-71.6 (`sqrt(5120)`) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), whose |gate| passes 88.7, where `exp` overflows float32, on 530 to 219096 routed elements
  per scored draw; 16 units with gate rows 5 times larger (`w2` columns halved), over SiLU's near tails; one unit
  whose gate and up rows hold +-4 in the massive channel (`w2` column 256 times smaller). Where a massive token meets
  such a gate of its own sign, `silu(gate) * up` passes float16's 65504 (2 to 210 elements per scored draw, the
  largest 8.12e4 to 8.41e4); the first massive token's first expert always has one.
- `topk_ids`, `topk_weights`: `Glm4MoeTopkRouter` in float64 on the hidden states (sigmoid scores of 160 logits, a
  correction bias of standard deviation 0.01 added for the choice only, top 8, the chosen scores renormalized and
  times 2.5), router rows normal with standard deviation `2 / sqrt(5120)` orthogonal to the common component, scaled
  by `exp(0.2 z)` per expert, logits of mean about -4. Outside the stress cases the mean first and eighth weights are
  0.465 to 0.498 and 0.198 to 0.210 (none below 0.069), the busiest expert gets 2.25 to 5.00 times the mean load and
  up to 7 experts get no row.
- Tail experts: in every case the four experts with the most pairs of weight 0.4 or more keep only such pairs, and
  their lowest-weight pairs move to the token's next expert by biased score (weights renormalized) until their counts
  are 1, 3, 31 and 255 past a multiple of 256 (at least 257, 259, 287 and 511 rows), or of 128 or 64 where fewer pairs
  exist (at least one whole tile and the residue), else left as drawn. On the scored draws all four exist from 4093
  tokens up outside `_collapsed` (whose hot experts leave none enough such pairs), up to three from 830 tokens and
  none below.
- `_collapsed`: 4 experts' router rows point along the common component (logits about 7), so they are in nearly every
  token's top 8. `_peaked`: logits of mean about -10 and standard deviation about 5; 0.12% to 0.22% of the weights
  below 0.01, the smallest 1.99e-13. `_sparse`: 16 experts (the first 4, the last 4 and a run of 8) never chosen
  (correction bias -1).

## Comparison

`out` uses `tolerance` with `atol: 0.4` and `rtol: 0.03125` (2^-5) and no violation: every element within 0.4 +
(2^-5 + 2^-8)|y| of the reference `y` (on the scored draws RMS 1.12 to 1.26, values up to 28.97). The default
`baseline_relative` does not fit: the baseline sums a token's 8 weighted rows in float32, and correct implementations
that round each row and add a token's rows in bfloat16 (Transformers' eager loop does, in expert order) need, with
their errors doubled, up to 43 times the baseline's error at an element (or its row's RMS, whichever is larger), where
the default allows 2. A whole-output SQNR averages one token row's error over all rows; a per-element bound holds
every row to the same limit at every token count. Rule: every correct implementation measured stays within the bound
with its errors doubled. The implementations measured round at the module's points, at the baseline's or nowhere, take
the gate/up products and the down product in bfloat16 or float32, and sum a token's rows in float32 or in bfloat16 in
slot order, its reverse or expert order; over the 96 scored and 1250 fresh draws (128 to 49152 tokens), twice the
error of every one stays within 0.346 + (2^-5 + 2^-8)|y|. On the scored draws the baseline's error stays within 0.26
of the bound.
