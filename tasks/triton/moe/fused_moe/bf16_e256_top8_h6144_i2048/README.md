# Routed experts of GLM-5.2, forward (bf16, 256 experts, top-8, hidden 6144, intermediate 2048)

## Census origin

- Subset `model`, model `glm_5_2` (`zai-org/GLM-5.2` at revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`,
  `config.json`: `hidden_size` 6144, `moe_intermediate_size` 2048, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `hidden_act` silu, `n_group` 1, `topk_group` 1, `norm_topk_prob` true, `routed_scaling_factor` 2.5), phase `train`,
  direction `forward`.
- Block: the routed experts `GlmMoeDsaExperts` of `GlmMoeDsaMoE` (75 of the 78 decoder layers). In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) they hold 59.5% of the model's training floor (68.4% of that in
  their backward), the whole MoE block 64.1%. The router (whose top-8 choice can flip under rounding) and the shared
  expert are tasks of their own.

## Interface

- Inputs (T = `num_tokens`, 128 to 40960): `hidden_states [T, 6144]`, `w13 [256, 4096, 6144]` (Transformers'
  `gate_up_proj`, gate rows first) and `w2 [256, 6144, 2048]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32
  (largest first; they include `routed_scaling_factor` and sum to 2.5; the router computes them in float32) and
  `topk_ids [T, 8]` int32 (a token's 8 ids are distinct).
- Output: `out [T, 6144]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

## Reference

`reference.py` is `GlmMoeDsaExperts.forward` (`src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py` lines
525-549 of `GlmMoeDsaExperts` at 512-549, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in
float64, expert by expert; nothing is rounded. Check: Transformers' own `GlmMoeDsaExperts` (eager, float64 on MI355X)
returned exactly its output on both draws of the 146-, 4093-, 4097- (collapsed), 24579- (dead experts) and 40960-token
(collapsed) cases.

## Baseline

`baseline/` is AITER's Triton MoE (ROCm/aiter at `652f2d4b`, MIT; provenance in `task.yaml`): a token sort that pads
each expert's rows to the GEMM tile, the gate/up grouped GEMM with SiLU-and-mul in its epilogue, the down grouped GEMM
times each slot's routing weight, and the sum of a token's 8 slot rows. AITER's gfx950 table picks the tile by token
count: 64 rows below 256 tokens, 128 below 1024, 256 from 1024. It rounds the gate/up products to bfloat16, computes
SiLU-and-mul in float32 and rounds it once, rounds each slot's weighted down product once and sums the 8 rows in
float32. It computes this model's experts as written (SiLU gate, gate and up rows in one weight, the routing weight on
each expert's output row). The score is the speedup over this baseline. Its `[T, 8, 6144]` slot buffer has 32-bit
offsets, which overflow from 43691 tokens.

`pytorch_baseline/kernel.py` ports `grouped_mm_experts_forward`, the experts implementation Transformers selects by
default (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579), with its rounding points: bfloat16 products, SiLU and the product each rounded, the
float32 routing weights and sum, rounded once. No pinned implementation captures as a CUDA graph here (the eager loop
synchronizes with the host, `torch._grouped_mm` copies its offsets to the host on ROCm, `batched_mm` gathers 75.5 MB
of weights per pair), so the port runs each grouped product as one `torch.bmm` over expert-sorted blocks of rows.

Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 6.33 | 3.55 | 4.87 | 5.48 | 7.84 | 13.27 | 24.69 |
| PyTorch baseline (ms) | 11.77 | 13.21 | 14.85 | 18.37 | 24.05 | 33.79 | 51.29 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts
act on each token alone. 49 cases, all checked; 7 timed (the table); the axis maximum, 5 x 8192, has a collapsed
router. Across the cases:

- every residue of the token count modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up
  ([128, 256), ..., [32768, 40960]), and so in each of the baseline's tile bands; an odd count in each bucket;
- 1, 2 and 3 tokens past a multiple of 4096, and so of every chunk of 512 to 4096 tokens: 4097, 4098, 4099 and,
  from half the axis maximum, 20481, 28674, 24579; 2079 and 34847 (31 past a multiple of 2048); 40933; 143, 191, 255;
  odd multiples of 16 to 512 above 4096; in each factor of 4 of the timed sizes a count more than half a 128- and a
  256-token tile past a multiple of 256;
- tail experts (see Inputs); experts without rows in the small and `_sparse` cases; stress cases, small and large:
  `_collapsed` (4097, 40960), `_peaked` (4098, 38922), `_sparse` (4099, 24579).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic, the weights at the config's `initializer_range`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 24 every token shares. One
  token in 1024 (at least one) holds +-sqrt(6144) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), whose |gate| passes 88.7, where `exp` overflows float32, on 746 to 240176 routed
  elements per scored draw (largest 313.7 to 320.0); 16 units with gate rows 5 times larger (`w2` columns halved),
  over SiLU's near tails; one unit whose gate and up rows hold +-4 in the massive channel (`w2` column 256 times
  smaller). Where a massive token meets such a gate of its own sign, `silu(gate) * up` passes float16's 65504 (1 to
  177 elements per scored draw, the largest 9.72e4 to 1.015e5); the first massive token's first expert always has one.
- `topk_ids`, `topk_weights`: `GlmMoeDsaTopkRouter` in float64 on the hidden states: sigmoid scores, the top 8 of
  score plus a correction bias (standard deviation 0.01), the 8 scores renormalized and times 2.5. Router rows have
  standard deviation `2 / sqrt(6144)` across the common component, a component along it that puts the logits' mean
  near -4, and per-expert scales `exp(0.1 z)`. Outside the stress cases the busiest expert gets 1.96 to 4.10 times
  the mean load, the mean first and eighth weights are 0.423 to 0.442 and 0.226 to 0.238, and up to 17 experts get no
  row.
- Tail experts: up to four experts (the four with the most pairs of weight 0.25 or more, `_collapsed`'s 4 hot experts
  excepted) keep only such pairs, and their lowest-weight pairs move to the token's expert with the next largest biased
  score (weights renormalized) until their counts are 1, 3, 31 and -1 modulo 256 (or 128 or 64 where fewer pairs exist).
  On the scored draws up to four exist from 727 tokens, four in every draw from 4098 tokens (1023 to 3073 rows from
  20481 tokens).
- `_collapsed`: 4 experts' router rows point along the common component (logits about 5), so they are in every token's
  top 8 (32 times the mean load). `_peaked`: logits of mean about -11.5 and standard deviation about 5; the smallest
  weight reaches 7.6e-15. `_sparse`: 16 experts (the first 4, the last 4 and a run of 8) take a correction bias of -1
  and are never chosen.

## Comparison

`out` uses `tolerance` with `atol: 0.4` and `rtol: 0.03125` (2^-5) and no violation instead of the default
`baseline_relative` with `k: 2`: every element within 0.4 + (2^-5 + 2^-8)|y| of the reference `y` (on the scored
draws RMS 1.51 to 1.86, values up to 36.3). The default does not fit: the baseline sums a token's 8 weighted rows in
float32, and on every scored draw Transformers' own rounding (the PyTorch baseline's) puts 0.53% to 0.59% of the
elements over the default bound; its eager loop, which adds the rows in bfloat16 in expert order, fails 94 of the 98
draws even at `k = 8`. A whole-output SQNR averages one token row's error over all rows; a per-element bound holds every
row to the same limit at every token count, so a token row left at zero or scaled by 0.8 fails it on every scored draw.
Rule: every correct implementation measured stays within the bound with its errors doubled. They round the gate/up
product, the activation, the down product and each weighted row at the module's points, the baseline's or nowhere,
and sum a token's 8 rows in float32 or in bfloat16 in slot order, its reverse or expert order; over the 98 scored and
458 fresh draws (128 to 40960 tokens), twice the error of every one stays within 0.369 + (2^-5 + 2^-8)|y| (the
largest: the eager loop's rounding on a fresh 146-token draw). On the scored draws the baseline's largest error is
0.314 of the bound and the PyTorch baseline's 0.335.
