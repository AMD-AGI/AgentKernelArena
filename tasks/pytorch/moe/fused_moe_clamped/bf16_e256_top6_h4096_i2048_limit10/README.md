# DeepSeek-V4-Flash routed experts, forward (bf16, 256 experts, top-6, hidden 4096, intermediate 2048, SwiGLU clamped at 10)

## Census origin

- Subset `model`, model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at revision
  `60d8d70770c6776ff598c94bb586a859a38244f1`: hidden 4096, `moe_intermediate_size` 2048, 256 routed experts, top-6,
  SiLU, `swiglu_limit` 10.0, `routed_scaling_factor` 1.5), phase `train`, direction `forward`.
- Block: the routed experts `DeepseekV4Experts` (`src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines
  1036-1074, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `DeepseekV4SparseMoeBlock`. In
  the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the routed experts hold 23.0% of the model's training
  floor, 67.9% of it in their backward. The router's top-6 choice can flip under rounding, so it is its own task; this
  one takes its decisions as inputs.

## Interface

```text
[g | u] = hidden_states[t] @ w13[e].T          e = topk_ids[t, k]; g the first 2048 outputs, u the last 2048
a       = silu(min(g, 10)) * clamp(u, -10, 10)
out[t]  = sum over k of topk_weights[t, k] * (a @ w2[e].T)
```

- Inputs (T = `num_tokens`, 128 to 65536): `hidden_states [T, 4096]`, `w13 [256, 4096, 4096]` (`gate_up_proj`) and
  `w2 [256, 4096, 2048]` (`down_proj`), bfloat16; `topk_weights [T, 6]` float32 (a token's 6 weights, largest first,
  already include `routed_scaling_factor` and sum to 1.5) and `topk_ids [T, 6]` int32 (distinct within a token).
- Output: `out [T, 4096]` bfloat16. No mutable state. The limit 10 (`swiglu_limit`) is a constant of the operator: the
  gate is clamped from above only, the up projection from both sides. The bfloat16 model's router hands the experts
  bfloat16 weights; the operator takes them in float32, as the `fused_moe` operators do.

## Reference

`reference.py` is `DeepseekV4Experts.forward` (lines 1050-1065 of the class) with its `_apply_gate` (lines 1067-1074) in
float64: per expert, its rows' gate/up product, the clamps, SiLU and product, the down product and the routing weight,
added into a float64 output; nothing is rounded. Check: the pinned `DeepseekV4Experts` (eager, run in float64 on MI355X)
equal it bitwise on both draws of the 129-, 301- (collapsed), 4093- and 65408-token (sparse) cases.

## Baseline

`baseline/kernel.py` ports `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with
`_grouped_linear` at 386-421), the experts implementation Transformers selects by default, with `DeepseekV4Experts`'
layout and its `_apply_gate`. It keeps upstream's rounding points: both products in bfloat16 with bfloat16 outputs, the
clamps, SiLU and the product as bfloat16 elementwise operations, the float32 routing weights and the sum of each token's
6 rows in float32, rounded once. No production kernel in this repository computes these experts' clamped SwiGLU with
bfloat16 weights, so **the score is the speedup over this port**.

`torch._grouped_mm` copies its offsets to the host on ROCm and cannot be captured in a CUDA graph, so each grouped
product is one `torch.bmm` over blocks of the expert-sorted rows: each expert's rows are padded to whole blocks of B
rows (the power of two nearest sqrt(2 x pairs): 32 rows at 128 tokens, 256 at 4093, 1024 at 65536), each block
multiplied by its expert's gathered weights, and the number of blocks is the most any routing needs. It copies one
expert's weights per block, so its time is not the module's. Times (amortized cold-cache CUDA graphs, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 8.44 | 9.13 | 11.85 | 13.11 | 16.50 | 22.71 | 32.84 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts act
on each token alone: from 1 x 128 to 8 x 8192. Seven timed cases (the table; 4 x 8192 the largest timed) and 54
correctness-only ones, the axis maximum 65536 with a collapsed router first. Across the 61 cases:

- every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up (the last ending at 65536);
  143, 159, 191, 255; 129 and 65535; 4097 to 4099 and 61441 to 61443 (one to three past a multiple of every power of two
  to 4096); odd multiples of every power of two from 16 to 32768, those of 64 to 2048 both short (192, 384, 768, 1536,
  3072, 6144) and above 63000 (65472, 65408, 65280, 65024, 64512, 63488); 2079 and 49183 (31 past a multiple of 2048);
  in each factor of 4 of the timed sizes a count more than half a 128- and a 256-token tile past a multiple of 256;
- the stress cases of Inputs, small and large: `_collapsed` (301, 65536), `_peaked` (2730, 65280), `_sparse` (1035,
  65408) and `_hardtail` (10254, 65535).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` 0.02; counts per scored draw.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 16 along a unit vector `m`;
  one token in 1024 (at least one) holds +-64 in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 32 near units (gate and up rows x6), 8 large-gate
  units (gate rows x32) and 8 large-up units (up rows x32), their `w2` columns /8; 4 off units (gate row `-2.5 m` plus
  its random row, a gate far below -10 on every token; up rows x32, `w2` columns x256); a super unit whose gate and up
  rows hold +-4 in the massive channel (`w2` column /8). Of the routed pre-activations (float64 from the bfloat16
  inputs) 0.31% to 0.33% of the gates pass 10, 0.38% to 0.42% of the up values pass 10 and 0.38% to 0.43% fall below
  -10, 6.4e-5 to 9.1e-5 of the gates fall below -88.7, at least 5078 gates lie in each of [-7, -4] and [4, 7], and the
  largest magnitude is 256.8 to 278.0. The off units' gates lie between -55.9 and -24.5 on both draws of ten cases (128
  to 65536 tokens, every stress kind). The output's RMS is 0.70 to 1.51.
- Routing: `DeepseekV4TopKRouter` in float64 on the hidden states: `sqrt(softplus)` scores of logits of mean about -10
  and standard deviation about 4 (router rows orthogonal to `m`, scaled by `exp(0.1 z)` per expert, plus `-(10/16) m`),
  a correction bias of standard deviation 0.01 for the choice, the chosen scores renormalized and multiplied by 1.5.
  Outside the stress cases the busiest expert gets 2.15 to 5.38 times the mean load, up to 36 experts get no row, the
  mean first and sixth weights are 0.438 to 0.469 and 0.138 to 0.145, and every weight lies between 0.022 and 1.26.
- Tail experts: up to four experts (the four with the most pairs of weight 0.25 or more, `_collapsed`'s 4 hot experts
  excepted) keep only such pairs, the rest moved to the token's best other expert, until their counts are 1, 3, 31
  and -1 modulo 256 (or 128 or 64 where fewer pairs exist; skipped where too few): none below 1536 tokens or in
  `_collapsed`; elsewhere all four from 6144 up, at 256-row residues from 24789 up.
- `_collapsed`: 4 experts with router row `(10/16) m`, in nearly every token's top 6. `_peaked`: logits of mean about
  -18 and standard deviation about 7 (0.31% to 1.17% of the weights below 0.01). `_sparse`: 16 experts (0-3, 252-255 and
  a run of 8) never chosen. `_hardtail`: the tail experts' `w2` 8 times larger.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 1e-5` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and its RMS over the token's row, plus one output
rounding, except at most 1e-5 of the elements (5 at 128 tokens, 2684 at 65536, less than a row), which must stay within
16 times that; an unbiased mean error. On every scored draw any token row of the baseline's output, zeroed, exceeds 16
times the bound, and any row scaled by 0.8 puts more than 1e-5 of the output over the bound or exceeds 16 times it.

Rule: implementations that round at fewer or other points than the baseline stay within the bound with their errors
doubled. On both scored draws of every case and 384 fresh draws (128 to 65536 tokens), with a fused activation (float32
from the bfloat16 gate/up product, rounded once), float32 down products and float32 throughout, at most a fifth of a
draw's admitted elements need more than `k / 2`, none more than `k`, and every mean error stays below 0.84 of the bias
test's threshold. Summing a token's 6 rows in bfloat16 (the eager module's expert order, slot order or its reverse) adds
five roundings: such sums pass every draw (at most 0.4 of the admitted elements over the bound, peaks up to 1.61 times
it) without that margin. The baseline reads 47.09 to 47.18 dB SQNR against the reference rounded to bfloat16. The output
is continuous at the clamp limits, so no margin is drawn around them: rounding a pre-activation across a limit moves the
output by no more than the rounding itself.
