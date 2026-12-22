# LongCat-Flash routed and zero-computation experts, forward, one rank of 2-way expert parallelism (bf16, top-12)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `longcat_flash` (`meituan-longcat/LongCat-Flash-Chat` at
  `f0b8e8d7380330f450ca1fde4ec56823a514584c`: hidden 6144, 512 routed experts of width 2048, 256 identity
  zero-computation experts, top-12, `routed_scaling_factor` 6).
- Block: the experts `LongcatFlashExperts` (`src/transformers/models/longcat_flash/modeling_longcat_flash.py` lines
  158-204, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `LongcatFlashMoE` (lines
  208-226). In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `LongcatFlashMoE` holds 83.7% of the
  model's training floor, 75% of that in its backward. The router is its own task. All 512 experts' weights are
  38.7 GB, so the task is one rank of 2-way expert parallelism.

## Interface

```text
e = topk_ids[t, k]
y = (silu(gate) * up) @ w2[e].T,  [gate | up] = hidden_states[t] @ w13[e].T     e < 256: the rank's routed experts
y = hidden_states[t]                                                            256 <= e < 512: zero-computation
y = 0                                                                           e = 512: routed to the other rank
out[t] = sum over k of topk_weights[t, k] * y
```

- Inputs (T = `num_tokens`, 128 to 32768, the expert-parallel group's tokens): `hidden_states [T, 6144]`,
  `w13 [256, 4096, 6144]` (`gate_up_proj`, the 2048 gate rows first) and `w2 [256, 6144, 2048]` (`down_proj`),
  bfloat16; `topk_weights [T, 12]` float32, the router's scores times 6 (no renormalization); `topk_ids [T, 12]` int32,
  the rank's local routing: a token's ids are distinct except the off-rank id 512 (`num_experts + num_zero_experts`,
  the declared `empty_id`), which adds nothing.
- Output: `out [T, 6144]` bfloat16; no mutable state. The rank computes every token's zero-computation slots;
  combining the ranks' outputs is outside the operator.

## Reference

`reference.py` is `LongcatFlashExperts.forward` (lines 180-204 of the class at 158-204) in float64, expert by expert:
a routed expert's gate/up product, SiLU and product, down product and routing weight, a zero-computation expert's
weighted row, added into a float64 output; off-rank slots belong to no expert; nothing is rounded. Check: the pinned
module (eager, float64 on MI355X, off-rank slots at weight 0) equals it bitwise on both draws of the 129-, 297-
(collapsed), 1043- (sparse), 2053- (on-rank), 4093- and 32768-token (collapsed) cases.

## Baseline

`baseline/kernel.py` ports `LongcatFlashExperts.forward`, the eager per-expert loop that is the pinned file's only
implementation of these experts, with its rounding points: both products in bfloat16 with bfloat16 outputs, SiLU and
the product with `up` rounded to bfloat16, each slot's row times its float32 weight rounded to bfloat16, and a token's
12 rows added in bfloat16 in increasing id (upstream's `index_add_` per expert).

The baseline is PyTorch because no production kernel in this repository computes these experts: the `fused_moe`
kernel computes routed experts only, every slot indexing an expert's weights, and `zero_expert_identity_combine` only
the zero-computation slots' weighted sum. A baseline built from the two would rewrite the routing for each and add
their two bfloat16 outputs, a composition no repository task runs. **The score is the speedup over this port.**

The loop synchronizes with the host, so the port runs each product as one `torch.bmm` over blocks of expert-sorted
rows, padded for the most any routing needs (every slot of every token on one of the rank's routed experts) whatever the
routing: 5.1 to 36 rows per routed pair in timed default-router cases, 2.2 to 5.6 in `_onrank` ones. Times (the
evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 6151 `_onrank` | 2 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 11.97 | 13.29 | 17.02 | 17.30 | 23.65 | 32.99 | 42.47 | 48.22 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192) flattened, from
1 x 128 to 4 x 8192. 59 cases, all checked, 8 timed (the table); the axis maximum, collapsed, comes first. Across them:

- every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up (the last ending at 32768)
  and an odd count in each; 143 and 255 (one short of multiples of 16 and of every power of two to 256), 1023; 4097
  to 4099 and 28673 to 28675 (one to three past a multiple of every power of two to 4096); 32767; odd multiples of 16
  to 4096 (160 and 4112 to 12288) and of 64 to 2048 at 30720 to 32704; 2079 and 18463 (31 past a multiple of 2048); 29127
  and 29128, where a `[12 x tokens, 6144]` buffer of every slot's row passes 2^31 elements, and `_dense` 28675 and
  30720, below and above where a compact `[routed pairs, 6144]` buffer does;
- the routers of Inputs, small and large: `_collapsed` (297, 32768), `_onrank` (2053, 12302, 32767), `_sparse`
  (1043, 32704) and `_dense` (28675, 30720).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` 0.02. Ranges are over both draws of
every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 22. One token in 1024 (at
  least one, always the fourth from the end) holds +-78.4 (`sqrt(6144)`) in one massive channel.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 10 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), whose routed |gate| passes 88.7 (484 to 327050 values per draw); 20 units with gate rows 5
  times larger (`w2` columns halved), over SiLU's near tails; one unit whose gate and up rows hold +-4 in the massive
  channel (`w2` column 256 times smaller): where a massive token meets such a gate of its sign, `silu(gate) * up`
  passes float16's 65504 (4 to 193 values per draw, up to 1.011e5; the first massive token always has one).
- Routing: `LongcatFlashTopkRouter` in float64 over all 768 experts, logits of standard deviation about 2 within a
  token (the zero-computation experts' moved together, so a token takes none to 12 of them), correction bias of
  standard deviation 0.001; the rank holds routed experts 0 to 255. Default router: per token on average 3.62 to 4.65
  slots on the rank's routed experts, 4.05 to 5.07 on zero-computation experts, 3.02 to 4.03 off-rank; weights 3.22e-9
  to 5.964; the busiest routed expert 1.98 to 5.48 times the mean load; 5 to 46 experts without rows at 128 to 315
  tokens.
- In every case the last 32 tokens cycle through every routed slot on the rank, the router as drawn, 12
  zero-computation slots and 12 routed slots on the rank; earlier tokens 21 and 45 modulo 64 take 12 zero-computation
  slots and none. Up to four tail experts keep only pairs of weight 0.1 or more and the last 32 tokens' (the rest moved
  to each token's next-best expert), their row counts 1, 3, 31 and 255 modulo 256 (or 128 or 64 with fewer pairs).
- `_collapsed`: 4 of the rank's experts read a shared component of norm 20, each in nearly every token's top 12
  (28.4 to 29.9 times the mean load). `_onrank`: the other rank's routed experts left out (but for tokens 45 modulo
  64), the rank's routed logits raised by ln 2 (7.74 to 7.98 routed slots per token). `_dense`: 12 routed slots on the
  rank for every token but 16 of the last 32. `_sparse`: 16 of the rank's experts never chosen.

## Comparison

`out` uses `baseline_relative` with `k: 4` and `max_violation_fraction: 0.01` (default `k: 2`, no violations): each
element within 4 times the larger of the baseline's error there and its row's error RMS, plus one output rounding
(2^-8 of the reference element), except at most 1% of the elements, which must stay within 16 times that; and a mean
error unbiased relative to the baseline's (or within 4 times the baseline's mean error plus 5 times the error RMS over
sqrt(n)). A row's error RMS pools the elements that the reference or the baseline makes nonzero; a row both make
exactly zero (a token whose 12 slots are all off-rank) takes the RMS pooled over the whole output. A token's routed
and zero-computation slots enter its row alike: any nonzero token row of the baseline's output set to zero exceeds 16
times the bound.

The rule: implementations that round at the baseline's points, at fewer or at other points, stay within the bound
with their errors doubled (at most half of the admitted elements need more than `k`, none of the others more than
`k / 2`). The bfloat16 sum of a token's 12 slot rows sets `k` and the fraction: summed in other orders (slot order,
decreasing id, largest weight first) up to 9.2e-3 of a draw's elements need more than `k / 2` and 6.2e-4 more than
`k`; float32 sums of the module's rows, a fused activation with float32 down products, routed and zero-computation
partial sums rounded apart and added, and float32 throughout need at most 2.8e-4 and 1.3e-5. Every such
implementation's largest error stays within 4.3 times the bound and its mean error below 0.80 of the bias threshold.
Measured on both scored draws of every case and 200 other draws (128 to 32768 tokens); the baseline reads 43.98 to
47.04 dB SQNR against the reference rounded to bfloat16 on the scored draws.
