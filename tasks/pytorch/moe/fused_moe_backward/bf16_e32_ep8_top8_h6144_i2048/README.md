# Routed experts of GLM-5.2, backward, one rank of 8-way expert parallelism (bf16, 32 of 256 experts, top-8)

## Census origin

- Subset `model`, model `glm_5_2` (`zai-org/GLM-5.2` at revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`: hidden
  6144, `moe_intermediate_size` 2048, 256 routed experts, top-8, SiLU, sigmoid router with `norm_topk_prob` and
  `routed_scaling_factor` 2.5), phase `train`, direction `backward`.
- Block: the routed experts `GlmMoeDsaExperts` of `GlmMoeDsaMoE` (75 of the 78 decoder layers). In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) they hold 59.5% of the model's training floor, 68.4% of that in
  their backward. The router is its own task. With all 256 experts `grad_w13` would have 6.4e9 elements, too many for
  the evaluator: the task is one rank of 8-way expert parallelism (32 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 6144]`,
  `w13 [32, 4096, 6144]` (`gate_up_proj`, gate rows first), `w2 [32, 6144, 2048]` (`down_proj`), `grad_out [T, 6144]`,
  bfloat16; `topk_weights [T, 8]` float32 (largest first; they include `routed_scaling_factor` and sum to 2.5; the
  router computes them in float32); `topk_ids [T, 8]` int32: 0 to 31 for the rank's experts (distinct within a token)
  and 32 (`num_experts`, the declared `empty_id`) for a slot routed to another rank, which is no pair of this rank.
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
  experts without rows zero weight gradients. Nothing the forward saved is given. With the default router a case of
  T tokens is one rank of a group whose 8 ranks hold T / 8 tokens each; `_onrank` cases put all 8 T pairs on it.

## Reference

`reference.py` takes `torch.autograd.grad` through `GlmMoeDsaExperts.forward`
(`src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py` lines 525-549 of `GlmMoeDsaExperts` at 512-549,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, expert by expert; off-rank slots
belong to no expert. Check: Transformers' own `GlmMoeDsaExperts` with 32 experts (eager, float64 on MI355X) agreed with
it to 2.5e-15 of each gradient's largest element or better (`grad_topk_weights` exactly) on both draws of the 133-,
265- (collapsed), 2054- (every slot on the rank) and 16416-token (tail experts) cases.

## Baseline

`baseline/kernel.py` is the backward autograd takes through `grouped_mm_experts_forward`, Transformers' default
experts implementation (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579). It recomputes the gate/up product, SiLU-and-mul and the down product (which
`grad_topk_weights` reads) and keeps autograd's rounding points: bfloat16 GEMM outputs, the routing weight's products
in float32, bfloat16 SiLU-and-mul backward, weight gradients summed per expert in float32 and rounded once, a token's
slot rows of `grad_hidden_states` added in bfloat16 in expert order. No production kernel computes this backward:
the score is the speedup over this port. `torch._grouped_mm` copies its offsets to the host on ROCm and cannot be
captured in a CUDA graph, so each grouped product is one `torch.bmm` over expert-sorted blocks of rows, padded for the
most any routing needs: on the default-router timed cases the blocks hold 11.1 to 64.5 times the on-rank pairs (1.65
and 2.99 times on the `_onrank` ones). Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline
performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 14.89 | 17.66 | 26.04 | 34.71 | 51.42 | 77.48 | 110.07 |

With every slot on the rank (`_onrank`), 2 x 1027 and 9 x 2731 tokens take 26.74 and 102.06 ms.

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 49 cases,
all checked; 9 timed (above); the axis maximum, 8 x 8192, has a collapsed router. Across the cases:

- every residue of the token count modulo 32 and every residue modulo 4 in each power-of-two bucket from 128 up
  ([128, 256), ..., [32768, 65536]); an odd count in each bucket; 1, 2 and 3 tokens past a multiple of 4096, and so
  of every chunk of 512 to 4096 tokens: 4097, 4098, 4099 and, above half the axis maximum, 36865, 45058, 53251; 2079
  and 63519 (31 past a multiple of 2048); 143, 255; 4112 and 16416 (odd multiples of 16 and 32); 36865 and 65533
  with every slot on the rank, on both sides of 43691 tokens, where a buffer of all pairs at width 6144 passes 2^31
  elements;
- stress cases, small and large: `_collapsed` (265, 65536), `_peaked` (1032, 45058), `_sparse` (2042, 63519),
  `_onrank` (2054, 24579, 36865, 65533), `_tails` (525, 32795), `_masked` (2074, 57337), `_tailexperts` (16416, 53251).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean
  square, plus a common component of norm 24 the router reads; one token in 256 (at least one) holds 16 times the
  median channel scale in 4 shared channels. `_collapsed` adds a shared component of norm 20 that its router reads.
- `w13`, `w2`: normal with standard deviations `1 / sqrt(6144)` and `1 / sqrt(2048)`, except per expert: 8 units
  with gate rows 32 times larger and up rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`),
  whose |gate| passes 88.7 on 4 to 34928 on-rank elements per scored draw; 16 units with gate rows 5 times larger
  and up rows 5 times smaller (at least 342 on-rank gates per scored draw in each of [4, 7] and [-7, -4]).
- `topk_ids`, `topk_weights`: `GlmMoeDsaTopkRouter` in float64 over all 256 experts (sigmoid scores, the top 8 of
  score plus a correction bias of standard deviation 0.01, renormalized, times 2.5); logits of mean about -4 (through
  the common component) and standard deviation about 2; the rank keeps experts 0 to 31. A token has 0.83 to 1.42 slots
  on the rank on average, 22.3% to 41.2% of the tokens none, and the busiest expert 1.50 to 2.70 times the rank's mean
  load. In every case the last 4 tokens are routed with the other ranks' experts biased away (all slots on the rank).
  `_collapsed`: 4 of the rank's experts in every token's top 8. `_peaked`: logits of mean about -11.5 and standard
  deviation about 5. `_sparse`: 12 of the rank's experts never chosen. `_onrank`: every slot on the rank.
  `_tailexperts`: four experts keep only their largest pairs of weight 0.25 or more, 257, 259, 287 and 511 of them
  (one 256-row tile and 1, 3, 31 or 255 rows; 128 or 64 for 256 where fewer pairs exist).
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss, below float16's
  normal range) or, with probability one half per draw, 2^-8 (a token-sum loss; 56 of the 98 scored draws); one
  token in 8 (at least one), a confidently predicted token, a further 2^-20 smaller. The last 4 tokens' rows have no
  spread, are never confidently predicted and take 1, 2, 4 or 8 times the base scale (below 4096 tokens, 16384, 65536,
  at 65536). `_tailexperts`: the tail experts' tokens' rows likewise, and they and the last 4 rows 16 times larger.
  `_masked`: the rows of the last `floor(T / 32)` tokens and of `floor(T / 64)` earlier on-rank tokens are zero.

## Comparison

All four outputs use `sqnr` (against the reference rounded to the output's dtype) instead of the default
`baseline_relative`: `grad_hidden_states` 41 dB, `grad_w13` 42.5, `grad_w2` 43, `grad_topk_weights` 41.5. Against the
baseline at `k = 8` without violations, correct implementations that round elsewhere fail: a fused SwiGLU (its
backward in float32, rounded once) with slot-order sums puts up to 7.9e-6 of `grad_w13` (a row is 7.6e-6 of it) and
4.9e-6 of `grad_w2` over it on all 16 draws checked, with float32 GEMM outputs up to 6.1e-5 of `grad_topk_weights`.
Rule: each floor sits at least 3 dB below the least accurate correct implementation on every draw measured, the 98
scored and 1495 fresh draws (128 to 65536 tokens): the module's rounding (the baseline, Transformers' bfloat16 module)
with slot rows added in float32, in slot or in reverse order; the fused SwiGLU with such sums; the routing weight
applied after the down product's input gradient; `grad_topk_weights` from `grad_out @ w2[e]` and `a`; float32 GEMM
outputs; float32 throughout. Every one stays at or above 44.10, 46.00, 46.61 and 44.86 dB (the module's
rounding with slot-order sums, every slot on the rank, for `grad_hidden_states`; 128-token draws for the others). On
the scored draws the baseline reads 44.73 to 46.63, 46.93 to 47.87, 46.71 to 46.93 and 46.40 to 49.88 dB.
