# Routed experts of Qwen3-Coder-480B-A35B, backward, one rank of 8-way expert parallelism (bf16, 20 of 160 experts, top-8)

## Census origin

- Subset `model`, model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`: hidden 6144, `moe_intermediate_size` 2560, 160 experts, top-8, SiLU,
  `norm_topk_prob`), phase `train`, direction `backward`.
- Block: the routed experts `Qwen3MoeExperts` (all 62 decoder layers). In the Census v2 training inventory (MI355X,
  batch 1 x 4093 tokens) they hold 65.0% of the model's training floor, 67.6% of that in their backward.
- The router is its own task (its top-8 choice can flip under rounding). With all 160 experts `grad_w13` would have
  5.0e9 elements, too many for the evaluator: the task is one rank of 8-way expert parallelism (20 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 126976, the expert-parallel group's tokens): `hidden_states [T, 6144]`,
  `w13 [20, 5120, 6144]` (`gate_up_proj`, gate rows first), `w2 [20, 6144, 2560]` (`down_proj`) and
  `grad_out [T, 6144]`, bfloat16; `topk_weights [T, 8]` float32 (a token's 8 router weights, summing to one; the
  bfloat16 model's router hands the experts bfloat16 weights, the operator takes them in float32);
  `topk_ids [T, 8]` int32, the rank's local routing: 0 to 19 for the rank's experts (distinct within a token) and 20
  (`num_experts`, the declared `empty_id`) for a slot routed to another rank, which is no pair of this rank.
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
  T tokens is one rank of a group whose 8 ranks hold T / 8 tokens each (all-to-all expert parallelism hands the rank
  the same on-rank pairs, about T); `_onrank` cases put all 8 T pairs on the rank.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3MoeExperts.forward`
(`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 223-247 of `Qwen3MoeExperts` at 210-247,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, expert by expert; off-rank slots
belong to no expert. Check: Transformers' own `Qwen3MoeExperts` with 20 experts (eager, float64 on MI355X,
`.backward(grad_out)`) agreed with it to 3.4e-15 of each gradient's largest element or better (`grad_topk_weights`
exactly) on both draws of six cases from 409 to 16416 tokens, stress cases among them.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate`
at 568-579), the experts implementation Transformers selects by default, with its expert-parallel handling of
off-rank slots. It recomputes the gate/up product, SiLU-and-mul and the down product (`grad_topk_weights` reads it)
and keeps autograd's rounding points: bfloat16 GEMM outputs, the routing weight's products in float32, bfloat16
SiLU-and-mul backward, each weight gradient summed per expert in float32 and rounded once, a token's slot rows of
`grad_hidden_states` added in bfloat16 in expert order. No production kernel computes this backward: the score is the
speedup over this port. `torch._grouped_mm` copies its offsets to the host on ROCm and cannot be captured in a CUDA
graph, so each grouped product is one `torch.bmm` over expert-sorted blocks of rows, padded for the most any routing
needs: on the default-router timed cases the blocks hold 9.0 to 39.5 times the on-rank pairs (on the `_onrank` ones
1.42 and 2.24 times), so much of the baseline's time is padding. Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 11.59 | 15.36 | 24.22 | 34.65 | 50.76 | 82.33 | 120.66 |

With every slot on the rank (`_onrank`), 1 x 2053 and 9 x 2731 tokens take 25.00 and 109.00 ms.

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 45 cases,
all checked; 9 timed (above; 4 x 8192 the largest); the axis maximum, 31 x 4096, is checked with a collapsed
router. Across the cases:

- every residue modulo 16; every residue modulo 4 in each power-of-two bucket from 1024 up but 2 in [8192, 16384); an
  odd count in each bucket; 143, 159, 191, 255; 1025, 4097, 8193; 2079 and 67615 (31 past a multiple of 2048); 16416,
  4160 and 126976 (odd multiples of 32, 64 and 4096); 128, 512, 2048 and 8192 to 65536; in each factor of 4 of the
  timed sizes a count more than half a 128- and a 256-token tile past a multiple of 256; 126975 (`B - 1` past a
  multiple of every power of two `B` from 4 to 4096);
- 40930, 53209 and 126975 with every slot on the rank, on both sides of the sizes where a buffer of all pairs passes
  2^31 elements at the widths 6144, 5120 and 2560;
- stress cases, small and large: `_collapsed` (409, 126976), `_peaked` (997, 61395), `_sparse` (3001, 81860),
  `_onrank` (2053 to 126975), `_tails` (521, 77767), `_masked` (2042, 114674), `_tailexperts` (16416, 67615, 125005)
  and `_hardtail` (126975).

## Inputs

All drawn by `inputs.py`; hidden states and weights are synthetic.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean
  square; one token in 256 (at least one) holds 16 times the median channel scale in 4 shared channels.
  `_collapsed` and `_onrank` add a shared component of norm 20 that their router rows read.
- `w13`, `w2`: normal with standard deviations `1 / sqrt(6144)` and `1 / sqrt(2560)`, except per expert: 10 units
  with gate rows 32 times larger and up rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`),
  whose |gate| passes 88.7 on 5 to 78010 on-rank elements per scored draw; 20 units with gate rows 5 times larger and
  up rows 5 times smaller (at least 365 on-rank gates per scored draw in each of [4, 7] and [-7, -4]).
- `topk_ids`, `topk_weights`: `Qwen3MoeTopKRouter` in float64 over all 160 experts (softmax, top 8, renormalized),
  router rows normal with standard deviation `2 / sqrt(6144)` scaled by `exp(0.2 z)` per expert; the rank keeps
  experts 0 to 19. With this router a token has 0.73 to 1.26 slots on the rank on average,
  21.8% to 49.1% of the tokens have none, and the busiest expert gets 1.77 to 3.74 times the rank's mean load.
  `_collapsed`: 4 of the rank's experts in nearly every token's top 8 (4.20 to 4.70 slots on the rank per token).
  `_peaked`: logits of standard deviation 4 (28.4% to 33.6% of the on-rank weights below 0.01). `_sparse`: 7 of the
  rank's experts never chosen. `_onrank`: every slot on the rank. `_tailexperts`: the four experts with the most
  pairs of weight 0.25 or more keep only those, the fewest moved to the token's next expert, until their counts are
  1, 3, 31 and 255 past a multiple of 256 (of 128 or 64 where fewer pairs exist).
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss, below float16's
  normal range) or, with probability one half per draw, 2^-8 (a token-sum loss; 39 of the 90 scored draws). The last
  256 rows are 16 times larger in `_hardtail`, and the rows of tokens with a pair on a tail expert in `_tailexperts`;
  in `_masked` the rows of the last `floor(T / 32)` tokens and of `floor(T / 64)` earlier tokens with an on-rank
  slot are zero, as padded and loss-masked tokens' are.

## Comparison

All four outputs use `sqnr` (against the reference rounded to the output's dtype) instead of the default
`baseline_relative`: `grad_hidden_states` 41 dB, `grad_w13` 42.5, `grad_w2` 43, `grad_topk_weights` 41. Against the
baseline at `k = 8`, correct implementations that round elsewhere (SiLU-and-mul's backward rounded once, float32
GEMM outputs, the routing weight applied after the down product's input gradient, slot rows added in float32 or
another order) need, with their errors doubled, up to 7.1e-4 of `grad_hidden_states` (a token row is 7.9e-6 at the
maximum), 1.1e-3 of `grad_w13`, 3.8e-4 of `grad_w2` (a row 9.8e-6, 8.1e-6) and, in `grad_topk_weights`, whose
8-element rows pool their bound, single elements in cases that admit none.

The rule: each floor sits at least 3 dB below the least accurate correct implementation (the baseline, the module's
rounding in a per-expert loop, the variants above) on every draw measured: both scored draws of every case and 1470
more, 128 to 126976 tokens. The lowest are 44.07 dB (`grad_hidden_states`, slot rows added in bfloat16 in slot order,
every slot on the rank), 45.87 (`grad_w13`, the baseline, 521 tokens), 46.41 (`grad_w2`, the baseline, 128 tokens)
and 44.12 (`grad_topk_weights`, the fused backward, 143 tokens). The baseline reads 44.75 to 46.76, 46.88 to 47.75,
46.74 to 47.00 and 45.83 to 49.40 dB on the scored draws.
