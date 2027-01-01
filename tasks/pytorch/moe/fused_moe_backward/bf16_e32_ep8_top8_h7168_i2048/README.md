# Routed experts of DeepSeek-V3 and DeepSeek-V3.2, backward, one rank of 8-way expert parallelism (bf16, 32 of 256 experts, top-8)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`) and `deepseek_v3_2` (`deepseek-ai/DeepSeek-V3.2` at
  `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`): hidden 7168, `moe_intermediate_size` 2048, 256 routed experts, top-8 in
  4 of 8 expert groups, SiLU, `routed_scaling_factor` 2.5.
- Block: the routed experts `DeepseekV3Experts` (`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines
  161-198, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`); DeepSeek-V3.2's
  `DeepseekV32Experts` (`models/deepseek_v32/modeling_deepseek_v32.py` lines 539-576) is the same code. In the Census
  v2 training inventory (MI355X, 1 x 4093 tokens) they hold 61.2% and 48.4% of the models' training floors, 68.4% of
  that in their backward. The router is its own task; with all 256 experts `grad_w13` would hold 7.5e9 elements, so
  the task is one rank of 8-way expert parallelism (32 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 7168]`,
  `w13 [32, 4096, 7168]` (`gate_up_proj`, gate rows first), `w2 [32, 7168, 2048]` (`down_proj`) and
  `grad_out [T, 7168]`, bfloat16; `topk_weights [T, 8]` float32 (a token's 8 router weights, summing to 2.5);
  `topk_ids [T, 8]` int32, the rank's local routing: 0 to 31 for the rank's experts (distinct within a token) and 32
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
  experts without rows zero weight gradients; nothing the forward saved is given. With the default router a case of T
  tokens is one rank of a group whose 8 ranks hold T / 8 tokens each (all-to-all expert parallelism hands the rank the
  same pairs); `_onrank` cases put all 8 T pairs on the rank.

## Reference

`reference.py` takes `torch.autograd.grad` through `DeepseekV3Experts.forward` (lines 174-198 of the class at 161-198)
in float64, expert by expert; off-rank slots belong to no expert. Check: the pinned `DeepseekV3Experts` and
`DeepseekV32Experts` with 32 experts (eager, float64 on MI355X, `.backward(grad_out)`) agreed with it to 1.1e-14 of
each gradient's largest element or better (`grad_topk_weights` exactly) on both draws of five cases from 297 to 32852
tokens, stress cases among them.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate`
at 568-579), Transformers' default experts implementation, with its handling of off-rank slots. It recomputes the
gate/up product, SiLU-and-mul and the down product and keeps autograd's rounding points: bfloat16 GEMM outputs, the
routing weight's products in float32, each weight gradient summed per expert in float32 and rounded once, a token's
slot rows of `grad_hidden_states` added in bfloat16 in expert order. No production kernel computes this backward:
**the score is the speedup over this port.** `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm, so each
grouped product is one `torch.bmm` over expert-sorted blocks, padded for the most any routing needs. Times (amortized
cold-cache CUDA graphs, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 6151 `_onrank` | 2 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 16.90 | 20.28 | 30.40 | 31.18 | 40.25 | 60.89 | 79.83 | 91.26 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192), flattened. 55 cases,
all checked; 8 timed (above); the axis maximum, 8 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last ending at 65536)
  and an odd count in each; 143, 159, 191, 255, 1023; 4097 to 4099 and 61441 to 61443 (one to three past a multiple of
  every power of two to 4096); 65535; odd multiples of 16 to 2048 in [4096, 8192); in each factor of 4 of the timed
  sizes a count more than half a 128- and a 256-token tile past a multiple of 256;
- stress cases, small and large: `_collapsed` (297, 65536), `_peaked` (2730, 33048), `_sparse` (1043, 33800),
  `_onrank` (2053 to 65535), `_tails` (4160, 34843), `_masked` (5120, 32812), `_tailexperts` (61441), `_hardtail`
  (65535).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the configs' `initializer_range` 0.02. Counts are per scored draw.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean
  square, plus a common component of norm 28; one token in 256 (at least one) holds 16 times the median channel scale
  in 4 shared channels.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 10 units with gate rows 32 times larger and up
  rows and `w2` columns 32 times smaller (`w2` columns ordinary in `_tails`), whose |gate| passes 88.7 (395 to 638564
  on-rank values); 20 units with gate rows 5 times larger and up rows 5 times smaller (at least 8608 on-rank gates in
  each of [4, 7] and [-7, -4]).
- Routing: `DeepseekV3TopkRouter` in float64 over all 256 experts (logits of mean -4 and standard deviation about 2,
  scaled by `exp(0.2 z)` per expert); the rank holds the first expert group (experts 0 to 31). In every case the last
  32 tokens have every slot on the rank. With the default router a token has 0.75 to 3.01 slots on the rank on average, 26.3% to
  61.0% of the tokens have none and the busiest expert gets 1.85 to 5.06 times the rank's mean load. `_collapsed`: 4
  of the rank's experts read the common component, in nearly every token's top 8. `_peaked`: logits of mean -12 and
  standard deviation 4 (7.4% to 45.7% of the on-rank weights below 0.01). `_sparse`: 7 of the rank's experts never
  chosen. `_onrank`: every slot on the rank. `_tailexperts`: up to four of the rank's experts keep only pairs of weight
  0.25 or more, besides the last 32 tokens', until their counts are 1, 3, 31 and -1 modulo 256 (128 or 64 where fewer
  pairs exist; all four form at 61441 tokens), and their tokens' `grad_out` rows are 16 times larger.
- `grad_out`: normal with rows scaled by `exp(0.5 z)` and root mean square 2^-20 (a token-mean loss, below float16's
  normal range) or, with probability one half per draw, 2^-8 (a token-sum loss; 59 of the 110 scored draws). The last
  256 rows are 16 times larger in `_hardtail`; in `_masked` the rows of the last `floor(T / 32)` tokens and of
  `floor(T / 64)` earlier tokens with an on-rank slot are zero, as padded and loss-masked tokens' are.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 4` and `max_violation_fraction: 0.01`; `grad_w13`, `grad_w2`
and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 43, 43.5 and
43 dB (default: `baseline_relative`, `k: 2`, no violations).

- `grad_hidden_states`: each element within 4 times the larger of the baseline's error there and its row's RMS, plus
  one output rounding, except at most 1% of the elements, which must stay within 16 times that; an unbiased mean
  error. Rows of tokens without an on-rank slot or with a zero `grad_out` row (`_masked`), exactly zero in the
  reference and the baseline, hold no error sample: their row's RMS is the baseline's error RMS pooled over the
  elements either one makes nonzero. Rule: correct implementations (slot rows added in another order or in float32,
  the gating backward rounded once, the routing weight applied after the down product's input gradient, float32 GEMM
  outputs) stay within it with their errors doubled (at most half of the admitted elements need more than `k`, none of
  the others more than `k / 2`); bfloat16 slot-order sums set the fraction (up to 6.8e-3 of a draw's elements need
  more than `k / 2`). With `k` this low, any nonzero token row of the baseline's output scaled by 0.8 or zeroed
  exceeds 16 times the bound.
- `grad_w13`, `grad_w2`, `grad_topk_weights`: weight gradients sum each expert's rows over the tokens and
  `grad_topk_weights` has rows of 8. Element-wise against the baseline, correct implementations put up to 3.5e-5 of
  `grad_w13` (more than a row) over a `k = 8` bound on the draws checked, and float32 down products single
  `grad_topk_weights` elements far past 16 times it. Rule: each floor at least 3 dB below the least accurate correct
  implementation on every draw measured; the lowest are 46.48 dB (`grad_w13`), 46.79 (`grad_w2`) and 46.16
  (`grad_topk_weights`, the baseline, which reads 44.77 to 46.73, 47.02 to 47.82, 46.87 to 47.11 and 46.58 to 49.36
  dB on the four outputs' scored draws).

Measured on both scored draws of every case and 618 fresh draws (128 to 65536 tokens; the `grad_hidden_states`
figures on 423 of them).
