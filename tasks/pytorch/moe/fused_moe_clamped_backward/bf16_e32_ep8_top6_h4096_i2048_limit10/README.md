# DeepSeek-V4-Flash routed experts, backward, one 8-way expert-parallel rank (bf16, 32 of 256 experts, top-6, SwiGLU clamped at 10)

## Census origin

- Subset `model`, model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at revision
  `60d8d70770c6776ff598c94bb586a859a38244f1`: hidden 4096, `moe_intermediate_size` 2048, 256 routed experts, top-6,
  `swiglu_limit` 10.0, `routed_scaling_factor` 1.5), phase `train`, direction `backward`.
- Block: the routed experts `DeepseekV4Experts` (`src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines
  1036-1074, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), 23.0% of the model's training
  floor in the Census v2 inventory (MI355X, 1 x 4093 tokens), 67.9% of that in their backward. The router is its own
  task; this one is one rank of 8-way expert parallelism (32 experts).

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states [T, 4096]`,
  `w13 [32, 4096, 4096]` (`gate_up_proj`, gate rows first), `w2 [32, 4096, 2048]` (`down_proj`), `grad_out [T, 4096]`
  (bfloat16); `topk_weights [T, 6]` float32 (summing to 1.5 per token); `topk_ids [T, 6]` int32, the rank's local
  routing: 0 to 31 for its experts (distinct within a token), 32 (`num_experts`, the declared `empty_id`) for a slot
  routed to another rank, which is no pair of this rank.
- Outputs: `grad_hidden_states`, `grad_w13`, `grad_w2` (bfloat16), `grad_topk_weights` (float32). Per on-rank pair,
  `e = topk_ids[t, k]`, `w = topk_weights[t, k]`, `[g | u] = hidden_states[t] @ w13[e]^T`,
  `a = silu(min(g, 10)) * clamp(u, -10, 10)`:

```text
d                        = grad_out[t] @ w2[e] * w
grad_g                   = d * clamp(u, -10, 10) * silu'(g)   where g <= 10, else 0
grad_u                   = d * silu(min(g, 10))               where -10 <= u <= 10, else 0
grad_hidden_states[t]   += [grad_g | grad_u] @ w13[e]
grad_w13[e]             += [grad_g | grad_u]^T hidden_states[t]
grad_w2[e]              += w grad_out[t]^T a
grad_topk_weights[t, k]  = grad_out[t] . (a @ w2[e]^T)
```

- Off-rank slots get a zero `grad_topk_weights`, tokens without an on-rank slot a zero `grad_hidden_states` row, experts
  without rows zero weight gradients; nothing the forward saved is given. A default-router case of T tokens is one rank
  of a group whose 8 ranks hold T / 8 tokens each.

## Reference

`reference.py` takes `torch.autograd.grad` through `DeepseekV4Experts.forward` (lines 1050-1065 of the class) with its
`_apply_gate` (lines 1067-1074) in float64, expert by expert. Check: the pinned `DeepseekV4Experts` with 32 experts
(eager, float64 on MI355X, `.backward(grad_out)`) agreed with it to 2.5e-15 of each gradient's largest element or better
(`grad_topk_weights` exactly) on both draws of six cases of 129 to 5120 tokens.

## Baseline

`baseline/kernel.py` is the backward that autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421), Transformers' default experts
implementation, with `DeepseekV4Experts`' `_apply_gate` and upstream's off-rank handling. It recomputes the forward
products it needs and keeps autograd's rounding points: bfloat16 GEMM outputs, the routing weight's products in float32,
the gate's backward by autograd on the bfloat16 operations, weight gradients summed per expert in float32 and rounded
once, a token's slot rows of `grad_hidden_states` added in bfloat16 in expert order. No production kernel computes this
backward: **the score is the speedup over this port.** `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm,
so each grouped product is one `torch.bmm` over expert-sorted blocks of B rows (the power of two at or above sqrt(192
T), 64 to 4096), padded for the most any routing needs (every slot on the rank): with the default router 90.1% to 99.0%
of the rows are padding, and the time there is that of the padded work. Times (amortized cold-cache CUDA graphs,
MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 12302 `_onrank` | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 9.66 | 11.53 | 16.29 | 16.39 | 20.64 | 31.11 | 39.10 | 44.33 | 69.51 |

## Workloads

`num_tokens` is the group's micro-batch, batch x sequence length (sequence 128-8192), flattened. 62 cases, all checked,
9 timed (above); the axis maximum 8 x 8192 has a collapsed router. Across the cases: every residue modulo 32; every
residue modulo 4 in each power-of-two bucket from 128 up; 143, 159, 191, 255; 4097 to 4099 and 61441 to 61443 (1 to 3
past multiples of 512 to 4096); 65535; odd multiples of 16 to 2048 in [4096, 8192) and of 32 to 2048 above 63000; 2079
and 49183 (31 past a multiple of 2048); in each factor of 4 of the timed sizes a count more than half a 128- and a
256-token tile past a multiple of 256. Stress cases, small and large: `_collapsed` (301, 65536), `_peaked` (2730,
65280), `_sparse` (1035, 65408), `_onrank` (2053, 12302, 64512), `_masked` (5120, 65024), `_tailexperts` (61441),
`_hardtail_onrank` (65535).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` 0.02; counts per scored draw.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a common component of norm 16 along a unit vector `m`; one token in 256 holds 16 times the median channel scale
  in 4 shared channels, one in 1024 holds +-64 in one massive channel (at least one of each).
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 32 near units (gate rows x6, up x0.5), 8
  large-gate units (gate x32, up /32), 8 large-up units (up x32, gate x0.75), 4 off units (gate row `-2.5 m` plus its
  random row; up x32, `w2` columns x256) and a super unit (gate and up rows +-4 in the massive channel). On-rank, at
  least 597 gates pass 10, 416 up values pass 10, 450 fall below -10 and 9 gates fall below -88.7; the largest magnitude
  is 136.5 to 270.8; the off units' gates lie in [-55.0, -26.0] on both draws of ten cases (128 to 65536 tokens).
- Routing: `DeepseekV4TopKRouter` in float64 over all 256 experts (logits of mean about -10 and standard deviation about
  4, a correction bias of standard deviation 0.01); the rank holds experts 0 to 31. Outside `_onrank` the last 32 tokens
  hold at least one on-rank and one off-rank slot. With the default router 9.3% to 15.6% of the slots are on the rank,
  29.4% to 55.0% of the tokens have none and the busiest expert gets 1.71 to 4.27 times the mean load. `_collapsed`: 4
  of the rank's experts read `m`, in nearly every token's top 6. `_peaked`: logits of mean about -18, standard deviation
  about 7. `_sparse`: 16 of the rank's experts never chosen. `_onrank`: every slot on the rank. `_tailexperts`: up to
  four of the rank's experts keep only pairs of weight 0.25 or more, besides the last 32 tokens', until their counts are
  1, 3, 31 and -1 modulo 256 (128 or 64 where fewer pairs exist), the others moved to another rank; their tokens'
  `grad_out` rows are 16 times larger.
- `grad_out`: normal, rows scaled by `exp(0.5 z)` (massive tokens' 2^-6 smaller), root mean square 2^-20 (a token-mean
  loss) or, with probability one half per draw, 2^-8 (a token-sum loss; 56 of the 124 scored draws, both among the cases
  from 32768 tokens up). The last 256 rows are 16 times larger in `_hardtail`; in `_masked` the rows of the last
  `floor(T / 32)` tokens and of `floor(T / 64)` earlier on-rank tokens are zero (massive-activation tokens excepted), as
  padded and loss-masked tokens' are.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 4` and `max_violation_fraction: 0.01`; `grad_w13`, `grad_w2` and
`grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 43.5, 43 and 41.5 dB
(default: `baseline_relative`, `k: 2`, no violations).

- `grad_hidden_states`: each element within 4 times the larger of the baseline's error there and its row's RMS, plus one
  output rounding, except at most 1% of the elements, which must stay within 16 times that; an unbiased mean error. Rows
  exactly zero in the reference and the baseline (tokens without an on-rank slot, `_masked` zero rows) take the
  baseline's error RMS pooled over the elements either one makes nonzero. Rule: implementations that round the gating
  backward, the slot sums, the routing weight's product or the GEMM outputs at other points stay within it with their
  errors doubled: at most 0.42% of a draw's elements need more than `k / 2`, and no error exceeds 6.91 times the bound.
  On every scored draw any nonzero token row of the baseline's output, zeroed, exceeds 16 times it.
- `grad_w13`, `grad_w2`, `grad_topk_weights`: element-wise against the baseline at `k = 8` (both draws of eight cases),
  correct implementations put up to 5.4e-5 of `grad_w13` (several of its rows), 3.0e-6 of `grad_w2` and 1.1e-5 of
  `grad_topk_weights` over the bound. Rule: each floor at least 3 dB below the least accurate correct implementation on
  every draw measured; the lowest are 47.03 dB (`grad_w13`), 46.59 (`grad_w2`) and 45.01 (`grad_topk_weights`); the
  baseline reads 47.10 to 47.50, 46.90 to 47.17 and 45.95 to 49.85 dB on the scored draws. In `_hardtail_onrank` the
  last `65535 mod B` tokens left out of any one of these outputs, for each power of two B from 4 to 256, put it below
  its floor on both draws.

The gradients jump at the clamp limits. Inputs keep every on-rank gate and up value (float64, from the bfloat16 inputs)
at least 1/16, a bfloat16 step between 8 and 16, from 10 and -10 (a token with a nearer one is redrawn and routed
again), so a bfloat16 rounding (at most 1/32 there) cannot move one across a limit. Measured on both scored draws of
every case and 324 fresh draws (128 to 65536 tokens).
