# MiMo-V2-Flash routed experts, backward, one rank of 8-way expert parallelism (bf16, 32 of 256 experts)

## Census origin

- Subset `model`, model `mimo_v2_flash` (`XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d`, `config.json`: `hidden_size` 4096, `moe_intermediate_size` 2048,
  `n_routed_experts` 256, `num_experts_per_tok` 8, `hidden_act` "silu", `routed_scaling_factor` null, which
  `MiMoV2FlashConfig` makes 1.0), phase `train`, direction `backward`.
- Block: the routed experts `MiMoV2FlashExperts` of `MiMoV2FlashMoE` (47 layers): 38.8% of the model's training
  floor in the Census v2 inventory (MI355X, batch 1 x 4093 tokens), 68.4% of that in the backward; the whole MoE block
  40.1%. The router is its own task.

## Interface

- One rank of 8-way expert parallelism: 32 of the 256 experts (a float64 comparison of all 256 experts' weight
  gradients would not fit one device). Every token keeps its 8 slots; an on-rank slot has its expert's id 0-31, a slot
  routed to another rank the id 32 = `num_experts` (`empty_id`), no pair of this rank (its finite weight counts for
  nothing): Transformers' `AllReduceEP` view of a rank (`AllToAllEP` runs the same products); a default-router case of
  T tokens is a group whose 8 ranks hold T/8 tokens each.
- Inputs (T = `num_tokens`): `hidden_states [T, 4096]`, `w13 [32, 4096, 4096]` (`gate_up_proj`, gate rows first),
  `w2 [32, 4096, 2048]` (`down_proj`), `grad_out [T, 4096]`, bfloat16; `topk_weights [T, 8]` float32 (the float32
  router's renormalized scores) and `topk_ids [T, 8]` int32 (on-rank ids distinct). Outputs: the gradients of the
  first three (bfloat16) and of `topk_weights` (float32); nothing the forward saved is given. Per on-rank pair,
  `e = topk_ids[t, k]`, `w = topk_weights[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T;  a = silu(gate) * up;  d = grad_out[t] @ w2[e];  g = w d
grad_hidden_states[t]   += [g up silu'(gate) | g silu(gate)] @ w13[e]
grad_w13[e]             += [g up silu'(gate) | g silu(gate)]^T hidden_states[t]
grad_w2[e]              += w grad_out[t]^T a
grad_topk_weights[t, k]  = d . a
```

- Off-rank slots get zero `grad_topk_weights`, tokens without an on-rank slot zero `grad_hidden_states` rows, empty
  experts zero weight gradients.

## Reference

`reference.py` takes `torch.autograd.grad` through `MiMoV2FlashExperts.forward`
(`src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 183-207 of the class at 170-207,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, per expert, nothing rounded.
Check: Transformers' own module (eager, 32 experts, float64, `.backward`) matched it to at most 2.7e-15 of the largest
value (`grad_topk_weights` exactly) on both draws of seven cases from 129 to 4093 tokens.

## Baseline

This repository has no production MoE backward kernel, so the baseline is a PyTorch port and the score the speedup over
it: `baseline/kernel.py` is the backward autograd takes through Transformers' default experts implementation,
`grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421
and `_default_apply_gate` at 568-579), with its off-rank handling. It recomputes the forward products its backward reads
(gate/up, SiLU-and-mul, the down product) and keeps autograd's rounding points: float32 routing-weight products,
bfloat16 grouped products, PyTorch's SiLU-and-mul backward, weight gradients summed per expert in float32 and rounded
once, a token's slot rows added by one bfloat16 `index_put_` in sorted order. `torch._grouped_mm` copies its offsets to
the host on ROCm, so each grouped product is a `torch.bmm` over the expert-sorted rows padded to whole blocks, as many
as any routing needs; copying one expert's weights per block, its time is not the module's. Its blocks cover every slot
being on the rank: on the scored draws of the default-router timed cases they hold 10.6 to 74.1 times the on-rank pairs
(2.1 to 2.2 times at 24579 tokens), the rest padding rows.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 | 24579, most slots on the rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 9.62 | 11.61 | 16.91 | 22.51 | 33.90 | 50.73 | 74.54 | 68.40 |

## Workloads

`num_tokens` is the micro-batch the expert-parallel group shares, batch x sequence length (sequence 128-8192),
flattened: 1 x 128 to 8 x 8192 = 65536 tokens. Eight timed cases (the table; 4 x 8192 the largest), 52
correctness-only ones up to 8 x 8192 with a collapsed router (the largest checked). Across all 60 cases:

- every residue of the token count modulo 32, and modulo 4 in each power-of-two bucket from 128 (the last ending at
  65536); an odd multiple of every power of two from 16 to 65536; 143, 159, 191, 255; one past 128, 512 and 4096;
- 1, 2 and 3 past a multiple of 4096 (so of 512, 1024 and 2048) at 4097, 8194 and 12291 and at 61441, 57346 and
  53251, and past 512 to 2048 at 513, 1026 and 2051, all with most slots on the rank so that the last tokens have
  on-rank pairs; (B - 1)-token tails for every B to 2048 at 6143 and 51199 and to 32768 at 65535;
- stress cases (see Inputs), small and large: `_collapsed` at 159, 2779 and 65536, `_peaked` at 996 and 61404,
  `_sparse` at 2984 and 32749, `_local` at 513 to 12291 and 24579 to 65535, `_exposed` at 2008 and 57302,
  `_hardtail` at 53251, 57346, 61441 and 65535, `_tails` at 65534.

## Inputs

All drawn by `inputs.py` (synthetic weights); figures are over all 120 scored draws.

- `hidden_states`: post-attention RMS-norm output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a component of norm 24 along a direction `m` all tokens share; one token in 256 is a spike token (4 channels
  at 16 times the median scale), one in 1024 a massive token (+-64 in a channel `m` leaves out).
- `w13`, `w2`: normal, standard deviations 1/sqrt(4096) and 1/sqrt(2048). Per expert, 8 units have gate rows 32x
  (gates past 88.7 on 7 to 32493 on-rank elements per draw) and up rows 1/32x; 16 gate rows 5x and `w2` columns 1/2x
  (SiLU's near tails); a super-weight unit holds +-5 in the massive channel of its gate and up rows (`w2` column
  1/512x): activations near 1.0e5, past float16's range, where a massive token meets a positive super gate (0 to 169
  per draw, at least 5 in every `_exposed` draw).
- Routing: `MiMoV2FlashTopkRouter`'s computation in float64 over all 256 experts (sigmoid scores, the top 8 of score
  plus correction bias, renormalized; logits of mean about -4), the rank keeping experts 0-31: 0.86 to 1.24 on-rank
  slots per token, 25% to 40% of the tokens without one. `_collapsed`: 4 of the rank's experts in every token's top
  8; `_peaked`: logits of standard deviation about 5; `_sparse`: 16 of the rank's experts (0-3, 28-31, a run of 8)
  never chosen; `_local`: the other ranks' correction bias lowered by 0.6 (5.88 to 6.26 on-rank slots per token, all
  8 for 7.0% to 14.0% of the tokens); `_tails` (no random number drawn): experts 0, 1, 30 and 31 send all their
  slots, the others those past 1, 1, 2, 3, 31, 127 or 255 rows beyond a multiple of 256 (by e mod 7), evenly spaced
  in token order but never the last, to the off-rank id.
- `grad_out`: normal, per-token scales `exp(0.5 z)`, RMS 2^-20 (a token-mean loss without loss scaling), massive
  tokens' rows 2^-17 smaller; a fair coin per draw makes it 2^12 larger (a token-sum loss: 56 of the 120 draws, both
  among the cases from 32768 tokens up). 16 times larger: `_hardtail`'s last 256 rows, `_tails`' rows of the tokens
  holding an expert's last row in token order.
- `_exposed`: near-tail gates in narrow bands (4.25 to -7.5), massive tokens' super terms sized to a measurable share
  of the weight gradients, cold massive tokens, one token in 1024 (at least 2) with an all-zero `grad_out` row.

## Comparison

- `grad_hidden_states`: `baseline_relative`, `k = 8`, `max_violation_fraction = 5e-6` (1342 elements at 65536 tokens, a
  third of a token row; 2 at 128). The baseline adds a token's slot rows in bfloat16 in sorted order; implementations
  adding them in another order or in float32 put up to 1.8e-6 of a draw's elements past `k = 8`, and with their errors
  doubled up to 1.4e-5 (4.3e-5 under a collapsed router, 2.3e-4 where most slots are on the rank), more than a fraction
  below one token row admits. Every token row of every scored draw left zero or scaled by 0.8 fails it, but the
  `_exposed` cases' massive tokens', whose rows one channel dominates.
- `grad_w13`: `sqnr`, `min_db: 42.0`. A row sums a handful of an expert's tokens at small sizes: correct implementations
  put single elements up to 1065 times past a `k = 8` bound.
- `grad_w2`: `sqnr`, `min_db: 43.0`. Correct implementations put up to 9.4e-6 of it past a `k = 8` bound (3.8e-4
  doubled), more than one of its rows (7.63e-6).
- `grad_topk_weights`: `sqnr`, `min_db: 41.5`. Its 8-slot rows, mostly off-rank zeros, use the pooled error RMS: correct
  implementations put one element of 2040 past a `k = 8` bound at 255 tokens, a fraction that admits 32 token rows at
  65536.

Each floor sits at least 3 dB below the least accurate correct implementation over the 120 scored and 1086 fresh draws
(Transformers' eager and grouped_mm modules; the baseline's rounding with per-expert products; slot sums in bfloat16 in
each order or in float32; a fused SwiGLU rounding the activation and its gradients once; the routing weight applied
after the down product's rounded gradient; float32 products): 45.46, 46.56 and 45.03 dB. On the scored draws the
baseline reads 46.8 to 48.0, 46.6 to 47.5 and 47.3 to 49.9 dB, against the reference rounded to each output's dtype, as
the evaluator takes it.
