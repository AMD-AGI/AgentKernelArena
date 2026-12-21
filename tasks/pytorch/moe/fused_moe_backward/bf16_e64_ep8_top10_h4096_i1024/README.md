# Qwen3.5-397B-A17B routed experts, backward, one rank of 8-way expert parallelism (bf16, 64 of 512 experts)

## Census origin

- Subset `model`, model `qwen3_5_397b_a17b` (`Qwen/Qwen3.5-397B-A17B` at revision
  `8472618112abcbd45acbcdc58436aff4233c23f7`, `config.json` `text_config`: `hidden_size` 4096,
  `moe_intermediate_size` 1024, `num_experts` 512, `num_experts_per_tok` 10, `hidden_act` "silu"), phase `train`,
  direction `backward`.
- Block: the routed experts `Qwen3_5MoeExperts` of `Qwen3_5MoeSparseMoeBlock` (all 60 layers): 38.1% of the model's
  training floor in the Census v2 inventory (MI355X, batch 1 x 4093 tokens), 67.5% of that in the backward (25.7% of
  the floor); the whole block 39.8%. The router is its own task; the shared expert is a dense gated MLP.

## Interface

- One rank of 8-way expert parallelism: 64 of the 512 experts. Every token keeps its 10 slots; an on-rank slot has
  its expert's id 0-63, a slot routed to another rank the id 64 = `num_experts` (`empty_id`), no pair of this rank
  (its finite weight counts for nothing). This is Transformers' `AllReduceEP` view of a rank (`AllToAllEP` runs the
  same products); a default-router case of T tokens is a group whose 8 ranks hold T/8 tokens each.
- Inputs (T = `num_tokens`): `hidden_states [T, 4096]`, `w13 [64, 2048, 4096]` (`gate_up_proj`, gate rows first),
  `w2 [64, 4096, 1024]` (`down_proj`), `grad_out [T, 4096]`, bfloat16; `topk_weights [T, 10]` float32 (the router's
  renormalized weights, which the bfloat16 model hands over in bfloat16; the operator takes them in float32, as
  `fused_moe` does) and `topk_ids [T, 10]` int32 (on-rank ids distinct). Outputs: the gradients of the first three
  (bfloat16) and of `topk_weights` (float32); nothing the forward saved is given. Per on-rank pair,
  `e = topk_ids[t, k]`, `w = topk_weights[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T;  a = silu(gate) * up;  d = grad_out[t] @ w2[e];  g = w d
grad_hidden_states[t]   += [g up silu'(gate) | g silu(gate)] @ w13[e]
grad_w13[e]             += [g up silu'(gate) | g silu(gate)]^T hidden_states[t]
grad_w2[e]              += w grad_out[t]^T a
grad_topk_weights[t, k]  = d . a
```

- Off-rank slots get zero `grad_topk_weights`, tokens without an on-rank slot zero `grad_hidden_states` rows, experts
  without rows zero weight gradients.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3_5MoeExperts.forward`
(`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` lines 843-867 of the class at 830-867,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, per expert, nothing rounded.
Check: Transformers' own module (eager, 64 experts, float64, `.backward`) matched it to at most 4.7e-15 of the largest
value (`grad_topk_weights` exactly) on both draws of the 997-, 1539-, 2003-, 2042-, 2731-, 3001- and 4093-token cases.

## Baseline

This repository has no production MoE backward kernel, so the baseline is a PyTorch port and the score the speedup
over it: `baseline/kernel.py` is the backward autograd takes through Transformers' default experts implementation,
`grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421
and `_default_apply_gate` at 568-579), with its off-rank handling. It recomputes the forward products its backward
reads (gate/up, SiLU-and-mul and the down product the routing weights' gradient reads) and keeps autograd's rounding
points: float32 routing-weight products, bfloat16 grouped products, PyTorch's SiLU-and-mul backward, weight gradients
summed per expert in float32 and rounded once, a token's slot rows added by one bfloat16 `index_put_` in sorted order.
`torch._grouped_mm` copies its offsets to the host on ROCm, so each grouped product is a `torch.bmm` over the
expert-sorted rows padded to whole blocks, as many as any routing needs (every slot on the rank); copying one expert's
weights per block, its time is not the module's. Its outputs are bitwise reproducible.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 | 24579, every slot on the rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 9.65 | 12.44 | 17.92 | 26.88 | 31.96 | 53.58 | 70.59 | 77.04 |

## Workloads

`num_tokens` is the micro-batch the expert-parallel group shares, batch x sequence length (sequence 128-8192),
flattened; the axis runs from 1 x 128 to 8 x 8192 = 65536 tokens. Eight timed cases: 1 x 128, 1 x 512, 1 x 2048, the
inventory point 1 x 4093, 1 x 8192, 2 x 8192, 4 x 8192 (the largest) with the default router, and 9 x 2731 with nearly
every slot on the rank; 49 more are correctness-only, up to the axis maximum. Across all 57 cases:

- every residue of the token count modulo 16, every residue modulo 8 in each of 128-255, 256-1023 and 1024-8191
  tokens, every residue modulo 4 in each power-of-two bucket from 1024 up (the last ending at 65536), an odd count in
  every bucket from 128 and an odd multiple of every power of two from 16 to 65536; 143 and 255; 129 and 8193, one
  past 128 and 8192; 49116, about 16384 past 32768;
- (B - 1)-token tails for every B from 4 to 2048 at 6143 and 51199 and for every B at 65535; 49116 below and 53209
  (every slot on the rank) above 52428 tokens, where a `[slots, 4096]` buffer passes 2^31 elements;
- stress cases (see Inputs), small and large: `_collapsed` at 409, 2731 and 65536, `_peaked` at 997 and 61395,
  `_sparse` at 3001 and 32749, `_onrank` at 1539, 24579 and 53209, `_exposed` at 2003 and 57302, `_masked` at 2042
  and 57337, `_hardtail` at 65535 and `_tails` at 65534.

## Inputs

All drawn by `inputs.py` (synthetic weights, no trained statistics).

- `hidden_states`: post-attention RMS-norm output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a mean of norm 24 along `m`; one token in 256 is a spike token (4 channels at 16 times the median scale), one
  in 1024 a massive token (+-64 in a massive channel, which the other tokens hold at a sixteenth of the median scale).
- `w13`, `w2`: normal, standard deviations 1/sqrt(4096) and 1/sqrt(1024). Per expert, 4 units have gate rows 32x
  (gates past 88.7), up rows and `w2` columns 1/32x; 8 units gate rows 5x, up rows 1/5x (|gate| 4-7); a super-weight
  unit holds +-5 in the massive channel of its gate and up rows (`w2` column 1/2048x), so a massive token meeting a
  positive super gate has an activation near 1.0e5, past float16's range, in every draw.
- Routing: `Qwen3_5MoeTopKRouter`'s computation in float64 over all 512 experts (rows normal, standard deviation
  2/sqrt(4096), orthogonal to `m`, scaled by `exp(0.2 z)`, no massive channel), the rank keeping experts 0-63, about
  1.25 slots per token. `_collapsed`: 4 of the rank's experts read `m` and are in nearly every token's top
  10; `_peaked`: router rows twice as large; `_sparse`: 16 of the rank's experts (0-3, 60-63, a run of 8) never
  chosen; `_onrank`: the rank's rows read `m`, so nearly every slot is on the rank; `_tails`: experts 0, 1, 30, 31, 62
  and 63 send all their slots, the others those past 1, 1, 1, 3, 31, 127 or 255 rows beyond a multiple of 256 (by
  expert id mod 7), evenly spaced in token order but never the last, to the off-rank id, without a random number.
- `grad_out`: normal with per-token scales `exp(0.5 z)` and RMS 2^-20 (a token-mean loss without loss scaling), one
  token in 8 a further 2^-20 smaller, massive tokens 2^-17 smaller; a fair coin per draw makes it 2^12 larger (a
  token-sum loss). 16 times larger: `_hardtail`'s last 256 rows, `_tails`' rows of the tokens holding an expert's
  last row in token order. `_masked`: the rows of the last floor(T / 32) tokens and of floor(T / 64) earlier tokens
  with an on-rank slot are exactly zero.
- `_exposed` (no random number drawn): the 8 near-tail units' gates sit in narrow bands (4.25, 4.75, -4.5 to -7.5),
  the positive bands' `w2` columns 2.5x; massive tokens meeting a positive super gate get `grad_out` rows of RMS
  2^-31 / w (w their largest on-rank weight, at least 0.05; 2^12 larger with the coin) and max(8, floor(T / 8192))
  cold massive tokens (super gates near -320) an ordinary token's, so these terms carry a measurable share.

## Comparison

- `grad_hidden_states`: `baseline_relative`, `k = 8`, `max_violation_fraction = 9.3e-6`. Correct implementations that
  add a token's slot rows in bfloat16 in slot order (the baseline adds them in sorted order) put up to 4.6e-6 of the
  elements over `k = 8` (1539 tokens, every slot on the rank) and up to 1.2e-5 over `k = 7`, whose double would admit
  more than a token row at the axis maximum; 9.3e-6 is twice the need, 0.61 rows there and below one column.
- `grad_w13`, `grad_w2`: `sqnr`, `min_db: 42.5`. A row sums an expert's rows, one or two tokens at small sizes; where
  a scalar factor (`grad_out @ w2[e]` near cancellation, `gate` near SiLU's derivative zero, an activation whose two
  bfloat16 roundings cancel in the baseline) differs, a correct whole row exceeds the per-row bound at any `k` <= 8.
- `grad_topk_weights`: `sqnr`, `min_db: 41.0`. Its rows are a token's 10 slots, mostly off-rank zeros, compared with
  the pooled error RMS, which single large slots of correct implementations exceed at any `k` up to 8.

Each floor sits at least 3 dB below the least accurate correct implementation measured (Transformers' modules, the
baseline's rounding with per-expert products, float32 or bfloat16 slot sums in each order, a fused SwiGLU, the routing
weight applied after rounding, float32 products) over every scored draw and fresh draws of the prone cases: 45.7, 46.1
and 44.07 dB (the baseline itself, 134 tokens); the baseline reads 46.59 to 47.62, 46.33 to 47.22 and 46.32 to 51.40
dB on the scored draws, against the reference rounded to the output's dtype, as the evaluator takes it.
