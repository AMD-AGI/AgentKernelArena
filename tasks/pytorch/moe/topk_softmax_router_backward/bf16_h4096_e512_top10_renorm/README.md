# Qwen3.5-397B-A17B MoE router, backward (bf16, hidden 4096, 512 experts, top-10, renormalized)

## Census origin

- Subset `model`, model `qwen3_5_397b_a17b` (`Qwen/Qwen3.5-397B-A17B` at revision
  `8472618112abcbd45acbcdc58436aff4233c23f7`, `text_config`: hidden 4096, 512 experts, top 10, always renormalized),
  phase `train`, direction `backward`.
- Block: `Qwen3_5MoeTopKRouter` (`model.language_model.layers.*.mlp.gate`, all 60 layers), the router of
  `Qwen3_5MoeSparseMoeBlock`: 0.28% of the model's training floor in the Census v2 inventory (MI355X, batch 1 x 4093
  tokens), 75% of it in the backward; the whole MoE block 39.8%.

## Interface

- Inputs: `hidden_states [T, 4096]`, the gate's `weight [512, 4096]` and `grad_topk_weights [T, 10]` (the gradient of
  the forward's `topk_weights`, each row in ascending expert id), bfloat16 (T = `n_tokens`). Outputs:
  `grad_hidden_states [T, 4096]` and `grad_weight [512, 4096]`, bfloat16. Nothing the forward saved is given; the
  choice of experts is recomputed and gets no gradient. The task models training without the auxiliary load-balancing
  loss (`output_router_logits` false, the config's default), so the logits get no gradient of their own.

```text
logits = hidden_states @ weight^T (the module rounds them to bf16); chosen = a token's 10 largest, ascending id
w      = softmax over the 10 chosen logits, float32 (the renormalized probabilities, before their bf16 rounding)
g      = grad_topk_weights[t] (same order);  grad_logits[t] = w * (g - sum(g * w)) at chosen, 0 elsewhere
grad_hidden_states = grad_logits @ weight;   grad_weight = grad_logits^T @ hidden_states
```

- How a kernel computes it is free: logits in bfloat16 or float32, the softmax over all experts or the chosen 10, any
  accumulation order.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3_5MoeTopKRouter.forward`
(`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` lines 879-887 of the class at 870-887,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, nothing rounded, the renormalized
weights differentiated as the softmax of the 10 chosen logits (the same function), so the other logits get exactly
zero. Check: Transformers' own module in float64 (its softmax `dtype` promoted) with autograd matched it to 1.1e-15 of
the largest element on two CPU draws each of 128, 255, 409, 717, 1041 and 4093 tokens.

## Baseline

`baseline/kernel.py` runs `Qwen3_5MoeTopKRouter.forward` as Transformers runs it (the pinned Hub kernel mapping has no
entry for its decorator) on autograd leaves, sorts each row's (id, weight) pairs by expert id and takes
`torch.autograd.grad`; it recomputes only the forward its backward needs. This repository has no production kernel for
the router's backward, so the score is the speedup over this PyTorch port. Below 4093 tokens its outputs vary between
runs (by up to 2.9e-4 and 6.4e-4 of the largest `grad_hidden_states` and `grad_weight` elements over sixteen runs of
each scored draw): `torch.topk` orders exactly tied bfloat16 logits among a token's 10 differently, which moves the
float32 sums. From 4093 tokens they were bitwise equal.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 14336 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.146 | 0.171 | 0.254 | 0.302 | 0.413 | 0.592 |

## Workloads

`n_tokens` is a training micro-batch (batch x sequence 128-8192), flattened: 128 to 16384 tokens (2 x 8192). Six timed
cases: 1 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 1 x 8192 and 2 x 7168 (the largest); 55 more are
correctness-only, the axis maximum among them (2 x 8192, `_collapsed`). Across all 61:

- every residue of the token count modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 (the
  last, 8192-16384, includes the maximum);
- odd multiples of 16 to 2048 below 4096, of 32 to 2048 in 4096-8191 (4128 to 6144) and from 14336 up; 1, 2 and 3
  tokens past a multiple of 4096 (so of 512 to 2048) at 4097-4099 and 12289-12291; 16383 (a last tile of 255 to 15
  tokens), 14335 and 10239 (15- and 7-token tails), 255 and 16181 (53 past a multiple of 256);
- stress cases, small and large (see Inputs): `_collapsed` at 409 and 16384, `_saturated` at 717 and 15872, `_chunks`
  at 1041 and 15360, and `_hardtail` at 16382.

## Inputs

All drawn by `inputs.py` as in the forward task, with the backward's changes; figures over the evaluator's two draws
of every case.

- `hidden_states`: per-channel scales `exp(0.086 z)`, unit mean square, plus the residual stream's mean direction
  (norm `0.35 sqrt(4096)`); instead of persistent outlier channels, one token in 32 is a spike token (8 channels at 8
  times the median scale, a fixed sign per channel), so that `grad_weight`'s columns stay even.
- `weight`: a common row `m` (0.736 times the median row norm) plus each expert's own part with the trained router's
  column profile (one column in 5 at `2.5 exp(0.65 z)`, the others `exp(0.1 z)`) and row spread `exp(0.167 z)`, scaled
  to a logit standard deviation of 2.0 across the experts (statistics read from byte ranges of the checkpoint's
  `mlp.gate.weight` and `post_attention_layernorm.weight`, Apache-2.0; no weight values in the task).
- Load: outside the stress cases a token's largest logit is 5.6 to 8.8 (median per draw; -4.7 to 20.9 over all rows);
  from 4093 tokens the busiest expert receives 4.1 to 7.4 times the mean load and at most 6 experts none; at 128 to
  160 tokens 93 to 127 experts receive no token.
- Redraws as in the forward: a row is kept only if every correct implementation chooses the reference's experts and
  rounds each chosen logit to the same bfloat16 value (accumulation tolerance `2^-17` times the sum of absolute
  products over the channels, rounding tolerance half a bfloat16 unit more, no chosen logit that near a rounding
  midpoint), its 10th logit lies within 80 of its largest, and, for the backward, its largest weight lies more than
  2^-16 below 1 (nearer one-hot, `w * (g - sum(g * w))` cancels to about the module's rounding). The first pass
  redraws 47 to 77% of a draw's rows.
- `grad_topk_weights`: what the routed experts' backward returns, at a token-mean loss's magnitude without loss
  scaling (RMS `2^-21 sqrt(4096)`), each token's row scaled by `exp(0.5 z)` and its 10 values sharing a component
  (correlation 1/3); one token in 8 (a confidently predicted one) is a further 2^-20 smaller. Last, a fair coin per
  draw makes the whole tensor 2^12 larger (a token-sum loss): 56 of the 122 scored draws, 10 of the 24 from 14335
  tokens up.
- `_saturated`, `_collapsed` and `_chunks` as in the forward: one token in 32 lifted toward a largest logit of 96 to
  127 (reaching 130.60 after the hidden states' bfloat16 rounding and other experts' cross terms) and one lowered
  toward -127 to -96, the rows' maxima spanning 250.18 to 257.62 per draw, a saturated token's `grad_topk_weights` row
  divided by 32 times its hidden state's RMS (its bfloat16 logits err by up to 0.25, 0.5 above 128); 4 experts raised
  by about 8 to 11 for every token (the busiest receives 51.0 to 51.2 times the mean load); every fourth token moved
  to one of 8 expert sets (ids 0-9, 502-511, 251-260, across a multiple of 64 or 128, in one 64- or 32-id block or
  448-511), each held by 32 or more tokens of every draw. `_hardtail`: the last 256 tokens' `grad_topk_weights` rows
  are 16 times larger.

## Comparison

- `grad_hidden_states`: `baseline_relative`, `k = 8`, `max_violation_fraction = 4e-5`. A row whose gradient sits on
  one or two experts carries an error that is one rounding of their `grad_logits` times their weight rows: where the
  baseline's rounding happens to be small, a correct implementation's error at the widest columns of the router weight
  exceeds `k` times the row's RMS. Correct implementations measured (logits, `grad_logits` and products in bfloat16 or
  float32, the softmax over all experts or the chosen 10, other sum orders) put at most 1.9e-5 of the elements past `k
  = 8` on every scored draw and 4570 more, half the fraction, at most 5.5 times the bound, their bias within 0.12 of
  the fallback allowance; 4e-5 admits less than one token row (2684 elements) at 16384 tokens.
- `grad_weight`: `sqnr`, `min_db: 31.5`. Rows of experts no token chose are exactly zero in the reference, where
  implementations that differentiate through the softmax over all 512 experts write float32 residues, and at small
  sizes many rows sum one or two tokens. The floor is 3.4 dB below the least accurate correct implementation over the
  same draws (against the reference rounded to bfloat16, as the evaluator): 34.90 dB, bfloat16 logits with float32
  `grad_logits` and products on a fresh 409-token `_collapsed` draw (the baseline's lowest: 34.96 dB on fresh draws,
  37.48 dB on the scored ones). Leaving out a last partial block of the token reduction fails both draws of 10239 (7
  tokens), 14335 (15), 16383 (31 to 255) and the `_hardtail` case (2 to 254).
