# LongCat-Flash routed and zero-computation experts, backward, one rank of 16-way expert parallelism (bf16, top-12)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `longcat_flash` (`meituan-longcat/LongCat-Flash-Chat` at
  `f0b8e8d7380330f450ca1fde4ec56823a514584c`: hidden 6144, 512 routed experts of width 2048, 256 identity
  zero-computation experts, top-12, `routed_scaling_factor` 6).
- Block: the experts `LongcatFlashExperts` (`src/transformers/models/longcat_flash/modeling_longcat_flash.py` lines
  158-204, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `LongcatFlashMoE` (lines
  208-226). In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `LongcatFlashMoE` holds 83.7% of the
  model's training floor, 75% of that in its backward. With all 512 experts `grad_w13` alone would hold 1.3e10
  elements, so the task is one rank of 16-way expert parallelism.

## Interface

- Inputs (T = `num_tokens`, 128 to 65536, the expert-parallel group's tokens): `hidden_states` and `grad_out`
  `[T, 6144]`, `w13 [32, 4096, 6144]` (`gate_up_proj`, gate rows first) and `w2 [32, 6144, 2048]` (`down_proj`),
  bfloat16; `topk_weights [T, 12]` float32 (scores times 6); `topk_ids [T, 12]` int32, the rank's local routing: 0-31
  its routed experts, 32-287 the zero-computation experts, 288 (`num_experts + num_zero_experts`, the declared
  `empty_id`) a slot routed to another rank, no pair of this rank; a token's other ids are distinct.
- Outputs: `grad_hidden_states`, `grad_w13`, `grad_w2` (bfloat16) and `grad_topk_weights` (float32). With
  `w = topk_weights[t, k]`, per routed pair (`e = topk_ids[t, k] < 32`, `[gate | up] = hidden_states[t] @ w13[e]^T`,
  `a = silu(gate) * up`) and per zero-computation pair:

```text
routed:  g = grad_out[t] @ w2[e] * w,  d = [g * up * silu'(gate) | g * silu(gate)]
         grad_hidden_states[t] += d @ w13[e];  grad_w13[e] += d^T hidden_states[t];  grad_w2[e] += w grad_out[t]^T a
         grad_topk_weights[t, k] = grad_out[t] . (a @ w2[e]^T)
zero:    grad_hidden_states[t] += w grad_out[t];  grad_topk_weights[t, k] = grad_out[t] . hidden_states[t]
```

- Off-rank slots get a zero `grad_topk_weights`, experts without rows zero weight gradients; nothing the forward saved
  is given. The rank computes every token's zero-computation pairs; combining the ranks' gradients is outside the
  operator.

## Reference

`reference.py` takes `torch.autograd.grad` through `LongcatFlashExperts.forward` (lines 180-204 of the class at
158-204) in float64, expert by expert; off-rank slots belong to no expert. Check: the pinned module (float64 on
MI355X, off-rank slots at weight 0, their `grad_topk_weights` left out) agrees with it to 1.6e-14 of each gradient's
largest element or better (`grad_topk_weights` exactly) on both draws of six cases (129 to 65536 tokens, stress
kinds among them).

## Baseline

`baseline/kernel.py` is the backward autograd takes through `LongcatFlashExperts.forward`, the pinned file's only
implementation of these experts. It recomputes the gate/up product, SiLU-and-mul and the down product
(`grad_topk_weights` needs it) with autograd's rounding points: bfloat16 GEMM outputs, the routing weight's products
in float32, weight gradients summed per expert in float32 and rounded once, a token's 12 row gradients added in
bfloat16 in decreasing id. No production kernel computes this backward: **the score is the speedup over this port.**
Its per-expert loop synchronizes with the host, so each product is one `torch.bmm` over blocks of expert-sorted rows,
padded for the most any routing needs (every slot on one of the rank's routed experts) whatever the routing: 34 to 67
rows per routed pair in timed default-router cases, 2.4 to 4.1 in `_onrank` ones. Times (the evaluator's amortized
cold-cache CUDA-graph timing, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 2053 `_onrank` | 1 x 4093 | 1 x 8192 | 2 x 6151 `_onrank` | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 11.81 | 15.70 | 26.18 | 26.92 | 37.35 | 59.13 | 79.36 | 94.71 | 152.26 |

## Workloads

`num_tokens` is the group's training micro-batch, batch x sequence length (sequence 128-8192) flattened, from
1 x 128 to 8 x 8192. 61 cases, all checked, 9 timed (the table):

- every residue modulo 32, every residue modulo 4 in each power-of-two bucket from 128 (the last ending at 65536)
  and an odd count in each; 143, 255, 1023; 4097 to 4099 and 61441 to 61443 (one to three past a multiple of every power
  of two to 4096); 65535; odd multiples of 16 to 4096 (160, 4112 to 12288) and of 64 to 2048 (63488 to 65472); 2079
  and 32799 (31 past a multiple of 2048); 29127/29128 and 43690/43691, where `[12 x tokens, 6144]` and
  `[12 x tokens, 4096]` buffers pass 2^31 elements; `_dense` 43690 and 61442, where a compact
  `[routed pairs, 6144]` buffer passes it in both and a `[routed pairs, 4096]` one in 61442 only;
- Inputs' stress kinds: `_collapsed` (297, 65536), `_onrank` (2053, 12302, 65280, 65535), `_dense` (43690, 61442),
  `_sparse` (1043, 65472), `_tails` (4160, 65408), `_masked` (2040, 5120, 32796), `_hardtail` (65535),
  `_tailexperts` (61441).

## Inputs

Drawn by `inputs.py`, synthetic, weights at the config's `initializer_range` 0.02; ranges over both draws of every
case.

- `hidden_states`: normal, per-channel scales `exp(0.25 z)`, unit mean square, plus a common component of norm 22;
  one token in 256 holds 16 times the median channel scale in 4 shared channels.
- `w13`, `w2`: standard deviation 0.02, except per expert: 10 units with gate rows 32 times larger, up rows and `w2`
  columns (ordinary in `_tails`) 32 times smaller, |gate| past 88.7 (112 or more routed values per draw); 20 units
  with gate rows 5 times larger, up rows 5 times smaller (4927 or more routed |gate| in 4 to 7).
- Routing: `LongcatFlashTopkRouter` in float64 over all 768 experts, logits of standard deviation about 2 within a
  token (the zero-computation experts' moved together: a token takes none to 12 of them); the rank holds experts
  0 to 31. Default router: per token 0.39 to 0.57 routed pairs on the rank from 4096 tokens up (up to 1.32
  below), 4.03 to 5.83 zero-computation pairs, 5.04 to 7.51 off-rank slots; 53.1% to 68.4% of the tokens without a
  routed pair on the rank; the busiest expert 1.37 to 3.0 times the mean load.
- In every case the last 32 tokens cycle through every routed slot on the rank, the router as drawn, 12
  zero-computation slots and 12 routed slots on the rank; earlier tokens 21 and 45 modulo 64 take 12 zero-computation
  slots and none. Up to four tail experts keep only pairs of weight 0.1 or more and the last 32 tokens', their row
  counts 1, 3, 31 and 255 modulo 256 (or 128 or 64 with fewer pairs).
- `_collapsed`: 4 of the rank's experts in nearly every token's top 12 (6.96 to 7.61 times the mean load). `_onrank`:
  other ranks' routed experts left out (but for tokens 45 modulo 64), the rank's routed logits raised by ln 16 (6.89
  to 7.29 routed pairs per token). `_dense`: 12 routed pairs for every token but 16 of the last 32. `_sparse`: 7
  experts never chosen. `_tailexperts`: the tail experts' tokens' `grad_out` x16.
- `grad_out`: rows scaled by `exp(0.5 z)`, root mean square 2^-20 (token-mean loss, below float16's normal range) or,
  with probability one half per draw, 2^-8 (token-sum loss: 56 of the 122 scored draws, 14 of the 32 from 32768
  tokens). `_hardtail`: the last 256 rows x16; `_masked`: the rows of the last `floor(T / 32)` tokens and of
  `floor(T / 64)` earlier tokens with a routed pair on the rank zero, as padded and loss-masked tokens' are.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k: 4` and `max_violation_fraction: 0.01`; `grad_w13`, `grad_w2`
and `grad_topk_weights` use `sqnr` (against the reference rounded to the output's dtype) with floors of 42.5, 43.5 and
45 dB (default: `baseline_relative`, `k: 2`, no violations).

- `grad_hidden_states` adds a token's routed and zero-computation row gradients alike. Bound: each element within 4
  times the larger of the baseline's error there and its row's error RMS (over the elements the reference or the
  baseline makes nonzero; the whole output's for rows both make zero, as all-off-rank and `_masked` rows) plus one
  output rounding, except at most 1% of the elements, which must stay within 16 times that; an unbiased mean error.
  Any nonzero row of the baseline's output set to zero exceeds 16 times it. Rule: implementations rounding at the
  baseline's, fewer or other points stay within it with their errors doubled (at most half of the admitted elements
  need more than `k`, none of the others more than `k / 2`), except bfloat16 sums of a token's 12 row gradients in
  slot order or largest weight first (up to 1.21e-2 of a draw's elements past `k / 2`, 8.8e-4 past `k`); float32 sums,
  a fused activation backward, the routing weight applied after the down product's input gradient and float32
  throughout need at most 3.3e-3 and 1.5e-5.
- `grad_w13` and `grad_w2` sum routed pairs over each expert's rows; `grad_topk_weights` holds a routed pair's
  product with the down product, a zero-computation pair's with the token's input (exact products summed in float32
  in the baseline), zero off-rank, under one SQNR whose noise the routed elements carry. Element-wise, correct
  implementations put elements of `grad_w13` and `grad_topk_weights` past 16 times any `k` up to 8, and more than a
  row of `grad_w2` past `k / 2` at `k = 8`. Rule: floors at least 3 dB below the least accurate correct
  implementation on every draw measured: 45.88 dB (`grad_w13`), 46.56 (`grad_w2`), 48.28 (`grad_topk_weights`).

Measured on both scored draws of every case and 124 other draws (128 to 65536 tokens). The baseline's SQNR on the
scored draws: 44.91 to 48.74, 46.65 to 47.85, 46.77 to 47.18 and 48.28 to 56.39 dB on the four outputs.
