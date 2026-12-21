# GPT-OSS-120B routed experts, backward (bf16, one rank of 2-way expert parallelism: 64 of 128 experts)

## Census origin

- Subset `model`, model `gpt_oss_120b` (`openai/gpt-oss-120b` at revision
  `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`; `swiglu_limit` 7.0, `swiglu_alpha` 1.702 by `GptOssConfig`'s default),
  phase `train`, direction `backward`.
- Block: `GptOssExperts` (`src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 68-114 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), for one rank of 2-way expert parallelism
  holding the layer's experts 0 to 63. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens)
  `GptOssExperts` holds 27.05% of the model's training floor, 65.5% of that in its backward. The router is its own
  task (its top-4 choice can flip under rounding); its decisions are inputs here.

## Interface

- Inputs (T = `num_tokens`, 128 to 65536), bfloat16: `hidden_states [T, 2880]`, `gate_up_proj [64, 2880, 5760]`
  (input-major; even columns gate, odd columns up), `gate_up_proj_bias [64, 5760]`, `down_proj [64, 2880, 2880]`,
  `down_proj_bias [64, 2880]`, `grad_out [T, 2880]`; `topk_weights [T, 4]` float32 and `topk_ids [T, 4]` int32, the
  rank's local routing, where a slot whose expert is on the other rank has the id 64 (`num_experts`, the `empty_id`).
- Outputs: the gradients of the five bfloat16 inputs other than `grad_out` (their shapes, bfloat16) and
  `grad_topk_weights [T, 4]` (float32); no mutable state. Per on-rank slot (`e = topk_ids[t, k] < 64`,
  `w = topk_weights[t, k]`), with the forward's `g = hidden_states[t] @ gate_up_proj[e] + gate_up_proj_bias[e]`:

```text
gate, up = g[0::2], g[1::2];  gc = min(gate, 7);  uc = clamp(up, -7, 7);  s = sigmoid(1.702 gc)
a = (uc + 1) gc s;  y = a @ down_proj[e] + down_proj_bias[e]       (forward: out[t] += w y)
grad_topk_weights[t, k] = grad_out[t] . y;  d = w grad_out[t];  da = d @ down_proj[e]^T
grad_down_proj[e] += a^T d;  grad_down_proj_bias[e] += d
d_up = da gc s where -7 <= up <= 7, else 0;  d_gate = da (uc + 1)(s + 1.702 gc s (1 - s)) where gate <= 7, else 0
dg = [d_gate, d_up] interleaved as g;  grad_gate_up_proj[e] += hidden_states[t]^T dg;  grad_gate_up_proj_bias[e] += dg
grad_hidden_states[t] += dg @ gate_up_proj[e]^T
```

- An off-rank slot contributes nothing (its `grad_topk_weights` is 0); an expert without rows gets zero gradients.
  Nothing the forward saved is given. `topk_weights` are float32, as in every `fused_moe` operator.

## Reference

`reference.py` takes `torch.autograd.grad` through `GptOssExperts.forward` (lines 90-114, `_apply_gate` at 82-88) in
float64, one expert and at most 32768 rows at a time; nothing is rounded. Check: Transformers' `GptOssExperts` (eager,
64 experts, float64 on MI355X, off-rank slots given a zero weight) with `.backward(grad_out)` agreed with it to 3.6e-15
of each gradient's largest value on both draws of six cases of 128 to 4093 tokens.

## Baseline

`baseline/kernel.py` is the backward autograd takes through `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, `_grouped_linear` at 386-421), Transformers' default experts
implementation, with `GptOssExperts`' layout and `_apply_gate` and its expert-parallel path (lines 467-470, 486-517).
It recomputes `g` and `y`, which the backward reads, with autograd's rounding points: bfloat16 GEMM outputs and bias
adds, `_apply_gate`'s bfloat16 backward, the routing-weight product in float32, each weight gradient one float32
per-expert product rounded once, a token's `grad_hidden_states` rows summed in bfloat16. Each bias gradient is the
float32 sum of its expert's rows rounded once (upstream's per-row bias gather sums them one by one in bfloat16).

No production kernel in this repository computes this backward, so **the score is the speedup over this port**. It is
not the Transformers module: `torch._grouped_mm` with offsets cannot be captured in a CUDA graph on ROCm, so each
grouped product is one `torch.bmm` over expert-sorted rows padded to whole blocks of 64 to 1024 rows, copying one
expert's weights per block (its time is not Transformers' speed). Baseline times (amortized cold-cache CUDA graphs,
MI355X):

| Case | 1 x 128 | 1 x 512 | 1 x 2048 | 3 x 1024 `_onrank` | 1 x 4093 | 1 x 8192 | 4 x 4096 | 5 x 4096 `_onrank` | 8 x 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 14.36 | 17.08 | 23.51 | 27.03 | 32.25 | 39.73 | 58.30 | 56.99 | 80.97 |

## Workloads

`num_tokens` is a training micro-batch (batch x sequence 128-8192) flattened, 1 x 128 to 8 x 8192. A rank gets about 2
of a token's 4 slots (about 2T pairs, one rank of a 2-way group routing T tokens); `_onrank` cases put all 4T on it.
Nine of the 44 cases are timed (the table); 35 are correctness-only, up to the axis maximum. They hold every residue
of T modulo 16, every residue modulo 4 in each power-of-two bucket from 1024 up, an odd T in every bucket, an odd
multiple of each power of two from 16 to 65536, 143, 159, 191, 255, tails past half a 128- and a 256-token tile,
one-token tails past 128, 1024 and 8192, and 2079 and 63519. Suffix-keyed structures (see Inputs): `_collapsed` (2734,
65536), `_onrank` (3072, 20480, 63519), `_idle` (1000, 36870), `_masked` (8186, 40955), `_hardtail` (65535).

## Inputs

All drawn by `inputs.py`. Weights and biases follow per-tensor statistics of the trained checkpoint (no weight values
in the task); hidden states and `grad_out` are synthetic. Figures are per scored draw, pre-activations in float64
over on-rank pairs.

- `hidden_states`: normal, per-channel scales `exp(0.5 z)`, 4 outlier channels at 10x the median, unit mean square;
  largest |value| 22.25 to 41.25. Spikes: max(4, T // 64) tokens with an on-rank slot gain a component,
  orthogonal to every router row, setting one gate of their first on-rank expert to -60 to -150 (3 in 4) or 20 to 100:
  1 to 782 gates per draw lie below -52, where `exp(-1.702 gate)` overflows float32; largest |gate| 75.58 to 150.03.
- Clamp margin: no gate or up pre-activation of an on-rank pair lies within 0.0625 of 7 or -7. Each token is moved,
  orthogonally to the router rows, along the weight columns of its values within 0.08 of a clamp to 0.11 from it,
  then rounded and re-routed, until none is within 0.0625.
- `gate_up_proj`: pre-activation standard deviations `2.5 exp(0.35 z)` (gate) and `4.5 exp(0.25 z)` (up) per column;
  bias normal, mean -0.3, standard deviation 0.4. 1.02% to 1.28% of the gates exceed 7 and 13.5% to 15.4% of the up
  values lie outside [-7, 7]. `down_proj`: standard deviation `0.03 exp(0.2 z)` per unit; its bias 0.16, 6 shared
  channels at 6 times that.
- Routing: `GptOssTopKRouter` in float64 over all 128 experts (rows of norm `1.3 exp(0.1 z)`, bias 0.15);
  experts 64-127 become id 64. Outside `_onrank` and `_collapsed` 45.5% to 55.1% of the slots are on the
  rank and 2.3% to 8.6% of the tokens have none; outside `_collapsed` the busiest expert takes 1.76 to 3.45 times the
  mean load, and up to 7 experts get no row at 128 to 297 tokens.
- `_onrank`: the other rank's router bias minus 1e4. `_collapsed`: one of the rank's experts is in 75.3% to 86.7% of
  the tokens' top 4. `_idle`: three of the rank's experts get no rows.
- `grad_out`: normal, rows scaled by `exp(0.5 z)`, root mean square 2^-20 (below float16's normal range), times 2^12
  on a fair coin (41 of 88 scored draws, 9 of 24 from 16384 tokens up). `_masked` zeroes the rows of the last
  max(16, T // 32) tokens and of max(8, T // 64) earlier tokens with an on-rank slot. `_hardtail` sets each on-rank
  expert's row count to a known remainder modulo 256 (1, 2, 3, 5, 7, 15, 31, ..., 255; earlier rows move off-rank)
  and multiplies the last 128 tokens' rows by 32 (60.8% and 67.1% of `grad_out`'s energy).

## Comparison

The gradient of `g` jumps at the clamps, and each implementation decides a clamp on its own rounding of `g`. The
inputs' clamp margin, 0.0625, exceeds the largest error of `g` rounded to bfloat16 twice (product, then bias add), so
such implementations decide every clamp as the exact values do. Every bound departs from the default
(`baseline_relative`, `k: 2`):

- `grad_gate_up_proj`, `grad_gate_up_proj_bias`, `grad_down_proj`: `sqnr`, `min_db` 42, 42 and 43. At small T an
  expert sums a few rows, so an element's error is one or two rounding samples.
- `grad_hidden_states`: `sqnr`, 41.5. A token's row sums its 1-4 pairs' rows, in bfloat16 in the module; other orders
  and precisions need `k` up to 6.8 on single elements of large cases.
- `grad_topk_weights`: `sqnr`, 40. Its rows of 4 pool the output's error RMS, which a few large rows set.
- `grad_down_proj_bias`: `baseline_relative`, `k: 3`, so that correct implementations' errors stay within it when
  doubled.

Rule: each `sqnr` floor lies at least 3 dB below the least accurate correct implementation on every draw measured
(88 scored, 833 named fresh draws of 128 to 65536 tokens, 650 of them of 128 to 191). These round where the module
does, at fewer or other points: the module's rounding, float32 gate epilogues on the bfloat16 product, a float32
product-and-bias epilogue rounded once, float32 throughout, other summation orders. The least accurate read
44.69, 45.48, 45.47, 46.66 and 43.49 dB on `grad_hidden_states`, `grad_gate_up_proj`, its bias, `grad_down_proj` and
`grad_topk_weights`; in `grad_down_proj_bias` their largest error beyond the output rounding is 1.0459 times the
larger of the baseline's error and its row's error RMS. SQNR is taken against the reference rounded to the output
dtype. Transformers' grouped-GEMM module itself sums bias-gradient rows in bfloat16 and fails `grad_down_proj_bias` on
both draws of every case measured from 512 tokens up (512, 4093, 16384, 65536), so it is not in the set.
