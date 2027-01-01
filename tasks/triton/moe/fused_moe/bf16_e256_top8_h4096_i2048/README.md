# MiMo-V2-Flash routed experts, forward (bf16, 256 experts, top-8, hidden 4096, intermediate 2048)

## Census origin

- Subset `model`, model `mimo_v2_flash` (`XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d`, `config.json`: `hidden_size` 4096, `moe_intermediate_size` 2048,
  `n_routed_experts` 256, `num_experts_per_tok` 8, `hidden_act` "silu", `norm_topk_prob` true,
  `routed_scaling_factor` null, which `MiMoV2FlashConfig` makes 1.0), phase `train`, direction `forward`.
- Block: the routed experts `MiMoV2FlashExperts` of `MiMoV2FlashMoE` (47 of the 48 layers; no shared expert): 38.8%
  of the model's training floor in the Census v2 inventory (MI355X, batch 1 x 4093 tokens; 68.4% of it in the
  backward), the whole MoE block 40.1%. The router's top-8 choice can flip under rounding, so it is its own task.

## Interface

- Inputs (T = `num_tokens`, 128 to 65536): `hidden_states [T, 4096]`, `w13 [256, 4096, 4096]` (Transformers'
  `gate_up_proj`, gate rows first) and `w2 [256, 4096, 2048]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32
  (the float32 router's renormalized scores, summing to one, largest first) and `topk_ids [T, 8]` int32 (distinct
  per token).
- Output: `out [T, 4096]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e]^T)
```

## Reference

`reference.py` is `MiMoV2FlashExperts.forward` (`src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py`
lines 183-207 of the class at 170-207, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in
float64, expert by expert; nothing is rounded. Check: Transformers' own module (eager, float64, MI355X) returned
exactly its output on both draws of six cases from 129 to 65536 tokens (collapsed, sparse, tails).

## Baseline

The baseline is AITER's Triton MoE (`ROCm/aiter` at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/moe`, unquantized path; files and changes in `task.yaml`): a Triton counting sort of the (token,
slot) pairs by expert, each expert's run padded to the tile height; the grouped gate/up GEMM with SiLU-and-multiply in
its epilogue (the gate and up products rounded to bfloat16, SiLU and the product in float32, rounded once); the
grouped down GEMM times the routing weight in float32, rounded to bfloat16 per pair; and the sum of a token's 8 rows
in float32, rounded once. AITER's tuned gfx950 bfloat16 table picks the tile by token count: 64 x 64 x 64 below 256
tokens, 128 x 128 x 128 below 1024 and 256 x 256 x 64 from 1024. Its `[T, 8, 4096]` slot buffer uses 32-bit offsets,
which hold 65536 tokens at most. The score is the speedup over this kernel.

`pytorch_baseline/kernel.py` ports Transformers' default experts implementation, `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate` at
568-579), at its rounding points: products, SiLU and the product in bfloat16, float32 routing weights and row sum,
rounded once. No pinned experts implementation captures as a CUDA graph on every case (the eager loop synchronizes
with the host, `torch._grouped_mm` copies its offsets to the host on ROCm, `batched_mm` gathers 50.3 MB of weights per
pair), so each grouped product is one `torch.bmm` over the expert-sorted rows padded to whole blocks; copying one
expert's weights per block, its time is not the module's. It is timed beside the baseline and does not set the
score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 4.24 | 2.50 | 3.43 | 3.87 | 5.41 | 8.97 | 16.86 |
| PyTorch baseline (ms) | 8.01 | 9.61 | 11.35 | 13.62 | 18.09 | 23.95 | 36.92 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts act
on each token alone: 1 x 128 to 8 x 8192 = 65536 tokens. Seven timed cases (the table; 4 x 8192 the largest), 47
correctness-only ones up to 8 x 8192 with a collapsed router (the largest checked). Across all 54 cases:

- every residue of the token count modulo 32; every residue modulo 4 in each power-of-two bucket from 128 (the last
  ending at 65536), so in each tile band of the baseline; odd multiples of 16 to 512 above 4096;
- 143, 159, 191, 255; one past 128, 512, 1024, 4096 and 8192; 1, 2 and 3 past a multiple of 4096 (so of 512,
  1024 and 2048) at 4097, 8194, 12291 and at 61441, 57346, 53251, and past 512 to 2048 at 513, 1026, 2051; 49157
  (16389 past 32768); 65517 just below the maximum; in each factor-of-4 span of the timed sizes a count more than
  half a 256-token tile past a multiple of 256;
- stress cases (see Inputs): `_collapsed` at 159, 300, 2738 and 65536, `_peaked` at 255, 1003 and 49157, `_sparse`
  at 191, 410, 3001 and 36892 (each kind in every tile band), `_tails` at 20519 and 65517.

## Inputs

All drawn by `inputs.py` (synthetic weights, no trained statistics); figures are over all 108 scored draws.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a component of norm 24 along a direction `m` every
  token shares. One token in 1024 (at least one) holds +-64 in a massive channel (a quarter of the median scale in
  the others).
- `w13`, `w2`: normal with standard deviation 1/sqrt(4096) and 1/sqrt(2048). Per expert, 8 units have gate rows 32
  times larger (`w2` columns 8 times smaller), so gates pass 88.7, where `exp` overflows float32 (83 to 42876 routed
  elements per draw, the largest |gate| 320.5 to 324.5); 16 units have gate rows 5 times larger (`w2` columns halved),
  over SiLU's near tails; a super-weight unit holds +-5 in the massive channel of its gate and up rows (`w2` column 512
  times smaller). The expert in the first massive token's first slot gets a super gate of the token's sign, so every
  draw has activations past float16's 65504 (2 to 289 per draw, the largest 1.023e5 to 1.040e5).
- `topk_ids`, `topk_weights`: `MiMoV2FlashTopkRouter`'s computation in float64 on the hidden states: sigmoid scores of
  the 256 logits, the top 8 of score plus correction bias (standard deviation 0.01), their scores renormalized, largest
  first. Router rows: normal, standard deviation 2/sqrt(4096), orthogonal to `m`, scaled by `exp(0.1 z)` per expert,
  plus `-(4/24) m` (logits of mean about -4, standard deviation about 2). Default router: mean first and eighth weights 0.169 to 0.175 and 0.091 to 0.095
  (median ratio 1.77 to 1.89), the busiest expert 2.24 to 4.70 times the mean load, 8 to 17 experts without a row at
  128 and 129 tokens.
- `_collapsed`: 4 experts' router rows `(6/24) m` plus a quarter of their random row (logits about 6); each is in
  every token's top 8 on every scored draw. `_peaked`: logits of mean about -11.5 and standard deviation about 5
  (mean first and eighth weights 0.265 to 0.278 and 0.038 to 0.042, the smallest below 5e-13). `_sparse`: 16 experts
  (0-3, 252-255 and a random run of 8) take a correction bias of -1 and get no row.
- `_tails` (no random number drawn): experts 0, 1, 126-129, 254 and 255 give all their slots, every other expert e
  but the sinks those past 1, 1, 2, 3, 31, 127 or 255 rows beyond a multiple of 256 (by e mod 7), evenly spaced in
  token order, with their weights, to 8 sink experts (2-5, 250-253), each to the first sink its token does not use.

## Comparison

`out` uses `tolerance` with `atol: 0.1` and `rtol: 0.03125` (2^-5) and no violation: every element within 0.1 + (2^-5 +
2^-8)|y| of the reference `y` (RMS 0.267 to 0.327 per draw, values within +-7.33). The default `baseline_relative` does
not fit: the baseline sums a token's 8 weighted rows in float32, and correct implementations that add them in bfloat16
(Transformers' eager loop, in expert order; kernels in slot order or its reverse) put up to 1.6e-5 of a draw's elements
past `k = 8` times the baseline's local error, 4.3e-3 with their errors doubled, more than a fraction that keeps one
wrong token row out at 65536 tokens admits (1/65536); a whole-output SQNR dilutes one row's error with the token count.
A fixed per-element tolerance holds at every size alike: every token row of every scored draw, left zero or scaled by
0.8, fails it. Its relative term, 2^-5, is about what seven bfloat16 roundings of a token's running sum reach at most (7
x 2^-8); 2^-6 or 2^-4 would move the `atol` correct implementations need by 1.2% and 2.4% only, since their largest
errors sit where partial sums exceed the result.

Rule: every correct implementation measured stays within the bound with its errors doubled. They round the gate/up
product, the activation, the down product and each weighted row at the module's points, the baseline's or nowhere, and
sum a token's rows in float32 or in bfloat16 in slot order, its reverse or expert order. Over the 108 scored and 2906
fresh draws (128 to 65536 tokens), twice their errors need an `atol` of 0.0982 at most (a bfloat16 sum in slot order,
4097 tokens); the baseline's own errors need 0.027 at most, and its SQNR against the reference rounded to bfloat16 is
47.2 to 48.0 dB on the scored draws.
