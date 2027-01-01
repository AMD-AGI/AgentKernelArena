# Qwen3.5-397B-A17B routed experts, forward (bf16, 512 experts, top-10, hidden 4096, intermediate 1024)

## Census origin

- Subset `model`, model `qwen3_5_397b_a17b` (`Qwen/Qwen3.5-397B-A17B` at revision
  `8472618112abcbd45acbcdc58436aff4233c23f7`, `config.json` `text_config`: `hidden_size` 4096,
  `moe_intermediate_size` 1024, `num_experts` 512, `num_experts_per_tok` 10, `hidden_act` "silu"), phase `train`,
  direction `forward`.
- Block: the routed experts `Qwen3_5MoeExperts` of `Qwen3_5MoeSparseMoeBlock` (all 60 layers): 38.1% of the model's
  training floor in the Census v2 inventory (MI355X, batch 1 x 4093 tokens; 67.5% of it in the backward), the whole
  MoE block 39.8%. The router's top-10 choice can flip under rounding, so it is its own task; the shared expert is a
  dense gated MLP.

## Interface

- Inputs (T = `num_tokens`): `hidden_states [T, 4096]`, `w13 [512, 2048, 4096]` (Transformers' `gate_up_proj`, gate
  rows first) and `w2 [512, 4096, 1024]` (`down_proj`), all bfloat16; `topk_weights [T, 10]` float32 (summing to one
  per token) and `topk_ids [T, 10]` int32 (a token's 10 ids are distinct).
- Output: `out [T, 4096]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
a           = silu(gate) * up
out[t]      = sum over k of topk_weights[t, k] * (a @ w2[e]^T)
```

- In the bfloat16 model `Qwen3_5MoeTopKRouter` hands the experts bfloat16 weights; the operator takes them in float32,
  as `fused_moe` does.

## Reference

`reference.py` is `Qwen3_5MoeExperts.forward` (`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` lines
843-867 of the class at 831-867, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64,
per expert, nothing rounded. Check: Transformers' own module (eager, float64, MI355X) returned exactly its output on
both draws of the 128-, 129-, 132-, 997-, 3001-, 4093- and 49138-token cases.

## Baseline

The baseline is AITER's Triton MoE (`ROCm/aiter` at `652f2d4b768239aefd515c929e84817681ff598d`,
`aiter/ops/triton/moe`, unquantized path; see `task.yaml`): a Triton counting sort of the (token, slot) pairs by expert,
each expert's run padded to the tile height; the grouped gate/up GEMM with SiLU-and-multiply in its epilogue (the gate
and up products rounded to bfloat16, SiLU and the product in float32, rounded once); the grouped down GEMM times the
routing weight in float32, rounded to bfloat16 per pair; and the sum of a token's 10 rows in float32, rounded once.
Its tile configuration comes from AITER's tuned gfx950 bfloat16 table by token count: 64 x 64 x 64 tiles below 256
tokens, 128 x 128 x 128 below 1024 and 256 x 256 x 64 from 1024 on. The score is the speedup over this kernel.

`pytorch_baseline/kernel.py` ports Transformers' default experts implementation, `grouped_mm_experts_forward`
(`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and `_default_apply_gate` at
568-579), at its rounding points: products and SiLU-and-mul in bfloat16, float32 routing weights and row sum, rounded
once. No pinned experts implementation can be captured in a CUDA graph on every case (the eager loop synchronizes with
the host, `torch._grouped_mm` copies its offsets to the host on ROCm, `batched_mm` gathers 25.2 MB of weights per
pair), so each grouped product is one `torch.bmm` over the expert-sorted rows padded to whole blocks, a block count
fixed by the shapes; copying one expert's weights per block, its time is not the module's. It is timed beside the
baseline and does not set the score.

Measured on MI355X (the evaluator's baseline performance action, amortized cold-cache CUDA-graph timing):

| Tokens | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 3.32 | 2.37 | 3.32 | 3.71 | 4.70 | 7.07 | 12.67 |
| PyTorch baseline (ms) | 7.96 | 9.31 | 11.17 | 12.44 | 15.17 | 20.39 | 29.61 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the experts act
on each token alone; the axis runs from 1 x 128 to 6 x 8192 = 49152 tokens. Seven timed cases: 1 x 128, 1 x 512,
1 x 2048, the inventory point 1 x 4093, 1 x 8192, 2 x 8192 and 4 x 8192 (32768 tokens, the largest timed). 45 more
cases are correctness-only, up to the axis maximum (the largest checked). Across all 52 cases:

- every residue of the token count modulo 16 at 4093 tokens or fewer, every residue modulo 4 in each power-of-two
  bucket from 1024 up (the last ending at 49152) and an odd count in every bucket from 128; odd multiples of 4, 8, 16,
  32, 64, 128, 256 and 512;
- 143, 159, 191 and 255 (one short of a multiple of 16, 32, 64 and 256); one-token tails past 128, 1024 and 8192;
  2079 and 26655 (31 past a multiple of 2048); in each factor-of-4 span of the timed sizes, a count whose remainder
  exceeds half a 128- and a 256-token tile; 49138, 50 past a multiple of 64, just below the axis maximum;
- each of the baseline's token-count bands (128-255, 256-1023, 1024 and up) holds every residue modulo 8 below 4096
  tokens, sizes at its edges (128, 255, 257, 1023, 1025) and a `_collapsed` case (132, 409, 49152); `_peaked` at 997
  and 40949, `_sparse` at 3001 and 32749, `_tails` at 49138 (see Inputs).

## Inputs

All drawn by `inputs.py` (synthetic weights, no trained statistics); figures are over all 104 scored draws, in
float64 from the bfloat16 inputs.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square (largest value outside the massive channel 29.5 to 58.75
  per draw). One token in 1024 (at least one) is a massive token holding +-64 in a massive channel, which ordinary
  tokens hold at a sixteenth of the median scale.
- `w13`, `w2`: normal with standard deviation 1/sqrt(4096) and 1/sqrt(1024). Per expert, 4 units have gate rows 32
  times larger and `w2` columns 8 times smaller, so gates pass 88.7 (where `exp` overflows float32) on at least 34
  routed elements of every draw; a super-weight unit holds +-5 in the massive channel of its gate and up rows (its
  `w2` column 2048 times smaller), and the expert in the first massive token's first slot gets a super gate of the
  token's sign, so that every draw has activations past float16's 65504 (at least 3 per draw, the largest 1.02e5 to
  1.04e5; largest |gate| 320.1 to 324.3). `out` has an RMS of 0.297 to 0.454.
- `topk_ids`, `topk_weights`: `Qwen3_5MoeTopKRouter`'s computation in float64 on the generated hidden states (the
  router reads no massive channel): softmax over the 512 logits, the top 10 (largest first), renormalized. Router rows
  are normal with standard deviation 2/sqrt(4096), scaled by `exp(0.2 z)` per expert. Default router: mean top and
  10th weights 0.365 to 0.446 and 0.026 to 0.034, 1.6% to 8.0% of the weights below 0.01; from 1000 tokens up the
  busiest expert takes 8.9% to 16.3% of the tokens (4.5 to 8.4 times the mean load); 135 to 155 experts get no row at
  128 and 129 tokens.
- `_collapsed`: a shared component of norm 20 along a random direction `u` in every token, and 4 experts' router
  rows `0.35 u` plus a quarter of their random row; each of the 4 is in 97.9% to 100% of the tokens' top 10 (the
  busiest 50.9 to 51.2 times the mean load).
- `_peaked`: router rows twice as large; mean top and 10th weights 0.627 to 0.649 and 0.0072 to 0.0079, 37% to 40% of
  the weights below 0.01, the smallest 1.37e-11.
- `_sparse`: 16 experts (0-3, 508-511 and a random run of 8) have zero router rows and get no row.
- `_tails`: after the default router, without a random number: experts 0, 1, 252-255, 510 and 511 give all their
  slots, and every other expert e (but the sinks) the slots past 1, 1, 1, 3, 31, 127 or 255 rows beyond a multiple of
  256 (by e mod 7), evenly spaced over its slots in token order, with their weights, to 8 sink experts (2-5,
  506-509), each slot to the first sink its token does not use.

## Comparison

`out` uses `tolerance` with `atol: 0.04` and `rtol: 0.03125` (2^-5) and no violation: every element within 0.04 +
(2^-5 + 2^-8)|y| of the reference `y`, whose values reach up to 8.52 (RMS 0.297 to 0.454). The default
`baseline_relative` does not fit: the baseline sums a token's 10 weighted rows in float32, and correct implementations
that sum them in bfloat16 (Transformers' eager loop does, in expert order; kernels in slot order, its reverse or
atomics' order) exceed `k = 8` times its local error on up to 1.3e-4 of the elements, more than a fraction that keeps
whole wrong token rows out at the largest cases admits, and a whole-output SQNR dilutes one row's error with the token
count. A fixed per-element tolerance holds at every size alike. Rule: the largest error of every correct
implementation measured stays within 0.8 of the bound. Those implementations round the gate/up product, the
activation, the down product and each weighted row at the module's points, the baseline's or nowhere, with float32 or
bfloat16 routing weights, and sum in float32 or in bfloat16 in each of those orders. Over the 104 scored and 1275
fresh draws (128 to 49152 tokens) the largest is 0.68 of the bound (bfloat16 routing weights and the eager loop's
bfloat16 sum in expert order); on the scored draws the baseline's largest is 0.51 of it and the PyTorch baseline's
0.52.
