# Qwen3-Next-80B-A3B routed experts, forward (bf16, 512 experts, top-10, hidden 2048, intermediate 512)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_next_80b_a3b`: `Qwen/Qwen3-Next-80B-A3B-Instruct`
  at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, whose `config.json` gives `hidden_size` 2048,
  `moe_intermediate_size` 512, `num_experts` 512, `num_experts_per_tok` 10, `norm_topk_prob` true and `hidden_act`
  "silu"; every one of its 48 decoder layers has an MoE block.
- Block: the routed experts `Qwen3NextExperts` (`model.layers.*.mlp.experts`,
  `src/transformers/models/qwen3_next/modeling_qwen3_next.py` lines 788-825 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) of `Qwen3NextSparseMoeBlock`. In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) the routed experts hold 28.7% of the model's training floor, 68% of it in the
  backward, so this forward is 9.2%.
- The router's top-10 choice can flip under rounding, so it is its own task; this one takes its decisions as inputs.

## Interface

- Inputs (T = `num_tokens`): `hidden_states [T, 2048]`, `w13 [512, 1024, 2048]` (`gate_up_proj`, gate rows first),
  `w2 [512, 2048, 512]` (`down_proj`), all bfloat16; `topk_weights [T, 10]` float32 and `topk_ids [T, 10]` int32 (a
  token's 10 ids are distinct and its 10 weights, largest first, sum to one).
- Output: `out [T, 2048]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
a           = silu(gate) * up
out[t]      = sum over k of topk_weights[t, k] * (a @ w2[e]^T)
```

- In the bfloat16 model the router hands the experts bfloat16 weights; the operator takes them in float32, as every
  `fused_moe` scenario does. How a kernel computes the function is free: sorted or padded grouped GEMMs, fused or
  separate stages, any accumulation order.

## Reference

`reference.py` is `Qwen3NextExperts.forward` (lines 801-825) in float64: per expert, its tokens' gate/up product, SiLU,
the down product and the routing weight, added into a float64 output; nothing is rounded. Check: Transformers' own
`Qwen3NextExperts` (eager, run in float64 on MI355X with the task's weights) returned exactly its output on both draws
of the 128-, 212- (collapsed), 1033-, 4093- and 65535-token (set row counts) cases.

## Baseline

`baseline/` is AITER's Triton MoE path (ROCm/aiter, MIT), vendored with the changes `task.yaml` lists: a four-stage
Triton sort of the token-expert pairs by expert, padded to the GEMM tile height; the gate/up grouped GEMM with
`silu(gate) * up` in its epilogue (float32 accumulation, the gate/up product rounded to bfloat16, the activation
computed in float32 and rounded once); the down grouped GEMM times the routing weight, written per pair in bfloat16;
and the sum of each token's 10 rows in float32, rounded once. The tile configuration is AITER's gfx950 bfloat16 table,
chosen by token count (64-row tiles below 256 tokens, 128 below 1024, 256 from 1024). **The score is the speedup over
this kernel.**

`pytorch_baseline/kernel.py` ports the experts implementation Transformers selects by default,
`grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at
386-421 and `_default_apply_gate` at 568-579), with upstream's rounding points (bfloat16 products and SiLU-and-mul,
float32 routing weights and sum). None of Transformers' pinned experts paths can be captured as a CUDA graph on every
case in the scoring image: the eager loop synchronizes with the host, `torch._grouped_mm` with an offsets tensor copies
them to the host on ROCm, and `batched_mm` gathers 6.3 MB of weights per token-expert pair. The port replaces each
grouped product with one `torch.bmm` over blocks of the expert-sorted rows, every expert padded to whole blocks, the
block count fixed by the shapes.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `num_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 1.06 | 0.799 | 1.05 | 1.20 | 1.51 | 2.29 | 3.98 |
| `pytorch_baseline` (ms) | 2.06 | 2.39 | 3.03 | 3.70 | 4.51 | 6.84 | 10.0 |

## Workloads

`num_tokens` is a training micro-batch on one device, batch x sequence length flattened (sequence 128-8192), from 128
to 65536 tokens; the experts treat every token alone. The 52 cases:

- Seven performance cases, 128, 512, 2048, 4093 (the inventory point, batch 1 x 4093), 8192, 16384 and 32768 tokens,
  which are also checked; the largest checked case is the axis maximum, 65536.
- Across all cases: every residue of the token count modulo 32; every residue modulo 4 in each of the baseline's tile
  bands (128-255, 256-1023 and 1024 up) and in each power-of-two range from 1024 up; an odd count in every
  power-of-two range, odd multiples of 16 to 512, one short of 144, 160, 192 and 256, one past 128, 4096 and 8192,
  tails past half a 128- and a 256-token tile, 31 past a multiple of 2048 (2079, 34847), and near the axis maximum
  65281, 65283 and 65535 tokens (a last block of 1, 3 and B - 1 tokens for every block B of 4 to 256 tokens).
- Router stresses: a collapsed router (212 tokens and the axis maximum), a more confident one (`_peaked`, 997 and
  40992 tokens), 16 experts that receive no row (`_sparse`, 236 and 36880) and set per-expert row counts
  (`_blocktail`, 16387 and 65535: 8 experts without rows, the others 256 q + r rows with r cycling over 1, 255, 127,
  63, 31, 2, 3, 7, 15, 129, 65, 33 and 17, so that for every block of 16 to 256 rows many experts' last block holds
  1 row, a few rows or one row short of full).

## Inputs

All drawn by `inputs.py`; weights and activations are synthetic (no checkpoint values).

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 16 every token shares. One
  token in 1024 (at least one) holds +-45.25 in one channel; each expert has a unit whose gate and up rows read that
  channel with weight +-7 (its `w2` column 2048 times smaller), so that token's activation passes float16's range
  (99931 to 102080 at most per scored draw, in float64 from the bfloat16 inputs).
- `w13`, `w2`: normal with standard deviation 1/sqrt(fan-in), except per expert 2 units whose gate rows are 32 times
  larger (on every scored draw some |gate| pass 88.7, where `exp(|gate|)` overflows float32) and 4 units whose gate
  rows are 5 times larger (gates over SiLU's near tails), their `w2` columns 8 and 2 times smaller.
- `topk_ids`, `topk_weights`: `Qwen3NextTopKRouter` in float64 on the generated hidden states (softmax over the 512
  logits, the top 10, renormalized to sum to one, largest first) over a synthetic router with rows of standard
  deviation 2/sqrt(2048) times `exp(0.2 z)` per expert. Without a stress the busiest expert receives 9.1% to 19.8% of
  the tokens (the mean is 1.95%). `_collapsed` adds a shared component of norm 14 to every token and points 4
  experts' router rows along it: each is in 96.2% to 99.5% of the tokens' top 10. `_peaked` doubles the router's
  scale (the smallest weight per scored draw 2.2e-10 to 2.7e-7). `_sparse` gives 16 experts zero router rows.
  `_blocktail` deals the set row counts to the tokens in turn and shuffles the tokens; each token's weights are the
  softmax of the router's logits over its 10 experts.

## Comparison

`out` uses `tolerance` with `atol: 0.1` and `rtol: 0.03125` (2^-5) and no violation: every element within
0.1 + (2^-5 + 2^-8)|y| of the reference `y` (on the scored draws RMS 0.35 to 0.54, values up to 11.3). The
default `baseline_relative` does not fit: the baseline sums a token's 10 weighted rows in float32, and correct
implementations that round each row and add a token's rows in bfloat16 (Transformers' eager loop does, in expert
order) put single elements of the scored draws at up to 20 times the baseline's error there (or its row's RMS,
whichever is larger) where the default allows 2. A whole-output SQNR averages one token row's error over all rows;
a per-element bound holds every row to the same limit at every token count. Rule: every correct implementation
measured stays within the bound with its errors doubled. The implementations measured round at the module's points,
at the baseline's or nowhere, take the routing weights in float32 or in bfloat16, and sum a token's rows in float32
or in bfloat16 in slot order, its reverse, by magnitude or in expert order; over the 104 scored and 2008 fresh draws
(128 to 65536 tokens), twice the error of every one stays within 0.094 + (2^-5 + 2^-8)|y| (the largest: rows summed
in bfloat16 in slot order, on a fresh 65536-token collapsed draw). On the scored draws the baseline's largest error
is 0.33 of the bound.
