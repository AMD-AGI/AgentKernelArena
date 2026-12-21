# Routed experts of Qwen3-30B-A3B and Qwen3-Omni-30B-A3B, forward (bf16, 128 experts, top-8, hidden 2048, intermediate 768)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at
  `26291f793822fb6be9555850f06dfe95f2d7e695`, its thinker's `text_config`). Both `config.json` give `hidden_size` 2048,
  `moe_intermediate_size` 768, `num_experts` 128, `num_experts_per_tok` 8, `norm_topk_prob` true and `hidden_act`
  "silu"; every one of their 48 decoder layers has an MoE block without a shared expert.
- Block: the routed experts `Qwen3MoeExperts` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 210-247
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `Qwen3MoeSparseMoeBlock`; Qwen3-Omni's
  thinker runs the same code as `Qwen3OmniMoeThinkerTextExperts`
  (`src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py` lines 1301-1340).
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the routed experts hold 49.7% of each model's
  training floor, 68.7% of it in their backward; the router `Qwen3MoeTopKRouter` holds 0.8%. Its top-8 choice can flip
  under rounding, so the router is its own task and this one takes its decisions as inputs.

## Interface

```text
[gate | up] = hidden_states[t] @ w13[e].T          e = topk_ids[t, k]; gate the first 768 outputs, up the last 768
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e].T)
```

- Inputs (T = `num_tokens`, 128 to 65536): `hidden_states [T, 2048]`, `w13 [128, 1536, 2048]` (`gate_up_proj`) and
  `w2 [128, 2048, 768]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int32 (a token's 8
  ids are distinct).
- Output: `out [T, 2048]` bfloat16. No mutable state.
- In the bfloat16 model the router hands the experts bfloat16 weights; the operator takes them in float32, as every
  `fused_moe` scenario does.

## Reference

`reference.py` is `Qwen3MoeExperts.forward` (lines 223-247 of the class at 210-247) in float64: per expert, its rows'
gate/up product, SiLU and product, down product and routing weight, added into a float64 output; nothing is rounded.
Check: the pinned `Qwen3MoeExperts` and `Qwen3OmniMoeThinkerTextExperts` (eager, run in float64 on MI355X) equal it
bitwise on both draws of the 129-, 2734- (collapsed), 4093-, 36862- (sparse) and 65536-token cases.

## Baseline

`baseline/` is AITER's Triton MoE path (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes
in `task.yaml`): `moe_align_block_size` sorts the token-slot pairs by expert and pads each expert to the tile height;
`fused_moe_silu` runs the gate/up product and rounds it to bfloat16, then forms `silu(gate) * up` in float32 and rounds
it once; `fused_moe` runs the down product, multiplies each slot's row by its routing weight in float32 and rounds it to
bfloat16; `reduce_grouped` sums a token's 8 rows in float32 and rounds once. Tiles come from AITER's tuned gfx950 table
by token count: 64 rows below 256 tokens, 128 below 1024, 256 from 1024 up.

**The score is the speedup over this kernel.** `pytorch_baseline/kernel.py` is timed beside it: Transformers' default
experts implementation for `Qwen3MoeExperts`, `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines
424-537), with the module's rounding points (bfloat16 products, SiLU and product, float32 weighting and sum, rounded
once). None of the pinned implementations can be captured as a CUDA graph in the scoring image: the eager loop
synchronizes with the host, `torch._grouped_mm` with an offsets tensor copies the offsets to the host on ROCm, and
`batched_mm` gathers each pair's gate/up weights (6.3 MB per pair), more than the device holds from about 6100 tokens.
So each grouped product is one `torch.bmm` over fixed-size blocks of the expert-sorted rows, each expert's rows padded
to whole blocks; it copies one expert's weights per block, so its time is not the module's.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `num_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.498 | 0.332 | 0.612 | 0.853 | 1.38 | 2.56 | 4.73 |
| `pytorch_baseline` (ms) | 0.992 | 1.15 | 1.63 | 2.06 | 2.90 | 4.50 | 7.40 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192) flattened, because the experts act
on each token alone: from 1 x 128 to 8 x 8192. Seven timed cases: 128 (as many tokens as experts), 512, 2048, the
inventory point 4093, 8192, 16384 and 32768 (the largest timed). 45 more are correctness-only, up to the axis maximum,
65536 tokens with a collapsed router (the largest checked, first). Across the 52 cases:

- every residue of the token count modulo 32, each residue modulo 16 below 10000 tokens; every residue modulo 4 in each
  of the baseline's three tile ranges and in each power-of-two bucket from 1024 up (the last ending at 65536); an odd
  count in every bucket from 128, and an odd multiple of each power of two from 16 to 512 (400, 352, 576, 128, 768
  and 512);
- 143, 159, 191 and 255; one past 128, 1024 and 8192; 2079 and 63519 (31 past a multiple of 2048); 49157 (16389 past
  32768); in each factor-of-4 span of the timed sizes a count whose remainder exceeds half a 128- and a 256-token tile;
- the router kinds of Inputs in each of the baseline's three tile ranges and above half the axis maximum: collapsed at
  159, 297, 2734 and 65536 tokens, peaked at 255, 1000 and 49157, sparse at 191, 775, 1542 and 36862.

## Inputs

All drawn by `inputs.py` (its docstring gives the details). Weights take the configs' `initializer_range` 0.02; the
hidden states are synthetic. Ranges below are over both draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 16 every token shares. One
  token in 1024 is a massive token holding +-45.25 in one channel.
- `w13`, `w2`: normal with standard deviation 0.02. Per expert, 3 units have gate rows 32 times larger, so gates pass
  +-88.7 (largest |gate| per draw 317.1 to 321.2), their `w2` columns 8 times smaller; 6 units have gate rows 5 times
  larger, spreading their gates over SiLU's near tails; one super-weight unit holds +-7 in the massive channel, its `w2`
  column 2048 times smaller. Where a massive token meets a super gate of its sign the activation reaches about 1.0e5,
  past float16's maximum: 2 to 329 activations per draw.
- `topk_ids`, `topk_weights`: `Qwen3MoeTopKRouter` in float64 on the generated hidden states (softmax over the 128
  logits, the top 8, renormalized to sum to one; logits with a standard deviation of about 2, per-expert scales
  `exp(0.2 z)`). Without a router stress the busiest expert gets 2.26 to 4.89 times the mean load and up to 5 experts
  get no row.
- `_collapsed`: 4 experts read the hidden states' common component, so each is in at least 99.5% of the tokens' top 8.
  `_peaked`: logits with twice the spread (median ratio of a token's first to eighth weight 92.4 to 144.8, against 8.15
  to 16.41 without a router stress). `_sparse`: 16 experts (0-3, 124-127 and a run of 8) are never chosen.
- From 4096 tokens, 11 experts get row counts of 1, 2, 3, 31, 33, 63, 65, 127, 129, 255 and 0 modulo 256: their
  smallest-weight slots move to other experts, keeping their weights.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 1e-4` (26 elements at 128 tokens, 13421, 6.55
token rows, at 65536). The baseline is bitwise repeatable; its SQNR against the reference rounded to bfloat16 is 46.0 to
48.2 dB over both scored draws of every case and 5280 fresh draws (at least 4 per case, 200 per case below 1100 tokens).
Correct implementations may round at fewer or other points. Two kinds were measured on all those draws: those that sum a
token's 8 rows in float32, rounding the products, the activation and the rows at the baseline's points, the module's or
fewer (Transformers' default module and its port among them), and those that add the 8 rows in bfloat16, in slot order,
its reverse, by magnitude or by expert id (Transformers' eager loop does the last):

- Those summing in float32 stay within the bound with their errors doubled: at most 2.8e-5 of a draw's elements need
  more than `k / 2`.
- Those summing in bfloat16 pass with their own errors, not with them doubled (up to 2.6e-3 of a draw's elements need
  more than `k / 2`): up to 6.5e-5 of a draw's elements need more than `k`, when the largest weight is added first, so
  the fraction is about 1.5 times that need. No `k` up to 8 with a fraction near 2e-5 admits them.
- Every measured implementation's largest error stays below 2.3 times the bound, and its mean error below 0.9 of the
  bias threshold.
