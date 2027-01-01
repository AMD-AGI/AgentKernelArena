# Routed experts of MiniMax-M2.7, forward (bf16, 256 experts, top-8, hidden 3072, intermediate 1536)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`): `hidden_size` 3072, `intermediate_size` 1536 (each expert's width),
  256 routed experts (`num_local_experts`), top-8, SiLU; each of its 62 decoder layers has an MoE block, with no shared
  expert.
- Block: the routed experts `MiniMaxM2Experts` (`src/transformers/models/minimax_m2/modeling_minimax_m2.py` lines
  67-104, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `MiniMaxM2SparseMoeBlock`. In the
  Census v2 training inventory (MI355X, batch 1 x 4093 tokens) they hold 70.8% of the model's training floor, 68.8% of
  that in their backward. The router's top-8 choice can flip under rounding, so it is its own task and this one takes
  its decisions as inputs.

## Interface

```text
[gate | up] = hidden_states[t] @ w13[e].T          e = topk_ids[t, k]; gate the first 1536 outputs, up the last 1536
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e].T)
```

- Inputs (T = `num_tokens`, 128 to 32768): `hidden_states [T, 3072]`, `w13 [256, 3072, 3072]` (`gate_up_proj`) and
  `w2 [256, 3072, 1536]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int32 (a
  token's 8 ids are distinct, in no particular order, and its weights sum to one).
- Output: `out [T, 3072]` bfloat16. No mutable state. `MiniMaxM2TopKRouter` computes its sigmoid in float32 and hands
  the experts float32 weights, as the operator takes them.

## Reference

`reference.py` is `MiniMaxM2Experts.forward` (lines 80-104 of the class at 67-104) in float64: per expert, its rows'
gate/up product, SiLU and product, down product and routing weight, added into a float64 output; nothing is rounded.
Check: the pinned `MiniMaxM2Experts` (eager, run in float64 on MI355X) equals it bitwise on both draws of the 133-,
297- (collapsed), 4093-, 32640- (sparse) and 32768-token (collapsed) cases.

## Baseline

`baseline/` is AITER's Triton MoE path (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes
in `task.yaml`): `moe_align_block_size` sorts the token-slot pairs by expert and pads each expert to the tile height;
`fused_moe_silu` runs the gate/up product, rounds it to bfloat16, and forms `silu(gate) * up` in float32, rounded once;
`fused_moe` runs the down product, multiplies each slot's row by its weight in float32 and rounds it; `reduce_grouped`
sums a token's 8 rows in float32 and rounds once. Tiles come from AITER's gfx950 table by token count: 64 rows below
256 tokens, 128 below 1024, 256 from 1024 up. **The score is the speedup over this kernel.**

`pytorch_baseline/kernel.py`, timed beside it, ports `grouped_mm_experts_forward`, Transformers' default experts
implementation (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579) with the module's rounding (bfloat16 products, SiLU and product each rounded,
float32 weighting and sum). No pinned implementation captures as a CUDA graph here (the eager loop synchronizes with
the host, `torch._grouped_mm` copies its offsets to the host on ROCm), so each grouped product is one `torch.bmm` over
blocks of expert-sorted rows; its time is not the module's.

Times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 3 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 2.25 | 1.38 | 1.93 | 2.31 | 3.22 | 5.34 | 7.46 |
| PyTorch baseline (ms) | 4.30 | 5.03 | 6.10 | 7.36 | 9.93 | 14.27 | 18.15 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192) flattened, because the experts act
on each token alone: from 1 x 128 to 4 x 8192. Seven timed cases (the table; 3 x 8192 the largest) and 45
correctness-only ones, the axis maximum 32768 with a collapsed router first. Across the 52 cases:

- every residue modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up (the last ending at 32768)
  and in each of the baseline's tile bands; an odd count in every bucket; 4097 to 4099 and 28673 to 28675 (one to
  three past a multiple of every power of two to 4096); 32767; odd multiples of every power of two from 16 to 32768,
  those of 64 to 2048 both small (128 to 3072) and within 2048 of the maximum (30720 to 32704);
- the stress cases of Inputs, small and large: `_collapsed` (297, 32768), `_peaked` (2730, 32704), `_sparse` (1043,
  32640) and `_hardtail` (32767).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the config's `initializer_range` default 0.02 (the checkpoint's weights
are not read). Ranges are over both draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 16 (about 8% of a token's
  power). One token in 1024 (at least one) holds +-55.4 (`sqrt(3072)`) in one massive channel, its other channels as
  drawn.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 8 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), so routed |gate| values pass 88.7 (144 to 36522 per draw); 16 units with gate rows 5 times
  larger (`w2` columns halved), over SiLU's near tails; one unit whose gate and up rows hold +-6 in the massive
  channel (`w2` column 512 times smaller): where a massive token meets such a gate of its sign, `silu(gate) * up`
  passes float16's 65504 (3 to 154 values per draw, up to 1.128e5; the first massive token always has one).
- Routing: `MiniMaxM2TopKRouter` in float64 on the hidden states, logits of mean -4 and standard deviation about 2
  scaled by `exp(0.2 z)` per expert, a correction bias of standard deviation 0.01; each token's 8 slots in a random
  order (the generator's last draw), as the router's unsorted top-k leaves it. Outside the stress cases the
  busiest expert gets 2.88 to 8.06 times the mean load and up to 48 experts no row (at most one from 4096 tokens
  up).
- Tail experts: up to four experts (the four with the most pairs of weight 0.1 or more, `_collapsed`'s 4 hot experts
  excepted) keep only such pairs, their lowest-weight pairs moved to the token's best other expert, until their counts
  are 1, 3, 31 and -1 modulo 256 (or 128 or 64 where fewer pairs exist; skipped where too few). On the scored draws:
  none below 512 tokens, all four from 1534 up, all four with 256-row residues from 7176 up.
- `_collapsed`: 4 experts read the common component, so each is in nearly every token's top 8. `_peaked`: logits of
  mean -12 and standard deviation 4, on the sigmoid's exponential tail (25.5% to 30.6% of the weights below 0.01; the
  busiest expert takes 67.9% to 77.3% of the tokens). `_sparse`: 16 experts (the first 4, the last 4 and a run of 8)
  never chosen. `_hardtail`: the tail experts' `w2` 8 times larger.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 2e-5` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and its RMS over the token's row, plus one output
rounding (`2^-8 |out|`), except at most 2e-5 of the elements (7 at 128 tokens, 2013 at 32768, 0.66 of a token row),
which must stay within 16 times that; the mean error must be unbiased relative to the baseline's. On every scored
draw, any token row of the baseline's output zeroed, or scaled by 0.8, puts more than 2e-5 of the output over the
bound (at least 1.16 times the admitted count).

The rule: implementations that round at the baseline's points, at fewer or at other points, stay within the bound with
their errors doubled (at most half of the admitted elements need more than `k`, none of the others more than `k / 2`);
`k` is the smallest that allows it with a fraction of at most about 2e-5. On both scored draws of every case and 894
fresh draws (60 per case below 400 tokens, 20 below 2048, 8 below 8192, 4 below 24576, 2 above), with the module's
rounding (the PyTorch baseline, and a per-expert loop), with the module's activation and float32 down products, with
the activation formed in float32 and rounded once and float32 down products, and in float32 throughout, at most
7.7e-6 of a draw's elements need more than `k / 2`, none more than `k`, every error stays within 0.77 of the bound
and every mean error below 0.84 of the bias threshold; with `k: 7` they would need 3.56e-5. Summing a token's 8 rows
in bfloat16 (in slot order, its reverse, largest weight first, or expert order as Transformers' eager loop) adds 7
roundings: such sums put up to 1.32e-5 of a draw's elements over the bound, none past 1.78 times it. The baseline
reads 47.42 to 47.84 dB SQNR against the reference rounded to bfloat16 on the scored draws.
