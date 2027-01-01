# Routed experts of DeepSeek-V3 and DeepSeek-V3.2, forward (bf16, 256 experts, top-8, hidden 7168, intermediate 2048)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`) and `deepseek_v3_2` (`deepseek-ai/DeepSeek-V3.2` at
  `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`): `hidden_size` 7168, `moe_intermediate_size` 2048, 256 routed experts,
  top-8 in 4 of 8 expert groups, SiLU, `routed_scaling_factor` 2.5; 58 of their 61 layers have an MoE block.
- Block: the routed experts `DeepseekV3Experts` (`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines
  161-198, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `DeepseekV3MoE`; DeepSeek-V3.2's
  `DeepseekV32Experts` (`models/deepseek_v32/modeling_deepseek_v32.py` lines 539-576) is the same code. In the Census
  v2 training inventory (MI355X, batch 1 x 4093 tokens) they hold 61.2% of DeepSeek-V3's training floor and 48.4% of
  DeepSeek-V3.2's, 68.4% of it in their backward. The router's top-8 choice can flip under rounding, so it is its own
  task and this one takes its decisions as inputs.

## Interface

```text
[gate | up] = hidden_states[t] @ w13[e].T          e = topk_ids[t, k]; gate the first 2048 outputs, up the last 2048
out[t]      = sum over k of topk_weights[t, k] * ((silu(gate) * up) @ w2[e].T)
```

- Inputs (T = `num_tokens`, 128 to 36864): `hidden_states [T, 7168]`, `w13 [256, 4096, 7168]` (`gate_up_proj`) and
  `w2 [256, 7168, 2048]` (`down_proj`), bfloat16; `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int32 (a
  token's 8 ids are distinct; its weights, largest first, already include `routed_scaling_factor` and sum to 2.5).
- Output: `out [T, 7168]` bfloat16. No mutable state. `DeepseekV3TopkRouter` computes in float32 and hands the experts
  float32 weights, as the operator takes them.

## Reference

`reference.py` is `DeepseekV3Experts.forward` (lines 174-198 of the class at 161-198) in float64: per expert, its
rows' gate/up product, SiLU and product, down product and routing weight, added into a float64 output; nothing is
rounded. Check: the pinned `DeepseekV3Experts` and `DeepseekV32Experts` (eager, run in float64 on MI355X) equal it
bitwise on both draws of the 129-, 297- (collapsed), 4093-, 28667- (sparse) and 36864-token (collapsed) cases.

## Baseline

`baseline/` is AITER's Triton MoE path (ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`, MIT; files and changes
in `task.yaml`): `moe_align_block_size` sorts the token-slot pairs by expert and pads each expert to the tile height;
`fused_moe_silu` runs the gate/up product, rounds it to bfloat16, and forms `silu(gate) * up` in float32, rounded once;
`fused_moe` runs the down product, multiplies each slot's row by its weight in float32 and rounds it; `reduce_grouped`
sums a token's 8 rows in float32 and rounds once. Tiles come from AITER's gfx950 table by token count: 64 rows below
256 tokens, 128 below 1024, 256 from 1024 up. Its `[T, 8, 7168]` slot buffer has 32-bit offsets, which overflow from
37450 tokens (a memory fault), so the axis stops at 36864. **The score is the speedup over this kernel.**

`pytorch_baseline/kernel.py`, timed beside it, ports `grouped_mm_experts_forward`, Transformers' default experts
implementation (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421 and
`_default_apply_gate` at 568-579) with the module's rounding (bfloat16 products, SiLU and product each rounded,
float32 weighting and sum). No pinned implementation captures as a CUDA graph here
(the eager loop synchronizes with the host, `torch._grouped_mm` copies its offsets to the host on ROCm), so each
grouped product is one `torch.bmm` over blocks of expert-sorted rows; its time is not the module's.

Times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 6400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 6.85 | 4.11 | 5.74 | 6.72 | 9.36 | 12.70 |
| PyTorch baseline (ms) | 12.72 | 14.33 | 17.20 | 20.49 | 26.18 | 32.48 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192) flattened, because the experts act
on each token alone: from 1 x 128 to 9 x 4096. Six timed cases (the table; 2 x 6400 the largest) and 47
correctness-only ones, the axis maximum 36864 with a collapsed router first. Across the 53 cases:

- every residue modulo 32; every residue modulo 4 in each of the baseline's tile bands and in each power-of-two bucket
  from 128 up (the last ending at 36864); an odd count in every bucket; 143, 159, 191, 255 and 1023; 129, 897, 4097
  and 32769 (a 1-row partial tile in each band), 4098 and 32770, 4099 and 32771 (one to three past a multiple of every
  power of two to 4096); 36863; odd multiples of 16 to 512 above 4096; in each factor of 4 of the timed sizes a count
  more than half a 128- and a 256-token tile past a multiple of 256;
- the stress cases of Inputs, small and large: `_collapsed` (297, 36864), `_peaked` (2730, 18944), `_sparse` (1043,
  28667) and `_hardtail` (18560, 36863).

## Inputs

All drawn by `inputs.py`; synthetic, weights at the configs' `initializer_range` 0.02. Ranges are over both draws of
every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 28 (about 10% of a token's
  power). One token in 1024 (at least one) holds +-84.7 (`sqrt(7168)`) in one massive channel, its other channels as
  drawn (mean square about 2.1).
- `w13`, `w2`: normal with standard deviation 0.02, except per expert: 10 units with gate rows 32 times larger (`w2`
  columns 8 times smaller), so routed |gate| values pass 88.7 (1212 to 355959 per draw); 20 units with gate rows
  5 times larger (`w2` columns halved), over SiLU's near tails; one unit whose gate and up rows hold +-4 in the massive
  channel (`w2` column 256 times smaller): where a massive token meets such a gate of its sign, `silu(gate) * up`
  passes float16's 65504 (2 to 166 values per draw, up to 1.172e5; the first massive token always has one).
- Routing: `DeepseekV3TopkRouter` in float64 on the hidden states, logits of mean -4 and standard deviation about 2
  scaled by `exp(0.2 z)` per expert, a correction bias of standard deviation 0.01. Outside the stress cases the busiest expert gets 2.70
  to 6.05 times the mean load, up to 42 experts no row (at most one from 4096 tokens up), and the mean first and
  eighth weights are 0.428 to 0.453 and 0.204 to 0.214.
- Tail experts: up to four experts (the four with the most pairs of weight 0.25 or more, `_collapsed`'s 4 hot experts
  excepted) keep only such pairs, their lowest-weight pairs moved to the best other expert of the token's groups,
  until their counts are 1, 3, 31 and -1 modulo 256 (128 or 64 where fewer pairs exist). On the scored draws: none
  below 538 tokens, all four from 2048 up, with 256-row residues from 8192 up (767 to 4865 rows from 18456 up).
- `_collapsed`: 2 experts in each of 2 groups read the common component, so each is in every token's top 8.
  `_peaked`: logits of mean -12 and standard deviation 4, on the sigmoid's exponential tail (28.5% to 30.9% of the
  weights below 0.01). `_sparse`: 16 experts (the first 4, the last 4 and a run of 8) never chosen. `_hardtail`: the
  tail experts' `w2` 8 times larger (output RMS 3.91 to 4.53, against 1.84 to 1.97 without a suffix).

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 1e-5` (default `k: 2`, no violations): each
element within 8 times the larger of the baseline's error there and its RMS over the token's row, plus one output
rounding, except at most 1e-5 of the elements (9 at 128 tokens, 2642 at 36864, less than half a row), which must stay
within 16 times that; the mean error must be unbiased relative to the baseline's. On every measured draw, any token
row of the baseline's output scaled by 0.8 either exceeds 16 times the bound or puts at least 2.1e-5 of the output
over it, and any zeroed row exceeds 16 times it.

The rule: implementations that round at the baseline's points, at fewer or at other points, stay within the bound
with their errors doubled (at most half of the admitted elements need more than `k`, none of the others more than
`k / 2`). On both scored draws of every case and 2211 fresh draws (150 per case below 400 tokens, down to 3 above
9000), with the module's rounding, with a fused activation and float32 down products, and in float32 throughout, at
most 5.5e-6 of a draw's elements need more than `k / 2`, none more than `k`, every error stays within 0.79 of the
bound and every mean error below 0.84 of the bias threshold. Summing a token's 8 rows in bfloat16 (slot order, its
reverse, or expert order as Transformers' eager loop) adds 7 roundings: such sums put up to 8.8e-6 of a draw's
elements over the bound, but with their errors doubled need up to 1.2e-3. The baseline reads 47.65 to 47.88 dB SQNR
against the reference rounded to bfloat16 on the scored draws.
