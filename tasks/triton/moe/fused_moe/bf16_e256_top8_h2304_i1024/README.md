# Kimi-Linear-48B-A3B routed experts, forward (bf16, 256 experts, top-8, hidden 2304, intermediate 1024)

## Census origin

- Subset `model`, model `kimi_linear_48b_a3b` (`moonshotai/Kimi-Linear-48B-A3B-Instruct` at revision
  `e1df551a447157d4658b573f9a695d57658590e9`, `config.json`: `hidden_size` 2304, `moe_intermediate_size` 1024,
  `num_experts` 256, `num_experts_per_token` 8, `hidden_act` "silu", `moe_renormalize` true, `routed_scaling_factor`
  2.446), phase `train`, direction `forward`.
- Block: the routed experts `KimiLinearExperts` of `KimiLinearMoE` (26 MoE layers); the router's decisions are
  inputs. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the routed experts hold 7.9% of the
  model's training floor, 69% of that in their backward, so this forward is about 2.4%.

## Interface

- Inputs (T = `num_tokens`): `hidden_states [T, 2304]`, `w13 [256, 2048, 2304]` (`gate_up_proj`: gate rows first,
  then up rows) and `w2 [256, 2304, 1024]` (`down_proj`), all bfloat16; `topk_weights [T, 8]` float32 and
  `topk_ids [T, 8]` int32 (a token's 8 ids are distinct).
- Output: `out [T, 2304]` bfloat16; no mutable state. For each token `t` and slot `k`, `e = topk_ids[t, k]`:

```text
[gate | up] = hidden_states[t] @ w13[e]^T
a           = silu(gate) * up
out[t]      = sum over k of topk_weights[t, k] * (a @ w2[e]^T)
```

- The weights are the router's renormalized sigmoid scores times 2.446 (a token's 8 sum to 2.446), in float32 as
  the router hands them over.

## Reference

`reference.py` is `KimiLinearExperts.forward` (`src/transformers/models/kimi_linear/modeling_kimi_linear.py` lines
111-135 of `KimiLinearExperts` at 98-135, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in
float64: per expert, its rows' gate/up product, SiLU, the down product and the routing weight, added into a float64
output; nothing is rounded. Check: Transformers' own `KimiLinearExperts` (eager, run in float64) returned the
reference's output exactly (difference 0) on both scored draws of 8 cases from 128 to 65536 tokens, every router
kind included.

## Baseline

`baseline/` is AITER's Triton MoE path (ROCm/aiter at `652f2d4b`, MIT), vendored with the changes `task.yaml` lists: a
four-stage Triton sort of the token-expert pairs by expert, padded to the GEMM tile height; the gate/up grouped GEMM
with `silu(gate) * up` in its epilogue (float32 accumulation, the gate/up product rounded to bfloat16, the activation
computed in float32 and rounded once); the down grouped GEMM times the routing weight, each pair's row stored in
bfloat16; and the sum of a token's 8 rows in float32, rounded once. Tiles follow AITER's gfx950 bfloat16 table by
token count (64 rows below 256 tokens, 128 below 1024, 256 from 1024). It computes this model's experts: SiLU-gated,
gate rows before up rows, the routing weight applied after the down product. **The score is the speedup over this
kernel.**

`pytorch_baseline/kernel.py` is the experts implementation Transformers selects by default,
`grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with `_grouped_linear` at 386-421
and `_default_apply_gate` at 568-579), timed beside it. None of the pinned experts implementations captures in a CUDA
graph on every case: the eager loop synchronizes with the host, `torch._grouped_mm` with an offsets tensor copies the
offsets to the host on ROCm, and `batched_mm` gathers each pair's 14.2 MB of weights. The port replaces each grouped
product with one `torch.bmm` over blocks of the expert-sorted rows, each expert padded to whole blocks, the block
count fixed by the shapes; it keeps upstream's rounding points (bfloat16 products and SiLU-and-mul, float32 weighting
and sum).

Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Case | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 4096 | 8 x 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 1.353 | 0.774 | 1.035 | 1.218 | 1.742 | 2.975 | 5.477 |
| PyTorch baseline (ms) | 2.275 | 2.638 | 3.406 | 4.116 | 5.437 | 7.926 | 12.18 |

Each case's work is `2 x 8 x T x (2048 x 2304 + 2304 x 1024)` FLOPs (113.2 MFLOP per token) and the weights of every
expert that receives a row (up to 3.62 GB) besides the activations.

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened: the experts act on
each token alone. The axis runs from 1 x 128 to 8 x 8192 (65536 tokens, the largest checked). Seven timed cases:
1 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 4096 and 8 x 4096 (the largest timed); 47
more are correctness-only. Across all 54:

- every residue of the token count modulo 32; every residue modulo 4 in each of the baseline's tile bands (below 256,
  256 to 1023 and from 1024 tokens) and in each power-of-two bucket from 1024 up (the last ending at 65536); an odd
  count in every power-of-two bucket; odd multiples of 16, 32, 64, 128, 256 and 512;
- 143, 159, 191 and 255 (one short of a multiple of 16, 32, 64 and 256); in each factor-of-4 span of the timed sizes,
  a count whose remainder exceeds half a 128- and a 256-token tile; one-token tails past 128, 1024 and 8192; 2079 and
  63519 (31 past a multiple of 2048); 49157 (16389 past 32768); sizes on both sides of the baseline's tile switches at
  256 and 1024 tokens;
- router stress (suffix-keyed, see Inputs) in each tile band: `_collapsed` (191, 352, 2734 and the axis maximum),
  `_peaked` (159, 775 and 49157), `_sparse` (255, 400 and 63519) and `_tails` (65535 tokens: per-expert row counts
  that end in partial blocks of 1, a few and B - 1 rows for every block size B from 16 to 256, and experts with no
  row).

## Inputs

All drawn by `inputs.py`; weights follow the config's `initializer_range`, the hidden states are synthetic.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.5 z)` and 4 outlier
  channels at 16 times the median scale, unit mean square, plus a common component of norm 17 along a random unit
  vector `m` (the residual stream's mean direction). One token in 1024 (at least one) is a massive token whose one
  channel holds +-48.
- `w13`, `w2`: normal with standard deviation 0.02, except per expert 4 units whose gate rows are 32 times larger
  (their `w2` columns 8 times smaller), 8 units with gate rows 5 times larger (columns halved), and one super-weight
  unit whose gate and up rows hold +-6.5 in the massive channel (its column 1024 times smaller). On every scored draw
  (float64 products of the bfloat16 inputs, routed pairs) at least 13 gates exceed 88.7 and at least 14 lie
  below -88.7 (largest |gate| 312.4 to 316.1), at least 1316 lie in each of [4, 7] and [-7, -4], and at least 2
  activations `silu(gate) * up` exceed the float16 maximum 65504 (up to 99201).
- `topk_ids`, `topk_weights`: `KimiLinearTopkRouter`'s computation in float64 on the hidden states: sigmoid scores of
  logits with mean about -4 and spread about 2 (router rows read `m` with weight -4/17), a correction bias of standard
  deviation 0.01 for the choice only, the top 8, renormalized and scaled by 2.446. On the scored draws without a
  suffix, the busiest expert receives at most 4.54 times the mean load, every weight lies between 0.0831 and
  0.9718, and up to 18 experts receive no row (at 128 to 512 tokens).
- `_collapsed`: 4 experts' router rows read `m` with weight 5/17, so all 4 are in the top 8 of every token at 191, 352
  and 2734 tokens and of all but at most 4 of the 65536. `_peaked`: logits of mean -11.5 and spread 5, weights below
  1e-8 in every draw. `_sparse`: 16 experts (the first 4, the last 4 and a run of 8) get a correction bias of -1 and
  no row. `_tails`: after the routing, 70 experts (5 for each count) keep their latest pairs up to 0, 1, 2, 3, 7, 15,
  17, 31, 33, 63, 65, 127, 129 or 255 rows past a multiple of 256; a pair they give up goes to the token's best other
  expert, and the token's weights are renormalized.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 1e-4` (default `k: 2`, no violations). The
baseline rounds the gate/up product, the activation (once) and each pair's weighted row to bfloat16; implementations
that round at other points (float32 throughout, a fused epilogue from float32 gate/up, the module's per-expert
products with the activation rounded twice, a bfloat16 sum of a token's 8 rows in four orders) have errors of the same
size at other elements. Rule: `k` is the smallest value at which all of them, on both scored draws of every case and
3690 fresh draws of 128 to 65536 tokens, keep at most half of the admitted elements (`floor(1e-4 x elements)`: 29 at
128 tokens) above `k` times the baseline's local error plus one output rounding. Those that sum a token's rows in
float32, as the baseline does, keep it with their errors doubled (none above `k`, at most 0.18 of the admitted count
above `k / 2`, peaks at 0.79 of the bound). Those that add the 8 rows in bfloat16 (Transformers' eager loop is one)
add seven roundings the baseline does not: at most 0.31 of the admitted count lies above `k`, with peaks up to 1.86
times the bound. Every mean error stays within the bias test's threshold (at most 0.86 of it). On these draws the
baseline reads 47.35 to 47.91 dB SQNR against the reference rounded to bfloat16. An element more than 16 times its
bound fails the case whatever the fraction, so a single token row left zero fails every case.
