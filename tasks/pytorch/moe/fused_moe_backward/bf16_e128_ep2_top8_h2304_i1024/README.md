# Kimi-Linear-48B-A3B routed experts, backward, one 2-way expert-parallel rank (bf16, 128 of 256 experts, top-8, h2304, i1024)

## Census origin

- Subset `model`, model `kimi_linear_48b_a3b` (`moonshotai/Kimi-Linear-48B-A3B-Instruct` at revision
  `e1df551a447157d4658b573f9a695d57658590e9`, `config.json`: `hidden_size` 2304, `moe_intermediate_size` 1024,
  `num_experts` 256, `num_experts_per_token` 8, `hidden_act` "silu", `moe_renormalize` true, `routed_scaling_factor`
  2.446), phase `train`, direction `backward`.
- Block: the routed experts `KimiLinearExperts` of `KimiLinearMoE`. In the Census v2 training inventory (MI355X,
  batch 1 x 4093 tokens) they hold 7.9% of the model's training floor, 69% of that in this backward.
- With 256 experts `grad_w13` alone would have 1.2 billion elements, so the task is one rank of 2-way expert
  parallelism (`ep2`): 128 experts and the rank's local routing.

## Interface

- Inputs (T = `num_tokens`): `hidden_states [T, 2304]`, `w13 [128, 2048, 2304]` (`gate_up_proj`, gate rows first),
  `w2 [128, 2304, 1024]` (`down_proj`) and `grad_out [T, 2304]`, bfloat16; `topk_weights [T, 8]` float32;
  `topk_ids [T, 8]` int32: an on-rank slot has its local id 0-127, a slot routed to the other rank the `empty_id` 128.
- Forward: `out[t] = sum over on-rank slots k of topk_weights[t, k] * (silu(gate) * up) @ w2[e]^T`, with
  `[gate | up] = hidden_states[t] @ w13[e]^T`, `e = topk_ids[t, k]`. Nothing the forward saved is given.
- Outputs: `grad_hidden_states`, `grad_w13`, `grad_w2` (bfloat16, the inputs' shapes) and `grad_topk_weights [T, 8]`
  (float32). Off-rank slots get a zero `grad_topk_weights`, a token without an on-rank slot a zero
  `grad_hidden_states` row, an expert without rows zero weight gradients; off-rank weights are finite and unused.
- This is `AllReduceEP`'s view of a rank (all T tokens, off-rank slots marked); `AllToAllEP` runs the same products
  on the rank's pairs, each of its 2 ranks holding T / 2 tokens.

## Reference

`reference.py` takes `torch.autograd.grad` through `KimiLinearExperts.forward`
(`src/transformers/models/kimi_linear/modeling_kimi_linear.py` lines 111-135 of `KimiLinearExperts` at 98-135,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, one expert at a time; nothing is
rounded. Check: Transformers' own `KimiLinearExperts` (eager, 128 local experts, float64, `.backward`) agreed with it
to below 3e-14 of each output's largest element (`grad_topk_weights` exactly) on both scored draws of 10 cases from
128 to 65536 tokens, every router kind included.

## Baseline

No production kernel in this repository computes a routed-experts backward, so the baseline is a PyTorch port:
`baseline/kernel.py` is the backward autograd takes, with float32 routing weights, through Transformers' default
experts implementation `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with
`_grouped_linear` at 386-421 and `_default_apply_gate` at 568-579) and its expert-parallel handling of off-rank slots.
It recomputes the gate/up and down products (autograd's backward reads both) and keeps autograd's dtypes and
rounding points: `grad_out` times the routing weight rounded to bfloat16, bfloat16 GEMMs for the input gradients,
PyTorch's `silu_backward`, per-expert weight gradients summed in float32 and rounded once, and a token's slot rows
accumulated in bfloat16 in expert order (`index_put_`). `torch._grouped_mm` with offsets is not capturable on ROCm,
so each grouped product is one `torch.bmm` over blocks of the expert-sorted rows, each expert padded to whole
blocks, the block count fixed by the shapes; off-rank slots are never computed. **The score is the speedup over this
port.** Times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Case | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 4096 | 8 x 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 10.28 | 12.44 | 17.03 | 18.66 | 27.22 | 33.27 | 52.42 |

A case's work is `2 x P x (3 x 2048 x 2304 + 2 x 2304 x 1024)` FLOPs over its P on-rank pairs (about 4 per token):
the gate/up product recomputed and both products' input and weight gradients.

## Workloads

`num_tokens` is the group's micro-batch, batch x sequence length (sequence 128-8192), from 1 x 128 to 8 x 8192 (65536
tokens, the largest checked). Seven timed cases: 1 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 1 x 8192,
4 x 4096 and 8 x 4096 (the largest timed); 38 more are correctness-only. Across all 45:

- every residue of the token count modulo 16, every residue modulo 4 in each power-of-two bucket from 1024 up, an odd
  count in every power-of-two bucket, odd multiples of every power of two from 16 to 65536; 143, 191, 255 and 287
  (one short of a multiple of 16, 64, 256 and 32); one-token tails past 128, 1024 and 8192; 2079 and 63519 (31 past
  a multiple of 2048); 49157 (16389 past 32768);
- router stress (suffix-keyed, see Inputs): `_collapsed` (2734 and the axis maximum), `_peaked` (287 and 49157),
  `_sparse` (255 and 63519), `_onrank` (1025 and 36870), `_exposed` (2047 and 65472), `_masked` (2042 and 65408)
  and `_tails` (65535: every expert's row count ends in a partial block of 1, a few or B - 1 rows for each B from 16
  to 256, some experts have no row, and the last 256 tokens carry 16 times the gradient).

## Inputs

All drawn by `inputs.py`; weights follow the config's `initializer_range`, activations and gradients are synthetic.

- `hidden_states`: post-attention RMS-norm output: normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a component of norm 17 along a random unit vector `m`; one token in 256 a spike token (4 channels at 16 times
  the median scale), one in 1024 a massive token (one channel at +-48).
- `w13`, `w2`: normal with standard deviation 0.02; per expert 4 units with gate rows 32 times larger (up rows and
  `w2` columns 32 times smaller), 8 with gate rows 5 times larger (up rows 5 times smaller), and a super-weight unit
  holding +-6.5 in the massive channel (its `w2` column 1024 times smaller). On every scored draw (float64 products
  of the bfloat16 inputs, on-rank pairs) at least 6 gates exceed 88.7 and at least 5 lie below -88.7 (largest |gate|
  310.9 to 315.8), and at least one activation `silu(gate) * up` exceeds the float16 maximum 65504 (up to 99001).
- `topk_ids`, `topk_weights`: `KimiLinearTopkRouter`'s computation in float64 over all 256 experts (sigmoid scores of
  logits with mean about -4 and spread about 2, a correction bias for the choice only, the top 8 renormalized and
  scaled by 2.446), then the rank's local ids. In the cases without a suffix a token has 3.70 to 4.35 of its 8 slots on
  the rank on average, and up to 1.40% of the tokens have none.
- `grad_out`: normal with per-token scales `exp(0.5 z)` and RMS 2^-20 (a token-mean loss in bfloat16 without loss
  scaling), or 2^-8 (a token-sum loss) by a fair coin per draw; one token in 8 a further 2^-20 smaller, the massive
  tokens' rows 2^-17 smaller. 43 of the 90 scored draws take the token-sum scale, 13 of the 26 at 32768 tokens and
  more.
- `_collapsed`: 4 of the rank's experts in every token's top 8. `_peaked`: logits of mean -11.5 and spread 5.
  `_sparse`: 16 experts unchosen. `_onrank`: every slot on the rank. `_exposed`: near-tail SiLU units banded at
  |gate| 4.25-7.5, a second, cold massive token, raised massive-token gradient rows. `_masked`: zero `grad_out` rows
  (a trailing run of T / 32 tokens, T / 64 earlier ones). `_tails`: given-up pairs become off-rank slots.

## Comparison

Every output departs from the default (`baseline_relative`, `k: 2`, no violations): implementations rounding
elsewhere have errors of the same size at other elements. Measured: float32 throughout; a fused SwiGLU (activation and
its backward in float32 from the bfloat16 gate/up products, rounded once); the module's per-expert products;
`(grad_out @ w2) . a` for the routing weights' gradient; slot rows summed in float32 or in bfloat16 in expert, slot
or reverse order; on both scored draws of every case and 580 fresh draws (50 each of eleven cases of 128 to 2047
tokens, 5 each of six of 4093 to 65536).

- `grad_hidden_states`: `baseline_relative`, `k: 7`, `max_violation_fraction: 2e-5` (admitting 5 elements at 128
  tokens, about 1.3 rows at 65536). `k` is the smallest integer at which the implementations summing a token's slot
  rows in float32, expert or reverse order keep, with their errors doubled, at most the admitted count above `k / 2`
  (0.83 of it at most) and half of it above `k`, and those summing in slot order keep at most half of it above `k`
  (0.13 at most; peaks up to 1.4 times the bound).
- `grad_w13`, `grad_w2`: `sqnr`, `min_db: 43`. At small sizes an expert sums a few rows, so a row is a few tokens'
  products and its error one rounding sample in every implementation, which an element-wise bound would compare.
- `grad_topk_weights`: `sqnr`, `min_db: 43`. Its rows hold about 4 on-rank slots and are compared with the pooled
  error RMS, which the per-token gradient spread makes a poor scale: computing it as `(grad_out @ w2) . a` puts
  single elements past `k = 34`.

Each floor is at least 3 dB below the least accurate implementation on those draws (the baseline's rounding
points): 46.81 dB (`grad_w13`), 46.58 dB (`grad_w2`), 46.23 dB (`grad_topk_weights`), against the reference rounded
to the output's dtype, as the evaluator takes it.
