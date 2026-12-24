# DeepSeek-V3 MoE router, forward (bf16, hidden 7168, 256 experts in 8 groups, top-4 groups, top-8)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`, `config.json`: `hidden_size` 7168, `n_routed_experts` 256,
  `num_experts_per_tok` 8, `n_group` 8, `topk_group` 4, `routed_scaling_factor` 2.5, `norm_topk_prob` true) and
  `deepseek_v3_2` (`deepseek-ai/DeepSeek-V3.2` at
  `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`, the same router constants; its `DeepseekV32TopkRouter`,
  `src/transformers/models/deepseek_v32/modeling_deepseek_v32.py` lines 498-536, runs the same code).
- Block: the router `DeepseekV3TopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 120-158 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `DeepseekV3MoE`. In the Census v2 training inventory (MI355X,
  batch 1 x 4093 tokens) the router holds 1.95% of DeepSeek-V3's training floor (66% of it in the backward; 1.54% of
  DeepSeek-V3.2's).

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and the gate's `weight [256, 7168]`, bfloat16; the buffer
  `e_score_correction_bias [256]`, float32 (`_keep_in_fp32_modules_strict`). Outputs, in the module's dtypes:
  `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64; no mutable state. For each token:

```text
logits  = hidden_states[t] @ weight^T              bfloat16 operands, float32 product
s       = sigmoid(logits);  c = s + e_score_correction_bias        (selection scores)
group g = experts 32g .. 32g+31, scored by the sum of its two largest c; the 4 best groups are kept
chosen  = the 8 experts with the largest c in the kept groups
topk_weights = s[chosen] / (sum of s[chosen] + 1e-20) * 2.5
```

- A candidate must list each row's 8 expert ids in ascending order, each weight in its expert's slot (the module's
  `topk(sorted=False)` leaves the order open). Dropped groups' experts are never chosen, even where every selection
  score is negative.
- Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for a kernel that
  forms the logits in float32 as the module does. Logits lie between -120.1 and 120.0.

## Reference

`reference.py` is `DeepseekV3TopkRouter.forward` (lines 133-158) in float64 (its float32 casts made float64), then
the sort of each row's ids; nothing is rounded. Check: Transformers' `DeepseekV3TopkRouter` and
`DeepseekV32TopkRouter` with these router constants and the task's weight and bias, run in float64 with their casts
promoted, chose the reference's experts in every row of both draws of seven cases (128 to 65536 tokens, every stress
kind among them), with weights within a relative 6.0e-16.

## Baseline

`baseline/kernel.py` is `DeepseekV3TopkRouter.forward` as Transformers runs it, with the weight and bias passed in and
the configuration as constants: a float32 GEMM of float32 copies, the sigmoid, the grouped top-k and the
renormalization; `run()` sorts each row's (id, weight) pairs by id and drops the logits. No production kernel computes
the gate product with this selection, so **the score is the speedup over this port**. Times (the evaluator's amortized
cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.111 | 0.199 | 0.288 | 0.465 | 0.826 | 1.575 | 2.294 | 3.005 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone;
128 to 65536 tokens (8 x 8192), 70 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536,
  with a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
  1, 2 and 3 tokens past a multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535 (last
  tiles of 63, 127 and 255); odd multiples of every power of two from 16 to 65536, those of 64 to 2048 both at 6144
  tokens or fewer and at 63488 or more.
- Stresses, in a small and a large case each: saturated tokens (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536), every selection score negative (`_negbias`: 1068, 65408) and selection scores near 11
  (`_posbias`: 487, 65280).

## Inputs

All synthetic, drawn by `inputs.py` (the checkpoint's license gives no trained statistics); figures are measured
in float64 on both draws of every case.

- `hidden_states`: the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, 8 random
  outlier channels at 16 times the median scale, unit mean square, plus a mean `m` of norm 30 every token shares.
- `weight`: normal with standard deviation `1.5 / sqrt(7168)`, each expert's row scaled by `exp(0.2 z)`, plus
  `-3 m / |m|^2`: logits centre near -3, so the renormalized weights spread within a token.
  Outside the `_collapsed` cases a draw's median over its tokens of a token's mean logit lies between -3.08 and
  -2.92, and of its standard deviation (divisor n - 1) over the experts between 1.60 and 1.72.
- `e_score_correction_bias`: what auxiliary-loss-free balancing learns for this router (400 updates
  `bias += 0.002 sign(mean load - load)` on 4096 tokens, from zero), plus noise of standard deviation 0.002, redrawn
  until the bias alone routes without a near tie. Outside the `_negbias` and `_posbias` cases it spans -0.461 to
  0.419; from 4093 tokens up (outside `_collapsed`) the busiest expert receives 1.19 to 1.51 times the mean load and
  the least used 0.60 to 0.82 times.
- Exact ids: a row is redrawn unless each kept group's score minus its tolerance exceeds each dropped group's plus
  its own, and each chosen selection score minus its tolerance exceeds each unchosen kept-group one plus its own.
  A logit's tolerance is `2^-16` times the sum of `|hidden_states x weight|` (the module's float32 product in any
  accumulation order); a selection score's is the sigmoid's largest change over that interval plus `2e-6 + 2^-22 |c|`
  for its value `c`; a group's, its two largest. Float32 implementations (other accumulation orders and channel
  splits, a float64 product rounded once, an `exp2` sigmoid) stay within 0.11 of every selection score's tolerance
  and 0.20 of every group's on every scored draw. The first pass redraws 0.63% to 5.47% of a draw's rows.
- The first and the last token of every case are pinned: least-norm hidden states whose logits are all -12 except
  two at 3, expert 0 (first token) or 255 (last) and its group's expert with the largest bias, so those experts are
  chosen whatever the bias.
- `_saturated` cases move 1 or 2 random experts' logits of one token in 16 (at least 2) to between 90 and 120 and 2
  others' to between -120 and -90 (the least-norm change of the token), so `exp` overflows float32 on both sides of
  the sigmoid; three more tokens are the least-norm hidden states whose 256 logits all equal -25, -48 and -120, which
  the bias alone routes: the first's weights are a softmax of its chosen logits (scores about 1.4e-11), the second's
  chosen scores sum to about 1.1e-20, so its weights (about 0.17 each) depend on the `1e-20`'s value, and the third's
  are 0 in float32 (weights 0).
- `_collapsed` cases make a random expert's row read the mean direction (`+8 m / |m|^2` instead of `-3 m / |m|^2`):
  the busiest expert receives 88.9% to 100% of the tokens. `_negbias` subtracts 1.5 from the bias (same routing,
  every selection score negative; chosen ones down to -1.169). `_posbias` adds 11, a common offset in trained
  correction biases (selection scores 10.56 to 12.31, group scores 22.46 to 24.51, where float32 keeps about 1e-6).

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 104` instead of `baseline_relative`:
`20 log10(|y| / |a - y|) >= 104` over the whole output, `y` the reference rounded to float32; a non-finite weight
fails. Not per element: a correct kernel accumulates the logits in another float32 order than the baseline, and at
`k = 8` a running sum per logit needs up to 3.1% of the weights admitted on the scored draws, more than a row of 8 at
128 tokens. Rule: at least 3 dB below the least accurate correct implementation over both draws of every case and
5286 named fresh draws. Those keep the module's float32 logits but round at other points: other accumulation orders
and channel splits of the GEMM (a running sum per logit, 64-channel blocks, eight blocks), a float64 product rounded
once, an `exp2` sigmoid, the scaling before or after the renormalization or as a reciprocal, the 8 scores summed
largest first, and the reference evaluated in float32. The least accurate, the running sum, read 107.63 dB at the
lowest (a fresh 198-token `_saturated` draw); the baseline reads 129.1 dB or more on the scored draws. On each scored
draw the floor rejects a gain error of 0.01% in every weight (80.0 dB), the first, the middle (index `T // 2`) or the
last token's weight row zeroed, and the middle or the last one's scaled by 0.8 (62.7 dB at most); on every draw of
the `_saturated` cases it rejects a denominator constant of `1.1e-20` (81.2 dB at most). Logits rounded to bfloat16
are reduced precision against the module's float32 product and fail: they choose other experts in 116 of the 140
scored draws and read 23.5 to 68.6 dB.
