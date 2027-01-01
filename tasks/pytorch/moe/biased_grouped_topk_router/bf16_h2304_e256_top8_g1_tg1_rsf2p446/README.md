# MoE router of Kimi-Linear-48B-A3B, forward (bf16, hidden 2304, 256 experts in one group, top-8, routed_scaling_factor 2.446)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `kimi_linear_48b_a3b` (`moonshotai/Kimi-Linear-48B-A3B-Instruct`
  at revision `e1df551a447157d4658b573f9a695d57658590e9`): `hidden_size` 2304, `num_experts` 256, `num_experts_per_token`
  8, `num_expert_group` 1, `topk_group` 1, `moe_renormalize` true, `routed_scaling_factor` 2.446; 26 of its 27 decoder
  layers have an MoE block.
- Block: `KimiLinearTopkRouter` (`src/transformers/models/kimi_linear/modeling_kimi_linear.py` lines 719-757 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `KimiLinearMoE`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.40% of the model's training
  floor, 35.7% of it in the forward. Its top-8 choice can flip under rounding, so it is a task of its own: the routed
  experts take its outputs as given. The backward is a separate operator.

## Interface

```text
logits[t]       = hidden_states[t] @ weight.T                    [256], float32 accumulation of bfloat16 products
s               = sigmoid(logits[t]);  c = s + e_score_correction_bias        (the bias added in float32)
S               = the 8 experts with the largest c  (n_group = topk_group = 1: the group step keeps all 256)
topk_weights[t] = s[S] / (sum(s[S]) + 1e-20) * 2.446                          float32
```

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 2304]`, the gate `weight [256, 2304]` and the buffer
  `e_score_correction_bias [256]`, all bfloat16.
- Outputs: `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64. Each row lists its 8 experts in ascending id,
  each weight in its expert's slot, and a candidate must return that order (the module's `torch.topk` leaves it
  unspecified; the task sorts it). `router_logits`, which the MoE block discards, is not an output.
- A kernel keeps the logits at float32 precision (any accumulation order or split of the 2304 channels); the sigmoid,
  the sum and the scaling may take any float32 form. Logits reach several hundred in magnitude (Inputs), where `exp`
  overflows float32 on both sides.

## Reference

`reference.py` is `KimiLinearTopkRouter.forward` (lines 732-757) in float64, the product in chunks of 32768 tokens
and the bfloat16 bias added to float64 scores, followed by the sort by expert id; nothing is rounded. Check: the
pinned module, built from `config.json`, given the task's weight and bias and run in float64 with its float32 casts
promoted, chose the reference's experts with weights within 6.7e-16 relative, on both draws of 8 cases (128 to
65536 tokens, every stress of Inputs).

## Baseline

`baseline/kernel.py` is `KimiLinearTopkRouter.forward` as Transformers runs it, with the weight and bias passed in and
the configuration as constants: float32 copies of the hidden states and the weight, a float32 GEMM, the sigmoid, the
bias add, the trivial group step, `torch.topk`, the gather, the renormalization and the scaling; `run()` then sorts
each row's (id, weight) pairs by id and copies them into the outputs. No production kernel in this repository
computes the whole router (gate product, choice and weights) from the hidden states, so the baseline is PyTorch and
**the score is the speedup over this module.** The bfloat16 Transformers module returns bitwise its outputs on those
16 draws. Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.105 | 0.112 | 0.140 | 0.182 | 0.244 | 0.383 | 0.669 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened, since the router acts on each
token alone: 1 x 128 to 8 x 8192. Seven timed cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768.
61 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed router (checked first). Across the
68 cases:

- every residue of the token count modulo 32; in each power-of-two bucket from 128 up (the last ending at 65536),
  every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- counts 1, 2 and 3 past a multiple of 4096 short (4097, 8194, 12291) and large (61441, 57346, 53251), and past
  multiples of 512 to 2048 (513, 1026, 2051); odd multiples of every power of two from 16 to 65536, those of 32 to
  2048 both in 4096-8191 and from 62464 up; 31 past a multiple of 2048 (2079, 63519);
- each stress of Inputs at a small, a middle and a large size: saturated at 293, 4608 and 65520 tokens, collapsed at
  2738, 16422 and 65536, the lowered bias at 584, 7164 and 65456.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw, and ranges are over both scored draws of every case.

- `hidden_states`, the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, 8 random outlier
  channels at 16 times the median scale, normalized to unit mean square, plus a mean of norm 17 shared by every token.
- `weight` follows per-tensor statistics of the trained gate weights (layers 1, 7, 13, 19 and 26 at the revision above,
  MIT license, read by byte ranges; the task holds no weight values): each expert's own part has norm `2.67 exp(0.187 z)`
  (the median own-part norm, and the standard deviation of its logarithm across experts), its columns scaled by
  `exp(0.073 z)`; a common row of 0.44 times that norm; and a component along the hidden states' mean that gives every
  token a logit of -5 plus the expert's offset (`0.15 z`). Per draw without a suffix, a token's logits have a median
  mean of -5.19 to -4.77 and a median standard deviation of 2.62 to 2.82; outside the `_saturated` cases they reach
  31.7 in magnitude.
- `e_score_correction_bias` is what auxiliary-loss-free balancing learns for this router (400 updates of
  `0.002 sign(mean load - load)` on 4096 drawn tokens), centred at zero, plus noise of `0.002 z`, rounded to bfloat16.
  It spans -0.622 to 0.241 in the cases without a suffix. The trained biases of all 26 MoE layers are centred at zero
  (means within 1.2e-5) with standard deviations of 0.027 to 0.066; every layer's 8th-largest bias is 0.034 or more.
- Exact ids: a token is redrawn, up to 100 times, when some chosen expert's selection score minus its tolerance is not
  above some other expert's plus its own (every chosen expert against every other). The tolerance is
  `sigmoid'(logit) x 4e-4 x` the token's RMS plus `2e-6` plus `2^-22 |c|`. Float32 implementations that accumulate the
  logits in other orders or splits, or take the sigmoid as `exp` or `exp2`, used at most 6.4% of it on every draw
  measured (Comparison). At most 2.35% of a draw's tokens are redrawn on the first pass.
- Experts 0 and 255 are chosen by some token in every draw: where the routing gives one of them no token, the generator
  moves the ordinary token with the lowest 8th selection score so that it chooses that expert (a least-norm change
  holding the other 255 logits).
- `_saturated`: one token in 16 (always the third-to-last, never the first or the last) is scaled by -32, so its logits
  reach -474.1 and 890.4 and its chosen scores are 1 or nearly 1; three more tokens are the least-norm hidden states
  whose logits all equal -25, -48 and -120 (the -120 token second-to-last), so the bias alone routes them: their 8
  scores sum to about 1e-11, 1.1e-20 (as large as the `1e-20`, whose value so sets that token's weights) and, in
  float32, 0.
- `_collapsed`: every token carries a component `16 v` that 4 random experts' rows read, raising their logits by 6 to 9;
  the busiest expert is in 83.1% to 99.1% of the tokens' top 8.
- `_negbias`: the bias is 1.5 lower, so every selection score is negative; each draw's lowest chosen selection score
  lies at -1.3203 to -1.2993 (0.163 or more in the other cases).

## Comparison

- `topk_ids` is compared exactly.
- `topk_weights` uses `sqnr` with `min_db: 110` instead of `baseline_relative`: a row holds 8 weights whose errors are
  the float32 logits' rounding passed through the sigmoid and the renormalization, and correct implementations that
  accumulate the 2304 products in another order need `k` up to 163 against the module's own error. The floor lies
  3.5 dB below the least accurate correct implementation measured, one running float32 sum per logit (113.5 dB, on a
  293-token `_saturated` draw whose -25 and -48 tokens pass their logits' error whole into their weights), among
  implementations with other accumulation orders and channel splits, a bfloat16 product with float32 output, the
  float64 product rounded once, the sigmoid as `exp` or `exp2` and the scaling or the sum in other orders, over both
  scored draws of every case and 4490 fresh draws (2400 of them of that case). The module reads 126.1 dB or more. At
  this floor a gain error of 1% (40 dB) fails, and so does one token's row of weights scaled by 0.8 at every size
  (63.2 dB at most on the scored draws).
- Implementations that round the logits to bfloat16, as pipelines that take a bfloat16 router GEMM output do, choose
  other experts in 134 of the 136 scored draws and read 17.2 to 64.7 dB: this bound and the exact ids reject them.
