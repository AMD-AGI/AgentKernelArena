# MiMo-V2-Flash MoE router, forward (bf16 hidden states, float32 weight, hidden 4096, 256 experts in one group, top-8)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `mimo_v2_flash`: `XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d` (`hidden_size` 4096, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `n_group` 1, `topk_group` 1, `norm_topk_prob` true, `routed_scaling_factor` null, which the configuration class
  turns into 1.0; 47 of the 48 decoder layers have an MoE block).
- Block: the router `MiMoV2FlashTopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 129-167 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), which `MiMoV2FlashMoE` calls before its routed experts. In the Census
  v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 1.22% of the model's training floor, 65% of
  it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` bfloat16, the gate's `weight [256, 4096]` and the
  `e_score_correction_bias [256]` buffer, both float32 as the checkpoint stores them and the model keeps them.
- Outputs: `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64; no mutable state. For each token:

```text
router_logits = hidden_states[t] @ weight^T             float32 (the module casts the hidden states to float32)
s             = sigmoid(router_logits)
c             = s + e_score_correction_bias            selection scores, float32
chosen        = the 8 experts with the largest c       (one group of all 256 experts: the group step keeps all)
topk_weights  = s[chosen] / (sum(s[chosen]) + 1e-20) * 1.0      (routed_scaling_factor)
```

- Each row lists its 8 experts in ascending expert id, each weight in its expert's slot; a candidate must write that
  order (the module's `torch.topk(sorted=False)` leaves it unspecified). The module's `router_logits`, which
  `MiMoV2FlashMoE` discards, are not an output.
- Input domain, held on every draw: each row's top 8 is unambiguous by the margin under Inputs, and the logits stay
  within the range given there.

## Reference

`reference.py` is `MiMoV2FlashTopkRouter.forward` (lines 142-167) in float64 (its float32 casts made float64),
each row's pairs sorted by id; nothing is rounded. Check: Transformers' own module, built from the model's
`config.json` with the task's weight and bias and run in float64 with its casts promoted, chose the same experts in
every row of both draws of seven cases (128 to 41013 tokens, every stress kind) with weights within 5.93e-16
relative; with the casts in place it chose the same experts.

## Baseline

`baseline/kernel.py` is `MiMoV2FlashTopkRouter.forward` as Transformers runs it, with the weight and bias passed in
and the configuration as constants: a float32 copy of the hidden states, a float32 GEMM, the sigmoid, the trivial
group step, `torch.topk`, the gather and the renormalization in float32; `run()` then sorts each row's (id, weight)
pairs by id. No production kernel computes the gate product with the selection and the weights (AITER's biased
grouped top-k takes given logits), so **the score is the speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 12288 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.104 | 0.116 | 0.153 | 0.214 | 0.302 | 0.406 | 0.920 | 1.339 | 1.755 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 67 cases.

- Nine performance cases (also checked): 128, 512, 2048, 4093 (the inventory point), 8192, 12288 (3 x 4096), 32768,
  49152 (6 x 8192) and 64512 (63 x 1024). The largest checked case is the axis maximum, 65536, with a collapsed
  router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up, every
  residue modulo 4 and last 128-token tiles of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1-3 tokens past a
  multiple of 4096 (4097-4099, 61441-61443) and past 512, 1024 and 2048 (513, 1025, 2050); odd multiples of every
  power of two from 16 to 65536, those of 64 to 2048 both below 4096 and from 63488 up; 2079 and 63519 (31 past a
  multiple of 2048); 255, 383, 32767 and 65535.
- Stresses, each in a small and a large case: saturated tokens (`_saturated`: 1021, 41013), negative selection
  scores (`_negbias`: 718, 45148), selection scores of both signs (`_mixedbias`: 691, 53228), a collapsed router
  (`_collapsed`: 2731, 65536).

## Inputs

All drawn by `inputs.py`; figures are over both scored draws of every case.

- `hidden_states`: the post-attention RMS norm's output, synthetic: normal, each channel scaled by `exp(0.5 z)`, 8
  outlier channels at 16 times the median scale, unit mean square, plus a component of norm 22 every token shares
  (the residual stream's mean direction).
- `weight`: per-tensor statistics of the trained router (byte ranges of the MIT-licensed checkpoint at the revision
  above; no weight values in the task): per-expert parts of norm `1.74 exp(0.185 z)` with columns scaled by
  `exp(0.167 z)`, one common row, and a component along the mean direction that gives every token logits of about -3.
- `e_score_correction_bias`: DeepSeek-V3's auxiliary-loss-free balancing learned on this router (400 steps of
  `0.002 sign(mean load - load)`) plus a common offset of 9 (the median of five trained layers' offsets): it spans
  8.55 to 9.28 outside `_negbias` and `_mixedbias`. Its spread (standard deviation 0.097 to 0.127 per draw) follows
  the synthetic router's load imbalance; the trained biases' bfloat16 grid of repeated values is not reproduced. From
  4093 tokens up the busiest expert of the plain cases receives at most 1.56 times the mean load.
- Eight pinned tokens per draw (never among the first and last 8) are moved so that their top 8 is a fixed set: ids
  0-7, 248-255, the block edges 0, 63, 64, 127, 128, 191, 192 and 255, the runs 28-35, 60-67, 124-131 and 188-195,
  and every eighth id from 64 to 120.
- Exact ids: a row is redrawn unless each chosen selection score minus its tolerance exceeds each other expert's plus
  its own, pair by pair. A logit's tolerance is `2^-16 sum |hidden_states x weight|` over the channels, a selection
  score's is `sigmoid'(logit)` times that plus `2e-6 + 2^-22 |c|`. Float32 implementations with other accumulation
  orders or channel splits, three bfloat16 parts of the weight or the float64 product, and an `exp2` sigmoid stay
  within 0.125 of every tolerance on every scored draw. The redraw changes 0.38% to 4.2% of a draw's rows.
- Logits (float64 from the inputs) lie within [-434, 532]: in the `_saturated` cases they reach -433.5 and 531.0, in
  every other case they lie within [-21, 16].
- `_saturated` cases scale one token in 16 (at least 2) by -32, so `exp` overflows float32 on both sides of the
  sigmoid, and add a token whose 256 logits are all about -120 (scores that underflow to 0 in float32: the `1e-20`
  turns 0 / 0 into 0); the 41013-token case adds two more, at about -48 (8 scores summing to about the `1e-20`, so
  that its value sets the weights, about 0.07 each) and -25 (weights of about 1/8).
- `_negbias` lowers the bias by 11: every selection score is negative, the chosen ones down to -1.80. `_mixedbias`
  leaves out the offset (the bias spans -0.398 to 0.241): every row has selection scores of both signs.
- `_collapsed` adds `16 v` to every token, which 4 experts' rows read with weights `(6, 7, 8, 9) / 16`: the busiest
  expert is in the top 8 of 93.7% to 99.99% of the tokens.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 116` (the default is `baseline_relative`
with `k = 2`): the error's norm over the whole output stays 116 dB below the norm of the reference rounded to
float32. One SQNR has no bias test, but at this floor a 1% gain error (40 dB) fails, and so does one token row
scaled by 0.8 or zeroed, at every size (62.7 dB at most on the scored draws).

- Why not per element: the baseline's error is its GEMM's float32 accumulation error carried through the sigmoid
  and the renormalization, and a correct kernel accumulates in another order: at `k = 8` a running float32 sum over
  the channels needs up to 0.85% of the elements admitted on fresh draws of 530 to 8219 tokens, more than a row of
  8 at 128 tokens.
- Rule: at least 3 dB below the least accurate correct implementation over both scored draws of every case and 3770
  named fresh draws (3460 of them of 1021 tokens or fewer). Measured: float32 logits in other accumulation orders and
  channel splits, from three bfloat16 parts of the weight or the float64 product, `exp` and `exp2` sigmoids,
  reciprocal and reordered renormalizations, float16-staged hidden states. The least accurate, a running float32 sum
  with an `exp2` sigmoid and the 8 scores summed in decreasing order, read 119.34 dB on a fresh 129-token draw; the
  baseline 124.18 dB or more on the scored draws.
- Reduced precision against the module's float32 product, left out of that set: two bfloat16 parts of the weight
  (114 of the 134 scored draws fail, 114.6 dB at worst) and logits rounded to bfloat16 (the chosen experts change
  in 116 of them).
