# MoE router of GPT-OSS-120B, forward (bf16, hidden 2880, 128 experts, top-4)

## Census origin

- Subset `model`, model `gpt_oss_120b` (`openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`,
  `config.json`: `hidden_size` 2880, `num_local_experts` 128, `num_experts_per_tok` 4), phase `train`, direction
  `forward`.
- Block: the router `GptOssTopKRouter` (`model.layers.*.mlp.router`) of `GptOssMLP`, in all 36 decoder layers; the
  checkpoint keeps its weight and bias in bfloat16. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens)
  the router holds 0.15% of the model's training floor, 83% of it in its backward; the whole `GptOssMLP` block 27.2%.
- The router's top-4 choice can flip under rounding, so it is its own task; the routed experts take its choice and
  weights as inputs.

## Interface

```text
router_logits[t] = hidden_states[t] @ weight^T + bias    bfloat16 operands, float32 sum with the bias, rounded to bf16
topk_ids[t]      = the 4 experts with the largest logits, in ascending expert id
topk_weights[t]  = softmax over those 4 logits (float32, rounded to bfloat16), each weight in its expert's slot
```

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 2880]`, `weight [128, 2880]` (`mlp.router.weight`) and
  `bias [128]` (`mlp.router.bias`), bfloat16. Outputs: `topk_weights [T, 4]` bfloat16 and `topk_ids [T, 4]` int64.
  No mutable state.
- A candidate must return each row's 4 experts in ascending expert id, each weight in the slot of its expert. The
  module's `torch.topk` lists them by decreasing logit; the baseline sorts each row's (id, weight) pairs by id.
- How a kernel forms the logits and weights is free if each logit is rounded at most once: to bfloat16 after the bias
  is added to the float32 product, as the module does, or not at all; any accumulation order; the softmax over the 4
  chosen logits or over all 128 renormalized over the chosen 4.
- The domain the cases cover: every logit lies within 300 of zero and every chosen one above -136, the rows' largest
  logits range from -128 to 127, a row's 4 chosen logits lie within 13 of its largest, and the choice is unambiguous at
  bfloat16 precision (Inputs).

## Reference

`reference.py` is `GptOssTopKRouter.forward` (`src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 126-130 of
the class at 117-130, huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64: the logits
with the bias, their top 4, the softmax over those 4 (written as `exp(x - max) / sum`), each row's (id, weight) pairs
sorted by id; nothing is rounded. Check: the pinned `GptOssTopKRouter` run in float64 on MI355X with the task's weight
and bias chose the same experts and gave weights within 4e-16 of `reference.py`'s on both draws of every case.

## Baseline

`baseline/kernel.py` is `GptOssTopKRouter.forward` as Transformers runs it, with the task's weight and bias passed in
and the top-k as a constant; `run()` then sorts each row's (id, weight) pairs by id and copies them into the outputs.
`softmax(..., dtype=bfloat16)` computes in float32 and rounds the weights to bfloat16. The pinned module itself, run in
bfloat16 on MI355X, returns bitwise the same outputs once sorted on both draws of every case.

No production kernel in this repository computes this router (a biased gate product, the top-4 choice and a softmax
over the chosen logits) from the hidden states. **The score is the speedup over this PyTorch module.** Measured times
(the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.0404 | 0.0464 | 0.0487 | 0.0582 | 0.0660 | 0.0843 | 0.1261 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the router acts
on each token alone: 1 x 128 to 8 x 8192. Seven timed cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and
32768 tokens (the largest timed). 45 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed
router (the largest checked, first). Across the 52 cases:

- every residue of the token count modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 65536), and an odd count in each bucket;
- tails of 1, 2 and 3 tokens past a multiple of 4096 (so of 512 to 2048 too) at 4097-4099 and at 61441, 57346 and
  53251; 65535 (255 past a multiple of 256); odd multiples of 16 at 2064, of 64, 256 and 1024 at 4160, 4352 and 5120
  (of 128, 512 and 2048 timed), and of each power of two from 32 to 2048 between 63488 and 65504;
- saturated rows (`_saturated`) at 1013 and 49164 tokens, a collapsed router (`_collapsed`) at 2731 and 65536.

## Inputs

Drawn by `inputs.py`, after per-tensor statistics of the trained checkpoint at the revision above (Apache-2.0, read
from byte ranges of its safetensors, layers 0, 5, ..., 35; the task holds no weight values). Figures are over both
draws of every case.

- `hidden_states`: the post-attention RMS norm's output: normal with per-channel scales `exp(0.15 z)` (the trained norm
  weights' log spread is 0.13 to 0.43) and 8 outlier channels at 5 times the median scale (the trained norm weights'
  largest value is 1.67 to 6.83 times their median), unit mean square, plus a component of norm `0.35 sqrt(2880)` along
  a direction every token shares (11% of the power). The largest |value| per draw is 14.93 to 27.63 outside the
  `_saturated` rows.
- `weight`: each expert's row is a small common row plus its own part, normal with column scales `exp(0.18 z)`, one
  column in 7 at `1.5 exp(0.5 z)`, and row scales `exp(0.17 z)`, after the trained weights' column-norm percentiles; the
  own parts are orthogonal to the hidden states' shared direction and give a token's logits a standard deviation of
  about 1.5 across the experts. `bias`: normal, mean -0.03, standard deviation 0.3.
- Outside the `_saturated` and `_collapsed` cases a token's largest logit (float64) has a median of 3.91 to 4.23 per
  draw and reaches 14.97; from 4093 tokens up the median first and fourth weights are 0.402 to 0.429 and 0.134 to 0.147,
  the busiest expert receives 3.04 to 5.88 times the mean load, and at most one expert none.
- Exact ids: rows are redrawn until every chosen logit, less its tolerance, exceeds every unchosen logit plus its
  tolerance: half a bfloat16 unit at the product's magnitude, half a unit at the logit's, and an accumulation tolerance
  of `2^-16` times the sum of `|hidden_states x weight|` over the channels. Rows are also redrawn while a chosen logit
  lies within its accumulation tolerance of the midpoint between two bfloat16 values, so that a kernel that accumulates
  in float32 in another order and rounds the logits to bfloat16 rounds the chosen ones as the module does. 30% to 48%
  of a draw's rows are redrawn on the first pass. On every draw the module's logits, float32 logits, split-K float32
  partial sums rounded to bfloat16 and the product rounded before the bias is added err by at most 0.99 of a tolerance
  at the chosen logits and the nearest unchosen one.
- `_saturated`: one token in 32 is moved along a combination of 4 random experts' rows so that their logits keep their
  spread below a largest one between 96 and 127; another one in 32 likewise and then along the combination that lowers
  every logit alike, to a largest logit between -127 and -96 (measured: 96.00 to 126.99 and -127.14 to -95.92). The
  rows' maxima span more than 192, past float32 `exp`'s range on both sides, so only a shift that follows each row keeps
  them finite. Their largest weights have a median of 0.556 to 0.605 per draw (0.408 to 0.436 in the other rows).
- `_collapsed`: 4 experts' rows also read the hidden states' shared direction, which raises their logits by about 3.5 to
  5 for every token; the busiest expert receives 27.3 to 30.1 times the mean load (32 is the most possible).

## Comparison

- `topk_ids` is compared exactly.
- `topk_weights` uses `baseline_relative` with `k = 4` (the default is 2) and no violations: each weight within 4 times
  the larger of the baseline's error at that element and the whole output's error RMS (a row of 4 is too short for its
  own), plus one bfloat16 rounding of the reference. `k` is the smallest at which every correct implementation measured
  stays within the bound with its errors doubled, on both draws of every case and 7372 fresh draws of all cases. They
  keep the logits in float32, or round them to bfloat16 after accumulating in another order (Triton `tl.dot`, split-K
  float32 partial sums), and take the softmax over the chosen 4 (`exp` or `exp2`) or over all 128 renormalized. Their
  largest error, less the output rounding, is 1.78 times the larger of the baseline's error there and its RMS (the
  softmax over all 128 from bfloat16 logits); their mean errors stay below 0.94 of the bias test's threshold.
  Rounding the product to bfloat16 before adding the bias, a rounding the module does not do, fails on 100 of the 104
  scored draws.
