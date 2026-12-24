# MoE router of MiniMax-M2.7, forward (bf16 hidden states, float32 weight, hidden 3072, 256 experts, top-8, no epsilon)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision
  `0a6536713b0b03f3be97494e5cf8d22f668a3164`): `config.json` gives `hidden_size` 3072, `num_local_experts` 256 and
  `num_experts_per_tok` 8; each of its 62 decoder layers has an MoE block. `router_jitter_noise` keeps its default 0.
- Block: `MiniMaxM2TopKRouter` (`src/transformers/models/minimax_m2/modeling_minimax_m2.py` lines 46-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `MiniMaxM2SparseMoeBlock`
  (lines 107-124), which owns the `e_score_correction_bias` buffer and passes it to the router's forward.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.48% of the model's training
  floor, 27% of it in the forward. Its top-8 choice can flip under rounding, so it is a task of its own: the routed
  experts take its outputs as given. The backward is a separate operator.
- Scenario: one group (no group step), no `routed_scaling_factor`, nothing added to the renormalizing sum (`eps0`),
  and the gate weight and bias in float32 (`fp32w`), as the checkpoint's safetensors headers store them.

## Interface

```text
logits[t]       = hidden_states[t] @ weight.T       float32 product (the module casts the hidden states to float32)
s               = sigmoid(logits[t]);   c = s + e_score_correction_bias        (selection scores)
S               = the 8 experts with the largest c
topk_weights[t] = s[S] / sum(s[S])                   float32; nothing added to the sum, no scaling factor
```

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 3072]` bfloat16, the gate `weight [256, 3072]` float32
  and `e_score_correction_bias [256]` float32 (the MoE block's buffer, an argument of the router's forward).
- Outputs: `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64. Each row lists its 8 experts in ascending id,
  each weight beside its expert, and a candidate must return that order (the module's `torch.topk(sorted=False)`
  leaves it unspecified; the task sorts). `router_logits`, which the MoE block discards, is not an output.
- How a kernel computes it is free (any accumulation order of the product, the sigmoid through `exp` or `exp2`, the
  choice fused into the product). The inputs keep every token's choice clear of float32 rounding (Inputs). Logits lie
  within +-120.01 and chosen ones at -88.08 or above; a chosen expert's float32 sigmoid below the normal range (the
  `_saturated` cases' -88 token) must be kept, not flushed to zero.

## Reference

`reference.py` is `MiniMaxM2TopKRouter.forward` (lines 54-64) in float64, the product taken in chunks of 32768
tokens, followed by the sort by expert id; nothing is rounded. Check: the pinned class, given the task's weight and
bias and run in float64 with its float32 cast promoted, chooses the reference's experts and gives its weights within
6.2e-16 relative on both draws of every case; as written it chooses the same experts, with weights within 1.9e-4.

## Baseline

`baseline/kernel.py` is `MiniMaxM2TopKRouter.forward` as Transformers runs it, with the weight and the bias passed in
and top-8 as a constant: a float32 copy of the hidden states, a float32 GEMM over all 256 experts, the float32
sigmoid, the bias added in float32, `torch.topk`, the gather and the division by the 8 scores' sum; `run()` then sorts
each row's (id, weight) pairs by id. No production kernel in this repository computes the whole router from the hidden
states, so the baseline is PyTorch and **the score is the speedup over this module.** The Transformers class, given
the task's float32 weight and bias, returns bitwise its outputs on every scored draw. Measured times (the evaluator's
amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.0607 | 0.0665 | 0.0914 | 0.131 | 0.193 | 0.329 | 0.613 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened, since the router acts on each
token alone: 1 x 128 to 8 x 8192. Seven timed cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768.
58 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed router (checked first). Across
the 65 cases:

- every residue of the token count modulo 32, and in each power-of-two bucket from 128 up (the last ending at 65536)
  every residue modulo 4 and a case whose last 128-token tile holds 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- counts 1, 2 and 3 past a multiple of 4096 (so also of 512, 1024 and 2048), short (4097, 8194, 20483) and large
  (57345, 61442, 53251), and 513, 1026 and 2051; 31 past a multiple of 2048 (2079, 63519); odd multiples of every
  power of two from 16 to 65536, those of 64 to 2048 both below 8192 and from 32768 up; 65535;
- each stress kind of Inputs (`_saturated`, `_collapsed`, `_negbias`, `_posbias`) in every power-of-two bucket.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw. Figures are over both scored draws of every case, logits in
float64 from the inputs; "ordinary" tokens exclude the `_saturated` stress tokens.

- `hidden_states`, the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, 8 random outlier
  channels at 16 times the median scale, normalized to unit mean square, plus a mean `m` of norm 20 shared by every
  token (largest magnitude 55.25).
- `weight` takes the config's `initializer_range` (0.02; the checkpoint's license is not Apache-2.0 or MIT, so no
  trained statistics are used), except that its component along `m` gives every token a logit of -3 plus the
  expert's offset, so that the chosen scores spread rather than sit near 1. In the cases without a suffix a token's
  logits have a median mean of -3.06 to -2.93 and a median standard deviation of 1.14 to 1.19 per draw; ordinary
  logits stay within 12.43 in magnitude, and the chosen scores' median per draw is 0.33 to 0.38.
- `e_score_correction_bias` is what auxiliary-loss-free balancing learns for this router (from zero, 400 updates of
  `0.002 sign(mean load - load)` on 4096 drawn tokens) plus noise of 0.002: -0.33 to 0.22, so selection scores take
  both signs. From 4093 tokens (collapsed cases aside) the busiest expert gets 1.21 to 1.44 times the mean load (3.84
  to 7.75 without the bias), and the bias changes the choice of 98.0% to 99.5% of the tokens.
- A token is redrawn, up to 100 times, when its choice is not clear: each chosen selection score minus its tolerance
  must exceed every other expert's plus its own, the tolerance being `sigmoid'(x) x 4e-4 x` the hidden state's RMS
  (the logit's float32 accumulation error) `+ 2e-6 + 2^-22 |c|`. Correct float32 implementations use at most 13.4% of
  it on every scored and fresh draw. A first pass redraws up to 3.91% of a draw's tokens (1.2% to 1.8% in the cases
  without a suffix from 4093 tokens).
- The first token's 8 experts always include expert 0 and the last token's expert 255: where the draw leaves one
  out, the token is swapped with the nearest ordinary token whose choice holds it (a row is drawn anew if none does).
- `_saturated`: one token in 16 (at least 2) is the least-norm change of a drawn hidden state that moves 1 or 2 random
  experts' logits to between 90 and 120 (chosen on every scored draw, with a float32 score of exactly 1) and 2 others'
  to between -120 and -90. Three more tokens are the least-norm hidden states whose 256 logits all equal -25, -50 and
  -88 (within 0.08 after the bfloat16 rounding), so that the bias alone routes them: their chosen scores, about 1e-11,
  2e-22 and (below float32's normal range) 6e-39, give weights of about 1/8 each. Logits reach -120.005 and 120.004.
- `_collapsed`: every token carries a component `16 v` along a random unit vector `v` orthogonal to `m`, and 4 random
  experts' rows read it, raising their logits by 6 to 9: the busiest expert is in every token's top 8.
- `_negbias` lowers the bias by 2: every selection score is negative, and each draw's lowest chosen one lies at
  -1.814 to -1.763. `_posbias` raises it by 8: selection scores lie at 7.67 to 9.05, where float32 holds them only to
  about 1e-6.

## Comparison

- `topk_ids` is compared exactly.
- `topk_weights` uses `sqnr` with a minimum of 96 dB instead of `baseline_relative`: the norm of the error against the
  reference rounded to float32 must stay below 10^(-96/20) of the reference's norm, and a non-finite weight fails. A
  weight's error is its logits' float32 accumulation error carried through the sigmoid and the division, so
  implementations summing in another order need up to 50 times the baseline's error (or its row's RMS) per element,
  and at `k = 8` up to 1.2% of the elements admitted, more than one token row. Correct implementations (accumulation
  orders down to one running float32 sum per logit, sums split over the channels, the weight split into three
  bfloat16 parts, the sigmoid through `exp` or `exp2`, scores and weights off by two units in the last place) read
  99.57 dB or more on both scored draws of every case and 6732 fresh draws; the floor is 3.57 dB below. They read
  least in the smallest `_saturated` cases, whose small-score tokens pass their logits' accumulation error whole into
  their weights. A uniform 1% gain reads 40.0 dB, and one token's weights scaled by 0.8 read 62.4 dB at most, so both
  fail every case.
