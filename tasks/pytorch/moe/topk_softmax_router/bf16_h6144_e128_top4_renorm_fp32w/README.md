# Mistral Large 4 MoE router, forward (bf16 hidden states, float32 gate weight, hidden 6144, 128 experts, top-4)

## Census origin

- Subset `model`, model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `text_config`: `hidden_size` 6144, `n_routed_experts` 128,
  `num_experts_per_tok` 4, `n_group` 1, `topk_group` 1, `routed_scaling_factor` 1.0), phase `train`, direction
  `forward`.
- Block: `MistralLarge4TextTopkRouter`, the gate (`mlp.gate`) of `MistralLarge4TextMoE` in 71 of the 72 decoder layers.
  In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.95% of the model's training
  floor (66% of that in its backward) and the whole MoE block 72.2%.
- The router's top-4 choice can flip under rounding, so it is its own task; the routed experts take its
  `topk_ids` and `topk_weights` as inputs.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 6144]` bfloat16 and the gate `weight [128, 6144]` float32 (the model
  keeps it in float32: `mlp.gate.weight` is in `_keep_in_fp32_modules_strict`). Outputs: `topk_weights [T, 4]` float32
  and `topk_ids [T, 4]` int64. No mutable state. For each token `t`:

```text
logits  = hidden_states[t] @ weight^T                 float32 product, [128]
probs   = softmax(logits)                             float32
ids     = the 4 experts with the largest probs
weights = probs[ids] / (sum of probs[ids] + 1e-20) * 1.0
```

- A candidate must write each row's 4 expert ids in ascending order, each weight in its expert's slot. The module's
  `torch.topk(sorted=False)` leaves the order of a row's 4 entries open; the task fixes it, so ids and weights are
  compared pair by pair.
- With one group the module's group selection keeps every expert, and the routed scaling factor is 1.0. The weights
  equal the softmax of the 4 chosen logits, so a kernel need not form the softmax over all 128 experts.

## Reference

`reference.py` is `MistralLarge4TextTopkRouter.forward`
(`src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 527-550 of the class at 514-550,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64: the product, the softmax as
`exp(x - max) / sum`, the group step, the top-4, the renormalization; the ids are sorted ascending before the weights
are gathered. Nothing is rounded. Check: Transformers' own module, built from the model's `text_config` with the task's
weight and run in float64 on MI355X with its `.float()` casts promoted, chose the same experts in every row of both
draws of every case, with weights within a relative 6.4e-16.

## Baseline

`baseline/kernel.py` is the module's forward as Transformers runs it, with the weight passed in and the configuration
as constants; `run()` sorts each row's (id, weight) pairs by expert id and drops the logits the module also returns.
On both draws of every case it returns bitwise what the pinned module returns on MI355X after the same sort. It casts
the hidden states to a float32 copy, runs a float32 GEMM, then the softmax, the group step, the top-k and a few small
kernels. No production kernel in this repository computes the router at this granularity (the gate product with the
selection); the PyTorch port is the baseline, and **the score is the speedup over it**. Baseline times (amortized
cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Case | 1 x 128 | 1 x 768 | 1 x 1536 | 1 x 4093 | 1 x 6144 | 1 x 8192 | 2 x 8192 | 15 x 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.096 | 0.112 | 0.130 | 0.182 | 0.216 | 0.251 | 0.423 | 0.742 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the router acts on
each token alone; the axis runs from 128 to 4 x 8192 = 32768 tokens. Eight timed cases (the table above, with the
inventory point 1 x 4093; 30720 tokens the largest timed); 42 more are correctness-only, up to the axis maximum (the
largest checked). Across all 50 cases:

- every residue of the token count modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 32768); every residue modulo 12 from 10000 tokens up;
- odd multiples of 64, 128, 256, 512, 1024 and 2048 both at 6144 tokens or fewer and at 30720 to 32704;
- one, two and three tokens past a multiple of 4096 (also past 512, 1024 and 2048) at 4097-4099 and 28673-28675, and
  last 256-token tiles of 255 rows at 255 and 32767 tokens;
- `_saturated` cases at 996 and 25617 tokens and `_collapsed` ones at 2731 and 32768 (see Inputs).

## Inputs

All drawn by `inputs.py`; the checkpoint's license gives no trained statistics, so every input is synthetic. Figures
are measured on both draws of every case (in float64 from the inputs as drawn).

- `hidden_states`: the post-attention norm's output, normal with per-channel scales `exp(0.5 z)` and 8 outlier
  channels at 16 times the median scale, unit mean square, plus a mean shared by every token (norm 30, a random
  direction), which gives each expert's logits an offset of its own.
- `weight`: normal with the config's `initializer_range` 0.02, each expert's row scaled by `exp(0.15 z)`. A token's
  logits have a standard deviation (divisor n - 1) of 1.63 to 1.79 across the experts (a draw's median over its tokens,
  outside the `_collapsed` cases), and their largest magnitude outside the `_saturated` cases reaches 13.48. Loads
  are uneven: outside the `_collapsed` cases the busiest expert receives 4.6 to 12.7 times the mean load, and up to
  27 experts receive no token (2 at most from 4093 tokens up).
- Near ties: a row is redrawn when some chosen and some unchosen logit lie closer than the sum of their tolerances, each
  `2^-14` times the sum of `|hidden_states x weight|` over the channels plus 2e-6, so that logits erring by less than a
  tolerance choose the reference's experts: the float32 logits of the correct implementations under Comparison erred by
  at most 0.2 of a tolerance on every draw measured. Rows whose 4th logit lies more than 80 below their largest are
  redrawn too. The first pass redraws 2.74% to 5.24% of the rows of a draw from 996 tokens up (up to 9.03% below).
- `_saturated` cases move one token in 2048 (at least one) toward 4 random experts' rows, so that their largest logit
  lies between 96 and 127 with the 4 keeping their own spread, and another token likewise and then along the
  combination of all experts' rows that lowers every logit alike, so that its largest logit lies between -127 and -96.
  The rows' largest logits so span more than 192 in every draw: neither an unshifted softmax nor one shifted by a
  single constant keeps every row within float32's `exp` range. A row's 4th logit lies at most 10.31 below its largest.
- `_collapsed` cases add a component `16 v` (a random unit vector) to every token and `(5, 6) / 16 v` to 2 random
  experts' rows, raising their logits by about 5 and 6: the busiest expert takes 86.7% to 98.5% of the tokens.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 94` instead of `baseline_relative`: a
weight's error is its logits' float32 accumulation error, which differs with the order of the sums, and rows of 4
elements take the whole output's error RMS in the element-wise bound: one running float32 sum per logit, a correct
implementation, puts up to 20.6% of the weights past it at `k = 8` and fails 63 of the 100 scored draws there. The bound
is `20 log10(|y| / |a - y|) >= 94` over the whole output, `y` the reference rounded to float32; a non-finite weight
fails. The floor lies at least 3 dB below the least accurate correct implementation measured, on both draws of every
case, the timed draws and 8380 fresh draws: float32 GEMMs in other orders and over token blocks, the product split over
the channels, one running float32 sum per logit, a float64 product rounded once, the top-4 chosen on the logits with the
weights as the softmax of the 4 chosen logits, the weight split into three bfloat16 terms, and the reference evaluated
in float32. The least, 97.473 dB, is one running float32 sum per logit on a fresh 996-token `_saturated` draw; the
baseline reads 107.3 to 127.6 dB on the scored and timed draws.

Logits computed with the gate weight rounded to bfloat16, or rounded to bfloat16 themselves (a bfloat16 gate GEMM), add
a rounding the module does not make: with the weights taken from those logits, both fail every scored and timed draw
through `topk_weights` (57.2 dB at most), and both choose other experts on many draws (the bfloat16 weight on 102 of the
290, which fail through `topk_ids` even with the weights taken from float32 logits); a gate weight rounded to TF32
reads 63 to 79 dB. These precision shortcuts are rejected. A softmax without its maximum subtracted fails both draws of
each `_saturated` case.
