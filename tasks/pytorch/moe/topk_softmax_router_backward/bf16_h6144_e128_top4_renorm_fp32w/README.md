# Mistral Large 4 MoE router, backward (bf16 hidden states, float32 gate weight, hidden 6144, 128 experts, top-4)

## Census origin

- Subset `model`, model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `text_config`: `hidden_size` 6144, `n_routed_experts` 128,
  `num_experts_per_tok` 4, `n_group` 1, `topk_group` 1, `routed_scaling_factor` 1.0), phase `train`, direction
  `backward`.
- Block: `MistralLarge4TextTopkRouter`, the gate (`mlp.gate`) of `MistralLarge4TextMoE` in 71 of the 72 decoder layers.
  In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.95% of the model's training
  floor, 66% of that in its backward; the whole MoE block holds 72.2%.
- The router's top-4 choice can flip under rounding, so it is its own task; it takes the routed experts' gradient of the
  routing weights as `grad_topk_weights`.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 6144]` bfloat16, the gate `weight [128, 6144]` float32 (kept in float32
  by the model: `mlp.gate.weight` is in `_keep_in_fp32_modules_strict`) and `grad_topk_weights [T, 4]` float32, the
  gradient of the forward's `topk_weights`, each row in ascending expert id like the forward's outputs. Outputs:
  `grad_hidden_states [T, 6144]` bfloat16 and `grad_weight [128, 6144]` float32. No mutable state.
- The forward is recomputed from the inputs (nothing it saved is given): float32 logits `hidden_states @ weight^T`,
  their softmax over the 128 experts, the 4 largest, renormalized as `p / (sum(p) + 1e-20)` with scaling factor 1.0.
  With `w` a token's 4 weights and `g` its row of `grad_topk_weights`:

```text
grad_logits        = w * (g - sum(g * w)) at the 4 chosen experts, 0 at the other 124
grad_hidden_states = grad_logits @ weight                (rounded to bfloat16)
grad_weight        = grad_logits^T @ hidden_states       (float32)
```

- The choice of experts gets no gradient. The renormalized weights are the softmax of the 4 chosen logits; the
  `1e-20` is below float32 resolution beside the chosen probabilities' sum (at least 4/128).

## Reference

`reference.py` takes `torch.autograd.grad` through `MistralLarge4TextTopkRouter.forward`
(`src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 527-550 of the class at 514-550,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, with the softmax as
`exp(x - max) / sum` and the chosen ids sorted ascending before the weights are gathered. Nothing is rounded. Check:
Transformers' own module, built from the model's `text_config` with the task's weight and differentiated in float64 on
MI355X with its `.float()` casts promoted, gave `grad_weight` within a relative 1e-15 (in norm) of the reference and
bitwise its `grad_hidden_states` rounded to bfloat16, on both draws of every case.

## Baseline

`baseline/kernel.py` is the module's forward as Transformers runs it (weight passed in, configuration as constants);
`run()` sorts each row's (id, weight) pairs by expert id and takes the backward with `torch.autograd.grad`. On both
draws of every case it returns bitwise what the pinned module's `.backward()` returns on MI355X. It recomputes the gate
GEMM, the softmax and the top-k, then runs the softmax's backward over all 128 experts and two dense float32 GEMMs. No
production kernel in this repository computes the router's backward; **the score is the speedup over this port**.
Baseline times (amortized cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Case | 1 x 128 | 1 x 4093 | 1 x 5120 | 1 x 6144 | 1 x 8192 | 2 x 8192 | 15 x 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.171 | 0.425 | 0.477 | 0.532 | 0.671 | 1.135 | 1.975 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the router acts on
each token alone; the axis runs from 128 to 4 x 8192 = 32768 tokens. Seven timed cases (the table above, with the
inventory point 1 x 4093; 30720 tokens the largest timed); 46 more are correctness-only, up to the axis maximum (the
largest checked). Across all 53 cases:

- every residue of the token count modulo 32; every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 32768); every residue modulo 12 from 10000 tokens up;
- odd multiples of every power of two from 32 to 2048 both in [4096, 8192) and at 30720 to 32736;
- one, two and three tokens past a multiple of 4096 (also past 512, 1024 and 2048) at 4097-4099 and 28673-28675, and
  last 256-token tiles of 255 rows at 255 and 32767 tokens;
- `_saturated` cases at 996 and 25617 tokens and `_collapsed` ones at 2731 and 32768 (see Inputs).

## Inputs

All drawn by `inputs.py` (synthetic: the checkpoint's license gives no trained statistics); figures are measured on both
draws of every case.

- `hidden_states`: the post-attention norm's output, normal with per-channel scales `exp(0.5 z)`, 8 outlier channels at
  16 times the median scale, unit mean square, and a mean of norm 30 shared by every token. `weight`: normal with the
  config's `initializer_range` 0.02, each expert's row scaled by `exp(0.15 z)`. Loads are uneven: up to 34 experts
  receive no token below 4093 tokens and 2 at most from there up, and in 58 of the 106 draws some expert receives one
  token.
- Rows are redrawn when some chosen and some unchosen logit lie closer than the sum of their tolerances (each `2^-14`
  times the sum of `|hidden_states x weight|` over the channels plus 2e-6), so that logits erring by less than a
  tolerance choose the reference's experts; when the 4th logit lies more than 80 below the largest; and when the largest
  leads the second by more than 5, so no row's largest weight exceeds `1 / (1 + e^-5)` (nearer one-hot, the float32
  rounding of the cancelling `g - sum(g * w)` grows past the output's bfloat16 rounding).
- `grad_topk_weights`: a root mean square of `2^-14.7` per element (bfloat16 training with a token-mean loss), each
  token's row scaled by `exp(0.5 z)` with a component shared by its 4 values; one token in eight, never among the last
  8, is scaled by a further `2^-20`. A fair coin per draw, drawn after every other input, gives the whole draw a
  token-sum loss's magnitude, `2^12` times larger: 55 of the 106 scored draws, with both magnitudes among the cases
  from 16384 tokens up.
- `_saturated` cases move one token in 2048 (at least one) so that its 4 chosen logits peak between 96 and 127, and
  another so that its largest logit lies between -127 and -96; their `grad_topk_weights` rows are divided by their
  hidden states' root mean square, so that their terms in `grad_weight` are as large as other tokens'.
- `_collapsed` cases add to 2 experts' rows a component along the hidden states' mean direction that raises their
  logits by about 5 and 6 for every token: the busiest expert takes 90.2% to 97.3% of the tokens.

## Comparison

Correct implementations measured, on both draws of every case, the timed draws and 4244 fresh draws: the module's
chain, the closed form with dense or per-expert products, logits summed over channel blocks, the weights as the
softmax of the 4 chosen logits, `grad_weight` over token blocks, per expert or one token at a time in token order, and
the reference evaluated in float32.

`grad_hidden_states` keeps `baseline_relative` with `k = 2` (each element within twice the larger of the baseline's
error there and its row's error RMS, plus `2^-8 |y|`, and the bias test) but admits `max_violation_fraction: 1.0e-5`,
each admitted element within 16 times its bound: 7 elements at 128 tokens, 2013 (a third of a token row) at 32768. In
a row where `g - sum(g * w)` cancels to a few 1e-5 of `g`, the float32 rounding of `grad_logits` approaches the
output's bfloat16 rounding, and each implementation's error there is an independent sample: on a fresh 32768-token
`_collapsed` draw whose smallest row held `|grad_logits|` at 2.001e-5 of `|g|`, the softmax of the 4 chosen logits
put 16 elements past the bound (the largest needing `k = 2.719`) and 296 past `k = 1`; elsewhere no correct
implementation needed more than `k = 1.47`.

`grad_weight` uses `sqnr` with `min_db: 97`: the rows of experts no token chose hold only rounding residues (float64 in
the reference, float32 where the softmax over all 128 experts is differentiated, as the module does), so
`baseline_relative` compares noise with noise there: on scored draws one such implementation needed `k` up to 57.5,
and ones writing those rows as zeros failed its bias test on draws of 128 to 4093 tokens. The bound is
`20 log10(|y| / |a - y|) >= 97` over the whole output, `y` the reference rounded to float32; a non-finite element fails
either output. It lies at least 3 dB below the least accurate correct implementation: 100.716 dB, one token at a time on
a fresh 25617-token `_saturated` draw, where every implementation with the baseline's float32 logits read 100.71 to
100.77 dB. The baseline reads 106.2 to 129.1 dB on the scored and timed draws.

A gate weight rounded to bfloat16 in `grad_hidden_states`'s product, `grad_logits` rounded to bfloat16 in
`grad_weight`'s (54.0 to 57.3 dB) and a forward recomputed with a bfloat16 gate weight or bfloat16 logits (the choice
and the weights both taken from them) add roundings the module does not make; each fails every scored and timed draw.
