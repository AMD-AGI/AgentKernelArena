# DeepSeek-V3 MoE router, backward (bf16, hidden 7168, 256 experts in 8 groups, top-4 groups, top-8)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`: `hidden_size` 7168, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `n_group` 8, `topk_group` 4, `routed_scaling_factor` 2.5, `norm_topk_prob` true) and `deepseek_v3_2`
  (`deepseek-ai/DeepSeek-V3.2` at `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`, the same constants; its
  `DeepseekV32TopkRouter`, `modeling_deepseek_v32.py` lines 498-536, runs the same code).
- Block: the router `DeepseekV3TopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 120-158 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the router holds 1.95% of DeepSeek-V3's training floor, 66% of it in the
  backward (1.54% of DeepSeek-V3.2's).

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and `weight [256, 7168]`, bfloat16; the buffer
  `e_score_correction_bias [256]` and `grad_topk_weights [T, 8]` (the forward's `topk_weights` gradient, each row in
  ascending expert id), float32.
- Outputs: `grad_hidden_states [T, 7168]` and `grad_weight [256, 7168]`, bfloat16; no mutable state. With each
  token's 8 experts recomputed from the inputs (the choice gets no gradient), `s` the chosen experts' sigmoid scores,
  `D = sum(s) + 1e-20`, `g` the token's `grad_topk_weights` row:

```text
grad_logits[t, e]  = 2.5 / D * (g_e - sum_j g_j s_j / D) * s_e * (1 - s_e) at the 8 chosen experts, 0 elsewhere
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- `e_score_correction_bias` is a buffer (`nn.Buffer`) that only enters the discrete choice: the model does not
  train it by gradient, and it gets no gradient output. Nothing the forward saved is given (activation
  recomputation). Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for
  a kernel that recomputes the logits in float32 as the module does; logits lie within +-120.1.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV3TopkRouter.forward` (lines 133-158; the
module's float32 casts become float64), the token rows in chunks of 32768; nothing is rounded. Check:
Transformers' `DeepseekV3TopkRouter` and `DeepseekV32TopkRouter` in float64 (casts promoted), differentiated with
`.backward`, matched it within 6.4e-16 (`grad_hidden_states`) and 6.8e-15 (`grad_weight`) of each gradient's largest
element on both draws of seven cases (128 to 65536 tokens, every stress kind among them).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `DeepseekV3TopkRouter.forward` as
Transformers runs it: it recomputes the float32 logits, the sigmoid, the grouped top-k and the renormalization, runs
their backward and two GEMMs in float32, and rounds both gradients to bfloat16 (the operands' dtype). No production
kernel computes this backward, so **the score is the speedup over this port**. Times (the evaluator's amortized
cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.209 | 0.409 | 0.662 | 1.104 | 2.017 | 3.821 | 5.622 | 7.354 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone;
128 to 65536 tokens (8 x 8192), 75 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case, 65536, has a collapsed
  router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
  1, 2 and 3 tokens past a multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535;
  odd multiples of every power of two from 16 to 65536, those of 32 to 2048 both between 4096 and 8192 and between
  32768 and 65536.
- Stresses, in a small and a large case each: saturated tokens (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536), every selection score negative (`_negbias`: 1068, 65408) and selection scores near 11
  (`_posbias`: 487, 65280).

## Inputs

All synthetic, drawn by `inputs.py` (the checkpoint's license gives no trained statistics); figures are measured on
both draws of every case.

- `hidden_states`, `weight` and `e_score_correction_bias` as in the forward task: hidden states normal with
  per-channel scales `exp(0.5 z)`, 8 outlier channels at 16 times the median scale and a shared mean `m` of norm 30;
  weight rows of standard deviation `1.5 / sqrt(7168)` scaled by `exp(0.2 z)` plus `-3 m / |m|^2` (logits centre near
  -3: a draw's median token mean logit lies between -3.10 and -2.88 outside `_collapsed`); the bias learned by
  auxiliary-loss-free balancing plus noise of 0.002 (from 4093 tokens up, outside `_collapsed`, the busiest expert
  receives 1.20 to 1.50 times the mean load and the least used 0.56 to 0.81 times).
- Exact choice, the forward's redraw rule: a row is redrawn unless each kept group's score minus its tolerance exceeds
  each dropped group's plus its own, and each chosen selection score minus its tolerance exceeds each unchosen
  kept-group one plus its own; a logit's tolerance is `2^-16` times the sum of `|hidden_states x weight|` (the
  module's float32 product in any accumulation order), a score's the sigmoid's largest change over it plus
  `2e-6 + 2^-22 |c|` for its value `c`, a group's its two largest. The first pass redraws 0.67% to 5.43% of a draw's
  rows.
- `grad_topk_weights`: normal, rows scaled by `exp(0.5 z)` with a shared component, root mean square
  `2^-21 sqrt(7168)` (a token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a token-sum
  loss: 66 of the 150 scored draws, 10 of the 32 from 32768 tokens up). One token in 8 on average is `2^-20` smaller
  and one in 64 (at least one) exactly zero, never a pinned or constructed token (below). Last, a drawn nonzero row
  is redrawn, its scale kept, while some chosen expert's `g_i - sum(g s) / D` lies within `1e-3` of the row's root
  mean square, where the renormalization's backward cancels (the first pass redraws up to 2.02% of a draw's rows).
- The first and the last token of every case are pinned: least-norm hidden states whose logits are all -12 except
  two at 3, expert 0 (first token) or 255 (last) and its group's expert with the largest bias, so those experts are
  chosen whatever the bias; their `grad_topk_weights` rows are `0.5 sqrt(T)` and `-0.25 sqrt(T)` times the root mean
  square above at those two experts (the lower id first) and 0 elsewhere, unequal so that the renormalization's
  backward cancels at none of their 8 experts.
- `_saturated` cases move 1 or 2 random experts' logits of one token in 16 (at least 2) to between 90 and 120 and 2
  others' to between -120 and -90 (`exp` overflows float32 on both sides; the raised experts are chosen with a score
  of exactly 1 in float32). Four more tokens are moved by the least-norm change of their drawn hidden states that sets
  all 256 logits to -25, -48, -88 and -120 (not the least-norm states themselves, which are parallel), so the bias
  alone routes them: the first's gradient is a softmax's over its chosen logits, the second's chosen scores sum to
  about the `1e-20` (its gradient depends on that value), the third's (float32 subnormals) to far less, and the
  fourth's are 0 in float32. The saturated and the four constructed tokens' gradient rows are divided by their
  hidden state's RMS.
- `_collapsed` cases make a random expert's row read the mean direction (`+4 m / |m|^2`, a logit near 4): the busiest
  expert receives 69.7% to 99.9% of the tokens. `_negbias` subtracts 1.5 from the bias (same routing, every selection
  score negative, chosen ones down to -1.190); `_posbias` adds 11 (selection scores 10.58 to 12.31, where float32
  keeps about 1e-6).

## Comparison

Both outputs use the default bound, `baseline_relative` with `k = 2` and no admitted violation: each element within
twice the larger of the baseline's error there and its row's error RMS, plus `2^-8` of the reference's magnitude, and
the mean error unbiased against the baseline's. A row of `grad_weight` is one expert's, held to its own error level
however few tokens chose it; a row exactly zero in both the reference and the baseline (an expert no token chose, a
token left out of the loss) takes the whole output's error RMS. Correct implementations keep float32 up to each
output's single rounding but round at other points; those measured form the logits in other accumulation orders or
channel splits, as a running sum or a float64 product rounded once, take an `exp2` sigmoid and an `s sigmoid(-x)`
derivative, the renormalization's backward in closed or autograd form, `grad_hidden_states` gathered over the 8
experts and `grad_weight` by per-pair float32 atomics or token blocks. Over both draws of every case and 4458
named fresh draws they needed `k` of at most 0.361 (`grad_hidden_states`) and 0.761 (`grad_weight`), and 0.996 on the
-120 tokens' rows, whose float32 gradient underflows to zero as the baseline's does; their bias stayed within 0.78
of the bias test's threshold. Logits rounded to bfloat16, and `grad_logits` rounded to bfloat16 for bfloat16 GEMMs,
are reduced precision against the module's float32 and fail every scored draw.
