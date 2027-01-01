# Kimi K2 / Kimi K2.5 MoE router, backward (bf16, hidden 7168, 384 experts in one group, top-8, routed scaling 2.827)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `kimi_k2` (`moonshotai/Kimi-K2-Instruct` at revision
  `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5` at
  `4d01dfe0332d63057c186e0b262165819efb6611`, `text_config`), both `DeepseekV3ForCausalLM` with the same router
  constants: `hidden_size` 7168, `n_routed_experts` 384, `num_experts_per_tok` 8, `n_group` = `topk_group` = 1,
  `routed_scaling_factor` 2.827, `norm_topk_prob` true.
- Block: the router `DeepseekV3TopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 120-158 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the router holds 2.50% of each model's training floor, 66% of it in the
  backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and the gate's `weight [384, 7168]`, bfloat16;
  `e_score_correction_bias [384]` and `grad_topk_weights [T, 8]` (the forward's `topk_weights`' gradient, each row in
  ascending expert id), float32.
- Outputs: `grad_hidden_states [T, 7168]` and `grad_weight [384, 7168]`, bfloat16; no mutable state. With the 8 experts
  recomputed from the inputs (the choice gets no gradient), `s` their float32 sigmoid scores, `D = sum(s) + 1e-20` and
  `g` the token's row of `grad_topk_weights`:

```text
grad_logits[t, e]  = 2.827 / D * (g_e - sum_j g_j s_j / D) * s_e * (1 - s_e) at the 8 chosen experts, 0 at the other 376
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- `e_score_correction_bias` is a buffer (`nn.Buffer`) entering only the integer choice: it gets no gradient. Nothing
  the forward saved is given (activation recomputation). Input domain: each row's 8 chosen experts clear every other
  one by the margin under Inputs, and no token's renormalization gradient and no expert's `grad_weight` row nearly
  cancels (held on every draw); the logits of the scored draws lie between -120.2 and 120.1 (saturated tokens), the
  range the cases cover.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV3TopkRouter.forward` (lines 133-158), its
float32 casts promoted, each row's ids sorted; nothing is rounded. Check: Transformers' own module, built from each
model's configuration, given the task's weight and bias, run in float64 with its casts promoted and differentiated with
`.backward()`, matched it within 1e-15 of each gradient's largest element on both draws of five cases
(128 to 4155 tokens, every stress but `_biashi` among them).

## Baseline

`baseline/kernel.py` is `DeepseekV3TopkRouter.forward` as Transformers runs it (weight and bias passed in, the
configuration as constants), differentiated with `torch.autograd.grad`: it recomputes the forward the choice needs (a
float32 product over all 384 experts, sigmoid, top-k, gather, renormalization), runs its backward in float32 into a
dense `grad_logits [T, 384]`, and the two float32 products, each cast once to bfloat16. One change: the module's top-k
lists a row's ids in a run-to-run order on MI355X, so the ids are sorted right after it. It is bitwise reproducible.
Production routers fuse at most the score path's backward, from saved forward state, and leave both products to a
GEMM library; none computes this whole backward, so **the score is the speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 384 | 1536 | 3072 | 4093 | 6144 | 8192 | 12288 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.205 | 0.257 | 0.490 | 0.787 | 0.999 | 1.371 | 1.756 | 2.540 | 3.317 | 6.438 | 9.596 | 12.622 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened. 128 to 65536 tokens (8 x 8192), 72 cases.

- Twelve performance cases (also checked): the table's sizes, 4093 the inventory point. The largest checked case,
  65536 tokens, has a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 to 65536 every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past
  multiples of 512 to 4096, short and above 32768; odd multiples of every power of two from 16 to 65536, those of 32
  to 2048 from 4128 to 6144 and from 63488 to 65504 (the weight gradient sums over tokens), those of 64 to 2048 from
  192 too; 31 past a multiple of 2048 (2079, 32799); 65535 and 65450 below the maximum.
- Stresses: saturated and built tokens (`_saturated`), and the bias offsets `_biaslo` and `_biasdeep`, in every
  power-of-two range; `_biashi` in four of them; a collapsed router (`_collapsed`: 768, 16492 and 65536).

## Inputs

All synthetic, drawn by `inputs.py` (the checkpoints' license gives no trained statistics).

- `hidden_states`: post-norm, per-channel scales, 8 outlier channels and a mean of norm 30 every token shares.
  `weight`: the config's `initializer_range` 0.02, rows scaled by `exp(0.2 z)`, logits of mean about -3 and spread
  about 1.9. `e_score_correction_bias`: learned by auxiliary-loss-free balancing, centred, plus 0, 32 (`_biashi`),
  -1.5 (`_biaslo`: every selection score negative on the scored draws) or -9.34 (`_biasdeep`: a row's 8th largest at
  -8.95 to -8.45).
- Exact choice: a row is redrawn unless each chosen selection score minus its tolerance exceeds each unchosen one plus
  its own, pair by pair: how far the sigmoid moves when the logit moves by `2^-16` times `sum |hidden_states x weight|`,
  plus `2e-6` and `2^-23` of the score (its float32 rounding). It redraws 1.6% to 3.4% of a free draw's rows (cases
  from 1000 tokens).
- The first token is moved (least-norm, no random numbers) so that expert 0 is among its 8 (its logit 0.5 to 3 above
  the token's largest chosen one), the last token likewise onto the last expert; their gradient rows are 16 times
  larger: both edge experts' rows of `grad_weight` and both edge tokens carry signal in every draw.
- `grad_topk_weights`: normal, rows scaled by `exp(0.5 z)` with a shared component, root mean square `2^-14.6` (a
  token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a token-sum loss): 70 of the 144
  scored draws, 12 of the 20 largest. One token in 8 on average is `2^-20` smaller and one in 64 (at least one)
  exactly zero, never the first or last token. A row whose renormalization gradient `g_e - sum_j g_j s_j / D` lies
  within 1% of the root mean square of its 8 values at a chosen expert is drawn again (4.8% to 6.5% of a draw's rows
  from 1000 tokens). Last, where an expert's `grad_weight` row (float64) has a norm below a quarter of the root sum of
  squares of its tokens' terms (`grad_logits` times the hidden state: a row of a few built tokens, whose hidden states
  are nearly parallel, can cancel), the nonzero gradient rows of its tokens are drawn again (on no scored draw).
- `_saturated`: one token in 16 (at least 2) has 1 or 2 logits moved to 90-120 and 2 others to -120 to -90
  (least-norm, other logits kept), and 8 built least-norm tokens whose logits are given: every logit -60 or -120, a
  faint token (chosen logits about -20 to -23.5), five whose chosen scores sum to 0.24 to 4.1 times `1e-20`; their
  gradient rows are divided by their hidden state's root mean square.
- `_collapsed`: 4 random experts' rows also read the hidden states' mean direction, so that their logits are about
  3, 3.5, 4 and 4.5 plus their own spread for every token: the busiest expert is in the top 8 of 96.7% to 99.9% of
  the tokens.

## Comparison

Both outputs use the default bound, `baseline_relative` with `k = 2` and no admitted violation: each element within
twice the larger of the baseline's error there and the RMS of the baseline's error over its row, plus `2^-8` of the
reference's magnitude, and the mean error must pass the bias test (or stay within twice the baseline's mean error plus
5 times the error's RMS over the square root of the element count). A row with fewer than 8 elements nonzero in the
reference or the baseline (a token left out of the loss, an expert no token chose) takes the whole output's error RMS
instead. A row of `grad_weight` is one expert's, so each expert is held to its own error level whatever its load.

The baseline keeps float32 up to each output's single rounding. Implementations that do too (float32 logits in other
accumulation orders, split over the channels, summed one product at a time or from the float64 product rounded once;
the sigmoid through `exp2`; the renormalization's derivative in closed form; `grad_hidden_states` summed over the 8
chosen experts' weight rows; `grad_weight` accumulated per token in token order, as float32 atomics do, or in partial
sums over 4096-token blocks; float64 products rounded once) kept every element within 0.61 of its bound and their bias
within 0.85 of the test's threshold, over both scored draws of every case and 4849 named fresh draws (2100 of them
`_saturated` draws of 150 to 513 tokens). Logits rounded to bfloat16 before the sigmoid, and `grad_logits` staged in
bfloat16 for bfloat16 products, add roundings the module does not make: each fails every one of the 144 scored draws.
