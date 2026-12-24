# MoE router of Kimi-Linear-48B-A3B, backward (bf16, hidden 2304, 256 experts in one group, top-8, routed_scaling_factor 2.446)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `kimi_linear_48b_a3b` (`moonshotai/Kimi-Linear-48B-A3B-Instruct`
  at revision `e1df551a447157d4658b573f9a695d57658590e9`): `hidden_size` 2304, `num_experts` 256, `num_experts_per_token`
  8, `num_expert_group` 1, `topk_group` 1, `moe_renormalize` true, `routed_scaling_factor` 2.446; 26 of its 27 decoder
  layers have an MoE block.
- Block: `KimiLinearTopkRouter` (`src/transformers/models/kimi_linear/modeling_kimi_linear.py` lines 719-757 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `KimiLinearMoE`.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.40% of the model's training
  floor, 64.3% of it in the backward. The routed experts' backward returns the gradient of the routing weights, which
  this task takes as `grad_topk_weights`.

## Interface

```text
forward (recomputed): logits = hidden_states @ weight.T (float32 accumulation); s = sigmoid(logits)
  S = the 8 experts with the largest s + e_score_correction_bias, in ascending id;  D = sum(s[S]) + 1e-20
  topk_weights = 2.446 * s[S] / D
backward, g = grad_topk_weights[t] (ascending expert id):
  grad_s[S]        = 2.446 / D * (g - sum(g * s[S]) / D);   grad_logits[t, S] = grad_s * s * (1 - s), 0 elsewhere
  grad_hidden_states[t] = grad_logits[t] @ weight;   grad_weight = sum over t of grad_logits[t]^T hidden_states[t]
```

- Inputs (T = `n_tokens`, 128 to 65536): the forward's `hidden_states [T, 2304]`, `weight [256, 2304]` and
  `e_score_correction_bias [256]` (bfloat16), and `grad_topk_weights [T, 8]` float32, each row in ascending expert id
  as the forward lists its `topk_weights`.
- Outputs: `grad_hidden_states [T, 2304]` and `grad_weight [256, 2304]`, bfloat16. The correction bias is a buffer
  (`nn.Buffer`) that the module does not train by gradient, and the choice of experts gets none; nothing the forward
  saved is given, so a kernel recomputes the logits and the choice.
- A kernel keeps the logits, `grad_logits` and both products at float32 precision (any accumulation order, dense or
  over the 8 chosen experts, atomics included) and rounds each output once. Logits reach 120 in magnitude (Inputs),
  where `exp` overflows float32 on both sides.

## Reference

`reference.py` takes `torch.autograd.grad` through `KimiLinearTopkRouter.forward` (lines 732-757) in float64, in chunks
of 32768 tokens, the choice under `no_grad` and the sort by expert id as in the forward; nothing is rounded. Check: the
pinned module, built from `config.json`, run in float64 with its float32 casts promoted and differentiated with
`.backward()`, matched it to 1.2e-15 of `grad_hidden_states`' largest element and 8.5e-15 of `grad_weight`'s on both
draws of 8 cases (128 to 65536 tokens, every stress of Inputs).

## Baseline

`baseline/kernel.py` is `KimiLinearTopkRouter.forward` as Transformers runs it (weight and bias passed in, the
configuration as constants); `run()` makes the hidden states and the weight autograd leaves, sorts each row's (id,
weight) pairs by id and takes `torch.autograd.grad` with `grad_topk_weights`: it recomputes the float32 GEMM over all
256 experts, the sigmoid, the choice and the weights, then runs autograd's float32 backward (two dense GEMMs over the
256 experts) and the casts to bfloat16. No production kernel in this repository computes this backward, so **the score
is the speedup over this module.** The bfloat16 Transformers module, differentiated with `.backward()`, returns bitwise
its gradients on those 16 draws. Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.189 | 0.192 | 0.256 | 0.361 | 0.501 | 0.827 | 1.48 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened: 1 x 128 to 8 x 8192. Seven timed
cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768. 61 more are correctness-only, up to the axis
maximum, 65536 tokens with a collapsed router (checked first). Across the 68 cases:

- every residue of the token count modulo 32; in each power-of-two bucket from 128 up (the last ending at 65536),
  every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
- counts 1, 2 and 3 past a multiple of 4096 short (4097, 8194, 12291) and large (61441, 57346, 53251), and past
  multiples of 512 to 2048 (513, 1026, 2051); an odd multiple of every power of two from 32 to 2048 both in 4096-8191
  and from 62464 up (and of 16 and of 4096 to 65536); 31 past a multiple of 2048 (2079, 63519);
- each stress of Inputs at a small, a middle and a large size: saturated at 293, 4608 and 65520 tokens, collapsed at
  2738, 16422 and 65536, the lowered bias at 584, 7164 and 65456.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw, and ranges are over both scored draws of every case.

- `hidden_states`, `weight` and `e_score_correction_bias` as in the forward: the post-attention RMS norm's output
  (per-channel scales `exp(0.5 z)`, 8 outlier channels at 16 times the median scale, unit mean square, a mean of norm 17
  shared by every token); gate rows from per-tensor statistics of the trained weights (an own part of norm
  `2.67 exp(0.187 z)` with columns scaled by `exp(0.073 z)`, a common row of 0.44 times that norm, and a component
  along the mean giving every logit about -5); the bias learnt by auxiliary-loss-free balancing, centred at zero. In
  the cases without a suffix the bias spans -0.637 to 0.244 (a standard deviation of 0.122 to 0.176 per draw), wider
  than the trained layers' biases (standard deviations of 0.027 to 0.066).
- Exact choice: a token is redrawn, up to 100 times, when some chosen expert's selection score minus its tolerance is
  not above some other expert's plus its own; the tolerance is `sigmoid'(logit) x 4e-4 x` the token's RMS plus `2e-6`
  plus `2^-22 |c|`. An ordinary token is also redrawn when its largest chosen logit leads the second by more than 5:
  one expert then holds nearly all of the weight and `g - sum(g * s) / D` cancels to a few float32 units, which moves
  correct implementations' results by a bfloat16 rounding. At most 8.46% of a draw's tokens are redrawn on the first
  pass (1.29% to 3.01% from 4093 tokens on, the cases without a suffix). Experts 0 and 255 are chosen by some token in
  every draw (a least-norm change of one ordinary token where needed).
- `grad_topk_weights` models the routed experts' gradient: RMS `2^-15.4` (a token-mean loss without loss scaling),
  each token's row scaled by `exp(0.5 z)` and its 8 values sharing a component; one token in 8 (never one of the last
  8) is a confident one, 2^-20 smaller; a fair coin per draw scales the whole draw by 2^12 (a token-sum loss): the
  draws from 53251 tokens up take it in 10 of 28. Last, one token in 64 (at least one; never the first or one of the
  last 8) has an exactly zero row (left out of the loss). `grad_logits` at the chosen experts has an RMS of 8.2e-7 to
  2.2e-6 in token-mean draws (float16's normal range starts at 6.1e-5) and reaches 0.444 in token-sum draws.
- `_saturated`: one token in 16 (always the third-to-last, never the first or the last) is moved so that 1 or 2
  experts' logits lie at 90 to 120 (a float32 score of exactly 1, no gradient) and 2 others' at -120 to -90; its
  gradient row is divided by its hidden state's RMS. Three more tokens are the least-norm hidden states whose logits
  all equal -25, -60 and -120 (the -120 token second-to-last; its float32 scores and gradient are 0), their gradient
  rows 2^-8 smaller.
- `_collapsed`: 4 random experts' logits raised by 6 to 9 on every token; the busiest expert is in 90.5% to 99.7% of
  the tokens' top 8. `_negbias`: the bias is 1.5 lower, every selection score negative; each draw's lowest chosen
  selection score lies at -1.3202 to -1.2889 (0.152 or more in the other cases).

## Comparison

Both gradients keep the default bound (`baseline_relative`, `k` 2, no admitted violation): each element within twice
the larger of the baseline's error there and the RMS of the baseline's errors over its row, plus `2^-8` of the
reference's magnitude, and the mean error must pass the bias test. A row with fewer than 8 elements that are nonzero
in the reference or the baseline (tokens left out of the loss, experts no token chose) takes the RMS over the whole
output instead. `grad_weight` is so bounded expert row by expert row, whatever an expert's load. The baseline rounds
each output once from float32; implementations that keep float32 precision until that rounding (other accumulation
orders and channel splits of the logits, the sigmoid as `exp2`, `grad_s` in other forms, `grad_hidden_states` over the
8 chosen experts in either order, `grad_weight` by float32 atomics or partial sums, float64 products rounded once)
need `k` of at most 0.996 on `grad_hidden_states` and 0.75 on `grad_weight`, with bias statistics at most 0.76 of the
test's threshold, over both scored draws of every case and 1344 fresh draws. Rounding the recomputed logits,
`grad_logits` or the sum over the 8 experts to bfloat16 adds roundings the module does not do; such implementations
fail every scored draw.
