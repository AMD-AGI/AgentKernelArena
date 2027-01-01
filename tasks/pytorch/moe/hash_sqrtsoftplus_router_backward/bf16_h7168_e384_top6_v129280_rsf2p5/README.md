# DeepSeek-V4-Pro hash-routing MoE router, backward (bf16, hidden 7168, 384 experts, top-6, vocabulary 129280, routed scaling 2.5)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `deepseek_v4_pro` (`deepseek-ai/DeepSeek-V4-Pro-0813` at
  revision `72e1d3230f6c080a530b0a1d46f8eb4602340597`, `config.json`: `hidden_size` 7168, `n_routed_experts` 384,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 2.5, `vocab_size` 129280,
  `num_hash_layers` 3).
- Block: the router of the first three MoE layers, `DeepseekV4HashRouter` (`model.layers.{0,1,2}.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1098-1126 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`; score function `SqrtSoftplusActivation`,
  `src/transformers/activations.py` lines 217-221); this task is its vector-Jacobian product. In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) the hash router holds 0.0048% of DeepSeek-V4-Pro's training floor
  over its 3 layers, 79% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and `weight [384, 7168]`, bfloat16; `input_ids [T]` and the
  frozen hash table `tid2eid [129280, 6]` (6 distinct expert ids in `[0, 384)` per row), int64;
  `grad_topk_weights [T, 6]`, bfloat16, the gradient of the forward's `topk_weights`, each row in ascending expert id.
- Outputs: `grad_hidden_states [T, 7168]` and `grad_weight [384, 7168]`, bfloat16; no mutable state. With each token's
  6 experts `tid2eid[input_ids[t]]` in ascending id, `x` their logits, `s = sqrt(softplus(x))`, `D = sum(s) + 1e-20`
  and `g` the token's `grad_topk_weights` row:

```text
grad_s[t, e]       = 2.5 / D * (g_e - sum_j g_j s_j / D)
grad_logits[t, e]  = grad_s[t, e] * softplus'(x_e) / (2 s_e) at the 6 experts, 0 at the other 378
                     softplus'(x) = sigmoid(x), and 1 above PyTorch's threshold of 20
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- `tid2eid` is a buffer (`nn.Buffer`) that only selects the experts: the model does not train it by gradient, and
  `input_ids` are indices, so neither gets a gradient. Nothing the forward saved is given (activation recomputation).
  The module rounds every step of its forward and backward to bfloat16; an implementation that keeps any of them in
  float32 is correct as well. Input domain: every router logit (all 384 experts') of -81.1 or more (the draws reach
  -81.01).

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV4HashRouter.forward` (lines 1117-1126), the
token rows in chunks of 32768; nothing is rounded. Check: Transformers' `DeepseekV4HashRouter` built with these
constants and given the task's weight and table, run in float64 and differentiated with `.backward`, matched it within
3.9e-16 (`grad_hidden_states`) and 7.2e-15 (`grad_weight`) of each gradient's largest element on both draws of eight
cases (128 to 65536 tokens, every stress kind among them).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `DeepseekV4HashRouter.forward` as
Transformers runs it in bfloat16: it recomputes the bfloat16 logits of all 384 experts, the softplus, square root,
gather and renormalization, runs their backward in bfloat16 and the two GEMMs of `grad_logits` with the weight and the
hidden states, and returns both gradients in bfloat16. No production kernel computes this backward, so **the score is
the speedup over this port**. Times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 4093 | 12288 | 24576 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.140 | 0.297 | 0.475 | 0.805 | 1.301 | 1.692 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128
to 65536 tokens (8 x 8192), 67 cases.

- Six timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536, with
  a collapsed token stream.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens;
  last tiles of 12 and 9 tokens (140, 32777); 1, 2 and 3 tokens past multiples of 512 to 4096 (513, 1026, 2051, 4097,
  12291, 16386, 53251, 61441); 31 past a multiple of 2048 (8223, 63519); 65535 (last tiles of 63, 127 and 255 tokens);
  odd multiples of every power of two from 16 to 65536, those of 32 to 2048 both between 4096 and 8192 and between
  63488 and 65504.
- Stresses, in a small and a large case each: saturated and deep-tail tokens (`_saturated`: 1021, 64566), a collapsed
  token stream (`_collapsed`: 2731, 65536) and one repeated token id (`_repeated`: 12014, 65535).

## Inputs

All drawn by `inputs.py`; figures are measured on both draws of every case.

- `hidden_states`: the post-attention RMS norm's output, synthetic, of norm about 11.0 (each token within 1.1% of its
  draw's median); `weight`: the trained hash-layer gates' shape statistics (from the MIT-licensed checkpoint at the
  revision above; no values kept), logits about -2 +- 2; `input_ids`: Zipf-distributed token ids; `tid2eid`: 6
  distinct experts per row with the trained tables' spread of the experts' shares. Pinned in every draw, without
  random numbers: the first token carries token id 0 and the last id 129279, table row 0 holds expert 0 and the last
  row expert 383, and these two tokens' 6 looked-up logits are -1, -2.5, -2, -3, -1.5 and -0.5 in ascending expert id;
  the first and last hidden channel have 4 times the median channel scale and the gate's first and last column 4 times
  their factor, so both gradients' first and last columns carry a fixed share of their energy.
- `grad_topk_weights`: normal, each row scaled by `exp(0.5 z)` with a component its 6 values share, of root mean
  square `2^-21 sqrt(7168)` (a token-mean loss in bfloat16 without loss scaling) or, by a fair coin per draw, `2^12`
  times that (a token-sum loss: 74 of the 134 scored draws, 16 of the 32 from 32768 tokens up); a row is capped at 3
  times that RMS. The pinned first and last token carry `+0.5 sqrt(T)` and `-0.25 sqrt(T)` times the RMS at their
  first and last slot (expert 0's, expert 383's) and 0 elsewhere, 8.3% to 19.2% of `grad_hidden_states`' energy each.
  One token in 64 (at least one, never a pinned or constructed token) has an exactly zero row, a token left out of the
  loss.
- `_saturated` cases: one token in 16 has two of its experts' logits raised, one to between 92 and 108 (`exp`
  overflows float32 past 88.7) and one to between 14 and 90 (across softplus's threshold), its gradient row 16 times
  larger; two tokens have all logits over -24 to -16 (the exponential tail), their rows 2 times larger; one token in
  64 more (at least 16) has all 384 logits over -81 to -77 on bfloat16's grid, where the module's backward stays
  finite. The looked-up logits of these cases reach -81.01 and 107.99.
- `_collapsed` cases: 90% of the tokens carry one of three token ids (the busiest expert receives 30.29% to 60.68% of
  the tokens); `_repeated` cases: one token id on a run of all but `n_tokens // 64` tokens (98.47% to 98.54%).

## Comparison

Both outputs use `sqnr` instead of the default `baseline_relative`: at least 35.2 dB for `grad_hidden_states` and 37.1
dB for `grad_weight`, `20 log10(|y| / |a - y|)` over the whole output against the reference rounded to bfloat16, and
any non-finite element where the reference is finite fails. The module's backward rounds every step to bfloat16, so an
implementation that rounds at other points carries an independent error about as large as the baseline's, and per
element correct implementations needed `k` up to 72.1 (`grad_hidden_states`) and 101.4 (`grad_weight`), past the
framework's largest `k` of 8. Rule: each floor at least 3 dB below the least accurate correct implementation over both
draws of every case and 5248 named fresh draws. Those measured keep the module's bfloat16 steps or float32 ones but
round at other points: float32 throughout, the reference evaluated in float32, the module's bfloat16 forward with a
float32 backward (float32 or bfloat16 GEMMs), the module's bfloat16 arithmetic in the closed-form order,
`grad_hidden_states` gathered over the 6 experts with `grad_weight` by per-pair float32 sums, and split-K logits. The
least accurate read 39.583 dB and 40.542 dB; the baseline reads 40.0 dB and 41.1 dB or more on the scored draws.
Through the pinned tokens, a zeroed or 0.8-scaled first or last row of `grad_hidden_states`, a zeroed first or last
row of `grad_weight` and the first or last token left out of both gradients fail every scored draw.
