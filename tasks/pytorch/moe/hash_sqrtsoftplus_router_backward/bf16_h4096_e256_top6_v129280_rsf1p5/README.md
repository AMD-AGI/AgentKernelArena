# DeepSeek-V4-Flash hash-routing MoE router, backward (bf16, hidden 4096, 256 experts, top-6, vocabulary 129280, routed scaling 1.5)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `deepseek_v4_flash` (`deepseek-ai/DeepSeek-V4-Flash` at
  revision `60d8d70770c6776ff598c94bb586a859a38244f1`: `hidden_size` 4096, `n_routed_experts` 256,
  `num_experts_per_tok` 6, `scoring_func` `sqrtsoftplus`, `routed_scaling_factor` 1.5, `vocab_size` 129280,
  `num_hash_layers` 3, so MoE layers 0 to 2 route by hash).
- Block: the router `DeepseekV4HashRouter` (`model.layers.{0,1,2}.mlp.gate`,
  `src/transformers/models/deepseek_v4/modeling_deepseek_v4.py` lines 1098-1126 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the three hash routers hold 0.0087% of DeepSeek-V4-Flash's training floor
  (94 us), 78% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` and `weight [256, 4096]`, bfloat16; `input_ids [T]` int64
  (in `[0, 129280)`); the hash table `tid2eid [129280, 6]` int64 (6 distinct expert ids in `[0, 256)` per token id);
  `grad_topk_weights [T, 6]` bfloat16, the gradient of the forward's `topk_weights`, each row in ascending expert id.
- Outputs: `grad_hidden_states [T, 4096]` and `grad_weight [256, 4096]`, bfloat16; no mutable state. With each
  token's 6 experts `tid2eid[input_ids[t]]`, their logits `x`, scores `s = sqrt(softplus(x))`,
  `D = sum(s) + 1e-20` and `g` the token's `grad_topk_weights` row:

```text
grad_logits[t, e]  = 1.5 / D * (g_e - sum_j g_j s_j / D) * sigmoid(x_e) / (2 s_e)   at the 6 experts, 0 elsewhere
                     (PyTorch's softplus is the identity above 20, where sigmoid(x_e) becomes 1)
grad_hidden_states = grad_logits @ weight
grad_weight        = grad_logits^T @ hidden_states
```

- `tid2eid` is a buffer (`nn.Buffer`, int64) that only selects experts and `input_ids` are indices: the model trains
  neither by gradient, and neither gets a gradient output. Nothing the forward saved is given (activation
  recomputation). The module rounds the logits, the softplus, the square root and every step of its backward to
  bfloat16; keeping any of them in float32 is as correct.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `DeepseekV4HashRouter.forward` (lines 1117-1126),
the token rows in chunks of 32768; nothing is rounded. Check: Transformers' `DeepseekV4HashRouter` in float64 with
the task's weight and table, differentiated with `.backward`, matched it within 6.6e-16 (`grad_hidden_states`) and
9.7e-15 (`grad_weight`) of each gradient's largest element on both draws of seven cases (128 to 65536 tokens, every
stress kind).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `DeepseekV4HashRouter.forward` as
Transformers runs it in bfloat16 (the score function `ACT2FN["sqrtsoftplus"]`, `SqrtSoftplusActivation` in
`src/transformers/activations.py` lines 217-221, written as `F.softplus(logits).sqrt()`): it recomputes the bfloat16
logits of all 256 experts, their scores and the renormalized weights, puts each row's (id, weight) pairs in ascending
expert id, and runs the backward in bfloat16 with two bfloat16 GEMMs. It returns bitwise the Transformers module's
gradients on every scored draw. No production kernel computes this backward, so **the score is the speedup over
this port**. Times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.133 | 0.134 | 0.162 | 0.219 | 0.248 | 0.351 | 0.579 | 0.963 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone;
128 to 65536 tokens (8 x 8192), 69 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536,
  with a collapsed token stream.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1,
  2 and 3 tokens past a multiple of 4096 (4097, 8194, 16387, 53251, 57346, 61441), 5 and 6 past one (4101, 61446) and
  1-3 past a multiple of 512 to 2048 (513, 1026, 2051); 31 past a multiple of 2048 (2079, 63519); 65535; 49196 (16428
  past 32768); odd multiples of every power of two from 16 to 32768, those of 32 to 2048 both at 4128-6144 tokens and
  at 63488-65504.
- Stresses, in a small and a large case each: saturated and deep-tail rows (`_saturated`: 617, 16379, 63519), a
  collapsed token stream (`_collapsed`: 2120, 65536) and one repeated token id (`_repeated`: 12358, 49196).

## Inputs

Drawn by `inputs.py`; statistics of the trained checkpoint's three hash layers (MIT license; per-tensor shape
statistics only, the task holds no weight or table values) set the shapes. Figures are measured on both scored
draws of every case, logits in float64 from the bfloat16 inputs.

- `hidden_states`, `weight`, `input_ids` and `tid2eid` as in the forward task: post-norm rows of norm about 16.6
  with per-channel scales, 8 outlier channels and a shared mean; gate rows whose mean logit is -2 (outside the stress
  cases a draw's median looked-up logit lies between -2.19 and -1.77); Zipf token ids over a table of 6 distinct
  experts per id (from 4093 tokens up the busiest expert gets 2.7 to 5.1 times the mean load). The first token's id
  is 0 and the last token's 129279 (the table's first and last rows, which hold expert 0 and expert 255); both
  tokens' 6 logits are set to 1.5, -1, 0.5, -2, -0.5 and 2 in ascending expert id (within 0.02).
- `_saturated`: one token in 16 has two logits moved, to 92-108 and to 14-90 (exp passes float32's range above 88.7
  and float16's above 11.09); two tokens have all logits over -24 to -16; one in 64 (at least 16) all over -85 to -81
  and one in 256 (at least 4) all over -88.5 to -87.5 on bfloat16's grid, where softplus and `sigmoid`, about
  `exp(x)`, are subnormal (the module's bfloat16 softplus too) and the scores, about `exp(x / 2)`, are not. Logits
  reach -88.52 and 108.0; a token keeps its norm unless its target logits need a longer row (up to 19.53).
  `_collapsed`: 90% of the tokens carry one of three ids (the busiest expert gets 30.4% to 60.5% of the tokens).
  `_repeated`: one id over a run of all but `T // 64` tokens (98.4% to 98.6% of the tokens).
- `grad_topk_weights`: normal with a component shared by a token's 6 values, each token scaled by `exp(0.5 z)`,
  root mean square `2^-15` (a token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a
  token-sum loss: 76 of the 138 scored draws, 18 of the 32 from 32768 tokens up). The saturated tokens' rows are 16
  times larger and the two exponential-tail rows 2 times. The first and the last token's rows are `0.5 sqrt(T)`
  times the root mean square with alternating signs (+, -, +, -, +, - in ascending expert id): each carries 10.2% to
  23.5% of `grad_hidden_states`' energy. Last, among the other ordinary tokens, one in 8 on average is `2^-20`
  smaller (a confidently predicted token) and `max(1, T // 64)` are exactly zero (left out of the loss).

## Comparison

Both outputs use `sqnr` instead of `baseline_relative`: `grad_hidden_states` at least 29 dB and `grad_weight` at least
34.5 dB, `20 log10(|y| / |a - y|)` over the whole output, `y` the reference rounded to bfloat16; a non-finite element
fails. The module runs its whole backward in bfloat16, so implementations that round at fewer of its points (its
forward roundings with a float32 backward, for example) carry errors several times its own in some rows, and on the
scored draws need `k` up to 21 on `grad_hidden_states` and 40 on `grad_weight` under the per-element bound, past its
limit of 8. Rule: each floor at least 3 dB below the least accurate correct implementation over both draws
of every case and 11372 named fresh draws. Those measured keep float32 throughout (as per-token products, atomics
in token order or whole GEMMs), or the module's bfloat16 logits, scores or whole forward with a float32 backward,
with `grad_logits` rounded to bfloat16 for bfloat16 GEMMs or not, and the module's bfloat16 chain with the scaling
applied before the renormalization. The least accurate reached 32.33 dB (`grad_hidden_states`) and 37.93 dB
(`grad_weight`); the baseline reads at least 37.2 and 41.7 dB on the scored draws. On every scored draw both floors
reject the first or the last token's gradient row left out or scaled by 0.8, every drop of the last `T mod B` tokens
(B from 4 to 256), a zeroed row of expert 0 or 255 in `grad_weight`, and a gradient read from another row of the
table; on every `_saturated` draw they reject a denominator constant of 1e-18 or more, a subnormal `sigmoid` flushed
to zero, and the logits clamped from below at -87 or above or from above at 88 or below.
