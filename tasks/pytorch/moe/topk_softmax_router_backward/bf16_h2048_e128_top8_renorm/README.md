# MoE router of Qwen3-30B-A3B and Qwen3-Omni-30B-A3B, backward (bf16, hidden 2048, 128 experts, top-8, renormalized)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at
  `26291f793822fb6be9555850f06dfe95f2d7e695`, its thinker's `text_config`). Both `config.json` give `hidden_size` 2048,
  `num_experts` 128, `num_experts_per_tok` 8 and `norm_topk_prob` true; each of their 48 decoder layers has an MoE
  block.
- Block: `Qwen3MoeTopKRouter` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 250-268 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `Qwen3MoeSparseMoeBlock`;
  Qwen3-Omni's thinker runs the same code as `Qwen3OmniMoeThinkerTextTopKRouter`
  (`src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py` lines 1343-1361).
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.77% of each model's training
  floor, 78.5% of it in the backward. This is the vector-Jacobian product of the `topk_softmax_router` forward; the
  routed experts' backward returns the gradient of the routing weights, which this task takes.

## Interface

```text
recomputed:  logits = hidden_states @ weight.T (bfloat16), p = softmax(logits) in float32,
             S = the 8 experts with the largest p, w = p[S] / sum(p[S])   (float32, before the cast to bfloat16)
grad_logits[t, S]     = w * (g - sum(g * w))        g = grad_topk_weights[t]; 0 at the other 120 experts
grad_hidden_states[t] = grad_logits[t] @ weight;    grad_weight = sum over t of grad_logits[t]^T hidden_states[t]
```

- Inputs (T = `n_tokens`, 128 to 65536): the forward's `hidden_states [T, 2048]` and `weight [128, 2048]`, and
  `grad_topk_weights [T, 8]`, the gradient of the forward's `topk_weights` in its order (each row in ascending expert
  id), all bfloat16. Nothing the forward saved is given: an implementation recomputes the logits and the choice.
- Outputs: `grad_hidden_states [T, 2048]` and `grad_weight [128, 2048]`, bfloat16. The choice of experts gets no
  gradient. No mutable state.
- How a kernel computes it is free: logits in bfloat16 or float32, the softmax over all 128 experts or over the
  chosen 8, `grad_logits` dense or 8 values per token, the products dense or gathered, any accumulation order. The
  inputs keep every token's choice clear of rounding (Inputs); a token's largest logit lies between -128 and 128.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3MoeTopKRouter.forward` (lines 259-268) in float64, in chunks
of 32768 tokens; it writes the renormalized probabilities as the softmax of the 8 chosen logits, the same function,
so the other 120 logits get an exactly zero gradient. Nothing is rounded. Check: both pinned classes, given the
task's weight, run in float64 with the softmax's float32 `dtype` promoted and differentiated with
`.backward(grad_topk_weights)` after the sort by id, agree with it to below 1.1e-15 of each output's largest element
on both draws of 7 cases (128 to 12288 tokens, every router kind); with the float32 softmax left in place, to 4.3e-7.

## Baseline

`baseline/kernel.py` is `Qwen3MoeTopKRouter.forward` as Transformers runs it, with the weight passed in, top-8 and
`norm_topk_prob` as constants; `run()` sorts each row's (id, weight) pairs by id and takes `torch.autograd.grad` of the
result given `grad_topk_weights`. It recomputes the bfloat16 gate product, the float32 softmax over 128 experts, the
top-8 and their renormalization, then runs the backward autograd takes: the renormalization's and the softmax's
backward over all 128 experts in float32, `grad_logits` cast to bfloat16 and two bfloat16 GEMMs over all 128 experts.
No production kernel in this repository computes this backward, so the baseline is PyTorch and **the score is the
speedup over this module.** Both bfloat16 Transformers classes, differentiated with `.backward()`, return bitwise its
gradients on every scored draw. Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.131 | 0.120 | 0.138 | 0.172 | 0.185 | 0.249 | 0.364 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened: 1 x 128 to 8 x 8192. Seven timed
cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768. 51 more are correctness-only, up to the axis
maximum, 65536 tokens with a collapsed router (checked first). Across the 58 cases:

- every residue of the token count modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 65536) and every residue modulo 12 from 10000 tokens up; an odd count in every bucket;
- counts 1, 2 and 3 past a multiple of 4096 (so also of 512, 1024 and 2048), short (4097 to 4099) and large (53249,
  57346, 61443, with `_hardtail`); odd multiples of every power of two from 16 to 65536, those of 32 to 2048 both in
  4096-8191 and in 32768-65536; 143, 255 and 65535 (`_hardtail`, 255 past a multiple of 256);
- each router kind of Inputs at a small, a middle and a large size: collapsed at 297, 2731 and 65536 tokens,
  saturated at 200, 1239, 12288, 65024 and 65472; `_outliers` at 5120 and 63488.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw, and ranges are over both scored draws of every case.

- `hidden_states` and `weight` as in the forward (the gate weight's shapes follow per-tensor statistics of the trained
  `Qwen/Qwen3-30B-A3B` weights, Apache-2.0; the task holds no weight values), except that the 8 outlier channels are
  token-sparse spikes: one token in 32 on average carries them at 8 times the median channel scale, with fixed signs.
  `_outliers` cases keep them on every token instead.
- A token is redrawn, up to 100 times, when its choice is not clear (each chosen logit minus its tolerance must exceed
  every other logit plus its own, the tolerance being half a bfloat16 unit at the logit's magnitude plus `2^-16` times
  the sum of `|hidden_states x weight|` over the channels), when a chosen logit of magnitude 1 or more lies within that
  accumulation term of a bfloat16 rounding midpoint, when the 9th logit lies more than 80 below the largest, or when
  the largest weight lies within 2^-16 of 1. 40% to 59% of a draw's tokens are redrawn on the first pass.
- `_saturated`: one token in 16 is scaled by 3 and moved along the direction that raises all 128 logits alike, its
  largest logit drawn between 90 and 120, or between -120 and -90 (89.94 to 120.02 and -120.01 to -89.97 in float64);
  the second- and third-to-last tokens are always one of each, the last never. Their `grad_topk_weights` rows are
  divided by their hidden state's RMS and scaled by 2^-3.
- `_collapsed`: as in the forward; the busiest expert is in 96.7% to 99.9% of the tokens' top 8.
- `grad_topk_weights` stands for `grad_out . expert_output`: normal with a component shared by a token's 8 values
  (correlation 1/3), each token scaled by `exp(0.5 z)`; RMS 2^-15 (a token-mean loss in bfloat16 training without loss
  scaling) or 2^-3 (a token-sum loss), by a fair coin per draw (token-sum in 51 of the 116 scored draws, 16 of the 28
  from 32768 tokens up). One token in 8 on average is a further 2^-20 smaller (a confidently predicted token), and
  max(2, floor(T / 1024)) tokens are exactly zero (left out of the loss); neither falls among the last 256 tokens (the
  last half below 512 tokens). `_hardtail`: the last 256 tokens' rows are 16 times an ordinary row, without the
  per-token scale.

## Comparison

- `grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 4e-4` (104 elements at 128
  tokens). A row is the 8 chosen experts' weight rows mixed by `grad_logits`, so it follows the gate weight's column
  profile (one column in 7 wide); the baseline reads 41.7 to 46.5 dB against the reference rounded to bfloat16 on the
  scored draws. The bound of an element is `k` times the larger of the baseline's error there and
  its row's error RMS, plus `2^-8 |y|` (an admitted element must stay within 16 times it, and the mean error must pass
  the bias test); where the module happens to be accurate on a wide column, implementations that round elsewhere
  exceed it. Implementations with float32 logits and bfloat16 or float32 `grad_logits` and products,
  with the module's bfloat16 logits from another accumulation order, with the top-8-first form, and in float32
  throughout, over both scored draws of every case and 1820 fresh draws, stay within the bound with their errors
  doubled: at most 3.44e-4 of a draw's elements need more than `k / 2` (at 128 tokens), no element exceeds 7 times its
  bound, and their mean error stays below 0.85 of the bias test's threshold.
- `grad_weight` uses `sqnr` with a minimum of 36 dB against the reference rounded to bfloat16. At 128 tokens some
  experts receive one or two tokens, so their rows are one or two scaled hidden states, and an element-wise bound would
  compare two implementations' errors in one or two numbers; in the collapsed cases 4 rows each sum most of the tokens.
  The floor is 3.5 dB below the least accurate of the implementations above on every draw (39.564 dB, the module itself
  on a fresh 200-token saturated draw); the baseline reads 41.71 to 46.67 dB on the scored draws.
