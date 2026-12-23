# MoE router of Qwen3-30B-A3B and Qwen3-Omni-30B-A3B, forward (bf16, hidden 2048, 128 experts, top-8, renormalized)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at
  `26291f793822fb6be9555850f06dfe95f2d7e695`, its thinker's `text_config`). Both `config.json` give `hidden_size` 2048,
  `num_experts` 128, `num_experts_per_tok` 8 and `norm_topk_prob` true; each of their 48 decoder layers has an MoE
  block.
- Block: `Qwen3MoeTopKRouter` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 250-268 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), the gate of `Qwen3MoeSparseMoeBlock`;
  Qwen3-Omni's thinker runs the same code as `Qwen3OmniMoeThinkerTextTopKRouter`
  (`src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py` lines 1343-1361).
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.77% of each model's training
  floor, 21.5% of it in the forward. Its top-8 choice can flip under rounding, so it is a task of its own: the routed
  experts take its outputs as given. The backward is a separate operator.

## Interface

```text
logits[t]       = hidden_states[t] @ weight.T            [128]; the module rounds them to bfloat16
p               = softmax(logits[t]) in float32;  S = the 8 experts with the largest p
topk_weights[t] = p[S] / sum(p[S]), rounded to bfloat16   (= the softmax of the 8 chosen logits)
```

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 2048]` and the gate `weight [128, 2048]`, bfloat16.
- Outputs: `topk_weights [T, 8]` bfloat16 and `topk_ids [T, 8]` int64. Each row lists its 8 experts in ascending
  id, each weight beside its expert, and a candidate must return that order (the module's `torch.topk` gives them by
  decreasing probability; the task sorts them). `router_logits`, which the MoE block discards, is not an output.
- How a kernel computes the weights is free: logits rounded to bfloat16 or kept in float32, the softmax over all 128
  experts or over the chosen 8, any accumulation order. The inputs keep every token's choice clear of rounding
  (Inputs). A token's largest logit lies between -128 and 128, and the softmax must follow each token's own maximum.

## Reference

`reference.py` is `Qwen3MoeTopKRouter.forward` (lines 259-268) in float64, the product in chunks of 32768 tokens and
the softmax written `exp(x - max) / sum`, followed by the sort by expert id; nothing is rounded. Check: both pinned
classes, given the task's weight and run in float64 with the softmax's float32 `dtype` promoted, choose the reference's
experts and give its weights exactly, on both draws of 7 cases (128 to 12288 tokens, every router kind of Inputs);
with the float32 softmax left in place they choose the same experts, with weights within 1.5e-6.

## Baseline

`baseline/kernel.py` is `Qwen3MoeTopKRouter.forward` as Transformers runs it, with the weight passed in and top-8 and
`norm_topk_prob` as constants: a bfloat16 GEMM whose output is rounded to bfloat16, the float32 softmax over the 128
experts, `torch.topk`, the division by the 8 probabilities' sum and the cast to bfloat16; `run()` then sorts each
row's (id, weight) pairs by id and copies them into the outputs. No production kernel in this repository computes
the whole router (gate product, top-8 choice and renormalized weights), so the baseline is PyTorch and **the score
is the speedup over this module.** Both bfloat16 Transformers classes return bitwise its outputs on every scored draw.
Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.0525 | 0.0551 | 0.0598 | 0.0700 | 0.0769 | 0.0964 | 0.141 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (sequence 128-8192) flattened, since the router acts on each
token alone: 1 x 128 to 8 x 8192. Seven timed cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and 32768.
47 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed router (checked first). Across the
54 cases:

- every residue of the token count modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 65536) and every residue modulo 12 from 10000 tokens up; an odd count in every bucket;
- counts 1, 2 and 3 past a multiple of 4096 (so also of 512, 1024 and 2048), short (4097 to 4099) and large (53249,
  57346, 61443); odd multiples of every power of two from 16 to 65536, those of 64 to 2048 both below 8192 and from
  63488 up; 143, 255 and 65535, one short of a multiple of 16 and of 256;
- each router kind of Inputs at a small, a middle and a large size: collapsed at 297, 2731 and 65536 tokens,
  saturated at 200, 1239, 12288, 65024 and 65472.

## Inputs

Drawn by `inputs.py`; `z` is a standard normal draw, and ranges are over both scored draws of every case.

- `hidden_states`, the post-attention RMS norm's output: normal, each channel scaled by `exp(0.45 z)`, 8 random outlier
  channels at 8 times the median scale, normalized to unit mean square; no shared mean.
- `weight`: each expert's row is a common row (0.72 times the median row norm) plus its own part, columns scaled by
  `exp(0.18 z)` and one in 7 by `4 exp(0.65 z)`, rows by `exp(0.13 z)`, so that a token's logits have a standard
  deviation of about 1.5 across the experts. These shapes follow per-tensor statistics of the trained
  `mlp.gate.weight` and `post_attention_layernorm.weight` tensors of `Qwen/Qwen3-30B-A3B` at the revision above
  (Apache-2.0, read by byte ranges); the task holds no weight values.
- Cases without a suffix: a token's largest logit (float64) lies between -3.67 and 17.72, the chosen 8 hold a median
  43.2% to 49.2% of a draw's softmax, and from 1000 tokens the busiest expert receives 2.05 to 5.46 times the mean load.
- `_saturated`: one token in 32 is moved toward 8 random experts, their largest logit drawn between 96 and 127, and
  another in 32 likewise and then lowered, its largest logit between -127 and -96 (95.95 to 127.07 and -127.13 to
  -95.94 in float64); the second- and third-to-last tokens are always one of each, the last never. The rows' maxima so
  span more than 192, past float32's `exp` range from any single shift.
- `_collapsed`: every token carries a component along a random unit vector that 4 random experts' rows read, raising
  their logits by 4.5 to 6; the busiest expert is in 97.4% to 99.7% of the tokens' top 8.
- A token is redrawn, up to 100 times, when its choice is not clear: each chosen logit minus its tolerance must
  exceed every other logit plus its own, the tolerance being half a bfloat16 unit at the logit's magnitude plus `2^-16`
  times the sum of `|hidden_states x weight|` over the channels (about 8 times the largest float32 accumulation
  error measured in several orders); no chosen logit of magnitude 1 or more may lie within that accumulation term of a
  bfloat16 rounding midpoint; and the 8th logit must lie within 80 of the largest. So implementations whose float32
  accumulation errs by less than that term choose the reference's experts, and those that round the logits to
  bfloat16 round them as the module does. 40% to 56% of a draw's tokens are redrawn on the first pass.

## Comparison

- `topk_ids` is compared exactly.
- `topk_weights` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 6e-6`: no element is admitted below
  20834 tokens, 3 at 65536. The module's weights carry its bfloat16 rounding of the logits (up to 2^-8 of a logit's
  magnitude; they read 30.3 to 46.7 dB against the reference rounded to bfloat16 on the scored draws); each element's
  bound is `k` times the larger of the baseline's error there and the RMS of its row's 8 errors, plus `2^-8 |y|`; an
  admitted element must stay within 16 times its bound, and the mean error must pass the bias test. In some rows the
  module's eight errors nearly cancel. Implementations with float32 logits, with the module's bfloat16 logits from other
  accumulation orders or split over the channels, and with the softmax over the chosen 8 (in `exp` or `exp2` form), over
  both scored draws of every case and 4200 fresh draws, stay within the bound with their errors doubled: at most one
  element of a draw needs more than `k / 2` (from 21918 tokens), none more than 0.9 `k`, and their mean error stays
  below 0.84 of the bias test's threshold. Logits rounded to float16, or rounded to bfloat16 after the row's largest is
  subtracted (roundings the module does not do, coarser than its own in some rows), fail 2 of those draws (at 2731 and
  12288 tokens) and 1 (at 12288 tokens).
