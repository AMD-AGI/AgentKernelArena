# Qwen3-Next-80B-A3B MoE router, forward (bf16, hidden 2048, 512 experts, top-10, renormalized)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_next_80b_a3b`: `Qwen/Qwen3-Next-80B-A3B-Instruct`
  at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` (`hidden_size` 2048, `num_experts` 512,
  `num_experts_per_tok` 10, `norm_topk_prob` true; each of the 48 decoder layers has an MoE block).
- Block: the router `Qwen3NextTopKRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/qwen3_next/modeling_qwen3_next.py` lines 828-846 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), which `Qwen3NextSparseMoeBlock` calls before its routed experts. In
  the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router holds 0.44% of the model's training
  floor, 72% of it in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 2048]` and the gate's `weight [512, 2048]`, both bfloat16.
- Outputs: `topk_weights [T, 10]` bfloat16 and `topk_ids [T, 10]` int64; no mutable state. For each token:

```text
router_logits = hidden_states[t] @ weight^T       bfloat16 operands; the module rounds the logits to bfloat16
probs         = softmax(router_logits) over the 512 experts, in float32
chosen        = the 10 experts with the largest probs
topk_weights  = probs[chosen] / sum(probs[chosen]), rounded to bfloat16       (norm_topk_prob)
```

- Each row lists its 10 experts in ascending expert id, each weight in its expert's slot; a candidate must write
  that order (the module's `torch.topk` lists them by decreasing probability). The renormalized weights equal the
  softmax over the 10 chosen logits, so the softmax over all 512 experts need not be formed.
- Input domain, held on every draw: each row's top 10 is unambiguous by the margin under Inputs, its 10th logit lies
  at most 80 below its largest, and every logit lies between -400 and 128.

## Reference

`reference.py` is `Qwen3NextTopKRouter.forward` (lines 837-846) in float64, the softmax written as
`exp(x - max) / sum`, each row's pairs sorted by id; nothing is rounded. Check: Transformers' own
`Qwen3NextTopKRouter`, built from the model's `config.json`, given the task's weight and run in float64 with its
softmax's float32 `dtype` promoted, chose the same experts in every row of both draws of five cases (128 to 4093
tokens, `_saturated` and `_collapsed` among them) with weights within 3.4e-16.

## Baseline

`baseline/kernel.py` is `Qwen3NextTopKRouter.forward` as Transformers runs it, with the weight passed in and the
configuration as constants: `F.linear` on the bfloat16 operands (bfloat16 logits), `softmax(dtype=torch.float)`
over all 512 experts, `torch.topk`, the division by the chosen probabilities' sum in float32 and the cast to
bfloat16. `run()` then sorts each row's (id, weight) pairs by id and copies them into the outputs. No production
kernel computes this module's gate product, selection and renormalized weights together, so **the score is the
speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 6144 | 12288 | 24576 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.076 | 0.141 | 0.137 | 0.154 | 0.232 | 0.392 | 0.493 | 0.701 | 0.896 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 56 cases.

- Nine performance cases (also checked): 128, 2048, 4093 (the inventory point), 6144 (3 x 2048), 12288 (3 x 4096),
  24576 (3 x 8192), 32768, 49152 (6 x 8192) and 64512 (63 x 1024). The largest checked case is the axis maximum,
  65536, with a collapsed router.
- Across the cases: every residue of the token count modulo 32 and every residue modulo 4 in each power-of-two range
  from 128 to 65536; 1, 2 and 3 tokens past a multiple of 4096 (4097-4099 and 61441-61443); 255 and 65535 (a last
  tile of 63, 127 and 255 tokens); odd multiples of every power of two from 16 to 65536, those of 32 to 2048 both
  between 4128 and 6144 and between 63488 and 65504; 22 short of 32768 and 2 short of 16384.
- Stresses, each in a small, a mid-size and a large case: saturated rows (`_saturated`: 148, 8216 and 65500 tokens)
  and a collapsed router (`_collapsed`: 409, 2731 and 65536).

## Inputs

All synthetic, drawn by `inputs.py`.

- `hidden_states`: the post-attention RMS norm's output: normal, each channel scaled by `exp(0.145 z)` and 8 random
  outlier channels at 8 times the median scale, unit mean square, plus a component of norm `0.35 sqrt(2048)` every
  token shares (the residual stream's mean direction after the norm), to which the experts' own router rows are
  orthogonal.
- `weight`: every expert's row is a common row (0.713 times the median row norm) plus its own part with a column
  profile (one column in 7 wide) and row spread modelled on the trained router's, scaled so that a token's logits
  have a standard deviation of about 2 across the experts (per-tensor statistics read from byte ranges of the
  checkpoint's `mlp.gate.weight` and `post_attention_layernorm.weight` at the revision above, Apache-2.0; the task
  holds no weight values). The common
  row moves all of a token's logits alike: outside the stress cases a token's largest logit has a per-draw median of
  4.69 to 8.01 and reaches 27.69; from 4093 tokens up the busiest expert receives 3.94 to 10.68 times the mean load.
- In every case 16 random tokens are steered onto fixed sets of 10 experts: all 10 in one aligned block of 64 ids
  (one token per block, ids 448-511 included), all 10 among ids 480-511, ids 0-9, ids 502-511, runs across 64, 128,
  256 and 384, and the ids 0, 63, 64, 127, 128, 255, 256, 447, 448 and 511. Each moves along the combination of the
  experts' rows that lifts those 10 logits 1 to 4 above every other expert's and leaves the others as they were
  (before the token is rounded to bfloat16).
- Exact ids: a row is redrawn unless each chosen logit minus its tolerance exceeds each other logit plus its own,
  pair by pair; a logit's tolerance is half a bfloat16 unit at its magnitude plus `2^-16` times the sum of
  `|hidden_states x weight|` over the channels. So rounding the logits to bfloat16 or not, or accumulating the
  product in another order or split over the channels, cannot change the choice. Rows whose 10th logit lies more
  than 80 below their largest, rows with a logit outside [-400, 128] and steered tokens whose experts are not their
  top 10 are redrawn too.
- `_saturated` cases move one token in 32 (at least 1) toward 10 random experts' rows so that their largest logit
  meets a target between 96 and 127, keeping their spread, and another token in 32 likewise and then along the
  direction that lowers every logit alike, to a largest one between -127 and -96 (127.009 and -127.043 are reached
  after the bfloat16 rounding): the rows' maxima span 239 or more on every scored draw, so no single constant shift
  keeps every row's `exp` in float32 range.
- `_collapsed` cases add a component `16 v` to every token, along a random unit vector `v` that 4 random experts'
  rows read with weights `(8, 9, 10, 11) / 16`: the busiest expert receives 96.09% to 99.85% of the tokens. Only the
  routing concentrates; the weight is drawn as in every other case.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `baseline_relative` with `k = 5` and
`max_violation_fraction: 9.8e-4` (the default is `k = 2` with none admitted): each element may differ from the
reference by 5 times the larger of the baseline's error there and the RMS of the baseline's error over its row of
10, plus `2^-8` of its value, and at most `floor(9.8e-4 x 10 T)` elements per case may exceed that (one at 128
tokens, 642 at 65536), each within 16 times its bound.

The baseline's error is the module's bfloat16 rounding of the logits, up to half a unit (`2^-9` to `2^-8` of a
logit's magnitude), which moves every weight of the row. Implementations that round elsewhere err at other elements:
logits kept in float32 or rounded to float16, bfloat16 logits from another accumulation order or a split over the
channels (a logit near a rounding midpoint lands on the other neighbour), the chosen logits less their maximum
rounded to bfloat16, the softmax over the chosen logits only, `exp2` and reciprocal forms, the reference in float32.
Where a row's own baseline error happens to be small, single elements of theirs exceed `k = 2`. Rule: `k` is the
smallest from which the fraction they need stops falling (the same from 5 to 8), and the fraction is twice that
need, 2 of the 4090 elements of a 409-token `_collapsed` draw. Over both scored draws of every case and 7196 named
fresh draws they use at most half the admitted fraction, their largest element stays within 3.2 times the bound
and their bias at most 0.73 of the bias test's threshold.
