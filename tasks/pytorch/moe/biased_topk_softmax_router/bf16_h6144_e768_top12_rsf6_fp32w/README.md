# LongCat-Flash MoE router, forward (bf16 hidden states, float32 weight, hidden 6144, 512 routed + 256 zero-computation experts, top-12, scale 6)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `longcat_flash` (`meituan-longcat/LongCat-Flash-Chat` at
  revision `f0b8e8d7380330f450ca1fde4ec56823a514584c`, `config.json`: `hidden_size` 6144, `n_routed_experts` 512,
  `zero_expert_num` 256 (`zero_expert_type` identity), `moe_topk` 12, `routed_scaling_factor` 6.0; no `router_bias`,
  so the classifier has no bias).
- Block: the router `LongcatFlashTopkRouter` (`model.layers.*.mlp.router`,
  `src/transformers/models/longcat_flash/modeling_longcat_flash.py` lines 130-155 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `LongcatFlashMoE`. In the Census v2 training inventory
  (MI355X, batch 1 x 4093 tokens) the router holds 1.13% of LongCat-Flash's training floor (66% of it in the
  backward).

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 6144]` bfloat16; the classifier `weight [768, 6144]` and the buffer
  `e_score_correction_bias [768]`, float32, as the checkpoint stores them. Outputs, in the module's dtypes:
  `topk_weights [T, 12]` float32 and `topk_ids [T, 12]` int64; no mutable state. For each token:

```text
logits       = hidden_states[t] @ weight^T          float32 product of the bf16 row and the float32 weight
p            = softmax(logits)                       over all 768 experts, float32
c            = p + e_score_correction_bias           (selection scores)
chosen       = the 12 experts with the largest c
topk_weights = p[chosen] * 6.0                       no renormalization
```

- Experts 0-511 are routed experts and 512-767 zero-computation experts; the router scores and chooses them alike.
- A candidate must list each row's 12 expert ids in ascending order, each weight in its expert's slot (the module's
  `topk(sorted=False)` leaves the order open).
- Input domain, held on every draw: each row's choice is unambiguous, by the margin under Inputs, for a kernel that
  forms the logits and probabilities in float32 as the module does. Logits lie between -2006.2 and 251.1.

## Reference

`reference.py` is `LongcatFlashTopkRouter.forward` (lines 142-149) and `get_topk_indices` (lines 151-155) in float64
(the module's float32 casts made float64, the softmax written as `exp(x - max) / sum`, the token rows in chunks of
16384), then the sort of each row's ids; nothing is rounded. Check: Transformers' `LongcatFlashTopkRouter`, built from
the model's `config.json` and given the task's weight and bias, run in float64 with its casts promoted, chose the
reference's experts in every row of both draws of seven cases (128 to 65536 tokens, every stress kind among them),
with weights within a relative 2.28e-13.

## Baseline

`baseline/kernel.py` is `LongcatFlashTopkRouter.forward` and `get_topk_indices` as Transformers runs them, with the
weight and bias passed in and the configuration as constants: a float32 copy of the hidden states, a float32 GEMM, the
softmax over all 768 experts, the biased top-12, the gather and the scaling; `run()` sorts each row's (id, weight)
pairs by id and drops the logits (`LongcatFlashMoE` discards them). No production kernel computes the gate product
with this selection, so **the score is the speedup over this port**. Times (the evaluator's amortized cold-cache
CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.078 | 0.295 | 0.418 | 0.749 | 1.423 | 2.877 | 4.302 | 5.501 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone; 128
to 65536 tokens (8 x 8192), 70 cases.

- Eight timed cases (the table; 4093 is the inventory point); the largest checked case is the axis maximum, 65536,
  with a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up (the last
  ending at 65536), every residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1,
  2 and 3 tokens past a multiple of 4096 (4097-4099, 61441-61443) and of 512 to 2048 (513, 1026, 2051); 65535 (last
  tiles of 63, 127 and 255); odd multiples of every power of two from 16 to 65536, those of 64 to 2048 both at 6144
  tokens or fewer and at 63488 or more.
- Stresses, in a small and a large case each: saturated tokens (`_saturated`: 198, 65472), a collapsed router
  (`_collapsed`: 2731, 65536) and every selection score negative (`_negbias`: 1068, 65408).

## Inputs

Drawn by `inputs.py`; figures are measured in float64 on both draws of every case.

- `hidden_states`: the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, 8 random outlier
  channels at 16 times the median scale, unit mean square, plus a mean `m` of norm 28 every token shares.
- `weight`: from per-tensor summary statistics of the trained classifier weights (MIT-licensed checkpoint; layers 1,
  7, 14, 21 and 27 at the pinned revision, read by HTTP range requests; the task holds no weight values): own parts
  orthogonal to `m` of norm `1.69 exp(0.149 z)` (routed) or `1.04 exp(0.08 z)` (zero-computation), columns scaled by
  `exp(0.19 z)` and 1.4% of them by 5 more, a vector of norm 1.54 the zero-computation rows share, one common row of
  norm 1.5 and a logit offset along `m` (standard deviation 0.15). Outside the suffixed cases, a draw's median over
  its tokens of a token's logit standard deviation (divisor n - 1) lies between 1.55 and 1.88, and of its largest
  logit between 5.20 and 6.66.
- `e_score_correction_bias`: what auxiliary-loss-free balancing over all 768 experts learns (400 updates
  `bias += 1e-4 sign(mean load - load)` on 4096 tokens), shifted so that the zero-computation experts' biases average
  0, plus noise of standard deviation 1e-5, and 2 random routed experts at -0.97; in `_saturated` cases the noise is
  redrawn until the values ranked 11 to 13 lie 4 summed tolerances (below) apart. Outside `_negbias`, every row has
  selection scores of both signs. Outside `_collapsed`, a draw's tokens choose 3.50 to 4.66 zero-computation experts
  on average.
- Exact ids: a row is redrawn unless each chosen selection score minus its tolerance exceeds each unchosen one plus
  its own. A score's tolerance is `p (8e-4 r + 2^-20) + 2^-22 |c| + 1e-12`, `r` the token's hidden-state RMS. Correct
  float32 implementations (other accumulation orders and channel splits, a running sum per logit, the weight as three
  bfloat16 parts, a float64 product rounded once, online or `exp2` softmax) stay within 0.27 of every score's
  tolerance on every scored draw. The first pass redraws 1.04% to 5.56% of a draw's rows.
- `_saturated` cases scale one token in 16 (at least 2) so that its largest logit, drawn between 160 and 250 before
  the bfloat16 rounding, leads its second by at least 20: `exp` overflows float32 unless the softmax subtracts the row
  maximum, and the bias alone chooses the token's other 11 experts. Two more tokens are lowered along the common row's
  direction (largest logit drawn between -60 and -50), so the rows' maxima span more than 192 and no constant shift
  keeps every row's exponentials within float32.
- `_collapsed` cases add `16 v` to every token and `(5, 5.5, 6, 6.5) / 16 v` to 4 random routed experts' rows: the
  busiest expert receives 79.8% to 97.7% of the tokens. `_negbias` subtracts 1.5 from the bias: every selection score
  is negative, chosen ones down to -1.499.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 95` instead of `baseline_relative`:
`20 log10(|y| / |a - y|) >= 95` over the whole output, `y` the reference rounded to float32; a non-finite weight
fails. Not per element: the weights are probabilities, so their relative error is the logits' absolute float32 error,
which another accumulation order samples afresh; at `k = 8` a running sum per logit puts up to 6.3% of the weights
over the bound on a scored draw. Rule: at least 3 dB below the least accurate correct implementation over both draws
of every case and 4155 named fresh draws. Those keep the module's float32 logits and probabilities but round at other
points: other accumulation orders and channel splits of the GEMM (a running sum per logit, 8 and 96 channel blocks, a
pairwise sum of 64-channel products), a float64 product rounded once, the weight as three bfloat16 parts, the softmax
with the row maximum subtracted in another form, online over 128-expert blocks, through `exp2` or in float64, and the
scaling folded into the normalization. The least accurate, the running sum, read 99.10 dB at the lowest (a fresh
198-token `_saturated` draw); the baseline reads 101.7 dB or more on the scored draws. On every scored draw the floor
rejects a gain error of 1% (40.0 dB) and of 0.01% (80.1 dB at most) in every weight, and the first, the middle (index
`T // 2`) or the last token's weight row scaled by 0.8 (75.9 dB at most) or zeroed. The weight, the logits or the
probabilities rounded to bfloat16 are reduced precision against the module's float32 and fail every scored draw.
