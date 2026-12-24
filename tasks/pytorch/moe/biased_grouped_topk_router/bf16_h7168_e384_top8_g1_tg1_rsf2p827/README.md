# Kimi K2 / Kimi K2.5 MoE router, forward (bf16, hidden 7168, 384 experts in one group, top-8, routed scaling 2.827)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `kimi_k2` (`moonshotai/Kimi-K2-Instruct` at revision
  `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5` at
  `4d01dfe0332d63057c186e0b262165819efb6611`, `text_config`), both `DeepseekV3ForCausalLM` with the same router
  constants: `hidden_size` 7168, `n_routed_experts` 384, `num_experts_per_tok` 8, `n_group` = `topk_group` = 1,
  `routed_scaling_factor` 2.827, `norm_topk_prob` true.
- Block: the router `DeepseekV3TopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 120-158 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), which `DeepseekV3MoE` calls before its routed experts. In the Census v2
  training inventory (MI355X, batch 1 x 4093 tokens) the router holds 2.50% of each model's training floor, 66% of it
  in the backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 7168]` and the gate's `weight [384, 7168]`, bfloat16, and
  `e_score_correction_bias [384]`, float32 (a buffer the checkpoint keeps in float32).
- Outputs: `topk_weights [T, 8]` float32 and `topk_ids [T, 8]` int64; no mutable state. For each token:

```text
router_logits = hidden_states[t] @ weight^T          float32 product of the bfloat16 operands
s             = sigmoid(router_logits)
chosen        = the 8 experts with the largest s + e_score_correction_bias    (one group: all 384 eligible)
topk_weights  = s[chosen] / (sum(s[chosen]) + 1e-20) * 2.827                  (norm_topk_prob, routed scaling)
```

- Each row lists its 8 experts in ascending expert id, each weight in its expert's slot; a candidate must write that
  order (the module's `torch.topk(sorted=False)` leaves it unspecified). The bias only chooses; `1e-20` and 2.827 are
  constants. With one group the module's group step keeps every expert.
- Input domain: each row's 8 chosen experts clear every other one by the margin under Inputs (held on every draw);
  the logits of the scored draws lie between -434.2 and 447.3 (saturated tokens), the range the cases cover.

## Reference

`reference.py` is `DeepseekV3TopkRouter.forward` (lines 133-158) in float64, its float32 casts promoted, each row's
ids sorted before the weights are gathered; nothing is rounded. Check: Transformers' own module, built from each
model's configuration, given the task's weight and bias and run in float64 with its casts promoted, chose the same
experts in every row of both draws of five cases (128 to 4155 tokens, `_saturated`, `_collapsed`, `_biaslo` and
`_biasdeep` among them), with weights within a relative 1e-15.

## Baseline

`baseline/kernel.py` is `DeepseekV3TopkRouter.forward` as Transformers runs it, with the weight and bias passed in and
the configuration as constants: a float32 product of the operands cast to float32, `sigmoid`, the bias added in
float32, the group step, `torch.topk`, the gather, the renormalization and the scaling. One change: the module's top-k
lists a row's ids in an order that varies between runs on MI355X (moving the last bit of the weights' sum), so the ids
are sorted right after it. `run()` copies the weights and ids out and drops the logits. It is bitwise reproducible. Production routing kernels
take precomputed logits; none computes this gate product, selection and weights together, so **the score is the
speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 384 | 1536 | 3072 | 4093 | 6144 | 8192 | 12288 | 16384 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.133 | 0.154 | 0.271 | 0.425 | 0.529 | 0.710 | 0.911 | 1.317 | 1.734 | 3.375 | 5.071 | 6.624 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 66 cases.

- Twelve performance cases (also checked): the table's sizes, 4093 the inventory point. The largest checked case
  is the axis maximum, 65536 tokens, with a collapsed router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 to 65536 every
  residue modulo 4 and a last 128-token tile of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1, 2 and 3 tokens past
  multiples of 512 to 4096 (513, 1026, 2051, 4097, 8194 and 16387; 32770, 49155 and 61441); odd multiples of every
  power of two from 16 to 65536, those of 64 to 2048 both from 192 to 6144 and from 63488 to 65472; 31 past a multiple
  of 2048 (2079, 32799); 65535 and 65450 below the maximum.
- Stresses: saturated and built tokens (`_saturated`), and the bias offsets `_biaslo` and `_biasdeep`, in every
  power-of-two range; `_biashi` in four of them; a collapsed router (`_collapsed`: 768, 16492 and 65536).

## Inputs

All synthetic, drawn by `inputs.py` (the checkpoints' license allows no trained statistics).

- `hidden_states`: the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 8 random
  outlier channels at 16 times the median scale, unit mean square, plus a mean of norm 30 every token shares.
  `weight`: normal with the config's `initializer_range` 0.02, each expert's row scaled by `exp(0.2 z)`, plus a
  component along that mean: a token's logits have a mean of -3.07 to -2.94 and a standard deviation (divisor n - 1)
  of 1.81 to 1.94 across the experts (per-draw medians over the tokens, cases from 4093 tokens but the collapsed).
- `e_score_correction_bias`: what auxiliary-loss-free balancing learns on this router's own routing (400 updates
  `bias += 0.002 sign(mean load - load)` over 4096 drawn tokens, plus noise of standard deviation 0.002), centred, plus
  a common offset: 0, 32 in `_biashi`, -1.5 in `_biaslo` and -9.34 in `_biasdeep` (on the scored draws every
  selection score negative, a row's 8th largest at -1.17 to -0.57, and below -7.95, the 8th at -9.02 to -8.47).
  From 4093 tokens on (not collapsed) the busiest expert receives 1.26 to 1.68 times the mean load (7.1 to 17.8
  without the bias).
- Exact ids: a row is redrawn unless each chosen selection score minus its tolerance exceeds each unchosen one plus its
  own, pair by pair. A score's tolerance is how far its sigmoid moves when its logit moves by `2^-16` times the sum of
  `|hidden_states x weight|` over the channels, plus `2e-6` and `2^-23` of the selection score (its float32
  rounding). The float32 implementations under Comparison kept every selection score within 0.33 of its tolerance on
  every draw measured. It redraws 1.5% to 3.7% of a free draw's rows (cases from 1000 tokens).
- The first and last tokens are moved (least-norm, no random numbers) so that expert 0 (the first) or the last
  expert (the last) is among their 8 at logit 6 (8 where the bias needs it), every other logit 4 (8) lower: both edge
  experts are chosen in every draw, and the edge tokens' weights are peaked.
- `_saturated`: one token in 256 (at least 2) scaled by +32 or -32 (logits past +-90: the float32 sigmoid is exactly
  1, subnormal or 0, and `exp(-x)` overflows), and 8 built least-norm tokens whose logits are given, the bias alone
  choosing their experts: every logit -60 (chosen scores summing to about 7e-26, which the `1e-20` outweighs) or -120
  (scores 0 in float32), a faint token with chosen logits about -20 to -23.5 (scores 6.1e-11 to 2.1e-9) and five
  whose chosen logits lie at about -50.6 to -46.0, their scores summing to 0.24 to 4.1 times `1e-20`.
- `_collapsed`: 4 random experts' rows also read the hidden states' mean direction, so that their logits are about
  5, 6, 7 and 8 plus their own spread for every token: the busiest expert is in the top 8 of 99.98% to 100% of the
  tokens.

## Comparison

`topk_ids` is compared exactly. `topk_weights` uses `sqnr` with `min_db: 96` (the default is `baseline_relative` with
`k = 2`): the norm of the error against the reference rounded to float32 must stay below `10^(-96/20)` of the
output's norm, and a non-finite weight fails. A weight's error is its logits' float32 accumulation error carried
through the sigmoid and the renormalization, which depends on the order of the sums: on the scored draws one running
float32 sum per logit puts up to 2.6% of the weights past a `k = 8` element-wise bound, and the module's own order
fails `k = 2` on 121 of the 132. Rule: the floor lies at least 3 dB below the least accurate correct implementation
on both scored draws of every case and 7376 named fresh draws, over float32 logits in other accumulation orders,
split over the channels, summed one product at a time or from the float64 product rounded once, the sigmoid through
`exp` or `exp2`, and the renormalization before or after the scaling. The least, one running float32 sum per logit,
reads 99.864 dB (on a fresh 150-token `_saturated` draw); the baseline reads 111.2 dB or more. At this floor a gain
of 1% on every weight (40 dB) fails, and in every case so does one token's row scaled by 0.8, for every token but the
two built ones whose logits are all -60 or -120 (75.3 dB at most on the scored draws).

Logits rounded to bfloat16 (a bfloat16-output gate GEMM) add a rounding the module does not make: they read 31.4 to
73.2 dB on the scored draws and choose other experts on 104 of the 132, so this bound rejects them on every scored
draw.
