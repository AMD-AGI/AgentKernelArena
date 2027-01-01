# MiMo-V2-Flash MoE router, backward (bf16 hidden states, float32 weight, hidden 4096, 256 experts in one group, top-8)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `mimo_v2_flash`: `XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d` (`hidden_size` 4096, `n_routed_experts` 256, `num_experts_per_tok` 8,
  `n_group` 1, `topk_group` 1, `norm_topk_prob` true, `routed_scaling_factor` null, which the configuration class
  turns into 1.0).
- Block: the router `MiMoV2FlashTopkRouter` (`model.layers.*.mlp.gate`,
  `src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 129-167 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product. In the Census v2 training
  inventory (MI355X, batch 1 x 4093 tokens) the router holds 1.22% of the model's training floor, 65% of it in the
  backward.

## Interface

- Inputs (T = `n_tokens`): `hidden_states [T, 4096]` bfloat16, the gate's `weight [256, 4096]` float32, the
  `e_score_correction_bias [256]` buffer, float32, and `grad_topk_weights [T, 8]` float32, the gradient of the
  forward's `topk_weights`, each row in ascending expert id.
- Outputs: `grad_hidden_states [T, 4096]` bfloat16 and `grad_weight [256, 4096]` float32; no mutable state. With each
  token's 8 experts recomputed from the inputs as the forward chooses them (the 8 largest `sigmoid(logit) + bias`
  over the float32 logits `hidden_states @ weight^T`; the choice gets no gradient), `s` their float32 scores and `g`
  the token's row of `grad_topk_weights`:

```text
D                  = sum(s) + 1e-20
grad_s             = (g - sum(g * s) / D) / D                      at the 8 chosen experts
grad_logits[t, e]  = grad_s * s * (1 - s) at the chosen experts, 0 at the other 248
grad_hidden_states = grad_logits @ weight                          rounded to bfloat16
grad_weight        = grad_logits^T @ hidden_states                 float32
```

- `e_score_correction_bias` is a buffer of the module (`nn.Buffer`, not a parameter) and enters only the choice, so
  it gets no gradient. Nothing the forward saved is given: the task models training with activation recomputation.
- Input domain, held on every draw: each row's top 8 is unambiguous by the margin under Inputs, and the logits stay
  within the range given there.

## Reference

`reference.py` takes `torch.autograd.grad` in float64 through `MiMoV2FlashTopkRouter.forward` (lines 142-167), its
float32 casts made float64 and the rows taken in chunks of 32768; nothing is rounded. Check: Transformers' own module
built from the model's `config.json`, run in float64 with its casts promoted and differentiated with `.backward`,
matched it within 1.6e-15 of each gradient's largest element on both draws of seven cases (128 to 41013 tokens,
every stress kind).

## Baseline

`baseline/kernel.py` is the backward `torch.autograd.grad` takes through `MiMoV2FlashTopkRouter.forward` as
Transformers runs it: it recomputes the float32 logits (a float32 copy of the hidden states and a float32 GEMM), the
sigmoid, the top-k and the renormalization, runs their backward in float32 and two float32 GEMMs, and rounds
`grad_hidden_states` to bfloat16 (the hidden states' dtype). `run()` sorts each row's (id, weight) pairs by id
before the backward, so `grad_topk_weights` meets the weights in the task's order. No production kernel computes
this backward, so **the score is the speedup over this port**.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 12288 | 32768 | 49152 | 64512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.190 | 0.203 | 0.302 | 0.447 | 0.692 | 0.957 | 2.277 | 3.333 | 4.335 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence (128-8192) flattened: the router acts on each token alone.
128 to 65536 tokens (8 x 8192), 74 cases.

- Nine performance cases (also checked): 128, 512, 2048, 4093 (the inventory point), 8192, 12288 (3 x 4096), 32768,
  49152 (6 x 8192) and 64512 (63 x 1024). The largest checked case is the axis maximum, 65536, with a collapsed
  router.
- Across the cases: every residue of the token count modulo 32; in each power-of-two range from 128 up, every
  residue modulo 4 and last 128-token tiles of 1-3, 17-32, 33-63, 65-96 and 97-127 tokens; 1-3 tokens past a
  multiple of 4096 (4097-4099, 61441-61443) and past 512, 1024 and 2048 (513, 1025, 2050); odd multiples of every
  power of two from 16 to 65536, those of 32 to 2048 both in 4128-6144 and from 63488 up, those of 64 to 1024
  also below 4096; 2079 and 63519 (31 past a multiple of 2048); 255, 383, 32767 and 65535.
- Stresses, each in a small and a large case: saturated tokens (`_saturated`: 1021, 41013), negative selection
  scores (`_negbias`: 718, 45148), selection scores of both signs (`_mixedbias`: 691, 53228), a collapsed router
  (`_collapsed`: 2731, 65536).

## Inputs

All drawn by `inputs.py`; figures are over both scored draws of every case.

- `hidden_states`, `weight` and `e_score_correction_bias` as in the forward: synthetic post-norm hidden states
  (per-channel scales `exp(0.5 z)`, 8 outlier channels, a shared mean of norm 22), a weight from per-tensor
  statistics of the trained router (byte ranges of the MIT-licensed checkpoint at the revision above; no weight
  values in the task) giving logits of about -3, and auxiliary-loss-free balancing learned on this router plus a
  common offset of 9 (standard deviation 0.097 to 0.131 per draw, from the synthetic router's load imbalance; the
  trained biases' bfloat16 grid of repeated values is not reproduced).
- Eight pinned tokens per draw (never among the first and last 8, ordinary gradients) are moved so that their top 8
  is a fixed set: ids 0-7, 248-255, the block edges 0, 63, 64, 127, 128, 191, 192 and 255, the runs 28-35, 60-67,
  124-131 and 188-195, and every eighth id from 64 to 120; so the first and last rows of `grad_weight` carry
  gradient in every draw.
- Exact choice: a row is redrawn unless each chosen selection score minus its tolerance exceeds each other expert's
  plus its own, pair by pair (a logit's tolerance `2^-16 sum |hidden_states x weight|`, a selection score's
  `sigmoid'(logit)` times that plus `2e-6 + 2^-22 |c|`): every float32 implementation measured chose the
  reference's experts.
- Logits (float64 from the inputs) lie within [-121, 121]: in the `_saturated` cases they reach -120.0 and 119.9, in
  every other case they lie within [-21, 17].
- `grad_topk_weights`: normal, each token's row scaled by `exp(0.5 z)` and its 8 values sharing a component, root
  mean square `2^-15` (a token-mean loss without loss scaling) or, by a coin per draw, `2^12` times that (a token-sum
  loss: 78 of the 148 scored draws, both magnitudes among the cases from 49152 tokens). One token in 8 is `2^-20`
  smaller (confidently predicted) and one in 64 (at least one) exactly zero (left out of the loss), neither among
  the first and last 8 tokens or the pinned ones.
- `_saturated` cases move one token in 16 (at least 2) so that 1 or 2 experts' logits lie at 90 to 120 and 2 others'
  at -120 to -90 (their gradient rows divided by the token's RMS), and add tokens whose 256 logits are all about
  -25, -60 and -120 (gradient rows `2^-8` smaller). `_negbias` lowers the bias by 11 (every selection score
  negative, the chosen ones down to -1.81); `_mixedbias` leaves out the offset (every row has selection scores of
  both signs); `_collapsed` adds a component every token carries and 4 experts' rows read: the busiest expert is in
  the top 8 of 98.5% to 99.7% of the tokens.

## Comparison

`grad_hidden_states` uses the default bound (`baseline_relative`, `k = 2`, no violation). The baseline rounds a
float32 result once to bfloat16; every correct implementation measured (below) errs by at most `2^-8` of the
reference element plus 0.996 times the larger of the baseline's error there and its row's RMS. Rows that are zero in
both the reference and the baseline (tokens left out of the loss) are held to twice the whole output's error RMS.

`grad_weight` uses `sqnr` with `min_db: 105`: the error's norm over the whole output stays 105 dB below the norm of
the reference rounded to float32. A 1% gain error (40 dB), a dropped first or last token (70.1 dB at most), and a
zeroed row 0 or 255 fail every scored draw.

- Why not per element: `grad_weight` is float32, and its error is the logits' float32 accumulation error carried
  through the sigmoid's derivative and the renormalization plus the float32 sums over the tokens, which a correct
  kernel takes in other orders. At `k = 8`, logits from a running float32 sum over the channels need up to 5.8% of
  the elements admitted and per-pair float32 atomics in token order 0.39%, a whole row's share (fresh draws).
- Rule: at least 3 dB below the least accurate correct implementation over both scored draws of every case and 1546
  named fresh draws (1350 of them of 1021 tokens or fewer). Measured: float32 logits in other accumulation orders,
  channel splits, three bfloat16 parts of the weight or the float64 product, `exp2` sigmoids and `s sigmoid(-x)`
  derivatives, the renormalization's backward in another form, `grad_hidden_states` gathered over the 8 experts or
  from a float64 product, `grad_weight` from per-pair atomics, token splits, three bfloat16 parts of `grad_logits`
  or a float64 product. The least accurate, running-sum logits with an `exp2` sigmoid, the other renormalization
  form and per-pair atomics, read 109.08 dB on a fresh 150-token draw; the baseline 115.90 dB or more.
