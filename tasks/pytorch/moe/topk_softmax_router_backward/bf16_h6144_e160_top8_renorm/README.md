# MoE router of Qwen3-Coder-480B-A35B, backward (bf16, hidden 6144, 160 experts, top-8, renormalized)

## Census origin

- Subset `model`, model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`: hidden 6144, 160 experts, top-8, `norm_topk_prob`), phase `train`,
  direction `backward`.
- Block: the router `Qwen3MoeTopKRouter` (`model.layers.*.mlp.gate`, all 62 decoder layers), called by
  `Qwen3MoeSparseMoeBlock`. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it holds 0.37% of the
  model's training floor, 81% of that in its backward; the whole MoE block holds 65.4%.
- The router's top-8 choice can flip under rounding, so it is its own task (forward operator `topk_softmax_router`).

## Interface

- Inputs (T = `n_tokens`, 128 to 65536): `hidden_states [T, 6144]`, `weight [160, 6144]` (`mlp.gate.weight`) and
  `grad_topk_weights [T, 8]`, bfloat16. `grad_topk_weights` is the gradient of the forward's `topk_weights`, whose
  rows list a token's 8 experts in ascending expert id.
- Outputs: `grad_hidden_states [T, 6144]` and `grad_weight [160, 6144]`, bfloat16. With `w` a token's 8 renormalized
  weights in float32 (before the forward's bfloat16 rounding, as the module differentiates them) and `g` its row of
  `grad_topk_weights`, `grad_logits = w * (g - sum(g * w))` at its 8 chosen experts and 0 at the other 152;
  `grad_hidden_states = grad_logits @ weight`, `grad_weight = grad_logits^T @ hidden_states`.
- Nothing the forward saved is given: an implementation recomputes the logits and the choice of experts (which gets
  no gradient), rounding the logits to bfloat16 or not, over all experts or the 8 chosen, in any order.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3MoeTopKRouter.forward`
(`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 259-268 of the class at 250-268,
huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64, without the module's bfloat16
rounding of the logits; the renormalized weights are differentiated as the softmax of the 8 chosen logits, so the
other experts' logits get an exactly zero gradient. Check: Transformers' own module in float64 (its float32 softmax
promoted), differentiated, agreed with it within 9.6e-16 of each gradient's largest element on twelve CPU draws of
128 to 2062 tokens, every stress kind among them.

## Baseline

`baseline/kernel.py` is `Qwen3MoeTopKRouter.forward` as Transformers runs it, with the weight passed in, and
`torch.autograd.grad` through it after each row's (id, weight) pairs are sorted by id. It recomputes what the
backward needs (the bfloat16 gate product, the float32 softmax over the 160 experts, the top-k, the
renormalization), then runs the module's backward: the softmax's backward over all 160 experts in float32,
`grad_logits` rounded to bfloat16 and two bfloat16 GEMMs over all 160 experts. It captures as a CUDA graph unchanged.
No production kernel computes this backward, so the score is the speedup over this port. Times (amortized
cold-cache CUDA graphs, MI355X, the evaluator's baseline performance action):

| Tokens | 1 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 | 7 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (ms) | 0.1430 | 0.1362 | 0.1741 | 0.2302 | 0.2906 | 0.4230 | 0.6843 | 1.1090 |

Per token: 12288 bytes of `hidden_states` read and of `grad_hidden_states` written; `2 x 160 x 6144` FLOPs in the
recomputed gate product and `2 x 2 x 8 x 6144` in the two gradient products over the token's 8 experts.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened. 57 cases, all
checked; 8 timed (above); the axis maximum, 8 x 8192, is checked with a collapsed router. Across the cases:

- every residue modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 up;
- 1, 2 and 3 past a multiple of 4096 (so of 512 to 4096) at 4097-4099 and at 61441, 53250 and 45059;
- odd multiples of each power of two from 32 to 2048 in [4096, 8192) (4128 to 6144) and above 32768 (65504, 65472,
  39296, 49408, 35328, 52224, 43008); 65535, `B - 1` past a multiple of every power of two `B` from 4 to 4096;
- stress cases, small and large: `_collapsed` (409, 65536), `_saturated` (1013, 65472), `_outliers` (1104, 52224),
  `_global` (264, 43008) and `_hardtail` (every case from 2062 tokens up whose count is not a multiple of 32, but the
  timed 4093).

## Inputs

All drawn by `inputs.py`; the hidden states are synthetic. Figures are over both scored draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.06 z)` (the spread of
  the trained `post_attention_layernorm` weights), unit mean square, plus a component of norm `0.35 sqrt(6144)`
  shared by every token (the residual stream's mean direction). One token in 32 on average is a spike token holding
  8 times the median scale in 8 shared channels; `_outliers` cases have those channels at 8 times the median scale
  on every token instead.
- `weight`: a common row (0.754 times the median row norm) plus each expert's own part, orthogonal to the mean
  direction, with a column profile (one column in 14 wide) and row spread modelled on the trained router weights',
  scaled to logits of standard deviation about 1.5 across the experts; statistics read from byte ranges of the
  `mlp.gate.weight` and `post_attention_layernorm.weight` tensors of the checkpoint above (Apache-2.0), no weight
  values kept.
- Near ties: rows are redrawn unless each chosen expert's logit minus its tolerance exceeds every other expert's
  logit plus its tolerance (half a bfloat16 unit at its magnitude plus `2^-16 sum |hidden_states[c] x weight[e, c]|`),
  so logits within that tolerance, rounded to nearest bfloat16 from any float32 accumulation order or not rounded,
  choose the reference's experts. Rows whose 8th logit lies more than 80 below their largest, or whose largest weight
  lies within 2^-16 of 1, are redrawn too.
- `grad_topk_weights`: a token-mean loss's magnitude, root mean square `2^-21 sqrt(6144)`, or with probability one
  half per draw a token-sum loss's, 2^12 times larger (60 of the 114 scored draws); rows scaled by `exp(0.5 z)`,
  a component shared by a row's 8 values, and one token in 8 on average a further 2^-20 smaller (a confidently
  predicted token). `_global` cases take the token-mean magnitude in both draws, times 2^-6 (a loss averaged over a
  global batch 64 times the micro-batch). The last 4 tokens' rows are constructed so that their `grad_logits` are `+-a`, alternating in
  expert-id order (`g = a (-1)^slot / w`), with `a` 2 times a typical token's; in `_hardtail` cases the last 256
  tokens' rows, with 16 times. A defect confined to a case's last tokens so shows in every draw.
- `_saturated`: one token in 32 (not among the last 4) is moved so that its 8 experts' logits keep their spread
  below a largest one between 96 and 127, and one more in 32 is then lowered so that its largest logit lies between
  -127 and -96: no single constant shift of the softmax keeps every row within float32's exponent range. Their
  `grad_topk_weights` rows are divided by 5 times their hidden state's root mean square (the module's bfloat16
  logits there err by up to 0.5).
- `_collapsed`: 4 experts' rows also read the mean direction (their logits rise by about 4.5 to 6 for every token):
  the busiest expert gets 19.4 to 19.9 times the mean load (20 is the most possible). Elsewhere, from 4093 tokens
  the busiest expert gets 2.10 to 3.50 times the mean load; up to 7 experts get no token in draws below 265 tokens
  (2 in the 409-token collapsed case).

## Comparison

Both outputs use `sqnr` (against the reference rounded to bfloat16) instead of the default `baseline_relative`:
32 dB for both `grad_hidden_states` and `grad_weight`. The module rounds the logits and `grad_logits` to bfloat16.
A correct implementation that keeps either in float32, or rounds the logits from another accumulation order, has
errors of the same size elsewhere, and neither output's per-row error is a usable scale: rows of
`grad_hidden_states` follow the router weight's wide columns, where such implementations needed `k` up to 55.03 in
the baseline-relative bound, and rows of `grad_weight` sum the few tokens an expert received (or none: an empty
expert's row holds only the float32 residues of a softmax backward over all experts), where they needed up to 13.7.

The floors follow the rule: at least 3 dB below the least accurate correct implementation on every draw measured,
both scored draws of every case (14 implementations that round at fewer or other points than the module: float32
logits or `grad_logits`, other accumulation orders and splits of the three products, the softmax and its backward
over the 8 chosen experts or over all 160) and 23504 fresh draws of 128 to 65536 tokens (at least 5 of them on
every draw, all 14 on 420). The lowest were 35.46 and 35.59 dB, on fresh collapsed-router draws of 146 and 128
tokens; the baseline reads 42.06 to 46.83 and 42.54 to 47.44 dB on the scored draws.
