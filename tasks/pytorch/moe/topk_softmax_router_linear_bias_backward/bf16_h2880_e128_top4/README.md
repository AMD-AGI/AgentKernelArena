# MoE router of GPT-OSS-120B, backward (bf16, hidden 2880, 128 experts, top-4)

## Census origin

- Subset `model`, model `gpt_oss_120b` (`openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`,
  `config.json`: `hidden_size` 2880, `num_local_experts` 128, `num_experts_per_tok` 4, `output_router_logits` false),
  phase `train`, direction `backward`.
- Block: the router `GptOssTopKRouter` (`model.layers.*.mlp.router`, bfloat16 weight and bias in the checkpoint) of
  `GptOssMLP`, in all 36 decoder layers. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the router
  holds 0.15% of the model's training floor, 83% of it in this backward; the whole `GptOssMLP` block 27.2%.
- The router's top-4 choice can flip under rounding, so it is its own task; it takes the routing weights' gradient
  from the routed experts' backward. The block discards `router_logits` (no auxiliary loss), so they get no gradient.

## Interface

```text
forward:  logits = hidden_states @ weight^T + bias (bfloat16 operands; the module rounds them to bfloat16)
          the 4 largest in ascending expert id; w = softmax over those 4 (float32, rounded to bfloat16)
grad_logits[t, e]   = w[t, e] * (g[t, e] - sum over the chosen j of g[t, j] * w[t, j])   at the 4 chosen experts, else 0
grad_hidden_states  = grad_logits @ weight;   grad_weight = grad_logits^T @ hidden_states;   grad_bias = sum over t
```

- Inputs (T = `n_tokens`, 128 to 65536): the forward's `hidden_states [T, 2880]`, `weight [128, 2880]` and
  `bias [128]`, and `grad_topk_weights [T, 4]` (`g`), all bfloat16; `g` lists a token's 4 values in ascending expert
  id, the forward's order. Nothing the forward saved is given: a kernel recomputes the choice (no gradient) and `w`.
- Outputs, bfloat16: `grad_hidden_states [T, 2880]`, `grad_weight [128, 2880]`, `grad_bias [128]`. No mutable state.
  The module differentiates through its bfloat16 `w`; float32 `w` and `grad_logits` are as correct.
- The domain the cases cover: every logit within 300 of zero, every chosen one above -136, a row's 4 chosen logits
  within 13 of its largest, and no choice ambiguous at bfloat16 precision (Inputs).

## Reference

`reference.py` takes `torch.autograd.grad` through `GptOssTopKRouter.forward`
(`src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 126-130 of the class at 117-130, huggingface/transformers
at `e41087b973a6542ad64f341b68ed8991b0318e22`) in float64: logits, top 4, softmax over them
(`exp(x - max) / sum`), sort by id; nothing is rounded. Check: the pinned `GptOssTopKRouter` in float64 on MI355X,
sorted by id and differentiated with `.backward(grad_topk_weights)`, matched it within 1.1e-14 of each output's
largest element on both draws of every case.

## Baseline

`baseline/kernel.py` is `GptOssTopKRouter.forward` as Transformers runs it, with the task's weight and bias passed in
and the top-k as a constant; `run()` makes the hidden states, the weight and the bias autograd leaves, runs that
forward, sorts each row's (id, weight) pairs by id and takes the backward with `torch.autograd.grad`. It recomputes
only what the backward needs, the logits and the weights; autograd rounds `grad_logits` to bfloat16 and runs two
bfloat16 GEMMs and a float32 token sum. The pinned module, differentiated with `.backward()` in bfloat16, gives
bitwise the same gradients on every scored draw.

No production kernel in this repository computes this backward. **The score is the speedup over this PyTorch
module.** Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.0876 | 0.0971 | 0.1183 | 0.1493 | 0.1774 | 0.2517 | 0.3939 |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192), flattened because the router acts
on each token alone: 1 x 128 to 8 x 8192. Seven timed cases: 128, 512, 2048, the inventory point 4093, 8192, 16384 and
32768 tokens (the largest timed). 49 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed
router (the largest checked, first). Across the 56 cases:

- every residue of the token count modulo 32, every residue modulo 4 in each power-of-two bucket from 128 up (the last
  ending at 65536), and an odd count in each bucket;
- tails of 1, 2 and 3 tokens past a multiple of 4096 (so of 512 to 2048 too) at 4097-4099 and at 61441, 57346 and
  53251; 65535 (255 past a multiple of 256); odd multiples of each power of two from 32 to 2048 both from 4128 to 6144
  and from 63488 to 65504, and of 16 at 2064;
- saturated rows (`_saturated`) at 1013 and 49164 tokens, a collapsed router (`_collapsed`) at 2731 and 65536, and
  persistent outlier channels (`_outliers`) at 6164 and 40988 (see Inputs).

## Inputs

Drawn by `inputs.py`, after per-tensor statistics of the trained checkpoint at the revision above (Apache-2.0, read
from byte ranges of its safetensors; the task holds no weight values). Figures are over both draws of every case.

- `hidden_states`: the post-attention RMS norm's output: normal with per-channel scales `exp(0.15 z)` (the trained norm
  weights' log spread is 0.13 to 0.43), unit mean square, plus a shared direction of norm `0.35 sqrt(2880)`. One token
  in 32 is a spike token: 8 channels, the same for every such token, at 5 times the median scale with fixed signs.
  `_outliers` cases carry those channels on every token.
- `weight`, `bias`: as the forward's (wide-column rows, logits of standard deviation about 1.5; bias N(-0.03, 0.3^2)).
- Rows are redrawn until every chosen logit, less its tolerance, exceeds every unchosen one plus its tolerance (half a
  bfloat16 unit at the product's and at the logit's magnitude plus `2^-16` times the sum of `|hidden_states x weight|`),
  while a chosen logit lies within that accumulation tolerance of a bfloat16 rounding midpoint, and while a row's
  largest weight lies within `2^-16` of 1 (where `g - sum(g w)` cancels below a bfloat16 rounding of `g`): 37% to 49%
  of a draw's rows on the first pass.
- `_saturated`: one token in 32 has its largest logit moved to between 96 and 127, another one in 32 to between -127
  and -96, as in the forward; their gradient rows are divided by 8 times their hidden state's root mean square.
  `_collapsed`: 2 experts' rows also read the hidden states' shared direction, which raises their logits by about 3.5
  and 4 for every token; the busier one is chosen by 69.2% to 78.6% of the tokens.
- `grad_topk_weights`: normal with a root mean square of `2^-21 sqrt(2880)` (a token-mean loss in bfloat16 training),
  or 2^12 times that (a token-sum loss) by a fair coin per draw (51 of the 112 scored draws, 18 of the 30 from 32768
  tokens up); a token-mean draw is further scaled by `2^-j`, `j` uniform in 0 to 6; each token's row scaled by
  `exp(0.5 z)`, with a component its 4 values share; one token in 8 a further 2^-20 smaller (a confidently predicted
  token). The last 4 tokens' rows are a fixed `(+1, -1, +1, -1)` at `2 sqrt(T / 128)` times the root mean square, so
  that each holds about the same share of the weight gradients at every size. One token in 1024 (at least one, never
  among the last 4 or the saturated ones) has an exactly zero row.

## Comparison

All three outputs use `sqnr` instead of the default `baseline_relative`, with floors of 38.5 dB (`grad_hidden_states`),
39.5 dB (`grad_weight`) and 32 dB (`grad_bias`) against the reference rounded to bfloat16. An element-wise bound would
compare independent samples: a `grad_hidden_states` row is the chosen experts' weight rows times 4 rounded scalars, and
a `grad_weight` row of a rarely chosen expert sums a few tokens, so correct implementations that round `grad_logits`
elsewhere (or not at all) needed up to 127.2 and 2392 times the row's error scale at single elements (`k` may be at most
8); at single experts' sums of `grad_bias` in the collapsed cases they needed up to 10.5. Each floor is at least 3 dB
below the least accurate correct implementation over both draws of every case and 14724 fresh draws (the module, float32
throughout, and the module's rounding with float32 `w`, `grad_logits`, logits or GEMMs, sums also token-chunked or
scanned): their minima are 41.813, 42.655 and 35.254 dB; the baseline reads at least 44.15, 44.55 and 42.70 dB on the
scored draws.

The last 4 tokens' rows make the end of the token axis visible: on every scored draw a last `grad_hidden_states` row
scaled by 0.8 reads at most 35.2 dB, and the last token left out of `grad_weight` and `grad_bias` at most 21.2 dB.
A softmax that clamps the saturated rows' logits to +-80, or zeroes their non-finite weights, fails every scored and
fresh `_saturated` draw; `grad_logits` held in float16 fails every scored draw scaled by `2^-2` or less (45).
`grad_bias` sums over the tokens: in bfloat16 pairwise it is accepted (40.6 dB or more), in bfloat16 in token order it
fails on every scored draw from 24638 tokens up; leaving out one expert's sum passes for the experts whose sum holds
less than about 6e-4 of the output's energy (28 to 71 of the 128 on a scored draw) and fails for the others.
