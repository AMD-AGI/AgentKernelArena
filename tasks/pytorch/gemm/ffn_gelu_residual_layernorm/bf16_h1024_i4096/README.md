# Encoder feed-forward block of the BGE encoders, forward (bf16, hidden 1024, 4096 GELU units, residual LayerNorm)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `bge_large_en_v1_5` (`BAAI/bge-large-en-v1.5` at revision
  `d4aa6901d3a41ba39fb536a557fa166f842b0e09`), `bge_m3` (`BAAI/bge-m3` at `5617a9f61b028005a4858fdac845db406aefb181`)
  and `bge_reranker_v2_m3` (`BAAI/bge-reranker-v2-m3` at `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`). Their
  `config.json`s give hidden size 1024, 4096 units, `hidden_act` "gelu" and `layer_norm_eps` 1e-12 (BGE-large-en-v1.5)
  or 1e-5 (the other two). Their dropout (`hidden_dropout_prob` 0.1) is taken as 0, the Census's training
  semantics, and the float32 checkpoints run in bfloat16.
- Blocks `BertIntermediate` (lines 327-339) and `BertOutput` (lines 342-353) of
  `src/transformers/models/bert/modeling_bert.py`, composed by `BertLayer.feed_forward_chunk` (lines 416-419), and
  `XLMRobertaIntermediate` (lines 372-384) and `XLMRobertaOutput` (lines 387-398) of
  `src/transformers/models/xlm_roberta/modeling_xlm_roberta.py`, composed by `XLMRobertaLayer.feed_forward_chunk`
  (lines 461-464), at huggingface/transformers `e41087b973a6542ad64f341b68ed8991b0318e22`: the same code, differing
  only in the epsilon.
- In the Census v2 training inventory (MI355X, batch 32 x 512 tokens) the two blocks hold 60.8% of BGE-large-en-v1.5's
  training floor, 60.4% of BGE-M3's and 60.6% of BGE-reranker-v2-m3's, 65.8% of it in the backward.

## Interface

```text
pre = x @ w_up^T + b_up                       x [n_tokens, 1024], w_up [4096, 1024], b_up [4096]
h   = gelu(pre) = pre * (1 + erf(pre / sqrt(2))) / 2                        the exact GELU
y   = h @ w_down^T + b_down + x               w_down [1024, 4096], b_down [1024]
out = (y - mean(y)) / sqrt(var(y) + epsilon) * layer_norm_weight + layer_norm_bias      out [n_tokens, 1024]
```

The LayerNorm runs over each token's 1024 channels with the biased variance. All tensors are bfloat16; `w_up` and
`w_down` are `[out, in]` as `nn.Linear` stores them. `epsilon` is a float32 scalar, the model's `layer_norm_eps`:
1e-12 by default, 1e-5 in the cases that say so; these two values are the domain (`inputs.py` refuses any other). No
state; `n_tokens` is the only varying axis.

## Reference

`reference.py` computes the block in float64 from the bfloat16 inputs, 16384 tokens at a time, with nothing rounded;
the GELU is written as `pre * erfc(-pre / sqrt(2)) / 2`, the same function without the cancellation of `1 + erf` in
the negative tail. Checked against Transformers' `BertIntermediate` and `BertOutput` and its XLM-RoBERTa pair, built
from the configs with the case's epsilon and run in float64 with the task's parameters: within 1.3e-13 of the largest
output on both scored draws of every case.

## Baseline

`baseline/kernel.py` is `BertLayer.feed_forward_chunk` with the two modules' forwards as a function of the input, the
parameters and the epsilon (source and changes in `task.yaml`). It runs what a training step runs: the two projections
(`F.linear` with their biases) as bfloat16 GEMMs, the GELU as a bfloat16 elementwise kernel, the residual sum rounded
to bfloat16, and the LayerNorm reading that sum, with a bfloat16 output. Its output is bitwise that of both modules in
bfloat16 and bitwise repeatable.

No production kernel computes this block at this granularity: AITER's feed-forward kernels (`ff_a16w16_ungated`,
`ff_a16w16_fused_gated`) take no biases, residual or LayerNorm, and the repository's `ffn_relu_residual_layernorm` is a
float32 ReLU block. The eager module is therefore the baseline, and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `n_tokens` | baseline |
| ---: | ---: |
| 128 | 31.5 us |
| 512 | 43.2 us |
| 2048 | 82.7 us |
| 4096 | 114 us |
| 8192 | 194 us |
| 16384 | 343 us |
| 32768 | 649 us |

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length flattened (1-64 sequences of 128-512 tokens for
BGE-large-en-v1.5, up to 8192 for BGE-M3), from 128 to 32768 tokens; the block treats every token alone. The 48 cases:

- Seven performance cases (also checked), at the default epsilon: 128, 512, 2048, 4096, 8192, 16384 (the inventory
  point, 32 x 512) and 32768 tokens.
- 41 correctness-only cases: every residue of the token count modulo 32; every residue modulo 4 in each power-of-two
  bucket from 1024 tokens up; an odd size in every bucket; an odd multiple of each power of two from 16 to 32768
  (those of 16 to 512 above 4096 tokens); one past 128, 5 past 8192, 31 past a multiple of 2048 (2079, 30751), one
  short of 144 and 256, and tails of more than half a 128- and a 256-token tile. At the largest sizes the token count
  ends 1, 3, 31 and 255 rows past a multiple of 256 (32513, 32515, 30751, 32767): the last 64-, 128- or 256-row tile of
  a long input holds 1, 3, 31, 63, 127 or 255 rows.
- Seven of them take epsilon 1e-5: 134, 777, 1514, 2093, 6166, 12315 and 32514 tokens.

The largest timed and the largest checked case is 32768 tokens; it runs first.

## Inputs

`inputs.py` draws every input; statistics below are in float64 from the bfloat16 inputs, over the 96 scored draws.

- 4 random outlier channels per draw, shared by every parameter, as the trained encoders have.
- `x` stands for the attention block's output LayerNorm: a synthetic residual stream (normal, channels scaled by
  `exp(0.5 z)`, z standard normal; the outlier channels 6 times the median scale with a mean of 1.5 times it) normalized
  per token, then scaled by a weight of mean 0.9 (1.4 to 3 in the outlier channels) and shifted by a bias of standard
  deviation 0.12 (0.5 to 2 in magnitude there).
- `w_up`: standard deviation 0.036, rows scaled by `exp(0.08 z)`, each row's product with the mean of `x` normal with
  mean -0.72 and standard deviation 0.21, and 8 detector rows of norm 4.5; `b_up`: mean -0.062, standard deviation
  0.03, two units at -0.28 and two at 0.6; `w_down`: standard deviation 0.034, rows and columns scaled by `exp(0.08 z)`
  and `exp(0.11 z)`, 32 units with weights of magnitude 0.5 to 4 into each outlier channel; `layer_norm_weight`: mean
  0.86, standard deviation 0.05, 0.05 to 0.6 in the outlier channels; `layer_norm_bias`: standard deviation 0.06, 0.4
  to 1.9 in magnitude there. These follow per-tensor summary statistics of BGE-large-en-v1.5's trained checkpoint (MIT)
  at the pinned revision; no weight values are in the task.
- `b_down` is `-w_down @ gelu(b_up)` (float64, rounded to bfloat16; RMS 0.070 to 0.090, largest magnitude 1.59), so
  that a token with `x = 0` gives a LayerNorm input within bfloat16 rounding of zero.
- Spike tokens (one in 128, at least 2) lie along a detector row with alternating signs: the detector's pre-activation
  passes 101 and -104 in every draw (largest magnitude 130.19), past where an `exp`-based GELU overflows in float32.
- Flat tokens (one in 512, at least 2, and the second-to-last token) have a small `x` (elements of magnitude at most
  0.017) that puts `y`'s variance about its mean near 2^-19, 2^-17 or 2^-15 (1.85e-6 to 3.09e-5): there
  `1 / sqrt(var(y) + epsilon)` is 13% to 61% lower at epsilon 1e-5 than at 1e-12. Spike and the other flat tokens lie
  outside the last 64 tokens.
- Over the other tokens: pre-activations with a standard deviation of 1.32 to 1.81 per draw, 27.2% to 32.8% of them
  positive and 16.7% to 23.8% between -6 and -2; `y`'s per-token variance 1.10 to 147 (a draw's median 2.72 to
  6.25); `|y|` at most 370 and `|h|` at most 131, below float16's 65504.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 2e-5` (2 elements at 128 tokens; 671, two
thirds of a 1024-element token row, at 32768). The baseline rounds `pre`, `h`, the down product, the residual sum and
`out` to bfloat16; its SQNR against the bf16-rounded reference is 36.5 to 47.5 dB on the scored draws, lowest at the
smallest cases. A correct kernel that rounds at fewer or other points errs as much at other elements, most where `|y|`
is several times its row's spread and one rounding of the residual sum moves `out` by several of the row's typical
errors, so `k = 2` with no violation rejects it.

Implementations of that kind ran on the 96 scored and 2206 other draws: fused epilogues that apply the GELU in float32
and round `h` once (with `y` kept in float32 or rounded to bfloat16, and with one-pass LayerNorm statistics), every
step in float32, and the module's roundings without the rounding of `pre`, with float32 GEMMs in another layout, with
the down projection summed from float32 partial products, or on token chunks. The rule is the smallest `k` at which a
fraction of at most about 2e-5, below one token row at 32768 tokens, keeps every one of them within the bound with its
errors doubled. No `k` up to 8 does so on every draw; at `k = 8` none fails a draw (the largest admitted element is
1.28 times the bound), at most half of the admitted elements exceed `k`, and on all but 18 draws, all at 128 to 340
tokens, no other element needs more than `k / 2` (on those, one or two more need 4.0 to 5.32). A larger fraction would
admit a token row scaled by 0.8 at 32768 tokens (at least 888 of its elements exceed the bound), which this bound
rejects on every scored draw, as it rejects a zeroed row and a last partial 64-, 128- or 256-row tile left unwritten.
