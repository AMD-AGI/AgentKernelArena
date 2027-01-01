# Attention block of the BGE encoders, forward (bf16, hidden 1024, 16 heads of 64, residual LayerNorm)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `bge_large_en_v1_5` (`BAAI/bge-large-en-v1.5` at
  `d4aa6901d3a41ba39fb536a557fa166f842b0e09`), `bge_m3` (`BAAI/bge-m3` at `5617a9f61b028005a4858fdac845db406aefb181`)
  and `bge_reranker_v2_m3` (`BAAI/bge-reranker-v2-m3` at `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`): hidden size 1024,
  16 heads of 64, `layer_norm_eps` 1e-12 (BGE-large-en-v1.5, 512-token context) or 1e-5 (the others, 8192). Dropout
  (0.1) is taken as 0, and the float32 checkpoints run in bfloat16.
- Block `BertAttention` (`src/transformers/models/bert/modeling_bert.py` lines 297-324 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and `XLMRobertaAttention` (`modeling_xlm_roberta.py` lines 342-369), the
  same code, in all 24 layers. The Census v2 training inventory (MI355X, batch 32 x 512) gives these blocks 38.5% of
  BGE-large-en-v1.5's training floor, 38.2% of BGE-M3's and 38.3% of BGE-reranker-v2-m3's, 70% of it in the backward.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0), with `x = hidden_states`:

```text
q = x @ query_weight^T + query_bias, k and v likewise      [seq_len, 16 heads, 64]
a[i, h] = sum_j softmax_j(q[i, h] . k[j, h] / 8) v[j, h]    every key j of the sequence (no mask)
y = a @ dense_weight^T + dense_bias + x                    [seq_len, 1024]
out = (y - mean(y)) / sqrt(var(y) + epsilon) * layer_norm_weight + layer_norm_bias
```

Inputs: `hidden_states` `[batch, seq_len, 1024]`; `query_weight`, `key_weight`, `value_weight`, `dense_weight`
`[1024, 1024]` (`[out, in]`, head `h` in rows `64 h .. 64 h + 63`) with their biases `[1024]`; `layer_norm_weight` and
`layer_norm_bias` `[1024]`; the float32 scalar `epsilon`. The LayerNorm runs over each token's 1024 channels with the
biased variance. `epsilon` is 1e-12 by default and 1e-5 in the cases that say so; the domain is these two values.
Output: `out` `[batch, seq_len, 1024]`. Every tensor is bfloat16; nothing is mutated. How a kernel computes the function
is free (fused projections, flash attention, fused epilogues). The key bias adds `q . key_bias / 8` to a whole row of
logits, which the softmax cancels.

## Reference

`reference.py` computes each sequence in float64 from the bfloat16 inputs: the projections, the logits of each block of
1024 queries against every key and their softmax (written out as `exp(x - max) / sum`), the output projection, the
residual and the LayerNorm; nothing is rounded. Check: on both draws of seven cases (1 x 128 to 1 x 4097, flat sequences
and epsilon 1e-5 among them), Transformers' `BertAttention` and `XLMRobertaAttention`, built from the configs with the
case's epsilon and run in float64 (eager attention, softmax written out), matched it to 1.7e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `BertAttention.forward` with Transformers' eager attention (source, lines and changes in
`task.yaml`): bfloat16 projections with their biases, a bfloat16 logit product scaled by 1/8, a softmax rounded to
bfloat16, a bfloat16 product with the values, a bfloat16 output projection, the residual sum rounded to bfloat16 and
`F.layer_norm` with a bfloat16 output. The models' default `sdpa` path is not used: the scoring image's flash and
memory-efficient `scaled_dot_product_attention` kernels return run-to-run different, sometimes wrong results for long
non-causal sequences of 64-channel heads. No production kernel computes this block with its projections, residual and
LayerNorm, so the port is the baseline: **the score is the speedup over this PyTorch port.** Four runs of every case's
draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 32 x 128 | 1 x 512 | 32 x 512 | 64 x 512 | 4 x 2048 | 1 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.0581 | 0.185 | 0.0788 | 0.777 | 1.48 | 1.09 | 2.86 | 11.4 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens, at most 32768 tokens in all (`inputs.py` refuses larger calls).
Eight performance cases time both models' contexts: 1 x 128, 32 x 128, 1 x 512, the inventory point 32 x 512, 64 x 512,
4 x 2048, 1 x 8192 and 4 x 8192 (the largest timed and checked size, 32768 tokens). The 64 correctness-only cases cover
every residue of the length modulo 16 and of the token count modulo 32, every residue modulo 4 in each power-of-two
bucket of the token count from 128 to 32767, a last 128-row tile of 1-3, 17-32, 33-63, 65-96 and 97-127 rows in each
power-of-two bucket of the token count and of the length, lengths that are odd multiples of 64 to 2048 (192 to 8128,
alone and in batches), lengths 1 to 7 past multiples of 512 to 4096 (513 to 6145, alone and in batches of up to 13),
last 64-, 128- and 256-row tiles of 1 to 255 rows at lengths 8065 to 8191, and batches of 17 to 64 sequences of
unaligned lengths (17 x 333, 24 x 1337, 40 x 700, 64 x 509). Thirteen cases hold a flat sequence (suffix `_flat`,
below); nine of them take `epsilon` 1e-5, one in each power-of-two bucket of the token count from 128 to 32767 and
1 x 8191.

## Inputs

All drawn by `inputs.py`. Weight scales follow per-tensor statistics of BGE-large-en-v1.5's trained checkpoint (MIT) at
the pinned revision; activations are synthetic. Statistics are float64 from the bfloat16 inputs, over every row of every
scored draw.

- `hidden_states` is a previous LayerNorm's output: a residual stream (normal, channels scaled by `exp(0.5 z)`, 4
  outlier channels at 8 times the median scale, unit mean square, plus a component of norm `16 (1 + 0.04 z)` along a
  shared direction `u`) normalized per token, scaled by a weight of mean 0.87 and shifted by a bias of mean 0.03.
- Three special tokens per sequence (flat sequences aside): `[CLS]` first, `[SEP]` last and a middle separator at a
  random position from 64 on, each almost entirely on its own 3 "massive" channels.
- Weights normal with standard deviation 0.038 (`query`, `key`), 0.028 (`value`) and 0.029 (`dense`); biases 0.083
  (`query`), 0.147 (`key`) and 0.02 (`value`, 4 channels at +-0.15); `dense_bias` 0.027 (2 channels at +-0.15).
  `layer_norm_weight` has mean 0.91 (standard deviation 0.077, 4 channels at 0.75 to 2.6), `layer_norm_bias` standard
  deviation 0.128 (channels at -1.5 and 1.2).
- Head roles: temperatures log-uniform on [1, 1.2]; 2 self heads; in every head a key row reads `[CLS]` and one both
  separators, and query rows reading `u` give them a logit offset uniform on [0, 7]; 5 more row pairs add 20 to 26 each
  on `[CLS]` in one head and 42 to 46 on the separators in two (the middle separator's key 0.96 times the last one's).
  The special tokens' values are about a tenth of an ordinary token's.
- What this gives: each draw's largest logit is 237.43 to 266.52; 18.31% to 18.75% of the (head, query) rows have a
  maximum past 88.7 (where `exp` overflows float32), the others' maxima at most 19.47; the lowest row maximum is -0.23
  to 2.27, so the rows' maxima span at least 235 and no constant shift keeps every row in range. On the rows past 88.7
  the largest logit leads the second by 5.71 or more, and on two thirds of them or more (the separator heads) it is on
  the last token. `|y|` stays below 31.6.
- Flat sequences (cases ending `_flat`; the first sequence, or the only one): drawn after every other input, each
  token's hidden state is `s (z - mean(z)) + s c` with `z` standard normal over the channels, `c` standard normal and
  `s^2` log-uniform on [2^-15, 2^-11], and `dense_bias` is `-dense_weight @ value_bias` (rounded to bfloat16). Its keys
  and values are then nearly the biases, so the LayerNorm input's variance about its mean is 2.68e-5 to 5.49e-4, where
  `1 / sqrt(var + epsilon)` is 0.89% to 14.7% lower at epsilon 1e-5 than at 1e-12.

## Comparison

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 2e-5` (2 elements at 128 tokens, 671 at 32768,
two thirds of a 1024-element token row). The baseline rounds the projections, the logits, the probabilities, the
attention output, the output projection, the residual sum and `out` to bfloat16; its SQNR against the bf16-rounded
reference is 49.93 to 50.58 dB on the scored draws without a flat sequence and 45.74 to 49.78 dB with one (a flat
token's LayerNorm divides every upstream rounding by its small spread). A correct kernel that rounds at fewer or other
points errs as much at other elements, most on flat tokens, so `k = 2` with no violation rejects it.

Implementations of that kind ran on the 144 scored and 1899 other draws: flash-style attention (probabilities rounded to
bfloat16 normalized or not, or kept in float32), the math SDPA path, a fused q/k/v projection, the output projection
with the residual and the LayerNorm in float32, one-pass LayerNorm statistics, and float32 throughout. The rule is the
smallest `k` at which a fraction of at most about 2e-5, below one token row at 32768 tokens, keeps every one of them
within the bound with its errors doubled. No `k` up to 8 does so on every draw; at `k = 8` none fails a draw (the
largest admitted element is 1.27 times the bound) and at most half of the admitted elements exceed `k`; no other element
needs more than `k / 2` except on 40 of the implementation-draws: single sequences of 128 to 205 tokens, where one to
three more do, and cases with a flat sequence, where up to 176 more do. Their mean error stays within 0.16 of the bias
test's fallback allowance. A token row zeroed or scaled by 0.8 fails this bound on every scored draw of every case, the
first and the last row of the batch alike (792 or more of a scaled row's elements exceed it at 32768 tokens).
