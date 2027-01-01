# Attention block of the BGE encoders, backward (bf16, hidden 1024, 16 heads of 64, residual LayerNorm)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `bge_large_en_v1_5` (`BAAI/bge-large-en-v1.5` at
  `d4aa6901d3a41ba39fb536a557fa166f842b0e09`), `bge_m3` (`BAAI/bge-m3` at `5617a9f61b028005a4858fdac845db406aefb181`)
  and `bge_reranker_v2_m3` (`BAAI/bge-reranker-v2-m3` at `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`): hidden size 1024,
  16 heads of 64, `layer_norm_eps` 1e-12 (BGE-large-en-v1.5, 512-token context) or 1e-5 (the others, 8192). Dropout
  (0.1) is taken as 0, and the float32 checkpoints run in bfloat16.
- Block `BertAttention` (`src/transformers/models/bert/modeling_bert.py` lines 297-324 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and `XLMRobertaAttention` (`modeling_xlm_roberta.py` lines 342-369), the
  same code, in all 24 layers. The Census v2 training inventory (MI355X, batch 32 x 512) gives these blocks 38.5% of
  BGE-large-en-v1.5's training floor, 38.2% of BGE-M3's and 38.3% of BGE-reranker-v2-m3's, 70% of it in the backward.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0), with `x = hidden_states`:

```text
q = x @ query_weight^T + query_bias, k and v likewise      [seq_len, 16 heads, 64]
a[i, h] = sum_j softmax_j(q[i, h] . k[j, h] / 8) v[j, h]    every key j of the sequence (no mask)
y = a @ dense_weight^T + dense_bias + x                    [seq_len, 1024]
out = (y - mean(y)) / sqrt(var(y) + epsilon) * layer_norm_weight + layer_norm_bias
```

Inputs: the forward task's (`hidden_states` `[batch, seq_len, 1024]`; `query_weight`, `key_weight`, `value_weight`,
`dense_weight` `[1024, 1024]`, `[out, in]`, with their biases `[1024]`; `layer_norm_weight`, `layer_norm_bias`; the
float32 scalar `epsilon`, 1e-12 by default and 1e-5 in the cases that say so, the domain being these two values) and
`grad_out` `[batch, seq_len, 1024]`. Outputs: `grad_<name>` of `out . grad_out` for `hidden_states` and the ten
parameters, in each tensor's shape. All bfloat16; nothing is mutated or saved from the forward. `grad_key_bias` is zero:
the key bias shifts a whole row of logits.

## Reference

`reference.py` takes `torch.autograd.grad` through the float64 forward of each sequence: the projections, the attention
of each block of 1024 queries (softmax written out as `exp(x - max) / sum`), the output projection, the residual and the
LayerNorm, differentiated block by block. Nothing is rounded. Check: on both draws of six cases (flat and epsilon-1e-5
ones among them), `torch.autograd.grad` through Transformers' `BertAttention` and `XLMRobertaAttention`, built from the
configs with the case's epsilon and run in float64 (eager attention, softmax written out), matched every gradient but
the zero `grad_key_bias` to 3.8e-15 of its largest element.

## Baseline

`baseline/kernel.py` takes `torch.autograd.grad` through the port of `BertAttention.forward` with Transformers' eager
attention (source, lines and changes in `task.yaml`): the module's bfloat16 forward and autograd's bfloat16 backward.
Every forward product it computes is one the backward reads (projections, probabilities, attention output, the
LayerNorm's input and statistics). The models' default `sdpa` path is not used: the scoring image's flash and
memory-efficient kernels return run-to-run different, sometimes wrong results for long non-causal sequences of
64-channel heads. No production kernel computes this backward with its projections, residual and LayerNorm: **the score
is the speedup over this PyTorch port.** Four runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 32 x 128 | 1 x 512 | 32 x 512 | 64 x 512 | 4 x 2048 | 1 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.249 | 0.650 | 0.336 | 2.36 | 4.34 | 2.81 | 7.96 | 31.5 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens, at most 32768 tokens in all (`inputs.py` refuses larger calls).
Eight performance cases time both models' contexts: 1 x 128, 32 x 128, 1 x 512, the inventory point 32 x 512, 64 x 512,
4 x 2048, 1 x 8192 and 4 x 8192 (the largest timed and checked size, 32768 tokens). The 65 correctness-only cases cover
every residue of the length modulo 16 and of the token count modulo 32, every residue modulo 4 in each power-of-two
bucket of the token count from 128 to 32767, a last 128-row tile of 1-3, 17-32, 33-63, 65-96 and 97-127 rows in each
power-of-two bucket of the token count and of the length, lengths that are odd multiples of 64, 128, 256, 512, 1024 or
2048 (192 to 8128), lengths 1 to 7 past multiples of 512 to 4096, last 64-, 128- and 256-row tiles of 1 to 255 rows at
lengths 8065 to 8191, and batches of 17 to 64 sequences of unaligned lengths (17 x 333, 24 x 1337, 40 x 700, 64 x 509).
Eleven cases hold a flat sequence (suffix `_flat`); seven of them take `epsilon` 1e-5, one in each power-of-two bucket
of the token count from 256 to 32767. Three (1 x 4097, 5 x 4099, 1 x 8191) end `_seqtail`.

## Inputs

All drawn by `inputs.py`: the forward task's generator, tempered where its stresses would make gradients degenerate;
weight scales follow BGE-large-en-v1.5's trained checkpoint (MIT), activations are synthetic. Statistics are float64
from the bfloat16 inputs, over every row of every scored draw.

- `hidden_states` is a previous LayerNorm's output: a residual stream (channels scaled by `exp(0.25 z)`, plus a
  component of norm `16 (1 + 0.04 z)` along a shared direction `u`) normalized per token, scaled by a weight of mean
  0.87 and shifted by a bias of mean 0.03. One in 16 ordinary tokens (a "marker") also has a component of norm 32 over
  16 channels that are quiet in the other tokens. Three special tokens per sequence: `[CLS]` first, `[SEP]` last and a
  middle separator at a random position from 64 on, each on its own 16 channels.
- Weights and biases are drawn as in the forward task (standard deviations 0.038, 0.038, 0.028 and 0.029; biases 0.083,
  0.147, 0.02 and 0.027); `layer_norm_weight` has mean 0.91, `layer_norm_bias` standard deviation 0.128.
- Heads: temperatures log-uniform on [1, 1.2]; 2 self heads; in every head 4 key rows read `[CLS]` and 4 both
  separators, and the matching query rows read `u`, giving them a logit offset uniform on [0, 3]. Only marker queries
  reach the strong heads: 5 rows add 22 to 28 each on `[CLS]` in one head, and 21 to 23 each on the separators in two
  (the middle separator's key 0.92 times the last one's). Special tokens' values are about a tenth of an ordinary
  token's.
- Logits: each draw's largest logit is 117.28 to 152.15; 0.48% to 1.20% of the (head, query) rows (1.08% to 1.20% in
  cases without a flat sequence: the marker rows of the strong heads) have a maximum past 88.7, where `exp` overflows
  float32, and lead their second key by 5.17 or more.
- `grad_out` is normal with standard deviation 2^-20, a token-mean loss's gradient without loss scaling, times 2^12 (a
  token-sum loss's) when a fair coin drawn after the normals says so: 76 of the 146 scored draws take it, and the cases
  of 24000 tokens or more hold both magnitudes between them. One token in 32 of each sequence (never a special token or
  one of its last 64) gets an exactly zero row. Cases ending `_seqtail` scale each sequence's last row by 8.
- Flat sequences (cases ending `_flat` with two or more sequences; the first one): drawn after every other input, each
  token's hidden state is `s (z - mean(z)) + s c` (`z` standard normal over the channels, `c` standard normal, `s^2`
  log-uniform on [2^-15, 2^-11]), `dense_bias` is `-dense_weight @ value_bias` rounded to bfloat16, and its `grad_out`
  rows are 2^-6 times the others'. Its LayerNorm input has a variance about its mean of 2.67e-5 to 5.44e-4, where
  `1 / sqrt(var + epsilon)` is 0.90% to 14.7% lower at epsilon 1e-5 than at 1e-12.

## Comparison

Correct implementations rounding at other points than the baseline ran on the 146 scored and 2245 other draws:
flash-style backward with `D = rowsum(dO * O)` from the float32 or the bfloat16 output or as `rowsum(P * dP)`, a float32
attention core, the output projection and residual in float32, the input gradient's terms summed in float32, float32
projections, and float32 throughout. Each `sqnr` floor is at least 3 dB below the least accurate of them (the baseline
included), against the reference rounded to bfloat16.

- `grad_hidden_states`: `baseline_relative`, `k = 8`, `max_violation_fraction = 3e-5` (3 elements at 128 tokens, 1006 at
  32768, under one token row). In marker rows, one-hot in the strong heads, the query gradient is the small difference
  `dP - D`, and `D` from the bfloat16 output errs there by several times the baseline's error; at `k = 8` no
  implementation exceeds the fraction on any draw (9 of 15537 implementation-draws, single sequences of 128 to 156
  tokens, use every admitted element). A zeroed token row fails every case.
- `grad_query_weight`, `grad_key_weight`, `grad_value_weight`, `grad_dense_weight`: `sqnr` with `min_db` 36.5, 37.5, 40
  and 43 (least accurate 39.67, 40.54, 43.12 and 46.37 dB). At `k = 8` correct implementations need up to 3.1e-3, 2.1e-3
  and 5.0e-4 of the first three (a margin of two passes a whole row), and up to 86 elements of the fourth need more than
  `k / 2`. A 3% scale of any of them, or a float8 (e4m3) product with per-tensor scales, fails these floors (all fifteen
  cases tested).
- `grad_query_bias`: `sqnr` with `min_db` 32 (least accurate 35.22 dB): at `k = 8` single elements of this one-row
  output exceed the bound.
- `grad_key_bias`, zero in exact arithmetic: `tolerance` with `atol` 0.008, 2.5 times the largest magnitude a correct
  implementation wrote (3.2e-3, on a token-sum draw of 24 x 1337; it grows with the number of sequences).
- `grad_value_bias`, `grad_dense_bias`, `grad_layer_norm_weight`: `baseline_relative`, `k = 8`, no violation; their
  elements need at most 5, 4 and 6 times the baseline-relative term.
