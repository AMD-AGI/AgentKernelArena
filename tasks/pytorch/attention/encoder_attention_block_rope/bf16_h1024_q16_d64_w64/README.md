# ModernBERT-large attention block, local layers, forward (bf16, hidden 1024, 16 heads of 64, window of 64 either way)

## Census origin

- Subset `model`; model `modernbert_large` (`answerdotai/ModernBERT-large` at revision
  `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`); phase train; direction forward.
- Block: `ModernBertAttention` in its 18 `sliding_attention` layers (`layers.{1, 2, 4, 5, ..., 25, 26}.attn`),
  `src/transformers/models/modernbert/modeling_modernbert.py` lines 210-289 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, encoders at batch 32 x 512)
  gives these blocks 35.9% of the model's training floor, 52% of it in the backward.
- Configuration: `hidden_size` 1024, `num_attention_heads` 16 (64 channels each), `local_attention` 128 (so
  `sliding_window` 64 either way), `local_rope_theta` 1e4, `attention_bias` false, `attention_dropout` 0. The layer's
  `attn_norm` (a LayerNorm) and the residual add are outside the block.

## Interface

Per sequence of `seq_len` tokens (training: no padding, dropout 0, positions 0 .. seq_len - 1, non-causal):

```text
q, k, v = split(hidden_states @ wqkv_weight^T)        three [seq_len, 16 heads, 64], no bias
q = q * cos + [-q[32:], q[:32]] * sin                 per head; k likewise
a[p, h] = sum over |j - p| <= 64 of softmax_j(q[p, h] . k[j, h] / 8) v[j, h]
out = a @ wo_weight^T                                 [seq_len, 1024], no bias
```

Inputs: `hidden_states` `[batch, seq_len, 1024]`; `cos`, `sin` `[seq_len, 64]`, the model's local rotary tables at
positions 0 .. seq_len - 1 (the only positions the task declares; both halves of a row are equal), shared by the
batch; `wqkv_weight` `[3072, 1024]` (`attn.Wqkv.weight`: rows 0-1023 give q, 1024-2047 k, 2048-3071 v, head `h` in
rows `64 h .. 64 h + 63` of each); `wo_weight` `[1024, 1024]` (`attn.Wo.weight`). Output: `out`
`[batch, seq_len, 1024]`. Every tensor is bfloat16; nothing is mutated. How a kernel computes the function is free (a
fused projection, flash attention over the window's band).

## Reference

`reference.py` follows `ModernBertAttention.forward` (lines 250-289, with `eager_attention_forward`, lines 154-173,
`rotate_half`, lines 176-180, and `apply_rotary_pos_emb`, lines 183-207, of the file and commit above) in float64,
per block of 1024 queries against the keys within 64 positions of the block, the softmax written as
`exp(x - max) / sum`; nothing is rounded. Check: on two draws each of 1 x 128, 3 x 129, 2 x 141, 1 x 1025, 2 x 1033
and 1 x 4099, Transformers' `ModernBertAttention` (layer 1, eager attention, the mask
`create_bidirectional_sliding_window_mask` builds) in float64 matched it to at most 3.5e-15 of the largest output, and
in bfloat16 equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` ports `ModernBertAttention.forward` (lines 250-289) on its training path with Transformers'
`eager` attention, the helpers it calls and the mask `create_bidirectional_sliding_window_mask` builds for it without
padding (0 where `|q_idx - kv_idx| <= 64`, the bfloat16 minimum elsewhere). The model's default `sdpa` path computes
the same function, but its masked memory-efficient kernel returns run-to-run different results in the scoring image
(17 x 1078 tokens). No production kernel computes this block with its projections, rotary embedding and window:
**the score is the speedup over this PyTorch port.** It rounds where the module rounds: bfloat16 projection, rotary
embedding in float32 rounded to bfloat16, bfloat16 logits of every query against every key of its sequence plus the
mask, a float32 softmax rounded to bfloat16, bfloat16 probabilities times values and output projection. Its time
grows with `seq_len^2`, the block's necessary work with `seq_len`. To bound memory the attention runs on groups of
sequences whose logits hold at most 2^30 elements.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 8 x 512 | 32 x 512 | 1 x 2048 | 4 x 2048 | 16 x 1024 | 1 x 8192 | 32 x 1024 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.132 | 0.195 | 0.177 | 0.489 | 1.46 | 0.610 | 2.02 | 2.24 | 7.67 | 4.40 | 29.0 |

## Workloads

`batch` 1-32 sequences of `seq_len` 128-8192 tokens (at most 262144 tokens). Eleven performance cases run from 128 to
32768 tokens: 1 x 128, 8 x 128, 1 x 512, 8 x 512, the inventory point 32 x 512, 1 x 2048, 4 x 2048, 16 x 1024,
1 x 8192, 32 x 1024 and 4 x 8192. The 66 correctness-only cases cover:

- sequences of at most 129 tokens, in which a query sees both ends of its sequence (1 x 129, 3 x 129, 32 x 129);
- lengths 1 to 7 past a multiple of 512, 1024, 2048 or 4096, alone (1 x 513 to 1 x 4100) and in batches (2 x 513,
  2 x 2049, 16 x 4097, 31 x 4099);
- odd multiples of 64 to 2048, alone (1 x 4160 to 1 x 6144) and in batches (3 x 320 to 32 x 6144);
- last 64-, 128- and 256-row tiles of 1 to 3 rows or one short of full, at the largest lengths and token counts
  (1 x 4097 to 1 x 4099, 1 x 8191, 16 x 4097, 9 x 7359, 31 x 4099, 31 x 8191) and in short sequences, and in each
  power-of-two range of `seq_len` last 128-row tiles of 17-32, 33-63, 65-96 and 97-127 rows;
- every residue of the token count modulo 32 and of `seq_len` modulo 16, and every residue of the token count modulo 4
  in each power-of-two range from 128 to 262144 tokens;
- both axes at their maximum (32 x 8192, the largest checked case) and 16 x 8192.

## Inputs

All drawn by `inputs.py`. Weight scales are the trained checkpoint's median standard deviations (Apache-2.0; read
once, not part of the task); the activations are synthetic.

- `cos`, `sin`: `ModernBertRotaryEmbedding`'s local tables (`1e4^(-i/32)` inverse frequencies in float32,
  `[freqs, freqs]`, rounded to bfloat16), as the model passes them to every local layer.
- `hidden_states`: a LayerNorm without bias (weight normal with mean 0.5 and standard deviation 0.09, two channels at
  0.1) of a synthetic residual stream: normal, each channel scaled by `exp(0.5 z)`, 4 outlier channels at 8 times the
  median scale, plus a component of norm 16 along a random direction `u` shared by every token. The first and last
  token of every sequence (`[CLS]`, `[SEP]`) lie almost entirely on 3 "massive" channels each.
- Weights: normal with standard deviations 0.071 (`wqkv_weight`) and 0.068 (`wo_weight`). The value rows have no
  component along `u`; their columns at the massive channels are 0.1 times the usual.
- Head roles, in a random order per draw, built through rotary pairs reading `u`: 4 edge heads whose logits peak at
  +64.5 or -64.5 (between the window's farthest key and the first key past it), 2 neighbour heads peaking at +1 and -1,
  2 self heads, 6 ordinary heads (temperatures log-uniform on [1, 1.4]) and 2 strong sink heads: one built to put a
  logit of 240 to 300 on `[SEP]`, the other logits past 88 on both sinks, the higher (140 to 170) 25 to 35 above the
  other. Every other head reads `[CLS]` and `[SEP]` at logit offsets uniform on [0, 11].
- On every scored draw (float64 logits, every query row): the largest logit is 269.36 to 367.12, on `[SEP]`; 0.146%
  to 9.28% of the (head, query) rows have a logit past 88.7, each with its next logit at least 20.98 lower; no logit of
  the 14 other heads passes 29.54. Averaged over the queries with a full window and the heads of a role, edge heads put
  99.5% to 100% of their mass on the window's last 8 keys on their side (6.2% if uniform), self heads 11.2% to 72.8% on
  their own key, neighbour heads 3.6% to 38.7% on theirs.

## Comparison

`out` uses `baseline_relative` with `k = 7` and `max_violation_fraction` 1e-6 instead of `k = 2` with no violations.
An element passes when its error is at most 7 times the larger of the baseline's error there and the RMS of the
baseline's error over its 1024-element row, plus 2^-8 of the reference value; at most `floor(1e-6 x elements)`
elements may exceed that, none by more than 16 times; the mean error must pass the bias test (a z-score within
5/sqrt(n), or else a magnitude within 7 times the baseline's mean error plus 5 times the error RMS over sqrt(n)).
Correct implementations that round at other points than the baseline (float32 logits and softmax, flash-style blocks,
the model's SDPA path) err at other elements and fail `k = 2` on most draws. `k = 7` is the smallest at which none of
them, on the 154 scored and 1092 fresh draws, had an element over the bound, their largest error staying below 0.77
of it where the fraction admits none (their SQNR 43.36 to 46.84 dB against the reference rounded to bfloat16, the
baseline's 34.45 to 37.13 dB); where their mean error passed the z-score threshold (up to 1.34 times it), it stayed
within 0.90 of the fallback allowance. The fraction admits no element below 977 tokens and 268 at 32 x 8192, under one
row, so a zeroed output row, or one scaled by 0.8, fails at every size.
