# ModernBERT-large attention block, local layers, backward (bf16, hidden 1024, 16 heads of 64, window of 64 either way)

## Census origin

- Subset `model`; model `modernbert_large` (`answerdotai/ModernBERT-large` at revision
  `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`); phase train; direction backward.
- Block: `ModernBertAttention` in its 18 `sliding_attention` layers (`layers.{1, 2, 4, 5, ..., 25, 26}.attn`),
  `src/transformers/models/modernbert/modeling_modernbert.py` lines 210-289 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, encoders at batch 32 x 512)
  gives these blocks 35.9% of the model's training floor, 52% of it in the backward.
- Configuration: `hidden_size` 1024, `num_attention_heads` 16 (64 channels each), `local_attention` 128 (so
  `sliding_window` 64 either way), `local_rope_theta` 1e4, `attention_bias` false, `attention_dropout` 0.

## Interface

The vector-Jacobian product of the block's forward, per sequence of `seq_len` tokens (training: no padding,
dropout 0, positions 0 .. seq_len - 1, non-causal):

```text
q, k, v = split(hidden_states @ wqkv_weight^T)        three [seq_len, 16 heads, 64], no bias
q = q * cos + [-q[32:], q[:32]] * sin                 per head; k likewise
a[p, h] = sum over |j - p| <= 64 of softmax_j(q[p, h] . k[j, h] / 8) v[j, h]
out = a @ wo_weight^T                                 [seq_len, 1024], no bias
```

Inputs: `hidden_states` `[batch, seq_len, 1024]`; `cos`, `sin` `[seq_len, 64]`, the model's local rotary tables at
positions 0 .. seq_len - 1 (the only positions the task declares); `wqkv_weight` `[3072, 1024]` (rows 0-1023 q,
1024-2047 k, 2048-3071 v, head `h` in rows `64 h .. 64 h + 63` of each); `wo_weight` `[1024, 1024]`; `grad_out`
`[batch, seq_len, 1024]`. Outputs: `grad_hidden_states`, `grad_wqkv_weight` and `grad_wo_weight`, the gradients of
`out . grad_out`, each in its tensor's shape; `cos` and `sin` get none. Every tensor is bfloat16; nothing is mutated.
Nothing the forward saved is given: an implementation recomputes what it needs.

## Reference

`reference.py` takes `torch.autograd.grad` through a float64 forward that follows `ModernBertAttention.forward`
(lines 250-289, with `eager_attention_forward`, lines 154-173, `rotate_half`, lines 176-180, and
`apply_rotary_pos_emb`, lines 183-207, of the file and commit above), blockwise over the window, one sequence at a
time; nothing is rounded. Check: on two draws each of 1 x 128, 3 x 129, 2 x 141, 1 x 1025, 2 x 1033 and 1 x 4099,
autograd through Transformers' `ModernBertAttention` (layer 1, eager attention, the mask
`create_bidirectional_sliding_window_mask` builds) in float64 matched each gradient to at most 3.5e-15 of its largest
element, and in bfloat16 equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` runs autograd through a port of `ModernBertAttention.forward` (lines 250-289) on its training
path with Transformers' `eager` attention and the mask `create_bidirectional_sliding_window_mask` builds for it
without padding (0 where `|q_idx - kv_idx| <= 64`, the bfloat16 minimum elsewhere). The model's default `sdpa` path
computes the same function, but its masked memory-efficient kernel returns run-to-run different results in the
scoring image (17 x 1078 tokens). The port recomputes the projection, the rotary embedding and the attention, takes
the output projection's gradients as `F.linear`'s backward does, and computes no forward output nothing reads. No
production kernel computes this backward with its projections, rotary embedding and window: **the score is the
speedup over this PyTorch port.** It rounds where autograd through the bf16 module rounds (products and gradients in
bfloat16, the softmax and its backward in float32); its time grows with `seq_len^2`. To bound memory the attention
runs on groups of sequences whose logits hold at most 2^30 elements.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 8 x 512 | 32 x 512 | 1 x 2048 | 4 x 2048 | 16 x 1024 | 1 x 8192 | 32 x 1024 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.306 | 0.442 | 0.397 | 1.16 | 3.63 | 1.45 | 4.87 | 5.55 | 17.4 | 10.8 | 66.6 |

## Workloads

`batch` 1-32 sequences of `seq_len` 128-8192 tokens (at most 262144 tokens). Eleven performance cases run from 128 to
32768 tokens: 1 x 128, 8 x 128, 1 x 512, 8 x 512, the inventory point 32 x 512, 1 x 2048, 4 x 2048, 16 x 1024,
1 x 8192, 32 x 1024 and 4 x 8192. The 74 correctness-only cases cover:

- sequences of at most 129 tokens, in which a query sees both ends of its sequence (1 x 129, 3 x 129, 32 x 129);
- lengths 1 to 7 past a multiple of 512, 1024, 2048 or 4096, alone (1 x 513 to 1 x 4100) and in batches (2 x 513 to
  32 x 4100);
- odd multiples of 64 to 2048, alone (1 x 4160 to 1 x 6144) and in batches (3 x 320 to 32 x 6144);
- last 64-, 128- and 256-row tiles of 1 to 3 rows or one short of full, at the largest lengths and token counts and in
  short sequences, and in each power-of-two range of `seq_len` last 128-row tiles of 17-32, 33-63, 65-96 and 97-127
  rows;
- every residue of the token count modulo 32 and of `seq_len` modulo 16, every residue of the token count modulo 4 in
  each power-of-two range from 128 to 262144 tokens, and token counts that are odd multiples of 32 to 2048 within
  4096-8191 tokens and within 131072-262144 (32 x 4097 to 32 x 4160);
- the `_hardtail` case 31 x 8189 (Inputs), and both axes at their maximum (32 x 8192, the largest checked case).

## Inputs

All drawn by `inputs.py`. Weight scales are the trained checkpoint's median standard deviations (Apache-2.0; read
once, not part of the task); the activations are synthetic.

- `cos`, `sin`: `ModernBertRotaryEmbedding`'s local tables (`1e4^(-i/32)` inverse frequencies in float32,
  `[freqs, freqs]`, rounded to bfloat16).
- `hidden_states`: a LayerNorm without bias (weight normal with mean 0.5 and standard deviation 0.09, two channels at
  0.1) of a synthetic residual stream: normal, each channel scaled by `exp(0.5 z)`, plus a component of norm 16 along
  a random direction `u` shared by every token; each token but a sequence's first and last, with probability 1/16
  (markers), adds a component of norm 16 over 4 channels. The first and last token of every sequence (`[CLS]`,
  `[SEP]`) lie almost entirely on 16 "massive" channels each.
- Weights: normal with standard deviations 0.071 (`wqkv_weight`) and 0.068 (`wo_weight`). The value rows have no
  component along `u`; their columns at the massive channels are 0.01 times the usual.
- Head roles, in a random order per draw: 4 edge heads peaking at a distance of +64.5 or -64.5, 2 neighbour heads at
  +1 and -1, 2 self heads, 6 ordinary heads (temperatures log-uniform on [1, 1.4]) and 2 strong sink heads read by
  the markers' queries: one built to put a logit of 240 to 300 on `[SEP]`, the other logits of 125 to 145 and 15 to 20
  lower on the two sinks. Every other head reads `[CLS]` and `[SEP]` at logit offsets uniform on [0, 5.5].
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss), times 2^12 (a token-sum loss) on a fair coin
  per draw; each token's row is zero with probability 1/16 (never a sequence's first token or its last 64); in
  `_hardtail` cases the batch's last 256 tokens' rows are 16 times larger. Of the 58 scored draws of 16384 tokens or
  more, 33 have the token-mean magnitude and 25 the token-sum one.
- On every scored draw (float64 logits, every query row): the largest logit is 115.25 to 321.76, on `[SEP]` in 167 of
  the 170; 0.0067% to 0.875% of the (head, query) rows have a logit past 88.7, each with its next logit at least 16.22
  lower; no logit of the 14 other heads passes 29.62.

## Comparison

- `grad_hidden_states`: `baseline_relative` with `k = 8` and `max_violation_fraction` 3.1e-5. An element passes when
  its error is at most 8 times the larger of the baseline's error there and its 1024-element row's error RMS, plus
  2^-8 of the reference value; at most `floor(3.1e-5 x elements)` may exceed that, none by more than 16 times; the
  mean error must pass the bias test. Correct implementations that keep the logits and the softmax's gradient in
  float32 (flash-style) err differently from the baseline in some rows, and a few elements exceed `k = 8` on some
  draws (at most 2 at 1 x 128 and 1.95 times the bound, over the 170 scored and 1095 fresh draws). The fraction is
  twice that need at 1 x 128: it admits 4 elements there, 32 at 1024 tokens and 8321 (about eight rows) at 32 x 8192.
- `grad_wqkv_weight`: `sqnr` with `min_db` 33.5, 3.1 dB below the least accurate correct implementation over those
  draws (the eager module, 36.6 dB; the others 43.2 dB or more), against the reference rounded to bfloat16. Each
  element sums a query, key or value gradient times an input channel over every token, and flash-style
  implementations' errors there exceed any per-element bound up to `k = 8`. A uniform scale error of 3% fails every
  draw, and the `_hardtail` case fails a gradient that leaves out the key and value terms of the batch's last
  `tokens mod B` tokens (B = 4 to 256).
- `grad_wo_weight`: `baseline_relative` with `k = 7` and `max_violation_fraction` 1e-6 (one element); correct
  implementations' largest error was at most 0.84 of the bound, and a uniform scale error of 3% fails every draw.
