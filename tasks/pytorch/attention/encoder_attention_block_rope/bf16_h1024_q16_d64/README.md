# ModernBERT-large attention block, global layers, forward (bf16, hidden 1024, 16 heads of 64)

## Census origin

- Subset `model`; model `modernbert_large` (`answerdotai/ModernBERT-large` at revision
  `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`); phase train; direction forward.
- Block: `ModernBertAttention` in the 10 `full_attention` layers (`layers.{0, 3, ..., 27}.attn`;
  `src/transformers/models/modernbert/modeling_modernbert.py` lines 210-289 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, encoders at batch 32 x 512
  tokens) gives these blocks 18.1% of the model's training floor (16.3% for layers 3 to 27, 1.8% for layer 0), 53% of it
  in the backward.
- Configuration: `hidden_size` 1024, 16 heads of 64 channels, `global_rope_theta` 160000 over all 64 channels, no
  attention bias, attention dropout 0, context 8192.

## Interface

Per sequence of `seq_len` tokens (training: no padding, dropout 0, every token attending to every token of its own
sequence, positions 0 .. seq_len - 1):

```text
q, k, v = split(hidden_states @ wqkv_weight^T)   three [seq_len, 16 heads, 64], no bias
q = q * cos + rotate_half(q) * sin, rotate_half(x) = [-x[32:], x[:32]];  k likewise
a[i, h] = sum over every j of softmax_j(q[i, h] . k[j, h] / 8) v[j, h]
out = a @ wo_weight^T                            [seq_len, 1024], no bias
```

Inputs: `hidden_states` `[batch, seq_len, 1024]`; `cos`, `sin` `[seq_len, 64]` (the model's global rotary tables at
positions 0 .. seq_len - 1, shared by the batch; the two halves of each row are equal); `wqkv_weight` `[3072, 1024]`
(rows 0-1023 give q, 1024-2047 k, 2048-3071 v, head `h` in rows `64 h .. 64 h + 63` of each); `wo_weight`
`[1024, 1024]`. Output: `out` `[batch, seq_len, 1024]`. Every tensor is bfloat16; nothing is mutated. How a kernel
computes the function is free (a fused projection, the rotary embedding in a prologue, flash attention).

## Reference

`reference.py` follows `ModernBertAttention.forward` (lines 250-289 of the file and commit above) and computes each
sequence in float64: the fused projection, the rotary embedding with the given tables, for each block of 1024 queries
the logits against every key of the sequence and their softmax (written out as `exp(x - max) / sum`), the weighted
values and the output projection; nothing is rounded. Check: on this generator's draws (seeds 11 and 12 of 1 x 128,
3 x 129, 2 x 300 and 1 x 1000, and of 1 x 200 and 2 x 513 with the `_seqtail` structure), Transformers'
`ModernBertAttention` built from the model's configuration as layer 3 and run in float64 on the GPU (eager attention,
its float32 casts promoted) matched it to at most 4.5e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `ModernBertAttention.forward` on its training path with Transformers' "eager" attention and
the functions it calls (`eager_attention_forward`, `rotate_half`, `apply_rotary_pos_emb`). No production kernel computes
this block with its projections and rotary embedding, so the port is the baseline: **the score is the speedup over this
PyTorch port.** The model's default "sdpa" path is not ported: in the scoring image, `scaled_dot_product_attention`
without a mask is run-to-run nondeterministic at head dim 64 from 4 x 8192 tokens. The port rounds where the module
rounds (bfloat16 projections, the rotary embedding in float32 rounded to bfloat16, bfloat16 logits, a float32 softmax
rounded to bfloat16, bfloat16 products) and runs the attention on groups of sequences whose logits hold at most 2^30
elements. Four runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 32 x 128 | 1 x 512 | 32 x 512 | 64 x 512 | 16 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.105 | 0.325 | 0.146 | 1.33 | 2.61 | 2.00 | 1.76 | 6.28 | 12.2 | 25.0 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens (the model's context), at most 32768 tokens per call (`inputs.py`
refuses larger calls). Ten performance cases run from 128 to 32768 tokens: 1 x 128, 32 x 128, 1 x 512, the inventory
point 32 x 512, 64 x 512 (the batch maximum), 16 x 1024, 4 x 2048, 1 x 8192, 8 x 4096 and 4 x 8192. Forty-five
correctness-only cases, up to 4 x 8191 (32764 tokens), cover token counts at every residue modulo 32, lengths at every
residue modulo 16, every residue modulo 4 of both in each power-of-two band from 128 up, sequences ending 1, 2, 3, 6 or
7 rows past a multiple of 512 to 4096 (from 21 x 513 and 1 x 1025 to 4 x 6145 and 3 x 7169), lengths that are odd
multiples of 64 to 2048 (from 1 x 192 to 3 x 6144 and 4 x 8128), sequences 63, 127 and 255 rows past their last full
64-, 128- and 256-row tile (1 x 8191, 2 x 8191, 4 x 8191) and logits of `[batch, 16, seq_len, seq_len]` on both sides of
2^31 elements (2 x 8191 below). The cases whose id ends in `_seqtail` carry the structure described under Inputs.

## Inputs

All drawn by `inputs.py`; weight scales follow per-tensor statistics of the trained checkpoint (ModernBERT-large at the
pinned revision, Apache-2.0: its `attn_norm`, `Wqkv` and `Wo` weights in 10 layers, read once and not part of the task);
activations are synthetic.

- `cos`, `sin`: `ModernBertRotaryEmbedding`'s `full_attention` tables (float32, rounded to bfloat16).
- `hidden_states`: the `attn_norm` LayerNorm (no bias, epsilon 1e-5, weight normal with mean 0.5 and standard deviation
  0.09) of a synthetic residual stream: normal, channels scaled by `exp(0.5 z)` with 4 outlier channels at 8 times the
  median scale, plus a component of norm 16 along a mean direction `u`. The first token (`[CLS]`) and `[SEP]` (the last
  token, one before it in `_seqtail` cases) of every sequence lie almost entirely on 3 "massive" channels each, quiet in
  the other tokens.
- Weights: normal with the checkpoint's median standard deviations (0.071 for `Wqkv`, 0.068 for `Wo`); the value rows
  have no component along `u` and 0.01 times the usual at `[CLS]`'s massive channels.
- Heads, in a random order per draw: 4 positional heads whose slowly rotating pairs put the largest logit at distance
  +-64.5 and +-1000.5, 2 neighbour heads (+-1), 2 self heads, a single-sink head in which rotary pairs 26-31 put a
  nominal logit of 240 to 300 on `[SEP]`, a two-sink head with logits past 88 on both sinks (the higher, `[CLS]` or
  `[SEP]` per draw, 140 to 170, the other 25 to 35 lower), a low head whose rotary pair 28 puts every key's logit about
  20 below 0 for the queries of ordinary tokens (its query rows read `u`, its key rows `-u` and the sinks), and 5
  ordinary heads (temperatures 1 to 1.4); the other heads read `[CLS]` and `[SEP]` with logit offsets of up to 11.
- Logits (float64 from the inputs, every query row of every scored draw): the largest per draw is 285.8 to 376.8, always
  on `[SEP]`; 12.2% to 12.5% of the (head, query) rows have a maximum past 88.7, where `exp` overflows float32; the row
  maxima span at least 303 in every draw (each draw's lowest lies 16.2 to 20.7 below 0); every draw has rows whose
  second key is above 88 and 13.5 to 46.3 below their top.
- `_seqtail` cases: every sequence ends in an ordinary token, with `[SEP]` one position before it, whose residual holds
  a component of norm 128 on 8 channels that are quiet elsewhere; rotary pair 24 of every head's query and key rows
  reads it (a logit of 40 on its own key) and the value rows read it `0.25 sqrt(seq_len)` times as strongly as the
  usual. Each sequence's last output row then carries 2.6% to 21.3% of that sequence's output energy.

## Comparison

`out` uses `sqnr` with `min_db` 30 against the reference rounded to bfloat16 instead of the default `baseline_relative`,
to opt out of its bias test. Every query reads the same sink keys and values, so a correct implementation that rounds
the rotated queries and keys or the probabilities at other points than the module shares rounding errors across many
rows, and they reach the output's mean through `wo_weight`'s columns: one that keeps the rotated queries and keys in
float32 fails the bias test on 15 of 1200 draws even at `k` 8 (by up to 7.4 times its allowance, on a fresh 1 x 8191
draw). A whole-output SQNR that admits every correct implementation cannot also fail one wrong token row at the largest
sizes; the package keeps the rule that no bound rejects a correct implementation, and in the `_seqtail` cases each
sequence's last row carries enough of the output that a kernel that drops or zeroes a sequence's last rows or keys fails
there. The floor sits at least 3 dB below the lowest SQNR, over the scored draws and 1090 fresh ones, of the baseline
and the implementations tried that round where the module rounds or at fewer points (flash-style cores with the
probabilities rounded to bfloat16 after or before their normalization, a float32 core, the rotated queries and keys kept
in float32, float32 throughout): the baseline's 33.97 dB on a fresh 4 x 8192 draw; the others reach 38.7 dB or more. The
baseline reaches 34.0 to 40.7 dB on the scored draws.
