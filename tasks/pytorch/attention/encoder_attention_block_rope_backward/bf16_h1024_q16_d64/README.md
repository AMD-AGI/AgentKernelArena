# ModernBERT-large attention block, global layers, backward (bf16, hidden 1024, 16 heads of 64)

## Census origin

- Subset `model`; model `modernbert_large` (`answerdotai/ModernBERT-large` at revision
  `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`); phase train; direction backward.
- Block: `ModernBertAttention` in the 10 `full_attention` layers (`layers.{0, 3, ..., 27}.attn`;
  `src/transformers/models/modernbert/modeling_modernbert.py` lines 210-289 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, encoders at batch 32 x 512
  tokens) gives these blocks 18.1% of the model's training floor (16.3% for layers 3 to 27, 1.8% for layer 0), 53% of it
  in the backward.
- Configuration: `hidden_size` 1024, 16 heads of 64 channels, `global_rope_theta` 160000 over all 64 channels, no
  attention bias, attention dropout 0, context 8192.

## Interface

The forward, per sequence of `seq_len` tokens (training: no padding, dropout 0, every token attending to every token of
its own sequence, positions 0 .. seq_len - 1):

```text
q, k, v = split(hidden_states @ wqkv_weight^T)   three [seq_len, 16 heads, 64], no bias
q = q * cos + rotate_half(q) * sin, rotate_half(x) = [-x[32:], x[:32]];  k likewise
a[i, h] = sum over every j of softmax_j(q[i, h] . k[j, h] / 8) v[j, h]
out = a @ wo_weight^T                            [seq_len, 1024], no bias
```

Inputs: the forward's, `hidden_states` `[batch, seq_len, 1024]`; `cos`, `sin` `[seq_len, 64]` (the model's global rotary
tables at positions 0 .. seq_len - 1, shared by the batch); `wqkv_weight` `[3072, 1024]` (rows 0-1023 q, 1024-2047 k,
2048-3071 v); `wo_weight` `[1024, 1024]`; then `grad_out` `[batch, seq_len, 1024]`. Outputs: the gradients of
`sum(out * grad_out)` with respect to `hidden_states`, `wqkv_weight` and `wo_weight` (`grad_<name>`, the weights' summed
over the batch); `cos` and `sin` are buffers and get none. Every tensor is bfloat16; nothing is mutated. Nothing the
forward saved is given: an implementation recomputes what it needs.

## Reference

`reference.py` computes `ModernBertAttention.forward` (lines 250-289 of the file and commit above) in float64 per
sequence and takes its vector-Jacobian product with `torch.autograd.grad` (the attention per block of 1024 queries, the
softmax written out as `exp(x - max) / sum`, nothing rounded). Check: on seeds 11 and 12 of this generator's 1 x 128,
3 x 129, 2 x 300, 1 x 1000, 1 x 200 and 2 x 513, Transformers' `ModernBertAttention` (the model's configuration, layer
3) differentiated in float64 on the GPU (eager attention, float32 casts promoted) matched it to at most 3.6e-15 of each
gradient's largest element.

## Baseline

`baseline/kernel.py` ports `ModernBertAttention.forward` on its training path with Transformers' "eager" attention and
the functions it calls (`eager_attention_forward`, `rotate_half`, `apply_rotary_pos_emb`), and takes the backward with
`torch.autograd.grad`. No production kernel computes this block's backward with its projections and rotary embedding, so
the port is the baseline: **the score is the speedup over this PyTorch port.** The model's default "sdpa" path is not
ported: in the scoring image, `scaled_dot_product_attention` without a mask is run-to-run nondeterministic at head dim
64 from 4 x 8192 tokens. The port recomputes the projection, the rotary embedding and the attention, takes the output
projection's gradients as `F.linear`'s backward does, and rounds where the module rounds (bfloat16 projections, logits
and products, the rotary embedding and the softmax in float32 rounded to bfloat16); the attention runs on groups of
sequences whose logits hold at most 2^30 elements. Four runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 32 x 128 | 1 x 512 | 32 x 512 | 64 x 512 | 16 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.278 | 0.799 | 0.369 | 3.50 | 6.70 | 5.29 | 4.58 | 16.1 | 31.8 | 63.0 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens (the model's context), at most 32768 tokens per call (`inputs.py`
refuses larger calls). Ten performance cases run from 128 to 32768 tokens: 1 x 128, 32 x 128, 1 x 512, the inventory
point 32 x 512, 64 x 512 (the batch maximum), 16 x 1024, 4 x 2048, 1 x 8192, 8 x 4096 and 4 x 8192. Forty-five
correctness-only cases, up to 4 x 8191 (32764 tokens), cover token counts at every residue modulo 32, lengths at every
residue modulo 16, every residue modulo 4 of both in each power-of-two band from 128 up, sequences ending 1, 2, 3, 6 or
7 rows past a multiple of 512 to 4096 (from 21 x 513 and 1 x 1025 to 4 x 6145 and 3 x 7169), lengths that are odd
multiples of 64 to 2048 (from 1 x 192 to 3 x 6144 and 4 x 8128), sequences 63, 127 and 255 rows past their last full
64-, 128- and 256-row tile (1 x 8191, 2 x 8191, 4 x 8191) and logits of `[batch, 16, seq_len, seq_len]` on both sides of
2^31 elements (2 x 8191 below).

## Inputs

All drawn by `inputs.py`; weight scales follow per-tensor statistics of the trained checkpoint (ModernBERT-large at the
pinned revision, Apache-2.0: its `attn_norm`, `Wqkv` and `Wo` weights in 10 layers, read once and not part of the task);
activations are synthetic.

- `cos`, `sin`: `ModernBertRotaryEmbedding`'s `full_attention` tables (float32, rounded to bfloat16).
- `hidden_states`: the `attn_norm` LayerNorm (no bias, epsilon 1e-5, weight normal with mean 0.5 and standard deviation
  0.09) of a synthetic residual stream: normal, channels scaled by `exp(0.5 z)`, plus a component of norm 16 along a
  mean direction `u`; 1 token in 16 ("marker" tokens) also has a component of norm 16 on 4 channels. The first token
  (`[CLS]`) and the last (`[SEP]`) of every sequence lie almost entirely on 16 "massive" channels each; marker and
  massive channels are quiet in the other tokens.
- Weights: normal with the checkpoint's median standard deviations (0.071 for `Wqkv`, 0.068 for `Wo`); the value rows
  have no component along `u` and 0.01 times the usual at `[CLS]`'s massive channels.
- Heads, in a random order per draw: 4 positional (largest logit at distance +-64.5 and +-1000.5), 2 neighbour (+-1), 2
  self, 6 ordinary (temperatures 1 to 1.4), and two strong heads in which marker tokens' queries are one-hot on a sink:
  pairs 26-31 put a nominal logit of 240 to 300 on `[SEP]` (its value there 0.01 times the usual at its massive
  channels), pairs 29-31 logits past 88 on both sinks (the higher, `[CLS]` or `[SEP]` per draw, 125 to 145, the other 15
  to 20 lower). The other heads read `[CLS]` and `[SEP]` with logit offsets of up to 5.5.
- Logits (float64 from the inputs, every query row of every scored draw): the largest per draw is 254.6 to 325.8, always
  on `[SEP]`; 0.39% to 1.18% of the (head, query) rows have a maximum past 88.7; the row maxima span at least 254 in
  every draw; every draw has rows whose second key is above 88 and 8.3 to 28.2 below their top.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling, below float16's normal range) or, on a fair coin drawn after every other input, 2^-8 (a token-sum loss's):
  the latter on 60 of the 110 scored draws, both among the cases above 20000 tokens.

## Comparison

Each output uses `baseline_relative` with its own `k` and `max_violation_fraction` instead of the default `k` 2 with
none: `grad_hidden_states` `k` 8 with 4.6e-5 (6 elements of a 128-token case, 1543 of a 32768-token case's),
`grad_wqkv_weight` `k` 8 with 2e-4 (629 elements, fewer than one of its rows or columns) and `grad_wo_weight` `k` 4 with
1e-5 (10 elements). Implementations that round at other points than the baseline err as much at other elements, and in
the weight gradients such errors line up along rows. In `grad_hidden_states` the strong heads' query rows read the
marker tokens' 4 channels with large weights, so those channels of every token's gradient carry errors that two correct
implementations take as independent samples: its fraction is twice the most elements a correct implementation put over
`k` 8 on a draw of the shortest cases (3, on a 146-token draw). The rule: the smallest `k` (at most 8) and fraction that
keep every correct implementation tried within half the admitted elements and its mean error within the bias test, over
the scored draws and 1290 fresh ones (flash-style cores with the probabilities and the softmax gradient rounded to
bfloat16 and `D = rowsum(dO * O)` from the bfloat16 or the float32 output or as `rowsum(P * dP)`; the same with those
products in float32; the query, key and value gradients kept in float32 into the projection gradients; the rotated
queries and keys in float32; float32 throughout). Implementations that keep the module's bfloat16 logits but form the
rotated queries and keys another way (the float32 projection rotated before one rounding, or kept in float32) are
outside that set: they fail `grad_wo_weight` on all 760 draws tried (up to 2587 elements over its bound, 10 admitted),
and a bound that admits them (`k` 8 with 3e-5) passes a 3% scale error of `grad_wo_weight` on 56 of the 110 scored
draws. Measured: at most 3 of 6, 262 of 629 and 2 of 10 admitted elements; the largest single error 1.9, 11.0 and 1.4
times its bound (the evaluator admits 16); mean errors within 0.60, 0.67 and 0.78 of the bias test's threshold. The
baseline's SQNR against the reference rounded to bfloat16 on the scored draws is 32.3 to 37.6 (`grad_hidden_states`),
35.1 to 38.3 (`grad_wqkv_weight`) and 31.9 to 36.9 dB (`grad_wo_weight`).
