# Sliding-window attention block of GPT-OSS-120B, forward (bf16, hidden 2880, 64 query heads, 8 key/value heads of 64, window 128)

The forward of GPT-OSS-120B's attention block in its sliding-attention layers, `GptOssAttention` in Hugging Face
Transformers, as a training step runs it: no cache, no padding, dropout 0, every sequence attending causally to itself
within a window of 128 keys. Per sequence of `seq_len` tokens:

```text
q = hidden_states @ q_proj_weight^T + q_proj_bias          [seq_len, 64 heads, 64]
k = hidden_states @ k_proj_weight^T + k_proj_bias          [seq_len, 8 heads, 64]
v = hidden_states @ v_proj_weight^T + v_proj_bias          [seq_len, 8 heads, 64]
q = [q[:32] * cos - q[32:] * sin, q[32:] * cos + q[:32] * sin]   per head; k likewise
for the query at position p in head h (key/value head g = h // 8), over the keys j with p - 128 < j <= p:
  l_j = q[p, h] . k[j, g] / 8
  a[p, h] = sum_j exp(l_j) v[j, g] / (exp(sinks[h]) + sum_j exp(l_j))
out = a @ o_proj_weight^T + o_proj_bias                    [seq_len, 2880]
```

The sink is one more term of each softmax row, with a logit per query head and no value: it takes part of the
attention mass and gives nothing back. Every tensor is bfloat16. How a kernel computes it is free: a fused q/k/v
projection, the rotary embedding in a projection's epilogue, flash attention over the window with the sink folded into
the normalizer, any tiling, any accumulation order.

## Census origin

- Model: `gpt_oss_120b` (`openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`,
  `config.json`): `hidden_size` 2880, `num_attention_heads` 64, `num_key_value_heads` 8, `head_dim` 64,
  `attention_bias` true, `attention_dropout` 0, `sliding_window` 128, `rope_theta` 150000 with YaRN `rope_scaling`
  (factor 32, `beta_fast` 32, `beta_slow` 1, `original_max_position_embeddings` 4096, `truncate` false), 36 decoder
  layers whose `layer_types` alternate `sliding_attention` and `full_attention`. The checkpoint's MXFP4 quantization
  leaves the attention blocks out (`modules_to_not_convert`); their parameters are bfloat16.
- Block: `model.layers.{0, 2, ..., 34}.self_attn`, class `GptOssAttention`,
  `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 258-328 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, in a `sliding_attention` layer (`self.sliding_window` = 128). It calls
  `apply_rotary_pos_emb` (lines 218-224, with `_apply_rotary_emb`, lines 207-215) and, with the model's default
  attention implementation, `eager_attention_forward` (lines 227-255): `GptOssPreTrainedModel` sets
  `_supports_sdpa = False`, so Transformers falls back from "sdpa" to "eager"; the flash-attention kernels it lists
  are Hub kernels, which the Census does not use. The sliding-window mask comes from `GptOssModel`
  (`create_sliding_window_causal_mask`, `src/transformers/masking_utils.py`).
- The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the 18 sliding-attention blocks 33.5% of the
  model's training floor, 58% of it in the backward. This task is the forward; the backward is a separate operator.
- The other 18 attention blocks (`model.layers.1.self_attn`, `full_attention`, also 33.5% and 58% backward in the
  inventory) are the same module with `sliding_window` None: every causal key, the same sinks. They compute another
  function and are not this task; with this operator they would be a second scenario without the `sliding_window`
  axis (the roofline model below handles both).
- The block has no discrete selection, so it is not split.
- Operator: no existing AKA operator computes this function. `gqa_attention_block_qk_norm` (Qwen3) has per-head q/k
  norms and neither biases, sinks nor a window, so this task introduces `gqa_attention_block_sinks`: q/k/v and output
  projections with biases, rotary embedding, grouped-query attention with a per-head sink logit, and, when the
  scenario has the `sliding_window` axis, a causal window of that many keys.

## Interface

The inputs, in call order, are the block's input and position embeddings as `GptOssModel` passes them and the
module's parameters under their Transformers names with `_` for `.`:

- `hidden_states` `[batch, seq_len, 2880]`;
- `cos` and `sin` `[seq_len, 32]`: the model's rotary tables at positions 0 .. seq_len - 1, which it computes once
  (`GptOssRotaryEmbedding` with the YaRN inverse frequencies of `_compute_yarn_parameters` in float32, `freqs =
  position * inv_freq`, cos and sin multiplied by the attention scaling `0.1 ln 32 + 1` = 1.3466 and rounded to
  bfloat16) and passes to every layer as `position_embeddings` (`[1, seq_len, 32]`, shared by the batch). Channel `c`
  of a head rotates with channel `c + 32`. The rotary embedding module is not part of the block. Because the tables
  carry the attention scaling, every logit is 1.3466^2 = 1.813 times what unscaled tables would give;
- `q_proj_weight` `[4096, 2880]` and `q_proj_bias` `[4096]`, `k_proj_weight` and `v_proj_weight` `[512, 2880]` with
  `k_proj_bias` and `v_proj_bias` `[512]`, `o_proj_weight` `[2880, 4096]` and `o_proj_bias` `[2880]`;
- `sinks` `[64]`, one logit per query head.

The output is `out` `[batch, seq_len, 2880]`. The block also returns the attention weights, which `GptOssDecoderLayer`
discards; they are not an output. Model constants (the head layout, the scale 1/8 and the window of 128 keys, the
query's own position included) are constant axes or fixed by the operator.

## Reference

`reference.py` computes each sequence in float64: the three projections with their biases, the rotary embedding with
the given tables, for each block of 512 queries the logits against the keys that block's window reaches (masked to
`p - 128 < j <= p`), the sink logit appended to every row, the softmax, the weighted values with the sink's column
dropped, and the output projection with its bias. Nothing is rounded. The softmax is written out as
`exp(x - max) / sum`: `torch.softmax` on the MI355X returns float64 rows of more than 1024 elements with errors of
about 2e-8.

Reference check (the check scripts are not part of the task), on this task's own generated inputs, both draws, on the
GPU: at 1, 2 x 3, 3 x 129, 5 x 1000 and 4093 tokens, Transformers' `GptOssAttention` built from the model's
configuration (layer 0, `sliding_attention`, eager attention) with the task's parameters and run in float64, with the
mask `create_sliding_window_causal_mask` builds and the softmax of `eager_attention_forward` written out as above,
matched `reference.py` to at most 5.3e-15 of the largest output. The module has no float32 casts on this path. On the
same draws `GptOssRotaryEmbedding` reproduced the task's `cos` and `sin` bitwise, and the mask equals the baseline's.

## Baseline

`baseline/kernel.py` ports `GptOssAttention.forward` on its training path with the eager attention implementation and
the helpers it calls (`repeat_kv`, `_apply_rotary_emb`, `apply_rotary_pos_emb`, `eager_attention_forward`), and builds
the sliding-window mask in `run()` as `create_sliding_window_causal_mask` builds it for the eager implementation
without padding: 0 where a key is visible and the bfloat16 minimum elsewhere. The projections run in bfloat16 with
their biases; the rotary embedding runs in bfloat16; the logits are a bfloat16 batched matrix product of every query
with every key of its sequence (the masked ones included), scaled by 1/8, plus the mask, with the sink appended; the
row maximum is subtracted in bfloat16 and the softmax rounds to bfloat16; the probabilities without the sink's column
multiply the values in bfloat16; the output projection runs in bfloat16. To bound memory the attention runs on groups
of sequences, or on blocks of queries of one sequence, whose logits hold at most 2^30 elements (each row still spans
every key of its sequence and the sink, so the arithmetic is upstream's). A group holds several sequences only when
`seq_len` is a multiple of 64, which every timed case with more than one sequence is; otherwise each sequence is its own
chunk. In the scoring image (torch 2.11.0+rocm10.0.0), `torch.matmul` of bfloat16 batches shaped like the logits
(`query @ key^T`) has returned wrong values intermittently for 128 or more batch entries (two or more sequences' 64
heads) at lengths just above a multiple of 64, such as 129, 131, 143, 257 and 259, in other Census attention tasks. The
guard was added on 2026-12-09 (the fix-up that set `k = 8`). On every scored draw but the two of 5 x 1000 the port's
output is bitwise that of the earlier port, which grouped such sequences (one run of each draw); at 5 x 1000, which the
earlier port ran as one batched product of five sequences, 54 and 137 of the 14.4 million outputs differ, by at most
0.31% of the largest output (about one bfloat16 rounding), because the products then run at another batch size and
select other kernels. It is eager PyTorch and graph-capturable, bitwise equal over four runs of every scored draw (two
in each of two processes), and bitwise equal to the bfloat16 Transformers module (eager attention, the whole batch in
one pass, one run of each draw) on both draws of 1, 2 x 3, 3 x 129 and 4093 tokens of the reference check above; at
5 x 1000 the module, which also runs the five sequences as one batched product, is bitwise the earlier port and differs
from this one as above.

**The score is the speedup over this PyTorch port.** No production kernel is vendored. The port does upstream's
quadratic work: it computes every query-key logit of a sequence and masks all but the window's 128, so its time grows
with `seq_len^2` while the block's necessary work grows with `seq_len`. The `baseline_relative` bound is relative to
this port's error: SQNR 35.9 to 49.8 dB against the reference in the evaluator's baseline sanity check (35.9 to
37.9 dB for sequences of 4093 tokens and more), over every scored draw.

Measured baseline (the evaluator's amortized cold-cache CUDA-graph time, MI355X, from its baseline performance action in
a rendered workspace on 2026-12-09; re-measured with the guard the same day, every time below within 2%): 0.20 ms at
1 x 128, 0.38 ms at 1 x 512, 3.1 ms at 1 x 2048, 11.2 ms at the inventory point 1 x 4093, 40.4 ms at 1 x 8192; 3.3 ms at
16 x 512 and 11.9 ms at 4 x 2048 (8192 tokens each); 1.28 ms at 48 x 128, 32.3 ms at 48 x 1024, 85.5 ms at 8 x 4096, 142
ms at 48 x 2048 and 640 ms at 16 x 8192. This is not Transformers' speed: the port runs the attention in chunks to bound
memory, which the module itself does not (it materializes `[batch, 64, seq_len, seq_len + 1]` logits). The roofline
floor (`src/roofline`, operator model `gqa_attention_block_sinks`: the q/k/v and output projections and QK^T and PV over
the window's causal pairs of every query head, at the bf16 matrix peak; at 1 x 128, the bytes of the inputs, mostly
weights, at the HBM bandwidth) is 6.7 us at 1 x 128, 90 us at 4093, 180 us at 8192 tokens and 2.9 ms at 16 x 8192: 10.3%
of the baseline time at 48 x 128, 3.3% at 1 x 128, 0.80% at 4093 and 0.45% at 8192-token sequences.

## Workloads

The axes are a training micro-batch: `batch` 1-48 sequences of `seq_len` 1-8192 tokens. Sequence 8192 is the Census's
deliberate cap, below the model's 131072 positions. Twelve performance cases run from 128 to 131072 tokens (1024x):
1 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 1 x 8192, 8192 tokens split two more ways (4 x 2048,
16 x 512), 48 x 128, 8 x 4096, 48 x 1024, 48 x 2048 and 16 x 8192. Every one takes the baseline far above 10 us.

Caps:

- `batch` stops at 48, not at the Census's 64, because of evaluator memory. The correctness check holds about 16
  output-sized float64 tensors (the comparison) beside both draws' inputs, references and baseline outputs: on the
  candidate path (the baseline loaded as the candidate, the bias check's fallback forced; re-measured on 2026-12-09
  under the current evaluator) that peaks at 195.2 GB allocated for 48 x 8192 (393216 tokens), and would reach about
  260 GB at 64 x 8192 (scaled by tokens), beyond the 200 GB the MI355X's 288 GiB (309 GB) leave room for. The axis
  maxima together, 48 x 8192, are a case, so every buffer of the declared domain reaches its largest size in some case.
- Timing stops at 16 x 8192 because the port's quadratic attention takes 0.64 s per call there and about 1.9 s at
  48 x 8192: one timing of that case (10 warmups, 100 samples) would last about 4 minutes. Larger shapes are
  correctness-only.

Correctness-only cases:

- one token (both axes at their minimum; the query attends to itself and its sink, and the tables of position 0 are
  cos 1.3466 and sin 0); 48 x 1 and 4 x 2, batches of one- and two-token sequences; 2 x 3; 48 x 33 (the batch maximum
  with a short sequence); 3 x 200 and 4 x 300;
- the window's edges: 2 x 127 (one key short of a full window), 2 x 128 (exactly one window: no key is masked by the
  window), 3 x 129 and 2 x 130 (the first one and two masked keys), 2 x 255 and 3 x 257 (tails of a two-window tile);
- 5 x 1000 (neither a power of two nor a multiple of 16), 3 x 4093, 1 x 4095 and 1 x 8191 (tails of any power-of-two
  tile);
- buffers that pass 2^31 elements: window logits `[tokens, 64 heads, 128 keys]` reach 2^31 elements at 262144 tokens
  (with the sink column, 129 per row, at 260112), so 32 x 8128 (260096 tokens) stays below both and 33 x 7944 (262152,
  with a tail) passes both; full logits `[64 heads, seq_len, seq_len]` of one sequence pass 2^31 elements from 5793
  tokens on, which every 8192-token case does and the 4093-token cases do not; 48 x 8192 passes them all. A fused
  q/k/v projection `[tokens, 5120]` would pass 2^31 elements only above 419430 tokens and a query buffer
  `[tokens, 4096]` only above 524288, both beyond the domain.

Every case's float64 reference finishes in under 5 s. The cases above 260000 tokens follow small ones in
`workloads.json`: the evaluator builds a case's inputs and references before it releases the previous case's.

## Inputs

All drawn by `inputs.py`. The scales follow the trained checkpoint (`openai/gpt-oss-120b` at the pinned revision,
Apache-2.0): summary statistics of the attention parameters of 14 of its 36 layers (0, 1, 4, 5, 10, 11, 16, 17, 22, 23,
28, 29, 34 and 35; the biases, sinks and `k_proj` and `v_proj` whole, the first 512 rows of `q_proj` and 256 of
`o_proj`), read once by HTTP range requests from the safetensors files and not part of the task. The numbers below
are the seven sliding-attention layers among them.

- `cos` and `sin` are `GptOssRotaryEmbedding`'s tables at positions 0 .. seq_len - 1, computed on the GPU in float32,
  multiplied by the attention scaling and rounded to bfloat16, as the model computes them.
- `hidden_states` is the input RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 4 random outlier
  channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random
  direction `u` shared by every token (the residual stream's mean direction). Marker tokens, at position 0 of every
  sequence and then every 128 to 255 positions (so no window holds two), lie almost entirely on 3 random "massive"
  channels, as tokens with massive activations do.
- The projection weights are normal with the checkpoint's median standard deviations: 0.016 for `q_proj` (trained
  0.0115 to 0.030), 0.0065 for `k_proj` before the temperatures below (0.0029 to 0.060), 0.07 for `v_proj` (0.037 to
  0.103) and 0.3 for `o_proj` (0.0085 to 0.96). The biases are normal with standard deviation 0.3 for `q_proj`
  (trained 0.27 to 0.40), 0.28 for `v_proj` (0.17 to 0.35) and 0.6 for `o_proj` (0.06 to 2.3). The checkpoint's
  `k_proj` biases are all zero; the task draws them with standard deviation 0.1, so that the bias is checked (it moves
  the logits through the rotary embedding). The sinks are normal with mean 1.4 and standard deviation 0.7 (trained,
  pooled: median 1.37, 10th and 90th percentiles 0.59 and 2.16, range -1.95 to 3.47). The columns of the massive
  channels are 0.01 times the usual in the q, k and v projections, and `v_proj_weight` has no component along `u`.
  Every column of `o_proj_weight` is centred over the 2880 output channels before its bfloat16 rounding (the
  2026-12-09 fix-up; no random numbers drawn, every other input unchanged), so that an error in the attention output
  adds nothing to a token's mean over the output channels: before it, correct implementations that round the rotated
  queries and keys differently from the module carried a mean error of their own, which the bias check rejected on
  fresh draws (see Comparison override).
- Random weights give nearly uniform attention, so the generator gives some rotary pairs (channel `c` with `c + 32`) a
  role, through the shared direction `u`, the marker channels and the q bias, as trained models do with a few large
  key rows (the checkpoint's key rows have a median norm of 0.12 to 2.95 per layer and a 99th percentile up to 7.2):
  - temperatures: each key/value head's other key rows are scaled by a factor log-uniform on [1, 6];
  - offsets: the four lowest-frequency pairs (28-31, which rotate by under 0.01 rad over 8192 positions) of every key
    read `u`, and each query head's bias there sets a logit offset, uniform on [-9, 2], of all its keys against its
    sink, so the heads range from ignoring the sink to giving it most of their mass;
  - edge heads: in 3 random key/value heads, pair 9 (period 198 positions) of the keys and of their 8 query heads read
    `u` at angles that add a term `A cos((128 - d) theta)` of the distance `d` (A from 4 to 8): largest at the window's
    far end and just past it;
  - marker heads: in another key/value head, pair 27 of the key reads the massive channels, and the biases of 3 of
    its query heads read it with a strength that puts a marker key's logit at 100 to 120 before the queries' other
    entries in that pair add their noise.
- What this gives, at 4093 tokens and 4 x 2048 (both draws; logits in float64 from the inputs, over every query row):
  logits past 88.7, where `exp` overflows float32, in 2.81% to 3.23% of all (head, query) rows (55.5% to 71.8% of
  the rows of the 3 marker heads), with the next logit of the row at least 80 below, so the row is a clear one-hot;
  per-draw maximum logits 157.48 to 163.43. As shares of the keys' attention mass (the sink's left out), averaged over
  the queries at positions 128 and later (whose window is full and which a key at distance 128 would reach), each of
  the 24 edge heads puts 56.4% to 99.1% of it on the window's last 32 keys (distances 96 to 127), 2.7% to 8.1% on the
  window's farthest key alone (5.2% to 5.6% on average over the 24 heads per draw), and a key at distance 128 would
  take 2.4% to 7.5% of it (4.9% to 5.4% on average) if it were admitted. The other 37 heads (neither marker nor edge
  heads) have logits with a standard deviation of 0.96 to 4.43 (divisor n, over every query and the keys of its
  window) and mean row entropies (the softmax with the sink, averaged over the queries) of 0.36 to 4.56 nats. The
  sink takes from 0.019% to 90.4% of a head's mass (the mean over the queries of its softmax weight; the median over
  the 64 heads 6.0% to 8.9% per draw), and more than 25% in 13 to 19 of the 64 heads.

## Comparison override

`out` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 1.16e-4` (the default is `k = 2` with no
violations). The baseline's error comes from Transformers' eager attention: bfloat16 projections and rotary embedding,
bfloat16 logits, the row maximum subtracted in bfloat16 and bfloat16 probabilities. A correct implementation that rounds
elsewhere has an error of the same size at other elements, so under `k = 2` it fails: every flash-style implementation
(float32 logits and softmax) on 60 to 62 of 64 draws, with up to 0.61% of the elements over the bound.

Measured on MI355X with the evaluator's comparison rule on the task's inputs (one pass recording every element's needed
`k`, `(|err| - 2^-8 |y|) / max(|baseline err|, row RMS of the baseline's error)`, so that every `k` is read off at once;
checked against `compare_tensor` on both draws of 1 x 128, 3 x 129, 48 x 33, 4 x 2048 and 16 x 8192 for three of the
implementations: equal verdicts, fractions, peaks and bias z-scores), as the largest violation fraction and peak
multiple of the bound (over every element) for the correct implementations and the QA probe, over both draws of all 32
cases (64 draws); for the wrong implementations, the smallest violation fraction and peak over the draws they fail, on
all 64 draws (a variant that is identical to a correct one on a case, such as a window error on sequences the window
spans whole, passes there, and the row says where). The SQNR column is against the float64 reference, over the draws the
row counts (the failing ones for a wrong implementation). Every row is one change to the flash-style row unless it says
otherwise:

| Implementation | SQNR (dB) | default `k = 2` | `k = 8`, `max_violation_fraction = 1.16e-4` |
| --- | ---: | --- | --- |
| Transformers `GptOssAttention` in bf16, eager attention (its default), the whole batch in one pass, on the 56 draws it fits; the port stands in on the 8 of 16 x 8192, 32 x 8128, 33 x 7944 and 48 x 8192 | 35.9-50.5 | passes: 0, 0.87 | passes: 0, 0.34 |
| everything in float32 from the bf16 inputs (projections, rotary embedding, attention and output projection), rounded once | 55.5-55.7 | passes: 0, 0.34 | passes: 0, 0.12 |
| flash-style: bf16 projections, rotary embedding in float32 rounded once to bf16, float32 logits and softmax with the sink, probabilities normalized in float32 and rounded to bf16 for PV (float32 accumulation), bf16 attention output, bf16 output projection | 38.2-50.8 | fails 62/64: up to 6.1e-3, 6.41 | passes: up to 4.3e-8, 1.76 |
| one fused q/k/v projection | 38.2-50.8 | fails 62/64 | passes: up to 4.3e-8, 1.76 |
| the probabilities kept in float32 for PV | 38.3-51.5 | fails 62/64 | passes: up to 4.3e-8, 1.81 |
| the probabilities kept in float32 and the attention output kept in float32 into a float32 output projection | 38.4-52.4 | fails 60/64 | passes: up to 4.3e-8, 1.81 |
| the rotary embedding in bf16 as upstream | 36.7-50.8 | fails 62/64 | passes: 0, 0.75 |
| `exp(S - max)` rounded to bf16 for PV, the float32 row sum (the sink's term included) divided out of the float32 PV product | 38.3-51.0 | fails 62/64 | passes: up to 4.3e-8, 1.81 |
| the q, k and v projections in float32, rounded once to bf16, and a float32 output projection | 38.2-50.8 | fails 62/64 | passes: up to 4.3e-8, 1.76 |
| the previous row with `exp(S - max)` rounded to bf16 for PV and the row sum divided out at the end | 38.3-51.0 | fails 62/64 | passes: up to 4.3e-8, 1.81 |
| q, k and v from float32 projections kept in float32 (the rotary embedding in float32), probabilities rounded to bf16, float32 values and PV, the attention output in float32 into a float32 output projection | 52.1-53.9 | passes: 0, 1.00 | passes: 0, 0.38 |
| eager-like: bf16 projections and rotary embedding, logits rounded to bf16 (float32 products rounded once, then the exact scale 1/8), float32 softmax with the sink, probabilities rounded to bf16 for PV, bf16 attention output and output projection | 35.9-50.7 | fails 61/64 | passes: 0, 0.60 |
| reduced precision: Transformers' `flex_attention` implementation (as a PyTorch form: the attention without the sink, its probabilities normalized in float32 and rounded to bf16 for PV, its output rounded to bf16, then each row times `exp(lse - logsumexp(lse, sink))` with the float32 log-sum-exp rounded to bf16 and the factor and product computed in bf16) | 37.4-47.7 | fails 64/64 | passes: up to 1.2e-4, 1.81 (see below) |
| wrong: no sink, or the sink only in the row maximum | -6.8 to 17.3 | fails | fails every draw: at least 0.19, peak at least 81 |
| wrong: the sink logit scaled by 1/8 like a q.k product | 2.9-23.3 | fails | fails every draw: at least 0.091, peak at least 34 |
| wrong: a window of 127 or 129 keys, or no window | -0.9 to 32.8 | fails | fails every draw of every case of more tokens per sequence than the window spans whole (127 keys from 128 tokens, 129 keys and no window from 129): at least 2.7e-3, peak at least 6.0 |
| wrong: a window of 64 keys, the window one position back (keys p - 128 .. p - 1), or without the diagonal | -1.0 to 25.2 | fails | fails every draw (64 keys: of the cases of more than 64 tokens per sequence): at least 0.046, peak at least 55 |
| wrong: one future key admitted | -2.7 to 26.2 | fails | fails every draw with sequences of two tokens or more: at least 0.028, peak at least 520 |
| wrong: rotary pairs (2i, 2i + 1) instead of (i, i + 32), or the sine's sign flipped | -3.0 to 40.5 | fails | fails every draw with sequences of two tokens or more: at least 1.3e-4, peak at least 1.0 (see below) |
| wrong: the rotary embedding on q only, none, or tables without the YaRN attention scaling | -0.5 to 25.8 | fails | fails every draw: at least 0.51, peak at least 5.0 |
| wrong: scale 1/64 instead of 1/8 | 0.6-10.9 | fails | fails every draw: at least 0.87, peak at least 19 |
| wrong: the q, v or o bias left out | -4.5 to 33.6 | fails | fails every draw: at least 1.0e-3, peak at least 17 |
| wrong: the k bias left out (the checkpoint's is zero) | 21.5-35.7 | fails | fails every draw: at least 0.029, peak at least 1.8 |
| wrong: query head h reads key/value head h % 8 | -10.8 to -0.5 | fails | fails every draw: at least 0.91, peak at least 87 |
| wrong: the sequences of the batch attended as one sequence | -3.8 to 22.3 | fails | fails every draw with batch > 1: at least 0.011, peak at least 170 |
| wrong: softmax without subtracting the row maximum (float32 exp) | | fails | fails every draw: non-finite values |
| wrong: elements past 2^31 of a `[batch, heads, seq_len, 128]` window-logit buffer read as 0 | 5.0-39.2 | fails | fails both draws of 33 x 7944 and of 48 x 8192, the cases whose buffer has such elements: at least 2.4e-4, peak at least 16.8 |
| wrong: the softmax denominator accumulated in bf16, 64 keys at a time | 38.0-49.9 | fails 64/64 | passes: up to 4.3e-8, 1.76 (Known limits) |
| QA controls: the baseline's output times 1 + 16 bf16 roundings, or rounded to fp8 e4m3 | 23.8-31.6 | fails | fails every draw: at least 0.065 and 3.6e-3 |

The QA float32 calibration probe (the reference evaluated in float32, rounded once to bf16) passes every draw with no
element over the bound (SQNR 55.5-55.7 dB, peak 0.12).

The bound follows the rule for outputs that grow with the token axis: `compare` admits floor(fraction x numel) elements,
so the fraction admits whole token rows on the largest cases, and should admit at most about one row of 48 x 8192
(2.5e-6 of its elements) with twice what correct implementations need. No `k` up to 8 allows it, because single elements
of the shortest sequences set the need. On the scored draws the correct implementations put at most 4.3e-8 of the
elements over the `k = 8` bound (one element of 4 x 2048; 43 elements of 48 x 8192, 3.8e-8). On 7540 named fresh draws
of 17 short shapes (seeds below), the flash-style rows that round the rotated queries and keys once from float32 put 2
to 6 elements of one token row (position 2) of 1 x 128 seed 7170463 over it, and one element of 1 x 128 seeds 7170103
and 7171972, of 3 x 129 seed 7180111 and of 3 x 257 seed 7220020; the two rows that divide `exp(S - max)` out at the end
put one element of 2 x 3 seed 7130340 over it (5.8e-5 of its 17280, peak 1.04), the largest need at `k = 8` (at `k = 6`
and `k = 7` the 1 x 128 row needs more: 72 and 23 of its 368640 elements). So `k = 8` takes twice that need, two
elements of a 2 x 3 draw: 1.16e-4, which admits 0 elements at 1 x 1, 2 at 2 x 3 and 4 x 2, 16 at 48 x 1, 42 at 1 x 128
and whole token rows on the largest cases (Known limits). Every correct implementation uses at most half the admitted
fraction on every scored and fresh draw (one of the two elements admitted on 2 x 3 seed 7130340; at most 6 of 42
elsewhere), no admitted element exceeds 1.81 times the bound (1.28 on the fresh draws), the largest error of the cases
that admit none (1 x 1) stays below 0.53 of the bound, and the bias check's z-score stays within 0.43 of its threshold
on the scored draws and 0.83 on the fresh ones, so its fallback allowance is never needed.

The fresh draws, of the twelve rows from the module to the eager-like row (the QA probe and the reduced-precision row
were not run on them), are seeds 7100000-7100999 of 1 x 1, 7110000-7110349 of 48 x 1, 7120000-7121399 of 4 x 2,
7130000-7131399 of 2 x 3, 7140000-7140029 of 48 x 33, 7150000-7150299 of 2 x 127, 7160000-7160099 of 2 x 128,
7170000-7171999 and 1000-1099 of 1 x 128, 7180000-7180399 and 1000-1099 of 3 x 129, 7190000-7190099 of 2 x 130,
7200000-7200049 of 3 x 200, 7210000-7210049 of 2 x 255, 7220000-7220049 of 3 x 257, 7230000-7230039 of 4 x 300,
7240000-7240039 of 1 x 512, 7250000-7250019 of 48 x 128 and 7260000-7260009 of 16 x 512 (the seed passed to the
evaluator's generator for that shape; seeds 1000-1099 are a QA review's and repeat across its two shapes).

The bound was `k = 5` until the 2026-12-09 fix-up that centred `o_proj_weight`'s columns, with `o_proj_weight` drawn
without centring its columns. A QA review then found a flash-style implementation with float32 projections and output
projection failing the bias check on 2 of 200 fresh draws (3 x 129 seed 1000 and 1 x 128 seed 1020). Rebuilt there from
that description, no correct implementation failed on those two seeds (z-scores at most 0.32 of the threshold), but on
seeds 1000-1099 of 3 x 129 and 1 x 128 the flash-style rows tripped the threshold (up to 2.35 times it) on draws where
the module did not, failed the check on 1 of the 200 (3 x 129 seed 1044, the flash-style row and its fused form) and
needed more than half the fallback allowance on 4 or 5 of them at `k = 5` and on at least one under every `k` up to 16
(0.96 of it at `k = 8`, 0.86 at `k = 16`), while the rows that round the rotary embedding as the module does stayed
within 0.21 of it. The mean error reached the output through the output projection's column means. With the columns
centred (Inputs), the same 200 draws, redrawn, give every correct implementation at most 0.63 of the threshold. That
fix-up set `k = 6` with `max_violation_fraction` 1e-4 from 1540 fresh draws (the first seeds of the ranges above). The
2026-12-09 fix-up that added the grouping guard (Baseline) re-ran them with rebuilt implementations, which reproduce its
figures (41 and 12 elements of 1 x 128 seed 7170103 over `k = 5` and `k = 6`), added 6000, and found two on which
correct implementations fail that bound: 1 x 128 seed 7170463 (the flash-style rows put 45 to 72 elements over it, where
36 are admitted) and 2 x 3 seed 7130340 (2 or 3 elements, where 1 is admitted); it set the bound above.

Every wrong implementation but the bf16 denominator fails each case it is wrong on, on violation fractions at least 9
times the admitted one, on non-finite values or on elements more than 16 times the bound, with three narrow exceptions,
rejected all the same: on one draw of 4 x 2 (two-token sequences, whose second position is the only one rotated) the
interleaved rotary pairs put 6 elements over the bound and the flipped sine 3, where 2 are admitted (peaks 1.08 and
1.16), and the elements past 2^31 fail at 2.1 times the admitted fraction (peak 16.8). Single-token sequences hide the
rotary and window defects (1 x 1, 48 x 1); every other case checks the rotary embedding, and the cases with sequences
longer than the window the window (see Known limits).

Transformers also runs this block with its `flex_attention` implementation (`GptOssPreTrainedModel` supports it), which
computes the attention without the sink and then renormalizes each row by `exp(lse - logsumexp(lse, sink))` with the
log-sum-exp rounded to bfloat16. Measured in the table row's PyTorch form on all 64 draws (the real module's compiled
flex attention, which an earlier calibration ran on 16 draws of earlier inputs, was not re-run on these), it passes
every draw under this bound, with up to 1.2e-4 of the elements over it (2 of 17280 on one draw of 2 x 3, all that are
admitted there) and its bias z-score at most 0.08 of the threshold; under the earlier `k = 6` with 1e-4 it fails 4 of
the 64 draws (one each of 2 x 3, 3 x 200, 48 x 1 and 48 x 33). It computes at reduced precision; the bound, set by
single elements of the shortest cases, admits it on these draws (Known limits).

## Known limits

- Errors as large as the eager module's bfloat16 logits pass. One measured above: accumulating the softmax denominator
  in bfloat16 (in the flash-style implementation, partial sums over consecutive 64-column blocks of each row of a
  256-query tile, its keys and then the sink, each rounded to bfloat16 and added in bfloat16, with the probabilities
  normalized in float32 before their bfloat16 rounding) passes every scored draw; against the float64 reference it is
  more accurate than the eager module on 58 of the 64 draws and up to 2.5 dB less accurate on the other six, those of
  one to three tokens per sequence (one draw of 1 x 1, one of 2 x 3 and both of 4 x 2 and of 48 x 1). No bound of this
  form rejects it without rejecting implementations as accurate as the eager module. The reduced-precision form of
  Transformers' `flex_attention` implementation passes every scored draw too (Comparison override).
- Every column of `o_proj_weight` is centred over the output channels (Inputs), so an error made before the output
  projection adds nothing to a token's mean over the output channels, and the bias check does not see it: only the
  elementwise bound and its violation fraction judge errors in the projections, the rotary embedding, the attention and
  its output. The bias check sees errors of the output projection, its bias and the output's rounding.
- A uniform scale error of about one bfloat16 rounding of the output stays within the elementwise bound, as with any
  `baseline_relative` bound, and with the centred output projection only the output bias's mean is left for the bias
  check: the baseline's output times 1 + e (a float32 product rounded to bfloat16) passes every scored draw for |e| up
  to 0.6% (2^-9, 0.25%, 2^-8, 0.5% and 0.6% measured, both signs), and fails 1 of the 64 draws at +2^-7 and at -2^-7:
  the same draw of 16 x 8192, through the bias check (at 1.02 and 1.06 times its fallback allowance).
- On large cases `max_violation_fraction` 1.16e-4 admits whole token rows over the bound (floor(1.16e-4 x numel)
  elements: about 3.8 rows at 8 x 4096, 11 at 48 x 2048, 15 at 16 x 8192, 30 at 32 x 8128 and 33 x 7944 and 45 at
  48 x 8192), as long as no element exceeds 16 times the bound. The fraction is twice one element of a 2 x 3 draw
  (Comparison override): single elements of the shortest sequences set what correct implementations need at every `k`
  up to 8, so no `k` keeps the admitted rows of the largest case under one. Measured at 48 x 8192, both draws, on the
  reference rounded to bfloat16: its last 72 token rows scaled by 0.8 (a float32 product rounded to bfloat16) pass on
  both draws and the last 80 on one (80 fail on the other, 96 on both; about 1500 to 1900 elements of each scaled row
  exceed the bound, at peaks of 7.2 to 13.7 times it where they pass), so a defect confined to a few dozen token rows of
  only the largest cases, with errors under 16 times the bound, would pass. A constant added to one output channel of
  every token is caught by the bias check: 0.005 of the draw's output RMS fails both draws, 0.002 one of them. The
  row-confined defect measured (window logits past 2^31, at 33 x 7944 the last 512 queries of the last sequence's last
  head) fails at 2.1 times the admitted fraction and peaks of 16.8 times the bound or more.
- The marker heads' rows past 88.7 are one-hot (over every row of every scored draw, the next logit of such a row is at
  least 73.2 lower, in float64 from the inputs), as the margin rule asks, so a kernel that clamps logits far above the
  window's others passes them; a softmax without the maximum subtracted does not.
- Every sequence starts at position 0, and the rotary tables are always the model's (YaRN, scaled by 1.3466). An
  implementation that computes the tables itself, or reads them at other positions, is correct here but not for other
  tables or offset positions, which this task does not cover.
- Sequences of at most 128 tokens attend to every earlier key, so a window of 129 keys is checked only by the cases with
  longer sequences, and a window of 127 keys also by those of 128 tokens, whose last query it keeps from their first
  key. Measured on all 64 scored draws, as the reference computed with that window and rounded to bfloat16 and as the
  table's flash-style implementation with that window: a window of 127 keys fails every draw of every case of 128 tokens
  per sequence or more (1 x 128, 2 x 128 and 48 x 128 among them), and a window of 129 keys every draw of every case of
  129 tokens or more (3 x 129, where only each sequence's last query reaches the extra key, among them); each passes the
  shorter cases.
- `k_proj_bias` is drawn nonzero although the checkpoint's is zero, so that the term is checked; a kernel that drops it
  would compute the trained model's attention correctly and still fail.
- The twelve performance cases weigh equally in the score's geometric mean. The baseline's quadratic attention makes
  long sequences far slower than necessary (the floor is 0.45% of its time at 8192-token sequences), so a kernel that
  computes only the window gains most there; at 128 tokens launches and the projections dominate.
