# Backward of the sliding-window attention block of GPT-OSS-120B (bf16, hidden 2880, 64 query heads, 8 key/value heads of 64, window 128)

The vector-Jacobian product of GPT-OSS-120B's attention block in its sliding-attention layers, `GptOssAttention` in
Hugging Face Transformers, as a training step runs it: no cache, no padding, dropout 0, every sequence attending
causally to itself within a window of 128 keys. The forward is that of the `gqa_attention_block_sinks` task
(`tasks/pytorch/attention/gqa_attention_block_sinks/`), per sequence of `seq_len` tokens:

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

Given `grad_out` `[batch, seq_len, 2880]`, the task returns the gradient of `sum(out * grad_out)` with respect to
`hidden_states` and each of the nine parameters (the four projection weights and biases and the sinks), each bfloat16 in
its tensor's shape. The rotary tables get no gradient. Nothing the forward saved is given: an implementation recomputes
the projections, the rotated queries and keys and the attention probabilities (or their log-sum-exp), as activation
recomputation does. How it computes them is free: fused projections and their gradients, flash-attention forward and
backward over the window with the sink folded into the normalizer, the key/value gradients of a group accumulated in any
order. The sink's gradient is that of one more logit per row without a value:
`grad_sinks[h] = -sum over the batch's queries of P_sink * (dO . O)`, where `P_sink` is the sink's probability, `O` the
attention output and `dO` its gradient.

## Census origin

- Model: `gpt_oss_120b` (`openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, `config.json`):
  `hidden_size` 2880, `num_attention_heads` 64, `num_key_value_heads` 8, `head_dim` 64, `attention_bias` true,
  `attention_dropout` 0, `sliding_window` 128, `rope_theta` 150000 with YaRN `rope_scaling` (factor 32, `beta_fast` 32,
  `beta_slow` 1, `original_max_position_embeddings` 4096, `truncate` false), 36 decoder layers whose `layer_types`
  alternate `sliding_attention` and `full_attention`. The checkpoint's MXFP4 quantization leaves the attention blocks
  out (`modules_to_not_convert`); their parameters are bfloat16.
- Block: `model.layers.{0, 2, ..., 34}.self_attn`, class `GptOssAttention`,
  `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 258-328 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, in a `sliding_attention` layer (`self.sliding_window` = 128). It calls
  `apply_rotary_pos_emb` (lines 218-224, with `_apply_rotary_emb`, lines 207-215) and, with the model's default
  attention implementation, `eager_attention_forward` (lines 227-255): `GptOssPreTrainedModel` sets
  `_supports_sdpa = False`, so Transformers falls back from "sdpa" to "eager". The sliding-window mask comes from
  `GptOssModel` (`create_sliding_window_causal_mask`, `src/transformers/masking_utils.py`).
- The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the 18 sliding-attention blocks 33.5% of the
  model's training floor, 58% of it in the backward (the backward alone is 19.5% of the model's training floor). This
  task is the backward; the forward is the `gqa_attention_block_sinks` operator.
- The other 18 attention blocks (`full_attention`, also 33.5% and 58% backward in the inventory) are the same module
  without the window. As in the forward task they compute another function and are not this task; with this operator
  they would be a second scenario without the `sliding_window` axis (the roofline model below handles both).
- The block has no discrete selection, so it is not split.
- Operator: `gqa_attention_block_sinks_backward`, the backward of the forward task's operator. The existing
  `flash_attention_bwd` operator covers only the attention core, without sinks, and takes the forward's saved `o` and
  `lse`; this block's backward also differentiates the projections, their biases, the rotary embedding and the sinks, so
  it keeps its forward operator's interface instead.

## Interface

The inputs are those of the forward operator `gqa_attention_block_sinks`, in its order, names and layouts, followed by
`grad_out`:

- `hidden_states` `[batch, seq_len, 2880]`;
- `cos` and `sin` `[seq_len, 32]`: the model's YaRN rotary tables at positions 0 .. seq_len - 1, multiplied by the
  attention scaling `0.1 ln 32 + 1` = 1.3466 and rounded to bfloat16, as `GptOssModel` passes them to every layer
  (shared by the batch). Channel `c` of a head rotates with channel `c + 32`;
- `q_proj_weight` `[4096, 2880]` and `q_proj_bias` `[4096]`, `k_proj_weight` and `v_proj_weight` `[512, 2880]` with
  `k_proj_bias` and `v_proj_bias` `[512]`, `o_proj_weight` `[2880, 4096]` and `o_proj_bias` `[2880]`;
- `sinks` `[64]`, one logit per query head;
- `grad_out` `[batch, seq_len, 2880]`, the gradient of the loss with respect to the block's output.

The outputs are `grad_hidden_states` `[batch, seq_len, 2880]` and `grad_q_proj_weight`, `grad_q_proj_bias`,
`grad_k_proj_weight`, `grad_k_proj_bias`, `grad_v_proj_weight`, `grad_v_proj_bias`, `grad_o_proj_weight`,
`grad_o_proj_bias` and `grad_sinks` in their parameters' shapes, each the sum over the whole batch. Model constants (the
head layout, the scale 1/8 and the window of 128 keys, the query's own position included) are constant axes or fixed by
the operator.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of the `gqa_attention_block_sinks` reference, one
sequence at a time: the three projections with their biases and the rotary embedding are differentiated as one graph;
the attention, with the sink appended to every softmax row, is differentiated one block of 512 queries at a time over
the keys that block's window reaches (masked to `p - 128 < j <= p`; its gradients with respect to the rotated queries
and keys, the values and the sinks add up over the blocks); the output projection's two gradients, of an affine map, are
written out. The parameter gradients add up in float64 over the sequences. Nothing is rounded. The softmax is written
out as `exp(x - max) / sum`, as in the forward reference. The largest case (48 x 8192 tokens) takes a few seconds on one
MI355X.

Reference check (the check scripts are not part of the task), on this task's own generated inputs, both draws, on the
GPU, at 128, 3 x 129, 2 x 130, 3 x 143, 48 x 129, 5 x 1000, 2 x 1020, 2051, 4093, 3 x 4093, 2 x 4094 and 4095 tokens:
Transformers' `GptOssAttention` built from the model's configuration (layer 0, `sliding_attention`, eager attention)
with the task's parameters, run in float64 with the mask `create_sliding_window_causal_mask` builds and differentiated
with `torch.autograd.grad` (at 3 x 4093 and 2 x 4094 one sequence at a time, the parameter gradients summed), matched
`reference.py` on all ten gradients to at most 8.6e-15 of each gradient's largest element. The module has no float32
casts on this path; its softmax was written out as above. On the same draws `GptOssRotaryEmbedding` reproduced the
task's `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` is the forward baseline of `gqa_attention_block_sinks` (`GptOssAttention.forward` on its training
path with the eager attention implementation and the helpers it calls, the sliding-window mask built in `run()` as
`create_sliding_window_causal_mask` builds it for the eager implementation), and `run()` takes its backward with
`torch.autograd.grad`. The forward runs as the module does (bfloat16 projections with their biases, the rotary embedding
in bfloat16, bfloat16 logits of every query against every key of its sequence plus the mask, the sink appended, the row
maximum subtracted in bfloat16, bfloat16 probabilities, the bfloat16 output projection), and autograd runs the backward
of each step: the bfloat16 matrix products' input and weight gradients, the softmax's and the row maximum's gradients,
the sum of the sink column over the batch and the queries, the rotary embedding's gradient, and the bfloat16 sum of the
three projections' gradients with respect to `hidden_states`. To bound memory, the attention runs on groups of
sequences, or on blocks of queries of one sequence, whose logits hold at most 2^30 elements (each row still spans every
key of its sequence and the sink), and each chunk's forward is differentiated right after it runs; the chunks' key,
value and sink gradients add up in float32 and are rounded to bfloat16 once. A group holds several sequences only when
`seq_len` is a multiple of 64, which every timed case with more than one sequence is; otherwise each sequence is its own
chunk. In the scoring image (torch 2.11.0+rocm10.0.0), `torch.matmul` of bfloat16 batches shaped like the logits
(`query @ key^T`) has returned wrong values intermittently for 128 or more batch entries (two or more sequences' 64
heads) at lengths just above a multiple of 64, such as 129, 131, 143, 257 and 259, in other Census attention tasks. The
guard was added on 2026-12-09 (the grouping-guard fix-up). The twelve batched cases then in the workloads whose length
is not a multiple of 64, which the earlier port ran as one chunk, now sum their sequences' sink gradients in float32,
which moves 15 to 34 of the 64 elements of `grad_sinks`, by at most 6.7e-3 of its largest element (about one bfloat16
rounding), and at 5 x 1000 the attention's products run at another batch size, which also moves 31 to 68 elements of
`grad_hidden_states`, 230 to 383 of `grad_q_proj_weight` and 236 to 429 of `grad_o_proj_weight`, by at most 1.3e-3 of
each gradient's largest element; on every other scored draw the ten gradients are bitwise those of the earlier port (one
run of each draw). The output projection's input gradient, `grad_out @ o_proj_weight`, is computed first, as
`F.linear`'s backward computes it. It is eager PyTorch; the evaluator replays it as a captured CUDA graph, and it is
bitwise equal over four runs of every scored draw (two in each of two processes).

It is bitwise equal to the bfloat16 Transformers module (whole batch, eager attention) differentiated with
`torch.autograd.grad`, one run of each draw, on all ten gradients wherever the attention runs as one chunk: both draws
of 1 x 128, 1 x 129, 1 x 130, 1 x 512, 1 x 1504, 1 x 1536, 1 x 2048, 1 x 2051, 1 x 4093, 1 x 4095, 2 x 128, 3 x 384,
2 x 768, 2 x 960, 16 x 512 and 48 x 128. With several chunks the sink gradient differs by its float32 sum over the
chunks (at most 7.4e-3 of its largest element, about one bfloat16 rounding: the twelve batched cases above and 2 x 3072,
2 x 4094, 3 x 4093 and 4 x 2048), and where a sequence is split into query blocks (1 x 6144, 1 x 8191, 1 x 8192 and
8 x 4096) or the chunks change the batch of the attention's matrix products (48 x 1024 and 5 x 1000) the other gradients
differ by rounding too (at most 5.5e-3 of each gradient's largest element). On the cases the 2026-12-10 recalibration
fix-up added, the module equals the port bitwise on both draws of 1 x 239 and 1 x 767; at 1 x 6911, split into query
blocks, the gradients differ by up to 6.4e-3 of each one's largest element, at 41 x 487 (whole batch) by up to 1.6e-2
(`grad_k_proj_bias`; 6.9e-3 on `grad_hidden_states`), and with its attention run one sequence at a time (as in
Comparison override) by the sink gradient alone at 41 x 487 (up to 7.2e-3) and by up to 9.3e-3 at 9 x 5575. The
module, which materializes `[batch, 64, seq_len, seq_len + 1]` logits and keeps them for its backward, was not run on
the ten draws of 48 x 2048, 16 x 8192, 32 x 8128, 33 x 7944 and 48 x 8192, nor on 29 x 2763 and the `_hardtail` cases.
The bounds below admit it on all 84 draws it was run on (see Comparison override).

**The score is the speedup over this PyTorch port.** No production kernel is vendored. The port does upstream's
quadratic work: it computes every query-key logit of a sequence and masks all but the window's 128, in the forward and
again in the backward, so its time grows with `seq_len^2` while the block's necessary work grows with `seq_len`. The
`baseline_relative` bounds are relative to this port's error. Its SQNR against the reference rounded to bfloat16, over
every case and draw, is 30.8 to 44.7 dB on the five large gradients and 29.7 to 40.1 and 32.2 to 40.6 dB on
`grad_q_proj_bias` and `grad_k_proj_bias`, whose `sqnr` floors apply to the baseline too, and 48.3 to 50.9 dB on
`grad_v_proj_bias` and 36.4 to 45.4 dB on `grad_sinks` (the evaluator's baseline sanity floor is 25 dB).

Measured baseline (the evaluator's amortized cold-cache CUDA-graph time, MI355X, from its baseline performance action in
a rendered workspace on 2026-12-09, with the guard; re-run on 2026-12-10 for the recalibration fix-up, every time came
within 1% of these): 0.60 ms at 1 x 128, 1.01 ms at 1 x 512, 6.3 ms at 1 x 2048, 22.4 ms
at the inventory point 1 x 4093, 82.5 ms at 1 x 8192; 23.3 ms at 4 x 2048 and 7.5 ms at 16 x 512 (8192 tokens each);
3.17 ms at 48 x 128, 166 ms at 8 x 4096, 69.9 ms at 48 x 1024, 274 ms at 48 x 2048 and 1.31 s at 16 x 8192 (the forward
task's baseline takes 11.2 ms at 1 x 4093 and 640 ms at 16 x 8192). This is not Transformers' speed: the port runs the
attention in chunks to bound memory, which the module itself does not (it materializes
`[batch, 64, seq_len, seq_len + 1]` logits and keeps them for its backward). The roofline floor (`src/roofline`,
operator model `gqa_attention_block_sinks_backward`: the q/k/v projections again and their input and weight gradients,
the output projection's input and weight gradients, and QK^T and PV again with the four attention gradients over the
window's causal pairs of every query head, at the bf16 matrix peak; at 128 tokens, the bytes of the inputs and outputs,
mostly weights and their gradients, at the HBM bandwidth) is 13.2 us at 1 x 128, 231 us at 4093, 462 us at 8192 tokens
and 7.39 ms at 16 x 8192: 10.7% of the baseline time at 48 x 128, 6.1% at 16 x 512, 2.2% at 1 x 128, 1.0% at 4093 and
0.56% to 0.57% at 8192-token sequences.

## Workloads

The axes are a training micro-batch: `batch` 1-48 sequences of `seq_len` 128-8192 tokens. 128 tokens is the shortest
training sample, below which the weight gradients sum over too few tokens for their error bounds (the forward task's
one- to 127-token cases are left out). Sequence 8192 is the Census's deliberate cap, below the model's 131072 positions.
Twelve performance cases run from 128 to 131072 tokens (1024x): 1 x 128, 1 x 512, 1 x 2048, the inventory point
1 x 4093, 8192 tokens split three ways (1 x 8192, 4 x 2048, 16 x 512), 48 x 128, 8 x 4096, 48 x 1024, 48 x 2048 and
16 x 8192, the forward task's performance cases. Every one takes the baseline far above 10 us.

Caps:

- `batch` stops at 48, not at the Census's 64. The cap was set for evaluator memory while `grad_hidden_states` had an
  element-wise bound: on the evaluator's candidate path, with the baseline as the candidate and the bias check's
  fallback forced, correctness then peaked at 205.0 GB allocated at 48 x 8192 (393216 tokens; measured on 2026-12-09), 5
  GB past the 200 GB the Census keeps to on that path, as the comparison held about 17 float64 tensors of
  `grad_hidden_states`'s size. With the `sqnr` bounds of the 2026-12-10 recalibration fix-up, re-measured on that path
  under the same evaluator (the fallback forced on the three `baseline_relative` outputs, each case alone in a fresh
  process), correctness peaks at 108.8 GB allocated and 151.5 GB reserved at 48 x 8192, 108.8 and 106.5 GB allocated at
  the `_hardtail` cases 48 x 8191 and 47 x 8191, and 144.6 GB allocated and 198.2 GB reserved at 64 x 8192, a probe past
  the axis: memory no longer requires the cap, which that fix-up left as it was (raising it would move the cases at the
  axis maximum, the `_hardtail` cases among them). The axis maxima together, 48 x 8192, are a case.
- Timing stops at 16 x 8192 because the port's quadratic attention takes 1.3 s per call there (about 4 s at 48 x 8192):
  one timing of that case (10 warmups, 100 samples, each checked against the reference) would last about 10 minutes.
  Larger shapes are correctness-only. Timing 16 x 8192 on the candidate path (the bias check's fallback forced) peaks
  at 51.7 GB allocated and 102.5 GB reserved under the `sqnr` bounds (re-measured for the 2026-12-10 recalibration
  fix-up; 83.7 and 132.1 GB under the earlier bounds).

Correctness-only cases:

- the window's edges: 2 x 128 (exactly one window: no key is masked by the window), 3 x 129, 1 x 129 and 2 x 129 (the
  first masked key; 3 x 129 is first in `workloads.json`), 2 x 130 and 1 x 130 (the first two), 2 x 255 and 3 x 257
  (tails of a two-window tile); 48 x 129, the batch maximum with the shortest sequences;
- sequence lengths of every residue modulo 8 (a tail of 1 to 7 rows past a tile of 8): 1 in the 129- and 257-token cases
  above, 2 in the 130-token ones, 3 in 1 x 2051, 4 in 4 x 300 and 2 x 1020, 5 in 3 x 4093 and the inventory point
  1 x 4093, 6 in 2 x 4094, 7 in 2 x 255, 3 x 143, 1 x 4095 and 1 x 8191; 5 x 1000 and 3 x 200, multiples of 8 that are
  neither powers of two nor multiples of 16; 3 x 143, a short sequence with a tail of 15 rows past any tile of 16 to 128
  rows (the last keys of a sequence get gradients from few queries, so a reduction that drops them shows only where they
  are a large part of the sequence); 3 x 208, 1 x 1504 and 2 x 960, multiples of 16, 32 and 64 that are not multiples of
  128; 3 x 384, 2 x 768, 1 x 1536, 2 x 3072 and 1 x 6144, odd multiples of 128 to 2048, so that a full-tile path chosen
  on a smaller divisor than its tile meets a partial tile for every tile of 128 to 4096 rows (every timed length but
  4093 is a multiple of 128);
- buffers that pass 2^31 elements: window logits, probabilities or their gradients `[tokens, 64 heads, 128 keys]` reach
  2^31 elements at 262144 tokens (with the sink column, 129 per row, at 260112), so 32 x 8128 (260096 tokens) stays
  below both and 33 x 7944 (262152, with a tail) passes both; full logits `[64 heads, seq_len, seq_len]` of one sequence
  pass 2^31 elements from 5793 tokens on; 48 x 8192 passes them all. A fused gradient of the q/k/v projection outputs
  `[tokens, 5120]` would pass 2^31 elements only above 419430 tokens, beyond the domain;
- tail cases for the `sqnr` outputs (Comparison override, placed by the 2026-12-10 recalibration fix-up): 1 x 239 (15
  tokens past a multiple of 16), 1 x 767, 1 x 6911, 41 x 487 (19967 tokens), 9 x 5575 (50175) and 29 x 2763 (80127),
  each but the first one token short of a multiple of 256, and the `_hardtail` cases 47 x 8191 (384977 tokens, the
  largest size that is not a multiple of 16) and 48 x 8191 (393168, the largest with a partial block of 32 to 256
  tokens), in which the batch's last 64 tokens carry 16 times the gradient (Inputs).

The cases above 250000 tokens each follow a small one in `workloads.json`: the evaluator builds a case's inputs and
references before it releases the previous case's. Every case's float64 reference finishes in a few seconds.

## Inputs

Every input comes from `inputs.py`. The scales follow the trained checkpoint (`openai/gpt-oss-120b` at the pinned
revision, Apache-2.0): summary statistics of the attention parameters of 14 of its 36 layers (0, 1, 4, 5, 10, 11, 16,
17, 22, 23, 28, 29, 34 and 35; the biases, sinks and `k_proj` and `v_proj` whole, the first 512 rows of `q_proj` and 256
of `o_proj`), read once by HTTP range requests from the safetensors files and not part of the task. The numbers below
are the seven sliding-attention layers among them.

- `cos` and `sin` are `GptOssRotaryEmbedding`'s tables, computed on the GPU in float32, multiplied by the attention
  scaling and rounded to bfloat16, as the model computes them.
- `hidden_states` is the input RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 4 random outlier
  channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random
  direction `u` shared by every token. Marker tokens lie almost entirely on 3 random "massive" channels, the first at a
  random position from 32 to 96 of every sequence and then one every 128 to 255 positions (so no window holds two).
- The projection weights are normal with the checkpoint's median standard deviations: 0.016 for `q_proj` (trained 0.0115
  to 0.030), 0.0065 for `k_proj` before the temperatures below (0.0029 to 0.060), 0.07 for `v_proj` (0.037 to 0.103) and
  0.3 for `o_proj` (0.0085 to 0.96). The biases are normal with standard deviation 0.3 for `q_proj` (trained 0.27 to
  0.40), 0.28 for `v_proj` (0.17 to 0.35) and 0.6 for `o_proj` (0.06 to 2.3). The checkpoint's `k_proj` biases are all
  zero; the task draws them with standard deviation 0.1, so that their gradient is checked. The sinks are normal with
  mean 1.4 and standard deviation 0.7 (trained, pooled: median 1.37, 10th and 90th percentiles 0.59 and 2.16, range
  -1.95 to 3.47). The columns of the massive channels are 0.01 times the usual in the q, k and v projections, and
  `v_proj_weight` has no component along `u`. `o_proj_weight` is drawn as above, its columns keeping their means over
  the output channels: in this backward it enters every input-side gradient through `grad_out @ o_proj_weight`, the
  attention output's gradient, which centred columns would leave without each token's mean of `grad_out`.
- Some rotary pairs (channel `c` with `c + 32`) are given a role, through the shared direction `u`, the marker channels
  and the q bias, as trained models do with a few large key rows: per key/value head temperatures (the other key rows
  scaled by a factor log-uniform on [1, 6]); the four lowest-frequency pairs (28-31) of every key read `u`, and each
  query head's bias there sets a logit offset of all its keys against its sink (uniform on [-9, 2]); in 3 key/value
  heads ("edge heads") pair 9 (period 198 positions) of the keys and of their 8 query heads adds a term of the distance
  that is largest at the window's far end; in another key/value head pair 27 of the key reads the marker channels, and
  the biases of 3 of its query heads ("marker heads") put a marker key's logit at 100 to 120.
- The first marker sits at position 32 to 96, a tempering for the backward. A window holding a marker gives the marker
  heads a one-hot softmax row (the next logit at least 79 lower), whose probability gradients `P (dP - rowsum(P dP))`
  cancel to rounding noise. With a marker at position 0 every query of a 128-token sequence would see one, so those
  heads' query gradients, and the 192 rows of `grad_q_proj_weight` they feed, would be rounding noise throughout: the
  baseline computes them as exact zeros and a correct flash-style implementation as noise, which fails any bound
  relative to the baseline. With the first marker at 32 to 96, every sequence has queries before it.
- `grad_out` is normal with standard deviation 2^-20 (9.5e-7): bfloat16 training usually runs without loss scaling, and
  a token-mean loss over thousands of tokens leaves a residual-stream gradient this small. The generator draws it first,
  with the `torch.randn` call the evaluator's built-in normal distribution made before the 2026-12-10 recalibration
  fix-up moved it into `inputs.py` (every input of the 84 scored draws of the cases before that fix-up regenerates
  bitwise, checked), so that the `_hardtail` cases can scale part of it: where the case id ends in `_hardtail`, the
  batch's last 64 tokens' rows are 16 times larger, a power of two (Comparison override). The suffix keys this
  structure, so cases QA adds do not carry it. Most of its elements are float16 subnormals, so staging it in float16
  loses precision (table below). It is independent of the inputs, so the weight gradients are noise-dominated, as below
  the critical batch size. A power of two changes only the rounding of values it moves below the normal range of float32
  and bfloat16 (about 1.2e-38), and this one moves some: with `grad_out` at unit variance instead, the baseline's ten
  gradients, times 2^-20, equal these bitwise on 74 of the 84 scored case-draws of the cases before the 2026-12-10
  recalibration fix-up; on the other 10 (all from 4095 tokens up), 1 to 81 elements of `grad_hidden_states` and 1 to 51
  of `grad_k_proj_weight` differ, each by at most 1.3e-4 of its output's largest element.

What this gives, at 4093 tokens and 4 x 2048 (both draws; logits in float64 from the inputs, over every query row and
the keys of its window): logits past 88.7, where `exp` overflows float32, in 2.83% to 3.04% of all (head, query) rows
(60.4% to 64.7% of the rows of the 3 marker heads), each a clear one-hot (the next logit of the row, the sink's
included, at least 79.37 lower), per-draw maximum logits 155.74 to 164.22, so a softmax recomputed without subtracting
the row maximum writes non-finite gradients. As shares of the keys' attention mass (the sink's left out), averaged over
the queries at positions 128 and later (whose window is full and which a key at distance 128 would reach), the 24 edge
heads put 41.7% to 99.2% of it on the window's last 32 keys (distances 96 to 127), more than half in 22 to 24 of them
per draw, 1.6% to 8.1% on the window's farthest key alone (4.6% to 5.8% on average over the 24 heads per draw), and a
key at distance 128 would take 1.5% to 7.8% of it (4.5% to 5.5% on average) if it were admitted. The other 37 heads
(neither marker nor edge heads) have logits with a standard deviation of 0.89 to 4.13 (divisor n, over every query and
the keys of its window) and mean row entropies (the softmax with the sink, averaged over the queries) of 0.58 to 4.63
nats. The sink takes from 0.045% to 77.1% of a head's mass (the mean over the queries of its softmax weight; the median
over the 64 heads 3.0% to 14.8% per draw), and more than 25% in 10 to 28 of the 64 heads.

## Comparison override

`grad_hidden_states`, `grad_q_proj_weight`, `grad_k_proj_weight`, `grad_v_proj_weight` and `grad_o_proj_weight` use
`sqnr`: at least 30, 26, 26, 33 and 30 dB. `grad_q_proj_bias` and `grad_k_proj_bias` use `sqnr` too: at least 22 and
28 dB. `grad_v_proj_bias` uses `baseline_relative` with `k = 7` and `grad_sinks` with `k = 8`, with no violations;
`grad_o_proj_bias` keeps the default (`k = 2`, no violations). The 2026-12-10 bias-floor fix-up lowered
`grad_q_proj_bias`'s floor from 26 dB and `grad_k_proj_weight`'s from 30 dB and raised `grad_v_proj_bias`'s `k` from 6
(below).

The baseline's error comes from bfloat16 rounding at every step of the eager forward (the projections, the rotary
embedding, the logits, the subtraction of the row maximum, the probabilities, the attention output) and of its backward
(the attention-output gradient, the probability gradient, the softmax's gradient, the query, key and value gradients,
the rotary gradient and the bfloat16 sum of the three projections' input gradients). A correct implementation that
rounds at other points has errors of the same size at other elements, so under the operator's default (every output
`baseline_relative` with `k = 2` and no violations) every bfloat16 implementation of the table below that rounds
otherwise than the module fails every case and draw (the float32 one passes), and the module itself fails 14 of its 84
(each where the port's chunks round otherwise than the module).

The five `sqnr` gradients were `baseline_relative` until the 2026-12-10 recalibration fix-up (`k = 8` for
`grad_hidden_states` and `grad_v_proj_weight`, `k = 7` for the other three, each with `max_violation_fraction` 1e-4).
Those bounds passed every correct implementation on the scored draws but not on fresh ones: on the 2124 fresh draws of
the 2026-12-09 grouping-guard fix-up (seeds below; the figures here from the table's implementations as the 2026-12-10
recalibration fix-up rebuilt them, which reproduce that fix-up's counts), the table's flash-style rows and its
eager-like row failed them on 97 draws, all of 512 tokens or fewer (66 of the 1000 of 1 x 128), `grad_q_proj_weight` on
60 of them, `grad_k_proj_weight` on 40, `grad_v_proj_weight` on 21, `grad_o_proj_weight` on 15 and `grad_hidden_states`
on 2, needing at `k = 8` fractions of up to 1.81e-3, 5.02e-4, 4.59e-4, 3.30e-4 and 1.94e-3 of those outputs (each,
doubled, more than one row or one column), and a float32-V pipeline with `D` from the bfloat16 output (a correct variant
the 2026-12-10 recalibration fix-up added) failed them on 1149 of the 2124 draws, its `grad_q_proj_weight` elements up
to 422 times the `k = 7` bound. The violating elements sit where the inputs make a gradient small by construction, so
that the baseline's error there is one rounding sample and a correct implementation's another, several times larger:

- the rows of the 3 marker heads. A window holding a marker gives them a one-hot softmax row, whose query gradient
  `P (dP - D)` cancels: the module, and the baseline, round the marker's probability to exactly 1, so that their query
  gradient there is as small as the true one, while a flash-style kernel returns the rounding noise of `dP - D` times
  the marker's key, which is far larger than an ordinary key (Inputs), and a float32-V pipeline puts `D` off `dP` by the
  bfloat16 rounding of the attention output. On the 1 x 128 draws with seeds 8170004 and 8170068, 82% and 88% of the
  flash-style row's elements of `grad_q_proj_weight` over the `k = 7` bound lie in these heads' rows (on 8170004 most in
  their rows of rotary pair 27, the marker pair), and on seed 8170199 its elements of `grad_hidden_states` over the
  `k = 8` bound all lie in one token row inside a marker's window (707 elements of token 124's, its error there 8.2
  times the baseline's RMS);
- the rows of heads whose sink takes nearly all of the mass (logit offsets near -9), whose query gradients are the
  small difference `dP - D` (on 1 x 128 seed 8170038 more than half of the flash-style row's elements of
  `grad_q_proj_weight` over a `k = 8` bound lie in five rows of head 7, whose gradient has an RMS of 2.9e-6 against
  8.2e-6 and more in every other head; in its three rows with the most of them its error is 9.6 to 10.9 times the
  baseline's RMS there).

`sqnr` compares each of these outputs as a whole. The 2026-12-10 recalibration fix-up set each floor at least 3 dB below
the least accurate correct implementation over the 100 scored draws and its 4522 named fresh draws below, whose lowest
SQNRs were 33.06, 29.56, 33.40, 36.64 and 33.95 dB on `grad_hidden_states`, `grad_q_proj_weight`, `grad_k_proj_weight`,
`grad_v_proj_weight` and `grad_o_proj_weight`, each the module's (and the baseline's, which it equals there) on a fresh
draw (1 x 128 seeds 8170746 and 8361636, 1 x 767 seed 8410047, 1 x 128 seeds 8170754 and 8170424). The 2026-12-10
bias-floor fix-up's 14656 further named fresh draws (below) went lower on four of them, all on single sequences of 128
or 129 tokens: on `grad_k_proj_weight` the module and the baseline read 29.758 dB (1 x 128 seed 9102585; the eager-like
row of the table 29.921 dB), below that output's floor, then 30 dB, which that fix-up therefore lowered to 26 dB; on
`grad_q_proj_weight` the eager-like row read 27.267 dB and the module and the baseline 27.658 dB (1 x 128 seed 9105906),
on `grad_hidden_states` the row with separate projections 31.607 dB (1 x 129 seed 9113861; the module's and the
baseline's lowest is 32.164 dB, on 1 x 239 seed 9180157), and on `grad_v_proj_weight` the module and the baseline
36.495 dB (1 x 129 seed 9112149). Over every draw run the five floors so sit 1.607, 1.267, 3.758, 3.495 and 3.951 dB
below the least accurate correct implementation: `grad_hidden_states` and `grad_q_proj_weight` keep less than the 3 dB
margin, though no correct implementation fails them on any draw run; this is left for a later fix-up. On the scored
draws every correct implementation of the table stays 4.36 dB or more above each of the five floors (the least, 4.36 dB,
the module's and the baseline's on `grad_v_proj_weight` at 1 x 8191). The baseline itself must meet them on every draw:
its SQNRs on the five gradients are 30.8 dB and more (Baseline), at least 4.36 dB above each floor on the scored draws.

`grad_q_proj_bias`'s floor was 26 dB until the 2026-12-10 bias-floor fix-up: on the earlier fix-up's fresh draws a
correct implementation read as low as 26.17 dB (the float32-V pipeline, 1 x 128 seed 8170889; the baseline 26.94 dB on
that draw), less than the 3 dB margin. Over every draw run the least accurate correct implementation reads 25.860 dB
(the float32-V pipeline, 1 x 128 seed 9102268) and the module and the baseline 26.402 dB (1 x 129 seed 9110400; 29.757
dB on the scored draws), so the floor is 22 dB, 3.860 dB below the least. `grad_k_proj_bias` stays at least 3.15 dB
above its floor (the eager-like row on a scored 29 x 2763 draw; 3.71 dB on the fresh draws, the row with separate
projections on 1 x 6911 seed 9370001). With `k = 6`, the largest element of `grad_v_proj_bias` reached 0.834 of its
bound (the row with separate projections and the eager-like row, 1 x 129 seed 9110401; the earlier fix-up's fresh draws
0.79), past the 0.8 a bound without an admitted element keeps; with `k = 7` it reaches at most 0.757 over every draw run
(the same draw). The elements of `grad_sinks` and `grad_o_proj_bias` reach at most 0.817 and 0.333 of their bounds (the
0.817 the flash-style row and four of its variants on 1 x 128 seed 9108500): `grad_sinks`, already at the largest `k`
the Census uses, passes that 0.8, though no correct implementation fails it; this is left for a later fix-up:

- Each element of `grad_q_proj_bias` (4096) and `grad_k_proj_bias` (512) is the plain sum over every token of one
  channel's query or key gradient. Rounding errors that a head's tokens share (its bfloat16 keys, queries and
  probabilities) add up there instead of averaging out as they do in the weight gradients, where each token's error is
  multiplied by its own input activation, and they do so in a different pattern in each implementation. A correct
  implementation's overall error on these vectors is about the baseline's (an RMS of 0.53 to 1.27 times the baseline's
  on the scored draws, from their SQNRs), but its largest elements exceed even a `k = 8` bound relative to the
  baseline's error where the baseline happens to be accurate: correct implementations put up to 6 of the 4096 elements
  over that bound (and 1 of 512), more than 1 / 4096 admits. `sqnr` checks each vector as a whole: a scale error of 16
  bfloat16 roundings (6.25%, 24 dB) fails `grad_k_proj_bias`'s floor on every scored draw but passes
  `grad_q_proj_bias`'s, which fails from 8% (Known limits), and zeroing any one of 1 to 22 (median 8) of the 4096
  `grad_q_proj_bias` elements, or of 77 to 139 (median 103) of the 512 `grad_k_proj_bias` elements, fails its floor
  alone (the elements that hold more than 10^(-T/10) of the energy of the reference rounded to bfloat16, for a floor of
  T dB, on the 100 scored draws).
- `grad_v_proj_bias` (512) and `grad_sinks` (64) pass every correct implementation of the table on every scored draw
  with no element over the bound from `k = 4` and `k = 5` on (`k` needed 3.25 and 4.90, the largest
  `(|err| - 2^-8 |y|) / max(|baseline err|, RMS)` over elements, the RMS the whole vector's), and `grad_o_proj_bias`,
  the sum of `grad_out` over the tokens, from `k = 2`.

Measured on MI355X with the evaluator's comparison rule on the task's own draws, both seeds of every case (100
case-draws) for the correct implementations; the less accurate and wrong ones on the 45 cases up to 131072 tokens (90
case-draws; fewer where the defect needs batch > 1 or a tail) and, for the rows that state it, the five cases above
250000 tokens. The correct implementations other than the module are explicit forward and backward passes in float32
with bfloat16 rounding at the stated points, the attention over blocks of 256 queries and the keys their window reaches;
each "as above" row is one change to the flash-style row, and the less accurate and wrong ones are the flash-style row
with one change. "Lowest SQNR" is the lowest of the ten outputs' SQNRs on a case-draw (against the reference rounded to
bfloat16, as the evaluator's `sqnr` measures it), its range over the case-draws counted; "default `k = 2`" counts the
case-draws on which some output fails the operator's default bound; "chosen bounds" counts the case-draws on which some
output fails the bounds above and, for passing rows, gives the least margin of the seven `sqnr` outputs over their
floors and the largest element of `grad_v_proj_bias` and `grad_sinks` as a multiple of its bound, on every case-draw
counted.

| Implementation | Lowest SQNR (dB) | default `k = 2` | chosen bounds |
| --- | ---: | --- | --- |
| Transformers `GptOssAttention` in bf16, eager attention, differentiated with `torch.autograd.grad`, the projections over the whole batch and the attention too unless batch > 1 and `seq_len` is not a multiple of 64, where a registered attention function runs it one sequence at a time (the batched-matmul fault, Baseline); bitwise equal to the baseline where the attention is one chunk; 84 case-draws up to 65536 tokens | 29.7-38.8 | fails 14/84 | passes: 4.36 dB; 0.43 and 0.43 |
| everything in float32, rounded once | 67.8-83.5 | passes | passes: 36.1 dB; 0.13 and 0.12 |
| flash-style: one fused bf16 q/k/v projection, rotary embedding in float32 rounded once, float32 logits and softmax with the sink (the row maximum subtracted in float32, `P` normalized before it is rounded), probabilities rounded to bf16 for PV and dV, bf16 attention output and output gradient, FlashAttention-2's `D = rowsum(dO * O)` in float32 from the bf16 `O` and `dO`, probability gradient rounded to bf16 for dQ and dK, float32 accumulation of dQ, dK, dV and the sink gradient, dQ and dK rounded to bf16, the rotary gradient in float32 rounded once, q/k/v gradients into one fused bf16 input-gradient product and one fused weight-gradient product | 32.1-39.5 | fails 100/100 | passes: 6.18 dB; 0.49 and 0.59 |
| as above, the three projections' input gradients rounded and added in bf16, as autograd does | 32.1-39.5 | fails 100/100 | passes: 6.18 dB; 0.49 and 0.59 |
| as above, probabilities and their gradient kept in float32 | 32.2-41.2 | fails 100/100 | passes: 6.29 dB; 0.45 and 0.53 |
| as above, dQ and dK kept in float32 through the rotary gradient | 32.2-39.6 | fails 100/100 | passes: 6.21 dB; 0.49 and 0.59 |
| as above, attention output and its gradient kept in float32 (`D` from them, `grad_o_proj_weight` from the float32 output) | 32.3-40.3 | fails 100/100 | passes: 6.32 dB; 0.52 and 0.62 |
| as above, separate q, k and v projections and the rotary embedding and its gradient in bf16 as upstream | 30.5-39.2 | fails 100/100 | passes: 3.62 dB; 0.47 and 0.40 |
| eager-like: as above, the rotary embedding and its gradient in bf16 as upstream and the logits rounded to bf16 (the fused projection kept) | 29.9-38.7 | fails 100/100 | passes: 3.15 dB; 0.51 and 0.40 |
| as above, `D = rowsum(P * dP)` from the float32 probabilities and `dP` | 32.3-40.5 | fails 100/100 | passes: 6.35 dB; 0.49 and 0.52 |
| as above, the values from a float32 projection, never rounded, `D` from the bf16 output (a float32-V pipeline) | 32.1-39.5 | fails 100/100 | passes: 6.13 dB; 0.49 and 0.59 |
| less accurate: dV accumulated in bf16 over the query blocks | 32.1-39.5 | fails 90/90 | passes: 6.18 dB (Known limits) |
| less accurate: `D = rowsum(dO * O)` rounded to bf16 | 32.1-39.1 | fails 90/90 | passes: 5.40 dB (Known limits) |
| less accurate: `grad_out` staged in float16 for every product that reads it (most of its elements are float16 subnormals) | 29.0-33.7 | fails | fails 90/90: `grad_v_proj_bias` and `grad_o_proj_bias` on every draw (`grad_sinks` on 8, `grad_v_proj_weight` on 1) |
| less accurate: `grad_out` and the attention-output gradient `dO` staged in float16 with a fixed prescale `s` (times `s`, rounded to float16, divided by `s`; every product and sum that reads them staged) | | fails | `s` = 1: fails 90/90 (`grad_v_proj_bias`, `grad_o_proj_bias`); `s` = 2^4: fails 1/90 (`grad_o_proj_bias`); `s` from 2^8 to 2^24: passes (Known limits) |
| wrong: no sink, in the forward recomputation and the backward | -2.7-0.0 | fails | fails 90/90: every output but `grad_o_proj_bias`, at least 17.8 dB under a floor |
| wrong: the sink logit scaled by 1/8 like a q.k product | 0.4-1.2 | fails | fails 90/90: at least 12.4 dB under a floor |
| wrong: the sink gradient's sign flipped, or taken from the first sequence times the batch (58 case-draws) | -19.9-3.0 | fails | fails 90/90 and 58/58: `grad_sinks` |
| wrong: a window of 127 keys | 10.5-37.0 | fails | fails 81/90 and the 10 large draws, at least 2.0 dB under a floor (one draw of 48 x 128 through `grad_sinks` alone); passes both draws of 1 x 128 and 2 x 129 and one of 2 x 128, 3 x 129, 48 x 128, 48 x 129 and 1 x 130 (Known limits) |
| wrong: a window of 129 keys, or no window | -3.0-39.2 | fails | each fails 77 of the 84 case-draws longer than 128 tokens (a window of 129 keys also the 10 large draws), at least 0.5 dB under a floor (one draw of 1 x 129 through `grad_sinks` alone); each passes both draws of 3 x 129 and 2 x 129 and one of 1 x 129, 1 x 130 and 48 x 129; equal to the flash-style implementation at 128 tokens |
| wrong: the first and last query of each 64-query tile attend one key too many or one too few (129 or 127 keys), in the forward and the backward | 19.6-39.2 | fails | fail 70/90 and 77/90, every case-draw with sequences of 255 tokens or more but one draw of 4 x 300 and, the first, one of 1 x 1536, at least 0.4 dB under a floor (two draws of the first and three of the second through `grad_sinks` alone); the first passes both draws of 1 x 239 and 3 x 143, the second both of 1 x 239 and one of 3 x 208 and of 48 x 128, and both some of 128 to 130 tokens |
| wrong: in dK and dV alone (the probabilities recomputed from the forward's log-sum-exp), the first and last key of each 64-key tile reached by one query too many or one too few (distance 128 admitted or 127 dropped) | -32.0-39.2 | fails | fail 80/90 (every case-draw with sequences of more than 130 tokens; 4 only through `grad_v_proj_bias`) and 85/90 (all but one draw each of 1 x 129, 1 x 130, 2 x 129, 2 x 130 and 1 x 239; 10 only through `grad_v_proj_bias`), at least 0.2 dB under a floor where an `sqnr` output fails |
| wrong: the softmax gradient without its row-sum term | -15.1 to -6.9 | fails | fails 90/90: at least 33.8 dB under a floor |
| wrong: dQ and dK without the softmax scale | -17.0 to -16.9 | fails | fails 90/90: at least 44.8 dB under a floor |
| wrong: the rotary embedding's backward rotates forward (the sine's sign not flipped) | -4.2-0.2 | fails | fails 90/90: at least 27.8 dB under a floor |
| wrong: query head h reads key/value head h % 8 | -5.2 to -2.7 | fails | fails 90/90: at least 33.7 dB under a floor |
| wrong: the sequences of the batch attended as one sequence | -1.7-17.6 | fails | fails every case with batch > 1 (58 case-draws and the 10 large draws): at least 10.9 dB under a floor |
| wrong: softmax recomputed without subtracting the row maximum (float32 `exp`) | | fails | fails: non-finite gradients on every case |
| wrong: the k bias left out of the recomputed keys (the checkpoint's is zero) | 16.9-23.3 | fails | fails 90/90: at least 4.7 dB under a floor |
| wrong: the q and k bias gradients summed from the rotated gradients (the rotary backward skipped for the biases) | -0.3-2.6 | fails | fails 90/90: `grad_q_proj_bias` and `grad_k_proj_bias`, at least 25.4 dB under a floor |
| wrong: dK from the first query head of each group, times 8 | -10.1 to -6.8 | fails | fails 90/90: at least 34.3 dB under a floor |
| wrong: the queries past each sequence's last full tile of 16 or 128 rows get no backward (50 and 56 case-draws with such a tail) | 1.2-39.2 | fails | fails every such case-draw: at least 4.3 and 5.5 dB under a floor |
| wrong: the key and value gradients of each sequence's keys past its last full tile of 16 or 128 rows dropped (50 and 56) | 3.9-39.4 | fails | fails 19/50 (none with a tail of 3 rows or fewer; 7 only through `grad_v_proj_bias`) and 40/56 (every one with a tail of 4 rows or more; Known limits) |
| wrong: probability gradients past 2^31 elements of a `[batch, heads, seq_len, 128]` buffer lost (the 10 draws above 250000 tokens) | | fails | fails both draws of 48 x 8192 and of the `_hardtail` cases, at least 23.6 dB under a floor; passes 32 x 8128 (nothing lost) and 33 x 7944 (65536 elements lost; Known limits) |

The table covers every case and draw for the correct implementations. A wrong implementation's SQNR is its lowest
output's over the case-draws counted, and "at least X dB under a floor" means that on every case-draw it fails some
output falls at least X dB short of its floor. The evaluator's QA controls (outputs shifted by 16 bf16 roundings,
rounded to fp8, zeroed, half written, stale or a modified input) fail on the first case.

**Named fresh draws** (the seed passed to the evaluator's generator for that shape). The 2026-12-09 grouping-guard
fix-up's 2124: 8170000-8170999 of 1 x 128, 8180000-8180399 of 3 x 129, 8190000-8190099 of 1 x 129, 8200000-8200099 of
1 x 130, 8210000-8210099 of 2 x 128, 8220000-8220099 of 2 x 129, 8230000-8230099 of 2 x 130, 8240000-8240099 of 3 x 143,
8250000-8250009 of 48 x 129, 8260000-8260049 of 1 x 512, 8270000-8270019 of 1 x 2048, 8280000-8280009 of 1 x 4093,
8290000-8290004 of 1 x 8191, 8300000-8300004 of 1 x 8192, 8310000-8310001 of 16 x 8192, 8320000-8320001 of 48 x 2048,
8330000-8330004 of 2 x 4094, 8340000-8340009 of 5 x 1000 and 8350000-8350004 of 2 x 3072, run with the eleven correct
implementations of the table (the module on all but the 48 x 2048 and 16 x 8192 draws); 8360000-8361999 of 1 x 128 with
the module, the eager-like row, the flash-style rows with separate projections, with `D` from the bf16 output, as
`rowsum(P * dP)` and the float32-V pipeline; and, with the eleven correct implementations, 8400000-8400199 of 1 x 239,
8410000-8410099 of 1 x 767, 8440000-8440019 of 1 x 6911, 8450000-8450009 of 41 x 487, 8460000-8460005 of 9 x 5575,
8470000-8470005 of 29 x 2763 and 8480000-8480007 and 8490000-8490007 of the `_hardtail` cases 47 x 8191 and 48 x 8191
(the module up to 65536 tokens), and 8480000-8480027 and 8490000-8490027 of the `_hardtail` cases with the flash-style
row, the rows with float32 probabilities and with separate projections, and the eager-like row (4522 named draws in
all). The 2026-12-10 bias-floor fix-up's 14656, with the eleven correct implementations (the module on every draw up to
65536 tokens, but on every 50th draw of 1 x 128 to 1 x 130, 1 x 239 and 2 x 128, where it equalled the baseline bitwise
on each it ran on and the baseline stands in for it): 9100000-9109999 of 1 x 128, 9110000-9110499 and 9112000-9113999
of 1 x 129, 9120000-9120499 and 9122000-9122999 of 1 x 130, 9130000-9130299 of 2 x 128, 9140000-9140299 of 2 x 129,
9150000-9150299 and 9152000-9152299 of 3 x 129, 9160000-9160299 of 2 x 130, 9170000-9170299 of 3 x 143,
9180000-9180299 of 1 x 239, 9190000-9190099 of 2 x 255, 9200000-9200049 of 3 x 200, 9210000-9210049 of 3 x 208,
9215000-9215049 of 3 x 257, 9220000-9220099 of 1 x 512, 9230000-9230099 of 1 x 767, 9240000-9240009 of 48 x 129,
9250000-9250009 of 48 x 128, 9260000-9260019 of 1 x 2048, 9270000-9270009 of 1 x 4093, 9280000-9280004 of 1 x 8191,
9290000-9290004 of 1 x 8192, 9370000-9370004 of 1 x 6911, 9350000-9350009 of 5 x 1000, 9360000-9360004 of 2 x 4094,
9320000-9320005 of 41 x 487, 9330000-9330003 of 9 x 5575, 9340000-9340003 of 29 x 2763, 9300000-9300001 of 16 x 8192,
9380000-9380001 of 48 x 2048, 9310000-9310001 of 48 x 8192, 9396000 of 32 x 8128, 9397000 of 33 x 7944, and
9390000-9390001 and 9395000-9395001 of the `_hardtail` cases 47 x 8191 and 48 x 8191. That fix-up also re-ran the 4466
earlier draws above that are not of the `_hardtail` cases with the eleven (the module as on its own draws), which
reproduced the earlier lowest SQNRs and `grad_v_proj_bias`'s 0.79 on their seeds. Every correct implementation passes
every one of these draws at the bounds above.

**Dropped remainders.** A floor of T dB sees a dropped share f of an output's energy only when f is above about
10^(-T/10), so a kernel that leaves the last partial block of B tokens out of a weight gradient's sum over the tokens,
or leaves those rows of `grad_hidden_states` unwritten, shows only up to about (B - 1) x 10^(T/10) tokens, and less in
the key and value projections' gradients, whose last keys only the last queries read. Such drops were measured with the
float32 implementation of the table (its error the smallest, so the drop's SQNR the highest), applied to one output at
a time, on both scored draws of every case. The cases 1 x 239, 1 x 767, 1 x 6911, 41 x 487 (19967 tokens), 9 x 5575
(50175) and 29 x 2763 (80127) were added for them (all but the first one token short of a multiple of 256, so that they
end in a partial block of B - 1 tokens for every B from 4 to 256), placed by a scan of sizes with the seeds their case
ids draw, and the `_hardtail` cases 47 x 8191 (the largest size that is not a multiple of 16) and 48 x 8191 (the
largest with a partial block of 32 to 256 tokens), in which the batch's last 64 tokens carry 16 times the gradient
(Inputs), close drops confined to large sizes. The largest case whose both draws reject the batch's last `n mod B`
tokens left out, besides the `_hardtail` cases:

| B | `grad_hidden_states` | `grad_q_proj_weight` | `grad_k_proj_weight` | `grad_v_proj_weight` | `grad_o_proj_weight` | `_hardtail` cases reject |
| ---: | --- | --- | --- | --- | --- | --- |
| 4 | 3 x 129 | 3 x 257 | none | none | 1 x 2051 | none |
| 8 | 1 x 767 | 3 x 257 | none | none | 1 x 4095 | none |
| 16 | 1 x 4095 | 1 x 4095 | none | 2 x 255 | 1 x 8191 | none |
| 32 | 1 x 6911 | 1 x 8191 | none | 1 x 767 | 41 x 487 | hidden states, q, o |
| 64 | 41 x 487 | 41 x 487 | 1 x 767 | 2 x 4094 | 9 x 5575 | hidden states, q, o |
| 128 | 41 x 487 | 9 x 5575 | 2 x 4094 | 29 x 2763 | 29 x 2763 | hidden states, q, v, o |
| 256 | 29 x 2763 | 29 x 2763 | 9 x 5575 | 29 x 2763 | 29 x 2763 | all five |

The `grad_k_proj_weight` column is at that output's 26 dB floor (the 2026-12-10 bias-floor fix-up's; at the earlier 30
dB it read 1 x 239, 1 x 767, 1 x 4093, 41 x 487 and 29 x 2763 for B = 16 to 256, and in the table below 2 x 1020 for B =
32 and 29 x 2763 for B = 128). The `_hardtail` cases reject that drop on both draws of both cases for B = 256 in all
five outputs, for B = 128 in all but `grad_k_proj_weight` (three of their four draws reject it there) and for B = 32 and
64 in `grad_hidden_states`, `grad_q_proj_weight` and `grad_o_proj_weight`. With their factor of 16 they also reject the
batch's last 15 tokens left out of those three outputs, the remainder of a 16-token block, on both draws of both cases
(`grad_hidden_states` at 26.2 dB or less, the other two at 21.1 dB or less), which they do not end in; the key and value
projections' gradients read 35.5 dB or more there (Known limits). They scale the last 64 tokens rather than 256, since
every remainder up to 255 tokens includes those: scaling 256 put a correct flash-style row's largest element of
`grad_sinks`, a sum over every query, at 0.89 of its `k = 8` bound on a fresh `_hardtail` draw (47 x 8191, seed
8480020), and scaling 64 at most 0.60 on the 2026-12-10 recalibration fix-up's 56 fresh `_hardtail` draws below (0.59 on
that one; at most 0.34 on the bias-floor fix-up's four). Kernels that tile each sequence leave out `seq_len mod B`
tokens of every sequence at once; the largest case whose both draws reject that drop, for each output alone:

| B | `grad_hidden_states` | `grad_q_proj_weight` | `grad_k_proj_weight` | `grad_v_proj_weight` | `grad_o_proj_weight` | `_hardtail` cases reject |
| ---: | --- | --- | --- | --- | --- | --- |
| 4 | 41 x 487 | 41 x 487 | none | none | 29 x 2763 | o |
| 8 | 41 x 487 | 41 x 487 | none | 2 x 255 | 29 x 2763 | hidden states, q, o |
| 16 | 41 x 487 | 29 x 2763 | 3 x 143 | 2 x 255 | 29 x 2763 | hidden states, q, o |
| 32 | 41 x 487 | 29 x 2763 | 3 x 208 | 1 x 767 | 29 x 2763 | hidden states, q, o |
| 64 | 41 x 487 | 29 x 2763 | 41 x 487 | 41 x 487 | 29 x 2763 | hidden states, q, v, o |
| 128 | 32 x 8128 | 32 x 8128 | 41 x 487 | 32 x 8128 | 32 x 8128 | all five |
| 256 | 32 x 8128 | 32 x 8128 | 32 x 8128 | 32 x 8128 | 32 x 8128 | all five |

## Known limits

- `grad_hidden_states`, `grad_q_proj_weight`, `grad_k_proj_weight`, `grad_v_proj_weight` and `grad_o_proj_weight` are
  checked as wholes (`sqnr`, Comparison override), so an error confined to a small part of one passes when that part
  holds less of the output's energy than its floor allows (0.1% at 30 dB, about 0.25% at 26 dB and 0.05% at 33 dB). On
  the scored draws zeroing one token row of `grad_hidden_states` fails its floor for at most 378 of a draw's rows (none
  on some draws), and at 48 x 8192 its last 440 to 473 token rows left zero pass (5 or 6 at the `_hardtail` cases); one
  row zeroed alone fails only for 3 to 42 of the 4096 rows of `grad_q_proj_weight`, 24 to 159 of the 512 of
  `grad_k_proj_weight` (184 to 440 at its earlier 30 dB floor), 282 to 511 of the 512 of `grad_v_proj_weight` and at
  most 11 of the 2880 of `grad_o_proj_weight` (none on some draws), and one column for 13 to 31, 14 to 32 (141 to 189 at
  30 dB), 28 to 453 and at most 229 of their 2880, 2880, 2880 and 4096. Rows that the inputs make small hold little of
  the energy: the 3 marker heads' 192 rows of `grad_q_proj_weight` hold 0.19% to 6.75% of it, and the head whose 64 rows
  hold the least between 3.3e-6 and 3.8e-3 of it, so a defect confined to the marker heads' one-hot rows or to a head
  whose sink takes nearly all of its mass passes unless it is large. `sqnr` has no bias test: the reference rounded
  toward zero instead of to nearest reads 47.1 to 48.6 dB on these five outputs, above every floor. Until the 2026-12-10
  recalibration fix-up these outputs had element-wise bounds relative to the baseline, which caught such errors in any
  row but failed correct implementations on fresh draws (Comparison override).
- A dropped partial block of the token axis (Comparison override) passes where no case holds a large enough remainder at
  a size the floor sees. Left out of one output alone, the batch's last `n mod B` tokens pass every scored draw from the
  following sizes on: for B = 4 from 768 tokens in `grad_hidden_states`, 772 in `grad_q_proj_weight` and 2052 in
  `grad_o_proj_weight`, and at every size in `grad_k_proj_weight` and `grad_v_proj_weight`; for B = 8 from 768, 772 and
  4096 tokens in the first three, at every size in `grad_k_proj_weight` and from 768 in `grad_v_proj_weight` (one draw
  each of 1 x 239, 2 x 255 and 1 x 767 rejects it there); for B = 16 from 4096, 8189 and 8192 tokens in the first three,
  at every size in `grad_k_proj_weight` and from 768 in `grad_v_proj_weight`; for B = 32 and 64 from 511 and 4094 and
  from 2041 and 80128 tokens in the key and value projections' gradients only; and for B = 128 from 12280 tokens in
  `grad_k_proj_weight` up to the `_hardtail` cases (48 x 8191 rejects it on both draws, 47 x 8191 on one). The
  `grad_k_proj_weight` figures are at its 26 dB floor (at the earlier 30 dB: from 511 tokens for B = 16, 768 for B = 32
  and 8189 for B = 64, the `_hardtail` cases rejecting B = 128 on all four draws). The largest case that is not a
  multiple of 16, 47 x 8191, ends in a 1-token remainder, which reads 32.1 dB or more in every output even at 16 times
  the gradient, and the `_hardtail` cases' 16- and 17-token remainders read 35.5 dB or more in the key and value
  projections' gradients. Each sequence's last `seq_len mod B` tokens left out pass every scored draw at every size for
  B = 4 in `grad_k_proj_weight` and `grad_v_proj_weight` and for B = 8 in `grad_k_proj_weight`, and from the following
  sizes on: for B = 4 from 19968 tokens in `grad_hidden_states` and `grad_q_proj_weight`, for B = 8 from 768 tokens in
  `grad_v_proj_weight`, for B = 16 from 430 and 1201 tokens in `grad_k_proj_weight` and `grad_v_proj_weight`, and for
  B = 32 from 625 tokens in `grad_k_proj_weight`; for B = 32 one draw of a `_hardtail` case rejects it in
  `grad_v_proj_weight`, and every other output and B has a `_hardtail` case whose both draws do. Gated by sequence
  length instead, these drops pass from length 768 on for B = 4 in `grad_hidden_states` and `grad_q_proj_weight`, at
  every length for B = 8 and from 144 and 256 for B = 16 and 32 in `grad_k_proj_weight`, and from 768 for B = 8 and 16
  in `grad_v_proj_weight` (at `grad_k_proj_weight`'s earlier 30 dB floor: from 511 tokens and length 256 for B = 8, 1201
  tokens and length 301 for B = 16, and one `_hardtail` draw rejecting B = 32). ("Pass" here means that no scored draw
  from that size on rejects the drop.) Partial blocks in the interior of the token axis are not tested.
- The key and value gradients of a sequence's last keys come from few queries and are small, and without a per-row bound
  a kernel that drops them passes many draws: dropping the keys past each sequence's last full tile of 16 rows fails 19
  of the 50 case-draws with such a tail (7 of them only through `grad_v_proj_bias`; none with a tail of 3 rows or fewer,
  and at 1000 tokens and more only some with 7 to 15: 1 x 4093, 1 x 4095, 1 x 6911, 1 x 8191, 2 x 4094, 2 x 1020,
  5 x 1000, 9 x 5575 and 29 x 2763 pass on some or both draws; 23 under the bounds before the 2026-12-10 bias-floor
  fix-up), and past the last full tile of 128 rows 40 of 56 (every one with a tail of 4 rows or more). Under the earlier
  element-wise bounds they failed 32 and 38 of the 78 case-draws up to 131072 tokens of the cases before the 2026-12-10
  recalibration fix-up.
- Rounding-level variants pass, as the eager module's own error sets the floors: accumulating dV in bfloat16 over the
  query blocks and rounding the softmax backward's row sum `D = rowsum(dO * O)` to bfloat16 pass every case measured
  (the latter failed 39 of the 78 case-draws up to 131072 tokens under the earlier element-wise bounds), and so do fp8
  (e4m3) weight-gradient GEMMs (both operands quantized from the flash-style row's bfloat16 ones, the per-token query,
  key or value gradients after the rotary gradient with the hidden states, per tensor or per 1 x 128 tile along the
  tokens, float32 accumulation, rounded once) for `grad_q_proj_weight`, on every scored draw at 26.98 to 28.95 dB
  against its 26 dB floor, which the correct implementations' 27.267 dB minimum keeps from rising, and for
  `grad_k_proj_weight`, at 27.83 to 29.30 dB against the 26 dB floor of the 2026-12-10 bias-floor fix-up (they failed
  every scored draw at the earlier 30 dB), which the module's 29.758 dB keeps from rising; per 128-token tile for
  `grad_v_proj_weight` 3 of the 100 pass (29.61 to 35.56 dB against 33), while per tensor for `grad_v_proj_weight`
  (27.85 to 30.00 dB) and for `grad_o_proj_weight` (`grad_out` with the bfloat16 attention output: 28.04 to 28.81 dB
  against 30) they fail every scored draw.
- Staging the gradients in float16 passes once a fixed prescale lifts `grad_out` out of float16's subnormal range:
  `grad_out` and the attention-output gradient `dO`, each times `s`, rounded to float16 and divided by `s`, pass every
  case for `s` from 2^8 to 2^24 (at `s` = 2^4, `grad_o_proj_bias` fails 1 of 90 case-draws; at `s` = 1 every one fails,
  through `grad_v_proj_bias` and `grad_o_proj_bias`). Every draw's `grad_out` has the one magnitude 2^-20, and the
  gradients span fewer binades than float16, so no case closes this window.
- The marker heads' rows past 88.7 are one-hot (the next logit is at least 79 lower), so their probability gradients
  cancel to rounding noise in every implementation, and a kernel that clamps logits far above a row's others passes
  them; a softmax recomputed without the maximum subtracted does not. The tempered first marker (see Inputs) keeps each
  sequence's first queries out of that regime, but 60.4% to 64.7% of the marker heads' rows are in it (at 4093 tokens
  and 4 x 2048).
- `grad_q_proj_bias` and `grad_k_proj_bias` are checked as whole vectors (`sqnr`, 0.63% and 0.16% of the vector's energy
  at their 22 and 28 dB floors): a wrong element, or a handful of them, passes unless one holds that much of the energy,
  which only 1 to 22 (median 8) of the 4096 `grad_q_proj_bias` elements and 77 to 139 (median 103) of the 512
  `grad_k_proj_bias` elements do in a scored draw (14 to 91, median 58, of `grad_q_proj_bias`'s at its earlier 26 dB
  floor). A bias gradient's defect that spreads over many elements, or a wrong query or key gradient, which also enters
  `grad_hidden_states` and the weight gradients, fails. `grad_q_proj_bias`'s 22 dB floor, the 2026-12-10 bias-floor
  fix-up's, also passes a sum of the flash-style row's query gradients quantized to fp8 (e4m3, per tensor or per 1 x 128
  tile along the tokens, as for an fp8 weight-gradient GEMM) on every scored draw, at 27.99 to 32.90 dB (it passed the
  earlier 26 dB too; the same sum of the key gradients fails `grad_k_proj_bias`'s 28 dB on 99 and 78 of the 100 draws),
  and the token axis's dropped remainders left out of `grad_q_proj_bias` alone, measured as for the five `sqnr`
  gradients (Comparison override): the batch's last `n mod B` tokens pass every scored draw from 388 tokens on for B = 4
  and from 768 for B = 8 and 16 (both draws of the `_hardtail` case 48 x 8191 reject them for B = 32 to 256), and each
  sequence's last `seq_len mod B` tokens from 6193 tokens and length 256 on for B = 4 and from 19968 tokens and length
  768 for B = 8 (both draws of 48 x 8191 reject them for B = 16 to 256).
- Uniform scale errors pass, as the eager module's own error sets the bounds: the reference times 1 + e, rounded to
  bfloat16, passes every scored draw at both signs for |e| up to 3% on `grad_hidden_states` and `grad_o_proj_weight`, 5%
  on `grad_q_proj_weight` and `grad_k_proj_weight` and 2% on `grad_v_proj_weight`, and fails every one from 3.5%, 6.25%,
  5.5% and 2.5% (|e| measured at 0.2%, 0.4%, 0.6%, 0.8%, 1%, 1.25%, 1.5%, 2%, 2.5%, 3%, 3.5%, 4%, 5% and 6.25%, and for
  `grad_k_proj_weight` also 4.5%, 5.5%, 6%, 7% and 8%: at its 30 dB floor before the 2026-12-10 bias-floor fix-up it
  passed up to 3% and failed from 3.5%); on both draws of ten cases from 1 x 128 to 16 x 8192 (1 x 128, 3 x 129,
  48 x 128, 1 x 512, 5 x 1000, 1 x 2048, 1 x 4093, 4 x 2048, 1 x 8192 and 16 x 8192) it passes at both signs for |e| up
  to 7.5% on `grad_q_proj_bias` (also 7% and 7.5% measured; up to 7.5% on every scored draw, and 8% fails every scored
  draw at one sign or both: at its earlier 26 dB floor 4%), 3% on `grad_k_proj_bias`, 0.6% on `grad_v_proj_bias`
  (`k = 7`, as at the earlier `k = 6`), 0.2% on `grad_o_proj_bias` and 1.25% on `grad_sinks`, and on some of those
  draws, at one sign at least, up to 8%, 4%, 1%, 0.2% and 4%. A scale error of 16 roundings (6.25%) fails every output
  but `grad_q_proj_bias` on every one of those draws.
- Every sequence starts at position 0, and the rotary tables are always the model's (YaRN, scaled by 1.3466): they are a
  function of `seq_len`, so no draw or case varies them. An implementation that computes the tables itself (or caches
  them by length) instead of reading `cos` and `sin`, or reads them at a constant offset (rotary logits depend only on
  the distance), passes here but is wrong for other tables or offset positions, which this task does not cover.
- Sequences of at most 128 tokens attend to every earlier key, so a window of 129 keys or none is checked only by the
  cases with longer sequences (it passes both draws of 3 x 129 and 2 x 129 and one of 1 x 129, 1 x 130 and 48 x 129, and
  fails every other draw longer than 128 tokens), and a window of 127 keys, which keeps the last query of a 128-token
  sequence from its first key, fails one draw of 48 x 128 (through `grad_sinks` alone; the other failed it through
  `grad_k_proj_weight` alone at that output's earlier 30 dB floor) but passes the other, both of 1 x 128 and one of
  2 x 128 (and both of 2 x 129 and one of 3 x 129, 48 x 129 and 1 x 130; it fails every other scored draw). Window
  errors at the edges of 64-token tiles (the first and last query of each query tile with one key too many or too few,
  or the first and last key of each key tile reached by one query too many or too few in dK and dV alone) fail every
  scored draw with sequences of 255 tokens or more but one of 4 x 300 and, with one key too many at the query tiles'
  edges, one of 1 x 1536, which failed it through `grad_k_proj_weight` alone at that output's earlier 30 dB floor, and
  pass some draws of shorter sequences (Comparison override); at tiles of 128 tokens or more they were not measured.
- Probability gradients lost past 2^31 elements of a `[batch, heads, seq_len, 128]` buffer fail 48 x 8192 and the
  `_hardtail` cases by 23.6 dB or more, but at 33 x 7944, which passes that size by 65536 elements (the last 512 queries
  of the last head of the last sequence), the loss passes.
- `k_proj_bias` is drawn nonzero although the checkpoint's is zero, so that the term and its gradient are checked.
- The twelve performance cases weigh equally in the score's geometric mean. The baseline's quadratic attention makes
  long sequences far slower than necessary (the floor is 0.56% to 0.57% of its time at 8192-token sequences), so a
  kernel that computes only the window gains most there; at 128 tokens the projections and launches dominate.
