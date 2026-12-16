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

- Census record: subset `model`, model `gpt_oss_120b`, phase `train`, direction `forward`, block `GptOssAttention`.
- Block: `model.layers.{0, 2, ..., 34}.self_attn` of `openai/gpt-oss-120b` (revision
  `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`), the `sliding_attention` half of its 36 decoder layers: class
  `GptOssAttention`, `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 258-328 of huggingface/transformers
  at `e41087b973a6542ad64f341b68ed8991b0318e22`, with the model's default eager attention.
- This task is the forward; the backward is a separate operator. The `full_attention` layers run the same module
  with `sliding_window` None, which is another function and not this task.
- Operator: `gqa_attention_block_sinks`, introduced by this task; the window is the scenario's `sliding_window` axis.

## Interface

The inputs, in call order, are the block's input and position embeddings as `GptOssModel` passes them and the
module's parameters under their Transformers names with `_` for `.`:

- `hidden_states` `[batch, seq_len, 2880]`;
- `cos` and `sin` `[seq_len, 32]`, shared by the batch: the model's YaRN rotary tables at positions 0 .. seq_len - 1,
  multiplied by the attention scaling `0.1 ln 32 + 1` = 1.3466 and rounded to bfloat16. Channel `c` of a head rotates
  with channel `c + 32`;
- `q_proj_weight` `[4096, 2880]` and `q_proj_bias` `[4096]`, `k_proj_weight` and `v_proj_weight` `[512, 2880]` with
  `k_proj_bias` and `v_proj_bias` `[512]`, `o_proj_weight` `[2880, 4096]` and `o_proj_bias` `[2880]`;
- `sinks` `[64]`, one logit per query head.

The output is `out` `[batch, seq_len, 2880]`; the block's attention weights are not an output.

## Reference

`reference.py` computes the function above in float64, sequence by sequence, with the sink logit appended to every
softmax row and its column dropped from the weighted values. Nothing is rounded. On the task's inputs at 1, 2 x 3,
3 x 129, 5 x 1000 and 4093 tokens, Transformers' `GptOssAttention` run in float64 (eager attention, its softmax
written out as in `reference.py`) matches it to at most 5.3e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `GptOssAttention.forward` with the eager attention implementation and its helpers from the
Transformers revision above (Apache-2.0), and builds the sliding-window mask in `run()`: 0 where a key is visible and
the bfloat16 minimum elsewhere. Every step runs in bfloat16; the logits are a batched matrix product of every query
with every key of its sequence, scaled by 1/8, plus the mask, with the sink appended.

To bound memory the attention runs on groups of sequences, or on blocks of queries of one sequence, whose logits hold
at most 2^30 elements; each row still spans every key of its sequence and the sink, so the arithmetic is upstream's.
A group holds several sequences only when `seq_len` is a multiple of 64: in the scoring image, `torch.matmul` of
bfloat16 batches shaped like the logits has returned wrong values intermittently for 128 or more batch entries at
lengths just above a multiple of 64, such as 129 and 257.

No production kernel is vendored. The port does upstream's quadratic work (every query-key logit of a sequence, all
but the window's 128 masked), so its time grows with `seq_len^2` while the block's necessary work grows with
`seq_len`. Measured (the evaluator's amortized cold-cache CUDA-graph time, MI355X): 0.20 ms at 1 x 128, 11.2 ms at
1 x 4093, 40.4 ms at 1 x 8192 and 640 ms at 16 x 8192.

## Workloads

`batch` is 1-48 sequences and `seq_len` 1-8192 tokens (a deliberate cap, below the model's 131072 positions).
`workloads.json` has 32 cases; all are checked for correctness and 12 are also timed.

- Timed cases span 128 to 131072 tokens: single sequences from 1 x 128 to 1 x 8192 (the Census inventory point
  1 x 4093 among them), 8192 tokens split as 4 x 2048 and 16 x 512, and batches of 8 to 48 sequences up to 16 x 8192.
- Short shapes: one token (both axes at their minimum), batches of one- to three-token sequences, 48 x 33 and
  sequences of 200 and 300 tokens.
- The window's edges: sequences of 127 tokens (one key short of a full window), 128 (exactly one window), 129 and 130
  (the first one and two masked keys), 255 and 257 (tails of a two-window tile).
- Odd lengths: 5 x 1000 and sequences of 4093, 4095 and 8191 tokens (tails of any power-of-two tile).
- Buffers past 2^31 elements: window logits `[tokens, 64 heads, 128 keys]` reach 2^31 elements at 262144 tokens
  (260112 with the sink column), so 32 x 8128 stays below and 33 x 7944 and 48 x 8192 pass; full logits
  `[64 heads, seq_len, seq_len]` of one sequence pass it from 5793 tokens on.

`batch` stops at 48 because of evaluator memory: the correctness check of 48 x 8192 peaks at 195.2 GB allocated on the
MI355X's 288 GiB. Timing stops at 16 x 8192, where the baseline takes 0.64 s per call; larger shapes are
correctness-only.

## Inputs

All drawn by `inputs.py`; the scales follow summary statistics of the trained checkpoint's attention parameters.

- `hidden_states` is the input RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 4 random outlier
  channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random
  direction `u` shared by every token. Marker tokens, at position 0 of every sequence and then every 128 to 255
  positions (so no window holds two), lie almost entirely on 3 random "massive" channels.
- The `q_proj`, `k_proj`, `v_proj` and `o_proj` weights start as normal draws with standard deviations 0.016, 0.0065
  (before the temperatures below), 0.07 and 0.3, their biases with 0.3, 0.1 (the checkpoint's `k_proj` biases are
  zero), 0.28 and 0.6. The sinks are normal with mean 1.4 and standard deviation 0.7.
- The generator gives some rotary pairs (channel `c` with `c + 32`) a role, as trained models do with a few large key
  rows:
  - temperatures: each key/value head's other key rows are scaled by a factor log-uniform on [1, 6];
  - offsets: through pairs 28-31, each query head's bias sets a logit offset, uniform on [-9, 2], of all its keys
    against its sink, so the heads range from ignoring the sink to giving it most of their mass;
  - edge heads: in 3 random key/value heads, pair 9 adds a term `A cos((128 - d) theta)` of the distance `d` (A from
    4 to 8), largest at the window's far end and just past it;
  - marker heads: in another key/value head, the biases of 3 query heads read the marker keys through pair 27 with a
    strength that puts a marker key's logit at 100 to 120 before the queries' other entries in that pair add noise.
- At 4093 tokens and 4 x 2048 this gives logits past 88.7, where `exp` overflows float32, in about 3% of all
  (head, query) rows, with per-draw maximum logits of 157 to 163.

`inputs.py` documents the remaining adjustments to the weights.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 0.000116` (the default is `k: 2` with no
violations). The baseline's error comes from Transformers' eager attention, which rounds to bfloat16 at every step:
the projections and the rotary embedding, the logits, the subtraction of the row maximum and the probabilities. A
correct implementation that rounds at other points, such as flash-style attention with float32 logits and softmax,
has an error of the same size at other elements, where it exceeds twice the baseline's own error, and at single
elements eight times it.
