# Backward of the sliding-window attention block of GPT-OSS-120B (bf16, hidden 2880, 64 query heads, 8 key/value heads of 64, window 128)

The vector-Jacobian product of GPT-OSS-120B's attention block in its sliding-attention layers, `GptOssAttention` in
Hugging Face Transformers, as a training step runs it: no cache, no padding, dropout 0, every sequence attending
causally to itself within a window of 128 keys. The forward is that of the `gqa_attention_block_sinks` task, per
sequence of `seq_len` tokens:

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
`hidden_states` and each of the nine parameters (the four projection weights and biases and the sinks), each bfloat16
in its tensor's shape; the rotary tables get none. The sink is one more logit of each softmax row, without a value:
`grad_sinks[h] = -sum over the batch's queries of P_sink * (dO . O)`, with `P_sink` the sink's probability,
`O = a[p, h]` and `dO` its gradient.

Nothing the forward saved is given: an implementation recomputes what it needs. How is free: fused projections and
their gradients, flash attention over the window with the sink folded into the normalizer, any tiling, any
accumulation order.

## Census origin

- Census record: subset `model`, model `gpt_oss_120b`, phase `train`, direction `backward`, block `GptOssAttention`.
- Model: `openai/gpt-oss-120b` at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`.
- Block: class `GptOssAttention` in a `sliding_attention` layer, with the model's default eager attention:
  `src/transformers/models/gpt_oss/modeling_gpt_oss.py` lines 258-328 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`.
- Operator: `gqa_attention_block_sinks_backward`, introduced by this task.

## Interface

The inputs, in call order, are those of the forward operator followed by `grad_out`:

- `hidden_states` `[batch, seq_len, 2880]`;
- `cos` and `sin` `[seq_len, 32]`, shared by the batch: the model's YaRN rotary tables at positions 0 .. seq_len - 1,
  times the attention scaling `0.1 ln 32 + 1` = 1.3466;
- `q_proj_weight` `[4096, 2880]`, `q_proj_bias` `[4096]`, `k_proj_weight` `[512, 2880]`, `k_proj_bias` `[512]`,
  `v_proj_weight` `[512, 2880]`, `v_proj_bias` `[512]`, `o_proj_weight` `[2880, 4096]`, `o_proj_bias` `[2880]`;
- `sinks` `[64]`, one logit per query head;
- `grad_out` `[batch, seq_len, 2880]`, the gradient of the loss with respect to `out`.

The outputs are `grad_hidden_states` and `grad_<parameter>` for the nine parameters, each in its tensor's shape; a
parameter's gradient is the sum over the whole batch. Every tensor is bfloat16.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of the `gqa_attention_block_sinks` reference,
one sequence at a time, the attention in blocks of 512 queries over the keys their windows reach. The parameter
gradients add up in float64 over the sequences. Nothing is rounded.

## Baseline

`baseline/kernel.py` ports `GptOssAttention.forward` with the eager attention implementation and its helpers from the
Transformers revision above (Apache-2.0), builds the sliding-window mask in `run()` and takes the backward with
`torch.autograd.grad`. Every step runs in bfloat16.

To bound memory the attention runs in chunks whose logits hold at most 2^30 elements (groups of sequences or, from
4096 tokens on, blocks of queries of one sequence), each differentiated right after it runs; their key, value and
sink gradients add up in float32 and are rounded to bfloat16 once. A chunk holds several sequences only when
`seq_len` is a multiple of 64: in the scoring image, batched bfloat16 `torch.matmul` of the logits' shape has
returned wrong values intermittently for 128 or more batch entries at lengths just above a multiple of 64.

No production kernel is vendored. The port computes every query-key logit of a sequence and masks all but the
window's 128, in the forward and again in the backward, so its time grows with `seq_len^2`. Measured (the evaluator's
amortized cold-cache CUDA-graph time, MI355X): 0.60 ms at 1 x 128, 22.4 ms at 1 x 4093, 82.5 ms at 1 x 8192 and
1.31 s at 16 x 8192.

## Workloads

`batch` is 1-48 sequences and `seq_len` 128-8192 tokens: 128 is the shortest training sample, 8192 a deliberate cap
and 48 the forward task's cap. `workloads.json` has 50 cases; all are checked for correctness and 12 are also timed.

- Timed (128 to 131072 tokens): 1 x 128, 1 x 512, 1 x 2048, the Census inventory point 1 x 4093, 1 x 8192, 4 x 2048,
  16 x 512, 48 x 128, 8 x 4096, 48 x 1024, 48 x 2048 and 16 x 8192. Timing stops there, at 1.31 s per baseline call.
- Window edges: 2 x 128 (exactly one window), 1, 2, 3 and 48 x 129 (the first masked key), 1 and 2 x 130, 2 x 255
  and 3 x 257 (tails of a two-window tile).
- Short and odd lengths: 3 x 143, 3 x 200, 4 x 300, 5 x 1000, 2 x 1020, 1 x 2051, 3 x 4093, 2 x 4094, 1 x 4095 and
  1 x 8191. With the window edges, `seq_len` takes every residue modulo 8.
- Odd multiples of each power of two from 16 to 2048 (half a tile at a sequence's end for every tile of 32 to 4096
  rows): 3 x 208, 1 x 1504, 2 x 960, 3 x 384, 2 x 768, 1 x 1536, 2 x 3072 and 1 x 6144.
- Buffers past 2^31 elements: window logits `[tokens, 64 heads, 128 keys]` reach 2^31 elements at 262144 tokens
  (260112 with the sink column): 32 x 8128 stays below, 33 x 7944 and 48 x 8192 (both axis maxima) pass.
- Tail cases: 1 x 239 (15 tokens past a multiple of 16), and 1 x 767, 1 x 6911, 41 x 487, 9 x 5575 and 29 x 2763,
  one token short of a multiple of 256: a partial last block for every power-of-two block up to 256 tokens.
- `_hardtail` cases: 47 x 8191 and 48 x 8191, the largest sizes that are not multiples of 16 and of 32, with a
  scaled tail of `grad_out` (Inputs), so the last tokens weigh in every gradient at the largest sizes.

## Inputs

All drawn by `inputs.py`, which also documents smaller adjustments to the weights; the scales follow the trained
checkpoint's attention parameters.

- `grad_out`, drawn first and independent of the other inputs: normal with standard deviation 2^-20 (9.5e-7, below
  float16's normal range). In the `_hardtail` cases the rows of the batch's last 64 tokens are 16 times larger.
- `hidden_states`, the input RMS norm's output: normal, each channel scaled by `exp(0.5 z)` and 4 random outlier
  channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random
  direction `u` shared by every token. Marker tokens lie almost entirely on 3 random "massive" channels: the first
  at a random position from 32 to 96 of every sequence, then one every 128 to 255 positions (no window holds two).
- Weights: normal with standard deviations 0.016 (`q_proj`), 0.0065 (`k_proj`, before the temperatures below), 0.07
  (`v_proj`) and 0.3 (`o_proj`); biases 0.3, 0.1 (the checkpoint's `k_proj` biases are zero), 0.28 and 0.6; sinks
  normal with mean 1.4 and standard deviation 0.7.
- Some rotary pairs (channel `c` with `c + 32`) are given a role:
  - temperatures: each key/value head's other key rows are scaled by a factor log-uniform on [1, 6];
  - offsets: through pairs 28-31, each query head's bias sets a logit offset, uniform on [-9, 2], of all its keys
    against its sink;
  - edge heads: in 3 random key/value heads, pair 9 adds a term `A cos((128 - d) theta)` of the distance `d` (A from
    4 to 8), largest just past the window's far end;
  - marker heads: in another key/value head, the biases of 3 query heads read the marker keys through pair 27,
    putting a marker key's logit at 100 to 120 (past 88.7, where `exp` overflows float32); a window holding a marker
    gives these heads a one-hot softmax row, whose gradients cancel to rounding noise.

## Comparison

```yaml
compare:
  grad_hidden_states: {bound: sqnr, min_db: 30}
  grad_q_proj_weight: {bound: sqnr, min_db: 30.5}
  grad_q_proj_bias: {bound: sqnr, min_db: 29}
  grad_k_proj_weight: {bound: sqnr, min_db: 29.5}
  grad_k_proj_bias: {bound: sqnr, min_db: 28}
  grad_v_proj_weight: {bound: sqnr, min_db: 33}
  grad_v_proj_bias: {bound: baseline_relative, k: 7}
  grad_o_proj_weight: {bound: sqnr, min_db: 31}
  grad_o_proj_bias: {bound: baseline_relative}
  grad_sinks: {bound: baseline_relative, k: 8}
```

- Default: `baseline_relative` with `k: 2` and no violations.
- `sqnr` (a floor in dB on the whole output) where an element-wise bound relative to the baseline rejects correct
  implementations; elsewhere the default or a larger `k`.

The gradients cancel heavily on these inputs, so the bfloat16 baseline's own error is large and concentrated at
elements where a correct implementation that rounds at other points, such as flash-style attention with float32
logits and softmax, errs differently. Each floor is about 3 dB below the least accurate of the baseline and three
such implementations over the scored draws and 31000 others.
