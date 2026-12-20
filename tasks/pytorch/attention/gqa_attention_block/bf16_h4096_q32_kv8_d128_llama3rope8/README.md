# Attention block of Llama 3.1 8B, forward (bf16, hidden 4096, 32 query heads, 8 key/value heads of 128, llama3 RoPE)

## Census origin

- Subset `model`; models `llama_3_1_8b` (`meta-llama/Llama-3.1-8B-Instruct` at revision
  `0e9e39f249a16976918f6564b8830bc894c89659`) and `llama_3_2_11b_vision` (`meta-llama/Llama-3.2-11B-Vision-Instruct` at
  revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`, its `text_config`); phase train; direction forward.
- Block: `LlamaAttention` (`model.layers.*.self_attn`, `src/transformers/models/llama/modeling_llama.py` lines 205-271
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`); Llama 3.2 11B Vision's 32 self-attention
  layers hold `MllamaTextSelfAttention` (`src/transformers/models/mllama/modeling_mllama.py` lines 511-574), the same
  function with the same constants. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the 32 blocks 16.9% of each model's training
  floor, 65% of it in the backward.
- Configuration: `hidden_size` 4096, `num_attention_heads` 32, `num_key_value_heads` 8, `head_dim` 128,
  `attention_bias` false, `rope_theta` 5e5 with `rope_scaling` of type `llama3` (factor 8, `low_freq_factor` 1,
  `high_freq_factor` 4, `original_max_position_embeddings` 8192).

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 4096]
```

Inputs: `hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 128]`, the model's rotary tables at
positions 0 .. seq_len - 1 (equal halves), shared by the batch; `q_proj_weight` `[4096, 4096]`, `k_proj_weight` and
`v_proj_weight` `[1024, 4096]`, `o_proj_weight` `[4096, 4096]` (no biases). Output: `out` `[batch, seq_len, 4096]`.
Every tensor is bfloat16; nothing is mutated. How a kernel computes the function is free (fused projections, the
rotary embedding in a projection's epilogue, flash attention, any tiling).

## Reference

`reference.py` follows `LlamaAttention.forward` (lines 233-271 of the file and commit above) and computes each sequence
in float64: the projections, the rotary embedding with the given tables, the logits of each block of 1024 queries
against the keys up to its last query, the causal mask, the softmax written out as `exp(x - max) / sum`, the values and
the output projection; nothing is rounded. Check: on draws of this task's generator (seeds 11 and 12 of 1 x 128, 3 x 129,
7 x 131, 2 x 300, 1 x 2048 and 2 x 1218), Transformers' `LlamaAttention` and `MllamaTextSelfAttention` built from the
models' configurations and run in float64 with eager attention and the causal mask matched it to at most 2.4e-15 of
the largest output.

## Baseline

`baseline/kernel.py` ports `LlamaAttention.forward` (lines 233-271) on its training path with the default "sdpa"
attention implementation and the helpers it calls: `rotate_half` (lines 119-123), `apply_rotary_pos_emb` (lines
126-149) and `sdpa_attention_forward` (`src/transformers/integrations/sdpa_attention.py` lines 94-197). No production
kernel computes this block with its projections and rotary embedding, so the port is the baseline: **the score is the
speedup over this PyTorch port.** It rounds where the module rounds: bfloat16 projections, the rotary embedding in
bfloat16, `torch.nn.functional.scaled_dot_product_attention` (causal, grouped-query, PyTorch's flash-attention kernel on
the MI355X) and a bfloat16 output projection. It equalled the bfloat16 Transformers modules (`LlamaAttention` and
`MllamaTextSelfAttention`, attention implementation "sdpa") bitwise on both scored draws of 1 x 128, 3 x 129, 7 x 131,
2 x 255, 1 x 4093 and 4 x 2048, and repeated runs of it are bitwise equal. Against the reference rounded to bfloat16
its SQNR is 41.2 to 42.8 dB on the scored draws.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.126 | 0.424 | 0.893 | 1.90 | 1.17 | 1.11 | 0.237 | 5.30 | 6.96 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (128 is the shortest training sample, 8192 the longest sequence
taken; at most 65536 tokens). Nine performance cases run from 128 to 32768 tokens: 1 x 128, 1 x 2048, the inventory
point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096,
4 x 8192). Correctness-only cases cover lengths and token counts at every residue modulo 16 below 3125 tokens,
residues modulo 4 of the token count in the power-of-two ranges from 1024 up (all four below 16384 tokens), one-token
tails past 128, 256 and 4096 (3 x 129, 1 x 257, 1 x 4097), tails of 15 to 255 tokens past tiles of 16 to 256
(2 x 255), lengths 31 tokens past a multiple of 2048 (2 x 2079, 3 x 6175), odd batches of short, mid-length and long
sequences (7 x 131, 7 x 300, 3 x 693, 5 x 1639, 7 x 2341, 7 x 5881), an odd multiple of every power of two from 16 to
65536 tokens (those of 32 to 2048 above 4096 tokens: 8 x 516, 8 x 520, 6 x 704, 8 x 544, 8 x 576, 5 x 1024,
3 x 2048), two sequences whose `[batch, 32, seq_len, seq_len]` logits pass 2^31 elements (2 x 5793; 1 x 8192 holds
exactly 2^31), lengths one short of the longest (1 x 8191, 8 x 8191) and both axes at their maximum (8 x 8192). The largest timed case has 32768
tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. The checkpoint's license (Llama 3.1 community license) keeps its weights out of the Census:
every scale is synthetic.

- `cos`, `sin`: `LlamaRotaryEmbedding`'s tables with the llama3 scaling, computed in float32 and rounded to bfloat16,
  as the model passes them to every layer.
- `hidden_states`, the input RMS norm's output: normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, normalized to unit mean square; plus a context part of 0.7 times that norm that drifts
  along the sequence (causal moving averages over the last 16, 128 and 1024 tokens of random latent channels, mapped
  into the hidden space), all times 0.8; plus a component of exactly 6 along a random direction `u` in every token (the
  residual stream's mean direction).
- Weights: normal with standard deviation 0.02 (`initializer_range`). Key/value head `h` reads context group `h mod 3`
  through its key rows, and its four query heads read the same group with strengths uniform on [0, 0.2], so queries
  prefer recent keys to different degrees.
- Three channels of the 8 lowest-frequency rotary pairs carry structure: a per-head logit shift (every key reads `u`,
  each query head reads it with the opposite sign, a shift uniform on [-10, -6]); a sink (the first token of every
  sequence lies on 3 massive channels, read by every key head, with a small value; 4 query heads read it strongly);
  and two marker tokens per sequence, past its first 64 keys and in the first sequence past the largest of its first
  64-1024 keys that leaves room and in its second half, whose keys 4 marker query heads read on a fraction of the
  later tokens (the sequence's last token and a random 1/32 of those after both markers).
- On the scored draws (logits in float64 from the inputs, every row of every head): the largest logit per draw is
  194.3 to 214.4, in a marker head; 0.0102% to 0.293% of a draw's (head, query) rows have a logit past 88.7 (where
  `exp` overflows float32), all in the marker heads, with the second marker's logit 8.09 to 10.37 below the top one;
  every other row's largest logit is at most 34.91, and the rows' maxima reach down to -16.1.

## Comparison

`out` uses `baseline_relative` with `k: 8` and `max_violation_fraction: 8e-6` (the default is `k: 2` with no
violations). The baseline's error comes from bfloat16 rounding of the projections and of the rotary embedding before
the attention, which amplifies it, and of SDPA's output and the output projection. A correct implementation that
rounds at other points (Transformers' eager attention, which rounds the logits to bfloat16, or flash-style attention
with float32 logits and bfloat16 probabilities) has an error of the same size at other elements, where it can exceed
twice the baseline's own error, and at single elements, most of all at the shortest sequences, eight times it. The
fraction admits floor(8e-6 x elements) elements past the bound, each within 16 bounds: 4 at 1 x 128 and 2147, about
half a token row, at 8 x 8192.
