# Attention block of Llama 3.1 8B, backward (bf16, hidden 4096, 32 query heads, 8 key/value heads of 128, llama3 RoPE)

## Census origin

- Subset `model`; models `llama_3_1_8b` (`meta-llama/Llama-3.1-8B-Instruct` at revision
  `0e9e39f249a16976918f6564b8830bc894c89659`) and `llama_3_2_11b_vision` (`meta-llama/Llama-3.2-11B-Vision-Instruct` at
  revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`, its `text_config`); phase train; direction backward.
- Block: `LlamaAttention` (`model.layers.*.self_attn`, `src/transformers/models/llama/modeling_llama.py` lines 205-271
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`); Llama 3.2 11B Vision's 32 self-attention
  layers hold `MllamaTextSelfAttention` (`src/transformers/models/mllama/modeling_mllama.py` lines 511-574), the same
  function with the same constants. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the 32
  blocks 16.9% of each model's training floor, 65% of it in the backward.
- Configuration: `hidden_size` 4096, 32 query and 8 key/value heads of 128, no attention bias, `rope_theta` 5e5 with
  `llama3` rope scaling (factor 8, low and high frequency factors 1 and 4, 8192 original positions).

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 4096]
```

Inputs: the forward's, `hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary
tables, equal halves, shared by the batch); `q_proj_weight` `[4096, 4096]`, `k_proj_weight` and `v_proj_weight`
`[1024, 4096]`, `o_proj_weight` `[4096, 4096]`; and `grad_out` `[batch, seq_len, 4096]`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the four
weights, `grad_<name>` in each tensor's shape (weight gradients summed over the batch). Every tensor is bfloat16;
nothing is mutated. Nothing the forward saved is given: an implementation recomputes what it needs.

## Reference

`reference.py` follows `LlamaAttention.forward` (lines 233-271 of the file and commit above) and runs
`torch.autograd.grad` through its float64 forward, one sequence at a time; nothing is rounded. Check: on this task's
draws for seeds 11 and 12 of 1 x 128, 3 x 129, 7 x 131, 2 x 300, 1 x 2048 and 2 x 1218, Transformers' `LlamaAttention`
and `MllamaTextSelfAttention` (float64, eager attention, causal mask, `torch.autograd.grad`) matched all five
gradients to at most 4.8e-15 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `LlamaAttention.forward` (lines 233-271) with the default "sdpa" attention and its helpers
(`rotate_half`, lines 119-123; `apply_rotary_pos_emb`, lines 126-149; `sdpa_attention_forward`,
`src/transformers/integrations/sdpa_attention.py` lines 94-197) and takes the backward with `torch.autograd.grad`
through them; the output projection's gradients are written out as autograd computes them, without its forward
output. No production kernel computes this block's backward with its
projections and rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.**
It equalled autograd through the bfloat16 Transformers modules ("sdpa") bitwise on both scored draws of 1 x 128,
3 x 129, 7 x 131, 2 x 255, 1 x 4093 and 4 x 2048, and repeated runs are bitwise equal. Against the reference
rounded to bfloat16 its SQNR on the scored draws is 35.5 to 43.2 dB over the five gradients.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.382 | 1.78 | 3.44 | 8.01 | 5.63 | 4.23 | 0.694 | 23.6 | 29.0 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to
32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024),
8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases cover lengths and token counts at
every residue modulo 16 below 3125 tokens, residues modulo 4 of the token count from 1024 up, one-token tails past
128, 256 and 4096, tails of 15 to 255 tokens past tiles of 16 to 256 (2 x 255), lengths 31 past a multiple of 2048,
odd batches of short, mid-length and long sequences, logits of two sequences past 2^31 elements (2 x 5793), odd
multiples of 32 to 2048 tokens in [4096, 8192) and of 256, 1024 and 2048 above 32768, token counts 3, 7, 15, 31 and 63
past a multiple of 4 to 64, and both axes at their maximum (8 x 8192). In two `_hardtail` cases, 7 x 8185 and
8 x 8191, the batch's last 64 tokens carry 16 times the output gradient. The largest timed case has 32768 tokens, the
largest checked one 65536.

## Inputs

All drawn by `inputs.py`; every scale is synthetic (the checkpoint's license keeps its weights out of the Census).

- `hidden_states` (the input RMS norm's output): normal with channel scales `exp(0.25 z)` and 4 outlier channels at 8
  times the median scale on 1 in 32 tokens, plus a context part drifting along the sequence (moving averages over 16,
  128 and 1024 tokens), times 0.8, plus 6 along a direction `u` in every token (the residual stream's mean).
- Weights: normal with standard deviation 0.02 (`initializer_range`); each key/value head and its query heads read
  one context scale, so queries prefer recent keys to different degrees. Three channels of the 8 lowest-frequency
  rotary pairs carry a per-head logit shift (uniform on [-10, -6]), a sink (the first token of each sequence, on 16
  channels, with a small value; 4 query heads read it strongly) and two marker tokens per sequence past its first 64
  keys (the first sequence's in its second half), with small values, whose keys 4 marker query heads read on the
  sequence's last token and on a random 1/32 of the tokens after both markers.
- On the scored draws (logits in float64 from the inputs, every row of every head): the largest logit per draw is
  198.2 to 225.7, in a marker head; 0.0045% to 0.391% of a draw's (head, query) rows have a logit past 88.7 (where
  `exp` overflows float32), all in the marker heads, with the second marker's logit 6.50 to 11.91 below the top one;
  every other row's largest logit is at most 21.43, and the rows' maxima reach down to -12.7.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient without loss scaling) or, by a fair
  coin that is the generator's last draw, 2^-8 (a token-sum loss's; 43 of the 106 scored draws). In cases whose id ends in `_hardtail` (keyed on that suffix) the batch's last 64 tokens' rows are 16 times
  larger.

## Comparison

The baseline rounds to bfloat16 at every step; a correct implementation that rounds elsewhere (eager attention with
bfloat16 logits, a flash-attention backward with float32 logits) errs as much at other elements, so every output
departs from the default (`baseline_relative`, `k: 2`, no violations):

- `grad_hidden_states` and `grad_k_proj_weight`: `baseline_relative` with `k: 8` and `max_violation_fraction`
  1.15e-5 and 1.53e-5: at single elements, most at the shortest sequences, such an implementation can exceed eight
  times the baseline's error. The fractions admit floor(fraction x elements) elements, each within 16 bounds: 6 of
  `grad_hidden_states` at 1 x 128 and 3087 (under one token row) at 8 x 8192, 64 of `grad_k_proj_weight` in every case.
- `grad_q_proj_weight`: `sqnr` with `min_db: 31`. Where a row puts nearly all its weight on the sink, the query
  gradient is the small difference `dP - D`, so each implementation's error there is its own rounding sample, several
  times the baseline's, and a bound relative to the baseline's error fails whole rows.
- `grad_v_proj_weight`: `sqnr` with `min_db: 36.5`. The sink's value gradient sums every query's weight on it, so the
  columns at the sink's 16 channels hold one term, that gradient times the sink's hidden state, whose rounding is one
  sample per implementation: there correct implementations exceed eight times the baseline's error at many elements.
- `grad_o_proj_weight`: `sqnr` with `min_db: 36`. Logits rounded to bfloat16 (eager attention) can move one token's
  attention output in one head by much more than a rounding, and this gradient carries that token's term across the
  head's 128 columns: there a bound relative to the baseline's error fails them.

Each `sqnr` floor (against the reference rounded to bfloat16) is 3 dB or more below the least accurate correct
implementation measured, the eager module, over the scored draws and 14424 others.
