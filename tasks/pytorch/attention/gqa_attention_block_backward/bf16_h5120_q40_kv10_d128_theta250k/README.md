# Backward of the attention block of Phi-4 (bf16, hidden 5120, 40 query heads, 10 key/value heads of 128, theta 2.5e5)

## Census origin

- Subset `model`; model `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`); phase train;
  direction backward (the vector-Jacobian product of the block).
- Block: `Phi3Attention` (`model.layers.*.self_attn`, `src/transformers/models/phi3/modeling_phi3.py` lines 189-253 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X,
  batch 1, 4093 tokens) gives the model's 40 such blocks 17.7% of its training floor, 63% of it in the backward.
- Configuration: `hidden_size` 5120, 40 query and 10 key/value heads of 128, `rope_theta` 2.5e5 without scaling over
  all 128 channels, no biases, attention dropout 0. The forward is the `gqa_attention_block` task of the same scenario.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 40 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 10 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 10 heads, 128]
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 5120]
```

Inputs: the forward's, `hidden_states` `[batch, seq_len, 5120]`, `cos`, `sin` `[seq_len, 128]` (the model's rotary
tables, shared by the batch), `q_proj_weight` `[5120, 5120]`, `k_proj_weight` and `v_proj_weight` `[1280, 5120]` (the
row blocks of the module's fused `qkv_proj.weight`), `o_proj_weight` `[5120, 5120]`, and `grad_out`
`[batch, seq_len, 5120]`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the four
weights, `grad_<name>` in each tensor's shape (weight gradients summed over the batch). Every tensor is bfloat16.
Nothing the forward saved is given; how an implementation recomputes and tiles it is free.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `Phi3Attention.forward` (lines 208-253, with
`apply_rotary_pos_emb`, lines 159-186, of the file and commit above), one sequence and one block of 1024 queries at a
time, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on CPU draws of this generator
(1 x 128, 3 x 129, 2 x 143, 2 x 300, two seeds each), Transformers' `Phi3Attention` in float64, SDPA and eager (the
eager softmax's float32 cast promoted to float64), differentiated with `torch.autograd.grad`, matched all five
gradients to at most 1.7e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Phi3Attention.forward` with the default "sdpa" attention and the helpers it calls
(`rotate_half`, `apply_rotary_pos_emb`, `sdpa_attention_forward` of `src/transformers/integrations/sdpa_attention.py`
lines 94-197) and takes the backward with `torch.autograd.grad`, recomputing the forward up to the attention output as
the module does (one bfloat16 product with the weights stacked as `qkv_proj`, bfloat16 rotary embedding, PyTorch's
flash attention); the output projection's two gradients are written out as autograd computes them. No production
kernel computes this block's backward with its projections and rotary embedding, so the port is the baseline: **the
score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.515 | 2.36 | 4.66 | 10.3 | 7.39 | 5.84 | 1.01 | 32.5 | 39.5 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536). `workloads.json` has 52 cases, all checked for
correctness; 9 are also timed, from 128 to 32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens
three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). The correctness-only
cases cover, across single and batched cases, lengths and token counts at every residue modulo 16, one token past a
128-query tile in several sequences (3 x 129), tails of 15 to 255 tokens past tiles of 16 to 256, odd batches of short
sequences, odd multiples of 16 to 16384 tokens, sizes 31 tokens past a multiple of 2048, sequences whose last chunk of
512, 1024, 2048 or 4096 rows holds 1 to 3 rows (1 x 513, 1 x 1025, 7 x 1026, 4 x 1027, 2 x 2049, 1 x 4097, 1 x 4098,
2 x 4099, 6 x 6145, 3 x 7171), one sequence's `[40, seq_len, seq_len]` logits past 2^31 elements, both axes at their
maximum (8 x 8192, the largest checked case), and two `_hardtail` cases, 7 x 8191 (the largest token count not a
multiple of 4) and 8 x 8191 (a partial last block of every width from 16 to 256), whose batch's last tokens carry a
larger gradient (Inputs).

## Inputs

All drawn by `inputs.py`, the forward task's generator with `grad_out` added. The projection weights take the trained
checkpoint's per-tensor standard deviations (`microsoft/phi-4` at the pinned revision, MIT; medians over layers 0, 5,
..., 35 and 39: 0.017, 0.022, 0.0175 and 0.018 for q, k, v and o); everything else is synthetic.

- `cos`, `sin`: `Phi3RotaryEmbedding`'s tables, computed in float32 and rounded to bfloat16 as the model does.
- `hidden_states`, the input RMS norm's output: normal, channels scaled by `exp(0.25 z)`, 4 outlier channels spiking
  to 8 times the median scale on 1 in 32 tokens, plus a context part drifting along the sequence (moving averages over
  16, 128 and 1024 tokens), all times 0.8, plus exactly 6 along a random direction `u` in every token. Each key/value
  head and its 4 query heads read one context group, so queries favour the keys of recent tokens.
- Three channels of the 4 lowest-frequency rotation pairs carry structure: a per-head shift of every logit of a row
  (uniform on [-10, -6], through `u`); a sink, the first token of every sequence, on 16 channels, given a logit about
  10 to 13 above the other keys by 4 query heads, its value about a tenth of an ordinary token's; and two marker
  tokens per sequence, the second's key 0.962 times the first's, in the first sequence in its second half and past its
  first B keys (B the largest power of two from 64 with B + 3 <= seq_len), in the others in
  [max(64, min(256, seq_len // 4)), max(seq_len // 2, 80)).
  The top marker's value is about a tenth of an ordinary token's, the second's an ordinary one. In 4 marker query
  heads the last token of every sequence and a random 1 in 32 of the tokens after both markers give the top marker a
  logit far past 88.7 and the second one about 9 below it; other heads read the marker channel at a tenth of their
  weights.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling) or 2^-8 (a token-sum loss's), chosen per draw by a fair coin from the generator, drawn after every other
  input. In cases whose id ends in `_hardtail` (keyed on that suffix; cases added later do not carry it) the batch's
  last 16 tokens' rows are 24 times larger, and those tokens read no marker.
- On the scored draws (logits in float64 from the inputs, every query row): the largest logit per draw is 220.2 to
  239.4, on a marker key; 0.0043% to 0.248% of the (head, query) rows have a logit past 88.7, all in the 4 marker
  heads, with the next logit 6.3 to 11.5 lower; no other row's largest logit passes 30.5, and no other head puts more
  than 0.23 of a row's mass on the markers.

## Comparison

`grad_hidden_states`, `grad_v_proj_weight` and `grad_o_proj_weight` use `baseline_relative` with `k` 8 and violation
fractions 5e-6, 2.9e-5 and 3e-6 (at most 3 to 1677, 190 and 78 elements, each within 16 times the bound);
`grad_q_proj_weight` and `grad_k_proj_weight` use `sqnr` with `min_db` 31.0 and 31.5 against the reference rounded to
bfloat16. The default is `baseline_relative`, `k` 2, no violations.

- The baseline rounds to bfloat16 at every step. A correct implementation that rounds at other points (Transformers'
  eager attention with its bfloat16 logits and probabilities, a flash-style kernel with a float32 softmax) errs by as
  much at other elements and at single elements by several times the baseline's own error. Each fraction stays below a
  row and a column of its output.
- `grad_q_proj_weight`: the 4 sink heads put most of a short row's mass on the sink, so their query gradients are a
  small difference `dP - D`, and their rows of the output hold an independent rounding sample per correct
  implementation, over whole rows several times the baseline's own error.
- `grad_k_proj_weight`: the sink's key gradient is a small difference of large terms, and the output's columns at the
  sink's 16 channels hold one rounding sample of it per implementation; a correct kernel that takes FlashAttention-2's
  `D = rowsum(dO * O)` from its own bfloat16 output puts whole columns past an element-wise bound.
- Each `sqnr` floor is 3 dB below the lowest SQNR measured for correct implementations that round at other points; the
  baseline's own is 34.6 to 37.4 dB (`grad_q_proj_weight`) and 35.1 to 37.6 dB (`grad_k_proj_weight`) on the scored
  draws.
