# Ragged paged decode attention, Qwen3-Coder-480B TP4: 24 query / 2 KV heads, head size 128, FP8 KV cache, one-token pages

One decode step of Qwen3-Coder-480B-A35B-Instruct-FP8's attention at tensor parallel 4 on MI355X: single-token grouped-query
attention over an FP8 E4M3 token pool addressed by ragged (CSR) page lists. For each sequence `s`
and query head `h`,

```text
out[s, h] = softmax(scale * q[s, h] . K_s^T) . V_s
```

where the tokens of sequence `s`, in order, live in the pool slots
`kv_indices[kv_indptr[s] : kv_indptr[s + 1]]`, `K_s` and `V_s` are the FP8 keys and values of those
slots times `k_scale` and `v_scale`, each KV head serves 12 query heads and the result is rounded
to bfloat16.

## Production origin

SGLang v0.5.18's AITER attention backend (`python/sglang/srt/layers/attention/aiter_backend.py`,
`AiterAttnBackend.forward_decode`) decodes Qwen3-Coder-480B with AITER's `paged_attention_ragged`
(`csrc/cpp_itfs/pa/pa_ragged.py`). It passes the token pool viewed as one-token pages
(`k_cache.view(-1, 1, kv_heads, head_dim)`, NHD layout, `block_size` 1), the per-request token
slots as `kv_indices` with `kv_indptr` offsets, `kv_cache_dtype` `"fp8_e4m3"` with the backend's
unit `k_scale` and `v_scale`, a partition size of 256 and the partition count of the server's
context length (262144 tokens, 1024 partitions) for every batch.

## Interface and layouts

- `query[num_seqs, 24, 128]`: one decode token per sequence, bfloat16.
- `key_cache[num_slots, 2, 128]`, `value_cache[num_slots, 2, 128]`: the FP8 E4M3 token pool,
  `num_slots = num_seqs * 11264 + 32`.
- `kv_indptr[num_seqs + 1]`: CSR offsets; sequence `s` has `kv_indptr[s + 1] - kv_indptr[s]` tokens.
- `kv_indices[num_seqs * 11264]`: the pool slot of every token, sequence after sequence, in token
  order. The buffer has room for every sequence at 11264 tokens; entries past `kv_indptr[num_seqs]`
  are 0.
- `k_scale[1]`, `v_scale[1]`: the float32 scales that dequantize the cache. SGLang's backend passes
  1.0; the inputs use 0.5 or 2 for each, with the cache holding the keys and values divided by its
  scale, so a kernel that ignores a scale fails. The kernel's work does not depend on their value.
- `scale`: `128 ** -0.5`. `max_context_len`: the server's context length (262144), with which the
  baseline sizes its partition grid as SGLang does: `ceil(max_context_len / 256)` = 1024
  partitions per sequence for every batch. It is an input: three correctness-only cases use other
  context lengths (11264, 20000 and 65536 tokens; the interface allows 11264 to 262144). The workgroups of partitions past a sequence's end exit
  at once. The `bf16_q8_kv1_d128_p1` scenario of this operator sizes the grid from the batch's
  longest context instead; this scenario keeps SGLang's call, so the timed baseline is what the
  served model runs.

Contexts are between 2817 and 11264 tokens: a fixed set of lengths per batch size, so every draw
does the same work, assigned to the sequences in a random order. The pool is handed out in
allocation pages (32 slots per allocation page; page 0 is the padding page) and a sequence's tokens
fill whole pages. Pages are dealt in random order (`inputs.py`), as in a pool that requests have
been taking pages from and returning them to. Keys are standard normal and values correlated with them,
clipped to +-3 and stored as FP8.

## Workloads

The decode CUDA-graph batches Qwen3-Coder serving ran most (1 to 256 sequences, 11 batch sizes) are all timed; batches of 3 and 100 sequences, two cases with other softmax scales (5 sequences at 0.125 and 256 at 0.2) and three with other server context lengths (11264, 20000 and 65536 tokens) are correctness-only. Every case uses contexts of up to 11264 tokens.

## Baseline

`baseline/kernel.hip` is AITER's HIP ragged paged-attention decode on its FP8 KV-cache path:
`pa_ragged.cuh` and `pa_kernels.cuh` hold the kernels (one workgroup per sequence, 256-token
partition and KV head; the query and the partition's softmax probabilities are converted to FP8
and QK and PV run on FP8 MFMA instructions, then a reduce over the partitions) and `kernel.hip` is
the host code of `pa_ragged.cpp.jinja` rendered for this scenario, with SGLang's argument handling
from `pa_ragged.py`. The kernel files and `pa_compat.h` are those of the
`bf16_q8_kv1_d128_p1` scenario, unchanged: `pa_compat.h` supplies the few definitions the kernel
takes from AITER's and Composable Kernel's include trees, so the baseline needs only HIP. AITER
JIT-compiles one library per partition-loop count; the vendored host code instantiates the reduce
for 1 to 16 loops and selects one at run time (16 for this scenario's 1024 partitions).

The AITER code is MIT-licensed; `baseline/LICENSE.h` holds that license as a comment-only header,
because a HIP implementation directory may contain only sources and headers (the sibling
scenario's file, with its link naming this baseline's AITER revision; the text is the same).
`pa_ragged.cuh` also carries the vLLM team's Apache-2.0 notice.

## Bounds

Default `baseline_relative` against a float64 reference that uses the bfloat16 query and the FP8
cache values as stored. The baseline rounds the query and each partition's softmax probabilities
to FP8 before its matrix products, so it sits about 28 dB (signal to error) from the reference, and
the bound follows the baseline. The scenario covers the long decode contexts the deployment serves
(2817 to 11264 tokens); shorter contexts are outside it.

The scenario covers softmax scales up to 0.2 (the model's is `128 ** -0.5`, about 0.088). Because
the query is rounded to FP8 before the QK product, the baseline's logit error grows with the scale:
measured on MI355X it is at 27.4 dB at scale 0.2, at the framework's 25 dB baseline sanity floor
near 0.3 and at 16 dB at scale 4, so no case can use a larger scale. At scale 0.2 the logits reach
about 12 to 14, which rejects a softmax that skips the maximum subtraction in half precision (exp
overflows above 11.1) but not one in single precision (above 88.7); that is not exercised.
