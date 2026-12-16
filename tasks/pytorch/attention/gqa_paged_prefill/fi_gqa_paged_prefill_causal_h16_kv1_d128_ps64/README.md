# gqa_paged_prefill_causal_h16_kv1_d128_ps64 (FlashInfer Trace)

Batched Grouped Query Attention prefill with a paged KV cache (page_size=64). Causal mask applied. From Qwen3 235B A22B
at TP=4. 16 q-heads, 1 kv-heads, head_dim=128. Sequence b has the query rows qo_indptr[b]:qo_indptr[b+1] and kv_len[b]
keys: the tokens of pages kv_indices[kv_indptr[b]:kv_indptr[b+1]], every page full except the last, which holds
kv_last_page_len[b] tokens (all page_size without that input). Row i of the sequence sees key j when
j < i + 1 + kv_len[b] - q_len[b] (causal, aligned to the last key); query head h uses KV head
h // (num_qo_heads // num_kv_heads), output = softmax(sm_scale * q . K^T) . V, computed in float32 with the output
rounded to bfloat16; lse is the base-2 log-sum-exp of the scaled logits. max_qo_len and max_kv_len are not in the
FlashInfer definition: they are the batch's largest query and KV lengths, given on the host as flash-attn's varlen API
(max_seqlen_q, max_seqlen_k) and FlashInfer's plan() have them.

## Census origin

- Census record: subset `fi`, definition `gqa_paged_prefill_causal_h16_kv1_d128_ps64`.
- Imported from `flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c` (`definitions/gqa_paged/gqa_paged_prefill_causal_h16_kv1_d128_ps64.json`, Apache-2.0).
- The definition's model tags: qwen3-235b.

## Interface

Operator: `gqa_paged_prefill`. The task adds two int32 scalars to the definition's inputs, `max_qo_len` and
`max_kv_len`: the batch's largest query and KV lengths. A graph-captured kernel needs them to size its work without
reading the tables back. Each case sets them; the reference checks them. The reference and the baseline give rows
outside every sequence `output` 0 and `lse` -inf.

## Reference

The definition's reference in float64 (`torch.float32` and `torch.bfloat16` become `torch.float64`, floating inputs are
promoted), so `output` and `lse` are unrounded.

## Baseline

The definition's reference loops over sequences on the host, which a captured graph cannot replay, so the baseline
(`baseline/kernel.py`, PyTorch) computes the same float32 math over tiles of one sequence's query rows, each against
that sequence's keys padded to `max_kv_len`. On the published cases the padding costs at most 2.63x the reference's
per-sequence products.

## Workloads

`workloads.json` holds 32 cases, all of them correctness cases, 16 of them also timed.

- 20 cases are the published workloads, one per distinct axes, each naming its workload UUID in `source`. The 16 timed
  cases are all published ones, spread evenly on a log scale of the product of their axes, keeping both ends.
- In every published case `qo_indptr` equals `kv_indptr`, both start at 0 and end at `total_q`, which equals
  `num_kv_indices`, and every sequence's `kv_last_page_len` is 1, so a sequence of q queries has 64 (q - 1) + 1 keys.
  Each table's page ids are one ascending run. Sequences hold 1 to 340 queries, batches 1 to 15 sequences, and
  `sm_scale` is 0.0883883461356163 (1/sqrt(128) in float32).
- 12 correctness-only cases were added. Each says so in its `source`, which lists its sequences' query lengths, page
  counts, last-page lengths and key lengths. No sequence has fewer keys than queries; their last pages hold 1 to 64
  tokens, full pages included; some sequences are fresh prefill (as many keys as queries), the others have cached
  prefixes, and some have no queries (some of those no pages either).
- Other `sm_scale` values: 0.1767766922712326 in `n9_q407_k28_p100`; 8.0 in `n6_q868_k166_p400`, so that logits pass
  float32 `exp`'s range and row maxima spread over hundreds; -8.0 in `n6_q436_k63_p200`, so that a row's largest logit
  comes from its smallest q.k; 2^121 in `n9_q11_k7_p16` over sequences of 1 to 5 keys, so that every logit of some rows
  lies below -1e37; 0.0 in `n4_q44_k4_p10`, a uniform softmax over each row's visible keys; 0.125 in
  `n16_q425_k59_p123` and `n4_q251_k210_p64`.
- Sizes: `n12_q538_k513_p1413` and `n3_q7_k512_p612` hold sequences of every power of two from 16 to 32768 keys;
  `n2_q969_k969_p6284` holds one fresh sequence of 969 queries against 62016 keys, the longest the interface allows,
  with `total_q`, `num_kv_indices` and `num_pages` at their maxima; `n16_q425_k59_p123` holds 15 sequences
  (`len_indptr` at its maximum), one of 400 queries against 2519 keys among short ones of 0 to 4 queries.
- Tables: `n7_q159_k14_p40` draws its 6 sequences' order per seed, so that its tables differ between draws;
  `n6_q121_k16_p30` has rows and page entries outside every sequence (`qo_indptr` starts at 3 and ends 5 rows short of
  `total_q`, `kv_indptr` starts at 2 and ends 3 entries short of `num_kv_indices`); `n4_q251_k210_p64` lists more page
  entries than the cache has pages.

## Inputs

Queries, keys and values are standard normal. `inputs.py` builds the int32 tables. For a published case `RECORDED`
reproduces the workload's recorded `qo_indptr`, `kv_indptr`, `kv_last_page_len` and `kv_indices` exactly. For an added
case `ADDED` gives `qo_indptr`, `kv_indptr` and `kv_last_page_len` (for `n7_q159_k14_p40` the sequences, whose order is
drawn per seed), and the page ids are drawn after the queries, keys and values: distinct and in random order, except in
`n4_q251_k210_p64`, which lists 210 entries over 64 cache pages and so draws them with repeats. `kv_last_page_len` has
`len_indptr` entries; the one past the last sequence is 0.

## Comparison

`output` uses the default `baseline_relative` bound (`k: 2`, no violations). `lse` uses `sqnr` with `min_db: 110`,
against the reference rounded to float32.

An element-wise bound relative to the baseline's own error does not fit `lse`: the baseline's error can be nearly zero
where a correct float32 kernel's is not. With `sm_scale` 0.0, for example, every head of a row has the same `lse`, log2
of the row's visible key count, which the baseline's float32 `log` meets nearly exactly, and correct float32 kernels
exceed a bound scaled by that error.
