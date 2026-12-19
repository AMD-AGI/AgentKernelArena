# gqa_paged_prefill_causal_h16_kv2_d128_ps64 (FlashInfer Trace)

## Census origin

- Subset: fi, an import of the FlashInfer Trace definition `gqa_paged_prefill_causal_h16_kv2_d128_ps64`
  (`flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`,
  `definitions/gqa_paged/gqa_paged_prefill_causal_h16_kv2_d128_ps64.json`, Apache-2.0).
- Model and phase, from the definition's tags: Llama 3.1/3.3 70B and Qwen3 32B at tensor parallelism 4, serving
  prefill through `flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper`; forward only.
- Block: batched grouped-query attention prefill over a paged KV cache with a causal mask: 16 query heads,
  2 KV heads, head dimension 128, 64 tokens per page.

## Interface

- Inputs: `q` `[total_q, 16, 128]` bf16; `k_cache` and `v_cache` `[num_pages, 64, 2, 128]` bf16 (read only);
  `qo_indptr`, `kv_indptr` and `kv_last_page_len` `[len_indptr]` int32; `kv_indices` `[num_kv_indices]` int32;
  `sm_scale` float32; `max_qo_len` and `max_kv_len` int32 host scalars.
- Outputs: `output` `[total_q, 16, 128]` bf16 and `lse` `[total_q, 16]` float32. No mutable state.
- Sequence b owns query rows `qo_indptr[b]:qo_indptr[b+1]` and the pages
  `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`, every page full except the last, which holds `kv_last_page_len[b]`
  tokens (1 to 64). Row i of a sequence with q queries and k keys sees key j when `j < i + 1 + k - q` (the mask
  aligned to the last key); query head h reads KV head `h // 8`. `lse` is the base-2 log-sum-exp of the scaled
  logits.
- Domain: `qo_indptr` and `kv_indptr` end at `total_q` and `num_kv_indices` (the definition's constraints), start
  at 0 and never fall; every sequence with queries has at least as many keys as queries; a page id may appear in
  more than one entry of `kv_indices`; every scaled logit `sm_scale * q . k` of a row against a key of its
  sequence lies within ±2.35e38, where `lse` is finite in float32 (`inputs.py` enforces it); every element of
  `k_cache` and `v_cache` is finite, slots no sequence uses included.
- `max_qo_len` and `max_kv_len` (not in the definition) are the batch's largest query and key counts, on the host
  as FlashInfer's `plan()` has them, so a captured kernel can size its grid without reading the tables.
- Axes: `len_indptr` 2 to 32, `total_q` 1 to 9796, `num_kv_indices` 1 to 9796, `num_pages` 1 to 14400.

## Reference

- `reference.py` is the definition's `reference` field with `torch.float32` and `torch.bfloat16` replaced by
  `torch.float64` and the floating inputs promoted, so `output` and `lse` come back unrounded: per sequence, the
  masked softmax (written as `exp(logits - max) / sum`) and base-2 log-sum-exp of `sm_scale * q . K^T`.
- It refuses tables outside the domain's table rules and scalars that are not the tables' maxima.
- Check: run as published (float32 math, bf16 output), the definition's reference passes both bounds below
  against this reference on all 86 scored draws (`output` at most 0.341 of its bound, `lse` at least 141.36 dB).

## Baseline

- `baseline/kernel.py` is the definition's reference in eager PyTorch (float32), rewritten without its
  per-sequence host loop so a CUDA graph can capture it: tiles of up to 64 query rows of one sequence, each
  against that sequence's keys gathered through the page table and padded to `max_kv_len`, with the same float32
  logits, causal mask and softmax, the output rounded once to bf16. Without a sequence or a key it writes every
  row `output` 0 and `lse` -inf, as the definition leaves them.
- No production kernel in the repository takes this interface (64-token page tables, a base-2 `lse` output), so
  the score is the speedup over this PyTorch baseline.
- Measured baseline times (amortized cold-cache CUDA-graph time per call, MI355X):

| Case | Time (us) | Case | Time (us) |
| --- | ---: | --- | ---: |
| `n2_q1_k1_p65` | 227 | `n2_q592_k592_p656` | 7187 |
| `n2_q7_k7_p71` | 261 | `n4_q318_k318_p1706` | 1082 |
| `n2_q106_k106_p170` | 597 | `n2_q316_k316_p7872` | 2398 |
| `n2_q106_k106_p682` | 599 | `n8_q511_k511_p3593` | 1522 |
| `n2_q179_k179_p243` | 979 | `n4_q2601_k2601_p3619` | 39142 |
| `n2_q73_k73_p2825` | 496 | `n16_q1590_k1590_p9258` | 5013 |
| `n2_q73_k73_p13577` | 498 | `n32_q2263_k2263_p14345` | 5754 |
| `n8_q8001_k8001_p9271` | 150088 | `n32_q9796_k9796_p14400` | 69501 |

## Workloads

- 20 published workloads, one per distinct set of axes, 16 of them timed. Their recorded tables are reproduced
  exactly: `qo_indptr` equals `kv_indptr`, every sequence's last page holds one token (so q queries meet
  64 (q - 1) + 1 keys); 1 to 31 sequences of 1 to 1143 queries, `sm_scale` 1/sqrt(128).
- 23 added correctness-only cases (each `source` lists its sequences) cover what the published tables lack:
  ragged batches with cached prefixes or none, sequences without queries, page ids in random order, and:
  - each `sm_scale` regime on each path a kernel may pick by the longest query run. One query:
    -32.0 (`n10_q7_k1129_p12000`), 0.0 (`n7_q5_k900_p5000`), 5 x 2^120 (`n9_q7_k8_p14400`). Up to 16: -32.0
    (`n8_q36_k764_p12000`), 0.0 (`n7_q37_k592_p3000`), 2^121 (`n9_q11_k7_p16`), 5 x 2^120 (`n5_q12_k4_p14400`).
    More: 8.0 (`n6_q868_k166_p400`, `n6_q334_k769_p14400`), -8.0 (`n6_q436_k63_p200`), 0.0 (`n4_q44_k4_p10`),
    -2^122 (`n8_q40_k7_p14400`), and 0.1767766922712326 or 0.125 in three others;
  - in `n10_q7_k1129_p12000`, `n8_q36_k764_p12000`, `n6_q334_k769_p14400` (39999 keys) and, at the largest key
    range (616960 to 626418 keys), `n4_q2_k9796_p14400` (one query, -32.0), `n4_q20_k9796_p14400` (up to 16,
    -32.0) and `n4_q9796_k9796_p14400` (8.0, `total_q` at its maximum), a sequence built by `SPAN` (below) whose
    last row spans several 4096-, 8192- or 16384-key splits, the last partly, with a base-2 `lse` below -149 in
    head 0 and above 128 in head 8;
  - key counts that are every power of two from 16 to 524288 (`n16_q4129_k8193_p9093`, `n3_q7_k8192_p8292`);
  - the interface's extremes: 3 queries against 626944 keys (`n2_q3_k9796_p14400`), 9796 queries against 9856
    keys (`n2_q9796_k154_p204`), 31 sequences, one of 2000 queries among short ones (`n32_q2055_k142_p206`);
  - more page entries than cache pages, read with repeats (`n4_q251_k210_p64`), and sequences in an order drawn
    per seed (`n7_q159_k14_p40`).
- The largest timed cases are `n8_q8001_k8001_p9271` (7 sequences of 1143 queries and 73089 keys) and
  `n32_q9796_k9796_p14400` (`total_q`, `num_kv_indices` and `num_pages` at their maxima).

## Inputs

- `q` is standard normal, rounded to bf16; `k_cache` and `v_cache` are too, drawn by `inputs.py` with the same
  calls. `v_cache`'s exact zeros are redrawn after everything else: where one key holds all but less than 1e-37 of
  a row's softmax mass (as in many rows at `sm_scale` ±8), a zero value would leave an output below 1e-36, where
  correct float32 kernels differ.
- `inputs.py`'s `RECORDED` and `ADDED` hold the published and added tables (for `n7_q159_k14_p40` its sequences,
  permuted per seed); page ids are drawn: distinct, in random order, or with repeats where a case lists more
  entries than the cache has pages.
- A case in neither table has `len_indptr - 1` equal sequences of `max_qo_len` queries and `max_kv_len` keys
  (at least as many) over random pages, so `total_q` and `num_kv_indices` must be `len_indptr - 1` times
  `max_qo_len` and `ceil(max_kv_len / 64)`.
- `EDGE` (`n5_q12_k4_p14400`, `n9_q7_k8_p14400`, `n8_q40_k7_p14400`) takes page ids in order from the drawn
  permutation, each the first left whose used keys give logits within ±2.34e38 with every row of the case, and
  gives the one-key rows of two sequences a logit of at most -2.2e38 in some head, of two others at least 2.2e38.
  On the scored draws their row maxima reach -2.3207e38 and 2.2981e38.
- `SPAN` takes page ids in order too, the first sequence's first page being the first whose slot-0 and slot-1 keys
  give its last row logits of at least 128 and at most -128 in head 8. Every key of that sequence in KV head 0
  then gets the component `-sign(sm_scale) A u / |u|^2` (u: that row's query in head 0; A: the largest
  `sign(sm_scale) u . k` over those keys plus 192 / |`sm_scale`|), rounded once to bf16, so that each gives the
  row a logit of at most -128 in head 0.

## Comparison

- `lse` uses `sqnr` with `min_db: 110`, against the reference rounded to float32. The default bound scales each
  element's allowance by the baseline's own error, which can be nearly zero where a correct float32 kernel's is not:
  with `sm_scale` 0 every head of a row has the same `lse`, log2 of its key count, which the baseline's float32
  `log` meets nearly exactly. On the scored draws correct float32 kernels that sum in another order needed `k` up to
  37.02 there (`n4_q44_k4_p10`) and 39.84 elsewhere, past the largest allowed (8). The floor leaves room for float32
  sums over 626944-key rows (`n2_q3_k9796_p14400`), where the lowest `lse` SQNR measured for a correct float32
  kernel was 119.17 dB; the baseline's is at least 140.69 dB on the scored draws.
- `output` keeps the default bound; rounding the softmax weights to bf16 before the product with V, as
  FlashInfer's kernels do, fails it on 62 of the 86 scored draws.
- Rows that see no key are out of the domain (a causal prefill's queries are its sequence's last tokens, so its
  keys include them); the reference refuses tables with such rows.
