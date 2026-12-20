# gqa_paged_prefill_causal_h24_kv4_d128_ps64 (FlashInfer Trace)

## Census origin

- Subset: fi, an import of the FlashInfer Trace definition `gqa_paged_prefill_causal_h24_kv4_d128_ps64`
  (`flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`,
  `definitions/gqa_paged/gqa_paged_prefill_causal_h24_kv4_d128_ps64.json`, Apache-2.0).
- Model and phase, from the definition's tags: Mixtral 8x22B at tensor parallelism 2, serving prefill through
  `flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper`; forward only.
- Block: batched grouped-query attention prefill over a paged KV cache with a causal mask: 24 query heads,
  4 KV heads, head dimension 128, 64 tokens per page.

## Interface

- Inputs: `q` `[total_q, 24, 128]` bf16; `k_cache` and `v_cache` `[num_pages, 64, 4, 128]` bf16;
  `qo_indptr`, `kv_indptr` and `kv_last_page_len` `[len_indptr]` int32; `kv_indices` `[num_kv_indices]` int32;
  `sm_scale` float32; `max_qo_len` and `max_kv_len` int32 host scalars.
- Outputs: `output` `[total_q, 24, 128]` bf16 and `lse` `[total_q, 24]` float32. No mutable state.
- Sequence b owns query rows `qo_indptr[b]:qo_indptr[b+1]` and the pages
  `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`, every page full except the last, which holds `kv_last_page_len[b]`
  tokens (1 to 64). Row i of a sequence with q queries and k keys sees key j when `j < i + 1 + k - q` (the mask
  aligned to the last key); query head h reads KV head `h // 6`. `output` is `softmax(sm_scale * q . K^T) . V` over
  the visible keys; `lse` is the base-2 log-sum-exp of the scaled logits.
- Domain: `qo_indptr` and `kv_indptr` end at `total_q` and `num_kv_indices` (the definition's constraints), start
  at 0 and never fall; every sequence with queries has at least as many keys as queries; `sm_scale` is finite,
  and every scaled logit `sm_scale * q . k` of a row against a key of its sequence is at most 2^127 (about
  1.70e38) in magnitude (`inputs.py` refuses draws past it).
- `max_qo_len` and `max_kv_len`, not in the definition, are the batch's largest query and key counts, on the host
  (as flash-attn's varlen API takes `max_seqlen_q` and `max_seqlen_k`).
- Axes: `len_indptr` 2 (one sequence), `total_q` 1 to 28, `num_kv_indices` 1 to 25, `num_pages` 1 to 71.

## Reference

- `reference.py` is the definition's `reference` field with `torch.float32` and `torch.bfloat16` replaced by
  `torch.float64` and the floating inputs promoted, so `output` and `lse` come back unrounded; its softmax is
  written as `exp(logits - max) / sum`, the same function.
- It refuses tables outside the domain above and scalars that are not the tables' maxima.
- Check: run as published (float32 math, bf16 output), the definition's reference passes both bounds below
  against this reference on all 76 scored draws (`output` at most 0.34 of its bound, `lse` at least 139.4 dB).

## Baseline

- `baseline/kernel.py` is the definition's reference in eager PyTorch (float32), rewritten without its
  per-sequence host loop so that a CUDA graph can capture it: tiles of up to 64 query rows, each against its
  sequence's keys gathered through the page table and padded to `max_kv_len`, with the same float32 logits,
  causal mask and softmax (the row maximum subtracted before `exp`), the output rounded once to bf16. Without a
  sequence or a key it writes every row `output` 0 and `lse` -inf, as the definition leaves them.
- No production kernel in the repository takes this interface (FlashInfer's paged tables with 64-token pages and
  the base-2 `lse` as an output), so the score is the speedup over this PyTorch baseline.
- Measured baseline times (amortized cold-cache CUDA-graph time per call on MI355X, the mean of three runs), with
  each case's work (FLOPs: 4 x 24 heads x 128 x the visible query-key pairs; bytes: the sequence's keys and values
  in bf16):

| Case | Queries x keys | Visible pairs | MFLOP | K/V MB | Time (us) |
| --- | --- | ---: | ---: | ---: | ---: |
| `n2_q1_k1_p65` | 1 x 1 | 1 | 0.012 | 0.002 | 222 |
| `n2_q7_k7_p71` | 7 x 385 | 2674 | 32.9 | 0.79 | 271 |
| `n2_q14_k13_p14` | 14 x 770 | 10689 | 131.3 | 1.58 | 289 |
| `n2_q28_k25_p26` | 28 x 1540 | 42742 | 525.2 | 3.15 | 320 |

## Workloads

- 38 cases, each one sequence (`len_indptr` 2); 4 timed: the 2 published workloads, tables reproduced exactly
  (one ascending run of pages from page 64, the last holding one token; `source` names the UUID), 1 query against
  1 key (`n2_q1_k1_p65`) and 7 against 385 (`n2_q7_k7_p71`) at `sm_scale` 1/sqrt(128) (0.0883883461356163 in
  float32), and 2 added sizes with 55 keys per query as in the larger one, 14 x 770 (`n2_q14_k13_p14`) and
  28 x 1540 (`n2_q28_k25_p26`), so the timed cases span 280x in the product of the var axes.
- 34 correctness-only cases, page ids distinct and in random order unless named: among them 25 page-table
  entries over 10 cache pages, with repeats (`n2_q9_k25_p10`), cached prefixes shorter than a page (5, 1, 20, 28
  and 27 queries against 40, 64, 29, 70 and 65 keys) and every axis at its maximum (`n2_q28_k25_p71`, `sm_scale`
  0.1767766922712326, twice the recorded value).
- The table gives each `sm_scale` regime a case on each path a kernel may choose by the batch: `max_qo_len` 1,
  2 to 16 or 17 to 28, against at most 128 keys (one 128-key split) or more (385 to 1600; at 32, -32 and the edge
  1040 to 1600, past several splits of 128 to 1024 keys). At 32 and -32 the base-2 `lse` passes +128 in every row
  and head but some of `n2_q28_k1_p5`'s; the edge is 2^122 (`_deep`) or ±2^121. Rows of `n2_q28_k17_p20` see 1013
  to 1040 keys.

| `max_qo_len`, keys | recorded | 0 | 32 | -32 | edge |
| --- | --- | --- | --- | --- | --- |
| 1, <= 128 | `n2_q1_k1_p65`, `n2_q1_k1_p2` | `n2_q1_k2_p11` | `n2_q1_k2_p12` | `n2_q1_k2_p13` | `n2_q1_k1_p71_deep` |
| 1, > 128 | `n2_q1_k25_p71`, `n2_q1_k13_p40` | `n2_q1_k25_p50` | `n2_q1_k25_p60` | `n2_q1_k25_p30` | `n2_q1_k25_p40_edge` |
| 2-16, <= 128 | `n2_q5_k1_p4` | `n2_q16_k2_p8` | `n2_q2_k2_p6` | `n2_q9_k2_p7` | `n2_q3_k1_p2`, `n2_q2_k1_p71_deep` |
| 2-16, > 128 | `n2_q7_k7_p71`, `n2_q14_k13_p14`, `n2_q9_k25_p10` | `n2_q2_k25_p40` | `n2_q9_k25_p45` | `n2_q16_k25_p55` | `n2_q12_k25_p71_edge` |
| 17-28, <= 128 | `n2_q20_k1_p3`, `n2_q28_k2_p9`, `n2_q27_k2_p3` | `n2_q28_k2_p10` | `n2_q17_k2_p4` | `n2_q28_k1_p5` | `n2_q24_k1_p71_edge` |
| 17-28, > 128 | `n2_q28_k25_p26` | `n2_q20_k16_p40` | `n2_q25_k25_p60` | `n2_q28_k17_p20` | `n2_q17_k25_p71_edge` |

- The largest timed case is `n2_q28_k25_p26`; the largest checked case is `n2_q28_k25_p71`.

## Inputs

- `q` and `k_cache` are standard normal, rounded to bf16. `v_cache` is too, drawn by `inputs.py` with the same
  calls, except that values the sampler returns as exactly 0 are redrawn after everything else.
- `inputs.py` builds the tables (`RECORDED` holds the published ones); any other case has one sequence of
  `max_qo_len` queries and `max_kv_len` keys (`total_q = max_qo_len`, `num_kv_indices = ceil(max_kv_len / 64)`,
  `max_kv_len >= max_qo_len`, or the generator raises), the last page filled to make `max_kv_len`, over page ids
  drawn after the queries, keys and values: distinct and in random order, or with repeats where the case lists
  more entries than the cache has pages. Two case-ID suffixes choose among the drawn pages, in drawn order:
  - `_deep` (one page, as many keys as queries): the page whose keys give the first row, which sees one key, the
    lowest logit of any head while every logit stays within 2^127; the generator raises unless that logit is at
    most -0.7 x 2^127;
  - `_edge`: the first pages that keep every logit within 2^127 and leave each row's two largest visible logits
    in a head at least 1e-3 x |`sm_scale`| apart (see Comparison).
- On the scored draws (float64 from the bf16 inputs, every row and head), the row maxima of the scaled logits span
  -2.14 to 4.97 at the recorded `sm_scale` and -833.26 to 2042.73 at 32 and -32; at the edge the largest logit
  of a draw is 7.87e37 to 1.69e38 in magnitude, and the `_deep` cases have 1 to 3 (row, head) pairs per draw
  whose every visible logit lies below -1e38, down to -1.6866e38.

## Comparison

- `lse` uses `sqnr` with `min_db: 120` (the SQNR of the whole `lse` against the reference rounded to float32)
  instead of the default, which scales each element's allowance by the baseline's own error: with `sm_scale` 0
  every `lse` is log2 of a visible key count, which the baseline's float32 `log` meets almost exactly, and
  correct float32 kernels that take log2 as ln times log2(e) needed `k` 34.3 on both scored draws of
  `n2_q20_k16_p40`, past the largest `k` allowed (8). The baseline's `lse` reads at least 138.2 dB on the scored
  draws.
- `output` keeps the default bound, which `v_cache`'s redrawn zeros keep well posed: where one key holds all but
  less than 1e-37 of a row's softmax mass (25% to 69.65% of the (row, head) pairs of each scored draw at
  `sm_scale` 32 and -32, every pair at the edge), a zero value of that key would leave the output element below
  1e-36, where a correct kernel that flushes subnormal results to zero can miss it whole. The
  bound rejects softmax weights rounded to bf16 before the product with V, as in FlashInfer's kernels, on 29 of
  the 76 scored draws. At ±2^121 a row's softmax is one-hot on its largest logit, so the `_edge` cases keep a
  near-tie margin: a row's two largest visible `q . k` in a head differ by at least 1e-3 (float32 dot products
  of these inputs err by about 1e-5).
- Rows that see no key are out of the domain (a causal prefill's keys include its queries); the reference refuses
  tables with such rows.
