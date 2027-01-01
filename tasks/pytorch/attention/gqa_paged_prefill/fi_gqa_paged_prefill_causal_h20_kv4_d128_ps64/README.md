# gqa_paged_prefill_causal_h20_kv4_d128_ps64 (FlashInfer Trace)

## Census origin

- Subset: fi, an import of the FlashInfer Trace definition `gqa_paged_prefill_causal_h20_kv4_d128_ps64`
  (`flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`,
  `definitions/gqa_paged/gqa_paged_prefill_causal_h20_kv4_d128_ps64.json`, Apache-2.0).
- Model and phase, from the definition's tags: Qwen3 14B at tensor parallelism 2, serving prefill through
  `flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper`; forward only.
- Block: batched grouped-query attention prefill over a paged KV cache with a causal mask: 20 query heads,
  4 KV heads, head dimension 128, 64 tokens per page.

## Interface

- Inputs: `q` `[total_q, 20, 128]` bf16; `k_cache` and `v_cache` `[num_pages, 64, 4, 128]` bf16;
  `qo_indptr`, `kv_indptr` and `kv_last_page_len` `[len_indptr]` int32; `kv_indices` `[num_kv_indices]` int32;
  `sm_scale` float32; `max_qo_len` and `max_kv_len` int32 host scalars.
- Outputs: `output` `[total_q, 20, 128]` bf16 and `lse` `[total_q, 20]` float32. No mutable state.
- Sequence b owns query rows `qo_indptr[b]:qo_indptr[b+1]` and the pages
  `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`, every page full except the last, which holds `kv_last_page_len[b]`
  tokens (1 to 64). Row i of a sequence with q queries and k keys sees key j when `j < i + 1 + k - q` (the mask
  aligned to the last key); query head h reads KV head `h // 5`. `output` is `softmax(sm_scale * q . K^T) . V`
  over the visible keys, computed in float32 and rounded once to bf16; `lse` is the base-2 log-sum-exp of the
  scaled logits.
- Domain: `qo_indptr` and `kv_indptr` end at `total_q` and `num_kv_indices` (the definition's constraints), start
  at 0 and never fall; every sequence with queries has at least as many keys as queries; every scaled logit
  `sm_scale * q . k` of a row against a key of its sequence lies within ±2.35e38, where `lse` is finite in float32
  (`inputs.py` enforces it), and a kernel's intermediates must stay finite there.
- `max_qo_len` and `max_kv_len`, not in the definition, are the batch's largest query and key counts, given on
  the host as FlashInfer's `plan()` holds them.
- Axes: `len_indptr` 2 to 64, `total_q` 1 to 12658, `num_kv_indices` 1 to 12658, `num_pages` 1 to 17920.

## Reference

- `reference.py` is the definition's `reference` field with `torch.float32` and `torch.bfloat16` replaced by
  `torch.float64` and the floating inputs promoted, so `output` and `lse` come back unrounded; its softmax is
  written as `exp(logits - max) / sum`.
- It refuses tables outside the domain above and scalars that are not the tables' maxima.
- Check: run as published (float32 math, bf16 output), the definition's reference passes both bounds below
  against this reference on all 92 scored draws (`output` at most 0.343 of its bound, `lse` at least
  141.10 dB).

## Baseline

- `baseline/kernel.py` is the definition's reference in eager PyTorch (float32), rewritten without its
  per-sequence host loop so that a CUDA graph can capture it: each tile of T query rows of one sequence (T the
  smallest of 64, `max_qo_len` and the largest power of two not above `total_q // batch`) is computed against
  that sequence's keys, gathered through the page table and padded to `max_kv_len`, with the same float32 logits,
  causal mask and softmax (the row maximum subtracted before `exp`), the output rounded once to bf16. Without a
  sequence or a key it writes every row `output` 0 and `lse` -inf, as the definition leaves them.
- No production kernel in the repository takes this operator's interface (FlashInfer's paged tables with
  64-token pages, with the base-2 `lse` as an output), so the score is the speedup over this PyTorch baseline.
- Measured baseline times (amortized cold-cache CUDA-graph time per call, MI355X):

| Case | Time (us) | Case | Time (us) |
| --- | ---: | --- | ---: |
| `n2_q1_k1_p65` | 225 | `n2_q291_k291_p13475` | 2999 |
| `n2_q6_k6_p70` | 267 | `n2_q1117_k1117_p1216` | 27389 |
| `n2_q154_k154_p218` | 1128 | `n2_q567_k567_p8768` | 7744 |
| `n2_q48_k48_p2800` | 406 | `n4_q2527_k2527_p3595` | 47086 |
| `n2_q81_k81_p1297` | 598 | `n4_q1722_k1722_p17918` | 23179 |
| `n2_q48_k48_p13552` | 406 | `n16_q4393_k4393_p9280` | 40728 |
| `n2_q291_k291_p1728` | 2992 | `n8_q7825_k7825_p9247` | 186503 |
| `n2_q567_k567_p631` | 7757 | `n16_q12658_k12658_p14350` | 233348 |

## Workloads

- 20 published workloads, one per distinct set of axes (each `source` names its UUID), 16 of them timed. Their
  recorded tables are reproduced exactly: `qo_indptr` equals `kv_indptr`, every sequence's last page holds one
  token (so q queries meet 64 (q - 1) + 1 keys); 1 to 63 sequences of 1 to 1119 queries, `sm_scale`
  1/sqrt(128).
- 26 added correctness-only cases (their `source` lists every sequence) cover what the published tables do not:
  - ragged batches with cached prefixes (more keys than queries) or none, sequences without queries (with or
    without pages), and page ids in random order;
  - `sm_scale` set by the case: 0.1767766922712326 (`n9_q407_k28_p100`), 8.0 (`n6_q868_k166_p400`) and -8.0
    (`n6_q436_k63_p200`), whose logits pass float32 `exp`'s range, 2^121 (`n9_q11_k7_p16`), 0.0
    (`n4_q44_k4_p10`), 0.125 (`n4_q251_k210_p64`, `n64_q3115_k238_p302`), and 5 x 2^120 with logits near both
    ends of the domain (`n5_q12_k4_p16000`, see Inputs);
  - each kind of batch a kernel may dispatch on: decode-shaped (`max_qo_len` 1: `n10_q8_k2033_p2200` at 8.0,
    `n9_q7_k1778_p2000` at -8.0, `n2_q1_k626_p700` at 0.0, `n7_q5_k391_p17920` at 2^122), short query runs
    (`n2_q13_k513_p700` at -8.0, `n8_q46_k12_p50` at 0.0, `n2_q4_k1_p16000` at 5 x 2^120) and long ones (129
    queries) at 8.0 (`n5_q147_k649_p800`) and 2^121 (`n3_q130_k4_p16000`); at the largest sizes, -8.0 over 63
    one-query sequences and 12658 pages (`n64_q63_k12658_p17920`) and with every axis at its maximum
    (`n64_q12658_k12658_p17920`); eight reach keys past 16384 (seven past 32768, four past 65536);
  - rows that end one key past 12288, 16384, 24576, 49152 and 65536 keys at the default `sm_scale`, with one query
    per sequence (`n8_q6_k2632_p3200`) and in query runs of up to 129 (`n8_q144_k2633_p3200`), each such last key
    giving its row a logit of at least 2.5 in some head;
  - key counts that are every power of two from 16 to 524288 (`n15_q4122_k4097_p4997`,
    `n4_q14_k12288_p12388`);
  - one sequence of 3 queries against 810112 keys, at the `num_kv_indices` maximum
    (`n2_q3_k12658_p17920`), and one of 12658 queries against 12688 keys, at the `total_q` maximum
    (`n2_q12658_k199_p249`);
  - 63 sequences, the `len_indptr` maximum, one of 3000 queries among short ones (`n64_q3115_k238_p302`);
  - more page entries than cache pages, read with repeats (`n4_q251_k210_p64`);
  - sequences listed in an order drawn per seed (`n7_q159_k14_p40`).
- The largest timed case is `n16_q12658_k12658_p14350` (12658 queries in 15 sequences, up to 54081 keys); the
  longest checked sequences are those of `n2_q3_k12658_p17920` and `n2_q12658_k199_p249`.

## Inputs

- `q`, `k_cache` and `v_cache` (drawn by `inputs.py` with the same calls) are standard normal, rounded to bf16;
  values of `v_cache` the sampler returns as exactly 0 are redrawn after everything else.
- `inputs.py` builds the tables: `RECORDED` holds the published ones; `ADDED` holds each added case's
  `qo_indptr`, `kv_indptr` and `kv_last_page_len` (for `n7_q159_k14_p40` its sequences, permuted per seed), and
  its page ids are drawn: distinct pages in random order, or pages with repeats where the case lists more entries
  than the cache has pages. `EDGE` takes the pages of six cases in order from that permutation, each the first left
  that keeps its sequence's logits within ±2.34e38 (in `n3_q130_k4_p16000` instead: each row's two largest `q . k`
  of its first sequence at least 1e-3 apart) and gives the rows their `source` names a target logit in some head:
  at most -2.2e38 (-1.1e38 in `n3_q130_k4_p16000`) from the one key row 0 sees, at least 2.2e38 from its first key,
  or at least 2.5 from a sequence's last key, alone on its page, with its last row (`n8_q6_k2632_p3200`,
  `n8_q144_k2633_p3200`).
- A case in neither table has `len_indptr - 1` equal sequences of `max_qo_len` queries and `max_kv_len` keys over
  random pages, or the generator raises (`task.yaml` gives the rule).

## Comparison

- `lse` uses `sqnr` with `min_db: 110` instead of the default, against the reference rounded to float32. The
  default bound scales each element's allowance by the baseline's own error, nearly zero where a correct float32
  kernel's is not: with `sm_scale` 0 (`n4_q44_k4_p10`) every head of a row has the same `lse`, log2 of its key
  count, which the baseline meets almost exactly, and a Triton kernel computing `(m + ln l) / ln 2` in float32
  needed `k` 37.018 there. 110 dB admits an `lse` error RMS of 10^-5.5 of the case's `lse` RMS; the baseline's
  `lse` SQNR is at least 139.94 dB on the scored draws.
- `output` keeps the default bound, which `v_cache`'s redrawn zeros keep well posed: where one key holds all but
  less than 1e-37 of a row's softmax mass, a zero value of that key would leave the output element near
  float32's subnormal range, where correct float32 kernels differ by up to the whole element; every value channel
  of such a key is at least 4.04e-7 in magnitude on the scored draws. In `n3_q130_k4_p16000`, whose rows are
  one-hot, the 1e-3 near-tie margin keeps a dot product's float32 rounding from choosing the key a row reads.
  Rounding the softmax weights to bf16 before the product with V, as FlashInfer's kernels do, fails it on 65 of
  the 92 scored draws.
- Rows that see no key are out of the domain (a causal prefill's queries are its sequence's last tokens, so its
  keys include them); the reference refuses tables with such rows.
