# gqa_paged_prefill_causal_h24_kv8_d128_ps64 (FlashInfer Trace)

## Census origin

- Subset: fi, an import of the FlashInfer Trace definition `gqa_paged_prefill_causal_h24_kv8_d128_ps64`
  (`flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`,
  `definitions/gqa_paged/gqa_paged_prefill_causal_h24_kv8_d128_ps64.json`, Apache-2.0).
- Model and phase, from the definition's tags: Llama 3.2 3B without tensor parallelism, serving prefill through
  `flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper`; forward only.
- Block: batched grouped-query attention prefill over a paged KV cache with a causal mask: 24 query heads,
  8 KV heads, head dimension 128, 64 tokens per page.

## Interface

- Inputs: `q` `[total_q, 24, 128]` bf16; `k_cache` and `v_cache` `[num_pages, 64, 8, 128]` bf16;
  `qo_indptr`, `kv_indptr` and `kv_last_page_len` `[len_indptr]` int32; `kv_indices` `[num_kv_indices]` int32;
  `sm_scale` float32; `max_qo_len` and `max_kv_len` int32 host scalars.
- Outputs: `output` `[total_q, 24, 128]` bf16 and `lse` `[total_q, 24]` float32. No mutable state.
- Sequence b owns query rows `qo_indptr[b]:qo_indptr[b+1]` and the pages
  `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`, every page full except the last, which holds `kv_last_page_len[b]`
  tokens (1 to 64). Row i of a sequence with q queries and k keys sees key j when `j < i + 1 + k - q` (the mask
  aligned to the last key); query head h reads KV head `h // 3`. `lse` is the base-2 log-sum-exp of the scaled
  logits.
- Domain: `qo_indptr` and `kv_indptr` end at `total_q` and `num_kv_indices` (the definition's constraints), start
  at 0 and never fall; every sequence with queries has at least as many keys as queries; every scaled logit
  `sm_scale * q . k` of a row against a key of its sequence lies within ±2.35e38, where `lse` is finite in float32
  (`inputs.py` enforces it).
- `max_qo_len` and `max_kv_len`, not in the definition, are the batch's largest query and key counts, held on the
  host as FlashInfer's `plan()` holds them.
- Axes: `len_indptr` 2 to 28, `total_q` 1 to 16372, `num_kv_indices` 1 to 16372, `num_pages` 1 to 81902.

## Reference

- `reference.py` is the definition's `reference` field with `torch.float32` and `torch.bfloat16` replaced by
  `torch.float64`, so `output` and `lse` come back unrounded. Per sequence and KV head it gathers keys and values
  through the page table and takes the masked softmax and base-2 log-sum-exp of `sm_scale * q . K^T`, the softmax
  written as `exp(logits - max) / sum`, the same function.
- It refuses tables outside the domain's table rules and scalars that are not the tables' maxima.
- Check: run as published (float32 math, bf16 output), the definition's reference passes both bounds below
  against this reference on all 102 scored draws (`output` at most 0.35 of its bound, `lse` at least
  139.63 dB).

## Baseline

- `baseline/kernel.py` is the definition's reference in eager PyTorch (float32), rewritten without its
  per-sequence host loop so a CUDA graph can capture it: tiles of up to 64 query rows of one sequence, each
  against that sequence's keys gathered through the page table and padded to `max_kv_len`, with the same float32
  logits, causal mask and softmax, the output rounded once to bf16. Without a sequence or a key it writes every
  row `output` 0 and `lse` -inf, as the definition leaves them.
- No production kernel in the repository takes this interface (FlashInfer's paged tables, a base-2 `lse`
  output), so the score is the speedup over this PyTorch baseline.
- Measured baseline times (amortized cold-cache CUDA-graph time per call, MI355X):

| Case | Time (us) | Case | Time (us) |
| --- | ---: | --- | ---: |
| `n2_q1_k1_p17` | 211 | `n2_q349_k349_p13031` | 4461 |
| `n2_q7_k7_p8` | 276 | `n4_q622_k622_p5557` | 7001 |
| `n2_q204_k204_p222` | 2425 | `n4_q1280_k1280_p7186` | 19051 |
| `n2_q170_k170_p1142` | 1635 | `n8_q1564_k1564_p12675` | 21317 |
| `n2_q136_k136_p4935` | 1394 | `n8_q3273_k3273_p16304` | 54985 |
| `n2_q92_k92_p11111` | 807 | `n5_q4256_k4256_p81902` | 134285 |
| `n2_q615_k615_p838` | 11286 | `n16_q6069_k6069_p32757` | 109191 |
| `n2_q95_k95_p61274` | 834 | `n28_q16372_k16372_p77646` | 553146 |

## Workloads

- 19 published workloads (each `source` names its UUID), 16 of them timed, with their recorded tables: `qo_indptr`
  equals `kv_indptr`, every last page holds one token (q queries meet 64 (q - 1) + 1 keys), each table's pages are
  one ascending run; 1 to 27 sequences of 1 to 1369 queries, `sm_scale` 1/sqrt(128). The largest timed case is
  `n28_q16372_k16372_p77646` (up to 79937 keys).
- 32 added correctness-only cases (each `source` lists its sequences): ragged batches with cached prefixes or
  none, sequences without queries (with or without pages) between the others, page ids in random order. Each
  kind of batch a kernel may dispatch separately, by its longest query run (1, 2 to 16, more) and longest key
  range (at most 4096 keys, or past 32768 with rows within one and over several 4096-, 8192- and 16384-key
  splits, some seeing part of one), meets each kind of `sm_scale`: the recorded one, 8.0 or more and -8.0 or
  less (rows over several splits: base-2 `lse` past 128), 0.0, and ±9 x 2^119 (logits near the domain's edges):

| Queries, keys | recorded | ≥ 8.0 | ≤ -8.0 | 0.0 | ±9 x 2^119 |
| --- | --- | --- | --- | --- | --- |
| 1, ≤ 4096 | `n2_q1_k1_p17` | `n13_q10_k134_p400` | `n10_q7_k9_p16000` | `n10_q7_k89_p300` | `n10_q7_k9_p16000` |
| 1, > 32768 | `n18_q15_k2630_p3000` | `n28_q23_k16372_p81902` | `n28_q22_k16372_p81902` | `n28_q24_k16372_p81902` | `n10_q6_k16372_p40000` |
| 2-16, ≤ 4096 | `n2_q7_k7_p8` | `n9_q11_k7_p16` | `n7_q14_k6_p16000` | `n9_q52_k76_p200` | `n5_q12_k4_p16000`, `n7_q14_k6_p16000` |
| 2-16, > 32768 | `n4_q14_k12288_p12388` | `n14_q81_k16372_p20000` | `n13_q87_k16372_p20000` | `n10_q60_k16372_p20000` | `n7_q14_k16372_p40000` |
| more, ≤ 4096 | `n7_q159_k14_p40` | `n7_q24_k6_p16000` | `n6_q436_k63_p200` | `n4_q44_k4_p10` | `n7_q24_k6_p16000` |
| more, > 32768 | 8 published | `n8_q16372_k1155_p2000` | `n10_q16372_k1652_p2000` | `n8_q16372_k1206_p2000` | `n7_q25_k16372_p40000` |

- The cases at ±8.0 and 0.0 past 32768 keys reach the axes' maxima (one query: 27 sequences, 16372 page entries,
  81902 pages; 2 to 16: 16372 page entries; more: 16372 queries); the edge cases there take that range from a
  sequence without queries, their rows seeing at most 17 keys. `n7_q14_k6_p16000` and `n7_q24_k6_p16000` have
  `max_qo_len` equal to `max_kv_len` and a sequence of more keys than queries. Also: `sm_scale` 0.1767766922712326
  and 0.125; every power of two from 16 to 524288 keys; more page entries than pages; a sequence order drawn per
  seed.

## Inputs

- `q`, `k_cache` and `v_cache` are standard normal, rounded to bf16; `inputs.py` draws `v_cache` with the
  built-in normal's calls and redraws its exact zeros after everything else.
- `inputs.py` holds the published tables (`RECORDED`) and the added cases' (`ADDED`); page ids are drawn,
  distinct in random order or with repeats where a case lists more entries than pages. Another case has
  `len_indptr - 1` equal sequences of `max_qo_len` queries and `max_kv_len` keys, which its axes must match.
- The cases at ±9 x 2^119 take their page ids in order from the drawn permutation: `n5_q12_k4_p16000` (`EDGE`) each
  the first left whose keys give every row of the case logits within ±2.34e38, the six in `FIT` each page the first
  left whose keys give its sequence's rows logits within ±2.34e38 (a sequence without queries takes the next ones);
  both give the one-key first row of the sequences they list a logit of at most -2.2e38 or at least 2.2e38 in some
  head. Their row maxima on the scored draws span -2.338e38 to 2.325e38.
- On the scored draws (float64 from the bf16 inputs), at 8.0 and -8.0 every row that sees more than 8192 keys
  has a base-2 `lse` of at least 323.2 in every head.

## Comparison

- `lse` uses `sqnr` with `min_db: 110` instead of the default, against the reference rounded to float32. The
  default bound scales each element's allowance by the baseline's own error, which can be nearly zero where a
  correct float32 kernel's is not (at `sm_scale` 0 `lse` is log2 of the key count, which the baseline's float32
  `log` meets nearly exactly): on the scored draws, correct float32 kernels that form the log-sum-exp in another
  order needed `k` up to 3574.2, past the largest allowed (8). The floor leaves room for float32 sums over long
  rows: the lowest `lse` SQNR measured for a correct float32 kernel was 115.87 dB, the baseline's at least
  139.63 dB on the scored draws.
- `output` keeps the default bound; rounding the softmax weights to bf16 before the product with V, as
  FlashInfer's kernels do, fails it on 65 of the 102 scored draws. `v_cache` has no zeros: where one key holds
  all but less than 1e-37 of a row's mass (as in many rows at `sm_scale` 8 and -8), a zero value there would
  leave the output element near float32's subnormal range, where correct kernels differ by up to the whole element.
- Rows that see no key are out of the domain (a causal prefill's queries are its sequence's last tokens, so its
  keys include them); the reference refuses tables with such rows.
