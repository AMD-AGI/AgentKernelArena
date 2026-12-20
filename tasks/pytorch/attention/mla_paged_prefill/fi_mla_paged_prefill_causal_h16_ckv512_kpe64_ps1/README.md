# mla_paged_prefill_causal_h16_ckv512_kpe64_ps1 (FlashInfer Trace)

## Census origin

- Subset: fi, an import of the FlashInfer Trace definition `mla_paged_prefill_causal_h16_ckv512_kpe64_ps1`
  (`flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`,
  `definitions/mla_paged/mla_paged_prefill_causal_h16_ckv512_kpe64_ps1.json`, Apache-2.0).
- Models and phase, from the definition's tags: DeepSeek-V3 and DeepSeek-R1 at tensor parallelism 8, serving
  incremental prefill through `flashinfer.mla.BatchMLAPagedAttentionWrapper`; forward only.
- Block: absorbed multi-head latent attention prefill over a paged cache with a causal mask: 16 query heads
  share one key, a 512-wide latent `ckv` (key and value) and a 64-wide rotary part `kpe`, one token per page.

## Interface

- Inputs: `q_nope` `[total_q, 16, 512]` and `q_pe` `[total_q, 16, 64]` bf16; `ckv_cache` `[num_pages, 1, 512]` and
  `kpe_cache` `[num_pages, 1, 64]` bf16 (read only); `qo_indptr` and `kv_indptr` `[len_indptr]` int32;
  `kv_indices` `[num_kv_indices]` int32; `sm_scale` float32; `max_qo_len` and `max_kv_len` int32 host scalars.
- Outputs: `output` `[total_q, 16, 512]` bf16 and `lse` `[total_q, 16]` float32. No mutable state.
- Sequence b owns query rows `qo_indptr[b]:qo_indptr[b+1]` and the pages `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`,
  one token each. Row i of a sequence with q queries and k keys sees key j when `j < i + 1 + k - q` (the mask
  aligned to the last key). Every head of a row reads the same keys: the logits are
  `sm_scale * (q_nope . ckv + q_pe . kpe)` and `output = softmax(logits) . ckv`; `lse` is the base-2 log-sum-exp
  of the scaled logits.
- Domain: `qo_indptr` and `kv_indptr` end at `total_q` and `num_kv_indices` (the definition's constraints), start
  at 0 and never fall; every sequence with queries has at least as many keys as queries (so every row sees a
  key); `sm_scale` is finite, and every scaled logit of a row against a key of its sequence lies within
  ±2.35e38, where `lse` is finite in float32 (`inputs.py` enforces it).
- `max_qo_len` and `max_kv_len` (not in the definition) are the batch's largest query and key counts, on the host.
  Each case sets them.
- Axes: `len_indptr` 2 to 57, `total_q` 1 to 16384, `num_kv_indices` 1 to 17759, `num_pages` 1 to 989669.

## Reference

- `reference.py` is the definition's `reference` field with `torch.float32` and `torch.bfloat16` replaced by
  `torch.float64` and the floating inputs promoted, so `output` and `lse` come back unrounded; its softmax is
  written as `exp(logits - max) / sum`, the same function.
- It refuses tables outside the domain's table rules and scalars that are not the tables' maxima.
- Check: run as published (float32 math, bf16 output), the definition's reference passes both bounds below
  against this reference on all 98 scored draws (`output` at most 0.36 of its bound, `lse` at least 140.34 dB).

## Baseline

- `baseline/kernel.py` is the definition's reference in eager PyTorch (float32), rewritten without its
  per-sequence host loop so that a CUDA graph can capture it: each tile of up to 64 query rows of one sequence is
  computed against that sequence's keys, gathered through the page table and padded to `max_kv_len`, with the
  same float32 logits, causal mask and softmax (the row maximum subtracted before `exp`), the output rounded once
  to bf16.
  Without a sequence or a key it writes every row `output` 0 and `lse` -inf, as the definition leaves them.
- No production kernel in the repository takes this operator's interface (bf16 latent and rotary caches behind
  one-token pages, with the base-2 `lse` as an output), so the score is the speedup over this PyTorch baseline.
- Measured baseline times (amortized cold-cache CUDA-graph time per call, MI355X):

| Case | Time (us) | Case | Time (us) |
| --- | ---: | --- | ---: |
| `q3_p989669_n2_k5` | 300 | `q473_p989669_n6_k491` | 611 |
| `q5_p989669_n2_k7` | 289 | `q805_p989669_n5_k814` | 832 |
| `q13_p989669_n2_k14` | 290 | `q22_p989669_n23_k17759` | 1470 |
| `q29_p989669_n2_k34` | 343 | `q3024_p989669_n4_k3029` | 5353 |
| `q6_p989669_n7_k109` | 273 | `q1954_p989669_n29_k2044` | 1577 |
| `q96_p989669_n2_k98` | 349 | `q16384_p989669_n2_k16387` | 149020 |
| `q123_p989669_n3_k185` | 351 | `q15883_p989669_n19_k15937` | 39471 |
| `q376_p989669_n2_k381` | 507 | `q8987_p989669_n57_k14390` | 15091 |

## Workloads

- 28 of the 38 published workloads (each `source` names its UUID), the 16 timed cases among them. Their
  recorded tables are reproduced exactly, except the page ids of `q8987_p989669_n57_k14390` (drawn: its table has
  more than 4096 runs). They hold 1 to 56 sequences of 1 to 16384 queries over 989669 cache pages; every recorded
  sequence has a cached prefix of 1 to 5679 keys, and `sm_scale` is 0.1352337747812271 (1/sqrt(192) times the
  YaRN mscale (0.1 ln 40 + 1) squared).
- 21 added correctness-only cases (each `source` lists its sequences):
  - sequences without a cached prefix (as many keys as queries): one of 16384 queries
    (`q16384_p20000_n2_k16384`), and ones of 65 to 1000 queries after a batch's first rows
    (`q2197_p3000_n7_k2204`); sequences without queries, with or without keys;
  - long query runs with other sequences in the batch: two of 8192 queries (`q16384_p20000_n3_k16484`), and one of
    16384 after a sequence of 1375 keys and no queries (`q16384_p20000_n3_k17759`);
  - the declared maxima: one sequence of 16384 queries against 17759 keys (`q16384_p20000_n2_k17759`,
    `sm_scale` 1/sqrt(192)), one query against 17759 keys (`q1_p20000_n2_k17759`), and 56 sequences, the most
    `len_indptr` allows, with cached prefixes of 0 to 6000 keys (`q6470_p20000_n57_k16993`, `sm_scale` 0.5);
  - key counts at powers of two from 16 to 16384 and at 3 or 5 times one (`q4_p20000_n4_k17664`,
    `q16_p20000_n13_k17744`);
  - `sm_scale` set by the case: 8.0 (`q2010_p20000_n6_k17759`) and -8.0 (`q2309_p8000_n7_k7010`, and
    `q5_p20000_n6_k17588`: one query per sequence against 64 to 12000 keys), whose logits pass float32 `exp`'s
    range; 0.0 (`q134_p1000_n4_k383`), a uniform softmax over each row's visible keys; 0.25
    (`q2203_p100_n4_k4000`, whose 4000 page entries over a 100-page cache repeat pages within and across
    sequences); 11 x 2^117 (`q56_p100_n57_k56`, 56 sequences of one query and one key);
  - logits at the domain's edge (`EDGE` below) on paths a kernel may pick by the batch's largest query run and
    key range: 5 x 2^119 with up to 8 queries and keys (`q37_p20000_n8_k37`), and 2^121 with one query per
    sequence (`q7_p40000_n8_k11005`) and runs of up to 8 (`q30_p40000_n7_k9003`), 16 (`q45_p40000_n6_k6033`), 64
    (`q165_p40000_n6_k2145`) and 32 queries (`q75_p40000_n5_k9086`) against 9000, 8977, 6000, 2000 and 9013 keys.
- The largest timed case is `q16384_p989669_n2_k16387` (one sequence of 16384 queries against 16387 keys); the
  largest checked case is `q16384_p20000_n2_k17759`.

## Inputs

- `q_nope`, `q_pe`, `ckv_cache` and `kpe_cache` are standard normal, rounded to bf16.
- `inputs.py` builds the tables: `RECORDED` holds the published ones; `ADDED` holds each added case's `qo_indptr`
  and `kv_indptr`, and its page ids are drawn after the queries and caches: distinct pages in random order, or
  pages with repeats where the case lists more entries than the cache has pages. In an added case a drawn page
  whose `ckv` row holds an exact zero moves to the next page whose row holds none, and one whose logits with a row
  of its sequence would pass ±2.34e38 to the next page that holds no exact zero and keeps them within it.
- `EDGE` takes its cases' page ids in order from that permutation, each the first left that holds no exact zero,
  keeps its logits with every row of the case within ±2.34e38 and meets its key's target: key 0 of some sequences
  without a cached prefix (named in each `source`) gives their first row, which sees only that key, a logit of at
  most -2.2e38 in some head, others one of at least 2.2e38, and each key's logit lies at least 1e-3 x
  `sm_scale` from the largest logit of the keys before it in every head of every row that sees it.
- A case in neither table has `len_indptr - 1` equal sequences of `max_qo_len` queries and `max_kv_len` keys over
  drawn page ids, which its axes must agree with.
- On the scored draws (float64 from the bf16 inputs, every row and head), the row maxima of the scaled logits lie
  between -7.79 and 24.22 in the published cases, between -38.71 and 73.76 in `q6470_p20000_n57_k16993`, between
  -353.01 and 1232.25 in `q2010_p20000_n6_k17759`, between -591.03 and 1100.17 in `q2309_p8000_n7_k7010` and
  between 304.05 and 890.45 in `q5_p20000_n6_k17588` (for a negative scale a row's largest logit comes from its
  smallest `q . k`) and between -2.3386e38 and 2.3399e38 in the `EDGE` cases; in `q56_p100_n57_k56` each row's only
  logit lies between -1.32e38 and 1.47e38.

## Comparison

- `lse` uses `sqnr` with `min_db: 115` instead of the default, against the reference rounded to float32. The
  default bound (twice the baseline's error, or its row's RMS over the 16 heads, plus one float32 rounding) is out
  of reach where that error is nearly zero for correct float32 kernels that form the log-sum-exp in another
  order: with `sm_scale` 0 (`q134_p1000_n4_k383`) every head of a row has the same `lse`, log2 of its visible key
  count, which the baseline's float32 `log` meets almost exactly, and a kernel taking it as ln times log2(e)
  needed `k` 37.018 there. The baseline's own `lse` SQNR on the scored draws is at least 135.14 dB.
- `output` keeps the default bound, which rejects a kernel that rounds the softmax weights to bf16 before the
  product with `ckv`, as FlashInfer's kernels do, on 75 of the 98 scored draws. One that multiplies `q_nope` and
  `q_pe` by `sm_scale` x log2(e) in float32 before the dot products returns non-finite values on both scored
  draws of every `EDGE` case.
