# gqa_paged_prefill_causal_h16_kv1_d128_ps64 (FlashInfer Trace)

Batched Grouped Query Attention prefill with a paged KV cache (page_size=64). Causal mask applied. From Qwen3 235B A22B at TP=4. 16 q-heads, 1 kv-heads, head_dim=128. Sequence b has the query rows qo_indptr[b]:qo_indptr[b+1] and kv_len[b] keys: the tokens of pages kv_indices[kv_indptr[b]:kv_indptr[b+1]], every page full except the last, which holds kv_last_page_len[b] tokens (all page_size without that input). Row i of the sequence sees key j when j < i + 1 + kv_len[b] - q_len[b] (causal, aligned to the last key); query head h uses KV head h // (num_qo_heads // num_kv_heads), output = softmax(sm_scale * q . K^T) . V, computed in float32 with the output rounded to bfloat16; lse is the base-2 log-sum-exp of the scaled logits. max_qo_len and max_kv_len are not in the FlashInfer definition: they are the batch's largest query and KV lengths, given on the host as flash-attn's varlen API (max_seqlen_q, max_seqlen_k) and FlashInfer's plan() have them.

## Census origin

- Census record: subset `fi`, definition `gqa_paged_prefill_causal_h16_kv1_d128_ps64`.
- Imported from `flashinfer-ai/flashinfer-trace` at `da915083d4c7c5e61aa3005e3d17ae488e0fc71c` (`definitions/gqa_paged/gqa_paged_prefill_causal_h16_kv1_d128_ps64.json`, Apache-2.0).
- The definition's model tags: qwen3-235b.

## Interface

The task adds two int32 scalars to the definition's inputs, `max_qo_len` and
`max_kv_len`: the batch's largest query and KV lengths, which flash-attn's varlen API and
FlashInfer's `plan()` also have on the host. A graph-captured kernel needs them to size its
work without reading the tables back. Each case sets them; the reference checks them.

## Baseline

The reference loops over sequences on the host, which a captured graph cannot replay,
so the baseline computes the same float32 math over tiles of one sequence's query rows, each against
that sequence's keys padded to `max_kv_len`. On the published cases the padding costs at most 2.63x
the reference's per-sequence products, on the added ones at most 36.85x.

## Reference

The definition's reference in float64 (`torch.float32` and `torch.bfloat16` become
`torch.float64`, floating inputs are promoted), so `output` and `lse` are unrounded.

## Comparison

`output` uses the default `baseline_relative` bound (`k: 2`). `lse` uses `sqnr` with
`min_db: 110`, against the reference rounded to float32; until 2026-12-10 it used
`baseline_relative` with `k: 8` and `max_violation_fraction: 0.0001`, as the importer set it. That
bound allows each `lse` element 8 times the baseline's own error there, or its row's RMS over the 16
heads, plus one float32 rounding, and correct float32 kernels exceeded it on cases added on
2026-12-10: with `sm_scale` 0.0 (`n4_q44_k4_p10`) every head of a row has the same `lse`, log2 of
the row's visible key count, which the baseline's float32 `log` meets nearly exactly, and kernels 1,
3, 4 and 6 below needed `k` up to 37.02 there; elsewhere kernel 6 up to 28.03 (on
`n2_q969_k969_p6284`) (`k` needed being the largest (|err| - u |y|) / max(|baseline err|, row RMS)
over a case's elements, u the float32 unit roundoff). Six Triton kernels were measured, each one
program per sequence, query tile and query head that walks the page table with an online softmax in
float32, scaling the logits by `sm_scale` once they are summed, after a first launch that writes
every row's `output` 0 and `lse` -inf: (1) bf16 q and k into `tl.dot` with float32 accumulation over
64-key blocks and 32-row query tiles, `exp`, P and V in float32 into `tl.dot`
(`input_precision="ieee"`), `lse` = (m + log l) / ln 2; (2) kernel 1 with the logits times
`sm_scale` x log2(e), Triton's `tl.exp2` and `lse` = m + log2 l (FlashInfer's form); (3) kernel 1
with float32 q and k into `tl.dot` (`ieee`) over 32-key blocks; (4) kernel 1 over 16-key blocks and
16-row tiles; (5) kernel 2 over 128-key blocks and 64-row tiles; (6) one key per step over 16-row
tiles, float32 q.k products summed by `tl.sum`, every running sum adding one term at a time. Over
every scored draw and the fresh draws named under Workloads, kernels 1-5 have an `lse` SQNR of at
least 135.94 dB (kernel 3, on `n2_q1_k1_p16`), kernel 6 of at least 129.79 dB (on
`n2_q969_k969_p6284`) and the baseline of at least 137.84 dB (on `n2_q1_k1_p16`); `min_db: 110` is
19.79 dB below the lowest. All six kernels pass `output` on every draw run (1237 fresh draws besides
the scored ones). The definition's reference evaluated in float32 (as the QA calibration probe runs
it) passes both bounds on every draw run, its `lse` SQNR at least 137.06 dB. Kernel 1 with P rounded
to bf16 before P @ V fails `output` on 19 of the 20 published cases on some scored draw: it computes
at reduced precision, since the contract computes in float32. A kernel that writes `lse` in base e
reads at most 10.27 dB on the added cases' scored draws. `sqnr` judges a case's whole `lse`: an
error confined to a share s of its elements passes while its RMS there stays below 10^(-110/20) /
sqrt(s) of the case's `lse` RMS, so an `lse` defect confined to a few rows of a large case passes
when `output` is right there.

## Workloads

20 published workloads, one per distinct axes, are correctness cases, each naming its
workload UUID. `inputs.py` reproduces each one's recorded tables exactly. In every recorded table
`qo_indptr` equals `kv_indptr` (each sequence lists as many pages as it has queries), both start at
0 and end at `total_q`, which equals `num_kv_indices`, and every sequence's `kv_last_page_len` is 1
(the entry past the last sequence 0), so a sequence of q queries has 64 (q - 1) + 1 keys, its last
page holding one token, and each table's page ids are one ascending run; sequences hold 1 to 340
queries, batches 1 to 15 sequences, and every published workload uses `sm_scale` 0.0883883461356163
(1/sqrt(128) in float32). 16 cases are timed, all of them published ones: every published case is
estimated at 10 us or more of baseline time, and the importer times 16 of them spread evenly on a
log scale of the product of their axes, keeping both ends; it adds sizes only to reach four timed
cases spanning 100x, which these already do.
12 correctness-only cases were added on 2026-12-10, each saying so in its `source`, which lists its
sequences' query lengths, page counts, last-page lengths and key lengths: `inputs.py`'s `ADDED`
gives their `qo_indptr`, `kv_indptr` and `kv_last_page_len` (its entry past the last sequence 0, as
in the recorded tables; for `n7_q159_k14_p40` the sequences, whose order is drawn per seed), and
their page ids are drawn after the queries, keys and values (and that order), distinct and in random
order except in `n4_q251_k210_p64`, which lists 210 entries over 64 cache pages and so draws them
with repeats. No sequence has fewer keys than queries; their last pages hold 1 to 64 tokens, full
pages included; some sequences are fresh prefill (as many keys as queries), the others have cached
prefixes, and some have no queries (some of those no pages either).
`n9_q407_k28_p100` sets `sm_scale` to 0.1767766922712326 (twice the recorded value) over eight
sequences whose cached prefixes hold 0 to 800 keys; `n6_q868_k166_p400` sets it to 8.0, so that
logits pass float32 `exp`'s range (it overflows above about 88.72) and row maxima spread over
hundreds (from -235.32 to 546.10, float64 from the bf16 inputs over every row and head of both
scored draws); `n6_q436_k63_p200` sets it to -8.0, so that a row's largest logit comes from its
smallest q.k (row maxima -260.51 to 525.93); `n9_q11_k7_p16` sets it to 2^121 over sequences of 1 to
5 keys, so that every logit of some rows lies below -1e37 (at least 33 (row, head) pairs per scored
draw; row maxima -7.15e37 to 8.38e37); `n4_q44_k4_p10` sets it to 0.0, a uniform softmax over each
row's visible keys; `n12_q538_k513_p1413` and `n3_q7_k512_p612` hold sequences of every power of two
from 16 to 32768 keys (fresh prefill up to 256 keys, 7 queries against the longer ones; one sequence
of `n3_q7_k512_p612` is empty), so that a sequence's key count is an exact multiple of every
power-of-two block up to it; `n2_q969_k969_p6284` holds one fresh sequence of 969 queries against
62016 keys, `total_q`, `num_kv_indices` and `num_pages` at their maxima (969 queries and 62016 keys
are the longest the interface allows); `n16_q425_k59_p123` holds 15 sequences (`len_indptr` at its
maximum), one of 400 queries against 2519 keys among short ones of 0 to 4 queries, with `sm_scale`
0.125; `n7_q159_k14_p40` draws its 6 sequences' order per seed (a permutation drawn after the
queries, keys and values), so that its tables differ between draws; `n6_q121_k16_p30` has rows and
page entries outside every sequence: its `qo_indptr` starts at 3 and ends 5 rows short of `total_q`,
its `kv_indptr` starts at 2 and ends 3 entries short of `num_kv_indices`, and the reference and the
baseline give those rows `output` 0 and `lse` -inf; and `n4_q251_k210_p64` lists more page entries
than the cache has pages, with `sm_scale` 0.125.
On both scored draws, measured with Triton kernels through the evaluator's comparison: one that
reads a sequence's pages as one ascending run from its first page id fails both outputs of every
added case but `n9_q11_k7_p16` and `n4_q44_k4_p10`; one that reads every key from a sequence's first
page fails both outputs of every added case but `n9_q11_k7_p16` and `n4_q44_k4_p10` and `output` of
`n4_q44_k4_p10`; one that aligns the causal mask to the first key (row i sees key j when j <= i)
fails both outputs of every added case; one that reads a sequence's page range through `qo_indptr`
fails both outputs of every added case but `n2_q969_k969_p6284`; one that gives every sequence the
offset `max_kv_len` - `max_qo_len` fails both outputs of every added case but `n3_q7_k512_p612` and
`n2_q969_k969_p6284`; one that takes sequence b's query rows from row b x `max_qo_len` fails both
outputs of every added case but `n2_q969_k969_p6284`; one that gives every sequence `max_kv_len`
keys fails both outputs of every added case but `n3_q7_k512_p612` and `n2_q969_k969_p6284`; one that
hard-codes the default `sm_scale` (1/sqrt(128)) fails both outputs of `n9_q407_k28_p100`,
`n6_q868_k166_p400`, `n6_q436_k63_p200`, `n9_q11_k7_p16`, `n4_q44_k4_p10`, `n16_q425_k59_p123` and
`n4_q251_k210_p64`; one that takes an `sm_scale` of 0 as unset (1/sqrt(128)) fails both outputs of
`n4_q44_k4_p10`; one that takes every last page as full fails both outputs of every added case but
`n3_q7_k512_p612` and `n2_q969_k969_p6284`; one that takes every sequence's last page to hold
`kv_last_page_len[0]` tokens fails both outputs of every added case but `n3_q7_k512_p612` and
`n2_q969_k969_p6284`; one that takes every last page to hold one token fails both outputs of every
added case; one that caps a sequence's keys at `num_pages` x 64 fails both outputs of
`n4_q251_k210_p64`; one that never rescales its accumulator by exp(m_old - m_new) fails `output` of
every added case but `n9_q11_k7_p16` and `n4_q44_k4_p10`; one that exponentiates the scaled logits
without subtracting the row maximum fails both outputs of `n6_q868_k166_p400`, `n6_q436_k63_p200`
and `n9_q11_k7_p16`; one that subtracts one constant from every row instead (each of -600 to 1000 in
steps of 10) fails both outputs of `n6_q868_k166_p400`, `n6_q436_k63_p200` and `n9_q11_k7_p16`; one
that clamps the logits at 88 instead fails both outputs of `n6_q868_k166_p400`, `n6_q436_k63_p200`
and `n9_q11_k7_p16`; one that subtracts the maximum of a row's first B visible keys and never
rescales (each power of two B from 16 to 4096) fails both outputs of `n6_q868_k166_p400`; one that
subtracts the maximum of the first half, or quarter, of a row's visible keys and never rescales
fails both outputs of `n6_q868_k166_p400`, `n6_q436_k63_p200` and `n9_q11_k7_p16`; one that takes
the row maximum over keys the causal mask hides too fails both outputs of `n6_q868_k166_p400`,
`n6_q436_k63_p200` and `n9_q11_k7_p16`; one that takes the maximum of the unscaled products times
`sm_scale` fails both outputs of `n6_q436_k63_p200`; one that scales by |`sm_scale`| fails both
outputs of `n6_q436_k63_p200`; one that starts its running maximum at 0 fails both outputs of
`n6_q868_k166_p400`, `n6_q436_k63_p200` and `n9_q11_k7_p16`; one that masks with, and starts its
running maximum at, a finite -1e4, -1e30 or -1e37 fails both outputs of `n9_q11_k7_p16`; one that
rounds the scaled logits to bf16 fails both outputs of `n9_q407_k28_p100`, `n6_q868_k166_p400`,
`n6_q436_k63_p200`, `n12_q538_k513_p1413`, `n16_q425_k59_p123`, `n7_q159_k14_p40`, `n6_q121_k16_p30`
and `n4_q251_k210_p64`, `output` of `n3_q7_k512_p612` and `n2_q969_k969_p6284` and `lse` of
`n9_q11_k7_p16`; one that writes `lse` in base e fails `lse` of every added case; one that runs
max(E - 1, 0) // B full blocks of B keys and then a tail of E % B keys, losing a query tile's last
block when B divides its key range E (each power of two B from 16 to 2048) fails both outputs of
`n12_q538_k513_p1413` and `n3_q7_k512_p612`; one that splits a query tile's key range E into E // C
+ 1 partitions of C keys, normalizes each and merges an empty one as 0/0 (C = 256, 512, 1024, 2048
and 4096) fails `output` of every added case but `n9_q11_k7_p16` and `n4_q44_k4_p10`; one that keeps
only a sequence's first C keys (C = 4096, 8192, 16384, 32768 and 61952; 62016 keys is the longest
sequence the interface allows) fails both outputs of `n2_q969_k969_p6284`; one that runs only a
sequence's first C query rows (C = 256 and 512) fails both outputs of `n2_q969_k969_p6284`; one that
leaves rows outside every sequence unwritten fails both outputs of `n6_q121_k16_p30`; one that caps
a sequence's keys, or its query rows, at 2, 4 or 8 times the batch's mean fails both outputs of
`n16_q425_k59_p123`; and one that keeps the tables of its first call per batch size, query count and
entry count (state across calls) fails `n7_q159_k14_p40` on the second draw.
Run as Triton candidates through `evaluate candidate correctness` on the added cases that reject
them, the kernels with pages read as one run, the first page only, one-token last pages,
`kv_last_page_len[0]` for every sequence, full last pages, the default `sm_scale`, no max
subtraction, pages through `qo_indptr`, query rows from b x `max_qo_len`, a maximum frozen after
2048 keys, `num_pages` as a length bound, the first 512 query rows only and rows outside every
sequence left unwritten fail there, while kernel 1 passes it on every case and kernel 2 on every
added case.
The baseline, the definition's reference evaluated in float32 and the six float32 Triton kernels
named under Bounds pass every case on both scored draws, and these fresh draws: `n9_q407_k28_p100`
100 (seeds 700000 to 700099); `n6_q868_k166_p400` 100 (seeds 710000 to 710099);
`n12_q538_k513_p1413` 4 (seeds 720000 to 720003); `n9_q11_k7_p16` 200 (seeds 730000 to 730199);
`n2_q969_k969_p6284` 6 (seeds 750000 to 750005); `n4_q44_k4_p10` 100 (seeds 760000 to 760099);
`n3_q7_k512_p612` 4 (seeds 770000 to 770003); `n6_q436_k63_p200` 100 (seeds 780000 to 780099);
`n4_q251_k210_p64` 100 (seeds 800000 to 800099); `n16_q425_k59_p123` 20 (seeds 810000 to 810019);
`n2_q1_k1_p16` 100 (seeds 900000 to 900099); `n2_q5_k5_p2873` 100 (seeds 910000 to 910099);
`n2_q6_k6_p7` 100 (seeds 920000 to 920099); `n16_q969_k969_p4166` 3 (seeds 930000 to 930002);
`n7_q159_k14_p40` 100 (seeds 840000 to 840099); `n6_q121_k16_p30` 100 (seeds 850000 to 850099).
Queries, keys and values are standard normal.
Operator: `gqa_paged_prefill`.
