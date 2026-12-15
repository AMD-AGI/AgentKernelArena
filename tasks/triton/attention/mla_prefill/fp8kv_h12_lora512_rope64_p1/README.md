# MLA chunked prefill, Kimi-K3 TP8: 12 heads, FP8 latent cache, page size 1

One chunked-prefill attention step of absorbed multi-head latent attention as Kimi-K3 (MXFP4) runs it
at tensor parallel 8 on MI355X: 12 query heads per GPU, `tokens` fresh tokens with 576-wide
bfloat16 queries ([kv_lora 512 | rope 64]) and one shared 576-wide bfloat16 latent key each, split
across `requests` requests. Each request also has `prefix` earlier tokens stored as float8_e4m3fn in
a token-granular cache (page size 1, unit cache scale). The value is the 512-wide latent part of the
same key, for fresh and cached tokens alike. `qo_indptr` gives each request's fresh rows,
`kv_indptr`/`kv_indices` its cache rows, which are scattered across the 655360-token pool (row 0 is
SGLang's padding row).

- **Baseline:** SGLang's Triton extend attention on its MLA path, as SGLang v0.5.18 (commit
  `71de97b2`) runs it for this deployment with the Triton attention backend. One program covers 64
  fresh rows of one request and one head; it first streams the request's cached prefix in tiles of
  32 rows (the query and the probabilities are rounded to FP8 for those dots, as SGLang does), then
  the request's own fresh tokens causally in bfloat16, with one running softmax across both. It was
  vendored from `python/sglang/kernels/ops/attention/extend_attention.py` and reduced to this
  scenario's path (Lq 576, page size 1, causal, the gfx950 Triton >= 3.7 tile sizes and the HIP
  launch hints; no custom masks, sliding window, logit cap, score_mod, sinks or larger pages). The
  launch grid uses the longest request's fresh length, ceil(tokens / requests) under the even split.
- **Scenario:** the fresh tokens are split as evenly as possible across the requests (the first
  `tokens % requests` requests get one more), every request has the same prefix length, and
  queries, keys and cache rows are standard normal (the cache rounded to FP8). At the default
  scale the logits then have a standard deviation near 1.7, so the attention is spread over
  thousands of keys; peaked attention, where a few keys hold most of the weight, is not
  exercised.
- **Workloads:** the served prefix chunks that carried the most work are timed: 8192 tokens in one
  request over prefixes of 33000-94000 tokens and in two requests over 98000, 4096 tokens over 98000
  and 2048 over 49000. One 1024-token chunk over an 8192-token prefix makes the timed sizes span
  100x. Small and odd shapes are correctness-only, as is one chunk at a YaRN-scaled `softmax_scale`.
  Two more correctness-only cases repeat timed shapes at a `softmax_scale` below the default
  (1024 tokens over 8192 at 0.0625, 8192 over 33000 at 0.05), so that the scale is also read on
  the long chunks; the YaRN-scaled case is short because the baseline is not accurate enough at
  that scale on long prefixes.
  Three more correctness-only cases pair few fresh tokens or many requests with long prefixes: 8
  one-token requests over 65536 cached tokens each, 6 requests over 20000, and a final two-token
  chunk over 50000.
- **Bounds:** `baseline_relative` with the default `k` and `max_violation_fraction: 0.000005`.
  Rounding the query and the prefix probabilities to FP8 puts
  the baseline at a relative L2 error of a few percent against the float64 reference; that is part
  of the baseline's error budget. The error grows with the logit magnitude: the baseline is at
  27.5-40 dB against the reference at the default `softmax_scale` and at 25.3-25.6 dB, just above
  the 25 dB baseline sanity floor, on the YaRN-scaled case (measured in the QA audit on MI355X).
  It is an accuracy anchor only up to about that scale (0.13), and only on short prefixes there,
  so no long-prefix case uses a larger scale. The bound holds every element to twice the
  baseline's own error, so it follows the baseline's rounding pattern element by element and
  not only its accuracy: an implementation has to round as the baseline does or remove both
  FP8 roundings. Measured on MI355X: without both it stays within 0.66x the bound in every
  case; without only the probability rounding it fails 25 of the 26 cases (up to 1% of the
  elements, at most 2.8x the bound), and without only the query rounding 23 (0.06%, 1.8x),
  although both are more accurate than the baseline overall. The QA audit measured the same for
  the way SGLang v0.5.20 rounds the probabilities in this kernel (scaled by the FP8 maximum
  before the cast, so that small probabilities are not flushed to zero): it is as accurate as
  the baseline and fails 25 of the 26 cases (up to 3% of the elements, at most 4.5x).

  The violation fraction covers a disturbance from outside the task, not an implementation's
  rounding. On MI355X the baseline is bitwise repeatable while the node is otherwise quiet: no
  difference in more than 470,000 launches of the 8192-token cases. When another process starts
  or ends GPU work on the same node (on another GPU is enough), a launch in flight can return a
  few of its 64-row blocks about 0.1-0.5% off. With one such process every 1.3 s, a loop of
  launches returned a changed output about every 5 s, and none in the quiet minutes before and
  after; a plain elementwise PyTorch operator in the same loop never changed. The workers of a
  parallel run start and end processes all the time, and a timed case replays several hundred
  launches of 21-55 ms each. In 6 of 16 audits that ran eight at a time, an exact copy of the
  baseline then had 2-16 of its 50 million elements over the bound, by at most 1.5x. The
  fraction admits up to 251 such elements in an 8192-token case, fewer than half a row and each
  within 16x the bound, and none in a case with fewer than 200,000 elements.
