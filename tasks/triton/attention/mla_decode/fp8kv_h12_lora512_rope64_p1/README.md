# MLA decode, Kimi-K3 TP8: 12 heads, FP8 latent cache, page size 1

One decode step of absorbed multi-head latent attention as Kimi-K3 (MXFP4) runs it at tensor
parallel 8 on MI355X: 12 query heads per GPU, one 576-wide query token per sequence
([kv_lora 512 | rope 64], bfloat16) against a single latent KV head stored as float8_e4m3fn in a
token-granular cache (page size 1, unit cache scale). The value is the 512-wide latent part of the
same cache row. `kv_indptr`/`kv_indices` list each sequence's cache rows, which are scattered across
the 655360-token pool (row 0 is SGLang's padding row). `num_kv_splits` is the scheduler's
per-sequence split hint; an implementation may use or ignore it, since the result must not depend
on it.

- **Baseline:** SGLang's two-stage split-KV Triton decode attention on its MLA path, as SGLang
  v0.5.18 (commit `71de97b2`) runs it for this deployment with the Triton attention backend: the
  grouped stage-1 kernel scores the latent part with an FP8 dot (the query is rounded to FP8, as
  SGLang does) and the RoPE part with a bfloat16 dot, accumulates the transposed latent key tile as
  the value, and writes per-split partials and log-sum-exps; stage 2 merges them. It was vendored
  from `python/sglang/kernels/ops/attention/decode_attention.py` and reduced to this scenario's path
  (Lk 576, page size 1, BLOCK_N 16, 4 warps, 1 stage, the HIP launch hints; no logit cap, xai
  temperature, score_mod, PDL, sinks, larger pages or the off-by-default gfx950 forced-split
  tuning). The split cap is 256, what the backend derives for MLA from 256 compute units and the
  1048576-token context bound; the generator reproduces `get_num_kv_splits_triton`. The scratch
  buffers are allocated inside `run()`.
- **Scenario:** `ctx` is the longest sequence; the others are uniformly ragged between half and
  all of it. Queries and cache rows are standard normal (the cache rounded to FP8). At the
  default scale the logits then have a standard deviation near 1.7, so the attention is spread
  over many tokens (about ctx / 18); peaked attention, where a few tokens hold most of the
  weight, is exercised only weakly, by the YaRN-scaled case.
- **Workloads:** the decode CUDA-graph batches Kimi-K3 serving ran (1-256) are timed at ctx =
  min(longest served context, 655360 / batch): 100000 at batches 1-4, 9000-81920 at 8-72 and 2000 at
  128 and 256. Batch 1 at ctx 1100 (a single 1024-token request's decode) makes the timed sizes span
  100x. Short and odd shapes are correctness-only, as are the declared maximum context (131072 at
  batches 1 and 5), batch 256 at 2560, and one step at a YaRN-scaled `softmax_scale`. Two more
  correctness-only steps check the softmax against overflow: one-token contexts at `softmax_scale`
  1.5 (batch 256) and 8 (batch 4) have logits of about +-125 and +-500, past the float32 exp range.
  No served step reached such logits. With one cached token the result is that token's latent row
  exactly, so the baseline is exact there, and a softmax or split merge that skips the max
  subtraction returns inf or NaN. Two more overflow steps at `softmax_scale` 8 check the running
  maximum: batch 16 with contexts of 32-64 tokens, which span the two KV splits of a sequence (a
  split holds at least 32 tokens), and batch 8 with contexts of 500-1000 tokens, which span many
  tiles and splits. Random contexts cannot be used at such scales, because the baseline's FP8
  query rounding decides near-ties wrongly there (13-14 dB at batch 256, ctx 64, measured in the
  QA audit). So at `softmax_scale` 1 and above the generator exchanges the tokens of every
  multi-token context for unused cache rows, chosen one by one so that for every head the
  largest logit leads the second largest by more than 100, and puts them in random order. One
  token then holds all the weight of a head, the result is its latent row exactly, and a merge
  or a softmax that keeps an earlier maximum instead of the running one returns inf or NaN. The
  generator does this for contexts of up to 1024 tokens and raises an error beyond. Between
  about 0.14 and 1 there is no such anchor: the baseline is at 23.5 dB at `softmax_scale` 0.25
  and 21.1 dB at 0.5 (batch 8, ctx 2000, measured in the QA audit), below the 25 dB floor, so
  no case uses those scales.
- **Bounds:** default `baseline_relative`. Rounding the query to FP8 for the latent dot puts the
  baseline at a relative L2 error of about 3-4% against the float64 reference (measured on
  MI355X); that and the FP8 rounding of the probabilities before the P.V dot are part of the
  baseline's error budget. Both grow with the logit magnitude: on the YaRN-scaled case the
  baseline is about 0.5 dB above the 25 dB baseline sanity floor on one of its two draws (28-31 dB
  on the other cases, measured in the QA audit on MI355X), so the baseline is an accuracy anchor
  only up to about that `softmax_scale` (0.13); the four overflow cases above are exact because
  one token holds all the weight. The bound holds every element to twice the baseline's own
  error, with no violations allowed, so it follows the baseline's rounding pattern element by
  element and not only its accuracy: an implementation has to round as the baseline does or
  remove both FP8 roundings. Measured on MI355X: without both it is at 0.32x the bound in every
  case; without only one of them (bfloat16 probabilities, or a bfloat16 query dot) it is more
  accurate overall but fails 6-8 of the cases, with up to 0.09% of the elements at most 1.5x the
  bound.
