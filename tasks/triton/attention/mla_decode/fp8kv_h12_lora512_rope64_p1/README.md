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
  all of it. Queries and cache rows are standard normal (the cache rounded to FP8).
- **Workloads:** the decode CUDA-graph batches Kimi-K3 serving ran (1-256) are timed at ctx =
  min(longest served context, 655360 / batch): 100000 at batches 1-4, 9000-81920 at 8-72 and 2000 at
  128 and 256. Batch 1 at ctx 1100 (a single 1024-token request's decode) makes the timed sizes span
  100x. Short and odd shapes are correctness-only, as are the declared maximum context (131072 at
  batches 1 and 5), batch 256 at 2560, and one step at a YaRN-scaled `softmax_scale`.
- **Bounds:** default `baseline_relative`. Rounding the query to FP8 for the latent dot puts the
  baseline at a relative L2 error of about 3-4% against the float64 reference (measured on
  MI355X); that and the bfloat16 probability cast before the P.V dot are part of the baseline's
  error budget.
