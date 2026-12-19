# Attention prologue (decode), Qwen3.5-397B TP4: q/gate split, Gemma QK RMSNorm, interleaved M-RoPE, FP8 KV-cache write

The step between the QKV projection and attention in Qwen3.5-397B-A17B-FP8's full-attention layers
at tensor parallel 4 on MI355X: the split of each query head's q and output-gate halves, per-head
Gemma RMSNorm (`1 + weight`) of q and k, multimodal rotary embedding over the first 64 of 256 dims
(theta 1e7, sections 11/11/10 interleaved across time, height and width positions), and the FP8 E4M3
write of k and v into the paged cache (8 query heads, 1 KV head).

- **Baseline:** three Triton kernels vendored unchanged from SGLang v0.5.18 and launched one after
  another, as the deployed model runs them on HIP: the fused q/k Gemma RMSNorm with the gate copy,
  the multimodal rotary kernel and the FP8 cache write. The norm writes straight into the outputs
  and the rotation works in place, so the baseline adds no copies.
- **Scenario:** one token per sequence at time positions between 2304 and 9216, spread
  deterministically, with height and width positions drawn independently up to 9216 (in text-only
  serving all three are equal; distinct rows check each frequency reads the right one). Each token
  is written to a free slot scattered through a pool of one token per page (`inputs.py`). Every slot
  holds random FP8 bytes, so a write outside the token's slot fails the cache comparison.
  `cos_sin_cache` is SGLang's rotary table, computed as its RotaryEmbedding computes it. SGLang's
  backend passes unit FP8 scales; the inputs use 0.5 or 2 for each of `k_scale` and `v_scale`, so a
  kernel that ignores them fails (the kernel's work does not depend on their value).
- **Workloads:** the decode CUDA-graph batches Qwen3.5 serving ran (1-256), all timed; 3, 100,
  101, 255, 1001 and 2048 tokens and a batch of 3 with `eps` 1.0 are correctness-only.
- **Bounds:** `baseline_relative` on q, k and both whole caches; `exact` on gate, a plain copy.
  The reference returns the exact float64 q and k. The baseline rounds to bfloat16 after the norm
  and rotates in bfloat16 arithmetic (SGLang's kernel rounds each product and their difference), so
  its error on the rotated dims is larger than one rounding; that error sets the allowance. The
  reference's key cache is the FP8 cast of k rounded to bfloat16 after the norm and once more after
  an exact rotation; the baseline's differs from it at about 0.5% of the written elements at the
  served batch sizes, inside the bound. Known limit: the allowance follows the baseline's own
  error pattern element by element, so a kernel that rotates in float32 and rounds once, which is
  more accurate than the baseline, is rejected on q and k in most cases (measured on MI355X: every
  case from batch 8 up, a few to a few hundred elements at 1.2-1.7x the bound).
