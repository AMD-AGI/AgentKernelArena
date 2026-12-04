# MLA absorbed value projection, GLM-5.2 TP4: 16 heads, latent 512 -> V 256, FP8 weight

After MLA attention in latent space, each head's 512-wide output is projected to its 256-wide
value with the head's slice of the FP8 `w_vc` (one per-tensor scale), giving the O projection's
input. GLM-5.2 runs this at tensor parallel 4 on MI355X after every decode step and after the
absorbed sparse-MLA prefill its DSA backend uses for requests longer than 2048 tokens.

- **Baseline:** AITER's batched FP8 GEMM as SGLang v0.5.18 calls it: one program per (head, tile)
  quantizes each 128-wide group of a latent row to FP8 on the fly (scale = group amax / 448),
  accumulates FP8 dot products scaled per group, applies the weight scale and stores bfloat16,
  token-major. Tile sizes follow AITER's default gfx950 table for this kernel by token count.
- **Scenario:** standard normal bfloat16 latents, standard normal FP8 weights, a per-tensor
  weight scale in [0.02, 0.04).
- **Workloads:** the 16 forward sizes that carried the most of the deployment's served work, 4-256
  and 1024-16384 tokens, are timed; 1, 3, 17, 77, 255, 1000 and 5000 tokens are correctness-only.
- **Bounds:** default `baseline_relative`. The float64 reference does not round the latent to FP8;
  the baseline's per-group FP8 quantization is its error budget.
