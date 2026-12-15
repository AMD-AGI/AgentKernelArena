# MLA absorbed value projection, GLM-5.2 TP4: 16 heads, latent 512 -> V 256, FP8 weight

After MLA attention in latent space, each head's 512-wide output is projected to its 256-wide
value with the head's slice of the FP8 `w_vc` (one per-tensor scale), giving the O projection's
input. GLM-5.2 runs this at tensor parallel 4 on MI355X after every decode step and after the
absorbed sparse-MLA prefill its DSA backend uses for requests longer than 2048 tokens.

- **Baseline:** AITER's batched FP8 GEMM as SGLang v0.5.18 calls it: one program per (head, tile)
  quantizes each 128-wide group of a latent row to FP8 on the fly (scale = group amax / 448),
  accumulates FP8 dot products scaled per group, applies the weight scale and stores bfloat16,
  token-major. Tile sizes follow AITER's default gfx950 table for this kernel by token count:
  the AITER revision SGLang v0.5.18 pins has no table tuned for N=256, K=512. Later AITER
  revisions add one, so this baseline is the v0.5.18 configuration and a candidate may gain from
  tile tuning alone.
- **Scenario:** standard normal bfloat16 latents, standard normal FP8 weights, a per-tensor
  weight scale in [0.02, 0.04). The FP8 weight codes therefore stay within about +-5 of the +-448
  range (a per-tensor-quantized production weight spans it, with a smaller scale), so the
  intermediate sums are smaller than in production, and no 128-wide latent group is all zero, so
  the floor on the per-group activation scale is not exercised.
- **Workloads:** the 16 forward sizes that carried the most of the deployment's served work, 4-256
  and 1024-16384 tokens, are timed; 1, 3, 17, 77, 255, 1000 and 5000 tokens are correctness-only.
  Three more correctness-only cases, 16385, 32768 and 131072 tokens, go past the largest served
  forward up to the interface maximum.
- **Bounds:** default `baseline_relative`. The float64 reference does not round the latent to FP8;
  the baseline's per-group FP8 quantization is its error budget. The bound follows that error
  element by element, so an implementation has to quantize the latent on the baseline's grid
  (128-wide groups, scale = group maximum / 448) or keep it in higher precision. The QA audit
  measured a per-group scale rounded up to a power of two: its error is as large as the
  baseline's (2.67% against 2.58%) but independent of it, and it fails all 26 cases (about 3%
  of the elements, 1.8-3.3x the bound).
