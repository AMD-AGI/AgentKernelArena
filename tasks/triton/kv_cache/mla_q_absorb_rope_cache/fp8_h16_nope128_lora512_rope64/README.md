# MLA decode query absorption, RoPE and FP8 cache write, DeepSeek-R1 TP8

The step before paged MLA decode attention for DeepSeek-R1 FP8 at tensor parallel 8 on MI355X: 16
query heads per GPU, each token's 128-wide nope query absorbed into the 512-wide latent space
through the FP8 weight `w_kc`, the 64-wide rope parts of the query and the new key rotated (GPT-J
style, DeepSeek's YaRN tables), the joined [absorbed | rope] query written as FP8 for the attention
kernel, and the new token's [latent | rope] row written to its slot of the FP8 latent cache,
divided by `kv_scale`.

- **Baseline:** the two launches SGLang v0.5.18 makes here with the AITER attention backend,
  vendored from AITER: a batched FP8 GEMM that quantizes each 128-wide query row to FP8 on the fly
  (one scale per row and head) and multiplies by the per-tensor-scaled FP8 weight into a bfloat16
  [heads, tokens, 512] buffer, then one program per (token, head) that rotates the query's rope
  part, writes the FP8 joined query, and for head 0 rotates k_rope and writes the scaled FP8 cache
  row. Tile sizes follow AITER's gfx950 table for N=512, K=128 by token count.
- **Scenario:** one new token per sequence at a random position below 163840, written to a
  distinct random cache slot; queries, latents and k_rope standard normal bfloat16; `w_kc` standard
  normal FP8 with a per-tensor scale in [0.04, 0.08); `kv_scale` in [0.5, 1) so that the division
  is exercised (the server runs 1.0). The cos/sin tables are DeepSeek-R1's YaRN tables (factor 40
  over 4096 original positions, beta 32/1, no magnitude scaling), rounded to bfloat16. They are
  the same in every case and draw, so the cases do not tell a kernel that reads the tables from
  one that recomputes this particular YaRN table.
- **Workloads:** the decode CUDA-graph batches serving ran, 1-256 tokens (the powers of two), all
  timed. Batches of 3, 17, 77, 255, 1000 and 4099 tokens are correctness-only, as are 16385 and
  32768 tokens and the declared maximum of 65536, which go past any served batch.
- **Bounds:** default `baseline_relative` for both outputs. The float64 reference does not round
  the query to FP8 before the GEMM; the baseline's per-row FP8 quantization of the query and the
  FP8 outputs are its error budget.
