# MLA query absorption and FP8 latent cache write, Kimi-K3 TP8

The step before absorbed MLA attention in Kimi-K3 at tensor parallel 8 on MI355X (12 heads per GPU,
no rotary embedding): each head's 128-wide nope query is absorbed into the 512-wide latent space
through the BF16 weight `w_kc`, joined with the 64-wide query tail; the new key is [latent | key
tail]; and the key is written as FP8 (unit scale) to its slot of the page-size-1 latent cache.

- **Baseline:** PyTorch (`baseline.language: pytorch`). For a bfloat16 `w_kc`, SGLang v0.5.18 runs
  this step as PyTorch calls: `rocm_absorb_q_bmm`'s `torch.bmm` (a hipBLASLt GEMM), the
  concatenations and the MLA pool's FP8 cast and indexed store, with the Triton attention backend.
  They are the production implementation, so there is no kernel source to vendor. The timed
  baseline is therefore the PyTorch and hipBLASLt of the image the task runs in, which is a newer
  ROCm release than the one in the SGLang v0.5.18 serving image. The new query and key are copied
  into the outputs.
- **Scenario:** standard normal query, latent and key tail; `w_kc` normal with standard deviation
  128^-0.5; distinct random cache slots (never the padding slot 0) in a 655361-slot cache. The keys
  stay far inside the FP8 E4M3 range (448), so the FP8 cast never overflows; what a kernel does
  with a value outside that range is not part of the task.
- **Workloads:** the decode batches (2-256 tokens) and prefill chunks (1024-8192 tokens) Kimi-K3
  serving ran are all timed; the 8192-token chunk carried 94.3% of the served work. 1, 3, 100, 1000,
  3000 and 16385 tokens are correctness-only.
- **Bounds:** default `baseline_relative` for all three outputs; the key and cache rows are exact in
  any correct implementation.
