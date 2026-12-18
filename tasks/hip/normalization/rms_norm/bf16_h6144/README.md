# RMSNorm, Qwen3-Coder-480B: BF16 [tokens, 6144], no residual

Normalizes each token's hidden state by its root mean square and scales it by a learned weight.
Qwen3-Coder-480B runs this form (no residual add) at tensor parallel 4 on MI355X.

- **Baseline:** HIP, vendored from AITER. SGLang v0.5.18's `RMSNorm.forward_aiter` calls AITER's
  `rmsnorm2d_fwd`, which for a 2-D bfloat16 input no wider than 8192 launches
  `add_rmsnorm_quant_kernel` (`csrc/kernels/rmsnorm_quant_kernels.cu`): one workgroup of 256 threads
  per token row, 24 elements per thread for a hidden size of 6144, the sum of squares reduced
  across the block, the result scaled by the weight and stored as bfloat16.
  `baseline/rmsnorm_quant_kernel.cuh` is that kernel, unchanged, and `baseline/kernel.hip` the launch
  for this hidden size. The kernel is written with AITER's `opus` header library, so `opus.hpp`,
  `opus_plus.h` (AITER's `aiter_opus_plus.h`), `hip_reduce.h` and `mx_quant_utils.h` are vendored
  with it (unchanged except two include lines); `rmsnorm_compat.h` supplies the wavefront size from
  `aiter_hip_common.h`.
  AITER compiles the module with `-ffast-math`; `kernel.hip` sets the same floating-point options
  with a pragma, because the arena compiles HIP sources with `-O3` only. The AITER code is
  MIT-licensed; `baseline/LICENSE.h` holds that license as a comment-only header.
- **Scenario:** hidden states normal with standard deviation 2, weights normal around 1 (standard
  deviation 0.1), epsilon 1e-6.
- **Workloads:** the prefill forwards Qwen3-Coder serving ran (1024-16384 tokens; the 16384-token
  chunk carried 84.2% of the served work) are timed, with three larger forwards (32768, 65536 and
  131072 tokens) that serving did not run, added so that the timed sizes span 100x. The decode
  batches serving ran (8-256 tokens) take the baseline 2.5-3.6 us on MI355X, under the arena's 4 us
  timing floor, so they are correctness-only, as are 1, 3, 100, 1000, 3000 and 100003 tokens and
  three cases with epsilon 0.5 (3, 1000 and 16384 tokens). The interface stops at 131072 tokens,
  the largest case.
- **Bounds:** default `baseline_relative` against a float64 reference.
