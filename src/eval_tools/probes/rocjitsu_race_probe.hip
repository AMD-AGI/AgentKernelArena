#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>

#define HIP_CHECK(expr)                                                        \
  do {                                                                         \
    hipError_t error = (expr);                                                  \
    if (error != hipSuccess) {                                                  \
      std::fprintf(stderr, "%s failed: %s\n", #expr, hipGetErrorString(error)); \
      return 2;                                                                \
    }                                                                          \
  } while (0)

// Two waves exchange a 128-int LDS tile: each lane reads the slot another
// wave's lane wrote. Without a barrier the read races with that write.
template <bool Safe> __global__ void lds_exchange(int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  tile[lane] = lane;
  if constexpr (Safe)
    __syncthreads();
  output[lane] = tile[127 - lane];
}

// The same exchange with the tile filled by direct-to-LDS global loads
// (global_load_lds_dword): the write is a memory transfer that completes on
// vmcnt, so the safe variant waits for it before the barrier.
template <bool Safe> __global__ void lds_dma_exchange(const int *input, int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  // Each wave's 64 lanes write 64 consecutive dwords from its own LDS base.
  __builtin_amdgcn_global_load_lds(const_cast<int *>(input) + lane, tile + (lane & ~63), 4, 0, 0);
  if constexpr (Safe) {
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
  }
  output[lane] = tile[127 - lane];
}

int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "safe";
  int *input = nullptr;
  int *output = nullptr;
  HIP_CHECK(hipMalloc(&input, 128 * sizeof(int)));
  HIP_CHECK(hipMalloc(&output, 128 * sizeof(int)));
  HIP_CHECK(hipMemset(input, 0, 128 * sizeof(int)));
  if (std::strcmp(mode, "racy") == 0)
    hipLaunchKernelGGL((lds_exchange<false>), dim3(1), dim3(128), 0, nullptr, output);
  else if (std::strcmp(mode, "dma_racy") == 0)
    hipLaunchKernelGGL((lds_dma_exchange<false>), dim3(1), dim3(128), 0, nullptr, input, output);
  else if (std::strcmp(mode, "dma_safe") == 0)
    hipLaunchKernelGGL((lds_dma_exchange<true>), dim3(1), dim3(128), 0, nullptr, input, output);
  else
    hipLaunchKernelGGL((lds_exchange<true>), dim3(1), dim3(128), 0, nullptr, output);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipFree(input));
  HIP_CHECK(hipFree(output));
  std::printf("%s_RUN_COMPLETED\n", mode);
  return 0;
}
