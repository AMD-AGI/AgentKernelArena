// Volta's positive control: two waves exchange a 128-int LDS tile. The safe
// kernel separates the write and the read with a barrier; the racy one reads
// another wave's slot without it. Compiled with --genco into one code object.
#include <hip/hip_runtime.h>

extern "C" __global__ void __launch_bounds__(128) volta_probe_safe(int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  tile[lane] = lane;
  __syncthreads();
  output[lane] = tile[127 - lane];
}

extern "C" __global__ void __launch_bounds__(128) volta_probe_racy(int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  tile[lane] = lane;
  output[lane] = tile[127 - lane];
}
