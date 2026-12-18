// Volta's positive control: two waves exchange a 128-int LDS tile. Both
// kernels fill the tile and pass a barrier, so every word has a value; each
// lane then writes its own slot again and reads the slot of a lane in the
// other wave. The safe kernel puts a barrier between that write and read; in
// the racy one the read races with the other wave's second write. Compiled
// with --genco into one code object.
#include <hip/hip_runtime.h>

extern "C" __global__ void __launch_bounds__(128) volta_probe_safe(int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  tile[lane] = lane;
  __syncthreads();
  tile[lane] = lane + 128;
  __syncthreads();
  output[lane] = tile[127 - lane];
}

extern "C" __global__ void __launch_bounds__(128) volta_probe_racy(int *output) {
  __shared__ int tile[128];
  const int lane = static_cast<int>(threadIdx.x);
  tile[lane] = lane;
  __syncthreads();
  tile[lane] = lane + 128;
  output[lane] = tile[127 - lane];
}
