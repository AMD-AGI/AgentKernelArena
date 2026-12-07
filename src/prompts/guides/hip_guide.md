# HIP Kernel Guide

Reference: [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/) | [AMD Instinct docs](https://instinct.docs.amd.com/)

---

## Candidate entry point (schema v3)

Your whole solution is the directory `solution/`; it is the only editable tree. The task fixes the
call, not the implementation. Entry: `solution/kernel.hip` registers exactly one op named `run` whose arguments are the call keys; written tensors are `Tensor(a!)`.

The call, as Python sees it (the HIP op takes the same keys as arguments):

```python
def run(*, <inputs>, <outputs>) -> None: ...
```

`_aka_eval/CANDIDATE.md` in the workspace states the exact signature, shapes and dtypes.

```cpp
#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
  m.def("run(Tensor x, Tensor weight, float epsilon, Tensor(a!) out) -> ()", &run);
}
```

Other `.hip` files and headers in `solution/` are compiled with it (`torch.utils.cpp_extension`, built for
the GPU's architecture). Launch on `at::hip::getCurrentHIPStream()`; include only HIP, ATen/c10,
`torch/library.h`, standard headers and your own headers; call no BLAS/MIOpen/ATen compute and keep no
mutable static state. ATen operator and backend headers (`ATen/ops/`, `ATen/native/`, `ATen/*Functions.h`)
and backend operator calls such as `at::cuda::mm_out` are rejected. `at::hip::getCurrentHIPStream()`,
`at::cuda::getCurrentDeviceProperties()`, the device guards, their `MasqueradingAsCUDA` spellings and the
`ATen/{cuda,hip}/` `Exceptions.h`, `Atomic.cuh` and `DeviceUtils.cuh` headers are allowed. Stream guards and
pool streams are rejected: every launch stays on the current stream.

Candidate rules (enforced by the evaluator, not a sandbox):

- `run` writes every output (and every mutable input) in place and returns `None`. Outputs are
  preallocated and poisoned before each call; other inputs are read-only.
- All computation runs in kernels you write in HIP. Host code may only allocate, take views and
  make same-dtype copies, and launch. PyTorch arithmetic, reductions, dtype conversions and library
  operators raise at run time; so do other kernel languages and production packages.
- No `eval`/`exec`, reflection, module mutation, I/O, printing, synchronization, host round trips
  (`.item()`, `.cpu()`), randomness, global PyTorch state, or imports of task, reference, baseline or
  evaluator modules. Keep no state derived from inputs across calls. Modules reached as attributes
  (`torch.ctypes`, `torch.os`, `torch.sys`) are rejected; `getattr` takes a literal attribute name.
- HIP sources include only HIP, ATen/c10, `torch/library.h`, standard headers and your own headers;
  `hipMalloc`/`hipFree`, synchronization, streams/events/graphs and BLAS/MIOpen/ATen compute are rejected,
  including ATen operator and backend headers and direct backend operator calls (`at::cuda::mm_out`).
- Every call is timed as one CUDA-graph replay after a 1 GiB cache flush, so launches must be
  capturable on the current stream. Keep first-use compilation and any tuning deterministic and
  cached per shape.
- The evaluator builds the extension with `-O3` and nothing else: you cannot add compiler flags, and
  there is no fast-math. PyTorch's extension builder defines `__HIP_NO_HALF_OPERATORS__` and
  `__HIP_NO_HALF_CONVERSIONS__`, so `__half` has no operators or implicit conversions: use
  `__hadd`/`__half2float` and friends, or `#undef` both macros before including the HIP headers.

Correctness traps that a quick test can miss:

- Outputs arrive filled with NaN and `torch.empty` scratch holds garbage, and a graph replay reruns
  only the kernels. Write every accumulator, counter and workspace in the same call before reading it,
  and never atomically add into memory that this call has not zeroed.
- Never read or write past an allocation, and keep byte offsets in 64 bits once they can pass 2^31.
  The final evaluation runs with the caching allocators off and checks waits in the compiled kernels,
  so an out-of-bounds access or a missing wait fails the candidate even when correctness passed.

---


Hardware figures (LDS size and banks, register and occupancy limits, MFMA shapes and rates, cache
sizes) are in the hardware guide for the target GPU. This guide covers how to express them in HIP.

## 1. Memory Access — Coalescing

A wavefront of 64 lanes fetches best when consecutive lanes access consecutive addresses.

```cpp
// Good: lane i reads element i
float val = a[blockDim.x * blockIdx.x + threadIdx.x];
// Bad: each lane jumps N elements, one cache line per lane
float val = a[threadIdx.x * N];
```

- Prefer Structure-of-Arrays over Array-of-Structures.
- Load 16 bytes per lane with vector types (`float4`, `uint4`, or a `__half`/`uint16_t` array of 8)
  so one instruction moves a `dwordx4`; byte-by-byte loads of FP8/FP4 data are far slower than loading
  32 or 128 bits and unpacking in registers.
- For data read once per call (streamed weights, a KV cache), `__builtin_nontemporal_load` adds a
  non-temporal hint. Apply it through a pointer to a native 16-byte vector type
  (`int __attribute__((ext_vector_type(4)))`) so one `global_load_dwordx4 ... nt` is emitted; with a
  struct or a multi-scalar helper, check the ISA for the `nt` bit. The effect differs per buffer and
  can be negative: measure each one.
- Tensors come from the evaluator through ATen; `hipMalloc*` and managed memory are rejected.

---

## 2. Occupancy and Registers

The hardware guide gives the limit: waves per SIMD follow from the kernel's VGPR count in steps, and
all waves of a workgroup must be resident together.

```cpp
__attribute__((amdgpu_waves_per_eu(4, 8)))            // ask for 4 to 8 waves per SIMD
__attribute__((amdgpu_flat_work_group_size(64, 256))) // promise the workgroup size range
__global__ void myKernel(...) { ... }
```

- These attributes and `__launch_bounds__` make the compiler fit a register budget; when the code
  does not fit, it spills to scratch memory and can run several times slower. Measure, and read the
  spill count rather than assuming.
- Block size should be a multiple of 64. 256 threads per block is a reasonable start.
- To read registers, scratch, occupancy and LDS per kernel, build a copy of your `.hip` file in a
  scratch script (outside `solution/`) with
  `torch.utils.cpp_extension.load(..., extra_cuda_cflags=["-O3", "-Rpass-analysis=kernel-resource-usage"], verbose=True)`:
  the build log lists `VGPRs`, `AGPRs`, `ScratchSize [bytes/lane]`, `Occupancy [waves/SIMD]` and
  `LDS Size [bytes/block]` for each kernel. A nonzero scratch size means spills or a stack array.
- To cut registers: split phases, replace temporary arrays with reduction trees, shorten live ranges.
  Device functions are inlined; `noinline` does not reduce registers.

---

## 3. LDS (Shared Memory)

```cpp
__global__ void tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    constexpr int TILE = 16;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc = 0.f;
    for (int t = 0; t < K / TILE; ++t) {
        As[ty][tx] = A[(blockIdx.y * TILE + ty) * K + t * TILE + tx];
        Bs[ty][tx] = B[(t * TILE + ty) * N + blockIdx.x * TILE + tx];
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[(blockIdx.y * TILE + ty) * N + blockIdx.x * TILE + tx] = acc;
}
```

- `__syncthreads()` is a memory fence plus the workgroup barrier. Do not replace it with a bare
  `__builtin_amdgcn_s_barrier()`: that waits for no memory operation, so other waves can read LDS or
  global data that has not landed.
- Bank conflicts: padding a row by one element (`tile[T][T + 1]`) helps 32-bit scalar tiles only. For
  8- and 16-byte LDS accesses keep rows 16-byte aligned instead; see the hardware guide.
- Double- or triple-buffer LDS to overlap the next tile's global loads with the current tile's
  compute.

---

## 4. Divergent Branching

Within a wavefront, a branch on a per-lane condition runs both paths with masking.

```cpp
float result = cond ? a : b;    // compiles to v_cndmask, no branch
```

- Hoist loop-invariant conditionals. Branches on uniform values (`blockIdx.x == 0`, a kernel
  argument) are scalar and cheap; only per-lane conditions diverge.
- Never place an MFMA builtin under a per-lane `if`: BF16 and FP8 MFMAs ignore the execution mask and
  write all 64 lanes.

---

## 5. Atomics

Reduce inside the workgroup first, then issue one global atomic per workgroup.

```cpp
__shared__ int local_sum;
if (threadIdx.x == 0) local_sum = 0;
__syncthreads();
atomicAdd(&local_sum, thread_val);    // LDS atomic
__syncthreads();
if (threadIdx.x == 0) atomicAdd(global_sum, local_sum);
```

- The target of a global atomic must be zeroed in the same call. Floating-point atomics make the
  result depend on arrival order, which can exceed the error bound.
- A workgroup memory scope does not route a global atomic through LDS; only LDS addresses use LDS
  atomics.
- A floating-point `atomicAdd` is one native `global_atomic_add_f32` in a simple `-O3` kernel on this
  image, but the compiler can also expand it to a compare-and-swap loop; check the ISA before putting
  one on a hot path.
- `__threadfence()` is a device-scope fence. One per workgroup across a large grid is expensive; a
  `__syncthreads()` is enough for data shared inside the workgroup.

---

## 6. Matrix Cores (MFMA)

- Use the `__builtin_amdgcn_mfma_*` builtins directly. Library wrappers (rocWMMA, composable_kernel)
  and BLAS calls are rejected by the evaluator. The shapes and their relative rates for the target GPU
  are in the hardware guide; check a builtin's operand types in the installed clang before using it.
- Accumulate in FP32. The FP32 16x16x4 shape runs at 1/16 of the BF16 rate on MI355X.
- Fragment layout of the gfx950 BF16 16x16x32 shape: for operand A, lane `l` holds row `l % 16` and
  K indices `8 * (l / 16) + s` for `s` in 0..7; for the result, lane `l` holds column `l % 16` and rows
  `4 * (l / 16) + t` for `t` in 0..3. Arrange LDS reads so each lane loads its fragment with one
  16-byte read.
- The compiler inserts no hazard waits around inline assembly. Prefer builtins; if you must use inline
  asm, mark outputs early-clobber (`=&v`).
- To interleave MFMAs with loads, `__builtin_amdgcn_sched_group_barrier(mask, count, sync_id)` lays out
  a repeating pipeline. Masks: `0x002` vector ALU, `0x008` MFMA, `0x020` global read, `0x040` global
  write, `0x100` LDS read, `0x200` LDS write. A barrier, a branch or an inline-asm block ends the
  scheduling region, and an MFMA inside inline asm is invisible to it: keep MFMAs as builtins and the
  hot loop branch-free.
- Convert BF16 with the compiler's native `__bf16` type (`(__bf16)f`, `(float)b`): two FP32 values
  become packed BF16 in one `v_cvt_pk_bf16_f32`. `__hip_bfloat16(x)` and `__float2bfloat16(x)` compile
  to the same instruction on this image.
- `expf` and `exp2f` each expand to several vector instructions here. The single-instruction base-2
  exponential is the `llvm.amdgcn.exp2` intrinsic (`__builtin_amdgcn_exp2f` where the installed clang
  has it); check the ISA.

---

## 7. Profiling and Inspection

- Kernel times and hardware counters: `rocprofv3` (commands in the hardware guide). The legacy
  `rocprof` and Omniperf names in older documents do not apply to this image.
- ISA of a built extension: `llvm-objdump --offloading <extension>.so` writes the embedded code object
  beside it as `<extension>.so.0.hipv4-amdgcn-amd-amdhsa--gfx950` (`roc-obj` does not run on this image).
  `llvm-objdump -d --mcpu=gfx950` on that file disassembles it, and `llvm-readelf --notes` prints
  `.vgpr_count`, `.agpr_count`, `.vgpr_spill_count`, `.group_segment_fixed_size` and
  `.private_segment_fixed_size` per kernel. Both tools are in `$ROCM_PATH/lib/llvm/bin`, not on `PATH`.
- For A/B decisions use the task's `candidate performance` action.

---

## 8. Quick Checklist

- [ ] Every output fully written each call; workspaces and atomic targets initialized in the call
- [ ] No access past an allocation; 64-bit byte offsets where they can pass 2^31
- [ ] Coalesced access, 16 bytes per lane
- [ ] Block size a multiple of 64; all launches on `at::hip::getCurrentHIPStream()`
- [ ] Registers, scratch and occupancy read from the build log, not assumed
- [ ] `__syncthreads()` (not a bare barrier) wherever waves exchange data
- [ ] No MFMA under per-lane control flow; FP32 accumulation
- [ ] Launches fused: each extra kernel in `run` is timed
- [ ] Correctness and performance passed with the task's own actions
