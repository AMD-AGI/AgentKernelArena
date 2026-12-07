# Triton Kernel Guide

Reference: [Triton documentation](https://triton-lang.org/main/) | [Python API](https://triton-lang.org/main/python-api/triton.language.html)

---

## Candidate entry point (schema v3)

Your whole solution is the directory `solution/`; it is the only editable tree. The task fixes the
call, not the implementation. Entry: `solution/kernel.py::run`. Put `@triton.jit` kernels there (helper `.py` files in `solution/` form one flat package and import relatively: `from .helpers import ...`) and launch them from `run`.

```python
def run(*, <inputs>, <outputs>) -> None: ...
```

`_aka_eval/CANDIDATE.md` in the workspace states the exact signature, shapes and dtypes.
A Triton target imports `triton` and `triton.language` only (not `triton.experimental`, `triton.tools`, `triton.testing` or `triton_kernels`) and may not launch Gluon kernels. The baseline's language does not matter.

Candidate rules (enforced by the evaluator, not a sandbox):

- `run` writes every output (and every mutable input) in place and returns `None`. Outputs are
  preallocated and poisoned before each call; other inputs are read-only.
- All computation runs in kernels you write in Triton. Host code may only allocate, take views and
  make same-dtype copies, and launch. PyTorch arithmetic, reductions, dtype conversions and library
  operators raise at run time; so do other kernel languages and production packages.
- No `eval`/`exec`, reflection, module mutation, I/O, printing, synchronization, host round trips
  (`.item()`, `.cpu()`), randomness, global PyTorch state, or imports of task, reference, baseline or
  evaluator modules. Keep no state derived from inputs across calls. Modules reached as attributes
  (`torch.ctypes`, `torch.os`, `torch.sys`) are rejected; `getattr` takes a literal attribute name.
- Attribute names `synchronize`, `item`, `cpu`, `tolist`, `numpy`, `elapsed_time` and `record_stream`
  are rejected anywhere in candidate code, as are the `@` operator, `torch.matmul`/`mm`/`bmm`/`einsum`,
  `torch.rand*`, `torch.tensor`, `torch.nn` and `torch.ops`. From `torch.cuda` only `current_stream`,
  `current_device`, `get_device_properties`, `device_count` and `is_available` are allowed. Only
  `torch`, the language's own packages and a few standard modules (`math`, `functools`, `itertools`,
  `typing`, `dataclasses`, ...) import; helpers import relatively.
- Every call is timed as one CUDA-graph replay after a 1 GiB cache flush, so launches must be
  capturable on the current stream. Keep first-use compilation and any tuning deterministic and
  cached per shape.

Correctness traps that a quick test can miss:

- Outputs arrive filled with NaN and `torch.empty` scratch holds garbage, and a graph replay reruns
  only the kernels. Write every accumulator, counter and workspace in the same call before reading it,
  and never atomically add into memory that this call has not zeroed.
- Mask every access that is not provably in bounds (section 2). The final evaluation checks every
  load and store address and fails the candidate on an out-of-bounds one, even when correctness passed.

---

## 1. Tile Sizes and Launch Configuration

Block sizes are the main performance knob. Each program instance handles one tile; block sizes must be
powers of 2.

Choose the configuration per shape from a fixed table in your code, not with `@triton.autotune`. The
evaluator runs correctness, performance and the final evaluation in separate processes, and an
autotuner can pick a different configuration in each from noisy timings. It also reruns the kernel on
live outputs while tuning, which corrupts accumulated or mutable outputs unless you pass
`reset_to_zero`/`restore_value`. Autotune while exploring if you like, then write the winners down:

```python
import functools
import triton
import triton.language as tl

@functools.cache
def _config(M, N, K):
    # Picked by timing with the task's performance action; fixed in the code.
    if M <= 16:
        return dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, num_warps=4, num_stages=2)
    return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=2)

def run(*, a, b, out) -> None:
    M, K = a.shape
    N = b.shape[1]
    cfg = _config(M, N, K)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    matmul_kernel[grid](a, b, out, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        out.stride(0), out.stride(1), **cfg)
```

Launch options on AMD:
- A Triton warp is one 64-lane wavefront. `num_warps` defaults to 4. All waves of a program must be
  resident on one CU at once, so 8 warps cap each wave at 256 VGPRs and 16 at 128. Reductions across
  warps go through LDS and a barrier.
- `num_stages` (default 2) drives the software pipeliner; on gfx950 it uses asynchronous
  global-to-LDS copies. Compare 1, 2 and 3 on each case: on MI355X, 3 stages ran 1.5 to 3 times faster
  than 1 on BF16 GEMMs, and 1 stage ran 2 times faster than 3 on an FP16 GEMM.
- The pipeliner acts only on an innermost `for` loop over `range` or `tl.range`, and by default only on
  the loads that feed a `tl.dot`; `tl.range(start, stop, step, num_stages=n)` sets the depth for one
  loop and brings in its other loads. A `while` loop and a loop that contains another loop are not
  pipelined, and a load whose address comes from another load in the same iteration needs 3 stages.
  Nothing is reported when no pipelining happens; a flat `num_stages` sweep is the sign. Rewrite such
  a loop as a `for` with a static bound plus a mask.
- `waves_per_eu=N` caps registers at 512/N per wave so N waves fit per SIMD; it can spill, so measure.
- `matrix_instr_nonkdim=16` or `32` picks the 16x16 or 32x32 MFMA. `kpack` is forced to 1 on gfx950.

---

## 2. Memory Access, Masks and Offsets

```python
@triton.jit
def kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Y + offs, x, mask=mask)
```

- On AMD, loads and stores of tensors whose storage is below 2 GiB become buffer instructions. Their
  hardware range check covers 2 GiB from the base pointer, not your tensor, so an unmasked over-read
  silently returns neighbouring data instead of faulting. Mask every lane that is not provably in
  bounds; drop a mask only where the shape guarantees divisibility.
- Offsets are 32-bit unless you widen them. Cast to `tl.int64` before a product can pass 2^31
  (`pid.to(tl.int64) * stride`).
- Pointer arguments whose address is 16-byte aligned are specialized as aligned at launch, which
  enables 16-byte vector loads. `tl.multiple_of(x, n)` asserts that every value of `x` is a multiple of
  `n` (bytes for a pointer, the value for an integer tensor) and is not checked: a wrong hint gives
  wrong results. For computed offsets, `tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)` is the
  usual form.
- On AMD only `cache_modifier` sets cache bits; `eviction_policy` does not. On a load, `".cg"` and
  `".cs"` are the same non-temporal hint (the data is not expected to be read again) and `".ca"` is the
  default. On a store, `".cs"` is the non-temporal hint, `".wt"` writes through, and `".wb"` and
  `".cg"` are the default. The hint can help on data read or written once per call and hurts on data
  that is read again; its sign changes per buffer, so measure each load and store separately.
- A Python float times a BF16 tensor stays BF16, and `tl.sum` of a BF16 tensor rounds every partial
  sum to BF16. Convert after the load (`x.to(tl.float32)`) or pass `dtype=tl.float32` to the
  reduction, compute in FP32, and convert once at the store (`y.to(Y.dtype.element_ty)`). The dtypes of
  inputs and outputs are fixed by the task; precision inside the kernel is yours to keep.

---

## 3. Matrix Operations with `tl.dot`

`tl.dot` lowers to MFMA instructions on CDNA. Inputs are 2-D tiles, or 3-D for a batched dot.

```python
acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
for k in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=a_mask, other=0.0)    # [BLOCK_M, BLOCK_K]
    b = tl.load(b_ptrs, mask=b_mask, other=0.0)    # [BLOCK_K, BLOCK_N]
    acc = tl.dot(a, b, acc)                        # FP32 accumulation
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)
```

- Tiles smaller than the MFMA shape compile but fall back to slow FMA code. For BF16/FP16 keep
  `BLOCK_M` and `BLOCK_N` at least 16 and, on gfx950, `BLOCK_K` at least 32.
- Accumulate in FP32.
- An FP32 `tl.dot` on gfx950 defaults to `input_precision="ieee"` (FP32 MFMA at 1/16 of the BF16
  rate) and rejects `"tf32"`. `input_precision="bf16x3"` is faster; check it against the task's error
  bound.
- Load the B tile directly as `[BLOCK_K, BLOCK_N]` through its strides rather than loading
  `[BLOCK_N, BLOCK_K]` and calling `tl.trans`.
- FP8 operands on gfx950 must be the OCP types `tl.float8e4nv` and `tl.float8e5`. `tl.dot` on the
  gfx942 types (`tl.float8e4b8`, `tl.float8e5b16`) warns and converts both operands to FP16.
- `tl.dot_scaled(a, a_scale, a_format, b, b_scale, b_format, acc)` lowers to the scaled MFMA on gfx950
  for the `"e2m1"`, `"e4m3"` and `"e5m2"` formats. Scales are `uint8` E8M0, one per 32 elements of K:
  `[M, K // 32]` for A and `[N, K // 32]` for B (not transposed). FP4 comes packed two per `uint8`.

---

## 4. Reductions

```python
@triton.jit
def softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * stride + offs, mask=mask, other=-float("inf")).to(tl.float32)
    x = (x - tl.max(x, axis=0)) * 1.4426950408889634     # log2(e): use exp2
    num = tl.exp2(x)
    y = num / tl.sum(num, axis=0)
    tl.store(Y + row * stride + offs, y.to(Y.dtype.element_ty), mask=mask)
```

- `tl.exp` costs several vector instructions around the hardware's base-2 `v_exp_f32`; `tl.exp2` with
  the `log2(e)` factor folded into an existing scale is usually cheaper. Check the ISA (section 8), and
  check the error: at large `|x|` the rounding of `x * log2(e)` can miss a tight tolerance.
- Guard rows that are entirely masked: with a row maximum of `-inf`, `exp(-inf - (-inf))` is NaN. Use
  a finite floor or a `tl.where` on the maximum.
- For 2-D blocks, choose the reduction axis that keeps the other dimension intact for `tl.dot`.
- Use `tl.associative_scan` for prefix sums.

---

## 5. Pointer Arithmetic

```python
@triton.jit
def kernel(A, stride_m, stride_n, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ptrs = A + rm[:, None] * stride_m + rn[None, :] * stride_n   # [BLOCK_M, BLOCK_N]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    a = tl.load(ptrs, mask=mask, other=0.0)
```

- Compute masks once and reuse them for the load and the store.
- Use `tl.cdiv(N, BLOCK)` for grid sizes.

---

## 6. `tl.constexpr` and Language Limits

`tl.constexpr` arguments are compiled into the kernel, like C++ template parameters; every distinct
combination of values compiles a separate binary.

```python
@triton.jit
def kernel(X, N, BLOCK: tl.constexpr, USE_MASK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    if USE_MASK:                       # resolved at compile time
        x = tl.load(X + offs, mask=offs < N)
    else:
        x = tl.load(X + offs)
```

- `tl.static_assert(BLOCK % 16 == 0, "...")` catches bad configurations at compile time.
- A jit function cannot read a plain module-level global (`NameError`): pass it as a constexpr
  argument, or define it as `SCALE = tl.constexpr(64)`.
- Constexpr values passed at launch must be hashable: tuples, not lists.
- There is no `break`, `continue` or `return` inside a loop; express early exits with masks or loop
  bounds.

---

## 7. AMD/ROCm Notes

- `triton.runtime.driver.active.get_current_target()` returns
  `GPUTarget(backend='hip', arch='gfx950', warp_size=64)` on MI355X (`gfx942` on MI300).
- Grid order and caches: see the hardware guide for the XCD round-robin dispatch and how to remap
  program IDs so programs that share data run on one XCD.
- Persistent kernels: the timing replays a CUDA graph, so host launch overhead is not measured. A
  persistent kernel pays off for wave-quantization tails or when it replaces several launches. Loop
  over tiles with `for tile in range(pid, num_tiles, NUM_PROGRAMS)`; a work-queue counter must be
  reset inside every call.
- `tl.math.*` maps to the ROCm device library (`__ocml_*`).

---

## 8. Debugging and Inspection

- `TRITON_INTERPRET=1` runs kernels on the CPU; slow, and not every op is supported.
- `tl.device_print("x", x)` prints from inside a kernel; remove it before finishing.
- `MLIR_ENABLE_DUMP=1` prints the MLIR before every pass and `LLVM_IR_ENABLE_DUMP=1` the LLVM IR, both
  on stderr; `AMDGCN_ENABLE_DUMP=1` prints the ISA on stdout. Point `TRITON_CACHE_DIR` at a fresh
  directory per experiment, or a cache hit skips compilation and prints nothing.
- The launch returns the compiled kernel: `k = kernel[grid](...)`. `k.asm["amdgcn"]` is the ISA, with
  `.vgpr_count`, `.vgpr_spill_count` and `.private_segment_fixed_size` in its metadata, and
  `k.metadata.shared` is the LDS size in bytes (the ISA's group segment reads 0). On AMD, `k.n_spills`
  is scratch bytes / 4, not a spill count. The cache directory also holds `<kernel>.amdgcn` (the ISA as
  text) and `<kernel>.hsaco`, which `llvm-readelf --notes` reads (the hardware guide says where the tool is).
- Profiling: `rocprofv3` (commands in the hardware guide); Triton kernels appear under their function names.

---

## 9. Common Patterns

- Softmax: section 4, one pass over a row held in registers.
- LayerNorm / RMSNorm: one program per row (or a few rows), FP32 statistics, Welford's update when the
  row does not fit in one tile.
- Flash attention: tile Q, K and V, keep an online softmax (`m_new = max(m_old, rowmax)`,
  `l_new = l_old * exp2(m_old - m_new) + rowsum(exp2(s - m_new))` with scores pre-scaled by log2(e)),
  never materialize the full score matrix.
- GEMM: section 3.

---

## 10. Checklist

- [ ] Every output fully written each call; no read of an unwritten workspace; no un-zeroed atomics
- [ ] Every load and store masked unless the shape guarantees it; int64 offsets past 2^31
- [ ] Configurations fixed per shape in code, not chosen by an autotuner at run time
- [ ] FP32 math inside the kernel; one conversion at the store
- [ ] `tl.dot` tiles at least the MFMA shape; FP32 accumulation
- [ ] `num_stages` 1, 2 and 3 and `num_warps` compared with the task's performance action
- [ ] Registers and spills read from `k.asm["amdgcn"]`
- [ ] Correctness and performance passed with the task's own `candidate correctness` and
      `candidate performance` actions
