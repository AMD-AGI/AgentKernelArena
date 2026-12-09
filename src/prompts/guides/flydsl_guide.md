# FlyDSL Kernel Guide

Reference: [FlyDSL GitHub](https://github.com/ROCm/FlyDSL) | [Nightly Wheels](https://rocm.frameworks-nightlies.amd.com/whl/gfx942-gfx950/)

---

## Candidate entry point (schema v3)

Your whole solution is the directory `solution/`; it is the only editable tree. The task fixes the
call, not the implementation. Entry: `solution/kernel.py::run`. Build `@flyc.kernel`/`@flyc.jit` kernels in `solution/` (helper `.py` files form one flat package, imported relatively) and call the `@flyc.jit` launcher from `run` on the current stream.

```python
def run(*, <inputs>, <outputs>) -> None: ...
```

`_aka_eval/CANDIDATE.md` in the workspace states the exact signature, shapes and dtypes.
The FlyDSL builder/factory functions are internal to your package; the evaluator only calls `run`.

Candidate rules (enforced by the evaluator, not a sandbox):

- `run` writes every output (and every mutable input) in place and returns `None`. Outputs are
  preallocated and poisoned before each call; other inputs are read-only.
- All computation runs in kernels you write in FlyDSL. Host code may only allocate, take views and
  make same-dtype copies, and launch. PyTorch arithmetic, reductions, dtype conversions and library
  operators raise at run time; so do other kernel languages and production packages.
- No `eval`/`exec`, reflection, module mutation, I/O, printing, synchronization, host round trips
  (`.item()`, `.cpu()`), randomness, global PyTorch state, or imports of task, reference, baseline or
  evaluator modules. Keep no state derived from inputs across calls. Modules reached as attributes
  (`torch.ctypes`, `torch.os`, `torch.sys`) are rejected; `getattr` takes a literal attribute name.
- Attribute names `synchronize`, `item`, `cpu`, `tolist`, `numpy`, `elapsed_time` and `record_stream`
  are rejected anywhere in candidate code, as are the `@` operator, `torch.matmul`/`mm`/`bmm`/`einsum`,
  `torch.rand*`, `torch.tensor`, `torch.nn` and `torch.ops`, and a bare `compile(...)` call (use
  `flyc.compile`). From `torch.cuda` only `current_stream`, `current_device`, `get_device_properties`,
  `device_count` and `is_available` are allowed. Only `torch`, the language's own packages and a few
  standard modules (`math`, `functools`, `itertools`, `typing`, `dataclasses`, ...) import; helpers
  import relatively. Helpers from the FlyDSL repository's `kernels/` folder are not in the installed
  package: copy what you need into `solution/`.
- Every call is timed as one CUDA-graph replay after a 1 GiB cache flush, so launches must be
  capturable on the current stream. Keep first-use compilation and any tuning deterministic and
  cached per shape.

Correctness traps that a quick test can miss:

- Outputs arrive filled with NaN and `torch.empty` scratch holds garbage, and a graph replay reruns
  only the kernels. Write every accumulator, counter and workspace in the same call before reading it,
  and never atomically add into memory that this call has not zeroed.
- Never read or write past an allocation (section 3). The final evaluation runs with the caching
  allocators off and checks waits, so an out-of-bounds access or a missing wait fails the candidate
  even when correctness passed.

---

## 0. Version

This image ships FlyDSL 0.3.2. `buffer_ops`, `fx.vector` and `fx.ArithValue` were removed in 0.3.0;
task baselines may carry compatibility adapters for them, which you should not copy. These are
deprecated in 0.3.2 and due to be removed: the `x.shuffle_xor(...)` method (use
`fx.gpu.shuffle_xor(x, offset, width)`), `x.addf(y, ...)` (write `x + y`, inside
`with fx.fastmath(...)` for flags), `maximumf` (use `fx.max`), and `SmemAllocator`/`SmemPtr` (use
`@fx.struct` with `fx.SharedAllocator`). Use `fx.Int32`/`fx.Int64` for index math rather than
`fx.Index`.

---

## 1. Kernel Structure and Compilation Model

FlyDSL kernels are Python functions decorated with `@flyc.kernel` that generate GPU code via MLIR. A
`@flyc.jit` function is the host launcher. Build one launcher per shape in a cached factory:

```python
import functools
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

def _build(M: int, N: int):              # shapes are closure ints: compile-time constants
    BLOCK = 256

    @flyc.kernel
    def my_kernel(Input: fx.Tensor, Output: fx.Tensor):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        ...

    @flyc.jit
    def launch(Input: fx.Tensor, Output: fx.Tensor, m: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        my_kernel(Input, Output).launch(grid=(m, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch

@functools.cache
def _launcher(M, N):
    return _build(M, N)

def run(*, x, out) -> None:
    M, N = x.shape
    _launcher(M, N)(x, out, M, stream=torch.cuda.current_stream())
```

- Always pass `stream=torch.cuda.current_stream()`, read on every call: `fx.Stream(None)` is the null
  stream, and the evaluator captures on another stream. A launcher that omits the stream, or reuses
  one saved from an earlier call, records an empty graph and the replay leaves the output unwritten.
- Pass shapes as closure ints or `fx.Constexpr` arguments. Values reached through a dict, list or
  object are not part of the compile-cache key, so a change to them does not recompile.
- `flyc.compile(f, *args)` traces `f` once and freezes its constexpr values.
- A block of more than 256 threads needs a static `block=` size. A runtime block size over 256 does
  not launch, and the launch is silently dropped from the graph.
- `get_rocm_arch()` (from `flydsl.runtime.device`) returns `gfx950` on MI355X; gate
  architecture-specific paths on it with `const_expr`.

---

## 2. Loops and Control Flow

| Form | Meaning |
|---|---|
| `for i in range_constexpr(n)` | unrolled at trace time; only its index can index a Python list |
| `for i in range(a, b, s)` | a runtime loop on i32 that carries every name you reassign; `fx.Int64` bounds raise |
| `for i in range(a, b, s, init=[...])` | a runtime loop that carries only the values you `yield` |
| `if const_expr(cond)` | resolved at trace time; `cond` must not involve runtime values (`tid`, loads) |
| `if cond` on a runtime value | a runtime branch; works only in a `@flyc.kernel`/`@flyc.jit` body, not in a plain helper |

- Give a value carried through a runtime loop a typed start value (`fx.Float32(0.0)`), not `None`, and
  bind every name before an `if` that assigns it.
- `and`/`or` short-circuit only when the left side is a Python bool.
- Keeping loaded vectors in a Python list (`in_local.append(vec)`) to reuse them later works only
  under `range_constexpr`.

Common compile errors:

| Error text | Cause |
|---|---|
| `cannot evaluate dynamic 'Boolean'` | a runtime value inside `const_expr` or a Python `if` outside a kernel body |
| `list indices must be integers ... ArithValue` | indexing a Python list with a runtime loop index; use `range_constexpr` |
| `for-loop start must be i32, got i64` | `fx.Int64` loop bounds |
| `initialized as None before a dynamic for loop` | an untyped loop-carried start value |
| `@kernel can only be called inside @jit` | launching a kernel from plain Python |

---

## 3. Memory Access and Bounds

```python
VEC_WIDTH = 8                                    # 8 x 16-bit = 16 bytes per lane
Input_buf = fx.rocdl.make_buffer_tensor(Input, max_size=False)
row = fx.slice(Input_buf, (bid, None))
div = fx.logical_divide(row, fx.make_layout(VEC_WIDTH, 1))
copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 16)    # element bits

r = fx.make_rmem_tensor(VEC_WIDTH, elem_dtype)                  # register tile
fx.copy_atom_call(copy_atom, fx.slice(div, (None, idx)), r)
vec = fx.memref_load_vec(r)
```

- `make_buffer_tensor(t)` sets no bound by default (`num_records = 0xFFFFFFFF`). Pass
  `max_size=False` (size from the layout at run time) or `num_records_bytes=` so that out-of-bounds
  loads return 0 and out-of-bounds stores are dropped by the hardware. Otherwise clamp the load index
  and guard the store with `if idx < N`.
- A `select` on `idx < N` masks the value, not the access: the out-of-bounds address is still read,
  and the evaluator's page-fault check fails the candidate.
- `BufferCopy128b()` moves 16 bytes per lane in one `buffer_load_dwordx4`; use the narrower atoms
  (`BufferCopy32b()`, `BufferCopy16b()`) for tails. 16-byte copies work for FP32 as well as 16-bit
  types.
- On gfx950, `BufferCopyLDS128b` copies 16 bytes per lane from global memory straight to LDS;
  `BufferCopyLDS64b` raises an error.

---

## 4. LDS and Reductions

```python
@fx.struct
class SharedStorage:
    s_sum: fx.Array[fx.Float32, RED_SLOTS, 16]       # 16-byte aligned

@flyc.kernel
def kernel(...):
    lds = fx.SharedAllocator().allocate(SharedStorage).peek()
    s_sum = lds.s_sum.view(fx.make_layout(RED_SLOTS, 1))

    def wave_reduce_add(x):
        for sh in range_constexpr(6):                  # 64 lanes: offsets 32, 16, ..., 1
            x = x + fx.gpu.shuffle_xor(x, fx.Int32(32 >> sh), fx.Int32(64))
        return x
```

- Use one `fx.SharedAllocator()` per kernel and allocate each struct once; `@fx.union` reuses LDS
  across phases.
- Two-level reduction: within a wave with `fx.gpu.shuffle_xor`, across waves through LDS. Put a
  `gpu.barrier()` between the LDS write and read phases, and another before reusing the reduction
  slots. Prefer `gpu.barrier()` to a bare `rocdl.s_barrier()`, which does not wait for memory.
- Two adjacent barriers merge into one.
- LDS over 163840 bytes is not checked at compile time: the kernel prints to stderr and writes
  nothing.

---

## 5. Numerics

- Accumulate in FP32 and convert once at the store; convert FP32 to BF16 with `.to(fx.BFloat16)`,
  which uses the hardware conversion on gfx950.
- `fx.exp2(x, fastmath="fast")` is one `v_exp_f32`; write `exp2(x * log2(e))` instead of `exp`.
- `with fx.fastmath("contract")` allows fused multiply-adds. `"fast"` also assumes no NaN and no
  infinity, so inputs that contain `-inf` (masked softmax) give undefined results under it.
- `Int32 / Int32` returns a float. Signed `//` rounds down but `%` truncates toward zero, so keep
  index math non-negative or use `//`, shifts and `fx.ceildiv`.

---

## 6. Tuning and Inspection

- There is no autotuning at run time: `flydsl.autotune` synchronizes, times with events and writes a
  JSON cache, all of which are forbidden inside `run`. Pick configurations per shape in the factory.
- The `waves_per_eu` compile hint must be an int and sets a lower bound on waves per SIMD; it can
  force spills. `maxnreg` does not cap registers. Kernel attributes go under `llvm.passthrough`; a bare
  `passthrough` key is dropped silently.
- `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=$PWD/fly_dump python3 script.py` writes every IR stage and the
  final ISA. Check `.vgpr_spill_count` and `.group_segment_fixed_size` there.
- Waits: use the keyword form `fx.rocdl.s_waitcnt(vmcnt=..., lgkmcnt=...)`. The final evaluation's
  wait checker flags waits that are too weak.
- Compiled kernels are cached on disk (`FLYDSL_RUNTIME_CACHE_DIR`, `~/.flydsl/cache` when unset). The
  key covers the kernel source, its jit dependencies and closures, and plain helper files in the same
  directory. `FLYDSL_RUNTIME_ENABLE_CACHE=0` turns the disk cache off for an experiment; the
  in-process cache stays. `COMPILE_ONLY=1` compiles without launching.
- The target architecture comes from `rocm_agent_enumerator` and falls back to gfx942 when that
  fails; `ARCH=gfx950` forces it. If a gfx950-only instruction does not compile, check this first.
- Block size: 256 threads is a good default for row kernels; try 128 for short rows and 512 for long
  rows if registers allow (with a static `block=`).

---

## 7. Common Patterns

1. **Two-pass fusion**: for normalization, keep the row in registers during the reduction pass
   (`range_constexpr` loop, Python list of vectors) and reuse it for the normalize pass, so global
   memory is read once.
2. **Launch configuration**: grid `(M, 1, 1)` for row-parallel kernels (one block per row), block
   `(BLOCK_THREADS, 1, 1)`.
3. **Fuse launches**: every kernel launched in `run` adds about 1.6 µs of timed GPU work.
