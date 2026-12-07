# AMDGPU Assembly (gfx950) Kernel Guide

Reference: the AMD Instinct CDNA4 ISA reference guide (instruction encodings, wait states and hazards) and
the [LLVM AMDGPU usage guide](https://llvm.org/docs/AMDGPUUsage.html) (code object, kernel descriptor,
`.amdhsa_*` directives and kernel metadata).

---

## Candidate entry point (schema v3)

Your whole solution is the directory `solution/`; it is the only editable tree. The task fixes the
call, not the implementation. Entry: `solution/kernel.py::run`. Write each kernel in a `.s` file in
`solution/`, load it at import time with `aka_asm.load` and launch it from `run` with
`kernel.launch`. Helper `.py` files form one flat package, imported relatively.

```python
def run(*, <inputs>, <outputs>) -> None: ...
```

For example, for a GEMM `out = a @ b.T`:

```python
import torch
import aka_asm

GEMM = aka_asm.load("gemm.s", "gemm_kernel")          # assemble + load once, at import time


def run(*, a, b, out) -> None:
    m, k = a.shape
    n = b.shape[0]
    GEMM.launch(grid=((n + 63) // 64, (m + 63) // 64, 1), block=(256, 1, 1),
                args=[a, b, out, aka_asm.u32(m), aka_asm.u32(n), aka_asm.u32(k)],
                shared_bytes=0)
```

`_aka_eval/CANDIDATE.md` in the workspace states the exact signature, shapes and dtypes.

- `aka_asm.load(source, symbol)` assembles `source` with the image's ROCm `clang`
  (`-x assembler -target amdgcn-amd-amdhsa -mcpu=<current GPU>`), links it with `ld.lld -shared`,
  caches the code object by content and loads `symbol`. Call it at import time, not in `run`.
- `kernel.launch(grid=, block=, args=, shared_bytes=0)` launches on the current PyTorch stream.
  `grid` counts **workgroups**, not threads. `shared_bytes` is dynamic LDS on top of the kernel's static
  LDS.
- `args` are packed in order, each at its natural alignment, and the buffer is padded to 8 bytes:
  - a tensor becomes its 64-bit device pointer (8 bytes, 8-aligned);
  - scalars only through `aka_asm.u32`, `aka_asm.i32` (4 bytes), `aka_asm.u64`, `aka_asm.i64`
    (8 bytes) and `aka_asm.f32` (4 bytes);
  - a bare Python `int`/`float` is rejected, so the width is always explicit.

  The `.args` list in the kernel's `.amdgpu_metadata` must describe exactly this layout.
- `aka_asm` provides only `load`, `u32`, `i32`, `u64`, `i64`, `f32` and `AsmError`; the audit rejects
  any other `aka_asm` attribute. A loaded kernel offers only `launch`. Only the `.s` sources the
  evaluator audited (assembled from that exact text) and the baseline's vendored code objects load.

Candidate rules (enforced by the evaluator, not a sandbox):

- `run` writes every output (and every mutable input) in place and returns `None`. Outputs are
  preallocated and poisoned before each call; other inputs are read-only.
- All computation runs in your assembly kernels. Host code may only allocate, take views, make
  same-dtype copies and launch. PyTorch arithmetic, reductions, dtype conversions and library
  operators raise at run time. Every call must launch at least one of your kernels.
- `solution/` holds only `.py` and `.s` files. `.incbin` and `.include` are rejected, even in a
  comment, and so are `.altmacro` and any statement that starts with a macro argument or builds a
  directive name from one (`\name ...`, `.\name`, `.inc\()bin`). Macros, `.rept`, `.irp`, computed
  labels and arguments inside instructions (`v_\op\()_u32 \dst, ...`) are fine. Each kernel's whole
  source is in its `.s` file. No prebuilt code objects.
- Python code follows the same rules as other Python-family candidates: only `torch`, `aka_asm` and a
  few standard modules (`math`, `functools`, `itertools`, `typing`, `dataclasses`, ...) import. No
  `eval`/`exec`, reflection, module mutation, I/O, printing, synchronization, host round trips
  (`.item()`, `.cpu()`), randomness, global PyTorch state, or imports of task, reference, baseline or
  evaluator modules. Keep no state derived from inputs across calls.
- Every call is timed as one CUDA-graph replay after a 1 GiB cache flush. `launch` is capturable, and
  HIP copies the argument buffer when the launch is recorded, so build arguments freshly in `run`.

Correctness traps that a quick test can miss:

- Outputs arrive filled with NaN and `torch.empty` scratch holds garbage, and a graph replay reruns
  only the kernels. Write every accumulator, counter and workspace in the same call before reading it,
  and never atomically add into memory that this call has not zeroed.
- The final evaluation runs with the caching allocators off and statically checks the waits in every
  code object you load. An access past an allocation or a missing or too-weak wait fails the candidate
  even when correctness passed; a stale read caused by a missing wait state often passes a quick test.

---

## 1. Code Object Layout

Each kernel needs three parts: the code, a kernel descriptor (`.amdhsa_kernel`), and an entry in the
code object metadata (`.amdgpu_metadata`). A minimal kernel that writes `out[i] = value + i` for one
64-lane workgroup, with a pointer and a `u32` argument (`args=[out, aka_asm.u32(value)]`):

```asm
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl fill
.p2align 8
.type fill,@function
fill:
  s_load_dwordx2 s[4:5], s[0:1], 0x0      // argument 0: out pointer (offset 0, 8 bytes)
  s_load_dword s6, s[0:1], 0x8            // argument 1: value (offset 8, 4 bytes)
  v_lshlrev_b32 v1, 2, v0                 // byte offset = work-item id * 4
  s_waitcnt lgkmcnt(0)
  v_add_u32 v2, s6, v0
  global_store_dword v1, v2, s[4:5]
  s_endpgm

.rodata
.p2align 6
.amdhsa_kernel fill
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_next_free_vgpr 4
  .amdhsa_next_free_sgpr 8
  .amdhsa_accum_offset 4
  .amdhsa_kernarg_size 16
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: fill
    .symbol: fill.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 8
    .vgpr_count: 4
    .max_flat_workgroup_size: 256
    .args:
      - { .size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global }
      - { .size: 4, .offset: 8, .value_kind: by_value }
...
.end_amdgpu_metadata
```

Guidelines:
- With `.amdhsa_user_sgpr_kernarg_segment_ptr 1` the argument pointer arrives in `s[0:1]`. With
  `.amdhsa_system_sgpr_workgroup_id_x 1` (on by default) the workgroup ID X arrives in the first SGPR
  after the user SGPRs (`s2` here); Y and Z follow when enabled. The work-item IDs arrive packed in
  `v0` on gfx950: X in bits 9:0, Y in bits 19:10, Z in bits 29:20 (`.amdhsa_system_vgpr_workitem_id 1`/`2`
  enables Y/Z). They do not arrive in `v1`/`v2`. For a 2-D or 3-D block, mask X with `0x3ff`.
- `.amdhsa_next_free_vgpr` and `.amdhsa_next_free_sgpr` must cover every register the code uses;
  `.amdhsa_next_free_vgpr` counts architectural VGPRs and AccVGPRs together.
  gfx950 has a unified VGPR file, so `.amdhsa_accum_offset` is required: a multiple of 4, the first
  AccVGPR. Set it to `.amdhsa_next_free_vgpr` (rounded up to 4) when the kernel uses no AccVGPRs.
- Static LDS goes in `.amdhsa_group_segment_fixed_size` and `.group_segment_fixed_size`, and both must
  agree. Static plus `shared_bytes` must fit gfx950's 160 KiB of LDS per workgroup.
- `.max_flat_workgroup_size` must be at least the launched workgroup size.
- `.kernarg_segment_size` and `.amdhsa_kernarg_size` cover the packed arguments; offsets follow the
  natural-alignment packing above (a `u32` after a pointer sits at offset 8; a pointer after a `u32`
  at offset 8 + 4 rounds up to 16).
- If an argument entry has a `.name`, do not call it `y`, `n`, `yes`, `no`, `on`, `off`, `true` or
  `false`: the LLVM YAML reader in the ROCm 7.x image reads those as booleans, even quoted, and the
  assembler stops at `.end_amdgpu_metadata` with `invalid HSA metadata`.
- Check what was assembled with `/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx950 <file>.co` on a
  code object you build the same way in a scratch directory.

---

## 2. Memory Access

- `global_load_dwordx4 v[4:7], v1, s[4:5]` loads 16 bytes per lane from the SGPR base plus a 32-bit
  VGPR offset. 16 bytes per lane across a wave is the widest coalesced load.
- `buffer_load_dwordx4` with a buffer resource gives hardware bounds checks: out-of-range loads return 0
  and out-of-range stores are dropped. That handles unaligned tails without branches; workloads include
  sizes that are not multiples of 16. Details that matter on gfx950:
  - The check is per dword and includes `soffset`: a dword is kept only when all four of its bytes lie
    below `num_records`. A `num_records` that is not a multiple of 4 drops the partial last dword, so
    an odd BF16 or FP8 tail reads 0. Round `num_records` up to 4 and mask the extra bytes in registers.
  - A descriptor whose `word3` data format is 0 is unbound: every load returns 0 and every store is
    dropped. Use a valid format, for example `word3 = 0x00020000`.
  - The assembler silently truncates a MUBUF `offset:` of 4096 or more.
- Direct-to-LDS loads (`buffer_load_dword ... lds`, `global_load_lds_dwordx4`) write lane-linear
  addresses (M0 base + offset + lane * size), so apply any swizzle on the global side. A scalar write
  to M0 needs 1 wait state before the load that uses it. Every active lane writes, and a lane whose
  source is out of range writes zeros, so mask off lanes that have no destination. The load counts in
  `vmcnt`: before a `ds_read` of that data use `s_waitcnt vmcnt(0)`, plus `s_barrier` when another wave
  reads it. Before a direct-to-LDS load overwrites a tile that other waves still read, issue
  `s_waitcnt lgkmcnt(0)` and `s_barrier` first; a barrier after the overwrite has started is too late.
- Cache-policy modifiers on gfx950 loads and stores are `sc0`, `sc1` and `nt`; `glc`, `slc` and `dlc`
  do not exist here. Scope is the wave by default, the workgroup with `sc0`, the device with `sc1` and
  the system with both; `nt` marks data that will not be reused. Hints can help or hurt per buffer:
  measure.
- Issue independent loads back to back and wait once. `s_waitcnt vmcnt(N)` waits until at most N vector
  memory operations are outstanding, so a nonzero N overlaps the next loads with compute.
- `s_waitcnt lgkmcnt(0)` covers scalar loads and LDS. Scalar loads can return out of order, so
  only `lgkmcnt(0)` is safe after several `s_load`. Stores count in `vmcnt` too. The counters hold at
  most 63 (`vmcnt`) and 15 (`lgkmcnt`) outstanding operations.
- Small-M GEMMs read the weight once and are bound by memory bandwidth. MI355X HBM streams about
  6 TB/s in practice (8 TB/s on the datasheet); scoring flushes the caches before every timed call, so
  plan for cold weights.

---

## 3. Arithmetic for BF16 and FP8

- `v_dot2_f32_bf16 vdst, vsrc0, vsrc1, vsrc2` multiplies two packed BF16 pairs and adds the products
  and `vsrc2` in FP32.
- MFMA on gfx950: `v_mfma_f32_16x16x32_bf16` and `v_mfma_f32_32x32x16_bf16` accumulate BF16 products in
  FP32; FP8 and MXFP4/MXFP6 variants exist (`v_mfma_f32_16x16x128_f8f6f4`, scaled forms).
- `v_cvt_pk_bf16_f32 vdst, vsrc0, vsrc1` rounds two FP32 values to BF16 with round-to-nearest-even and
  packs them.
- Keep accumulation in FP32. Correctness compares every element with a float64 reference, within a
  bound set by the baseline's own error, so an accumulation that is less accurate than the baseline's
  fails.

---

## 4. Cross-Lane Reductions and LDS

- DPP row operations reduce within rows of 16 lanes, for example `v_add_f32_dpp v1, v1, v1 row_shr:1`.
  `row_bcast:15` and `row_bcast:31` with a row mask combine rows across the wave.
- `v_readfirstlane_b32 s5, v3` moves a uniform value to an SGPR.
- Combine waves through LDS: `ds_write_b32`, then `s_waitcnt lgkmcnt(0)` and `s_barrier`, then
  `ds_read_b32`. `s_barrier` waits for no memory operation, so the `s_waitcnt` before it is required
  (`vmcnt(0)` when the published data is in global memory).
- LDS transpose reads (`ds_read_b64_tr_b16`, `ds_read_b64_tr_b8`, `ds_read_b64_tr_b4`,
  `ds_read_b96_tr_b6`) load an MFMA operand from LDS stored along the other axis. They need EXEC all
  ones, an address aligned to the access size and, except for `b96`, an even-numbered VGPR pair.

---

## 5. Wait States Are Your Job

The assembler inserts no hazard NOPs. The compiler normally does this, so hand-written code must.
- A DPP instruction that reads a VGPR written by the previous VALU instruction needs 2 wait states
  (`s_nop 1`).
- On gfx950, a `v_readlane_b32` or `v_readfirstlane_b32` right after the VALU write of its source VGPR
  can read the old value. Put `s_nop 4` between them.
- MFMA: the BF16 16x16x32 instruction is a 4-pass operation, BF16 32x32x16 and FP8 16x16x128 are
  8-pass, FP8 32x32x64 is 16-pass. After an MFMA writes its destination:
  - the next MFMA of the same shape accumulating into exactly the same registers needs 0 wait states;
  - any other read of the result (a VALU, a store, an LDS write, or another MFMA using it as SrcA or
    SrcB) needs 8, 12 or 20 wait states for 4-, 8- and 16-pass operations;
  - an MFMA reading a VGPR that a VALU instruction just wrote needs 2.
- MFMA sources must be VGPRs or AccVGPRs (SrcC may be the constant 0), multi-register operands start
  at an even register, and BF16/FP8 MFMAs ignore EXEC and write all 64 lanes.
- A VALU write to the data registers of a `dwordx3`/`dwordx4` store right after the store can change
  what is stored: leave 2 wait states (1 after a non-VALU write), whatever the offset form.
- An SGPR written by a VALU instruction (`v_readfirstlane_b32`) needs 5 wait states before a vector
  memory instruction that uses it (as a base, offset or descriptor field).
- A transcendental result (`v_exp_f32`, `v_log_f32`, `v_rcp_f32`, ...) read by a non-transcendental
  VALU instruction needs 1 wait state.
- `s_nop N` gives N + 1 wait states. Independent instructions between the two count as wait states too.

Wrong results that change from run to run, or that disappear when you add `s_nop`, usually point to a
missing wait state. A kernel that never returns is stopped by the evaluator's timeout and fails.
