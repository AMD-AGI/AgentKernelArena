# AMD Instinct MI355X (CDNA 4, `gfx950`) Hardware Guide

This hardware context applies to every kernel language; the language guide that follows shows how to
express it. Figures come from the CDNA 4 ISA reference guide and from measurements on MI355X. Where the
datasheet and a measurement differ, both are given.

## Execution model

- Wave64: a wavefront has 64 lanes. Shuffles, reductions and lane masks assume 64. A workgroup has at
  most 1024 work-items (16 waves).
- 256 CUs in 8 XCDs of 32 CUs. A CU has 4 SIMDs and each SIMD has one matrix pipe, so matrix work
  concentrated in one wave of a workgroup uses a quarter of the CU's matrix throughput.
- Workgroups are dealt to the XCDs round-robin: workgroup IDs that are equal mod 8 run on the same XCD
  and share its L2. Which physical XCD a residue lands on changes between launches, so remap by
  `pid % 8` and never assume a fixed XCD. To keep tiles that share an operand on one XCD, remap the
  program ID; the remap must be a bijection for every grid size the kernel sees, or tiles are skipped
  silently.
- The grid is not guaranteed to be resident all at once. A workgroup must never spin-wait on another;
  pass data between workgroups through a second launch. Floating-point atomics make the result depend
  on arrival order.
- Use at least one workgroup per CU. A grid under 256 workgroups leaves CUs idle: a gather kernel at
  128 workgroups reached about 55% of the bandwidth it had at 256.
- Workgroups are dispatched in ID order. When the work per workgroup varies along the grid (causal
  attention, ragged batches), give the low IDs the heavy workgroups and put empty or early-exit ones at
  the end rather than interleaved.
- Traffic between XCDs is expensive: a device-scope fence in every workgroup (HIP `__threadfence()`)
  and a shared 64-bit atomic counter (about 20% of one kernel's time) both showed up in measurements.

## Registers and occupancy

- A wave has up to 512 VGPRs: up to 256 architectural VGPRs plus accumulation VGPRs (AGPRs) from the
  same pool, allocated in groups of 8. A wave has at most 102 SGPRs.
- Waves per SIMD = min(8, floor(512 / roundup8(align4(arch VGPRs) + AGPRs))), then rounded down to
  whole workgroups. Occupancy moves in these steps: saving registers without crossing a step gains
  nothing, and forcing a higher occupancy (`waves_per_eu`, launch bounds) can spill to scratch and run
  several times slower. Higher occupancy is not always faster; measure.
- Read the compiled kernel's metadata instead of guessing: `.vgpr_count` (architectural VGPRs and AGPRs
  together), `.agpr_count`, `.vgpr_spill_count`, `.private_segment_fixed_size` (scratch bytes per lane;
  nonzero means spills or a stack array) and `.group_segment_fixed_size` (static LDS).
- Zero scratch does not prove that nothing spilled. The compiler first parks spilled VGPRs in free
  AGPRs, which raises the register total and can cost an occupancy step. In the ISA these are
  `v_accvgpr_write` / `v_accvgpr_read` pairs away from the MFMA code.

## Memory

- LDS: 160 KiB per CU, and one workgroup may use all of it. It has 64 banks of 4 bytes, but 32-bit
  accesses (`ds_read_b32`, `ds_write_b32`) behave as 32 banks with each half-wave in its own pass, so
  derive swizzles and padding for 32-bit tiles from 32 banks; 64-bit reads use all 64. Keep rows of
  8- and 16-byte LDS accesses 16-byte aligned: a misaligned 16-byte row splits each access in two, and
  a misaligned 8-byte address is many times slower. Padding a row by one element helps only 32-bit
  scalar tiles.
- Global-to-LDS loads that bypass registers exist (4 to 16 bytes per lane). There is no LDS-to-global
  copy. The LDS side of these loads is lane-linear (one base for the wave plus lane times the access
  size), so apply a swizzle on the global side. Every active lane writes: a lane whose source address
  is out of range writes zeros. Before such a load overwrites an LDS tile that is being reused, every
  wave that reads the old contents must have finished.
- LDS transpose reads (`ds_read_b64_tr_b16`, `_tr_b8`, `_tr_b4` and `ds_read_b96_tr_b6`) load an MFMA
  operand from LDS stored along the other axis, without a separate transpose pass. They need all 64
  lanes active and an address aligned to the access size.
- Caches: 4 MiB of L2 per XCD, shared only by that XCD's CUs; a 256 MiB Infinity Cache shared by the
  whole GPU. Each timed call starts after a 1 GiB cache flush, so only reuse within one call counts and
  weights come from HBM on every call.
- HBM3E: 288 GB. The datasheet gives 8 TB/s; streaming reads measure about 6 to 6.8 TB/s. Plan
  memory-bound kernels against the measured figure.
- Coalescing: the cache line is 128 bytes. Give each lane 16 contiguous bytes along the contiguous
  dimension (one `dwordx4` access) and adjacent lanes adjacent addresses.
- A workgroup barrier instruction (`s_barrier`) does not wait for outstanding memory operations. Before
  a barrier that publishes data to other waves, wait for the stores (`vmcnt` for global memory,
  `lgkmcnt` for LDS). HIP's `__syncthreads()` includes the fence; a bare `s_barrier` builtin does not.

## Matrix cores (MFMA)

- BF16 and FP16 on gfx950: use the 16x16x32 and 32x32x16 shapes. The CDNA 3 shapes (16x16x16,
  32x32x8) still exist but run at half the rate. Dense BF16 peaks at about 2.5 PFLOP/s.
- FP8 on gfx950 is the OCP format (`torch.float8_e4m3fn`, max 448; `torch.float8_e5m2`), not the FNUZ
  format of gfx942. The plain FP8 shape (16x16x32) is no faster than BF16. The `f8f6f4` shapes
  (16x16x128, 32x32x64) run FP8 at 2x and FP6/FP4 at 4x the BF16 rate; if either operand is FP8 the
  instruction runs at the FP8 rate. Their scaled forms take one E8M0 scale per 32 elements of K: a
  scale byte `e` means 2^(e-127), and 255 is NaN. FP4 packs two values per byte, the first in the low
  nibble.
- FP32 MFMA runs at 1/16 of the BF16 rate, and gfx950 has no TF32 instruction. A lower-precision
  emulation of an FP32 product (for example three BF16 products) must still meet the task's error
  bound, which the baseline's own error sets.
- BF16 and FP8 MFMAs write all 64 lanes whatever the EXEC mask is: never issue one under divergent
  control flow. Accumulate in FP32. MFMAs keep denormal inputs and results whatever the float mode
  says.

## Math

- The hardware exponential is base 2 (`v_exp_f32`, one instruction); a natural `exp` adds about 9
  vector instructions around it in Triton (`tl.exp`) and about 14 in HIP (`expf`). Write
  `exp2(x * log2(e))` and fold the constant into an existing scale.
  Transcendentals do not issue alongside other vector ALU work.
- Compute in FP32 even for BF16 tensors, and convert once at the store. gfx950 converts two FP32
  values to packed BF16 with round-to-nearest-even in one instruction (`v_cvt_pk_bf16_f32`); a
  hand-written shift-and-round sequence is slower.

## Timing

- Each timed call is a CUDA-graph replay on cold caches, so host-side launch overhead is not measured,
  but every kernel launched inside `run` costs about 1.6 µs of GPU time on top of its work, and PyTorch
  fills and copies in `run` are launches too. Small cases take a few microseconds: fuse launches.
- Decide A/B questions with the task's `candidate performance` action. Profiler durations time single
  dispatches and differ from it. If you time variants yourself, use inputs with realistic random
  values: on the same binary, constant-filled operands ran 17% faster than random ones.

## Inspecting kernels on this image (ROCm 10)

Write long outputs to a file and search them.

- Profiler: `rocprofv3`. In a run on this image the command is a wrapper around the ROCm SDK core
  package's profiler. The image's own entry point aborts with an LLVM `CommandLine` error as soon as it
  is given a workload; if you see that error, call the core binary by its path:
  `"$(python3 -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')/bin/rocprofv3"`.
  A profiler that aborts does not exit, not even on `SIGTERM`, and keeps the GPU: start it under
  `timeout -k 5 <seconds>`, which kills it.
- Kernel times: `timeout -k 5 120 rocprofv3 --kernel-trace --stats --output-format csv -d prof -o run -- python3 script.py`
  writes `prof/run_kernel_stats.csv` (one row per kernel: calls and total, average, minimum and maximum
  ns) and `prof/run_kernel_trace.csv` (one row per dispatch, with its VGPR, AGPR, SGPR, LDS and scratch
  sizes and its workgroup and grid sizes). Without `--output-format csv` the profiler writes one SQLite
  database, `prof/run_results.db`, instead. That needs a temporary directory it can write: with `TMPDIR`
  unset it aborted here with `unable to open database file`. Without `--kernel-trace` it writes nothing
  and still exits 0, and `--kernel-include-regex` does not narrow it. Options such as `--kernel`, `-k`
  and `--kernel-time` do not exist; `rocprofv3 --help` is authoritative.
- Hardware counters: the command is
  `timeout -k 5 120 rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --output-format csv -d pmc -o run -- python3 script.py`,
  and `rocprofv3-avail pmc-check <names>` says whether a set can share one pass (`FETCH_SIZE` and
  `WRITE_SIZE`, the KB read from and written to HBM, each need their own; names from MI300 documents may
  not exist on gfx950). If the collection aborts with `aqlprofile API table load failed`, counters are not
  available in this container, and the profiler hangs until `timeout` kills it: work from the ISA and the
  kernel trace.
- Registers and LDS of any code object: `llvm-readelf --notes <file>.co` and look for `.vgpr_count`,
  `.agpr_count`, `.vgpr_spill_count`, `.group_segment_fixed_size` and `.private_segment_fixed_size`.
  `llvm-readelf` and `llvm-objdump` are not on `PATH`; they are in `$ROCM_PATH/lib/llvm/bin`. The
  language guide says where its compiler leaves the code object.
- Faults: `export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1; ulimit -c 0` keeps a GPU fault from writing a
  core dump into the workspace, and `AMD_SERIALIZE_KERNEL=3` makes the fault message name the faulting
  kernel.
