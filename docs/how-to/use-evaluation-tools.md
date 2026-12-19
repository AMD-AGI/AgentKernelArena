---
myst:
    html_meta:
        "description": "Run the default schema-v3 sanitizers (page-fault guard, PyTorch CSAN, TileLens, Waitcheck, rocJITsu, Volta, Triton FpSan) and opt-in GPU AddressSanitizer, ConSan and HIP-FpSan as isolated AgentKernelArena evaluation tools."
        "keywords": "AgentKernelArena, sanitizer, page-fault guard, CSAN, TileLens, Triton FpSan, GPU ASan, rocJITsu, Volta, Waitcheck, ConSan, HIP-FpSan, ROCm, gfx950"
---

# Check kernels with evaluation tools

AgentKernelArena runs kernel-analysis tools after ordinary compilation and
correctness checks and before performance measurement. Schema-v3 kernel tasks
on MI355X run a default set with no configuration; see
[Default sanitizers for schema-v3 tasks](#default-sanitizers-for-schema-v3-tasks).
The tool set is:

- A page-fault guard that reruns correctness with the caching allocators off.
- PyTorch's CUDA Sanitizer (CSAN) for cross-stream races.
- TileLens for symbolic out-of-bounds checks of Triton kernels.
- Triton FpSan for reference-versus-candidate floating-point semantic
  comparison.
- ROCm GPU AddressSanitizer (GPU ASan) for invalid device-memory accesses.
- rocJITsu for simulated LDS, direct-to-LDS and register race detection.
- Volta for symbolic execution of a launch's ISA: LDS races, barrier
  epochs, reads of a register with a load pending, and out-of-bounds LDS and
  global accesses.
- rocJITsu Waitcheck for static missing or too-weak wait detection on one exact
  final code object and kernel entry.
- rocJITsu ConSan for strict dynamic record/replay concurrency checking of one
  exact code object launched by a focused native harness.
- HIP-FpSan for explicitly ported HIP/C++ floating-point comparisons.

Capability and evidence checks fail closed; whether a finding or an
incomplete result blocks performance is controlled by the `advisory`,
`required` or `gated` policy. It is not a general sanitizer suite:
every result is qualified by the kernel language, generated
artifact, adapter, tool image, GPU architecture, and evidence that the intended
kernel was actually instrumented or dispatched.

> **Current validation boundary:** sidecar build locks, integrated startup
> controls, and end-to-end fixtures exist only for MI355X (`gfx950`). GPU ASan
> passes its safe and out-of-bounds probes on bare-metal MI355X hosts and fails
> on virtualized hosts, whose GPUs cannot service recoverable page faults on
> host memory (XNACK); it is therefore not a default. See the
> [runtime compatibility guide](../reference/mi355x-runtime.md).
> Candidate readiness still depends on language, artifact, adapter, and attestation.
> `gfx942` is unverified, and the Docker runner currently rejects
> evaluation-tool sidecars on that architecture. Do not interpret normal
> MI300/MI325 task support as sanitizer support.

## Default sanitizers for schema-v3 tasks

A run configuration without an `evaluation_tools` section runs the tools below
on every schema-v3 kernel task when the host is a `gfx950` MI355X. A task
declares nothing: each tool runs the generated workspace runner's
`python3 -m _aka_eval.evaluate ROLE sanitize LANE` action
(`src/tools/arena_eval/sanitize.py`) in its own sidecar, on the task's own
correctness cases, for whatever `target_language` the run selected.
`src/eval_tools/defaults.py` is the single source of truth for the set, the
roles and the policy; the Docker runner builds any missing default image on
first use. That build needs network access to the pinned package and source
locations; if it fails the run stops before any task starts, rather than run
without a default tool. Build the images ahead of time on hosts with limited
network access (see below), or set `evaluation_tools: false`.

| Tool | Default | Role | What it checks | Languages |
| --- | --- | --- | --- | --- |
| `page_fault_guard` | on | gate | Every correctness case with PyTorch's caching allocator and ROCr's fragment allocator off. An access past an allocation then reaches an unmapped page and the GPU faults instead of landing silently in a neighbouring tensor; an output that passed correctness but then fails it far outside its bound (a non-finite value, more than 10 times the bound, or more than 1% of elements, and at least 8, over it) is also a finding; a smaller excess is recorded as unverified, since split-K and atomic kernels vary that much from run to run. | Triton, Gluon, HIP, FlyDSL, asm |
| `csan` | on | gate | Every correctness case under PyTorch's CUDA Sanitizer: unsynchronized access to a tensor from two streams by PyTorch-visible work, which includes a HIP candidate's custom op. Raw Triton, Gluon, FlyDSL and asm launches are not visible to it. | all five |
| `tilelens` | on | gate | The smallest case with every Triton kernel run by TileLens 3.1.1 in Triton's CPU interpreter; each load and store address is checked against its tensor symbolically (z3 over program id, mask and loop bounds). A reported access is a finding only when a concrete rerun of the same case in the interpreter, with every active load, store and atomic address checked against the launch's argument buffers, reproduces an out-of-bounds access; otherwise it is unverified. Uses no GPU time. The check reads the source, so an out-of-bounds address blocks even on a load whose value is unused or that the compiler removes; `CANDIDATE.md` says so. Gluon is reported unsupported. | Triton |
| `rocjitsu_waitcheck` | on | gate | Static missing or too-weak wait detection on every kernel the role dispatched. One call on the smallest case captures the final code objects (Triton/Gluon cache, the HIP extension's embedded bundle, FlyDSL's embedded HSACO, every code object `aka_asm` loaded). | all five |
| `rocjitsu` | on | gate | rocJITsu's simulated race detector, with register wait checking and LDS write-after-write checking on: LDS races, including those of direct-to-LDS loads (`global_load_lds`, `buffer_load ... lds`), and register hazards from a missing or too-weak wait. Each captured launch becomes a replay capsule (code object, ABI, launch geometry, memory before and after) replayed once in the simulator. Triton and Gluon launches are recorded at Triton's launcher; HIP, FlyDSL and asm launches at the HIP runtime (`hipLaunchKernel`, `hipExtLaunchKernel`, `hipModuleLaunchKernel`, `hipExtModuleLaunchKernel`, and `aka_asm`'s launch), with their arguments decoded from the code object's metadata. | all five |
| `volta` | on | gate | Volta's symbolic execution of each distinct captured launch's ISA, from the same replay capsules: VR1 an LDS read/write race, VR2 a barrier-epoch violation or deadlock, VR3 a read of a register with a load pending, VR4 an out-of-bounds LDS access, VR6 a global access past the end of an array. Runs on the CPU after the capture, for at most 8 distinct launches and 900 seconds of analysis per role, disassembly included. | all five |
| `triton_fpsan` | on | signal | The smallest case through Triton FpSan for the candidate and the baseline. A different digest means a different floating-point expression, which a correct rewrite (online softmax, another reduction order or precision) also produces, so this never blocks. | Triton or Gluon candidate with a Triton or Gluon baseline |
| `gpu_asan` | **off** | gate | Every correctness case with GPU AddressSanitizer instrumentation: HIP rebuilt with `-fsanitize=address -shared-libsan --offload-arch=gfx950:xnack+`, Triton and Gluon compiled with `TRITON_ENABLE_ASAN=1` and buffer ops off. | HIP, Triton, Gluon; bare-metal hosts only (hand-written `asm` carries no instrumentation) |

Turn the stage off with `evaluation_tools: false` (or `enabled: []`). Any
explicit `evaluation_tools` section is used exactly as written instead of the
defaults. A `qa_auditor` run starts no default tools, because it never
evaluates a candidate. A run that selects no schema-v3 kernel task, such as a
run of the schema-v2 end-to-end serving tasks under `tasks/e2e/`, starts no
default tools either: the tools have no serving adapter, and serving tasks run
on their own runtime image. The quality loop gates a candidate on
`pass_tool_gate` like scoring does; it promotes a candidate to baseline only
when every gate tool that can check the candidate's language ran to completion
without a finding the old baseline does not share, so a timeout, tool error or
missing runtime blocks promotion (an inconclusive result does not). rocJITsu,
Waitcheck and Volta count as timed out when the capture timed out or time
limits left no launch (for Volta, in both layouts) with a verdict, and Volta
as a tool error when its solver crashed and no launch has a verdict. The
default tools do not run on a multi-GPU task (a contract with `world_size`
above 1): each lane calls the operator in one process on one GPU, so every tool
records the task as `unsupported`. To add
GPU ASan on a bare-metal host, list the defaults plus `gpu_asan`:

```yaml
evaluation_tools:
  policy: gated
  enabled: [page_fault_guard, csan, tilelens, triton_fpsan, rocjitsu_waitcheck, rocjitsu, volta, gpu_asan]
```

### Gate and signal roles

The default `gated` policy reads each tool's `role` (`gate` unless the tool is
a semantic comparison; set `evaluation_tools.tools.<tool>.role` to override):

- A `gate` blocks performance, and therefore the score, only on a definite
  finding: a fault, a sanitizer report, a race or hazard record, or an output
  far outside its bound with the allocator changed.
- After a candidate finding on a schema-v3 task the manager reruns the same
  tool on the task's baseline (the task's generated runner takes the role).
  A task that declares its own adapter for a tool (a command, a code object,
  a replay capsule) names one artifact, the candidate's: there is no
  baseline to rerun the tool on, and a finding blocks. When every candidate
  finding is also one of the baseline's, the
  finding is recorded with `baseline_also_found: true` and does not block:
  the reference implementation does the same thing. Any other finding
  blocks, including a race or out-of-bounds access of another kind or
  between other instructions in a kernel whose baseline already has one.
  The comparison works on findings, not on report lines:

  - **One finding per site.** A tool repeats a report: for another launch of
    one code object, from another workgroup or lane, for another byte between
    the same two instructions. Each side's reports are merged into one
    finding per kind, kernel, site and code object. The same site in two
    code objects that export the kernel is two findings.
  - **One baseline finding excuses one candidate finding.** The candidate
    is excused only when every finding can have a baseline finding of its
    own. Whether that is possible is decided by a maximum matching, so the
    verdict does not depend on the order of the reports. A candidate with
    more findings than the baseline added one. The search tries the same
    site first; which of several possible baseline findings a finding is
    recorded with is the search's choice, not part of the verdict.
  - **At the same site.** A candidate finding takes the baseline finding of
    the same kind, kernel and site. Where both name their instructions, the
    names must agree, since other code can lie at the same offsets of a
    changed code object. Where one of them does not (a rocJITsu report
    without its trace rows), the two must be in the same code object. That
    also holds where neither does and the site is a bare place in the code
    object (the offsets of a rocJITsu or Waitcheck finding): offsets say
    nothing about the code in another code object. A site that describes
    the defect itself (the position a Volta run stopped at with what it did
    there, a TileLens location) matches in any code object.
  - **Where the code moved.** A candidate that changes a kernel moves its
    code: the baseline's own hazards then lie at other offsets and use
    other registers. A finding that names its instructions therefore also
    takes a baseline finding of the same kind, kernel and pattern, when it
    is in a code object the baseline did not run. In changed code the gate
    cannot tell which instruction came from which, so this compares what
    the defect is and how often the kernel has it, not which instruction it
    is at. The kernel's name is the one thing that ties changed code to the
    baseline's: a finding in a kernel of another name is not matched. The
    pattern is the hazard and the instructions involved, by name, without
    operands, offsets or line numbers (`RAW vgpr lgkmcnt
    v_mfma_scale_f32_32x32x64_f8f6f4<-ds_read_b64_tr_b8` for rocJITsu, the
    wait counter and the two instructions for Waitcheck, the conflict and
    its instructions for a Volta witness). In a code object the baseline
    ran too, nothing moved: a finding there is the baseline's only at its
    site in that code object, and takes no finding of another code object,
    whether by pattern or because the offsets happen to agree. So a
    candidate that keeps one of the baseline's code objects and reports the
    hazard between another pair of the same instructions in it has a
    finding the baseline's run lacks, and is blocked. The schema-v3 tools
    list a run's capture inventory (`code_objects` in the tool's result):
    every module the run loaded and every code object it launched, with or
    without a finding in it, also one the tool skipped or failed on. A
    module the baseline run loaded and never launched is in the list,
    though rocJITsu and Volta do not replay it: a candidate that launches
    it has no baseline finding there to match.
  - **Without a place.** A finding with neither kernel, location nor pattern
    (a page fault, an allocator-sensitive output, a CSAN race) takes a
    baseline finding of its kind. Not the other way round: a baseline
    finding without a place does not excuse a candidate finding that has
    one. A role that faults in one case and returns changed outputs in
    another has both findings of the page-fault guard, and a baseline that
    only faults excuses the first alone. A run that faulted is no whole
    run, so the changed outputs next to a fault are not excused, and in a
    baseline they excuse nothing: a baseline that faults and changes
    outputs excuses a candidate's fault and not its changed outputs. A
    fault the process printed is a finding whatever its report holds. Next
    to a report that cannot be used (a second report, a line that is no
    report, another lane's) it is not excused: a process that ended at the
    fault leaves no report at all.
  - **Never excused.** A finding its tool marks as not naming its defect: a
    rocJITsu report with no program counter, without the conflicting
    access (a baseline race on the same byte and lane may come from other
    instructions) or whose program counters could not be read as offsets
    in its code object, the witnesses of a Volta list that was cut short,
    and the Waitcheck hazards of a kernel one of whose diagnostics does not
    say where it is. In a baseline such a finding excuses only a finding at
    its site in its own code object, nothing in changed code, and nothing
    at all where the tool names no code object (TileLens, CSAN, the
    page-fault guard). Reports of one site that name different
    instructions match nothing, on either side.
  - **A report of another shape.** The page-fault guard, CSAN and TileLens
    read the report the task's runner prints. A report with an entry that
    is not as the runner writes it (a case row or access record that is
    no mapping, a location that is no list of strings) still gives its
    findings, and none of them is excused: what was skipped may say more
    than what was read. The same holds for a metric that cannot be read as
    a number, wherever in the report it stands, and for a report that
    names another lane. Such findings in a baseline excuse nothing either.
  - **Not compared.** A run whose output the worker cut at its byte limit
    says what the beginning of that output said. A candidate's findings
    from such a run stand without a baseline rerun (`baseline_check`
    records `reason: candidate_output_truncated`), and a baseline's excuse
    nothing (`truncated_streams` in the record).

  What a site is depends on the tool:

  - **rocJITsu**: the kind of memory, the hazard (`RAW`, `WAR`, `WAW`), the
    wait counter of a register hazard, and the offsets of the two accesses
    in their code object, which the replay launcher reads from where the
    runtime loaded it. The current access comes first, except for a
    write-after-write, whose two stores are named in the order of their
    offsets in the site and of their names in the pattern: they are the
    same defect whichever a run saw second, and another build can lay them
    out the other way round. The location also names the workgroup, wave and
    lane, the LDS byte or register, the wave on the other side of the race
    and the instructions' text; these are not part of the site. rocJITsu
    reports a race from whichever workgroup reached it first, and that
    differs between two runs of one code object: three runs of an unchanged
    FlyDSL baseline named workgroups 10, 46 and 2 for the same hazard. On a
    run whose log does not say where the code object was loaded (a runtime
    without the loader extension, or a task's own launcher outside the
    schema-v3 lane, which does not print it), a report keeps its absolute
    PCs, which differ from run to run. Such a report cannot be compared: it
    is a finding no baseline excuses, and in a baseline it excuses nothing
    (any pair of the same instructions in the code object would have its
    pattern).
  - **Waitcheck**: the wait counter and the offsets of both instructions,
    the one that uses a result and the one that produced it. The location
    is the using instruction alone, which several missing waits share when
    one instruction uses several results. A diagnostic without the
    producer's offset says `?` for it: at its site it matches only a
    baseline diagnostic that lacks it too, for the same counter and using
    instruction. Like any
    finding that names its instructions, it can also be matched by pattern
    in changed code. A diagnostic without its own offset cannot be placed.
    Alone it leaves the kernel without a verdict, which the gate records as
    unverified. Next to hazards that say where they are, those stay
    findings; the list is then not all of the kernel's hazards, so no
    baseline excuses them, and in a baseline they excuse only the same
    hazards of the same code object.
  - **Volta**: for a witness, its rule (VR1 to VR6) and the two instructions
    with their lines, counted from the kernel's label so code added before
    the kernel does not move them. The byte and the threads or asynchronous
    operations are not part of the site: Volta lists a witness per byte and
    pair of threads, and the witnesses between one pair of instructions are
    one missing synchronization. A generation violation keeps the number of
    its barrier, in the site and in the pattern: violations at two barriers
    of the kernel are two findings, and one at a barrier is not the
    baseline's at another, also in changed code. A global address is named
    by its array and
    the offset into it, since absolute addresses move with the allocation
    layout (one outside every array is masked). For a run that stopped, the
    site is the instruction it stopped at (by its position in the kernel),
    in which wave, with what it did there (the register and lane of a
    pending read, the LDS offset). A deadlock is a finding when Volta names
    where the threads are blocked; one reported only as a count of blocked
    threads leaves VR2 unverified, since any two such deadlocks would
    match. A baseline list that Volta cut short excuses its listed
    witnesses where they are, in its own code object, and nothing that
    moved, since what was cut off is unknown.
  - **TileLens**: the location, relative to the role's directory, so a
    candidate that copies the baseline reports the same location. The
    concrete run lists its first 16 stray accesses and counts all of them
    (`violation_records`). A candidate whose list is not whole (more
    counted than listed, a run that ended in an error, in an exit or an
    interrupt the role raised or at a stray atomic compare-and-swap, or a
    report that does not say both the count and that the run finished) is
    not excused: an access at another place can be among those it does not
    list.

  Known limits, in both directions. A candidate that removes one of the
  baseline's hazards and adds another between the same instructions in
  changed code is excused. One that repeats the baseline's code (an unrolled
  loop, a second variant or copy of the kernel) has more findings of the
  pattern than the baseline and is blocked. A site that describes the
  defect matches in a changed code object without the instructions' names:
  a candidate instruction at the position a baseline Volta run stopped at,
  doing the same thing to the same register or offset, matches the
  baseline's abort. A candidate that gives the kernel another name is
  blocked on the hazards the baseline has in it. A tool that does not list
  its baseline run's code objects (Waitcheck, rocJITsu and Volta list them)
  lets a finding move into a code object the baseline ran without
  a finding in it. A candidate that launches a module the baseline loaded
  and never launched is blocked on a rocJITsu or Volta finding in it,
  also one the baseline has in the code it did launch. A candidate that
  adds or removes a
  barrier renumbers the ones after it, and is blocked on a generation
  violation the baseline has at one of those. Where the run's log does
  not say where the code object was loaded (a runtime without the loader
  extension, a task's own launcher), no rocJITsu report can be placed, so a
  candidate with a race is blocked on a task whose baseline has the same
  race. A read and a write that race are a read-after-write or a
  write-after-read by which of them the run saw second; a run that saw them
  in the other order would report another hazard, which the baseline's
  does not excuse (three runs of an unchanged FlyDSL baseline reported the
  same hazards in the same order).
  On a task whose baseline has a finding without a place (it faults with
  the caching allocators off), that tool cannot block a candidate's finding
  of the same kind; the other gates still apply.

  The record's `baseline_check` lists the baseline's findings (`findings`,
  with their number in `distinct_findings`) and the candidate findings this
  excused (`excused`, `excused_distinct`), each with its kind, kernel,
  locations, site, pattern and code object, and with `conflicted` or
  `complete: false` where that applies. An excused finding that was not
  matched at its site says how: `matched_by: pattern`, or `kind` for a
  finding without a place. Which baseline finding it was matched with is
  not recorded. `excused_by_pattern` counts those matched by pattern. When
  the candidate is not excused by a baseline run that gave a verdict
  (findings or clean), `unexcused` lists the findings one largest
  assignment leaves without a baseline finding (`unexcused_distinct` of
  them), each with a `reason`: `not_excusable` (its tool marks it),
  `reports_disagree` (reports of its site name different instructions),
  `baseline_has_fewer` (the baseline findings it could take are taken),
  `in_baseline_code_object` (its code object is one the baseline run had,
  with no finding at this site) or `no_baseline_finding`. `code_objects`
  lists the code objects the baseline run had (at most 64;
  `code_objects_count` of them). Each list of findings holds at most 16
  entries; the counts are of all findings. The run log names the excused
  kinds.
- Anything that is not a definite finding — an unsupported construct, a
  kernel TileLens cannot interpret, a tool error, a timeout, a capture that
  recorded nothing — is recorded as unverified (`policy_satisfied: false`) and
  does not block.
- A `signal` never blocks.

The `gated` default is a scoring gate, not a security boundary. A gate can
only withhold performance scoring: a candidate that evades or interferes
with a tool scores no higher than it would with the stage off, and what it
can hide is a finding. That makes the stage safe to run by default even
though, as described under the phase boundary below, its sidecars run in the
same phase as the agent and its results are not tamper-resistant evidence
about an adversarial candidate.

`decision.blocking` lists the findings that stopped performance; a gated
report's `decision.reasons` still lists every unverified tool. Monitor the
unverified rate per language: a candidate that a lane cannot analyze (for
example inline assembly that TileLens approximates) shows up there, not as clean. The
default per-tool deadline is 1200 seconds.

### What each lane covers and misses

- The page-fault guard catches an access only when it leaves the mapped
  allocation; a small overrun inside an allocation's rounding slack is missed.
  A buffer instruction whose descriptor carries the tensor's real size clamps
  instead of faulting. The FlyDSL baselines tested build descriptors that do
  not clamp at the tensor end, so their out-of-bounds stores fault under the
  guard.
- GPU ASan does not see Triton buffer operations (the lane turns them off,
  so it checks a slightly different kernel than the one timed) or Gluon's
  explicit `gl.amd.cdna4.buffer_load`/`buffer_store`, which the page-fault
  guard covers instead. An ASan-built HIP extension loads only in a process
  with the ASan runtime preloaded, so the lane is always a separate process.
- TileLens approximates inline assembly, which is unverified, not clean.
  Its symbolic model also over-approximates loop-carried pointer updates and
  loaded indices, so it can report an access that no execution reaches; the
  concrete rerun decides. That rerun checks only the smallest case's actual
  execution, and only against whole argument storages: an access outside a
  view but inside the storage it was sliced from is not caught.
  Its interpreter failed on every schema-v3 Gluon kernel tried (symbolic
  program ids, tuple values, `@triton.jit` helpers called from Gluon), so a
  Gluon role is reported `unsupported` rather than run.
- rocJITsu replays only what the capture recorded: up to 16 launches and
  256 MiB of reachable memory per call. A replay counts only when the
  simulator dispatched the capsule's exact code object, ran the whole launch
  and reproduced every output byte the GPU wrote. A replay whose outputs
  differ is unverified: emulated matrix (MFMA) and conversion instructions
  need not round like the hardware, and once such a value feeds a branch or
  an address the replay can take a path the GPU did not. The races such a
  replay reports are listed in the record's `unattested_races`, never as
  findings. A race seeded into a kernel can change its outputs, so such a
  replay may not reproduce them either. Only reports of the capsule's kernel
  count: the replay launcher's HIP calls can dispatch ROCm helpers (a fill),
  whose reports are listed in `other_kernel_races`. The capsule's kernel is
  attested by the ELF symbol of a dispatch record, and by its display name
  only when the record names no symbol. A report that names only
  a display name is attributed through the dispatch records; one that cannot
  be attributed leaves a launch with no attributed finding unverified. `replay_outputs` counts replays whose outputs matched exactly,
  differed, or did not complete. The replay of a capsule built from the
  capture places each buffer at the offset its captured address had in a
  64 KiB block (an address the capsule's declared alignment rules out keeps
  that alignment; a task-provided capsule's buffers stay where `hipMalloc`
  puts them), so a kernel that picks a path
  by a pointer's alignment takes the GPU's, but distances between buffers are
  not kept: a kernel whose path depends on them could take another path that
  still writes the same bytes (a known limit). The replay marker must name the
  digest of the capsule replayed. Tensor-descriptor arguments and
  non-zero global scratch cannot be lowered yet. Each replay starts from a
  freshly loaded code object, so a device global variable (`__constant__`,
  `__device__`) holds its initializer, not a value the role wrote to it
  (`hipMemcpyToSymbol`); the exact-output check catches a replay whose
  outputs diverge, not one that reaches the same bytes by another path (a
  known limit). A Triton BF16 scalar is
  passed as the bits Triton's launcher gives it (the upper half of its fp32
  value); a value BF16 does not represent exactly leaves the launch
  unverified, since launchers that truncate and ones that round differ on it. Replay relocates a launch's
  arguments, not the contents of its memory, so a launch (Triton or HIP) is
  not recorded when the memory it reaches holds, in an 8-byte word at any
  4-byte boundary (a pointer packed at another offset is not seen, a known
  limit),
  an address inside one of its allocations or a caching-allocator block (an
  array of pointers, a descriptor, or stale contents of an output buffer that
  happen to hold one), or any other word from 4 GiB up to the 48-bit
  address limit that the HSA runtime says is memory it allocated, pinned or
  registered (a pointer table naming a `hipMalloc`'d buffer; at most 65536
  distinct words are looked up per launch, and a launch with more is not
  recorded). A word below 4 GiB is not looked up. A HIP-runtime launch is not
  recorded when its code object was loaded before recording began, when a
  packed argument buffer (`aka_asm`'s, or a module launch's `extra`) holds a
  nonzero byte in no argument the kernel's metadata declares (the kernel
  receives the whole buffer; replay would pass zero), when a
  by-value argument holds, at any byte offset, an address of memory the
  runtime allocated, pinned or registered (it cannot be relocated for
  replay), when its code object is a compressed offload bundle, when it
  overlaps a launch on another host thread (either memory snapshot could hold
  the other's writes), or when it goes through a dispatch API the recorder
  does not decode (cooperative, multi-device, `hipLaunchKernelExC`,
  `hipDrvLaunchKernelEx`, `hipGraphLaunch`, the deprecated
  `hipHccModuleLaunchKernel`, and the per-thread-default-stream `_spt`
  launch variants). Launches of
  PyTorch's and ROCm's own libraries (rocBLAS, hipBLASLt, MIOpen and others)
  are not the role's kernels and are not recorded, nor is a launch from an
  offload bundle with several different gfx950 images (feature variants such
  as `xnack+` and `xnack-`), since the runtime picks one by the device's
  settings, nor a launch of a kernel stub whose name is defined with
  different code in several of the role's code objects (the launch does not
  say which one ran). Each skipped launch leaves
  rocJITsu and Volta unverified, and so does a role whose recorder could not
  be installed, a launch the tool's deadline left
  no time to replay, or one its index does not account for (Volta analyses
  identical launches once; a repeat must be identical to an analysed one).
  The capture records the second of two calls (the first compiles and loads
  modules); a role kernel only the first call launched, such as a one-time
  initialisation, leaves rocJITsu and Volta unverified for a HIP, FlyDSL or
  asm role (a kernel is its code object and symbol: the same name in another
  module is another kernel), and its module's code is still given to
  Waitcheck. For a Triton or Gluon role the same holds for a compiled kernel
  (code object and name) only the first call launched, such as another
  specialization of a function the second call launched; launches inside
  Triton's autotuner benchmarking are its trials, not the role's launches,
  in either call.
  Waitcheck's capture keeps the code of such a kernel. Waitcheck reads code objects, not launches: its capture (also
  of a Triton or Gluon role) keeps each launched kernel's code object and
  name, takes no memory snapshot, writes no replay record and is not held to
  the replay's launch and memory limits, and a launch the recorder
  skipped leaves it short only when its code object is missing too. The
  recorder forwards each HIP call to the runtime's own definition, also when
  a Python extension loaded the runtime into a local scope.
  Of a module the role loaded at run time, or a FlyDSL or asm code object,
  it checks the kernels launched from it (a module launch through an API
  the recorder does not decode still names its kernel by its function
  handle); a kernel its deadline left
  no time for is unverified. A
  launch of the role's that names no single module kernel (`hipGraphLaunch`,
  the multi-device APIs), or a module launch whose code object the recorder
  cannot recover, leaves every tool unverified, since its code may be in a
  module no tool lists.
- Volta checks one workgroup of each launch. The capture records no element
  types, so each array is a whole allocation of 32-bit words: pointers into
  one allocation reach one array (an interior pointer is passed as its
  address), and an access past a tensor but inside its allocation is not out
  of bounds there. A PyTorch tensor's allocation is the size it requested,
  not the rounded allocator block it sits in; a pointer into a block's
  padding, or into an allocator block that holds no tensor, is not
  recorded. Each array lies in a 4 GiB block of its own at the
  offset its captured address had in one (the low 32 bits are kept), in the
  order of the captured addresses, so a branch on a pointer's alignment or on
  which of two pointers is lower takes the GPU's path, and an access past
  an array's end reaches no other array; distances between allocations are
  not kept. An access past an array's end that, taken from that array, falls
  inside another allocation of the launch at the captured addresses leaves
  VR6 unverified, not a finding: on the GPU it may have been that
  allocation's element. A kernel whose path depends on the distance between
  two allocations (rather than their order or alignment) can take another
  path in this layout than on the GPU, so every launch is run again with
  every allocation at its captured address, and a verdict counts only where
  the two runs agree: a rule is proved only when both runs prove it, and a
  rejection is a finding only when the second run rejects the same rule at
  the same instruction and the same access, each global address taken back
  to where the capture read it (the two layouts may name one address by
  different arrays). Anything else, also a second run that does not
  conclude, is unverified. This doubles Volta's analysis time per launch.
  A launch identical to an analysed one, at the same captured addresses,
  has that one's verdict (its findings are not counted again; the result's
  `repeated_launches` counts such launches); at other addresses it is
  analysed again.
  A report longer than 64 MiB stops the run, which is then unverified. The capture names each allocation by its device address. A global address in a finding's
  location is named by its array (in argument order) and offset. A launch is analysed once per distinct code object,
  launch description (the contents of small input arrays included) and set
  of captured addresses. A run
  Volta concludes `UNKNOWN`, or rejects on a check no rule reads (resource
  lifetime), proves no rule; an allocation that is not whole 32-bit words is
  not described and stays unverified, and so is a kernel that declares a
  hidden argument whose value the capture does not record (a hostcall,
  printf or heap buffer, a queue or aperture address, a multi-grid or
  device-enqueue field: printf, assert and device malloc use them); the
  geometry, dynamic LDS size and the arguments that are zero for a recorded
  launch (remainders, global offsets) are filled. The scoring process checks that the
  analysed capsule, assembly and launch description, and every run's log, are
  the entry point's files (regular files inside its output, with the digests
  it recorded), that the capsule is the one built beside its launch's record and
  says what that record says (code object, kernel, grid and the memory every
  pointer reaches; for a HIP-runtime launch also its block, dynamic LDS and
  every argument, each passed as its metadata declares it (an 8-byte global
  buffer as a pointer, anything else as bytes), for a Triton launch its workgroup size (`num_warps` times
  the warp size), dynamic LDS and its pointer and scalar arguments, each
  in the slot its signature gives and a scalar compared as the bytes the
  kernel receives; a capsule's scratch must follow from the record and it
  may relocate no memory, since the launcher acts on both before the
  dispatch; rocJITsu checks the same), and recomputes the description from the
  capsule. Volta's AMD
  model has only input and output arrays; an allocation the launch changed is
  an output whose elements can be read only after the workgroup wrote them,
  so an in-place update stops the run, which is then unverified, as is any
  instruction Volta does not model. Unchanged bytes do not prove a launch
  did not write an allocation: a run that stops writing one described as an
  input is repeated with it as an output, and the scoring process
  recomputes the description with that allocation as an output. What a
  run found before it stopped stands even when the repeat runs out of time,
  and is confirmed by its own run at the captured addresses, under its own
  description (the repeat can stop before reaching it). A code
  object whose metadata names no target (the vendored asm kernels) is
  disassembled for the processor its ELF header names. Lanes of one store writing one LDS word
  (a write/write conflict alone) is unverified, not a finding: Volta cannot
  compare the values written. A read of an LDS word no wave wrote (VR5) is
  never a finding. The image's Volta lists every witness of a failed check
  (upstream prints three and counts the rest); were a report to count some,
  a count names no conflict, so the rule would be unverified, and no
  baseline finding would excuse the listed ones, since the list would be
  incomplete (also when only the run at the captured addresses lists them
  incompletely). A failed check that names no witness is unverified too.
  An epoch witness keeps the thread behind each of its events. Input arrays of up to 64 Ki words carry their captured
  contents, so indices loaded from them stay concrete.
- CSAN sees PyTorch dispatches only; AKA's static policy already forbids
  candidates from switching streams.

Not enabled for v3 candidates: ConSan (it needs a focused native loader and an
independent oracle per code object; rocJITsu covers LDS races on the same
captures), HIP-FpSan (each candidate must be hand-ported to `fpsan::Value`),
and Triton's own `consan`/`gsan` instrumentation modes (`consan` is
implemented only for `gfx1250` and is a silent no-op on `gfx950` even though
the compile metadata records it; `gsan` is NVIDIA-only).

## Keep the scoring runtime unchanged

Evaluation tools do not get installed into the agent or scoring container.
Each enabled tool runs in a separate run- or worker-scoped sidecar, reused
across that worker's tasks, and communicates with the evaluator over a Unix
socket:

```mermaid
flowchart LR
    A["Pinned scoring image<br/>agent + correctness + scoring"] -->|"health and invocation RPC"| B["One tool sidecar"]
    B -->|"bounded logs and structured result"| A
    C["Repository tree"] -->|"/input read only"| B
    D["Per-worker artifact namespace<br/>.eval-tool-artifacts/label"] <-->|"/artifacts read/write"| B
    E["Per-tool socket directory"] -->|"one writable UDS path"| B
```

The runner creates a narrow repository-root
`.eval-tool-artifacts/<worker-label>` namespace. It mounts only that directory
as writable `/artifacts` in each sidecar and explicitly bind-mounts the same host
directory read/write at `/workspace/.eval-tool-artifacts/<worker-label>` in the
scoring container. The explicit submount keeps reports writable when the broad
repository mount is read-only, as it is in the quality loop, and avoids asking
Docker to create bind sources on a root-squashed NFS home. Task workspaces and
captured source evidence are not reachable through a writable sidecar alias.
In ordinary and parallel runs, the runner also overlays the top-level
`.eval-tool-artifacts` namespace read-only before overlaying only the current
worker child read/write. This prevents the broad writable repository mount from
becoming a second path to sibling workers' reports or bind sources.
All sidecars for that worker still share this artifact namespace. Each sidecar
receives only its own nested writable socket directory, while the scoring
container receives the socket parent read-only. These changes reduce accidental
cross-tool mutation, but do not create an agent/evaluator trust boundary; the
remaining security consequences are described later.

All six tool images bake the worker, trusted replay helper, and synthetic
probes into the read-only image at `/opt/aka-eval-tools`. Worker startup verifies
that it imported this image-owned tree rather than the repository mounted at
`/input`. This protects the sidecar control-plane code from a task changing the
checkout used by a running worker; candidate-specific commands and inputs remain
separate, explicitly mounted data.

The ROCm 10 `gfx950` tool profile uses this scoring image:

```text
lmsysorg/sglang:v0.5.20-rocm10-mi35x
lmsysorg/sglang@sha256:e20849665c105d389ef91d23c0dc73931aaa6f02056dd10e7b43e4f16c79df69
```

When any evaluation tool is enabled, the runner resolves Docker's immutable
local image ID for both the selected scoring-image reference and the
content-addressed manifest reference above. Startup fails unless the two IDs are
identical, then launches the scoring container by that verified ID rather than
the mutable tag. A different tag that is an exact alias of the same image is
accepted; an upgraded, rebuilt, or retagged scoring image is rejected even if it
looks compatible. The selected reference and verified image ID are recorded under
`plan.source_evidence.metadata.scoring_runtime`, serialized with the report,
and covered by the plan fingerprint.

Every sidecar uses the same digest-pinned ROCm 10 base as scoring. Triton
FpSan uses the base image's compiler and checks its exact package version; it
does not install the older Python 3.10 / ROCm 7.2 wheels. GPU ASan installs its
checksum-locked runtime into a separate versioned directory. Native rocJITsu
engines and Volta retain their pinned GCC or Rust build stage, then run and compile candidate
fixtures in the ROCm 10 runtime stage. Tool-specific dependencies stay inside
their sidecars. A sidecar is not a replacement scoring image and must not be
used to establish a new performance baseline.

FlyDSL does not promise that every generated artifact or task remains compatible
across releases. If the scoring image, FlyDSL, AITER, PyTorch, ROCm, or Triton is
upgraded later, treat that as a benchmark-runtime migration: rerun compilation,
correctness, held-out, sanitizer positive/negative fixtures, and performance
baselines rather than assuming backward compatibility.

The pinned sidecar dependencies are recorded in
`docker/eval-tools/images.lock.yaml`:

| Sidecar | Isolated dependency change |
| --- | --- |
| `triton_fpsan` | Bundled AMD Triton `3.8.0+git4cff872c.rocm10.0.0`; equivalent and known-wrong comparisons each require compiler instrumentation metadata. |
| `gpu_asan` | Checksum-locked ROCm 10 ASan packages, separate from the normal scoring SDK. |
| `rocjitsu` | rocJITsu from pinned `rocm-systems` commit `32557c8c...` (the race plugin with direct-to-LDS tracking and LDS write-after-write reports), built with GCC 13 for `gfx950`. |
| `rocjitsu_waitcheck` | rocJITsu Waitcheck experimental C API and CLI from pinned `rocm-systems` commit `38accdf9...`; zstd source is separately checksum-locked. |
| `rocjitsu_consan` | rocJITsu ConSan HSA hook from pinned `rocm-systems` commit `ed35c0b...`, forced to strict record/replay mode. |
| `volta` | Volta (`francois141/revolta`, MIT) `volta_cli` from pinned commit `886c9fd1...`, built by Rust 1.100.0 (installed by rustup-init 1.29.4, checked against its published SHA-256) with that commit's lock file and one patch (`docker/eval-tools/volta/list-every-witness.patch`) so its report lists every witness of a failed check instead of three. |
| `hip_fpsan` | HIP-FpSan headers/source from pinned commit `0ac9be8a...`. |
| `page_fault_guard` | None: the scoring base unchanged (the lane only switches allocators off). |
| `csan` | None: PyTorch's bundled `torch.cuda._sanitizer`. |
| `tilelens` | TileLens `3.1.1` and the wheels its sanitizer imports, hash-locked in `docker/eval-tools/tilelens/requirements.lock` and installed with `--no-deps` into `/opt/tilelens/site-packages`, which only the TileLens lane imports. |

## Understand support levels

“The engine can execute a code object” and “the evaluator can safely wrap a
Python submission” are different claims. The report therefore records four
capability dimensions:

| Dimension | Question |
| --- | --- |
| `engine` | Can this analysis engine reason about the language or generated ISA? |
| `adapter` | Is there a task-specific build, comparison, or replay path that identifies the exact candidate? |
| `runtime` | Is the isolated sidecar reachable, architecture-matched, and carrying the required assets? |
| `effective` | Is the tool ready after combining the other three dimensions? |

Possible states are `ready`, `adapter_required`, `unsupported`,
`not_applicable`, and `unavailable_runtime`. A non-ready tool is not executed.
Unsupported tooling is also not converted into an ordinary kernel correctness
failure.

### Use evaluator plugins, not agent skills, for enforcement

A sanitizer belongs in the evaluator control plane. An agent skill, prompt, or
tool-use recipe may help an optimizer author an adapter or interpret a report,
but it runs on the untrusted optimization side and cannot prove that a required
check happened. It must never be the source of a scoring gate.

The extension boundary deliberately separates four responsibilities:

| Layer | Responsibility |
| --- | --- |
| Core manager | Resolve task profiles, combine capability states, enforce policy, fingerprint plans, and serialize one stable report schema. It contains no sanitizer-specific parsing. |
| Tool plugin | Implement deterministic `assess`, `build_invocation`, and `parse` behavior for one tool. It converts raw output into independent execution/finding states. |
| Sidecar runtime provider | Own the pinned image, dependencies, health evidence, runtime-internal paths, architecture guard, and synthetic startup control. |
| Task adapter | Compile or replay the exact candidate and emit candidate-specific build/dispatch attestation. It is selected by language/artifact kind, not merely by tool name. |

This makes a future analyzer additive: add its typed plugin/parser, isolated
image and lock, worker health/startup control, runner allowlist, task adapters,
support-matrix entry, and positive/negative tests without changing ordinary
correctness or performance code. The current registry is an explicit built-in
allowlist; arbitrary third-party plugin discovery is not implemented. That is
intentional while report provenance and the evaluator/agent isolation boundary
remain experimental.

### Strict support matrix

For schema-v3 tasks the framework supplies every adapter itself; see
[Default sanitizers for schema-v3 tasks](#default-sanitizers-for-schema-v3-tasks),
which supersedes the Gluon row and the "adapter required" entries below for
those tasks. The matrix describes task-declared adapters.

The following table describes the current end-to-end evaluator, not just a
successful standalone experiment. “Ready with adapter” means the task must
provide the dedicated argv/harness and required attestation described later;
it does not mean the ordinary correctness command is automatically reused.

| Kernel path | Triton FpSan | GPU ASan | rocJITsu | HIP-FpSan |
| --- | --- | --- | --- | --- |
| Editable Triton Python/JIT | Ready with comparison adapter and instrumentation attestation | Ready with dedicated command, fresh JIT cache, XNACK, and build attestation | Trusted `triton_aot` capsule replay is implemented on `gfx950`; whole-Python JIT remains unsupported, and capsule capture/binding to the correctness run is not automatic, so use it only as advisory evidence | Not applicable |
| HIP source controlled by the task | Not applicable | Ready only after recompiling the candidate with `-fsanitize=address -shared-libsan --offload-arch=gfx950:xnack+`, then attesting that artifact | Ready with a dedicated native launcher | Source port and comparison adapter required; both reference and candidate paths must explicitly use `fpsan::Value` |
| FlyDSL Python/JIT | Unsupported; FlyDSL does not use the Triton FpSan pipeline | Unsupported; the current ROCDL pipeline does not insert AMD GPU ASan instrumentation | Trusted `flydsl_aot` capsule replay is implemented on `gfx950` and detects the seeded LDS race; automatic capsule capture/binding to the correctness run is not ready, so use it only as advisory evidence | Not applicable |
| Gluon (`target_language: gluon`) | Unsupported; not qualified on Gluon kernels | Unsupported | Unsupported | Unsupported |
| Any other or unknown candidate language | Unsupported (`..._LANGUAGE_UNSUPPORTED`) | Unsupported | Unsupported | Unsupported |
| Editable Triton source inside AITER | Engine may be eligible for the explicitly selected source only, with a dedicated comparison adapter; this does not sanitize AITER library kernels | Unsupported by the current default AITER runtime path | Unsupported by the current Python/AITER runtime | Not applicable |
| AITER or another precompiled HSACO/library kernel | Cannot retrofit instrumentation | Unsupported unless the exact kernel source is rebuilt and attested; preloading the runtime is insufficient | Unsupported by the current evaluator runtime | Cannot retrofit value semantics |
| rocBLAS or RCCL internal kernel | Do not enable; library internals are outside the selected submission | The stock library is not instrumented and is not covered | Not a supported general library-runtime path | Do not enable |

Waitcheck and ConSan use narrower, explicit final-code-object adapters:

| Kernel path | rocJITsu Waitcheck | rocJITsu ConSan |
| --- | --- | --- |
| Standalone final `gfx950` HSACO from HIP, Triton, or FlyDSL | Advisory-ready only when `code_object`, `expected_kernel`, and exact `kernel_entry` identify one descriptor in an unbundled final ELF. It is static and receives no GPU device. | Advisory-ready only with `code_object`, a focused native `command` that names and loads that file, and an independent `oracle_command`. Strict record/replay must report the same FNV-1a identity and complete coverage. |
| Whole Python/JIT process | Not automatically captured or bound to the correctness dispatch. Extract and declare the exact final code object first. | Unsupported by this first integration; incidental framework and library code objects make exact candidate attribution ambiguous. |
| AITER, rocBLAS, RCCL, or another broad library runtime | A selected extracted kernel may be inspected statically, but that does not cover the surrounding runtime or prove it was dispatched. | Unsupported; the current adapter deliberately rejects broad library runtimes. |

Both tools are currently qualified only for `policy: advisory`. The generic
manager can enforce `required` when explicitly configured, but doing so for
these tools is unsupported until the selected task adapter and candidate
provenance have been independently promoted. The evaluator does not
automatically discover optimized kernels or reuse the ordinary correctness
command for either tool.

This matrix describes engine and adapter support once the corresponding runtime
is qualified. The current `gfx950` startup qualification is stricter:

| Tool runtime | Current startup qualification |
| --- | --- |
| Triton FpSan | Passing on hardware; eligible task paths can proceed to candidate attestation. |
| HIP-FpSan | Passing on hardware; explicitly ported task paths can proceed to candidate attestation. |
| GPU ASan | Not qualified on the new runtime: safe probes fail on the tested hosts. The runtime stays unavailable when its required controls fail; historical ROCm 7.2 results do not qualify this image. |
| rocJITsu | Passing on hardware with barrier-safe and deliberately racy LDS and direct-to-LDS fixtures; schema-v3 candidates are replayed from evaluator-captured capsules. |
| Volta | Passing on hardware with a barrier-safe and a deliberately racy LDS fixture; schema-v3 candidates are analysed from the same capsules as rocJITsu. |
| rocJITsu Waitcheck | Passing on hardware: a correct `s_waitcnt lgkmcnt(0)` fixture is clean and a missing-wait fixture produces one exact hazard. Candidate use still requires exact SHA-256, kernel name, and entry attestation. |
| rocJITsu ConSan | Passing on hardware in strict record/replay: a single-wave LDS fixture is clean and a two-wave conflicting fixture produces complete FNV-attributed diagnostics. Candidate use still requires an exact code object, focused loader, and separate oracle. |

Additional boundaries:

- Static Triton HSACO fixtures, including dynamic matmul, buffer-async matmul,
  and flash-attention fixtures, have executed under the `gfx950` rocJITsu
  engine. That evidence does not make `rocjitsu -- python task.py` supported.
- A FlyDSL HSACO with a deliberately missing LDS barrier produced a rocJITsu
  race report. Directly wrapping the FlyDSL Python process failed before a
  usable dispatch. The implemented adapter therefore extracts that boundary
  into a strict, single-dispatch replay capsule rather than wrapping Python.
- For Triton/FlyDSL, the rocJITsu plugin rejects arbitrary launchers, validates
  the language-specific capsule and all manifest hashes, requires `gfx950`, and
  invokes an image-owned helper that generates and compiles a native launcher.
  The parser requires the expected kernel dispatch, capsule/code-object digest
  attestation, and a successful replay/golden-output marker. The missing piece
  is automatic evaluator-owned capsule capture and proof that the capsule came
  from the exact correctness run; a task-supplied capsule is still weak
  candidate provenance.
- A deliberately out-of-bounds, **uninstrumented** HIP HSACO exited normally in
  a complete GPU ASan runtime. This is why a runtime preload alone is never
  accepted as GPU ASan coverage.
- ConSan embeds Waitcheck as a preflight. The ConSan parser records that preflight
  as metadata but does not duplicate its diagnostics as ConSan race findings;
  enable `rocjitsu_waitcheck` separately when a standalone wait-hazard result is
  required.
- `gfx942` has not completed the same image, positive-control, adapter, and
  end-to-end validation. Its status is unverified, not unsupported by theory.

## Build and check the sidecars

Building requires Docker and network access to the pinned package and source
locations. Runtime sidecars themselves start with networking disabled.

Build all ten local `gfx950` images from the repository root (a run builds
any missing default image on first use):

```bash
src/scripts/docker_benchmark.sh build-eval-tool-images
```

Each image runs its own copy of `src/eval_tools`. A build labels the image
with a SHA-256 of its Dockerfile and every checkout file the Dockerfile copies
(`com.amd.agent-kernel-arena.eval-tool-source`). Before it starts a sidecar,
the runner compares that label with the current checkout and rebuilds a
default image built from other sources. An image named by
`AKA_EVAL_TOOL_IMAGE_<TOOL>` is used as given, with a warning when its label
differs.

The default local tags are:

```text
agent-kernel-arena/eval-tool-triton-fpsan:gfx950-rocm10
agent-kernel-arena/eval-tool-gpu-asan:gfx950-rocm10
agent-kernel-arena/eval-tool-rocjitsu:gfx950-rocm10
agent-kernel-arena/eval-tool-rocjitsu-waitcheck:gfx950-rocm10
agent-kernel-arena/eval-tool-rocjitsu-consan:gfx950-rocm10
agent-kernel-arena/eval-tool-hip-fpsan:gfx950-rocm10
agent-kernel-arena/eval-tool-page-fault-guard:gfx950-rocm10
agent-kernel-arena/eval-tool-csan:gfx950-rocm10
agent-kernel-arena/eval-tool-tilelens:gfx950-rocm10
agent-kernel-arena/eval-tool-volta:gfx950-rocm10
```

Check that the workers start and report their pinned assets:

```bash
src/scripts/docker_benchmark.sh eval-tools-smoke
```

To check a subset:

```bash
AKA_EVAL_TOOLS=gpu_asan,rocjitsu \
  src/scripts/docker_benchmark.sh eval-tools-smoke
```

`AKA_EVAL_TOOLS` is a host-side subset override. When it is set for either a
smoke test or a normal run, the runner starts exactly that normalized set and
publishes it through the internal `AKA_EVAL_TOOLS_SELECTED` variable; the
scoring process then plans the same set instead of the YAML `enabled` value.
This prevents a sidecar/plan mismatch. Leave the override unset when YAML should
remain authoritative, and record any override as part of the run invocation.

Worker startup runs a tool-specific synthetic positive control before the Unix
socket appears. Health output includes its verdict, commands, durations,
bounded log paths/excerpts, and the immutable Docker image ID reported by the
worker:

| Tool | Startup positive control |
| --- | --- |
| `triton_fpsan` | Compile both equivalent and known-wrong reference/candidate pairs in separate caches; require matching/distinct digests respectively and FpSan compiler metadata for every compiled kernel. |
| `gpu_asan` | Compile and run safe/OOB HIP fixtures and safe/OOB Triton fixtures; the task profile selects the relevant lane. |
| `rocjitsu` | Under the race configuration, a barrier-protected LDS exchange and a waited direct-to-LDS load must run clean, a racy LDS exchange must report an LDS race, and a racy direct-to-LDS load must report a race on the load into LDS; every run must complete and print the detector's summary. |
| `volta` | Compile a barrier-protected and a racy LDS exchange into one code object, describe each launch as a captured one is described, run each in both layouts (apart and at a captured address), and require the production verdict rules, which count a verdict only where the two runs agree, to prove the first and reject the second under VR1. |
| `rocjitsu_waitcheck` | Compile unbundled `gfx950` code objects and run the production entrypoint, inventory, C API, and parser on the correct-wait and missing-wait fixtures; retain a direct CLI hazard check as an independent engine control. |
| `rocjitsu_consan` | Compile raw safe/racy HSACOs plus an image-owned module launcher, run the production entrypoint with separate instrumented/oracle argv, require the oracle environment to be scrubbed, and make the production parser return clean/finding with exact FNV attribution. |
| `hip_fpsan` | Require explicitly ported equivalent expressions to match and a known-wrong expression to produce a different digest. |
| `page_fault_guard` | With the caching allocators off, a safe Triton copy must pass and a store 256 MiB past its output must fault. |
| `csan` | A side-stream read ordered with `wait_stream` in both directions (after the write, before the next default-stream use) must pass; without the waits CSAN must report a race. |
| `tilelens` | Through the lane's programmatic API (a `Sanitizer` with `abort_on_error` off), an in-bounds Triton copy must record no violation and an off-by-one copy at least one; the lane's concrete interpreter check, which confirms TileLens findings, must agree on both copies. |

`eval-tools-smoke` prints this evidence and exits nonzero if a worker reports
`degraded`, including a failed nested positive control. Inspect and retain the
JSON summaries before promotion. A normal evaluation with
`positive_control: required` repeats the fail-closed check during the typed
runtime probe.

On the new `gfx950` runtime, five integrated startup controls pass on hardware;
GPU ASan remains unqualified. Startup controls qualify only an installed runtime.
They do not promote a candidate path without the language-specific adapter and
attestation in the strict support matrix.

The previous ROCm 7.2 image set passed these evaluator-manager-to-sidecar
candidate fixtures on a physical MI355X host. These historical results do not
qualify the new ROCm 10 images:

| Tool and language | Safe fixture | Seeded bug fixture |
| --- | --- | --- |
| Triton FpSan, Triton | `clean` | Numerical mismatch `found` |
| GPU ASan, HIP | `clean` | Out-of-bounds access `found` |
| GPU ASan, Triton | `clean` | Out-of-bounds access `found` |
| HIP-FpSan, explicitly ported HIP | `clean` | Wrong expression `found` |
| rocJITsu, Triton AOT replay | `clean` | Not exercised in this candidate pair |
| rocJITsu, FlyDSL AOT replay | Not exercised in this candidate pair | Missing-barrier LDS race `found` |

These are controlled synthetic fixtures that validate the current adapters,
transport, parsing, and attestation paths. They do not qualify any bundled
production task, broaden the strict support matrix, or close the AOT
correctness-dispatch provenance gap.

## Recommended rollout plan

Promote one language/tool path at a time. Do not make “all sanitizers enabled” a
global milestone.

| Phase | Work | Exit criterion |
| --- | --- | --- |
| 0. Freeze baselines | Freeze the selected scoring image and its bundled dependencies for each comparison; build each tool from its lock into a sidecar. | Existing compilation, correctness, held-out, and performance baselines remain unchanged with tools disabled. Sidecar image IDs and the verified scoring-image ID/reference are captured in plans. |
| 1. Qualify installations | Run automatic safe/known-bug startup controls on `gfx950`; require all six tools to pass on compatible hosts. | Both positive and negative lanes pass repeatedly. `eval-tools-smoke` evidence is archived and independently reviewed. |
| 2. Build trusted pilot adapters | Start with one editable Triton task for Triton FpSan, one Triton and one HIP task for GPU ASan, one native HIP task for rocJITsu, one final-HSACO task for Waitcheck, one focused native loader for ConSan, and one explicitly ported HIP-FpSan task. Put harnesses under protected `scripts/` paths and declare all inputs. | Each pilot distinguishes a safe fixture from a seeded bug, identifies the selected candidate, and produces bounded structured artifacts. No precompiled AITER/library kernel is claimed as broadly covered. |
| 3. Finish AOT capture and binding | The trusted `triton_aot`/`flydsl_aot` replay path now validates one-dispatch capsules and generates the launcher. Add evaluator-owned extraction immediately after correctness and bind the capsule to that exact candidate/case. | Safe and racy fixtures pass end to end, malformed capsules fail closed, and a task cannot substitute a different valid capsule for the correctness dispatch. |
| 4. Harden provenance and phase isolation | The runner now uses per-tool writable socket directories, a read-only socket parent in scoring, a narrow per-worker artifact mount, fresh per-invocation artifact directories, a complete serialized plan, and capsule digests in the fingerprint. Next run tools only after the agent exits, freeze the candidate, use evaluator-only/authenticated RPC and evaluator-owned artifacts, strengthen artifact/dispatch binding, and wire resume to plan freshness. | An adversarial task cannot call a worker, overwrite evidence, reach another task's artifacts, spoof a clean result, or reuse a stale report. This phase is required before sanitizer output becomes a reward signal. |
| 5. Advisory campaign | Run qualified paths with `policy: advisory` across representative and private held-out shapes; measure overhead, timeouts, log volume, flakes, false positives, and GPU recovery behavior. | Each task/tool pair has reviewed coverage cases, stable resource limits, and an explicit owner/runbook. Incomplete results remain visible and never score as clean. |
| 6. Narrow required gates | Change only individually qualified task/tool pairs to `required`; leave unsupported and not-yet-qualified paths advisory or disabled. | Required gates block seeded findings and infrastructure failures without changing ordinary correctness semantics or the scoring performance baseline. |
| 7. Add `gfx942` separately | Build architecture-specific images/configs and rerun every startup, adapter, security, and workload fixture on MI300X/MI325X. | Only mark `gfx942` supported after independent qualification; do not infer it from `gfx950`. |

This plan governs task-declared adapters. Schema-v3 tasks follow the default
set instead: framework adapters replace phase 2, the v3 capture closes phase 3
for every language's launches (Triton and Gluon at Triton's launcher, HIP,
FlyDSL and asm at the HIP runtime), and the `gated` policy with baseline rechecks replaces
the advisory/required choice of phases 5–6. Top-level resume freshness and the
same-phase agent/evaluator boundary of phase 4 remain open for every path.

## Start from the disabled example

Copy `example_configs/evaluation_tools_advisory_mi355x.yaml`. It is a normal
MI355X run configuration but has `evaluation_tools.enabled: false`, so copying
and running it does not build or start any sidecar when the host
`AKA_EVAL_TOOLS` override is unset:

```bash
cp example_configs/evaluation_tools_advisory_mi355x.yaml my_sanitized_run.yaml
```

After building the images and adding task-specific adapters, opt in to only the
tools that can actually inspect the selected task:

```yaml
evaluation_tools:
  enabled:
    - gpu_asan
    - rocjitsu
  policy: advisory
  positive_control: required
  timeout_s: 600
  tools:
    gpu_asan:
      options: {}
    rocjitsu:
      options: {}
```

Do not enable every tool merely because every image exists. On a
heterogeneous task set, irrelevant tools become `not_applicable`, unsupported
paths remain visible as unsupported, and missing adapters remain
`adapter_required`.

Timeouts are exact YAML/JSON integers from 1 through 3600 seconds; booleans,
floats, numeric strings, and larger values are rejected. A task-level timeout
must also be no larger than the run-level timeout. Explicit
`evaluation_tools` sections and per-tool entries reject unknown fields rather
than silently weakening the requested policy. Supplying both `runtime_ref` and
its `image_digest` alias is rejected when the two assertions differ.

### Select and attest each tool image separately

The host runner selects the Docker image using the default local tag or an
environment override. For example:

```bash
export AKA_EVAL_TOOL_IMAGE_GPU_ASAN='registry.example/eval-tool-gpu-asan@sha256:<digest>'
make docker-run CONFIG=my_sanitized_run.yaml RUN_ARGS='--run-suffix asan_advisory'
```

The override names are `AKA_EVAL_TOOL_IMAGE_TRITON_FPSAN`,
`AKA_EVAL_TOOL_IMAGE_GPU_ASAN`, `AKA_EVAL_TOOL_IMAGE_ROCJITSU`,
`AKA_EVAL_TOOL_IMAGE_ROCJITSU_WAITCHECK`,
`AKA_EVAL_TOOL_IMAGE_ROCJITSU_CONSAN`,
`AKA_EVAL_TOOL_IMAGE_HIP_FPSAN`, `AKA_EVAL_TOOL_IMAGE_PAGE_FAULT_GUARD`,
`AKA_EVAL_TOOL_IMAGE_CSAN`, and `AKA_EVAL_TOOL_IMAGE_TILELENS`. An overridden
image must already exist; only the default tags are built on demand.

After selecting a tool-image reference, the runner resolves its local immutable
image ID with `docker image inspect`, launches the sidecar by that bare
`sha256:...` ID, and injects the same ID as runtime identity evidence. Runtime
health reports that ID, and the typed probe fails with
`RUNTIME_REF_MISMATCH` if the planned and observed values differ. The resolved
ID belongs in the plan fingerprint. Scoring-image verification likewise launches
the scoring container by its verified local ID. A registry reference such as
`name@sha256:...` is not string-equal to Docker's local image ID and must not be
used as a manual substitute.

YAML `runtime_ref`/`image_digest` fields are identity assertions, not image
selectors. Omit them when using automatic host injection. If supplied manually,
use the exact bare ID returned by:

```bash
docker image inspect --format '{{.Id}}' <selected-image>
```

## Add a task adapter

Read [Task definition, schema, and authoring](add-task.md) before changing a task
or its analysis harness. Schema-v3 kernel tasks are the retained task format.
The shared evaluator invokes optional tools after candidate correctness and
before performance; the profile/evidence adapters read the candidate and
protected-file declarations of the execution config that the framework resolves
for the run. This page documents tool configuration, evidence requirements, and
capability limits.

For a schema-v3 kernel task the candidate is the `solution/` tree (the only
editable tree; its entry is the host function `run()`, so no GPU dispatch symbol
is declared), and the protected set includes `_aka_eval/` and `task.yaml`. The
language is the run's `target_language`. The `task.yaml` schema has no
`evaluation_profile` or `evaluation_tools` fields and needs none: every tool
uses the framework's own v3 adapter (the workspace runner's `sanitize` lanes
and the image-owned `aka_v3_entrypoint` capture for Waitcheck, rocJITsu and
Volta),
described in
[Default sanitizers for schema-v3 tasks](#default-sanitizers-for-schema-v3-tasks).
A language a tool cannot handle reports `unsupported` or `not_applicable`
there. The `evaluation_profile` and task-level `evaluation_tools` examples in
this section describe task kinds whose execution config carries them.

Run-level configuration chooses tools, policy, optional image-identity
assertions, and maximum timeout. A task may register adapters for known tools,
including ones the run has not enabled. Disabled adapters are validated but
remain dormant; they do not trigger a runtime probe or execution. Unknown tools
and malformed options are rejected. For an enabled tool, task options can
specialize its invocation and lower its timeout. A task cannot enable a tool, change the
image or top-level policy, or raise the run-level timeout.
Reserved framework options are rejected at both run and task level. They are
`positive_control_required`; GPU ASan's `asan_runtime_dir`,
`hip_asan_runtime`, `host_asan_preload`, `host_asan_lib_dir`, and
`normal_rocm_lib_dir`; rocJITsu's `rocjitsu_binary` and `config_path`; Volta's
`volta_binary`; and Waitcheck's `waitcheck_binary` and `waitcheck_capi_wrapper`; ConSan's
`consan_hook`; and HIP-FpSan's `include_dir` and `public_header`. The
host/runtime probe is the only authority for those values.

Commands must be argv lists, never shell strings. A dedicated tool command is
required because blindly reusing an ordinary correctness action could instrument the reference,
load a precompiled library kernel, or sanitize the wrong candidate.

For example, a HIP task can declare the shape of its adapters as follows:

```yaml
evaluation_profile:
  language: hip
  artifact_kind: source_aot
  framework: standalone
  instrumentation_control: recompile
  source_available: true
  submission_paths:
    - optimized_kernel.hip
    - scripts/eval_tools/run_gpu_asan.py
    - scripts/eval_tools/rocjitsu_launcher

evaluation_tools:
  tools:
    gpu_asan:
      timeout_s: 300
      options:
        command: [python3, scripts/eval_tools/run_gpu_asan.py]
    rocjitsu:
      options:
        launcher: [scripts/eval_tools/rocjitsu_launcher]
        expected_kernel: my_kernel
```

These are adapter contracts, not automatically generated files. The task
wrapper must build and launch the optimized candidate, exercise representative
inputs, and emit the required evidence. Sidecar health is the only authority
for container-internal ASan libraries and preload, the rocJITsu binary and
architecture config, the Waitcheck CLI/C API wrapper, the ConSan HSA hook, and
the HIP-FpSan include directory. The runtime probe attests and injects those
values into the plugin context; neither run nor task configuration may supply
or override them.

Common built-in option keys are:

| Tool | Required adapter options | Additional evidence/options |
| --- | --- | --- |
| `triton_fpsan` | `comparison_command` or `command` | `attestation_path`; command must emit one `AKA_FPSAN_RESULT` JSON line |
| `gpu_asan` | `command` | Candidate `attestation_path`; a HIP command must use the required compile flags. Runtime/preload/library paths come from health. |
| `rocjitsu` | HIP: `launcher` or `command`. Triton/FlyDSL: `capsule` plus an exact profile adapter of `triton_aot` or `flydsl_aot`; user launchers are forbidden on these AOT paths. | HIP may set `expected_kernel` and `race_report`. AOT capsule path must stay below the task workspace and target `gfx950`; the executable/config and trusted replay helper come from the sidecar image. |
| `rocjitsu_waitcheck` | `code_object`, `expected_kernel`, and integer `kernel_entry` | `code_object` must be an unbundled final AMDGPU ELF below the workspace. The image-owned inventory helper must attest exactly the requested `gfx950` descriptor before the C API runs. |
| `rocjitsu_consan` | `code_object`, `command`, and `oracle_command` | `command` must be a focused native argv that explicitly names and loads `code_object`; `oracle_command` runs separately without the hook. Exact SHA-256 and FNV-1a64 identities are required. |
| `hip_fpsan` | `comparison_command` or `command`, plus `evaluation_profile.fpsan_ported: true` | Candidate `attestation_path`; both paths must be instrumented. The include directory comes from health. |

The plugin validates these adapter options directly, so both tools may inspect
the same declared candidate in one advisory plan. For example:

```yaml
evaluation_profile:
  language: hip
  artifact_kind: hsaco_precompiled
  framework: standalone

evaluation_tools:
  tools:
    rocjitsu_waitcheck:
      options:
        code_object: build/optimized.hsaco
        expected_kernel: optimized_kernel
        kernel_entry: 0
    rocjitsu_consan:
      options:
        code_object: build/optimized.hsaco
        command: [scripts/load_hsaco, build/optimized.hsaco]
        oracle_command: [scripts/load_hsaco, build/optimized.hsaco, --check]
```

`hipcc --genco` can produce a clang bundle rather than a raw code object; use
`--no-gpu-bundle-output` or explicitly extract the final device ELF before
supplying `code_object`.

`attestation_path` is resolved below the fresh artifact directory for the
current tool invocation and the same resolved path is used for the injected
environment variable, metadata, and parser. Relative paths are recommended;
an absolute path is accepted only when it resolves below that invocation
directory. Native HIP rocJITsu applies the same containment rule to
`race_report` and requires the report filename to remain `race.log`; the sidecar
writes each run's rocJITsu configuration with its file sink in that report's
directory, as the schema-v3 replays do.
AOT replay does not accept a task-configured race-report path.

For tasks with an execution config, evidence includes every declared candidate path, protected task
input, and directly referenced local command input. Use
`evaluation_profile.submission_paths` for additional evidence files, not to
replace that set or declare edit permission. Paths must be workspace-relative
and cannot contain `..`. Legacy configurations retain the explicit-profile or
`source_file_path`/`target_file_path` fallback. Undeclared dependency trees are
not automatically treated as editable candidate code.

Put evaluator-owned adapter code under a harness-protected path such as
`scripts/`, not an arbitrary agent-editable `eval_tools/` directory. Also list
adapter scripts, HSACO files, and input blobs in `submission_paths` when their
contents must affect the general candidate fingerprint. A configured replay
capsule or Waitcheck/ConSan code object receives additional handling:
immediately before plan construction the manager records its SHA-256 and size under
`source_evidence.metadata.option_artifacts`, so that digest is covered by the
plan fingerprint. The validated capsule manifest contains and verifies the
HSACO and blob digests. This binds the plan to the supplied capsule bytes; it
does not prove who captured the capsule or that it came from the same dispatch
as ordinary correctness.

## Require evidence before accepting “clean”

Process success is not proof that an analysis ran. The built-in parsers require
tool-specific attestation:

- GPU ASan requires `build_attestation.json` for the declared artifact. HIP
  attestation must include all sanitizer/XNACK flags and `HSA_XNACK=1`; Triton
  attestation must include `TRITON_ENABLE_ASAN=1` and `HSA_XNACK=1`.
- Triton FpSan and HIP-FpSan currently require one build attestation whose
  evidence contains the self-declared `reference_instrumented` and
  `candidate_instrumented` booleans, plus an `AKA_FPSAN_RESULT` payload with the
  two digests. Exactly one result marker is required; zero or multiple markers,
  a timeout, or any nonzero/unknown process exit is a tool error. They do not
  validate two independently attested artifacts.
- Native HIP rocJITsu requires a canonical simulator dispatch in the
  evaluator-owned report sink, optionally matched to `expected_kernel`.
  Task-launcher stdout/stderr cannot attest a clean dispatch, even if it prints
  the complete rocJITsu prefix. The task launcher still inherits the report
  configuration, so this lane remains advisory rather than trusted reward
  evidence.
- Triton/FlyDSL rocJITsu uses the image-owned replay helper instead of a task
  launcher. It revalidates the capsule and manifest, generates the native
  launcher, and requires an exact capsule/code-object attestation, expected
  kernel dispatch, and `AKA_REPLAY_RESULT pass`. Missing or changed evidence is
  inconclusive. This is stronger replay integrity, but the task-supplied capsule
  is not yet automatically tied to the correctness run.
- rocJITsu Waitcheck re-hashes the selected final code object, inventories its
  descriptors with the image-owned CLI, matches the exact kernel name and entry,
  and obtains structured diagnostics through the stable C API. Missing,
  duplicate, truncated, or incomplete evidence is inconclusive.
- rocJITsu ConSan re-hashes the code object, requires the configured launcher to
  name it, matches the hook's FNV-1a64 identity, enforces strict record/replay
  completeness and accounting, and runs a separate correctness oracle without
  the hook. Embedded Waitcheck text is preflight metadata, not a duplicate
  ConSan finding.
- Build attestation records the compiler, compiler version, and target
  architecture. The current validator directly checks tool identity,
  `instrumented: true`, required build flags/environment, artifact existence,
  and artifact SHA-256. Required flags are matched as complete argv tokens
  (including supported split-value forms), not as substrings of unrelated
  arguments. The host/runtime `gfx950` guards provide the current
  architecture boundary; stricter compiler/version/target comparisons remain
  future attestation hardening.

These checks establish integrity evidence, not complete candidate provenance.
Build-attestation validation does not compare every compiler/version/target
field with an expected build or cryptographically bind the declared artifact to
the actual dispatch. It does require the artifact path to be relative to, and
contained below, the directory holding the attestation. A user-controlled build
JSON and native HIP wrapper output can therefore still satisfy checks without
proving which candidate ran. AOT replay binds its generated launcher to a
validated capsule and digest, but the capsule can still have been supplied for
a different candidate/case. Current `required` policy is suitable for trusted
integration diagnostics, not an adversarial reward boundary.

The default build-attestation location is the fresh invocation directory below
the external per-task/tool artifact root described later. A wrapper executing
in a sidecar must write it through the writable `/artifacts` mount; the
repository/workspace input mount is read-only. GPU ASan, Triton FpSan, and
HIP-FpSan invocations inject `AKA_BUILD_ATTESTATION_PATH`, and the runtime client
translates that output path into the sidecar namespace. The adapter must place
the built artifact beside or below that JSON file and write `artifact_path` as a
relative path such as `build/candidate.hsaco`. The scoring-side parser resolves
the same relative path below its corresponding artifact directory, rejects
absolute/escaping paths, and checks the declared SHA-256. Do not embed either
the sidecar `/artifacts/...` prefix or a scoring-container absolute path.

### Positive controls and candidate attestation are both required

`positive_control: required` is the default. Each sidecar runs its synthetic
known-bug control once at worker startup and writes an audit summary and bounded
logs. Health returns that evidence. For every applicable task, the typed runtime
probe selects the relevant control (HIP or Triton for GPU ASan) and returns
`unavailable_runtime/POSITIVE_CONTROL_FAILED` unless it passed. The requirement
and host-resolved tool runtime identities are covered by the plan inputs. The
separately verified scoring-image ID/reference are recorded in plan source
evidence as well.
Control evidence is retained in runtime capability/reporting, but its startup
artifact content is not itself part of the plan fingerprint.

This proves that the isolated installation detected its synthetic bug; it does
not prove that the optimized candidate was instrumented or replayed. Candidate
build/dispatch attestation remains a separate requirement. A minimally
meaningful clean diagnostic result needs both:

1. a passing startup positive control for the applicable language lane; and
2. a task result with the declared candidate's build or dispatch attestation.

Setting `positive_control: optional`, `disabled`, or `false` records
`positive_control_required: false`. The startup probe still runs and remains
visible in health evidence, but a failure no longer blocks runtime capability.
Use that only for tool bring-up, not trusted benchmark results.

## Choose the policy

The policy governs whether performance measurement may proceed. It does not
rewrite `pass_correctness`.

| Policy | Finding, tool error, inconclusive result, missing adapter, unsupported applicable path, or missing runtime | Performance |
| --- | --- | --- |
| `advisory` | Recorded; `policy_satisfied: false` | Continues (`allowed: true`) |
| `required` | Recorded with a reason | Skipped (`allowed: false`) |
| `gated` | Recorded; only a `gate` tool's definite finding that the baseline does not share is listed in `decision.blocking` | Skipped only when `decision.blocking` is non-empty |

An explicitly `not_applicable` tool is ignored by the gate. Under `required`,
every other selected tool must have effective capability `ready`, execution
`completed`, and finding status `clean`. Start new integrations in `advisory`
mode. Move to `required` only after task adapters, positive controls, and
architecture-specific fixtures are independently reviewed.

## Read execution and findings separately

`execution` answers whether the tool invocation completed. `finding` answers
what the parser concluded about the selected kernel:

| `execution` | Meaning |
| --- | --- |
| `not_run` | No invocation was made. |
| `completed` | The parser obtained a complete tool outcome; a detected bug can still have this state. |
| `tool_error` | The runtime, wrapper, or parser failed without a valid finding. |
| `timeout` | The isolated process group exceeded its timeout. |

| `finding` | Meaning |
| --- | --- |
| `not_evaluated` | No supported evaluation ran. |
| `clean` | The intended instrumented/simulated kernel ran and no finding was observed. |
| `found` | One or more structured issues were reported. |
| `inconclusive` | Absence of a finding cannot be trusted, often because attestation is missing. |

A sanitizer can deliberately terminate with a nonzero process status while
still producing a valid finding. Conversely, an uninstrumented out-of-bounds
kernel can return zero and must remain inconclusive. Never use return code alone
as the sanitizer result.

The report keeps ordinary scoring fields and adds:

```yaml
pass_tool_gate: true
tool_policy_satisfied: false
tool_evaluation:
  schema_version: 2
  plan_fingerprint: "..."
  plan:
    schema_version: 2
    policy: advisory
    profile: {}
    tools:
      - tool: gpu_asan
        runtime_ref: "sha256:..."
        plugin_version: "1"
        timeout_s: 600
        options: {positive_control_required: true}
    fingerprint: "..."
    source_evidence:
      metadata:
        scoring_runtime:
          image_id: "sha256:..."
          reference: "lmsysorg/sglang:v0.5.20-rocm10-mi35x"
  policy: advisory
  overall_status: incomplete
  resolved_task_profile: {}
  source_evidence: {}  # legacy mirror of plan.source_evidence (abbreviated)
  decision:
    allowed: true
    policy_satisfied: false
    reasons: ["gpu_asan:capability:adapter_required"]
  tools:
    gpu_asan:
      capability:
        engine: {state: ready}
        adapter: {state: adapter_required}
        runtime: {state: ready}
        effective: {state: adapter_required}
      result: null
```

Large stdout/stderr streams are not embedded in `task_result.yaml`; they remain
bounded artifacts. The report serializes the complete immutable `plan`,
including each tool's runtime reference, plugin version, timeout, options,
profile, source evidence, and fingerprint. This makes a result reconstructable
for audit without relying on the digest alone.

## Artifact and evidence layout

For a task run, the relevant files are:

```text
<repository-root>/
├── .eval-tool-artifacts/
│   └── <worker-label>/                     # dedicated sidecar/scoring RW submount
│       ├── _eval_tool_runtime/
│       │   └── <sidecar-instance>/<tool>/positive-control/
│       │       ├── summary.json            # startup verdict and step metadata
│       │       └── <step>.{stdout,stderr}.log
│       └── <task-name>-<path-hash>/
│           ├── gpu_asan/<plan-fingerprint>/<invocation-id>/
│           │   ├── stdout.log
│           │   ├── stderr.log
│           │   ├── build_attestation.json # when the adapter supplies it
│           │   └── triton-gpu-asan-cache/ # Triton only
│           ├── triton_fpsan/<plan-fingerprint>/<invocation-id>/
│           │   ├── stdout.log
│           │   ├── stderr.log
│           │   ├── build_attestation.json
│           │   └── triton-fpsan-cache/
│           ├── rocjitsu/<plan-fingerprint>/<invocation-id>/
│           │   ├── stdout.log
│           │   ├── stderr.log
│           │   ├── rocjitsu-report/race.log
│           │   └── rocjitsu-replay/       # generated AOT launcher, when used
│           └── hip_fpsan/<plan-fingerprint>/<invocation-id>/
│               ├── stdout.log
│               ├── stderr.log
│               └── build_attestation.json
└── experiments/workspace_<gpu>_<agent>/run_<timestamp>/
    ├── .task-sessions/
    │   └── <task-workspace-name>/
    │       └── tool_submission/
    │           ├── manifest.json
    │           └── files/                 # original files from frozen baseline
    └── <task-workspace-name>/
        └── task_result.yaml               # nested tool_evaluation summary
```

At final evaluation initialization, the framework captures the original declared files
from the session's frozen baseline into `tool_submission/`; an existing capture
is loaded and verified before use. This is separate from the candidate being
analyzed.

Each tool attempt gets a newly created invocation directory, so a repeated plan
cannot consume an old attestation or race report. Each stdout and stderr file is
limited to 64 MiB by default and records truncation metadata. Tool processes run
in a new process group. The Linux worker also acts as a child subreaper and
tracks the invocation's complete descendant tree through `/proc`, including a
child that starts a new session or process group. Cleanup sends termination and
then kill signals; observing descendants after the command exits makes the
execution fail rather than clean. If survivors cannot be removed, the worker
exits so its container is not reused. Per-sidecar scratch and cache directories
outside `.eval-tool-artifacts` are deleted when the sidecar stops. The report
records absolute scoring-side paths below
`/workspace/.eval-tool-artifacts/<worker-label>`. The runner explicitly mounts
that path read/write even when `/workspace` itself is read-only. The per-worker
namespace prevents a writable sidecar alias to task workspaces but is not a
secret or an adversarial integrity boundary.
Raw parser excerpts are omitted from normal JSON/YAML summaries and remain in
the bounded log artifacts. If either stream is truncated, a result that would
otherwise be clean is changed to `inconclusive`; an already observed finding is
preserved.

## Resume and plan fingerprints

Every tool report has a SHA-256 `plan_fingerprint` covering:

- normalized tool configuration, policy, timeouts, options, and configured
  runtime references;
- the selected scoring-image reference and its immutable local image ID, after
  the runner resolves the pinned SGLang manifest reference to its local image ID
  and verifies that the two local IDs match;
- resolved task profile and explicit overrides;
- enabled plugin versions;
- captured-original and optimized-candidate fingerprints for declared paths,
  including both the lexical submission path and its current resolved symlink
  target;
- the SHA-256 and size of a configured replay-capsule JSON, whose validated
  manifest in turn binds the referenced HSACO and blobs.

This prevents a report from being considered current after a material input
change **when the caller checks it**. The reporting API exposes an exact
fingerprint check for this purpose.

Most coverage is declaration-based. A pathname stored in ordinary tool options
contributes only its string; adapter, HSACO, and input contents must be declared
in submission evidence or represented by an explicit digest. Replay `capsule`
is the exception: the manager captures its content digest during plan
construction. The current `has_current_plan` helper checks only the fingerprint
and presence of a tools mapping; it does not prove that every tool completed or
that its result is clean. The serialized `plan` makes the inputs auditable but
does not by itself change resume scheduling.

The top-level `--resume-run` and `--resume-latest` paths verify a task's saved
session, completion record, result digest, and candidate source identity before
treating it as complete. Legacy optimization workspaces without session state retain
the `task_result.yaml` existence check. Neither path currently rebuilds the tool
plan from this run's tool configuration and calls the fingerprint check. Until
that check is wired into run scheduling:

- use a new `--run-suffix` after changing tool configuration, plugin code,
  sidecar image, adapter, source declaration, or positive-control policy;
- do not change `AKA_EVAL_TOOL_IMAGE_*` while resuming a run;
- do not change the selected scoring-image reference while resuming, even to
  another tag for the same image ID, because the reference is plan evidence;
- do not assume a changed `runtime_ref` causes a completed task to rerun;
- if a tool-only rerun is required, archive the old report and start a fresh run
  rather than silently combining evidence from two plans.

## AOT replay capsules for Triton and FlyDSL

rocJITsu can execute supported generated `gfx950` HSACO, but it cannot safely
wrap the current Triton/FlyDSL Python JIT process. The implemented adapter
boundary is a versioned replay capsule containing the exact HSACO and SHA-256,
kernel symbol, launch geometry, declared lowered ABI, allocation snapshots,
pointer relocations, scratch requirements, target architecture, producer
versions, and case identity. Configure the matching adapter and a
workspace-contained capsule:

```yaml
evaluation_profile:
  language: triton                 # use flydsl for a FlyDSL artifact
  artifact_kind: python_jit
  adapter: triton_aot              # or flydsl_aot

evaluation_tools:
  tools:
    rocjitsu:
      options:
        capsule: eval_capsule/capsule.json
```

The plugin validates the capsule in the scoring process, rejects `launcher` or
`command` on AOT paths, and hashes the capsule JSON into the plan. The
image-owned helper rechecks its digest and manifest inside the sidecar, verifies
the adapter identity and `gfx950` target, generates a native HIP launcher,
compiles it with the sidecar toolchain, and reconstructs exactly one dispatch
inside rocJITsu. Post-execution parsing revalidates the capsule and requires the
expected dispatch, exact capsule/code-object marker, and replay success marker.

The current validator fails closed for at least:

- more than one kernel dispatch;
- a capsule with no golden expected-output blob;
- non-integral, boolean, negative, or greater-than-`uint32` launch dimensions;
- launch dimensions, block size, or dynamic shared memory that exceed the
  selected device's runtime limits;
- opaque/tensor descriptors;
- empty, misordered, or unsupported ABI arguments and unknown implicit refs;
- invalid relocations and out-of-bounds allocation views;
- missing input blobs, mismatched hashes, or an architecture mismatch.

Do not reduce a Python cache entry to just “HSACO + kernel name.” Without ABI,
launch, allocation, and framework-version evidence, a clean rocJITsu result may
belong to a different execution than the scored task. The replay adapter itself
is implemented and its safe/racy Triton and FlyDSL capsules have run end to end.
What is not implemented is automatic, evaluator-owned extraction from the
ordinary correctness dispatch and a trusted binding between that capture and
the scored candidate/case. Until that provenance exists, treat a clean AOT
result as advisory diagnostics rather than a production-qualified reward gate.

## Resource, security, and held-out risks

### Resource controls

- The worker is sequential: one sidecar executes one GPU command at a time.
  Parallel runs create a separate sidecar set per worker/GPU.
- Do not schedule another benchmark or sanitizer on the same physical GPU.
  GPU ASan changes allocation behavior and rocJITsu can be much slower than
  native execution; neither runtime is a performance measurement environment.
- Begin with one representative case and a bounded timeout. Expand coverage
  only after measuring simulator time, HBM/host memory, and artifact growth.
- A timeout or truncated log is not clean evidence.

### Isolation is a boundary, not proof of safe untrusted execution

Runtime sidecars use no network, a read-only root filesystem, dropped Linux
capabilities, `no-new-privileges`, the host UID/GID, a read-only repository
mount, image-owned framework/probe code, and separate writable scratch/artifact
mounts. The scoring container gets the per-worker socket parent read-only, not
Docker access or tool-image credentials. Each sidecar gets only its own nested
writable socket directory, so it cannot replace or connect through a sibling's
mounted UDS path. RPC paths are relative and containment-checked, and normal
commands are argv lists.

Artifact isolation is narrower but not yet per-task/tool. Every sidecar for one
worker gets the same writable repository-root
`.eval-tool-artifacts/<worker-label>` namespace. It no longer receives a
writable alias of the whole `experiments` tree or of task workspaces, but
candidate code in one sidecar can still modify another
task/tool report in that worker's diagnostic namespace. The runner explicitly
mounts this namespace writable in the scoring container even when the broad
repository mount is read-only.

However, a GPU kernel can still hang or reset the device, exploit a driver bug,
consume host/GPU memory, or affect another process sharing the GPU. Run
untrusted submissions on dedicated workers with external time, memory, process,
and machine-recovery controls. Do not mount secrets into a tool sidecar. An
explicit `bash -lc` command should be allowed only in a reviewed, trusted
adapter.

There is also no evaluator-versus-agent trust boundary inside the current
scoring container. Sidecars start before the agent, and their per-tool Unix
sockets remain mounted for the whole container run without client
authentication. An agent process can therefore observe or call the worker RPC
even though it cannot replace the socket path. The external tool-artifact path
is also writable during optimization, so an adversarial submission could
pre-create evidence unless the adapter independently verifies its provenance.
Filesystem placement and a SHA-256 inside an agent-writable JSON file are
integrity checks, not signatures.

The `tool_submission` copy, captured from the frozen baseline at final
evaluation initialization, is checked against its loaded manifest. This check
detects ordinary mutation, but the copy remains on the writable run mount and is
not signed. Resume verifies saved session/evidence consistency without creating
an external trust anchor against an adversarial process that can rewrite both
the manifests and copied files.

For adversarial or reward-bearing evaluation, use a separate evaluation phase:
stop the agent container, snapshot the candidate, start fresh sidecars with
evaluator-only sockets, mount the candidate read-only, give each task/tool only
its own evaluator-owned artifact directory, authenticate the RPC client, and
generate attestations and AOT capsules there. Per-tool socket directories and a
narrow per-worker artifact mount are already implemented, but the current
single-container runner does not automate this phase boundary, so its tool
results should be treated as diagnostic evidence rather than tamper-resistant
rewards. The default `gated` policy fits within that limit: it uses a finding
only to withhold a score, never to raise one.

### Held-out integrity

Sanitizers exercise only the cases launched by their adapter. A clean visible
case is not proof of safety for all shapes, strides, dtypes, schedules, or race
interleavings, and sanitizer runs do not automatically invoke the separate
held-out evaluator.

Task-local adapter code, commands, capsules, seeds, input blobs, expected
outputs, and positive-control structure may be visible to the optimizing agent.
The sidecar input mount currently contains the repository root, and the socket
is present during agent execution; merely moving a hidden file to another path
inside that mount does not make it private.
For a trusted held-out campaign:

1. Keep private cases outside the agent-editable workspace and configuration.
2. Generate replay capsules only after the candidate is frozen.
3. Mount private inputs read-only only for the evaluation phase.
4. Keep private seeds and golden outputs out of committed task files and public
   `.eval-tool-artifacts` reports.
5. Run ordinary held-out correctness and sanitizer coverage as separate signals;
   neither substitutes for the other.

## Known limitations checklist

Before treating evaluation tools as a required scoring gate, account for all of
the following:

- Only `gfx950` has pinned sidecar locks, passing integrated startup controls,
  and end-to-end fixtures; `gfx942` is unverified and rejected by the host
  runner.
- Schema-v3 tasks need no adapter. Every other task kind still needs a
  reviewed adapter command; tool installation alone usually produces
  `adapter_required`.
- GPU ASan's startup control passes only on bare-metal hosts; on virtualized
  hosts the tool is `unavailable_runtime`. Passing controls qualify tool
  installation, not candidate coverage.
- Runtime-internal asset paths are injected from verified sidecar health and
  cannot be supplied by task configuration.
- Build-attestation artifact paths must be relative to the attestation file;
  absolute paths and paths escaping that per-tool artifact directory are
  rejected.
- Build attestations and native-HIP rocJITsu dispatch text are weak,
  self-reported integrity evidence. Triton/FlyDSL replay validates and attests
  the capsule more strongly, but automatic trusted capture still does not bind
  it to the ordinary correctness dispatch.
- Sidecars have isolated writable socket directories, a read-only top-level
  artifact namespace in scoring, and a narrow writable mount for only the
  current worker. Sockets and that worker's agent-writable report paths remain
  visible in the same optimizing/scoring container phase, and its tool sidecars
  still share the worker artifact namespace.
- Tool startup resolves both the selected scoring-image reference and the
  pinned SGLang content-addressed manifest reference to local image IDs, then
  rejects the selected image unless those IDs match. The verified ID and
  selected reference are recorded in plan evidence; using an alias does not
  authorize a different image build.
- YAML `runtime_ref` does not select the image; it is an assertion compared with
  the host-injected, worker-reported local image ID.
- Top-level resume does not yet enforce `plan_fingerprint` freshness.
- Fingerprints cover declared file content plus configured capsule and
  Waitcheck/ConSan code-object digests; other option-referenced files need
  submission evidence or explicit digests.
  The report serializes the complete tool plan.
- Triton/FlyDSL AOT replay is implemented for validated, single-dispatch
  `gfx950` capsules and forbids arbitrary launchers. For schema-v3 Triton and
  Gluon candidates the image-owned entry point captures each launch of one
  call on the smallest case and builds its capsule; the capture runs in the
  same process as the candidate, guarded by the evaluator's integrity
  snapshot, so it is evaluator-recorded but not independent of the candidate.
- FlyDSL GPU ASan and Triton FpSan instrumentation are unavailable.
- Precompiled AITER, rocBLAS, RCCL, and other library kernels are not covered
  unless the exact source is rebuilt through a supported and attested path.
- “Clean” means no finding in the executed, attested cases; it is not a proof of
  memory safety, race freedom, numerical equivalence for all inputs, or
  generalization.

Use `advisory` while any applicable item above remains unresolved. See the
[configuration and API reference](../reference/api-reference.md#evaluation-tools)
for the canonical field schema.
