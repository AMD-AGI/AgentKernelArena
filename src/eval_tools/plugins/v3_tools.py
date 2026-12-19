"""Schema-v3 paths of the original sanitizer plugins.

The original plugins take a task-declared adapter (an argv, a code object, a
replay capsule). A v3 task declares none, so on that path:

* Triton FpSan and GPU ASan keep their own environment and attestation rules
  and receive the workspace runner's ``sanitize`` lane as their command.
* Waitcheck and the rocJITsu race detector run the image-owned
  ``aka_v3_entrypoint`` that captures the role's dispatched kernels on the GPU
  and analyses each one; the verdict aggregates one parse per kernel/capsule.
  (Volta, a v3-only tool, uses the same entry point: ``plugins/volta.py``.)
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

from ..adapters.aka_v3_capsules import (
    HIP_RUNTIME_RECORDER,
    captured_allocations,
    hip_launch_abi,
    launch_code_object_sha256,
    load_manifest,
    triton_launch_abi,
)
from ..adapters.native_launcher import _scalar_bytes
from ..adapters.replay_capsule import CapsuleValidationError, ReplayCapsule, ScratchSpec
from ..adapters.triton_aot import triton_scratch
from ..contracts import (
    CapabilityCheck,
    CapabilityState,
    KernelLanguage,
    ToolCapability,
    ToolContext,
    ToolInvocation,
)
from . import aka_v3
from .base import (
    FINDING,
    INCONCLUSIVE,
    PASS,
    TOOL_ERROR,
    ParseResult,
    blocked_check,
    parsed_to_run_result,
    ready_check,
    sidecar_path,
)
from .parsers import in_code_object, parse_rocjitsu, parse_waitcheck, rocjitsu_dispatch_kernels

V3_ENTRYPOINT = "/opt/aka-eval-tools/src/eval_tools/adapters/aka_v3_entrypoint.py"
SUPPORTED_ARCH = "gfx950"


def _engine(context: ToolContext, tool: str, ready_languages: set[str], reasons: dict[str, str]) -> CapabilityCheck:
    multi_gpu = aka_v3.multi_gpu_check(context, tool)
    if multi_gpu is not None:
        return multi_gpu
    language = aka_v3.role_language(context)
    if language in ready_languages:
        if context.gpu_arch and context.gpu_arch != SUPPORTED_ARCH:
            return blocked_check(CapabilityState.UNSUPPORTED, f"{tool}_gfx950_not_selected",
                                 f"{tool} is qualified only for {SUPPORTED_ARCH}.",
                                 observed_gpu_arch=context.gpu_arch)
        return ready_check(adapter=aka_v3.ADAPTER, language=language)
    if language in reasons:
        return blocked_check(CapabilityState.UNSUPPORTED, f"{tool}_{language}_unsupported", reasons[language])
    if language not in aka_v3.V3_LANGUAGES:
        # A target language no v3 tool is qualified on is unverified, not
        # skipped as not applicable.
        return blocked_check(CapabilityState.UNSUPPORTED, f"{tool}_language_unsupported",
                             f"{tool} supports {', '.join(sorted(aka_v3.V3_LANGUAGES))}, not {language!r}.")
    return blocked_check(CapabilityState.NOT_APPLICABLE, f"{tool}_language_not_applicable",
                         f"{tool} does not apply to {language} kernels.")


def capability(plugin, context: ToolContext, runtime: CapabilityCheck, engine: CapabilityCheck) -> ToolCapability:
    adapter = ready_check(adapter=aka_v3.ADAPTER)
    return ToolCapability(plugin.name, engine, adapter, runtime)


def _with_command(context: ToolContext, key: str, lane: str) -> ToolContext:
    invocation = aka_v3.lane_invocation("_", context, lane)
    return replace(context, options={**dict(context.options), key: list(invocation.command)})


def _triton_profile(context: ToolContext) -> ToolContext:
    """Gluon compiles through Triton; its ASan and FpSan rules are Triton's."""
    language = aka_v3.role_language(context)
    target = KernelLanguage.TRITON if language in ("triton", "gluon") else aka_v3.language_enum(language)
    return replace(context, profile=replace(context.profile, language=target))


# ---------------------------------------------------------------- triton_fpsan


def fpsan_engine(context: ToolContext) -> CapabilityCheck:
    multi_gpu = aka_v3.multi_gpu_check(context, "triton_fpsan")
    if multi_gpu is not None:
        return multi_gpu
    languages = {aka_v3.target_language(context), aka_v3.baseline_language(context)}
    if not languages <= {"triton", "gluon"}:
        return blocked_check(CapabilityState.NOT_APPLICABLE, "triton_fpsan_needs_triton_pair",
                             "FpSan compares the candidate with a Triton or Gluon baseline; "
                             f"this task pairs {sorted(languages)}.")
    return ready_check(adapter=aka_v3.ADAPTER, instrumentation_mode="fpsan")


def fpsan_invocation(plugin, context: ToolContext) -> ToolInvocation:
    if aka_v3.role(context) != "candidate":
        raise ValueError("FpSan is a candidate-versus-baseline comparison")
    invocation = plugin._legacy_build_invocation(_with_command(_triton_profile(context), "comparison_command", "fpsan"))
    return replace(invocation, cwd=context.workspace,
                   env={**dict(invocation.env), "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"})


# -------------------------------------------------------------------- gpu_asan


def asan_engine(context: ToolContext) -> CapabilityCheck:
    return _engine(context, "gpu_asan", {"hip", "triton", "gluon"},
                   {"flydsl": "No FlyDSL release inserts AMD GPU ASan instrumentation.",
                    "asm": "Hand-written assembly carries no AddressSanitizer instrumentation."})


def asan_invocation(plugin, context: ToolContext) -> ToolInvocation:
    language = aka_v3.role_language(context)
    if language not in ("hip", "triton", "gluon"):
        raise ValueError(f"GPU ASan does not instrument {language}")
    invocation = plugin._legacy_build_invocation(_with_command(_triton_profile(context), "command", "gpu_asan"))
    env = {**dict(invocation.env), **aka_v3.NO_CACHING, "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"}
    if language == "hip":
        arch = (context.gpu_arch or SUPPORTED_ARCH).split(":", 1)[0]
        env.update({"AKA_HIP_SANITIZER_CFLAGS": "-fsanitize=address -shared-libsan",
                    "AKA_HIP_OFFLOAD_ARCH": f"{arch}:xnack+"})
    return replace(invocation, cwd=context.workspace, env=env)


def asan_parse(plugin, context: ToolContext, execution):
    return plugin._legacy_parse(_triton_profile(context), execution)


# ------------------------------------------------------ waitcheck and rocjitsu


def waitcheck_engine(context: ToolContext) -> CapabilityCheck:
    return _engine(context, "rocjitsu_waitcheck", {"triton", "gluon", "hip", "flydsl", "asm"}, {})


def rocjitsu_engine(context: ToolContext) -> CapabilityCheck:
    return _engine(context, "rocjitsu", {"triton", "gluon", "hip", "flydsl", "asm"}, {})


def _output_dir(context: ToolContext, tool: str) -> Path:
    return Path(context.artifact_dir) / f"v3-{tool}"


def capsule_mismatch(output: Path, entry: dict, capsule: ReplayCapsule) -> str:
    """Why ``capsule`` is not the capsule of the entry's own captured launch, or an empty string when it is.

    Launches of one code object differ in kernel, geometry, arguments and
    memory, so the capsule must be the one built beside that launch's record
    (its files resolve inside that directory) and must say what the record
    says: its code object, kernel and grid, the memory each argument points
    at, and for a HIP launch also its block, dynamic LDS and every argument.
    """
    launch_dir = (output / "capture" / str(entry.get("directory", ""))).resolve()
    if (output / str(entry.get("capsule", ""))).resolve() != launch_dir / "capsule.json":
        return "the capsule is not the one built beside its launch's record"
    try:
        return _record_mismatch(launch_dir, json.loads((launch_dir / "launch.json").read_text(encoding="utf-8")),
                                capsule)
    except (KeyError, IndexError, CapsuleValidationError) as error:
        return f"the launch record does not describe a capsule: {error}"


def _record_mismatch(launch_dir: Path, record: dict, capsule: ReplayCapsule) -> str:
    if record.get("kernel_name") != capsule.code_object.kernel_name or \
            [int(value) for value in record.get("grid") or ()] != list(capsule.launch.grid):
        return "the capsule is not its launch's kernel and grid"
    if launch_code_object_sha256(record) != capsule.code_object.sha256:
        return "the capsule's code object is not its launch's"
    if record.get("recorder") == HIP_RUNTIME_RECORDER:
        # Every file the record names is the validated capsule's (inside its
        # directory, a regular file of the recorded digest) before it is read.
        if record["code_object"] != capsule.code_object.path:
            return "the capsule's code object is not its launch's"
        data = capsule.resolve(capsule.code_object.path).read_bytes()
        if (list(capsule.launch.block), capsule.launch.dynamic_smem_bytes) != (
                [int(value) for value in record["block"]], int(record.get("dynamic_shared_bytes", 0))):
            return "the capsule's block or dynamic LDS is not its launch's"
        if tuple(capsule.abi) != hip_launch_abi(record, data):
            return "the capsule's arguments are not its launch's"
    else:
        metadata = record.get("metadata") or {}
        block = [int(metadata.get("num_warps", 0)) * int(metadata.get("warp_size", 64)), 1, 1]
        if (list(capsule.launch.block), capsule.launch.dynamic_smem_bytes) != (block, int(metadata.get("shared", 0))):
            return "the capsule's block or dynamic LDS is not its launch's"
        # A Triton capsule names each argument after its index in the call.
        arguments = {int(argument["index"]): argument for argument in record["arguments"]}
        bound = [argument for argument in capsule.abi if argument.kind in ("pointer", "scalar")]
        if sum(argument["kind"] == "tensor" for argument in arguments.values()) != \
                sum(argument.kind == "pointer" for argument in bound):
            return "the capsule's pointer arguments are not its launch's"
        for argument in bound:
            source = arguments.get(int(argument.name.removeprefix("arg")), {})
            if argument.kind == "pointer":
                same = source.get("kind") == "tensor" and \
                    (str(source["allocation"]), int(source["byte_offset"])) == (argument.ref, argument.byte_offset)
            else:
                # Compared as the bytes the kernel receives: a NaN equals
                # itself there, and -0.0 is not +0.0.
                value = source.get("value")
                try:
                    value = int(value) if isinstance(value, bool) else value
                    if argument.c_type == "bf16":  # recorded as a Python number, lowered as the capsule's was
                        from ..adapters.triton_aot import bf16_payload

                        value = bf16_payload(value, argument.index)
                    same = source.get("kind") == "value" and \
                        _scalar_bytes(replace(argument, value=value)) == _scalar_bytes(argument)
                except (TypeError, ValueError, OverflowError, struct.error, CapsuleValidationError):
                    same = False
            if not same:
                return f"the capsule's argument {argument.name} is not its launch's"

        # Each slot of the lowered ABI (Volta and the launcher read them in
        # order) holds the argument the record's signature puts there.
        def slots(abi):
            return [(item.index, item.name, item.kind, item.c_type, item.size, item.ref, item.byte_offset)
                    for item in abi]

        if slots(capsule.abi) != slots(triton_launch_abi(record)):
            return "the capsule's arguments are not in its launch's order"
    # The launcher allocates scratch and rewrites snapshot bytes from these
    # fields before the dispatch: the recorder emits no relocation, and the
    # scratch follows from the record.
    if capsule.relocations:
        return "the capsule relocates memory its launch's record does not"
    if record.get("recorder") == HIP_RUNTIME_RECORDER:
        scratch = ScratchSpec()
    else:
        grid = [int(value) for value in record["grid"]]
        scratch = triton_scratch(record.get("metadata") or {}, grid + [1] * (3 - len(grid)))
    if capsule.scratch != scratch:
        return "the capsule's scratch is not its launch's"
    referenced = {argument.ref for argument in capsule.abi if argument.kind == "pointer" and argument.ref}
    named = [(str(item["id"]), int(item["byte_size"]), item["before_blob"], item["expected_blob"])
             for item in record["allocations"] if item["id"] in referenced]
    if named != [(item.id, item.byte_size, item.before_blob, item.expected_blob) for item in capsule.allocations] \
            or tuple(capsule.allocations) != captured_allocations(launch_dir, record, referenced):
        return "the capsule's memory is not its launch's"
    return ""


def unaccounted(manifest: dict, index: dict) -> list[str]:
    """The captured launches the tool's index does not account for: a launch it dropped was not checked."""
    listed = {entry.get("directory") for entry in index.get("entries", []) if isinstance(entry, dict)}
    return [f"{launch.get('directory')}: the captured launch is not in the tool's index"
            for launch in manifest.get("launches", []) if launch.get("directory") not in listed]


def artifact_file(output: Path, name: object) -> Path:
    """A file an index entry names: a regular file inside the tool's output directory, reached without links."""
    relative = Path(str(name or ""))
    if not str(name or "") or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name!r} is not inside the tool's output")
    path = output / relative
    for part in (path, *path.parents):
        if part == output:
            break
        if part.is_symlink():
            raise ValueError(f"{name} is reached through a symbolic link")
    if not path.is_file():
        raise ValueError(f"{name} is not a regular file")
    return path


def verified_text(output: Path, name: object, digest: object) -> str:
    """The text of a file an index entry names with its SHA-256 (see :func:`artifact_file`)."""
    data = artifact_file(output, name).read_bytes()
    if not digest or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} is not the file its index entry names")
    return data.decode("utf-8", errors="replace")


def capsule_digest_mismatch(output: Path, entry: dict) -> str:
    """Why the capsule file is not the one the index entry (and so its replay marker) names, or ``""``."""
    digest = hashlib.sha256((output / str(entry.get("capsule", ""))).read_bytes()).hexdigest()
    return "" if digest == entry.get("capsule_sha256") else "the capsule is not the one its index entry names"


def entrypoint_invocation(plugin, context: ToolContext, tool: str, extra: list[str]) -> ToolInvocation:
    output = _output_dir(context, tool)
    output.mkdir(parents=True, exist_ok=True)
    timeout_s = int(context.options.get("timeout_s", 1800))
    command = (aka_v3.SIDECAR_PYTHON, "-I", V3_ENTRYPOINT, tool, "--workspace", context.workspace,
               "--role", aka_v3.role(context), "--output-dir", str(output), "--target", SUPPORTED_ARCH,
               "--task-id", str(context.task_config.get("task_id") or context.task_config.get("name") or ""),
               # Bound each step inside the tool's own deadline: launches left
               # when it nears are recorded as unanalysed instead of the whole
               # run timing out.
               "--capture-timeout", "600", "--kernel-timeout", "600", "--tool-timeout", str(timeout_s), *extra)
    return ToolInvocation(tool=plugin.name, command=command, cwd=context.workspace,
                          env={**dict(context.env), "AKA_EVAL_TOOL": plugin.name},
                          timeout_s=timeout_s,
                          artifact_dir=context.artifact_dir,
                          metadata={"adapter": aka_v3.ADAPTER, "role": aka_v3.role(context)})


def waitcheck_invocation(plugin, context: ToolContext) -> ToolInvocation:
    binary = sidecar_path(context, "waitcheck_binary", required=True)
    wrapper = sidecar_path(context, "waitcheck_capi_wrapper", required=True)
    return entrypoint_invocation(plugin, context, "waitcheck",
                                 ["--waitcheck", str(binary), "--capi-wrapper", str(wrapper)])


def rocjitsu_invocation(plugin, context: ToolContext) -> ToolInvocation:
    binary = sidecar_path(context, "rocjitsu_binary", required=True)
    config = sidecar_path(context, "config_path", required=True)
    return entrypoint_invocation(plugin, context, "rocjitsu",
                                 ["--rocjitsu", str(binary), "--config", str(config)])


def _load_index(context: ToolContext, tool: str) -> tuple[dict | None, dict | None, ParseResult | None]:
    output = _output_dir(context, tool)
    try:
        index = json.loads((output / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, None, ParseResult(TOOL_ERROR, reason_code=f"{tool}_v3_index_missing", details=str(error))
    if index.get("error"):
        return index, None, ParseResult(INCONCLUSIVE, reason_code=f"{tool}_v3_capture_failed",
                                        details=str(index["error"])[:4000])
    try:
        manifest = load_manifest(output / "capture")
    except (OSError, ValueError, CapsuleValidationError) as error:
        return index, None, ParseResult(TOOL_ERROR, reason_code=f"{tool}_v3_capture_invalid", details=str(error))
    return index, manifest, None


def aggregate(tool: str, parsed: list[ParseResult], unverified: list[str]) -> ParseResult:
    findings = tuple(item for result in parsed if result.status == FINDING for item in result.findings)
    if findings:
        return ParseResult(FINDING, findings, f"{tool}_v3_finding", attested=True)
    problems = [result.reason_code or result.status for result in parsed if result.status != PASS] + unverified
    if not parsed:
        return ParseResult(INCONCLUSIVE, reason_code=f"{tool}_v3_nothing_analyzed",
                           details="; ".join(unverified)[:4000] or "no dispatched kernel was captured")
    if problems:
        return ParseResult(INCONCLUSIVE, reason_code=f"{tool}_v3_partial",
                           details="; ".join(str(item) for item in problems)[:4000], attested=True)
    return ParseResult(PASS, reason_code=f"{tool}_v3_clean", attested=True)


def ran_out_of_time(entry: dict) -> bool:
    """Whether an index entry's run stopped at a time limit, or was not run for lack of time.

    A rocJITsu replay or Waitcheck run killed at its deadline has no return
    code; a Volta run, an earlier attempt or a confirming run names the limit
    in its failure.
    """
    if "returncode" in entry and entry["returncode"] is None and "failure" not in entry and "error" not in entry:
        return True
    texts = [str(entry.get("error") or "")]
    for run in [entry, *[item for item in entry.get("attempts") or [] if isinstance(item, dict)]]:
        texts.append(str(run.get("failure") or ""))
        if isinstance(run.get("confirm"), dict):
            texts.append(str(run["confirm"].get("failure") or ""))
    return any(text.startswith("timeout") or "timed out" in text.lower() or "budget ran out" in text
               or "deadline was reached" in text for text in texts)


def index_problem(execution, index: dict | None):
    """``execution``, marked as timed out when the capture that every analysis needs timed out."""
    if index and "timed out" in str(index.get("error") or "").lower():
        return replace(execution, timed_out=True)
    return execution


def with_timeout(execution, parsed: list[ParseResult], entries: list, metadata: dict):
    """``execution``, marked as timed out when a time limit left every launch without a verdict.

    A timeout blocks a baseline promotion, which a completed but inconclusive
    analysis does not; neither blocks scoring.
    """
    timed = sum(1 for entry in entries if isinstance(entry, dict) and "duplicate_of" not in entry
                and ran_out_of_time(entry))
    if timed and not any(result.status in (PASS, FINDING) for result in parsed):
        metadata["timed_out_launches"] = timed
        return replace(execution, timed_out=True)
    return execution


def captured_code_objects(manifest: dict | None) -> list[str]:
    """The SHA-256 of every code object in a run's capture inventory, with or without a finding in it.

    That is every module the run loaded and every code object it launched,
    also one the tool then skipped or failed on, and a module that was
    loaded and never launched (which rocJITsu and Volta do not replay). The
    baseline comparison reads the baseline run's list: a candidate finding
    in one of these code objects is in code the baseline had too, where
    nothing moved, so it is the baseline's only at its site in that code
    object. A candidate that launches a module the baseline only loaded has
    no baseline finding there to match.
    """
    entries = [item for key in ("code_objects", "launches") for item in (manifest or {}).get(key) or []
               if isinstance(item, dict)]
    return sorted({str(item.get("sha256") or "") or launch_code_object_sha256(item) for item in entries} - {""})


def _metadata(index: dict | None, parsed: list[ParseResult], manifest: dict | None = None) -> dict:
    return {"adapter": aka_v3.ADAPTER, "analyzed": len(parsed),
            "skipped": list((index or {}).get("skipped") or [])[:8],
            "language": (index or {}).get("language"),
            **({} if manifest is None else {"code_objects": captured_code_objects(manifest)})}


def waitcheck_parse(plugin, context: ToolContext, execution):
    if execution.timed_out:
        return parsed_to_run_result(plugin.name, ParseResult(TOOL_ERROR, reason_code="waitcheck_v3_timeout"),
                                    execution)
    index, manifest, problem = _load_index(context, "waitcheck")
    if problem is not None:
        return parsed_to_run_result(plugin.name, problem, index_problem(execution, index),
                                    metadata=_metadata(index, []))
    output = _output_dir(context, "waitcheck")
    captured = {item["code_object"]: item["sha256"] for item in manifest.get("code_objects", [])}
    parsed, unverified = [], list(index.get("skipped") or [])
    for entry in index.get("entries", []):
        if "error" in entry:
            unverified.append(f"{entry.get('code_object')}: {entry['error']}")
            continue
        if captured.get(entry["code_object"]) != entry["code_object_sha256"]:
            unverified.append(f"{entry['code_object']}: not the captured code object")
            continue
        log = (output / entry["log"]).read_text(encoding="utf-8", errors="replace")
        parsed.append(parse_waitcheck(log, "", entry["returncode"], expected_sha256=entry["code_object_sha256"],
                                      expected_target=SUPPORTED_ARCH, expected_kernel=entry["kernel_name"],
                                      expected_entry=int(entry["kernel_entry"]),
                                      expected_discovered=int(entry.get("kernels_in_code_object", 1))))
    metadata = _metadata(index, parsed, manifest)
    execution = with_timeout(execution, parsed, index.get("entries", []), metadata)
    return parsed_to_run_result(plugin.name, aggregate("waitcheck", parsed, unverified), execution, metadata=metadata)


def rocjitsu_parse(plugin, context: ToolContext, execution):
    if execution.timed_out:
        return parsed_to_run_result(plugin.name, ParseResult(TOOL_ERROR, reason_code="rocjitsu_v3_timeout"),
                                    execution)
    index, manifest, problem = _load_index(context, "rocjitsu")
    if problem is not None:
        return parsed_to_run_result(plugin.name, problem, index_problem(execution, index),
                                    metadata=_metadata(index, []))
    output = _output_dir(context, "rocjitsu")
    captured = {item["directory"]: launch_code_object_sha256(item) for item in manifest.get("launches", [])}
    parsed, unverified = [], list(index.get("skipped") or []) + unaccounted(manifest, index)
    replays = {"exact": 0, "differs": 0, "incomplete": 0}
    unattested: list[str] = []
    helpers: list[str] = []   # reports of kernels other than the capsule's, kept as a signal only
    for entry in index.get("entries", []):
        if "error" in entry:
            unverified.append(f"{entry.get('directory')}: {entry['error']}")
            continue
        try:
            capsule = ReplayCapsule.load(output / entry["capsule"], verify_files=True)
        except (OSError, ValueError, CapsuleValidationError) as error:
            unverified.append(f"{entry['directory']}: capsule revalidation failed: {error}")
            continue
        if captured.get(entry["directory"]) != capsule.code_object.sha256:
            unverified.append(f"{entry['directory']}: capsule code object is not the captured one")
            continue
        try:
            # The replay marker names the capsule by the index's digest.
            mismatch = capsule_digest_mismatch(output, entry) or capsule_mismatch(output, entry, capsule)
        except (OSError, ValueError, TypeError) as error:
            mismatch = f"the launch record cannot be read: {error}"
        if mismatch:
            unverified.append(f"{entry['directory']}: {mismatch}")
            continue
        log = (output / entry["log"]).read_text(encoding="utf-8", errors="replace")
        report = (output / entry["race_log"]).read_text(encoding="utf-8", errors="replace") \
            if entry.get("race_log") else ""
        combined = "\n".join((log, report))
        kernel = capsule.code_object.kernel_name
        adapter = capsule.producer.adapter
        dispatched = (entry.get("adapter", adapter) == adapter and kernel in rocjitsu_dispatch_kernels(combined, symbols=True)
                      and f"AKA_REPLAY_CAPSULE sha256={entry['capsule_sha256']} "
                          f"code_sha256={capsule.code_object.sha256} adapter={adapter} arch={SUPPORTED_ARCH} "
                          f"kernel={kernel}" in combined)
        # The launcher prints a result only after the whole launch ran and every
        # output was compared with the bytes the GPU wrote. Only a replay that
        # reproduced those bytes is the launch the GPU ran: one whose outputs
        # differ took another path somewhere (emulated matrix or conversion
        # instructions that round unlike the hardware, or state the capture
        # missed), and its race reports may come from that path. They are kept
        # as a signal in the metadata, never as findings.
        exact = entry["returncode"] == 0 and "AKA_REPLAY_RESULT pass" in combined
        differs = entry["returncode"] == 4 and "AKA_REPLAY_RESULT differs" in combined
        replays["exact" if exact else "differs" if differs else "incomplete"] += 1
        attested = dispatched and exact
        # Only reports of the capsule's kernel count: the replay launcher's
        # own HIP calls can dispatch ROCm helpers (a fill), which rocJITsu
        # instruments too.
        result = in_code_object(parse_rocjitsu(log, "", entry["returncode"], attested=attested, report_text=report,
                                               only_kernel=kernel), capsule.code_object.sha256)
        everything = parse_rocjitsu(log, "", entry["returncode"], attested=attested, report_text=report)
        helpers.extend(f"{entry['directory']} {item.kernel}: {item.kind} {item.location}"
                       for item in everything.findings if item.kernel != kernel)
        if result.status == FINDING and not attested:
            unattested.extend(f"{entry['directory']} {kernel}: {item.kind} {item.location}" for item in result.findings)
            reason = ("rocjitsu_v3_race_on_differing_replay" if dispatched and differs
                      else "rocjitsu_v3_race_on_unattested_replay")
            result = ParseResult(INCONCLUSIVE, reason_code=reason,
                                 details="; ".join(f"{item.kind} {item.location}" for item in result.findings)[:4000])
        elif dispatched and differs:
            result = ParseResult(INCONCLUSIVE, reason_code="rocjitsu_v3_replay_output_differs",
                                 details=f"{entry['directory']} {kernel}: the replay's outputs differ from the GPU's")
        parsed.append(result)
    metadata = {**_metadata(index, parsed, manifest), "replay_outputs": replays, "unattested_races": unattested[:16],
                "other_kernel_races": helpers[:16]}
    execution = with_timeout(execution, parsed, index.get("entries", []), metadata)
    return parsed_to_run_result(plugin.name, aggregate("rocjitsu", parsed, unverified), execution, metadata=metadata)
