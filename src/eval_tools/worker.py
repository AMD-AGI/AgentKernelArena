"""Unix-socket worker used by an isolated evaluation-tool sidecar."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import shutil
import socket
import socketserver
import stat
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .execution import (
    DEFAULT_KILL_GRACE_SECONDS,
    DEFAULT_LOG_LIMIT_BYTES,
    DEFAULT_TERM_GRACE_SECONDS,
    LinuxProcessContainment,
    enable_child_subreaper,
    execute_command,
)
from .config import MAX_TOOL_TIMEOUT_SECONDS
from .plugins import aka_v3
from .plugins.base import FINDING, PASS
from .plugins.parsers import parse_consan, parse_waitcheck


MAX_REQUEST_BYTES = 1024 * 1024
MAX_ARGV_ENTRIES = 4096
MAX_ENV_ENTRIES = 4096
MAX_LOG_LIMIT_BYTES = 1024 * 1024 * 1024
TRITON_FPSAN_VERSION = "3.8.0+git4cff872c.rocm10.0.0"
TRITON_ASAN_VERSIONS = {
    "3.6.0+git42270451",
    TRITON_FPSAN_VERSION,
}
POSITIVE_CONTROL_TIMEOUT_SECONDS = 120
# A control of several steps shares one budget: the runner waits five minutes
# for a sidecar's socket, which appears only after the control finished.
POSITIVE_CONTROL_BUDGET_SECONDS = 240
POSITIVE_CONTROL_LOG_LIMIT_BYTES = 2 * 1024 * 1024
IMAGE_FRAMEWORK_ROOT = Path("/opt/aka-eval-tools")
FRAMEWORK_ROOT_ENV = "AKA_EVAL_TOOL_FRAMEWORK_ROOT"


class RequestValidationError(ValueError):
    pass


class PathValidationError(RequestValidationError):
    pass


def _reject_nonfinite_json(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise RequestValidationError("request contains a non-finite JSON number")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_nonfinite_json(key)
            _reject_nonfinite_json(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_nonfinite_json(item)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fnv1a64_file(path: Path) -> str:
    value = 14695981039346656037
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            for byte in chunk:
                value ^= byte
                value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"fnv1a64:{value:016x}"


def _framework_provenance(input_root: Path) -> tuple[Path, str, Path]:
    """Resolve the trusted framework tree used by the worker and its probes.

    Production images set ``AKA_EVAL_TOOL_FRAMEWORK_ROOT`` to the immutable
    image-owned tree.  The module-location fallback exists only so the worker
    can still be exercised directly from a developer checkout.
    """

    worker_module = Path(__file__).resolve(strict=True)
    configured = os.environ.get(FRAMEWORK_ROOT_ENV)
    if configured:
        candidate = Path(configured)
        if not candidate.is_absolute():
            raise RuntimeError(f"{FRAMEWORK_ROOT_ENV} must be an absolute path")
        framework_root = candidate.resolve(strict=True)
        expected_root = IMAGE_FRAMEWORK_ROOT.resolve(strict=False)
        if framework_root != expected_root:
            raise RuntimeError(
                f"{FRAMEWORK_ROOT_ENV} must resolve to image-owned {expected_root}"
            )
        source = "configured_image"
    elif IMAGE_FRAMEWORK_ROOT.is_dir():
        framework_root = IMAGE_FRAMEWORK_ROOT.resolve(strict=True)
        source = "image_default"
    else:
        framework_root = worker_module.parents[2]
        source = "local_module_fallback"

    package_root = (framework_root / "src" / "eval_tools").resolve(strict=True)
    try:
        worker_module.relative_to(package_root)
    except ValueError as error:
        raise RuntimeError(
            f"worker module {worker_module} is outside trusted framework {package_root}"
        ) from error

    if source != "local_module_fallback":
        resolved_input = input_root.resolve(strict=True)
        try:
            framework_root.relative_to(resolved_input)
        except ValueError:
            pass
        else:
            raise RuntimeError(
                f"trusted framework root must not come from task input {resolved_input}"
            )
    return framework_root, source, worker_module


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _existing_path(*candidates: str | Path) -> str | None:
    for candidate in candidates:
        if not str(candidate):
            continue
        path = Path(candidate)
        if path.is_file():
            return str(path)
    return None


def _gpu_evidence() -> dict[str, Any]:
    executable = shutil.which("rocminfo") or (
        "/opt/rocm/bin/rocminfo" if Path("/opt/rocm/bin/rocminfo").is_file() else None
    )
    if executable is None:
        return {
            "gpu_arch": None,
            "xnack_supported": False,
            "rocminfo": None,
        }
    environment = os.environ.copy()
    environment["HSA_XNACK"] = "1"
    try:
        completed = subprocess.run(
            [executable],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=10,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {
            "gpu_arch": None,
            "xnack_supported": False,
            "rocminfo": executable,
        }
    match = re.search(r"\bgfx[0-9a-z]+\b", completed.stdout, flags=re.IGNORECASE)
    arch = match.group(0).lower() if match else None
    output = completed.stdout.lower()
    # gfx942/gfx950 are XNACK-capable. Running rocminfo itself with HSA_XNACK=1
    # additionally verifies that this container can reach the selected agent.
    xnack = completed.returncode == 0 and (
        "xnack+" in output or arch in {"gfx942", "gfx950"}
    )
    return {
        "gpu_arch": arch,
        "xnack_supported": xnack,
        "rocminfo": executable,
        "rocminfo_returncode": completed.returncode,
    }


def _run_probe_step(
    name: str,
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    artifact_dir: Path,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run one control step, within ``deadline`` (a ``time.monotonic()`` value) when one is given."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = artifact_dir / f"{name}.stdout.log"
    stderr_path = artifact_dir / f"{name}.stderr.log"
    timeout = POSITIVE_CONTROL_TIMEOUT_SECONDS
    if deadline is not None:
        timeout = min(timeout, int(deadline - time.monotonic()))
        if timeout < 5:
            stdout_path.write_text("", encoding="utf-8")
            stderr_path.write_text("not run: the positive control's budget ran out", encoding="utf-8")
            return {"command": argv, "returncode": None, "timed_out": True, "duration_ms": 0,
                    "stdout_path": str(stdout_path), "stderr_path": str(stderr_path), "stdout_excerpt": "",
                    "stderr_excerpt": "not run: the positive control's budget ran out", "_stdout": "",
                    "_stderr": "not run: the positive control's budget ran out"}
    try:
        execution = execute_command(
            argv,
            cwd=str(cwd),
            env=environment,
            timeout_seconds=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            stdout_limit_bytes=POSITIVE_CONTROL_LOG_LIMIT_BYTES,
            stderr_limit_bytes=POSITIVE_CONTROL_LOG_LIMIT_BYTES,
            term_grace_seconds=5,
            kill_grace_seconds=2,
        )
        returncode = (
            execution.exit_code
            if execution.exit_code is not None
            else (-execution.signal if execution.signal is not None else None)
        )
        timed_out = execution.timed_out
        duration_ms = execution.duration_ms
    except (OSError, RuntimeError, ValueError) as error:
        returncode = None
        timed_out = False
        duration_ms = 0
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    return {
        "command": argv,
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "stdout_excerpt": stdout[-4000:],
        "stderr_excerpt": stderr[-4000:],
        "_stdout": stdout,
        "_stderr": stderr,
    }


def _public_step(step: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): value for key, value in step.items() if not str(key).startswith("_")}


def _fpsan_record(output: str) -> dict[str, Any] | None:
    prefix = "AKA_FPSAN_RESULT "
    for line in output.splitlines():
        if line.startswith(prefix):
            try:
                value = json.loads(line[len(prefix) :])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None
    return None


def _waitcheck_inventory_entry(
    step: Mapping[str, Any], expected_kernel: str
) -> int | None:
    if step.get("returncode") != 0:
        return None
    records: list[dict[str, Any]] = []
    for line in str(step.get("_stdout", "")).splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            return None
        if isinstance(value, dict) and value.get("kernel_name") == expected_kernel:
            records.append(value)
    if len(records) != 1:
        return None
    entry = records[0].get("kernel_entry")
    if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
        return None
    return entry


def _positive_result(
    *,
    passed: bool,
    kind: str,
    detail: str,
    artifact_dir: Path,
    steps: Mapping[str, Mapping[str, Any]],
    controls: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "passed": bool(passed),
        "kind": kind,
        "detail": detail,
        "artifact_dir": str(artifact_dir),
        "steps": {name: _public_step(step) for name, step in steps.items()},
    }
    if controls is not None:
        value["controls"] = dict(controls)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "summary.json").write_text(
        json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"
    )
    return value


def _triton_fpsan_positive(
    probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    steps = {}
    controls = {}
    for name, arguments, expected_equal in (
        ("equivalent", [], True),
        ("known_mismatch", ["wrong"], False),
    ):
        result = _triton_fpsan_control(
            probe_root, work_dir / name, artifact_dir / name,
            arguments=arguments, expected_equal=expected_equal,
        )
        steps.update({f"{name}_{key}": value for key, value in result["steps"].items()})
        controls[name] = {"passed": result["passed"]}
    return _positive_result(
        passed=all(control["passed"] for control in controls.values()),
        kind="triton_fpsan_equivalence_and_mismatch",
        detail="equivalent and known-wrong expressions must have the expected digest relation with independently attested FpSan compilation",
        artifact_dir=artifact_dir,
        steps=steps,
        controls=controls,
    )


def _triton_fpsan_control(
    probe_root: Path, work_dir: Path, artifact_dir: Path,
    *, arguments: list[str], expected_equal: bool,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    cache = work_dir / "triton-fpsan-cache"
    step = _run_probe_step(
        "comparison",
        [shutil.which("python") or os.sys.executable, str(probe_root / "triton_fpsan_probe.py"), *arguments],
        cwd=work_dir,
        environment={
            "TRITON_INSTRUMENTATION_MODE": "fpsan",
            "TRITON_CACHE_DIR": str(cache),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        artifact_dir=artifact_dir,
    )
    record = _fpsan_record(str(step["_stdout"]))
    metadata_files = list(cache.rglob("*.json")) if cache.is_dir() else []
    modes: list[str | None] = []
    for path in metadata_files:
        if path.name.startswith("__grp__"):
            continue
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(metadata, dict):
            modes.append(metadata.get("instrumentation_mode"))
    expected_relation = bool(
        record
        and record.get("reference_digest")
        and record.get("candidate_digest")
        and (record["reference_digest"] == record["candidate_digest"]) == expected_equal
    )
    passed = step["returncode"] == 0 and expected_relation and len(modes) >= 2 and all(
        mode == "fpsan" for mode in modes
    )
    return _positive_result(
        passed=passed,
        kind="triton_fpsan_comparison",
        detail=(
            "expected digest relation and every compiled kernel metadata record attested instrumentation_mode=fpsan"
            if passed
            else "comparison did not produce both the expected digest relation and compiler metadata attesting fpsan mode"
        ),
        artifact_dir=artifact_dir,
        steps={"comparison": step},
    )


def _asan_environment(evidence: Mapping[str, Any]) -> dict[str, str]:
    host_preload = str(evidence.get("host_asan_preload") or "")
    hip_runtime = str(evidence.get("hip_asan_runtime") or "")
    hsa_runtime = str(evidence.get("hsa_asan_runtime") or "")
    host_lib_dir = str(evidence.get("host_asan_lib_dir") or "")
    runtime_dir = str(evidence.get("asan_runtime_dir") or "")
    normal_rocm_lib = str(evidence.get("normal_rocm_lib_dir") or "")
    inherited_preload = os.environ.get("LD_PRELOAD", "")
    inherited_libraries = os.environ.get("LD_LIBRARY_PATH", "")
    preload = ":".join(
        value for value in (host_preload, hip_runtime, hsa_runtime, inherited_preload) if value
    )
    library_path = ":".join(
        value
        for value in (
            host_lib_dir,
            runtime_dir,
            *evidence.get("asan_extra_library_dirs", ()),
            normal_rocm_lib,
            inherited_libraries,
        )
        if value
    )
    return {
        "HSA_XNACK": "1",
        "HSA_DISABLE_FRAGMENT_ALLOCATOR": "1",
        "AMD_PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
        "PYTORCH_NO_HIP_MEMORY_CACHING": "1",
        "AMDGCN_USE_BUFFER_OPS": "0",
        "ASAN_OPTIONS": "detect_leaks=0,alloc_dealloc_mismatch=0",
        "LD_PRELOAD": preload,
        "LD_LIBRARY_PATH": library_path,
    }


def _gpu_asan_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    binary = work_dir / "gpu_asan_probe"
    arch = str(evidence.get("gpu_arch") or "gfx950").split(":", 1)[0]
    steps: dict[str, dict[str, Any]] = {}
    steps["hip_compile"] = _run_probe_step(
        "hip-compile",
        [
            hipcc,
            "-O2",
            "-fsanitize=address",
            "-shared-libsan",
            f"--offload-arch={arch}:xnack+",
            str(probe_root / "gpu_asan_probe.hip"),
            "-o",
            str(binary),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    asan_env = _asan_environment(evidence)
    if steps["hip_compile"]["returncode"] == 0:
        steps["hip_safe"] = _run_probe_step(
            "hip-safe", [str(binary)], cwd=work_dir, environment=asan_env, artifact_dir=artifact_dir
        )
        steps["hip_oob"] = _run_probe_step(
            "hip-oob", [str(binary), "oob"], cwd=work_dir, environment=asan_env, artifact_dir=artifact_dir
        )
    hip_safe = steps.get("hip_safe", {})
    hip_oob = steps.get("hip_oob", {})
    hip_report = str(hip_oob.get("_stdout", "")) + str(hip_oob.get("_stderr", ""))
    hip_passed = (
        hip_safe.get("returncode") == 0
        and "SAFE_RUN_COMPLETED" in str(hip_safe.get("_stdout", ""))
        and "AddressSanitizer" in hip_report
        and "buffer-overflow" in hip_report
    )

    triton_env = {
        **asan_env,
        "TRITON_ENABLE_ASAN": "1",
        "TRITON_CACHE_DIR": str(work_dir / "triton-asan-cache"),
    }
    triton_probe = str(probe_root / "triton_asan_probe.py")
    steps["triton_safe"] = _run_probe_step(
        "triton-safe",
        [shutil.which("python") or os.sys.executable, triton_probe],
        cwd=work_dir,
        environment=triton_env,
        artifact_dir=artifact_dir,
    )
    steps["triton_oob"] = _run_probe_step(
        "triton-oob",
        [shutil.which("python") or os.sys.executable, triton_probe, "oob"],
        cwd=work_dir,
        environment=triton_env,
        artifact_dir=artifact_dir,
    )
    triton_report = str(steps["triton_oob"].get("_stdout", "")) + str(
        steps["triton_oob"].get("_stderr", "")
    )
    triton_passed = (
        bool(evidence.get("triton_asan"))
        and steps["triton_safe"].get("returncode") == 0
        and "SAFE_RUN_COMPLETED" in str(steps["triton_safe"].get("_stdout", ""))
        and "AddressSanitizer" in triton_report
        and "buffer-overflow" in triton_report
    )
    controls = {
        "hip": {"passed": hip_passed, "kind": "gpu_asan_hip_oob"},
        "triton": {"passed": triton_passed, "kind": "gpu_asan_triton_oob"},
    }
    return _positive_result(
        passed=hip_passed and triton_passed,
        kind="gpu_asan_known_oob",
        detail=f"HIP OOB detected={hip_passed}; Triton OOB detected={triton_passed}",
        artifact_dir=artifact_dir,
        steps=steps,
        controls=controls,
    )


def _race_reports(step: Mapping[str, Any], kind: str | None = "lds-race") -> list[str]:
    """The ``RACE`` report blocks a probe step printed (of ``kind``, or every kind when None)."""
    from .plugins.parsers import parse_rocjitsu

    text = str(step.get("_stdout", "")) + "\n" + str(step.get("_stderr", ""))
    parsed = parse_rocjitsu(text, "", step.get("returncode"), attested=True)
    return [item.raw or "" for item in parsed.findings if kind is None or item.kind == kind]


def _rocjitsu_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    """A known LDS race and a known direct-to-LDS race are reported; their barrier-protected twins are clean.

    The configuration enables the race plugin (with wait checking and
    ``require_all_plugins``), so a run that loads no detector fails instead of
    passing silently; the summary banner shows the plugin ran on the safe runs.
    """
    deadline = time.monotonic() + POSITIVE_CONTROL_BUDGET_SECONDS
    binary = work_dir / "rocjitsu_race_probe"
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    steps: dict[str, dict[str, Any]] = {}
    steps["compile"] = _run_probe_step(
        "compile",
        [hipcc, "-O2", "--offload-arch=gfx950", str(probe_root / "rocjitsu_race_probe.hip"), "-o", str(binary)],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
        deadline=deadline,
    )
    tool_binary = str(evidence.get("rocjitsu_binary") or "")
    config = str(evidence.get("config_path") or "")
    environment = {
        "ROCR_VISIBLE_DEVICES": "0",
        "HIP_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "GPU_DEVICE_ORDINAL": "0",
    }
    modes = ("safe", "racy", "dma_safe", "dma_racy")
    if steps["compile"]["returncode"] == 0 and tool_binary and config:
        base = [tool_binary, "--config", config, "--", str(binary)]
        for mode in modes:
            steps[mode] = _run_probe_step(
                mode, [*base, mode], cwd=work_dir, environment=environment, artifact_dir=artifact_dir,
                deadline=deadline,
            )
    controls: dict[str, Any] = {}
    for mode in modes:
        step = steps.get(mode, {})
        text = str(step.get("_stdout", "")) + str(step.get("_stderr", ""))
        reports = _race_reports(step) if step else []
        controls[mode] = {
            "returncode": step.get("returncode"),
            "completed": f"{mode}_RUN_COMPLETED" in text,
            # rocJITsu reports each dispatch it instruments (32557c8c prints no summary banner).
            "detector_ran": re.search(r'^\[rocjitsu\]\s+Kernel dispatch:\s+"lds_(?:dma_)?exchange<', text, re.M)
            is not None,
            "lds_reports": len(reports),
            "direct_to_lds_reports": sum("load into LDS" in report for report in reports),
            "reports": len(_race_reports(step, None)) if step else 0,
        }
    # A safe control must be clean of every report: a register wait hazard on
    # it would be a false positive the gate also blocks on.
    passed = (
        all(controls[mode]["returncode"] == 0 and controls[mode]["completed"] and controls[mode]["detector_ran"]
            for mode in modes)
        and controls["safe"]["reports"] == 0
        and controls["dma_safe"]["reports"] == 0
        and controls["racy"]["lds_reports"] > 0
        and controls["dma_racy"]["direct_to_lds_reports"] > 0
    )
    return _positive_result(
        passed=passed,
        kind="rocjitsu_known_lds_race",
        detail=("known LDS and direct-to-LDS races were detected and their barrier-protected controls were clean"
                if passed else "rocJITsu did not distinguish the known safe/racy pairs"),
        artifact_dir=artifact_dir,
        steps=steps,
        controls=controls,
    )


def _volta_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    """Volta rejects a known LDS race (VR1) and proves its barrier-protected twin.

    The probe's code object goes through the same assembly rewrite, launch
    description, two layouts (apart and at a captured address) and verdict
    rules as a captured launch.
    """
    from src.tools.arena_eval import codeobject

    from .adapters import volta
    from .plugins.volta import _judged_runs, read_log

    deadline = time.monotonic() + POSITIVE_CONTROL_BUDGET_SECONDS
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    binary = str(evidence.get("volta_binary") or "")
    code_object = work_dir / "volta_probe.co"
    steps: dict[str, dict[str, Any]] = {}
    steps["compile"] = _run_probe_step(
        "compile",
        [hipcc, "-O2", "--genco", "--no-gpu-bundle-output", "--offload-arch=gfx950",
         str(probe_root / "volta_probe.hip"), "-o", str(code_object)],
        cwd=work_dir, environment={}, artifact_dir=artifact_dir, deadline=deadline,
    )
    controls: dict[str, Any] = {}
    # Where a capture might have read the output array (a typical device address).
    captured = 0x7F0000100000
    extents = ((captured, captured + 512),)
    if steps["compile"]["returncode"] == 0 and binary:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        isa = work_dir / "volta_probe.s"
        data = code_object.read_bytes()
        isa.write_text(volta.assembly(data, deadline=deadline), encoding="utf-8")
        kernels = codeobject.kernels(data)
        for kernel in ("volta_probe_safe", "volta_probe_racy"):
            # Laid out exactly as a captured launch: one output array and the
            # whole kernel-argument segment, hidden arguments included.
            info = kernels[kernel]
            runs, seconds = [], 0.0
            for layout, exact in (("apart", False), ("captured", True)):
                arrays = volta.lay_out([{"name": "output", "kind": "out", "dtype": "i32", "shape": [128]}],
                                       [captured], exact=exact)
                launch = {"kernel": kernel, "grid": [1, 1, 1], "block": [128, 1, 1], "dynamic_shared_bytes": 0,
                          "arrays": arrays,
                          "params": volta.kernel_arguments(info, (1, 1, 1), (128, 1, 1), 0,
                                                           {info.explicit[0].offset: "output"}, {})}
                config = work_dir / f"{kernel}.{layout}.json"
                config.write_text(json.dumps(launch), encoding="utf-8")
                run = volta.run(binary, isa, config, cpu_seconds=60, deadline=deadline)
                (artifact_dir / f"{kernel}.{layout}.volta.log").write_text(run.log, encoding="utf-8")
                base = int(arrays[0]["base"], 16)
                runs.append(read_log(run.log, run.returncode, ((base, base + 512),), run.failure, 0, extents))
                seconds += run.seconds
            try:
                parsed, problem = _judged_runs(runs[:1], kernel, runs[1:])
                if parsed is None:
                    raise ValueError(problem)
                controls[kernel] = {"status": parsed.status, "reason": parsed.reason_code,
                                    "rules": sorted({str(item.metadata.get("rule")) for item in parsed.findings}),
                                    "seconds": round(seconds, 2)}
            except Exception as error:
                controls[kernel] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
    passed = (controls.get("volta_probe_safe", {}).get("status") == "pass"
              and controls.get("volta_probe_racy", {}).get("status") == "finding"
              and "VR1" in controls.get("volta_probe_racy", {}).get("rules", []))
    return _positive_result(
        passed=passed,
        kind="volta_known_lds_race",
        detail=("Volta rejected the known LDS race (VR1) and proved the barrier-protected control" if passed
                else f"Volta did not distinguish the known safe/racy pair: {controls}"),
        artifact_dir=artifact_dir,
        steps=steps,
        controls=controls,
    )


def _waitcheck_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    binary = str(evidence.get("waitcheck_binary") or "")
    capi_wrapper = str(evidence.get("waitcheck_capi_wrapper") or "")
    safe = work_dir / "waitcheck-safe.hsaco"
    hazard = work_dir / "waitcheck-hazard.hsaco"
    source = str(probe_root / "waitcheck_probe.hip")
    entrypoint = str(probe_root.parent / "adapters" / "waitcheck_entrypoint.py")
    expected_kernel = "waitcheck_probe_kernel"
    steps: dict[str, dict[str, Any]] = {}
    steps["compile_safe"] = _run_probe_step(
        "compile-safe",
        [
            hipcc,
            "-O1",
            "--genco",
            "--no-gpu-bundle-output",
            "--offload-arch=gfx950",
            source,
            "-o",
            str(safe),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    steps["compile_hazard"] = _run_probe_step(
        "compile-hazard",
        [
            hipcc,
            "-O1",
            "--genco",
            "--no-gpu-bundle-output",
            "--offload-arch=gfx950",
            "-DAKA_WAITCHECK_HAZARD=1",
            source,
            "-o",
            str(hazard),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    if (
        steps["compile_safe"]["returncode"] == 0
        and steps["compile_hazard"]["returncode"] == 0
        and binary
        and capi_wrapper
    ):
        steps["inventory_safe"] = _run_probe_step(
            "inventory-safe",
            [binary, str(safe), "--target", "gfx950", "--list-kernels"],
            cwd=work_dir,
            environment={},
            artifact_dir=artifact_dir,
        )
    kernel_entry = _waitcheck_inventory_entry(
        steps.get("inventory_safe", {}), expected_kernel
    )
    if kernel_entry is not None:
        safe_sha256 = _sha256_file(safe)
        hazard_sha256 = _sha256_file(hazard)

        def production_argv(code_object: Path, expected_sha256: str) -> list[str]:
            return [
                os.sys.executable,
                "-I",
                entrypoint,
                "--waitcheck",
                binary,
                "--capi-wrapper",
                capi_wrapper,
                "--code-object",
                str(code_object),
                "--expected-sha256",
                expected_sha256,
                "--target",
                "gfx950",
                "--expected-kernel",
                expected_kernel,
                "--kernel-entry",
                str(kernel_entry),
            ]

        steps["safe_production"] = _run_probe_step(
            "safe-production",
            production_argv(safe, safe_sha256),
            cwd=work_dir,
            environment={},
            artifact_dir=artifact_dir,
        )
        steps["hazard_production"] = _run_probe_step(
            "hazard-production",
            production_argv(hazard, hazard_sha256),
            cwd=work_dir,
            environment={},
            artifact_dir=artifact_dir,
        )
        steps["hazard_cli"] = _run_probe_step(
            "hazard-cli",
            [binary, str(hazard), "--target", "gfx950"],
            cwd=work_dir,
            environment={},
            artifact_dir=artifact_dir,
        )
        safe_step = steps["safe_production"]
        hazard_step = steps["hazard_production"]
        safe_result = parse_waitcheck(
            str(safe_step.get("_stdout", "")),
            str(safe_step.get("_stderr", "")),
            safe_step.get("returncode"),
            expected_sha256=safe_sha256,
            expected_target="gfx950",
            expected_kernel=expected_kernel,
            expected_entry=kernel_entry,
        )
        hazard_result = parse_waitcheck(
            str(hazard_step.get("_stdout", "")),
            str(hazard_step.get("_stderr", "")),
            hazard_step.get("returncode"),
            expected_sha256=hazard_sha256,
            expected_target="gfx950",
            expected_kernel=expected_kernel,
            expected_entry=kernel_entry,
        )
    else:
        safe_result = None
        hazard_result = None
    hazard_text = str(steps.get("hazard_cli", {}).get("_stdout", "")) + str(
        steps.get("hazard_cli", {}).get("_stderr", "")
    )
    passed = (
        safe_result is not None
        and safe_result.status == PASS
        and hazard_result is not None
        and hazard_result.status == FINDING
        and steps.get("hazard_cli", {}).get("returncode") == 4
        and "missing" in hazard_text.lower()
    )
    return _positive_result(
        passed=passed,
        kind="waitcheck_known_missing_wait",
        detail=(
            "production C API/parser attested the clean fixture and rejected the missing-wait fixture"
            if passed
            else "Waitcheck production path did not distinguish the known safe/missing-wait pair"
        ),
        artifact_dir=artifact_dir,
        steps=steps,
    )


def _consan_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    hook = str(evidence.get("consan_hook") or "")
    safe = work_dir / "consan-safe.hsaco"
    racy = work_dir / "consan-racy.hsaco"
    launcher = work_dir / "consan-module-launcher"
    source = str(probe_root / "consan_probe.hip")
    launcher_source = str(probe_root / "consan_module_launcher.hip")
    entrypoint = str(probe_root.parent / "adapters" / "consan_entrypoint.py")
    steps: dict[str, dict[str, Any]] = {}
    steps["compile_safe"] = _run_probe_step(
        "compile-safe",
        [
            hipcc,
            "-O1",
            "--genco",
            "--no-gpu-bundle-output",
            "--offload-arch=gfx950",
            source,
            "-o",
            str(safe),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    steps["compile_racy"] = _run_probe_step(
        "compile-racy",
        [
            hipcc,
            "-O1",
            "--genco",
            "--no-gpu-bundle-output",
            "--offload-arch=gfx950",
            "-DAKA_CONSAN_RACY=1",
            source,
            "-o",
            str(racy),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    steps["compile_launcher"] = _run_probe_step(
        "compile-launcher",
        [
            hipcc,
            "-O2",
            "--offload-arch=gfx950",
            launcher_source,
            "-o",
            str(launcher),
        ],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    base_env = {
        "ROCR_VISIBLE_DEVICES": "0",
        "HIP_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "GPU_DEVICE_ORDINAL": "0",
    }
    if (
        steps["compile_safe"]["returncode"] == 0
        and steps["compile_racy"]["returncode"] == 0
        and steps["compile_launcher"]["returncode"] == 0
        and hook
    ):
        identities = {
            safe: (_sha256_file(safe), _fnv1a64_file(safe), 64),
            racy: (_sha256_file(racy), _fnv1a64_file(racy), 128),
        }

        def production_argv(code_object: Path) -> list[str]:
            sha256, fingerprint, threads = identities[code_object]
            argv = [
                os.sys.executable,
                "-I",
                entrypoint,
                "--hook",
                hook,
                "--code-object",
                str(code_object),
                "--expected-sha256",
                sha256,
                "--expected-fingerprint",
                fingerprint,
                "--mode",
                "record-replay",
            ]
            for argument in (
                str(launcher),
                str(code_object),
                str(threads),
                "instrumented",
            ):
                argv.append(f"--command-arg={argument}")
            for argument in (
                str(launcher),
                str(code_object),
                str(threads),
                "oracle",
            ):
                argv.append(f"--oracle-arg={argument}")
            return argv

        steps["safe_production"] = _run_probe_step(
            "safe-production",
            production_argv(safe),
            cwd=work_dir,
            environment=base_env,
            artifact_dir=artifact_dir,
        )
        steps["racy_production"] = _run_probe_step(
            "racy-production",
            production_argv(racy),
            cwd=work_dir,
            environment=base_env,
            artifact_dir=artifact_dir,
        )
        safe_step = steps["safe_production"]
        racy_step = steps["racy_production"]
        safe_result = parse_consan(
            str(safe_step.get("_stdout", "")),
            str(safe_step.get("_stderr", "")),
            safe_step.get("returncode"),
            expected_sha256=identities[safe][0],
            expected_fingerprint=identities[safe][1],
        )
        racy_result = parse_consan(
            str(racy_step.get("_stdout", "")),
            str(racy_step.get("_stderr", "")),
            racy_step.get("returncode"),
            expected_sha256=identities[racy][0],
            expected_fingerprint=identities[racy][1],
        )
    else:
        safe_result = None
        racy_result = None
    safe_text = str(steps.get("safe_production", {}).get("_stdout", ""))
    racy_text = str(steps.get("racy_production", {}).get("_stdout", ""))
    passed = (
        safe_result is not None
        and safe_result.status == PASS
        and racy_result is not None
        and racy_result.status == FINDING
        and "CONSAN_ORACLE_ENV_CLEAN" in safe_text
        and "CONSAN_ORACLE_ENV_CLEAN" in racy_text
    )
    return _positive_result(
        passed=passed,
        kind="consan_known_lds_race",
        detail=(
            "production entrypoint/parser kept independent oracles clean and detected the seeded LDS race"
            if passed
            else "ConSan production path did not produce complete, distinct safe/racy evidence"
        ),
        artifact_dir=artifact_dir,
        steps=steps,
    )


def _hip_fpsan_positive(
    evidence: Mapping[str, Any], probe_root: Path, work_dir: Path, artifact_dir: Path
) -> dict[str, Any]:
    binary = work_dir / "hip_fpsan_probe"
    include_dir = str(evidence.get("include_dir") or "")
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    steps: dict[str, dict[str, Any]] = {}
    steps["compile"] = _run_probe_step(
        "compile",
        [hipcc, "-O2", "--offload-arch=gfx950", f"-I{include_dir}", str(probe_root / "hip_fpsan_probe.hip"), "-o", str(binary)],
        cwd=work_dir,
        environment={},
        artifact_dir=artifact_dir,
    )
    if steps["compile"]["returncode"] == 0:
        steps["equivalent"] = _run_probe_step(
            "equivalent", [str(binary)], cwd=work_dir, environment={}, artifact_dir=artifact_dir
        )
        steps["mismatch"] = _run_probe_step(
            "mismatch", [str(binary), "wrong"], cwd=work_dir, environment={}, artifact_dir=artifact_dir
        )
    equivalent = _fpsan_record(str(steps.get("equivalent", {}).get("_stdout", "")))
    mismatch = _fpsan_record(str(steps.get("mismatch", {}).get("_stdout", "")))
    passed = bool(
        steps.get("equivalent", {}).get("returncode") == 0
        and steps.get("mismatch", {}).get("returncode") == 0
        and equivalent
        and mismatch
        and equivalent.get("instrumented") is True
        and mismatch.get("instrumented") is True
        and equivalent.get("reference_digest") == equivalent.get("candidate_digest")
        and mismatch.get("reference_digest") != mismatch.get("candidate_digest")
    )
    return _positive_result(
        passed=passed,
        kind="hip_fpsan_known_mismatch",
        detail="ported HIP-FpSan control distinguished equivalent and known-wrong expressions" if passed else "HIP-FpSan did not distinguish the known equivalent/mismatch pair",
        artifact_dir=artifact_dir,
        steps=steps,
    )


def _python() -> str:
    return shutil.which("python") or os.sys.executable


def _probe_environment(work_dir: Path, **extra: str) -> dict[str, str]:
    # A sidecar's UID need not exist in the image's passwd database; PyTorch's
    # cache paths call getpass, which then needs USER/LOGNAME.
    return {"PYTHONDONTWRITEBYTECODE": "1", "USER": "aka", "LOGNAME": "aka",
            "TORCHINDUCTOR_CACHE_DIR": str(work_dir / "inductor"), **extra}


def _page_fault_guard_positive(probe_root: Path, work_dir: Path, artifact_dir: Path) -> dict[str, Any]:
    steps = {}
    for name in ("safe", "far"):
        steps[name] = _run_probe_step(
            name, [_python(), str(probe_root / "page_fault_probe.py"), name], cwd=work_dir,
            environment=_probe_environment(work_dir, **aka_v3.NO_CACHING,
                                           TRITON_CACHE_DIR=str(work_dir / "triton-cache")),
            artifact_dir=artifact_dir,
        )
    safe, far = steps["safe"], steps["far"]
    safe_ok = safe["returncode"] == 0 and "SAFE_RUN_COMPLETED" in safe["_stdout"]
    far_ok = far["returncode"] not in (0, None) and not far["timed_out"] and bool(
        aka_v3.FAULT_RE.search(str(far["_stderr"]) + str(far["_stdout"])))
    return _positive_result(
        passed=safe_ok and far_ok,
        kind="page_fault_guard_safe_and_far_store",
        detail="a safe copy must pass and a store 256 MiB past its output must fault with the caching "
               "allocators off",
        artifact_dir=artifact_dir, steps=steps,
        controls={"safe": {"passed": safe_ok}, "far_store": {"passed": far_ok}},
    )


def _csan_positive(probe_root: Path, work_dir: Path, artifact_dir: Path) -> dict[str, Any]:
    steps = {}
    for name in ("safe", "race"):
        steps[name] = _run_probe_step(
            name, [_python(), str(probe_root / "csan_probe.py"), name], cwd=work_dir,
            environment=_probe_environment(work_dir), artifact_dir=artifact_dir,
        )
    safe, race = steps["safe"], steps["race"]
    safe_ok = safe["returncode"] == 0 and "CSAN_RUN_COMPLETED safe" in safe["_stdout"]
    race_ok = race["returncode"] not in (0, None) and "CSAN detected a possible data race" in race["_stderr"]
    return _positive_result(
        passed=safe_ok and race_ok,
        kind="csan_stream_wait_and_race",
        detail="a side-stream read ordered by wait_stream in both directions must pass; without the waits CSAN must report a race",
        artifact_dir=artifact_dir, steps=steps,
        controls={"safe": {"passed": safe_ok}, "race": {"passed": race_ok}},
    )


def _tilelens_positive(evidence: Mapping[str, Any], probe_root: Path, work_dir: Path,
                       artifact_dir: Path) -> dict[str, Any]:
    root = str(evidence.get("tilelens_root") or "")
    # The lane's concrete bounds check (src/tools/arena_eval/sanitize.py) is
    # copied beside src/eval_tools in the image.
    framework = str(probe_root.parents[2])
    steps, records = {}, {}
    for name, marker, field, extra in (
        ("safe", "TILELENS_RESULT ", "records", {}),
        ("oob", "TILELENS_RESULT ", "records", {}),
        ("bounds_safe", "BOUNDS_RESULT ", "violations", {"TRITON_INTERPRET": "1"}),
        ("bounds_oob", "BOUNDS_RESULT ", "violations", {"TRITON_INTERPRET": "1"}),
    ):
        steps[name] = _run_probe_step(
            name, [_python(), str(probe_root / "tilelens_probe.py"), name], cwd=work_dir,
            environment=_probe_environment(work_dir, PYTHONPATH=os.pathsep.join(filter(None, (root, framework))),
                                           **extra),
            artifact_dir=artifact_dir,
        )
        for line in str(steps[name]["_stdout"]).splitlines():
            if line.startswith(marker):
                try:
                    records[name] = int(json.loads(line[len(marker):])[field])
                except (ValueError, KeyError, TypeError):
                    pass
    ok = {name: steps[name]["returncode"] == 0 and name in records for name in steps}
    safe_ok = ok["safe"] and records["safe"] == 0
    oob_ok = ok["oob"] and records["oob"] > 0
    bounds_safe_ok = ok["bounds_safe"] and records["bounds_safe"] == 0
    bounds_oob_ok = ok["bounds_oob"] and records["bounds_oob"] > 0
    return _positive_result(
        passed=bool(root) and safe_ok and oob_ok and bounds_safe_ok and bounds_oob_ok,
        kind="tilelens_safe_and_off_by_one",
        detail=("TileLens must record no violation for an in-bounds copy and at least one for an off-by-one copy, "
                "and the concrete interpreter check that confirms its findings must agree on both"),
        artifact_dir=artifact_dir, steps=steps,
        controls={"safe": {"passed": safe_ok}, "off_by_one": {"passed": oob_ok},
                  "concrete_safe": {"passed": bounds_safe_ok}, "concrete_off_by_one": {"passed": bounds_oob_ok}},
    )


def positive_control_evidence(
    tool: str,
    evidence: Mapping[str, Any],
    *,
    framework_root: Path,
    scratch_root: Path,
    artifact_root: Path,
) -> dict[str, Any]:
    instance = os.environ.get("AKA_EVAL_TOOL_INSTANCE", "standalone")
    instance = "".join(character if character.isalnum() or character in "_.-" else "_" for character in instance)
    artifact_dir = artifact_root / "_eval_tool_runtime" / instance / tool / "positive-control"
    work_dir = scratch_root / "positive-control" / tool
    work_dir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("AKA_EVAL_TOOL_SKIP_POSITIVE_CONTROL") == "1":
        return _positive_result(
            passed=False,
            kind="skipped",
            detail="positive control explicitly skipped; it must not satisfy a required policy",
            artifact_dir=artifact_dir,
            steps={},
        )
    probe_root = framework_root / "src" / "eval_tools" / "probes"
    if not probe_root.is_dir():
        return _positive_result(
            passed=False,
            kind="probe_missing",
            detail=f"synthetic probe directory is missing: {probe_root}",
            artifact_dir=artifact_dir,
            steps={},
        )
    try:
        if tool == "triton_fpsan":
            return _triton_fpsan_positive(probe_root, work_dir, artifact_dir)
        if tool == "gpu_asan":
            return _gpu_asan_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "rocjitsu":
            return _rocjitsu_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "rocjitsu_waitcheck":
            return _waitcheck_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "rocjitsu_consan":
            return _consan_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "hip_fpsan":
            return _hip_fpsan_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "page_fault_guard":
            return _page_fault_guard_positive(probe_root, work_dir, artifact_dir)
        if tool == "csan":
            return _csan_positive(probe_root, work_dir, artifact_dir)
        if tool == "tilelens":
            return _tilelens_positive(evidence, probe_root, work_dir, artifact_dir)
        if tool == "volta":
            return _volta_positive(evidence, probe_root, work_dir, artifact_dir)
    except Exception as error:
        return _positive_result(
            passed=False,
            kind="probe_error",
            detail=f"{type(error).__name__}: {error}",
            artifact_dir=artifact_dir,
            steps={},
        )
    return _positive_result(
        passed=False,
        kind="not_applicable",
        detail=f"no positive control is defined for tool {tool}",
        artifact_dir=artifact_dir,
        steps={},
    )


def runtime_evidence(
    tool: str,
    *,
    input_root: Path,
    scratch_root: Path,
    artifact_root: Path,
) -> dict[str, Any]:
    """Attest tool-image assets and a synthetic known-bug control."""

    framework_root, framework_source, worker_module = _framework_provenance(input_root)
    evidence: dict[str, Any] = {
        "runtime_ref": os.environ.get("AKA_EVAL_TOOL_RUNTIME_REF"),
        "framework_root": str(framework_root),
        "framework_source": framework_source,
        "worker_module": str(worker_module),
        "worker_module_sha256": _sha256_file(worker_module),
        "probe_manifest": {
            path.name: _sha256_file(path)
            for path in sorted(
                (framework_root / "src" / "eval_tools" / "probes").iterdir()
            )
            if path.is_file() and path.name != "__init__.py"
        },
    }
    if tool == "triton_fpsan":
        version = _package_version("triton")
        kernels_version = _package_version("triton-kernels")
        evidence.update({
            "triton_version": version,
            "triton_kernels_version": kernels_version,
            "triton_fpsan": version == TRITON_FPSAN_VERSION,
            "triton_asan": version in TRITON_ASAN_VERSIONS,
            "expected_triton_version": TRITON_FPSAN_VERSION,
        })
    elif tool == "gpu_asan":
        runtime_dir = Path(os.environ.get("AKA_GPU_ASAN_RUNTIME_DIR", "/opt/rocm-asan-10.0/lib"))
        hip_runtime = Path(
            os.environ.get(
                "AKA_GPU_ASAN_HIP_RUNTIME", str(runtime_dir / "libamdhip64.so")
            )
        )
        required_libraries = (
            hip_runtime,
            runtime_dir / "libhsa-runtime64.so",
            runtime_dir / "libamd_comgr.so",
        )
        preload_candidates = sorted(
            (runtime_dir / "llvm/lib/clang").glob(
                "*/lib/linux/libclang_rt.asan-x86_64.so"
            )
        )
        configured_preload = os.environ.get("AKA_GPU_ASAN_HOST_PRELOAD")
        host_preload = (
            Path(configured_preload)
            if configured_preload
            else (preload_candidates[-1] if preload_candidates else None)
        )
        triton_version = _package_version("triton")
        evidence.update({
            "asan_runtime_dir": str(runtime_dir),
            "hip_asan_runtime": str(hip_runtime) if hip_runtime.is_file() else None,
            "hsa_asan_runtime": str(runtime_dir / "libhsa-runtime64.so")
            if (runtime_dir / "libhsa-runtime64.so").is_file() else None,
            "asan_extra_library_dirs": [
                str(path) for path in (runtime_dir / "llvm/lib", runtime_dir / "rocm_sysdeps/lib")
                if path.is_dir()
            ],
            "host_asan_preload": str(host_preload) if host_preload and host_preload.is_file() else None,
            "host_asan_lib_dir": str(host_preload.parent) if host_preload and host_preload.is_file() else None,
            "normal_rocm_lib_dir": os.environ.get(
                "AKA_GPU_ASAN_NORMAL_ROCM_LIB_DIR", "/opt/rocm/lib"
            ),
            "asan_libraries": {path.name: path.is_file() for path in required_libraries},
            "triton_version": triton_version,
            "triton_asan": triton_version in TRITON_ASAN_VERSIONS,
        })
        evidence.update(_gpu_evidence())
    elif tool == "rocjitsu":
        binary = os.environ.get("AKA_ROCJITSU_BINARY") or shutil.which("rocjitsu")
        config = _existing_path(
            os.environ.get("AKA_ROCJITSU_CONFIG", ""),
            "/opt/rocjitsu/share/aka/gfx950_race.json",
        )
        evidence.update({
            "rocjitsu_binary": binary if binary and Path(binary).is_file() else None,
            "config_path": config,
            "target_arch": "gfx950",
            "rocjitsu_commit": os.environ.get("AKA_ROCJITSU_COMMIT"),
        })
    elif tool == "rocjitsu_waitcheck":
        binary = os.environ.get("AKA_WAITCHECK_BINARY") or shutil.which(
            "rj_waitcheck"
        )
        capi_wrapper = os.environ.get("AKA_WAITCHECK_CAPI_WRAPPER") or shutil.which(
            "aka-waitcheck-capi"
        )
        evidence.update(
            {
                "waitcheck_binary": (
                    binary if binary and Path(binary).is_file() else None
                ),
                "waitcheck_capi_wrapper": (
                    capi_wrapper
                    if capi_wrapper and Path(capi_wrapper).is_file()
                    else None
                ),
                "target_arch": "gfx950",
                "rocjitsu_sanitizers_commit": os.environ.get(
                    "AKA_ROCJITSU_SANITIZERS_COMMIT"
                ),
            }
        )
    elif tool == "rocjitsu_consan":
        hook = os.environ.get("AKA_CONSAN_HOOK") or _existing_path(
            "/opt/rocjitsu/lib/librocjitsu_dbi_hooks.so"
        )
        evidence.update(
            {
                "consan_hook": hook if hook and Path(hook).is_file() else None,
                "target_arch": "gfx950",
                "rocjitsu_sanitizers_commit": os.environ.get(
                    "AKA_ROCJITSU_SANITIZERS_COMMIT"
                ),
            }
        )
        evidence.update(_gpu_evidence())
    elif tool == "hip_fpsan":
        include_dir = Path(os.environ.get("AKA_HIP_FPSAN_INCLUDE_DIR", "/opt/hip-fpsan/include"))
        public_header = include_dir / "fpsan" / "fpsan.hpp"
        evidence.update({
            "include_dir": str(include_dir) if public_header.is_file() else None,
            "public_header": str(public_header) if public_header.is_file() else None,
            "hip_fpsan_headers": public_header.is_file(),
            "hip_fpsan_commit": os.environ.get("AKA_HIP_FPSAN_COMMIT"),
        })
    elif tool in ("page_fault_guard", "csan"):
        evidence.update({"torch_version": _package_version("torch"), "triton_version": _package_version("triton")})
        evidence.update(_gpu_evidence())
    elif tool == "tilelens":
        root = Path(os.environ.get("AKA_TILELENS_ROOT", "/opt/tilelens/site-packages"))
        evidence.update({
            "tilelens_root": str(root) if (root / "tilelens").is_dir() else None,
            "tilelens_version": os.environ.get("AKA_TILELENS_VERSION"),
            "triton_version": _package_version("triton"),
        })
    elif tool == "volta":
        from .adapters.volta import describe

        binary = os.environ.get("AKA_VOLTA_BINARY") or shutil.which("volta")
        version = describe(binary) if binary and Path(binary).is_file() else ""
        evidence.update({
            "volta_binary": binary if version else None,
            "volta_version": version or None,
            "volta_commit": os.environ.get("AKA_VOLTA_COMMIT"),
            "target_arch": "gfx950",
        })
        evidence.update(_gpu_evidence())
    evidence["positive_control"] = positive_control_evidence(
        tool,
        evidence,
        framework_root=framework_root,
        scratch_root=scratch_root,
        artifact_root=artifact_root,
    )
    return evidence


def _safe_tool_id(tool: str) -> str:
    if not tool or not all(character.isalnum() or character in "_.-" for character in tool):
        raise ValueError(f"invalid tool id: {tool!r}")
    return tool


def _relative_path(value: Any, *, field: str, allow_dot: bool = True) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise PathValidationError(f"{field} must be a non-empty relative path")
    if "\x00" in value or "\\" in value:
        raise PathValidationError(f"{field} contains an invalid character")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise PathValidationError(f"{field} escapes its declared root")
    if not allow_dot and path.as_posix() in ("", "."):
        raise PathValidationError(f"{field} must name a child path")
    return path


def _resolve_below(
    root: Path,
    value: Any,
    *,
    field: str,
    must_exist: bool,
    directory: bool,
) -> Path:
    relative = _relative_path(value, field=field)
    root = root.resolve(strict=True)
    candidate = (root / Path(*relative.parts)).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise PathValidationError(f"{field} resolves outside its declared root") from error
    if must_exist and not candidate.exists():
        raise PathValidationError(f"{field} does not exist: {relative.as_posix()}")
    if must_exist and directory and not candidate.is_dir():
        raise PathValidationError(f"{field} is not a directory: {relative.as_posix()}")
    return candidate


def _positive_number(value: Any, *, field: str, maximum: float) -> float:
    if isinstance(value, bool):
        raise RequestValidationError(f"{field} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise RequestValidationError(f"{field} must be a positive number") from error
    if not math.isfinite(number) or number <= 0 or number > maximum:
        raise RequestValidationError(f"{field} must be in (0, {maximum}]")
    return number


def _nonnegative_number(value: Any, *, field: str, maximum: float) -> float:
    if isinstance(value, bool):
        raise RequestValidationError(f"{field} must be a non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise RequestValidationError(f"{field} must be a non-negative number") from error
    if not math.isfinite(number) or number < 0 or number > maximum:
        raise RequestValidationError(f"{field} must be in [0, {maximum}]")
    return number


def _log_limit(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise RequestValidationError(f"{field} must be a non-negative integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise RequestValidationError(f"{field} must be a non-negative integer") from error
    if number < 0 or number > MAX_LOG_LIMIT_BYTES:
        raise RequestValidationError(f"{field} must be in [0, {MAX_LOG_LIMIT_BYTES}]")
    return number


def _argv(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or len(value) > MAX_ARGV_ENTRIES:
        raise RequestValidationError(
            f"argv must contain between 1 and {MAX_ARGV_ENTRIES} entries"
        )
    for argument in value:
        if not isinstance(argument, str) or "\x00" in argument:
            raise RequestValidationError("argv entries must be NUL-free strings")
    return list(value)


def _environment(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or len(value) > MAX_ENV_ENTRIES:
        raise RequestValidationError(f"env must be a mapping with at most {MAX_ENV_ENTRIES} entries")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise RequestValidationError("env keys and values must be strings")
        if not key or "=" in key or "\x00" in key or "\x00" in item:
            raise RequestValidationError("env contains an invalid key or NUL byte")
        result[key] = item
    return result


class EvalToolServer(socketserver.UnixStreamServer):
    """Sequential server: one sidecar never runs two GPU commands concurrently."""

    allow_reuse_address = False

    def __init__(
        self,
        socket_path: Path,
        *,
        tool: str,
        input_root: Path,
        scratch_root: Path,
        artifact_root: Path,
        max_timeout_seconds: float,
    ) -> None:
        self.tool = _safe_tool_id(tool)
        self.input_root = input_root.resolve(strict=True)
        self.scratch_root = scratch_root.resolve(strict=True)
        self.artifact_root = artifact_root.resolve(strict=True)
        self.max_timeout_seconds = max_timeout_seconds
        self.runtime_evidence = runtime_evidence(
            self.tool,
            input_root=self.input_root,
            scratch_root=self.scratch_root,
            artifact_root=self.artifact_root,
        )
        super().__init__(str(socket_path), EvalToolRequestHandler)

    def root(self, name: str) -> Path:
        roots = {
            "input": self.input_root,
            "scratch": self.scratch_root,
            "artifact": self.artifact_root,
        }
        try:
            return roots[name]
        except KeyError as error:
            raise PathValidationError(f"unknown cwd root: {name!r}") from error

    def dispatch(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "health":
            positive = self.runtime_evidence.get("positive_control")
            control_passed = (
                isinstance(positive, Mapping) and positive.get("passed") is True
            )
            status = (
                "ready"
                if self.tool
                not in {
                    "triton_fpsan",
                    "gpu_asan",
                    "rocjitsu",
                    "rocjitsu_waitcheck",
                    "rocjitsu_consan",
                    "hip_fpsan",
                    "volta",
                }
                or control_passed
                else "degraded"
            )
            return {
                "status": status,
                "tool": self.tool,
                "pid": os.getpid(),
                "protocol_version": 1,
                "evidence": self.runtime_evidence,
            }
        if method == "execute":
            return self.execute(params)
        if method == "shutdown":
            threading.Thread(target=self.shutdown, daemon=True).start()
            return {"status": "stopping", "tool": self.tool}
        raise RequestValidationError(f"unsupported RPC method: {method!r}")

    def execute(self, params: Mapping[str, Any]) -> dict[str, Any]:
        argv = _argv(params.get("argv"))
        cwd_value = params.get("cwd", {"root": "input", "path": "."})
        if not isinstance(cwd_value, Mapping):
            raise RequestValidationError("cwd must contain root and relative path")
        cwd_root_name = cwd_value.get("root", "input")
        cwd_relative = cwd_value.get("path", ".")
        if not isinstance(cwd_root_name, str):
            raise RequestValidationError("cwd.root must be a string")
        cwd_root = self.root(cwd_root_name)
        cwd = _resolve_below(
            cwd_root,
            cwd_relative,
            field="cwd.path",
            must_exist=cwd_root_name == "input",
            directory=True,
        )
        if cwd_root_name in ("scratch", "artifact"):
            cwd.mkdir(parents=True, exist_ok=True)

        artifact_dir = _resolve_below(
            self.artifact_root,
            params.get("artifact_dir"),
            field="artifact_dir",
            must_exist=False,
            directory=True,
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        # Resolve once more after mkdir so a pre-existing/surprising symlink in
        # the created path cannot change containment between validation and use.
        artifact_dir = _resolve_below(
            self.artifact_root,
            str(artifact_dir.relative_to(self.artifact_root)),
            field="artifact_dir",
            must_exist=True,
            directory=True,
        )
        stdout_path = artifact_dir / "stdout.log"
        stderr_path = artifact_dir / "stderr.log"

        timeout_seconds = _positive_number(
            params.get("timeout_s", 300),
            field="timeout_s",
            maximum=self.max_timeout_seconds,
        )
        stdout_limit = _log_limit(
            params.get("stdout_limit_bytes", DEFAULT_LOG_LIMIT_BYTES),
            field="stdout_limit_bytes",
        )
        stderr_limit = _log_limit(
            params.get("stderr_limit_bytes", DEFAULT_LOG_LIMIT_BYTES),
            field="stderr_limit_bytes",
        )
        term_grace = _nonnegative_number(
            params.get("term_grace_s", DEFAULT_TERM_GRACE_SECONDS),
            field="term_grace_s",
            maximum=60,
        )
        kill_grace = _nonnegative_number(
            params.get("kill_grace_s", DEFAULT_KILL_GRACE_SECONDS),
            field="kill_grace_s",
            maximum=60,
        )
        result = execute_command(
            argv,
            cwd=cwd,
            env=_environment(params.get("env")),
            timeout_seconds=timeout_seconds,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            stdout_limit_bytes=stdout_limit,
            stderr_limit_bytes=stderr_limit,
            term_grace_seconds=term_grace,
            kill_grace_seconds=kill_grace,
            containment=LinuxProcessContainment.capture(fatal_on_failure=True),
        ).to_dict()
        for stream_name in ("stdout", "stderr"):
            stream = result[stream_name]
            assert isinstance(stream, dict)
            stream_path = Path(str(stream["path"])).resolve(strict=False)
            stream["path"] = stream_path.relative_to(self.artifact_root).as_posix()
        return {
            "tool": self.tool,
            "execution": result,
        }


class EvalToolRequestHandler(socketserver.StreamRequestHandler):
    server: EvalToolServer

    def handle(self) -> None:
        raw = self.rfile.readline(MAX_REQUEST_BYTES + 1)
        request_id: Any = None
        if len(raw) > MAX_REQUEST_BYTES:
            self._write_error(request_id, "REQUEST_TOO_LARGE", "request exceeded size limit")
            return
        try:
            request = json.loads(raw)
            if not isinstance(request, dict):
                raise RequestValidationError("request must be an object")
            request_id = request.get("id")
            if not isinstance(request_id, str) or not request_id:
                raise RequestValidationError("request id must be a non-empty string")
            _reject_nonfinite_json(request)
            method = request.get("method")
            params = request.get("params", {})
            if not isinstance(method, str) or not method:
                raise RequestValidationError("method must be a non-empty string")
            if not isinstance(params, Mapping):
                raise RequestValidationError("params must be an object")
            result = self.server.dispatch(method, params)
            self._write({"id": request_id, "ok": True, "result": result})
        except json.JSONDecodeError:
            self._write_error(request_id, "INVALID_JSON", "request was not valid JSON")
        except PathValidationError as error:
            self._write_error(request_id, "INVALID_PATH", str(error))
        except RequestValidationError as error:
            self._write_error(request_id, "INVALID_REQUEST", str(error))
        except Exception as error:
            self._write_error(
                request_id,
                "TOOL_ERROR",
                f"worker execution failed: {type(error).__name__}: {error}",
            )

    def _write_error(self, request_id: Any, code: str, message: str) -> None:
        self._write(
            {
                "id": request_id,
                "ok": False,
                "error": {"code": code, "message": message},
            }
        )

    def _write(self, value: Mapping[str, Any]) -> None:
        payload = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.wfile.write(payload + b"\n")
        self.wfile.flush()


def _prepare_socket_path(socket_path: Path) -> None:
    if not socket_path.is_absolute():
        raise ValueError("--socket must be an absolute path")
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = socket_path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise RuntimeError(f"refusing to replace non-socket path: {socket_path}")
    socket_path.unlink()


def serve(
    *,
    tool: str,
    socket_path: Path,
    input_root: Path,
    scratch_root: Path,
    artifact_root: Path,
    max_timeout_seconds: float,
) -> None:
    enable_child_subreaper()
    _prepare_socket_path(socket_path)
    for root in (input_root, scratch_root, artifact_root):
        root.mkdir(parents=True, exist_ok=True)

    server = EvalToolServer(
        socket_path,
        tool=tool,
        input_root=input_root,
        scratch_root=scratch_root,
        artifact_root=artifact_root,
        max_timeout_seconds=max_timeout_seconds,
    )
    os.chmod(socket_path, 0o600)

    def request_stop(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    previous_term = signal.signal(signal.SIGTERM, request_stop)
    previous_int = signal.signal(signal.SIGINT, request_stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
        try:
            mode = socket_path.lstat().st_mode
            if stat.S_ISSOCK(mode):
                socket_path.unlink()
        except FileNotFoundError:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one isolated evaluation-tool worker")
    parser.add_argument("--tool", required=True)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--scratch-root", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument(
        "--max-timeout-s",
        type=float,
        default=float(MAX_TOOL_TIMEOUT_SECONDS),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        not math.isfinite(args.max_timeout_s)
        or args.max_timeout_s <= 0
        or args.max_timeout_s > MAX_TOOL_TIMEOUT_SECONDS
    ):
        raise SystemExit(
            f"--max-timeout-s must be in (0, {MAX_TOOL_TIMEOUT_SECONDS}]"
        )
    serve(
        tool=args.tool,
        socket_path=args.socket,
        input_root=args.input_root,
        scratch_root=args.scratch_root,
        artifact_root=args.artifact_root,
        max_timeout_seconds=args.max_timeout_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
