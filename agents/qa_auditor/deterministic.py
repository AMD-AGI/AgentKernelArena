# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Deterministic QA checks over a materialized task and its captured evidence.

Every check here is reproducible from the task package, the framework's
initial-validation evidence and the GPU control suite. None of them consult a
model. Their findings are the auditor's blocking evidence.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from .rubric import (BLOCKING, MIN_BASELINE_CASE_MS, MIN_SINGLE_CALL_CASE_MS, MULTI_GPU_EVALUATION_BUDGET_S,
                     WARNING, check)

PRODUCTION_PACKAGES = frozenset({
    "aiter", "vllm", "sglang", "sgl_kernel", "flash_attn", "flashinfer", "xformers", "deep_gemm",
    "transformer_engine", "apex", "triton_kernels", "lightllm", "tensorrt_llm", "fbgemm_gpu", "mamba_ssm",
    "causal_conv1d", "fla", "liger_kernel", "unsloth", "bitsandbytes", "torchao", "composable_kernel", "ck",
    "hipblaslt", "rocblas",
})
FORBIDDEN_MODULES = frozenset({
    "subprocess", "socket", "urllib", "requests", "http", "ctypes", "importlib", "multiprocessing",
    "threading", "asyncio", "pickle", "shelve", "tempfile", "shutil", "glob", "pathlib", "os", "sys",
})
REFERENCE_MODULES = frozenset({"torch", "math", "typing", "functools", "itertools", "operator",
                               "dataclasses", "__future__", "collections", "numbers", "enum"})
LOCAL_PATH = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\)[^\s\"'`)]*")
ABSOLUTE_PATH = re.compile(r"""["'](/(?:sgl-workspace|opt|usr|root|home|workspace|tmp|shared_nfs|data|mnt)\b[^"']*)["']""")
HIP_FORBIDDEN_INCLUDE = re.compile(r'#\s*include\s*[<"]((?:rocblas|hipblas|hipblaslt|miopen|ck|composable_kernel|'
                                   r'rocwmma|rccl|aiter)[^>"]*)[>"]')
MOVING_REVISIONS = frozenset({"main", "master", "head", "latest", "todo", "unknown", "n/a", "none", "tbd"})


@dataclass
class Finding:
    check_id: str
    detail: str
    evidence: dict = field(default_factory=dict)
    severity: str | None = None

    def to_mapping(self) -> dict:
        definition = check(self.check_id)
        return {"id": self.check_id, "severity": self.severity or definition.severity,
                "title": definition.title, "detail": self.detail, "evidence": self.evidence,
                "fix": definition.fix}


def _python_imports(path: Path) -> list[tuple[str, int]]:
    """Imported modules, plus dynamic imports and process/FFI modules reached as attributes (``torch.ctypes``)."""
    from src.tools.arena_eval.audit import REEXPORTED_MODULES

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            found.append((node.module, node.lineno))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
                "__import__", "eval", "exec", "compile", "open"):
            found.append((f"<{node.func.id}()>", node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr in ("ops", "_C") and isinstance(node.value, ast.Name) \
                and node.value.id == "torch":
            found.append((f"torch.{node.attr}", node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr in REEXPORTED_MODULES:
            found.append((f"<{ast.unparse(node)}>", node.lineno))
    return found


def _task_python_files(workspace: Path) -> list[Path]:
    files = []
    for path in sorted(workspace.rglob("*.py")):
        relative = path.relative_to(workspace)
        if relative.parts[0] in ("_aka_eval", "solution") or "__pycache__" in relative.parts or _is_os_junk(path):
            continue
        files.append(path)
    return files


def _is_os_junk(path: Path) -> bool:
    """macOS metadata written by archive tools: AppleDouble ``._*`` forks and ``.DS_Store``."""
    return path.name.startswith("._") or path.name == ".DS_Store"


def _declared_code_objects(workspace: Path) -> dict:
    try:
        raw = yaml.safe_load((workspace / "task.yaml").read_text(encoding="utf-8")) or {}
        declared = raw["baseline"]["provenance"].get("code_objects") or {}
    except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return {}
    return declared if isinstance(declared, dict) else {}


def check_package(workspace: Path, findings: list[Finding]) -> None:
    for path in sorted(workspace.rglob("*")):
        relative = path.relative_to(workspace)
        if relative.parts[0] not in ("_aka_eval", "solution") and _is_os_junk(path):
            findings.append(Finding("QA-PACKAGE", f"{relative.as_posix()} is operating-system metadata; delete it",
                                    {"path": relative.as_posix()}))
    for path in _task_python_files(workspace):
        relative = path.relative_to(workspace).as_posix()
        try:
            imports = _python_imports(path)
        except SyntaxError as exc:
            findings.append(Finding("QA-PACKAGE", f"{relative} does not parse: {exc}"))
            continue
        for module, line in imports:
            top = module.split(".")[0]
            if top in PRODUCTION_PACKAGES:
                findings.append(Finding("QA-PACKAGE", f"{relative}:{line} imports {module}; vendor the code instead",
                                        {"path": relative, "line": line}))
            elif top in FORBIDDEN_MODULES or module.startswith("<") or module in ("torch.ops", "torch._C"):
                findings.append(Finding("QA-PACKAGE", f"{relative}:{line} uses {module}",
                                        {"path": relative, "line": line}))
        text = path.read_text(encoding="utf-8")
        for match in ABSOLUTE_PATH.finditer(text):
            findings.append(Finding("QA-PACKAGE", f"{relative} names the absolute path {match.group(1)}",
                                    {"path": relative}))
    for path in sorted(workspace.rglob("*")):
        relative = path.relative_to(workspace)
        if (not path.is_file() or relative.parts[0] in ("_aka_eval", "solution") or relative.as_posix() == "config.yaml"
                or path.suffix not in (".py", ".md", ".yaml", ".yml", ".json", ".hip", ".h", ".hpp", ".cuh", ".txt")):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in LOCAL_PATH.finditer(text):
            findings.append(Finding("QA-PACKAGE", f"{relative.as_posix()} names a local filesystem path "
                                    f"{match.group(0)!r}; describe sources by their public project and path",
                                    {"path": relative.as_posix()}))
            break
    declared = _declared_code_objects(workspace)
    for path in sorted((workspace / "baseline").rglob("*")):
        if path.suffix in (".hip", ".h", ".hpp", ".cuh", ".cpp", ".cu", ".inc"):
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in HIP_FORBIDDEN_INCLUDE.finditer(text):
                findings.append(Finding("QA-PACKAGE", f"{path.relative_to(workspace)} includes {match.group(1)}; "
                                        "library kernels must be rewritten as task code"))
        elif path.is_file() and path.suffix in (".so", ".co", ".hsaco", ".o", ".a", ".bin"):
            relative = path.relative_to(workspace).as_posix()
            if path.suffix == ".co" and declared.get(relative) == hashlib.sha256(path.read_bytes()).hexdigest():
                continue    # a vendored code object of an asm baseline, pinned by SHA256
            findings.append(Finding("QA-PACKAGE", f"{relative} is a binary; baselines are source, except "
                                    "code objects an asm baseline declares in baseline.provenance.code_objects"))


def check_reference(workspace: Path, contract_raw: dict, findings: list[Finding]) -> None:
    reference = workspace / contract_raw["reference"]["file"]
    local = {p.stem for p in workspace.glob("*.py")}
    try:
        imports = _python_imports(reference)
    except (OSError, SyntaxError) as exc:
        findings.append(Finding("QA-REFERENCE", f"Cannot read the reference: {exc}"))
        return
    for module, line in imports:
        top = module.split(".")[0]
        if top in local and top != reference.stem:
            continue
        if top not in REFERENCE_MODULES or module.startswith("torch.ops") or module.startswith("<"):
            findings.append(Finding("QA-REFERENCE", f"reference imports {module} (line {line}); use PyTorch only",
                                    {"line": line}))


def check_provenance(workspace: Path, contract_raw: dict, findings: list[Finding]) -> None:
    from src.task_contract import PYTORCH_BASELINE_DIR

    for block, root in (("baseline", "baseline"), ("pytorch_baseline", PYTORCH_BASELINE_DIR)):
        if block not in contract_raw:
            continue
        prefix = "" if block == "baseline" else f"{block} "
        provenance = contract_raw[block]["provenance"]
        revision = str(provenance["revision"]).strip()
        if revision.lower() in MOVING_REVISIONS:
            findings.append(Finding("QA-PROVENANCE", f"{prefix}revision {revision!r} is not a fixed commit or release"))
        for key in ("source", "license"):
            if str(provenance[key]).strip().lower() in MOVING_REVISIONS:
                findings.append(Finding("QA-PROVENANCE", f"{prefix}provenance.{key} is a placeholder"))
        license_name = str(provenance["license"]).strip()
        has_license = any((workspace / root).glob("LICENSE*"))
        if license_name not in ("Apache-2.0", "task-original") and not has_license:
            findings.append(Finding("QA-PROVENANCE", f"{license_name} {block} code needs {root}/LICENSE"))


# Eager PyTorch only: these compile, register or build kernels outside PyTorch's own operators.
NON_EAGER_TORCH = ("torch.compile", "torch._dynamo", "torch._inductor", "torch.library",
                   "torch.utils.cpp_extension", "torch.ops", "torch._C")


def check_pytorch_baselines(workspace: Path, contract_raw: dict, findings: list[Finding]) -> None:
    """A PyTorch implementation, as the baseline or timed beside it, uses eager PyTorch and the standard library."""
    from src.task_contract import BASELINE_DIR, PYTORCH_BASELINE_DIR

    roots = [PYTORCH_BASELINE_DIR] if "pytorch_baseline" in contract_raw else []
    if contract_raw["baseline"]["language"] == "pytorch":
        roots.append(BASELINE_DIR)
    for root in roots:
        for path in sorted((workspace / root).rglob("*")):
            relative = path.relative_to(workspace).as_posix()
            if not path.is_file() or "__pycache__" in path.parts or _is_os_junk(path):
                continue
            if path.suffix != ".py":
                if path.suffix != ".md" and not path.name.startswith("LICENSE"):
                    findings.append(Finding("QA-PYTORCH-BASELINE", f"{relative} is not Python source",
                                            {"path": relative}))
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                imports = _python_imports(path)
            except (SyntaxError, UnicodeDecodeError) as exc:
                findings.append(Finding("QA-PYTORCH-BASELINE", f"{relative} does not parse: {exc}"))
                continue
            used = [(module, line) for module, line in imports
                    if module.split(".")[0] not in REFERENCE_MODULES or module.startswith(("<",) + NON_EAGER_TORCH)]
            used += [(f"torch.{node.attr}", node.lineno) for node in ast.walk(tree)
                     if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                     and node.value.id == "torch" and f"torch.{node.attr}" in NON_EAGER_TORCH
                     and node.attr not in ("ops", "_C")]
            for module, line in used:
                findings.append(Finding("QA-PYTORCH-BASELINE", f"{relative}:{line} uses {module}",
                                        {"path": relative, "line": line}))


def _actions(context: dict, role: str, action: str) -> list[dict]:
    rows = []
    for record in context.get("actions", []):
        result = record.get("result") or {}
        if result.get("role") == role and result.get("action") == action:
            rows.append(record)
    return rows


def timing_rule(contract_raw: dict | None) -> tuple[str, float]:
    """(benchmark_method, floor in ms) that QA-TIMING-METHOD and QA-TIMING-FLOOR require of a task.

    A single-GPU task is timed with amortized cold-cache timing; a multi-GPU task keeps the synchronized
    single-call cold-cache timing of its ranks and that method's 10 us floor.
    """
    from src.measurement import AMORTIZED_COLD_CACHE_METHOD, COLD_CACHE_METHOD

    if contract_raw is not None and "distributed" in contract_raw:
        return COLD_CACHE_METHOD, MIN_SINGLE_CALL_CASE_MS
    return AMORTIZED_COLD_CACHE_METHOD, MIN_BASELINE_CASE_MS


def single_call_ms(row: dict):
    """A case's single-call cold-cache time: the amortized method records it as single_call_cold_ms.

    The production-range span exemption is evidenced and checked in single-call time with a 10 us floor.
    """
    from src.measurement import AMORTIZED_COLD_CACHE_METHOD

    if row.get("benchmark_method") == AMORTIZED_COLD_CACHE_METHOD:
        return (row.get("metadata") or {}).get("single_call_cold_ms")
    return row.get("execution_time_ms")


# The evaluator's metrics write a non-finite value (an SQNR of -inf, an infinite peak) as exactly 1e300
# (src/tools/arena_eval/compare.py, evaluate.py).
NONFINITE_SENTINEL = 1e300
# The whole user-info part of a URL authority: user:password@, token@ or token:@.
_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@?#]+@")
# Any query string with a key=value pair, of an absolute URL or of a bare request target
# (GET /weights?X-Amz-Signature=...): it can carry a signature or an access token.
_QUERY = re.compile(r"\?[^\s#?\"'=]*=[^\s#\"']*")
# Authorization, Proxy-Authorization and Cookie header values, whatever their scheme, also as a quoted
# JSON or Python key ({'Cookie': ...}) or a quoted name in a header pair (('Cookie', ...)). Where such a
# value ends is ambiguous (continuation lines,
# pretty-printed structures), so everything after the key is cleared.
_AUTH_HEADER = re.compile(r"(?i)\b((?:proxy-)?authorization|(?:set-)?cookie)([\"']?\s*[:=]\s*|[\"']\s*,\s*)[\s\S]*")
# A command-line flag that names a credential and its argument (--api-key VALUE, --hf-token=VALUE).
_SECRET_FLAG = re.compile(r"(?i)(?<![\w-])(--?[\w-]*(?:secret|password|passwd|credential|signature|token\b|"
                          r"(?:api|access|private|auth)[_-]?key)[\w-]*)(\s+|=)[\s\S]*")
_BASIC = re.compile(r"(?i)\b(Basic|Digest|Token)\s+[A-Za-z0-9+/=._~-]{8,}")
# key=value or key: value whose key names a credential (access_token=..., api_key: ..., SecretAccessKey=...),
# bare or quoted as in JSON and Python reprs, or a quoted key in a pair ('api_key', ...). A serialized
# value's end is ambiguous (bytes literals,
# escaped quotes, multi-line lists), so everything after such a key is cleared.
_SECRET_PAIR = re.compile(r"(?i)\b([\w.-]*(?:secret|password|passwd|credential|signature|(?:api|access|private|auth)"
                          r"[_-]?key)[\w.-]*|[\w.-]*token\b)"
                          r"([\"']?\s*[=:]\s*|[\"']\s*,\s*)[\s\S]*")


def _redact(text: str) -> str:
    """Remove credentials from command diagnostics before they enter the report and the review prompt:
    values of secret environment variables, authorization and cookie headers of any scheme, URL
    user-info, query strings and key=value pairs whose key names a credential. Over-redacting a
    diagnostic costs little; leaking a credential does not."""
    from agents.stream_log import _BEARER, _SECRET_ENV

    for value in sorted({value for key, value in os.environ.items() if _SECRET_ENV.search(key)
                         and isinstance(value, str) and len(value) >= 6}, key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    text = _AUTH_HEADER.sub(r"\1\2[REDACTED]", text)
    text = _SECRET_FLAG.sub(r"\1\2[REDACTED]", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _BASIC.sub(r"\1 [REDACTED]", text)
    text = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", text)
    text = _QUERY.sub("?[REDACTED]", text)
    return _SECRET_PAIR.sub(r"\1\2[REDACTED]", text)


def _clean(value, limit: int | None) -> str:
    """A command-derived string for the report: redacted first, then cut, so a cut never splits a
    credential out of reach of the redaction."""
    return _redact(str(value))[:limit]


def _output_note(name: str, metric: dict) -> str:
    """An output's bound and the diagnostics that can fail it: non-finite and out-of-bound elements, the
    violation fraction and peak, a systematic bias (bias z score) or the SQNR."""
    parts = [str(metric["bound"])] if isinstance(metric.get("bound"), str) else []
    for key in ("nonfinite_mismatches", "mismatched_elements", "violation_fraction", "peak_bound_multiple",
                "bias_z_score", "sqnr_db"):
        value = metric.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and (value or key == "sqnr_db"):
            if value == NONFINITE_SENTINEL:
                parts.append(f"{key} non-finite")
            else:
                parts.append(f"{key} {value:.4g}" if isinstance(value, float) else f"{key} {value}")
    return f"{name} ({', '.join(parts)})" if parts else name


def _failed_outputs(outputs) -> str:
    if not isinstance(outputs, dict):
        return ""
    return "; ".join(_output_note(name, metric) for name, metric in outputs.items()
                     if isinstance(metric, dict) and metric.get("passed") is False)


def _rank(rank) -> str:
    return "" if rank is None else f"rank {rank} "


def _records(value) -> list:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _measured_failures(value) -> list[tuple]:
    """(rank, record) pairs of measured_output_failures: a list, or a multi-GPU dict keyed by rank."""
    if isinstance(value, dict):
        return [(rank, item) for rank, items in value.items() for item in _records(items)]
    return [(None, item) for item in _records(value)]


def _failed_call(row: dict) -> str:
    """A failing correctness call (single-GPU, or per rank): its seed and what failed. For an
    input_mutation failure, the call that modified an input, which need not be the first failing one."""
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    if isinstance(metrics.get("calls"), list):
        per_rank = [(None, metrics)]
    else:
        per_rank = [(rank, item) for rank, item in enumerate(_records(metrics.get("ranks")))]
    calls = [(rank, call) for rank, rank_metrics in per_rank for call in _records(rank_metrics.get("calls"))]
    if row.get("failure_kind") == "input_mutation":
        calls = sorted(calls, key=lambda pair: not pair[1].get("modified_inputs"))
    for rank, call in calls:
        failed = _failed_outputs(call.get("outputs"))
        failed = f"{failed} failed" if failed else ""
        if call.get("modified_inputs"):
            failed = "; ".join(filter(None, [failed, f"modified inputs {call['modified_inputs']}"]))
        if failed:
            return f"{_rank(rank)}seed {call.get('seed')}: {failed}"
    return ""


def _failure_note(row: dict) -> str:
    """Why a case failed, from the evaluator's structured records only: the control or consistency
    message, or the outputs that failed in the measured samples or the checked calls, with their sample,
    call, draw, seed or rank. Free-form error text (an exception, a runner's reason) is not copied: it can
    carry credentials, and every consumer of the report would have to filter it. It stays in the task
    session's action records."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    records = _measured_failures(metadata.get("measured_output_failures"))
    # A control or consistency record decides the failure kind wherever it sits among the records.
    for key in ("control", "consistency"):
        for rank, item in records:
            if item.get(key):
                return f"{_rank(rank)}{item[key]}"
    if records:
        rank, first = records[0]
        where = _rank(rank) + (f"sample {first['sample']}" if "sample" in first else "a measured call")
        # The amortized method gives each call of a sample a draw by a fresh permutation: name both.
        where += "".join(f", {key} {first[key]}" for key in ("call", "draw") if key in first)
        if first.get("stage"):
            where += f" ({first['stage']})"
        failed = _failed_outputs(first.get("outputs")) or "outputs"
        # One record per failing call (at most three per rank are kept), so several records can come
        # from one sample; a multi-GPU sample is one synchronized replay, whichever ranks failed it.
        samples = len({repr(item.get("sample")) for _, item in records})
        ranks = sorted({str(rank) for rank, _ in records if rank is not None})
        across = f" on ranks {', '.join(ranks)}" if len(ranks) > 1 else ""
        return f"{where}: {failed} failed ({len(records)} failure record(s) kept, from {samples} sample(s){across})"
    note = _failed_call(row)
    if isinstance(metadata.get("ranks_disagree"), list) and metadata["ranks_disagree"]:
        note = "; ".join(filter(None, [note, f"ranks disagree: {metadata['ranks_disagree'][:2]}"]))
    if not note and metadata.get("failed_ranks"):
        note = f"ranks {metadata['failed_ranks']} failed"
    return note


def _pytorch_baseline_failures(context: dict) -> list[str]:
    """The baseline cases on which the PyTorch baseline failed its check (``metrics.pytorch_baseline``) or its
    timing (``metadata.pytorch_baseline_failure``), with why. Neither fails the baseline's case."""
    notes = []
    for action, source, key in (("correctness", "metrics", "pytorch_baseline"),
                                ("performance", "metadata", "pytorch_baseline_failure")):
        for record in _actions(context, "baseline", action):
            for row in _records(record["result"].get("cases")):
                secondary = (row.get(source) if isinstance(row.get(source), dict) else {}).get(key)
                if not isinstance(secondary, dict) or secondary.get("passed"):
                    continue
                kind = secondary.get("failure_kind") or "numerical_mismatch"
                detail = _failure_note({"failure_kind": kind, source: secondary})
                notes.append(f"{action} {row.get('test_case_id')}: {kind}" + (f" ({detail})" if detail else ""))
    return notes


def _failure_category(result: dict) -> str | None:
    """A serving runner's failure category: on its own report, or under each command's metadata once
    the framework merged the action's commands."""
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    for value in [metadata.get("failure_category")] + [c.get("failure_category")
                                                         for c in _records(metadata.get("commands"))]:
        if isinstance(value, str) and value:
            return value
    return None


def _reported_result(record: dict, context: dict) -> dict | None:
    """The failed result a command reported, when the framework rejected the action's evidence only
    against the manifest (a multi-GPU failure without the manifest's cases, a serving failure before its
    case row existed). The command's output must still pass the framework's own parser for this role,
    action and exit code; otherwise there is no result to attribute."""
    from src.measurement import measurement_kind
    from src.task_protocol import TaskProtocolError, merge_command_results, parse_command_result

    commands = _records(record.get("commands"))
    if not commands:
        return None
    try:
        # Every command, merged as the framework merges them: a merge failure (a duplicate case across
        # commands) is a protocol error, not the manifest check, and keeps invalid_evidence.
        result = merge_command_results([
            parse_command_result(str(command.get("stdout") or ""), role=record.get("role"),
                                 action=record.get("action"), returncode=int(command.get("returncode")),
                                 measurement=measurement_kind(context.get("task_config") or {}))
            for command in commands])
    except (TaskProtocolError, TypeError, ValueError):
        return None
    return result.to_mapping() if not result.passed else None


def _current_attempt(actions: list) -> list:
    """The action records of the latest initial validation: a resumed session starts again at
    task.validate-task, and the records of an interrupted attempt stay in the state directory."""
    records = _records(actions)
    start = 0
    for index, record in enumerate(records):
        result = record.get("result") if isinstance(record.get("result"), dict) else record
        if (result.get("role"), result.get("action")) == ("task", "validate-task"):
            start = index
    return records[start:]


def initial_failures(context: dict, limit: int = 8) -> list[dict]:
    """The first ``limit`` failed cases, or failed actions, of initial validation (see _all_initial_failures)."""
    return _all_initial_failures(context)[:limit]


# Failure kinds the evaluator, the framework and the serving runner emit. A kind is a string in a command
# report, so any other value is reported as other_failure rather than copied.
KNOWN_FAILURE_KINDS = frozenset({
    "numerical_mismatch", "unverifiable_measurement", "execution_error", "input_mutation", "policy_violation",
    "harness_tampering", "performance_error", "compile_error", "environment", "unimplemented", "unsupported",
    "usage", "task_error", "out_of_bounds", "unanalyzable", "unconfirmed", "mixed",
    "action_deadline", "invalid_evidence", "action_not_started", "action_error",
    "model_quality", "model_numerical", "infrastructure", "task_or_runtime_error",
})


def _known_kind(kind) -> str:
    return kind if isinstance(kind, str) and kind in KNOWN_FAILURE_KINDS else "other_failure"


def _case_label(case: str) -> str:
    """A case ID as the report shows it: whole when short, else a prefix and a digest of the whole ID."""
    return case if len(case) <= 120 else f"{case[:96]}...#{hashlib.sha256(case.encode()).hexdigest()[:10]}"


def _action_error_kind(error: str, rejected: bool) -> str:
    """A stable name for why an action produced no usable result (src/task_execution.py's messages)."""
    if rejected:
        return "invalid_evidence"
    if "action deadline" in error:
        return "action_deadline"
    if error.startswith("Cannot execute"):
        return "action_not_started"
    return "action_error"


def _all_initial_failures(context: dict) -> list[dict]:
    """The failed cases, or failed actions, of initial validation, read from the captured action records.

    A report that stops at QA-INITIAL carries no control evidence, so this is where it says which kind
    of failure stopped the task: a numerical mismatch, an unverifiable measurement or an execution error.
    A failed baseline correctness action that the diagnostic policy accepted did not stop the task and
    is left out. Every command-derived string is redacted before it is cut.
    """
    diagnostic = (context.get("initial_validation") or {}).get("baseline_diagnostic")
    failed = []
    for record in _current_attempt(context.get("actions", [])):
        result = record.get("result")
        if not isinstance(result, dict):
            if record.get("execution_error"):
                error = str(record["execution_error"])
                # Only an evidence-validation error leaves a command report worth promoting; a deadline
                # that expired after a valid report stays an action error.
                rejected = error.startswith(f"Invalid {record.get('role')}.{record.get('action')} evidence:")
                reported = _reported_result(record, context) if rejected else None
                # The command's own kind, when the framework rejected an otherwise valid report.
                kind = reported and (reported.get("failure_kind") or _failure_category(reported))
                failed.append({"role": record.get("role"), "action": record.get("action"),
                               "failure_kind": kind or _action_error_kind(error, rejected), "reason": ""})
            continue
        if result.get("status") != "FAIL":
            continue
        if diagnostic and (result.get("role"), result.get("action")) == ("baseline", "correctness"):
            continue
        fallback_kind = _failure_category(result) or result.get("failure_kind")
        rows = [row for row in _records(result.get("cases")) if row.get("status") == "FAIL"]
        for row in rows:
            try:
                note = _failure_note(row)
            except Exception:  # noqa: BLE001 - a diagnostic of an unfamiliar row shape must not abort the audit
                note = ""
            failed.append({"role": result.get("role"), "action": result.get("action"),
                           "case": row.get("test_case_id"), "failure_kind": row.get("failure_kind") or fallback_kind,
                           "reason": note})
        if not rows:
            failed.append({"role": result.get("role"), "action": result.get("action"),
                           "failure_kind": fallback_kind, "reason": ""})
    for item in failed:
        item["failure_kind"] = _known_kind(item["failure_kind"])
        # Case IDs stay whole here: the detail's digest of a long list must tell different IDs apart.
        for key, width in (("role", 40), ("action", 40), ("case", None), ("reason", 300)):
            if item.get(key) is not None:
                item[key] = _clean(item[key], width)
    return failed


INITIAL_EVIDENCE_LIMIT = 8


def _initial_detail(failed: list[dict]) -> str:
    """Every failed case's role, action and failure kind, grouped, and nothing that changes when the same
    cases fail again for the same reasons: the quality loop keys its repair findings on the detail. The
    framework's error text, the reasons and their samples, draws, times or free-memory figures are
    evidence. A list too long to show keeps a digest of the whole set, so different sets keep different
    keys."""
    groups: dict[tuple, list] = {}
    for item in failed:
        groups.setdefault((str(item["role"]), str(item["action"]), item["failure_kind"]), []).append(item.get("case"))
    parts = []
    # Sorted: an action may report its failed cases in any order.
    for (role, action, kind), cases in sorted(groups.items()):
        named = sorted(_case_label(case) if case else "(action)" for case in cases)
        parts.append(f"{role} {action} {kind}" + ("" if named == ["(action)"] else f": {', '.join(named)}"))
    detail = f"Initial validation failed ({len(failed)}): " + "; ".join(parts)
    suffix = " (reasons under evidence.failed)"
    if len(detail) + len(suffix) > 2000:
        identity = hashlib.sha256(json.dumps(sorted(map(str, ((i["role"], i["action"], i["failure_kind"],
                                                               i.get("case")) for i in failed)))).encode())
        detail = f"{detail[:1900]} ... (set {identity.hexdigest()[:12]})"
    return detail + suffix


def check_initial(context: dict, contract_raw: dict | None, findings: list[Finding]) -> None:
    initial = context.get("initial_validation") or {}
    if not initial.get("accepted"):
        errors = [_clean(e, 600) for e in (initial.get("errors") or ["initial validation was not accepted"])[:3]]
        try:
            failed = _all_initial_failures(context)
        except Exception:  # noqa: BLE001 - the finding blocks either way; its detail is diagnostic only
            failed = []
        if not failed:
            findings.append(Finding("QA-INITIAL", "; ".join(errors)[:2000]))
            return
        shown = [{**item, "case": _case_label(item["case"])} if item.get("case") else item
                 for item in failed[:INITIAL_EVIDENCE_LIMIT]]
        findings.append(Finding("QA-INITIAL", _initial_detail(failed), {"failed": shown, "errors": errors}))
        return
    if contract_raw is None:
        return
    from src.task_contract import TARGET_LANGUAGES

    if contract_raw["baseline"]["language"] in TARGET_LANGUAGES:
        if initial.get("candidate_checks") != "PASS":
            findings.append(Finding("QA-POSITIVE", f"candidate checks: {initial.get('candidate_checks')}"))
    else:
        findings.append(Finding("QA-POSITIVE-UNAVAILABLE",
                                f"baseline language {contract_raw['baseline']['language']}"))
    if "pytorch_baseline" in contract_raw and (failed := _pytorch_baseline_failures(context)):
        findings.append(Finding("QA-PYTORCH-BASELINE", f"the PyTorch baseline failed {len(failed)} baseline "
                                f"case(s): {'; '.join(failed[:4])}"[:2000], {"failed": failed[:INITIAL_EVIDENCE_LIMIT]}))
    expected_method, floor_ms = timing_rule(contract_raw)
    for role in ("baseline", "candidate"):
        for record in _actions(context, role, "performance"):
            for case in record["result"].get("cases", []):
                method = case.get("benchmark_method")
                if method != expected_method:
                    findings.append(Finding("QA-TIMING-METHOD", f"{role} {case.get('test_case_id')}: {method}"))
                if (role == "baseline" and "pytorch_baseline" in contract_raw
                        and "pytorch_baseline_failure" not in (case.get("metadata") or {})):
                    # The PyTorch baseline is timed beside the baseline with the same method (a failed timing
                    # is QA-PYTORCH-BASELINE's).
                    secondary = (case.get("metadata") or {}).get("pytorch_baseline") or {}
                    if secondary.get("benchmark_method") != expected_method:
                        findings.append(Finding("QA-TIMING-METHOD", f"pytorch_baseline {case.get('test_case_id')}: "
                                                f"{secondary.get('benchmark_method')}"))
                if role == "baseline" and (case.get("metadata") or {}).get("reference_control_undetected_calls"):
                    findings.append(Finding(
                        "QA-TIMING-CONTROL", f"{case.get('test_case_id')}: "
                        f"{case['metadata']['reference_control_undetected_calls']} timed calls without the "
                        "operator passed the output checks"))
                if role == "baseline":
                    time_ms = case.get("execution_time_ms")
                    if not isinstance(time_ms, (int, float)) or time_ms < floor_ms:
                        findings.append(Finding(
                            "QA-TIMING-FLOOR", f"{case.get('test_case_id')}: baseline {time_ms} ms < "
                            f"{floor_ms} ms", {"case": case.get("test_case_id"), "ms": time_ms}))


def check_evaluation_budget(context: dict, contract_raw: dict | None, findings: list[Finding]) -> None:
    """A multi-GPU task's final evaluation, estimated from the audit's own timed actions, fits its budget.

    The final evaluation compiles and checks each role once and measures performance twice per role
    (baseline, candidate, baseline, candidate); the audit ran each action once, so performance counts twice.
    A role the audit did not run (a baseline language that is not a target language) counts as the baseline.
    """
    if contract_raw is None or "distributed" not in contract_raw:
        return

    def elapsed(role: str, action: str) -> float | None:
        records = _actions(context, role, action)
        if not records:
            return None
        return sum(float(command.get("elapsed_s") or 0.0) for record in records
                   for command in record.get("commands", []))

    parts = {}
    for role in ("baseline", "candidate"):
        for action, rounds in (("compile", 1), ("correctness", 1), ("performance", 2)):
            seconds = elapsed(role, action)
            if seconds is None:
                seconds = elapsed("baseline", action)
            if seconds is not None:
                parts[f"{role} {action}"] = rounds * seconds
    total = sum(parts.values())
    if total > MULTI_GPU_EVALUATION_BUDGET_S:
        findings.append(Finding(
            "QA-EVAL-BUDGET",
            f"the evaluation is estimated at {total:.0f} s from this audit's actions, over the "
            f"{MULTI_GPU_EVALUATION_BUDGET_S:.0f} s budget of a multi-GPU task",
            {"estimated_s": round(total, 1), "parts_s": {k: round(v, 1) for k, v in parts.items()}}))


def check_span_exemption(span: dict | None, workloads: dict, context: dict, findings: list[Finding]) -> None:
    """Report a production-range span exemption, and check its perf range against the measured baseline.

    The exemption never relaxes QA-TIMING-FLOOR, which check_initial applies to every performance case.
    Here the evidence's own claim is checked, in single-call time as the evidence states it: each
    perf_min/perf_max endpoint case was measured and takes the baseline at least 10 us.
    """
    if not span:
        return
    ranges = "; ".join(f"{name} observed {b['observed_min']}..{b['observed_max']}, perf {b['perf_min']}.."
                       f"{b['perf_max']} ({b['perf_frequency']:.0%} of observed calls)"
                       for name, b in span["axes"].items())
    findings.append(Finding(
        "QA-SPAN-EXEMPTION",
        f"performance cases span {span['perf_span']:.3g}x under the production_range exemption: {ranges}; "
        f"evidence {span['evidence']}: {span['source']} ({span['method']})",
        {"evidence": span["evidence"], "source": span["source"], "method": span["method"],
         "perf_span": span["perf_span"], "observed_span": span["observed_span"], "axes": span["axes"]}))
    measured = {}
    for record in _actions(context, "baseline", "performance"):
        for case in record["result"].get("cases", []):
            measured[case.get("test_case_id")] = single_call_ms(case)
    if not measured:
        return  # no baseline timing: QA-INITIAL already fails the audit
    performance = [case for case in workloads["cases"] if "performance" in case["checks"]]
    for name, bounds in span["axes"].items():
        for key in ("perf_min", "perf_max"):
            for case in (c for c in performance if c["axes"][name] == bounds[key]):
                time_ms = measured.get(case["id"])
                if not isinstance(time_ms, (int, float)) or time_ms < MIN_SINGLE_CALL_CASE_MS:
                    findings.append(Finding(
                        "QA-SPAN-EVIDENCE",
                        f"the evidence puts {name}={bounds[key]} ({key}) in the >= 10 us range, but the baseline "
                        f"measured {time_ms} ms on {case['id']}",
                        {"axis": name, "endpoint": key, "case": case["id"], "ms": time_ms}))


def span_probe_cases(span: dict | None, workloads: dict) -> list[dict]:
    """One baseline probe per narrowed perf endpoint: an endpoint performance case with that axis moved to the
    nearest observed value outside the perf range (the evidence's own probe)."""
    if not span:
        return []
    performance = [case for case in workloads["cases"] if "performance" in case["checks"]]
    probes = []
    for name, bounds in span["axes"].items():
        for endpoint, key in (("perf_min", "probe_below"), ("perf_max", "probe_above")):
            value = bounds.get(key)
            if value is None:
                continue
            base = next(case for case in performance if case["axes"][name] == bounds[endpoint])
            probes.append({"id": f"span_probe_{name}_{endpoint}", "axes": {**base["axes"], name: value},
                           "scalars": dict(base.get("scalars", {})), "axis": name, "endpoint": endpoint,
                           "value": value, "endpoint_case": base["id"]})
    return probes


def _time_baseline_cases(workspace: Path, probes: list[dict], timeout_s: int) -> dict:
    """Baseline cold-cache times (ms) of extra cases, in a scratch copy of the workspace whose contract lists only
    them; the task's own workspace and contract are not changed."""
    from src.task_contract import case_seeds

    with tempfile.TemporaryDirectory(prefix="qa-span-probe-") as scratch:
        copy = Path(scratch) / "workspace"
        shutil.copytree(workspace, copy, symlinks=True,
                        ignore=shutil.ignore_patterns("build", "__pycache__", ".task-sessions"))
        path = copy / "_aka_eval" / "contract.json"
        contract = json.loads(path.read_text(encoding="utf-8"))
        contract["cases"] = [{"id": probe["id"], "axes": probe["axes"], "scalars": probe["scalars"],
                              "checks": ["correctness", "performance"],
                              "seeds": case_seeds(contract["task_id"], probe["id"])} for probe in probes]
        path.write_text(json.dumps(contract, indent=1), encoding="utf-8")
        env = {key: value for key, value in os.environ.items() if not key.startswith("ARENA_")}
        env.update(ARENA_EVAL_PHASE="task_validation", PYTHONDONTWRITEBYTECODE="1")
        python = os.environ.get("AGENT_KERNEL_ARENA_PYTHON") or sys.executable
        try:
            process = subprocess.run([python, "-B", "-m", "_aka_eval.evaluate", "baseline", "performance"],
                                     cwd=copy, env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"error": f"the span probes exceeded {timeout_s}s"}
    lines = [line for line in process.stdout.splitlines() if line.startswith("ARENA_EVAL_RESULT=")]
    if not lines:
        return {"error": f"no evaluator result (exit {process.returncode}): {process.stderr[-1000:]}"}
    report = json.loads(lines[-1].split("=", 1)[1])
    times = {row["test_case_id"]: single_call_ms(row) for row in report.get("cases", [])
             if row.get("status") == "PASS"}
    if report.get("status") != "PASS":
        times["error"] = str(report.get("reason"))[:1000]
    return times


def run_span_probes(workspace: Path, span: dict | None, workloads: dict, timeout_s: int, findings: list[Finding],
                    *, timer=_time_baseline_cases) -> dict | None:
    """Time the probe just outside each narrowed perf endpoint; the evidence says each takes under 10 us."""
    probes = span_probe_cases(span, workloads)
    if not probes:
        return None
    times = timer(workspace, probes, timeout_s)
    for probe in probes:
        time_ms = times.get(probe["id"])
        if isinstance(time_ms, (int, float)) and time_ms < MIN_SINGLE_CALL_CASE_MS:
            continue
        measured = f"{time_ms} ms" if time_ms is not None else f"nothing ({times.get('error', 'not measured')})"
        findings.append(Finding(
            "QA-SPAN-EVIDENCE",
            f"the evidence narrows {probe['axis']} to {probe['endpoint']} because {probe['axis']}={probe['value']} "
            f"takes the baseline under 10 us, but the baseline measured {measured} there "
            f"(axes {probe['axes']}, beside {probe['endpoint_case']})",
            {"axis": probe["axis"], "endpoint": probe["endpoint"], "probe": probe["axes"], "ms": time_ms}))
    return {"probes": probes, "times_ms": times}


def run_controls(workspace: Path, output: Path, timeout_s: int, findings: list[Finding]) -> dict | None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("ARENA_")}
    env.update(ARENA_EVAL_PHASE="task_validation", PYTHONDONTWRITEBYTECODE="1")
    python = os.environ.get("AGENT_KERNEL_ARENA_PYTHON") or sys.executable
    try:
        process = subprocess.run([python, "-B", "-m", "_aka_eval.controls", "--json", str(output)],
                                 cwd=workspace, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        findings.append(Finding("QA-CONTROLS-RUN", f"control suite exceeded {timeout_s}s"))
        return None
    try:
        report = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        findings.append(Finding("QA-CONTROLS-RUN", f"control suite wrote no report (exit {process.returncode}): "
                                f"{process.stderr[-1500:]}"))
        return None
    if report.get("status") != "COMPLETE":
        findings.append(Finding("QA-CONTROLS-RUN", str(report.get("error"))[:1500]))
        return report
    for name in report.get("survived", []):
        findings.append(Finding("QA-CONTROLS", f"the {name} control passes correctness", {"control": name}))
    for item in report.get("input_findings", []):
        findings.append(Finding("QA-INPUTS", f"{item['input']} ({item['case']}): {item['issue']}", item))
    for name, dtype in (report.get("reference_dtypes") or {}).items():
        if dtype in ("bfloat16", "float16") or dtype.startswith("float8"):
            findings.append(Finding("QA-REFERENCE", f"reference returns {name} as {dtype}; use float32 or float64"))
    failed = [item for item in report.get("calibration_probe", []) if item.get("passed") is False]
    for name in sorted({item["output"] for item in failed}):
        cases = [item for item in failed if item["output"] == name]
        worst = max(cases, key=lambda item: (item.get("violation_fraction", 0), item.get("peak_bound_multiple", 0)))
        if worst.get("sqnr_db") is not None:
            measure = f"sqnr {worst['sqnr_db']:.4g} dB ({worst['peak_bound_multiple']:.3g}x the allowed noise)"
        else:
            measure = (f"violation fraction {worst['violation_fraction']:.3g}, "
                       f"peak {worst['peak_bound_multiple']:.3g}x, bias z {worst['bias_z_score']:.3g}")
        findings.append(Finding(
            "QA-BOUND-CALIBRATION",
            f"{name}: a float32 PyTorch evaluation of the reference fails the {worst.get('bound', '')} bound in "
            f"{len(cases)} case(s), e.g. {worst['case']}: {measure}",
            {"output": name, "cases": [item["case"] for item in cases]}))
    if report.get("baseline_nondeterministic_cases"):
        findings.append(Finding("QA-NONDETERMINISTIC",
                                f"cases {report['baseline_nondeterministic_cases'][:6]}"))
    return report


def check_warnings(workspace: Path, contract_raw: dict | None, findings: list[Finding]) -> None:
    if not (workspace / "README.md").is_file():
        findings.append(Finding("QA-README", "README.md is missing"))
    if contract_raw is None:
        return
    for name, declaration in contract_raw["compare"].items():
        overrides = {k: v for k, v in declaration.items() if k != "bound"}
        if declaration["bound"] != "baseline_relative" or overrides.get("k", 2) != 2 or \
                "baseline_min_sqnr_db" in overrides or overrides.get("max_violation_fraction", 0) > 0 or \
                "decode" in overrides:
            findings.append(Finding("QA-BOUND-OVERRIDE", f"{name}: {declaration}"))
    arch = (os.environ.get("PYTORCH_ROCM_ARCH") or "").split(";")[0]
    claimed = (contract_raw.get("platform_support") or {}).get("required_arch") or []
    claimed = [claimed] if isinstance(claimed, str) else claimed
    unverified = [a for a in claimed if a != arch]
    if unverified:
        findings.append(Finding("QA-UNVERIFIED-ARCH", f"audited on {arch or 'unknown'}; unverified: {unverified}"))


def run_deterministic(workspace: Path, context: dict, state: Path, *, controls_timeout_s: int) -> tuple[list, dict]:
    """All deterministic findings and the raw evidence they came from."""
    findings: list[Finding] = []
    evidence: dict[str, Any] = {}
    config = context.get("task_config") or {}
    contract_raw = None
    contract = None
    if config.get("contract"):
        from src.task_contract import load_task_contract
        from src.task_spec import TaskConfigError

        try:
            contract = load_task_contract(workspace / "task.yaml", task_id=context["task_id"])
            contract_raw = contract.raw
        except (TaskConfigError, OSError, ValueError) as exc:
            findings.append(Finding("QA-SPEC", str(exc)))
    check_initial(context, contract_raw, findings)
    check_evaluation_budget(context, contract_raw, findings)
    if contract is not None:
        check_span_exemption(contract.performance_span, contract.workloads, context, findings)
    if contract_raw is not None:
        check_package(workspace, findings)
        check_reference(workspace, contract_raw, findings)
        check_provenance(workspace, contract_raw, findings)
        check_pytorch_baselines(workspace, contract_raw, findings)
        if (context.get("initial_validation") or {}).get("accepted"):
            evidence["controls"] = run_controls(workspace, state / "qa_controls.json", controls_timeout_s, findings)
            probes = None if contract is None else run_span_probes(
                workspace, contract.performance_span, contract.workloads, controls_timeout_s, findings)
            if probes is not None:
                evidence["span_probes"] = probes
    check_warnings(workspace, contract_raw, findings)
    return findings, evidence


__all__ = ["BLOCKING", "WARNING", "Finding", "run_deterministic"]
