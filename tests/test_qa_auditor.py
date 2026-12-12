"""QA auditor: finalized reports, the PASS rule, deterministic package checks and counterexample domains.

CPU only. The pilot v3 task is copied and rendered into tmp_path; the GPU control
suite and the candidate evaluator subprocess are replaced where a test reaches them.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil

import pytest
import yaml

from agents.qa_auditor import deterministic, review
from agents.qa_auditor.deterministic import Finding, check_package, check_provenance, check_reference
from agents.qa_auditor.report import (
    COMPLETION_MARKER_FILENAME as MARKER, REPORT_FILENAME as REPORT, build_report, load_report,
    qa_report_is_complete, report_is_current, write_report,
)
from agents.qa_auditor.rubric import BLOCKING, CHECKS, RUBRIC_VERSION, WARNING
from src.task_contract import case_seeds, load_task_contract, render_workspace
from src.task_spec import TaskConfigError

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "tasks/triton/normalization/rms_norm/bf16_h8192"
PILOT_ID = "triton/normalization/rms_norm/bf16_h8192"
SHA = "a" * 64
BLOCKING_IDS = sorted(i for i, c in CHECKS.items() if c.severity == BLOCKING)
WARNING_IDS = sorted(i for i, c in CHECKS.items() if c.severity == WARNING)
REFERENCE, KERNEL = (PILOT / "reference.py").read_text(), (PILOT / "baseline/kernel.py").read_text()
README, TASK_YAML = (PILOT / "README.md").read_text(), (PILOT / "task.yaml").read_text()
WRONG = "def run(*, x, weight, epsilon, out):\n    out.zero_()\n"


def finding(check_id: str, detail: str = "detail") -> dict:
    return Finding(check_id, detail).to_mapping()


def report_for(findings=(), **overrides) -> dict:
    arguments = dict(task_id=PILOT_ID, findings=findings, task_package_sha256=SHA, target_language="triton",
                     request_id="request-1")
    return build_report(**{**arguments, **overrides})


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    shutil.copytree(PILOT, ws, ignore=shutil.ignore_patterns("__pycache__"))
    render_workspace(PILOT, ws, task_id=PILOT_ID, target_language="triton")
    return ws


def edit_task(ws: Path, mutate) -> None:
    raw = yaml.safe_load((ws / "task.yaml").read_text())
    mutate(raw)
    (ws / "task.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))


def raw_contract(ws: Path) -> dict:
    return load_task_contract(ws / "task.yaml", task_id=PILOT_ID).raw


# --- report finalization -------------------------------------------------------------------------

def test_written_report_round_trips_with_its_completion_marker(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    report = report_for([finding("QA-README")])
    write_report(tmp_path, report, state=state)
    data = (tmp_path / REPORT).read_bytes()
    assert json.loads((tmp_path / MARKER).read_text()) == {"report_sha256": hashlib.sha256(data).hexdigest(),
                                                           "status": "PASS"}
    assert load_report(tmp_path) == report and qa_report_is_complete(tmp_path)
    assert report_is_current(load_report(tmp_path), SHA) and report["rubric_version"] == RUBRIC_VERSION
    assert (state / REPORT).read_bytes() == data and not list(tmp_path.glob(".*.tmp"))


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def _reseal(ws: Path, mutate) -> None:
    """Edit the report and recompute a matching marker: only the consistency rules can reject it."""
    report = yaml.safe_load((ws / REPORT).read_text())
    mutate(report)
    text = yaml.safe_dump(report, sort_keys=False)
    (ws / REPORT).write_text(text)
    (ws / MARKER).write_text(json.dumps({"report_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                         "status": report["status"]}))


def _stale(ws: Path) -> None:
    earlier = (ws / MARKER).read_text()
    write_report(ws, report_for([finding("QA-CONTROLS")], request_id="request-2"))
    (ws / MARKER).write_text(earlier)


def _symlink(ws: Path) -> None:
    (ws / REPORT).rename(ws / "elsewhere.yaml")
    (ws / REPORT).symlink_to(ws / "elsewhere.yaml")


TAMPERING = {
    "none": lambda ws: None,
    "resealed_unchanged": lambda ws: _reseal(ws, lambda r: None),
    "report_status": lambda ws: _edit(ws / REPORT, "status: FAIL", "status: PASS"),
    "report_findings": lambda ws: _edit(ws / REPORT, "zero_output control passes", "nothing"),
    "marker_status": lambda ws: _edit(ws / MARKER, '"status": "FAIL"', '"status": "PASS"'),
    "marker_digest": lambda ws: (ws / MARKER).write_text(json.dumps({"report_sha256": SHA, "status": "FAIL"})),
    "marker_missing": lambda ws: (ws / MARKER).unlink(),
    "marker_not_json": lambda ws: (ws / MARKER).write_text("FAIL\n"),
    "stale_marker": _stale,
    "report_symlink": _symlink,
    "resealed_pass_with_blocker": lambda ws: _reseal(ws, lambda r: r.update(status="PASS")),
    "resealed_blocking_count": lambda ws: _reseal(ws, lambda r: r.update(blocking=0)),
    "resealed_report_version": lambda ws: _reseal(ws, lambda r: r.update(qa_report_version=2)),
}


@pytest.mark.parametrize("tampering", sorted(TAMPERING))
def test_altered_missing_or_stale_report_is_not_complete(tmp_path, tampering):
    write_report(tmp_path, report_for([finding("QA-CONTROLS", "the zero_output control passes correctness"),
                                       finding("QA-README")]))
    TAMPERING[tampering](tmp_path)
    accepted = tampering in ("none", "resealed_unchanged")
    assert (load_report(tmp_path) is not None) is accepted
    assert qa_report_is_complete(tmp_path) is accepted


def test_report_is_current_only_for_the_audited_package_and_rubric(monkeypatch):
    report = report_for()
    assert report_is_current(report, SHA)
    assert not report_is_current(report, "b" * 64)
    assert not report_is_current(report_for(task_package_sha256=None), SHA)
    assert not report_is_current({**report, "rubric_version": "2026-01-01.0"}, SHA)
    monkeypatch.setattr("agents.qa_auditor.report.RUBRIC_VERSION", "a-later-rubric")
    assert not report_is_current(report, SHA)


# --- the PASS rule -------------------------------------------------------------------------------

@pytest.mark.parametrize("ids, status", [
    ([], "PASS"),
    (WARNING_IDS, "PASS"),
    *[([check_id], "FAIL") for check_id in BLOCKING_IDS],
    (WARNING_IDS + ["QA-COUNTEREXAMPLE"], "FAIL"),
])
def test_status_is_pass_exactly_when_no_finding_blocks(tmp_path, ids, status):
    report = report_for([finding(check_id) for check_id in ids])
    blocking = [i for i in ids if CHECKS[i].severity == BLOCKING]
    assert report["status"] == status
    assert (report["blocking"], report["warnings"]) == (len(blocking), len(ids) - len(blocking))
    assert report["checks"] == {i: "FAIL" if i in blocking else "WARN" if i in ids else "PASS" for i in CHECKS}
    severities = [item["severity"] for item in report["findings"]]
    assert severities == sorted(severities, key=lambda severity: severity != BLOCKING)
    write_report(tmp_path, report)
    assert load_report(tmp_path)["status"] == status


def test_framework_errors_block_and_unknown_findings_are_refused():
    report = report_for([finding("QA-README")], framework_errors=["", "launcher crashed"])
    assert report["status"] == "FAIL" and [f["id"] for f in report["findings"]] == ["QA-AUDIT", "QA-README"]
    assert report["findings"][0]["detail"] == "launcher crashed"
    for bad in ({**finding("QA-README"), "id": "QA-INVENTED"}, {**finding("QA-README"), "severity": "error"}):
        with pytest.raises(ValueError, match="Invalid finding"):
            report_for([bad])


# --- deterministic checks on a rendered v3 workspace ---------------------------------------------

def test_clean_pilot_has_no_package_reference_or_provenance_finding(workspace):
    findings: list = []
    raw = raw_contract(workspace)
    check_package(workspace, findings)
    check_reference(workspace, raw, findings)
    check_provenance(workspace, raw, findings)
    assert findings == []


@pytest.mark.parametrize("path, text, expected", [
    ("reference.py", "from baseline.kernel import run\n" + REFERENCE, {"QA-REFERENCE": "imports baseline.kernel"}),
    ("reference.py", "import aiter\n" + REFERENCE, {"QA-PACKAGE": "imports aiter", "QA-REFERENCE": "aiter"}),
    ("reference.py", "from vllm import _custom_ops\n" + REFERENCE,
     {"QA-PACKAGE": "imports vllm", "QA-REFERENCE": "imports vllm"}),
    ("reference.py", "import triton\n" + REFERENCE, {"QA-REFERENCE": "imports triton"}),
    ("reference.py", REFERENCE + "\n\ndef _add():\n    return torch.ops.aten.add\n",
     {"QA-PACKAGE": "uses torch.ops", "QA-REFERENCE": "imports torch.ops"}),
    ("baseline/kernel.py", KERNEL + "\nfrom aiter.ops.triton import rmsnorm\n",
     {"QA-PACKAGE": "imports aiter.ops.triton; vendor"}),
    ("baseline/kernel.py", "import subprocess\n" + KERNEL, {"QA-PACKAGE": "uses subprocess"}),
    ("baseline/kernel.py", KERNEL + "\nLIB = torch.ctypes.CDLL('libhipblaslt.so')\n",
     {"QA-PACKAGE": "uses <torch.ctypes>"}),
    ("reference.py", REFERENCE + "\n\nENV = torch.os.environ\n",
     {"QA-PACKAGE": "uses <torch.os>", "QA-REFERENCE": "imports <torch.os>"}),
    ("baseline/kernel.py", KERNEL + '\nLIBRARY = "/opt/rocm/lib"\n', {"QA-PACKAGE": "absolute path /opt/rocm/lib"}),
    ("baseline/kernel.py", KERNEL + "# ported from C:\\Users\\carol\\vllm\n", {"QA-PACKAGE": "local filesystem path"}),
    ("README.md", README + "\nPorted from /home/alice/src/vllm/batch_invariant.py\n",
     {"QA-PACKAGE": "README.md names a local filesystem path '/home/alice/src/vllm/batch_invariant.py'"}),
    ("task.yaml", TASK_YAML + "\n# copied from /Users/bob/vllm\n", {"QA-PACKAGE": "'/Users/bob/vllm'"}),
    ("baseline/kernel.hip", "#include <rocblas/rocblas.h>\n", {"QA-PACKAGE": "includes rocblas/rocblas.h"}),
    ("baseline/kernel.so", "\x7fELF", {"QA-PACKAGE": "is a binary"}),
    ("baseline/._kernel.py", "\x00\x05\x16\x07Mac OS X        \x00\x02", {"QA-PACKAGE": "operating-system metadata"}),
    # The framework-generated candidate copy is not part of the task package.
    ("solution/kernel.py", KERNEL + "import subprocess\n# /home/alice/scratch\n", {}),
])
def test_package_and_reference_violations_are_blocking(workspace, path, text, expected):
    (workspace / path).write_text(text)
    findings: list = []
    raw = raw_contract(workspace)
    check_package(workspace, findings)
    check_reference(workspace, raw, findings)
    check_provenance(workspace, raw, findings)
    details: dict = {}
    for item in findings:
        details.setdefault(item.check_id, []).append(item.detail)
    assert set(details) == set(expected)
    for check_id, needle in expected.items():
        assert any(needle in detail for detail in details[check_id]), details[check_id]
    assert all(item.to_mapping()["severity"] == BLOCKING for item in findings)


@pytest.mark.parametrize("update, license_file, expected", [
    ({"revision": "main"}, False, ["revision 'main' is not a fixed commit"]),
    ({"revision": "HEAD"}, False, ["revision 'HEAD' is not a fixed commit"]),
    ({"revision": " master "}, False, ["revision 'master' is not a fixed commit"]),
    ({"source": "TODO"}, False, ["provenance.source is a placeholder"]),
    ({"license": "unknown"}, False, ["provenance.license is a placeholder", "unknown baseline code needs"]),
    ({"license": "MIT"}, False, ["MIT baseline code needs baseline/LICENSE"]),
    ({"license": "BSD-3-Clause"}, False, ["BSD-3-Clause baseline code needs baseline/LICENSE"]),
    ({"license": "MIT"}, True, []),
    ({"license": "task-original"}, False, []),
    ({"revision": "3f1c2a9d8e7b"}, False, []),
])
def test_provenance_needs_a_fixed_revision_and_a_license_file(workspace, update, license_file, expected):
    edit_task(workspace, lambda raw: raw["baseline"]["provenance"].update(update))
    if license_file:
        (workspace / "baseline/LICENSE").write_text("MIT License\n")
    findings: list = []
    check_provenance(workspace, raw_contract(workspace), findings)
    assert [item.check_id for item in findings] == ["QA-PROVENANCE"] * len(expected)
    assert all(needle in item.detail for item, needle in zip(findings, expected))


def _context(**initial) -> dict:
    case = {"test_case_id": "t2048", "benchmark_method": "cuda_graph_cold_cache_amortized", "execution_time_ms": 0.05}
    case.update(initial.pop("case", {}))
    return {"task_id": PILOT_ID, "task_config": {"contract": {"baseline_language": "triton"}},
            "initial_validation": {"accepted": True, "candidate_checks": "PASS", **initial},
            "actions": [{"result": {"role": "baseline", "action": "performance", "cases": [case]}}]}


@pytest.mark.parametrize("arch, initial, expected", [
    ("gfx950", {}, []),
    ("gfx942", {}, ["QA-UNVERIFIED-ARCH"]),
    ("gfx950", {"candidate_checks": "FAIL"}, ["QA-POSITIVE"]),
    ("gfx950", {"case": {"execution_time_ms": 0.0039}}, ["QA-TIMING-FLOOR"]),
    ("gfx950", {"case": {"execution_time_ms": 0.004}}, []),
    ("gfx950", {"case": {"execution_time_ms": 0.006}}, []),
    ("gfx950", {"case": {"benchmark_method": "hip_events"}}, ["QA-TIMING-METHOD"]),
    ("gfx950", {"case": {"benchmark_method": "cuda_graph_cold_cache"}}, ["QA-TIMING-METHOD"]),
    ("gfx950", {"case": {"metadata": {"reference_control_undetected_calls": 3}}}, ["QA-TIMING-CONTROL"]),
    ("gfx950", {"case": {"metadata": {"reference_control_undetected_calls": 0}}}, []),
    ("gfx950", {"accepted": False, "errors": ["baseline compile failed"]}, ["QA-INITIAL"]),
])
def test_run_deterministic_on_the_pilot(workspace, tmp_path, monkeypatch, arch, initial, expected):
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", arch)
    ran = []
    monkeypatch.setattr(deterministic, "run_controls", lambda ws, *rest: ran.append(ws) or {"status": "COMPLETE"})
    context = _context(**initial)
    findings, evidence = deterministic.run_deterministic(workspace, context, tmp_path, controls_timeout_s=1)
    assert [item.check_id for item in findings] == expected
    accepted = context["initial_validation"]["accepted"]
    assert ran == ([workspace] if accepted else []) and evidence == ({"controls": {"status": "COMPLETE"}}
                                                                     if accepted else {})
    report = report_for([item.to_mapping() for item in findings])
    assert report["status"] == ("FAIL" if any(CHECKS[i].severity == BLOCKING for i in expected) else "PASS")


def test_an_initial_failure_names_each_failed_case_and_its_kind():
    """A report that stops at QA-INITIAL has no control evidence; the finding itself says what failed."""
    consistency = "amortized median 9.10 us is below 0.8 x the single-call time on the same draws 25.00 us - 10 us"
    context = _context(accepted=False, errors=["Initial candidate performance: 3 case(s) failed: ['a', 'b', 'c']"])
    context["actions"] = [
        {"result": {"role": "task", "action": "validate-task", "status": "PASS", "cases": []}},
        {"result": {"role": "baseline", "action": "performance", "status": "PASS",
                    "cases": [{"test_case_id": "a", "status": "PASS"}]}},
        {"result": {"role": "candidate", "action": "performance", "status": "FAIL", "failure_kind": "performance_error",
                    "cases": [
                        {"test_case_id": "a", "status": "FAIL", "failure_kind": "numerical_mismatch",
                         "metadata": {"measured_output_failures": [
                             {"sample": 7, "call": 2, "draw": 1,
                              "outputs": {"out": {"passed": False, "nonfinite_mismatches": 2048,
                                                  "mismatched_elements": 4096},
                                          "lse": {"passed": True}}}]}},
                        {"test_case_id": "b", "status": "FAIL", "failure_kind": "unverifiable_measurement",
                         "metadata": {"measured_output_failures": [{"consistency": consistency}]}},
                        {"test_case_id": "c", "status": "FAIL", "failure_kind": "execution_error",
                         "metadata": {"error": "RuntimeError: invalid replay time"}},
                        {"test_case_id": "d", "status": "PASS"}]}},
        {"role": "candidate", "action": "compile", "phase": "task_validation", "execution_error": "timed out"},
    ]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    assert [item.check_id for item in findings] == ["QA-INITIAL"]
    detail, failed = findings[0].detail, findings[0].evidence["failed"]
    assert [(item.get("case"), item["failure_kind"]) for item in failed] == [
        ("a", "numerical_mismatch"), ("b", "unverifiable_measurement"), ("c", "execution_error"),
        (None, "action_error")]
    assert failed[0]["reason"] == ("sample 7, call 2, draw 1: out (nonfinite_mismatches 2048, mismatched_elements 4096) failed "
                                   "(1 failure record(s) kept, from 1 sample(s))")
    # The evaluator's own messages are kept; free-form error text stays in the action records.
    assert failed[1]["reason"] == consistency and failed[2]["reason"] == failed[3]["reason"] == ""
    assert detail == ("Initial validation failed (4): candidate compile action_error; candidate performance "
                      "execution_error: c; candidate performance numerical_mismatch: a; candidate performance "
                      "unverifiable_measurement: b (reasons under evidence.failed)")
    assert findings[0].evidence["errors"] == ["Initial candidate performance: 3 case(s) failed: ['a', 'b', 'c']"]

    findings = []
    deterministic.check_initial(_context(accepted=False, errors=["baseline compile failed"]) | {"actions": []},
                                None, findings)
    assert findings[0].detail == "baseline compile failed" and findings[0].evidence == {}


def _failed(action: str, rows: list, **result) -> dict:
    return {"result": {"role": "baseline", "action": action, "status": "FAIL", "cases": rows, **result}}


def test_an_initial_failure_reads_every_report_shape():
    """Multi-GPU rows (failures keyed by rank, per-rank correctness calls), a control record after the
    mismatches that set the kind, several records of one sample, correctness calls, an input mutation
    found in a later call, and a metrics shape the auditor does not know."""
    mismatch = {"sample": 3, "outputs": {"out": {"passed": False, "mismatched_elements": 12}}}
    control = "4 of 32 calls without the operator passed the output checks; per-call work cannot be verified"
    context = _context(accepted=False, errors=["Baseline performance: 4 case(s) failed"])
    context["actions"] = [
        _failed("performance", [
            {"test_case_id": "tp8", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"failed_ranks": [3], "measured_output_failures": {"3": [mismatch]}}},
            {"test_case_id": "ctl", "status": "FAIL", "failure_kind": "unverifiable_measurement",
             "metadata": {"measured_output_failures": [mismatch, {"control": control}]}},
            {"test_case_id": "crash8", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"failed_ranks": [0, 1], "measured_output_failures": {"0": None, "1": None}}},
            {"test_case_id": "burst", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"measured_output_failures": [dict(mismatch, sample=9, call=c) for c in range(3)]}}]),
        _failed("correctness", [
            {"test_case_id": "one", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metrics": {"calls": [{"seed": 5, "outputs": {"out": {"passed": True}}},
                                   {"seed": 6, "outputs": {"out": {"passed": False, "nonfinite_mismatches": 2}}}]}},
            {"test_case_id": "mutated", "status": "FAIL", "failure_kind": "input_mutation",
             "metrics": {"calls": [{"seed": 5, "outputs": {"out": {"passed": False}}},
                                   {"seed": 6, "outputs": {"out": {"passed": True}}, "modified_inputs": ["x"]}]}},
            {"test_case_id": "ranked", "status": "FAIL", "failure_kind": "input_mutation",
             "metadata": {"failed_ranks": [1]},
             "metrics": {"ranks": [{"calls": [{"seed": 7, "outputs": {"out": {"passed": True}}}]},
                                   {"calls": [{"seed": 7, "outputs": {"out": {"passed": True}},
                                               "modified_inputs": ["x"]}]}]}},
            {"test_case_id": "odd", "status": "FAIL", "failure_kind": "numerical_mismatch", "metrics": {"calls": 2}}],
                reason="5 case(s) failed"),
    ]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    by_case = {item["case"]: item for item in findings[0].evidence["failed"]}
    assert by_case["tp8"]["reason"] == ("rank 3 sample 3: out (mismatched_elements 12) failed "
                                        "(1 failure record(s) kept, from 1 sample(s))")
    assert by_case["ctl"]["reason"] == control
    assert by_case["crash8"]["reason"] == "ranks [0, 1] failed"
    assert by_case["burst"]["reason"].endswith("(3 failure record(s) kept, from 1 sample(s))")
    assert by_case["one"]["reason"] == "seed 6: out (nonfinite_mismatches 2) failed"
    assert by_case["mutated"]["reason"] == "seed 6: modified inputs ['x']"
    assert by_case["ranked"]["reason"] == "rank 1 seed 7: modified inputs ['x']"
    assert by_case["odd"]["reason"] == ""  # an unfamiliar shape: no structured reason, no free-form fallback
    assert findings[0].detail.startswith("Initial validation failed (8): baseline correctness input_mutation: "
                                         "mutated, ranked; ")
    assert "baseline performance numerical_mismatch: burst, tp8;" in findings[0].detail  # sorted
    assert len(findings[0].evidence["failed"]) == 8  # the detail names every failure, the evidence keeps eight


def _rejected(action: str, error: str, report: dict, *, returncode: int = 1, lines: int = 1) -> dict:
    """An action whose evidence the framework rejected, with the command's own report line(s)."""
    line = "ARENA_EVAL_RESULT=" + json.dumps({"protocol": "arena-eval-v1", "role": "candidate", "action": action,
                                              "status": "FAIL", "cases": [], **report})
    return {"role": "candidate", "action": action, "phase": "task_validation", "execution_error": error,
            "commands": [{"argv": ["python"], "returncode": returncode, "stdout": "warming up\n" + "\n".join(
                [line] * lines), "stderr": "", "elapsed_s": 1.0}]}


def test_an_initial_failure_explains_bias_ranks_rejected_evidence_and_odd_shapes(monkeypatch):
    bias = {"passed": False, "bound": "baseline_relative", "nonfinite_mismatches": 0, "mismatched_elements": 0,
            "violation_fraction": 0.0, "peak_bound_multiple": 0.8, "bias_z_score": 9.5}
    synchronized = {"sample": 7, "outputs": {"out": {"passed": False, "mismatched_elements": 4}}}
    rejected = ("Invalid candidate.performance evidence: missing cases " + ", ".join(f"c{i}" for i in range(60))
                + "; action reported: rank 3: HIP error")
    context = _context(accepted=False, errors=["Baseline performance: 3 case(s) failed"])
    context["actions"] = [
        _failed("performance", [
            {"test_case_id": "biased", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"measured_output_failures": [{"sample": 2, "outputs": {"out": bias}}]}},
            {"test_case_id": "both", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"failed_ranks": [0, 1], "measured_output_failures": {"0": [synchronized],
                                                                               "1": [synchronized]}}},
            {"test_case_id": "odd", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"ranks_disagree": True, "measured_output_failures": [{"sample": {"x": 1}, "outputs": []}]}}],
                reason="3 case(s) failed"),
        _rejected("performance", rejected, {"failure_kind": "execution_error", "reason": "rank 3: HIP error"}),
    ]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    failed = findings[0].evidence["failed"]
    assert failed[0]["reason"] == ("sample 2: out (baseline_relative, peak_bound_multiple 0.8, bias_z_score 9.5) failed "
                                   "(1 failure record(s) kept, from 1 sample(s))")
    assert failed[1]["reason"] == ("rank 0 sample 7: out (mismatched_elements 4) failed "
                                   "(2 failure record(s) kept, from 1 sample(s) on ranks 0, 1)")
    assert failed[2]["reason"].startswith("sample {'x': 1}: outputs failed")
    assert failed[3]["failure_kind"] == "execution_error" and failed[3]["reason"] == ""

    # A diagnostic that cannot read a row, or the records at all, never replaces the blocking finding.
    def broken(row):
        raise TypeError("unfamiliar shape")

    monkeypatch.setattr(deterministic, "_failure_note", broken)
    findings = []
    deterministic.check_initial(context, None, findings)
    assert [item["reason"] for item in findings[0].evidence["failed"][:3]] == [""] * 3
    monkeypatch.setattr(deterministic, "_all_initial_failures", lambda context: broken(None))
    findings = []
    deterministic.check_initial(context, None, findings)
    assert [item.check_id for item in findings] == ["QA-INITIAL"]
    assert findings[0].detail == "Baseline performance: 3 case(s) failed" and findings[0].evidence == {}


def test_an_initial_failure_attributes_only_a_valid_rejected_report_and_redacts_credentials(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secretvalue123")
    error = "Invalid candidate.correctness evidence: missing cases c0"
    context = _context(accepted=False, errors=["Initial candidate correctness: fetch failed with hf_secretvalue123"])
    context["actions"] = [
        # A serving runner that failed before its case row existed reports a category, not a kind.
        _rejected("correctness", error, {"reason": "OSError: GET https://user:pw@hub.example/x failed",
                                         "metadata": {"failure_category": "infrastructure"}}),
        # Two result lines, or an exit code that contradicts the report: nothing to attribute.
        _rejected("correctness", error, {"failure_kind": "execution_error", "reason": "x"}, lines=2),
        _rejected("correctness", error, {"failure_kind": "execution_error", "reason": "x"}, returncode=0),
        {"result": _failed("performance", [
            {"test_case_id": "c1", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"error": "RuntimeError: Authorization: Bearer abc.def-123 rejected"}},
            {"test_case_id": "c2", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"measured_output_failures": [{"sample": 1, "outputs": {"out": {
                 "passed": False, "bound": "sqnr", "sqnr_db": 1e300, "peak_bound_multiple": 1e300}}}]}}],
            reason="2 case(s) failed")["result"]},
    ]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    failed = findings[0].evidence["failed"]
    assert failed[0]["failure_kind"] == "infrastructure"
    assert [item["failure_kind"] for item in failed[1:3]] == ["invalid_evidence", "invalid_evidence"]
    assert [item["reason"] for item in failed[:4]] == ["", "", "", ""]  # free-form text is not copied
    assert failed[4]["reason"].startswith("sample 1: out (sqnr, peak_bound_multiple non-finite, sqnr_db non-finite)")
    assert "hf_secretvalue123" not in json.dumps(findings[0].to_mapping())
    assert findings[0].evidence["errors"] == ["Initial candidate correctness: fetch failed with [REDACTED]"]
    assert "pw@" not in json.dumps(findings[0].evidence) and "abc.def-123" not in findings[0].detail


def test_an_initial_failure_redacts_before_cutting_and_reads_only_the_latest_attempt(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secretvalue123")
    straddling = "x" * 290 + "hf_secretvalue123 trailing"
    context = _context(accepted=False, errors=["e" * 595 + "hf_secretvalue123"])
    validate = {"result": {"role": "task", "action": "validate-task", "status": "PASS", "cases": []}}
    context["actions"] = [
        validate,
        _failed("correctness", [{"test_case_id": "stale", "status": "FAIL", "failure_kind": "numerical_mismatch"}]),
        validate,  # a resumed session validates again; only this attempt's records explain the failure
        _failed("performance", [
            {"test_case_id": "cut", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"error": straddling}},
            {"test_case_id": "hf_secretvalue123", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"error": "fetch https://ghp_tokenonly@host/x and https://tok2:@host/y failed"}}]),
    ]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    failed = findings[0].evidence["failed"]
    assert [item["case"] for item in failed] == ["cut", "[REDACTED]"]
    assert findings[0].evidence["errors"] == ["e" * 595 + "[REDA"]  # redacted, then cut
    report = json.dumps(findings[0].to_mapping())
    assert "hf_secr" not in report and "ghp_tokenonly" not in report and "tok2" not in report
    assert "stale" not in json.dumps(findings[0].evidence)


def test_an_initial_failure_caps_its_records_redacts_url_queries_and_keeps_deadlines_as_action_errors():
    rows = [{"test_case_id": f"c{i}", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"error": f"GET https://store.example/w{i}?X-Amz-Signature=abc{i}&token=t{i} failed"}}
            for i in range(16)]
    context = _context(accepted=False, errors=["Baseline performance: 16 case(s) failed"])
    context["actions"] = [_failed("performance", rows)]
    assert len(deterministic.initial_failures(context)) == 8 and len(deterministic.initial_failures(context, 1)) == 1
    failed = deterministic.initial_failures(context)
    assert not any("abc" in json.dumps(item) or "token=" in json.dumps(item) for item in failed)

    deadline = "candidate.performance exceeded its 600s action deadline"
    context["actions"] = [_rejected("performance", deadline, {"failure_kind": "execution_error", "reason": "x"})]
    assert deterministic.initial_failures(context) == [
        {"role": "candidate", "action": "performance", "failure_kind": "action_deadline", "reason": ""}]


@pytest.mark.parametrize("text, expected", [
    ("GET /weights?X-Amz-Signature=abc&X-Amz-Credential=k failed", "GET /weights?[REDACTED] failed"),
    ("https://h/x?access_token=abc failed", "https://h/x?[REDACTED] failed"),
    ("headers {Authorization: Basic dXNlcjpwYXNzd29yZA==}", "headers {Authorization: [REDACTED]"),
    ("sent Proxy-Authorization: Negotiate YIIabc123", "sent Proxy-Authorization: [REDACTED]"),
    ("Cookie: session=abc123; theme=dark", "Cookie: [REDACTED]"),
    ("retry with Basic dXNlcjpwYXNzd29yZA== header", "retry with Basic [REDACTED] header"),
    ("config api_key=abc123 hf_token: 'xyz789'\npassword=p", "config api_key=[REDACTED]"),
    ("startup failed: {\n  'api_key': [\n    'k1',\n    'k2'\n  ]\n}", "startup failed: {\n  'api_key': [REDACTED]"),
    ("max_tokens=4096 and num_tokens: 12 kept; 3 mismatched tokens", "max_tokens=4096 and num_tokens: 12 kept; 3 mismatched tokens"),
    ("sample 3: out (sqnr, sqnr_db 12.5) failed", "sample 3: out (sqnr, sqnr_db 12.5) failed"),
    ("""{'Cookie': 'session=example', 'api_key': 'example'}""", """{'Cookie': [REDACTED]"""),
    ("""headers [('Cookie', 'session=example'), ('X', 'y')]""", """headers [('Cookie', [REDACTED]"""),
    ("""[["Authorization", "Basic abc"]]""", """[["Authorization", [REDACTED]"""),
    ("""pairs [('api_key', 'k1')]""", """pairs [('api_key', [REDACTED]"""),
    ("unexpected token, line 3; set cookie, retry", "unexpected token, line 3; set cookie, retry"),
    ("model-fetch --api-key example-from-file failed", "model-fetch --api-key [REDACTED]"),
    ("serve --max-tokens 4096 --hf-token=abc --port 1", "serve --max-tokens 4096 --hf-token=[REDACTED]"),
    ("""{'SecretAccessKey': 'wJalr/x', 'Region': 'us'}""", """{'SecretAccessKey': [REDACTED]"""),
    ("""{'AccessKeyId': 'AKIA1', 'SecretAccessKey': 'wJalr/x'}""", """{'AccessKeyId': [REDACTED]"""),
    ("private_key=-----BEGIN KEY-----\nabc\n-----END KEY-----", "private_key=[REDACTED]"),
    ("aws_credentials: {k: v}", "aws_credentials: [REDACTED]"),
    ("""{"Authorization": "Basic abc", "x": 1}""", """{"Authorization": [REDACTED]"""),
    ("""{"hf_token": "a b c", "n": 1}""", """{"hf_token": [REDACTED]"""),
    ("""{'api_key': b'example-value', 'n': 2}""", """{'api_key': [REDACTED]"""),
    ("""{"password": "ab\\"cd-rest", "n": 3}""", """{"password": [REDACTED]"""),
])
def test_diagnostics_redact_credential_formats(text, expected):
    assert deterministic._redact(text) == expected


def test_only_the_exact_sentinel_reads_as_non_finite():
    assert deterministic._output_note("out", {"peak_bound_multiple": 2e299, "sqnr_db": 1e300}) == \
        "out (peak_bound_multiple 2e+299, sqnr_db non-finite)"


def test_the_same_initial_failure_keeps_its_repair_key_across_measurements():
    """The quality loop keys repair findings on the detail; samples, draws and times stay in the evidence."""
    from agents.quality_loop.repair_policy import finding_key

    keys = set()
    for sample, draw, ms in ((7, 1, 0.025), (31, 5, 0.031)):
        context = _context(accepted=False, errors=["Initial candidate performance: 1 case(s) failed: ['a']"])
        context["actions"] = [_failed("performance", [
            {"test_case_id": "a", "status": "FAIL", "failure_kind": "unverifiable_measurement",
             "metadata": {"measured_output_failures": [{"consistency": f"amortized median {ms} us is below ..."}]}},
            {"test_case_id": "b", "status": "FAIL", "failure_kind": "numerical_mismatch",
             "metadata": {"measured_output_failures": [{"sample": sample, "draw": draw, "outputs": {}}]}}])]
        findings: list = []
        deterministic.check_initial(context, None, findings)
        keys.add(finding_key(findings[0].to_mapping()))
        assert str(sample) in json.dumps(findings[0].evidence)
    assert len(keys) == 1

    # Different sets of failed cases keep different keys, however many there are; the count is the total.
    def detail_for(cases):
        context = _context(accepted=False, errors=["Baseline performance failed"])
        context["actions"] = [_failed("performance", [
            {"test_case_id": case, "status": "FAIL", "failure_kind": "numerical_mismatch"} for case in cases])]
        findings = []
        deterministic.check_initial(context, None, findings)
        return findings[0]

    first, second = detail_for(list("abcdx")), detail_for(list("abcdy"))
    assert finding_key(first.to_mapping()) != finding_key(second.to_mapping())
    many = detail_for([f"case_with_a_long_identifier_{i:03d}" for i in range(80)])
    other = detail_for([f"case_with_a_long_identifier_{i:03d}" for i in range(79)] + ["case_with_a_long_identifier_999"])
    assert many.detail.startswith("Initial validation failed (80): ") and len(many.detail) <= 2000
    assert " ... (set " in many.detail and finding_key(many.to_mapping()) != finding_key(other.to_mapping())
    assert len(many.evidence["failed"]) == 8

    # Free-form framework errors (an OOM's free memory) stay out of the key when the records explain it.
    keys = set()
    for free in (1021, 877):
        context = _context(accepted=False, errors=[f"Baseline compile: HIP out of memory ({free} MiB free)"])
        context["actions"] = [{"result": {"role": "baseline", "action": "compile", "status": "FAIL", "cases": [],
                                          "failure_kind": "compile_error",
                                          "reason": f"HIP out of memory ({free} MiB free)"}}]
        findings = []
        deterministic.check_initial(context, None, findings)
        keys.add(finding_key(findings[0].to_mapping()))
    assert len(keys) == 1


def test_action_errors_keep_their_cause_and_the_review_prompt_gets_no_free_form_text(tmp_path):
    from agents.quality_loop.repair_policy import finding_key

    keys = set()
    for error, kind in (("candidate.compile exceeded its 600s action deadline", "action_deadline"),
                        ("Invalid candidate.compile evidence: Expected exactly one ARENA_EVAL_RESULT= line; found 0",
                         "invalid_evidence"),
                        ("Cannot execute candidate.compile: [Errno 2] No such file", "action_not_started")):
        context = _context(accepted=False, errors=[error])
        context["actions"] = [{"role": "candidate", "action": "compile", "phase": "task_validation",
                               "execution_error": error, "commands": []}]
        findings: list = []
        deterministic.check_initial(context, None, findings)
        assert findings[0].evidence["failed"][0]["failure_kind"] == kind
        keys.add(finding_key(findings[0].to_mapping()))
    assert len(keys) == 3

    secret = "free-form-secret-from-a-mounted-file"
    context = _context(accepted=False, errors=[f"Baseline performance: crashed with {secret}"])
    context["actions"] = [_failed("performance", [{"test_case_id": "c0", "status": "FAIL",
                                                   "failure_kind": "execution_error",
                                                   "metadata": {"error": f"RuntimeError: {secret}"}}])]
    findings = []
    deterministic.check_initial(context, None, findings)
    assert secret in json.dumps(findings[0].evidence)  # the private report keeps the reason
    prompt = review.build_prompt(task_id=PILOT_ID, workspace=tmp_path, context=context,
                                 deterministic=[item.to_mapping() for item in findings], controls=None)
    assert secret not in prompt and "execution_error" in prompt and "c0" in prompt


@pytest.mark.parametrize("baseline, target", [("triton", "triton"), ("pytorch", "triton"), ("hip", "hip")])
def test_review_asks_for_counterexamples_in_the_candidate_language(tmp_path, baseline, target):
    """verify_counterexample runs a counterexample as the candidate: a PyTorch baseline's review asks for the
    target language, which the candidate rules accept, not for PyTorch, which they reject."""
    context = _context()
    context["task_config"] = {"contract": {"baseline_language": baseline, "target_language": target}}
    prompt = review.build_prompt(task_id=PILOT_ID, workspace=tmp_path, context=context, deterministic=[],
                                 controls=None)
    assert f"a complete candidate solution in {target} that" in prompt
    assert f"baseline/ ({baseline})" in prompt


def test_no_model_prompt_receives_free_form_initial_failure_text(tmp_path):
    """The QA review prompt and both quality-loop repair prompts show a QA-INITIAL finding's failed cases
    without their reasons or the framework's error text; the report keeps them."""
    from agents.qa_auditor.report import INITIAL_WITHHELD
    from agents.quality_loop.prompts import repair_prompt, repair_review_prompt
    from agents.quality_loop.repair_policy import blocking_findings

    secret = "free-form-secret-from-a-mounted-file"
    context = _context(accepted=False, errors=[f"Baseline performance: {secret}"])
    context["actions"] = [_failed("performance", [{"test_case_id": "c0", "status": "FAIL",
                                                   "failure_kind": "execution_error",
                                                   "metadata": {"error": f"RuntimeError: {secret}"}}])]
    fallback = _context(accepted=False, errors=[f"Baseline compile: {secret}"]) | {"actions": []}
    for case_context in (context, fallback):
        findings: list = []
        deterministic.check_initial(case_context, None, findings)
        report = report_for([item.to_mapping() for item in findings])
        assert secret in json.dumps(report)  # the private report keeps the text
        retained = blocking_findings(report)
        prompts = [repair_prompt(report, PILOT_ID, findings=retained),
                   repair_review_prompt(PILOT_ID, tmp_path, retained, "review.json"),
                   review.build_prompt(task_id=PILOT_ID, workspace=tmp_path, context=case_context,
                                       deterministic=report["findings"], controls=None)]
        for prompt in prompts:
            assert secret not in prompt
            # YAML folds long strings, so look for the start of the withheld notice.
            assert ("c0" in prompt) if case_context is context else (INITIAL_WITHHELD[:40] in prompt)


def test_the_detail_ignores_case_order_and_unknown_kinds_are_not_copied():
    from agents.quality_loop.repair_policy import finding_key

    def finding(order, kind="numerical_mismatch"):
        context = _context(accepted=False, errors=["failed"])
        context["actions"] = [_failed("performance", [
            {"test_case_id": case, "status": "FAIL", "failure_kind": kind} for case in order])]
        findings: list = []
        deterministic.check_initial(context, None, findings)
        return findings[0]

    assert finding_key(finding(["a", "b"]).to_mapping()) == finding_key(finding(["b", "a"]).to_mapping())
    odd = finding(["a"], kind="RuntimeError: secret-from-file")
    assert odd.evidence["failed"][0]["failure_kind"] == "other_failure" and "secret" not in odd.detail


def test_a_rejected_multi_command_action_keeps_invalid_evidence_when_its_commands_do_not_merge():
    passing = "ARENA_EVAL_RESULT=" + json.dumps({"protocol": "arena-eval-v1", "role": "candidate",
                                                 "action": "correctness", "status": "PASS",
                                                 "cases": [{"test_case_id": "c0", "status": "PASS"}]})
    failing = "ARENA_EVAL_RESULT=" + json.dumps({"protocol": "arena-eval-v1", "role": "candidate",
                                                 "action": "correctness", "status": "FAIL", "reason": "x",
                                                 "failure_kind": "execution_error",
                                                 "cases": [{"test_case_id": "c0", "status": "FAIL"}]})
    record = {"role": "candidate", "action": "correctness", "phase": "task_validation",
              "execution_error": "Invalid candidate.correctness evidence: Duplicate case across commands: c0",
              "commands": [{"returncode": 0, "stdout": passing}, {"returncode": 1, "stdout": failing}]}
    context = _context(accepted=False, errors=["x"]) | {"actions": [record]}
    assert deterministic.initial_failures(context)[0]["failure_kind"] == "invalid_evidence"


def test_the_task_builder_feedback_gets_the_prompt_view_of_qa_findings():
    from agents.sikl_task_builder.validation import _findings

    secret = "free-form-secret-from-a-mounted-file"
    for context in (_context(accepted=False, errors=[f"Baseline compile: {secret}"]) | {"actions": []},
                    _context(accepted=False, errors=[f"Baseline performance: {secret}"])
                    | {"actions": [_failed("performance", [{"test_case_id": "c0", "status": "FAIL",
                                                            "failure_kind": "execution_error"}])]}):
        findings: list = []
        deterministic.check_initial(context, None, findings)
        report = report_for([item.to_mapping() for item in findings])
        assert secret in json.dumps(report) and secret not in json.dumps(_findings(report))


def test_long_case_ids_that_share_a_prefix_keep_distinct_repair_keys():
    from agents.quality_loop.repair_policy import finding_key

    def key(suffix):
        cases = [("x" * 300) + f"_{i}" for i in range(40)] + [("x" * 300) + suffix]
        context = _context(accepted=False, errors=["Baseline performance failed"])
        context["actions"] = [_failed("performance", [
            {"test_case_id": case, "status": "FAIL", "failure_kind": "numerical_mismatch"} for case in cases])]
        findings: list = []
        deterministic.check_initial(context, None, findings)
        return finding_key(findings[0].to_mapping())

    assert key("_left") != key("_right")
    context = _context(accepted=False, errors=["failed"])
    context["actions"] = [_failed("performance", [{"test_case_id": "y" * 500, "status": "FAIL",
                                                   "failure_kind": "numerical_mismatch"}])]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    shown = findings[0].evidence["failed"][0]["case"]
    assert len(shown) < 120 and shown.startswith("y" * 96 + "...#") and len(findings[0].detail) < 250


def test_an_initial_failure_takes_a_serving_category_from_the_merged_commands():
    """The framework merges an action's commands, so a serving runner's failure_category sits under
    metadata.commands of the recorded result."""
    from src.task_protocol import ActionResult, merge_command_results

    runner = ActionResult("baseline", "correctness", "FAIL",
                          ({"test_case_id": "serve", "status": "FAIL", "reason": "AssertionError: bad tokens"},),
                          "AssertionError: bad tokens", None, {"failure_category": "model_numerical"})
    context = _context(accepted=False, errors=["Baseline correctness: AssertionError: bad tokens"])
    context["actions"] = [{"result": merge_command_results([runner]).to_mapping()}]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    assert findings[0].evidence["failed"] == [{"role": "baseline", "action": "correctness", "case": "serve",
                                               "failure_kind": "model_numerical", "reason": ""}]
    assert findings[0].detail == ("Initial validation failed (1): baseline correctness model_numerical: serve "
                                  "(reasons under evidence.failed)")


def test_an_accepted_diagnostic_baseline_failure_does_not_crowd_out_the_blocker():
    rows = [{"test_case_id": f"c{i}", "status": "FAIL", "failure_kind": "numerical_mismatch"} for i in range(8)]
    context = _context(accepted=False, baseline_diagnostic=True,
                       errors=["Initial candidate compile: compile failed"])
    context["actions"] = [_failed("correctness", rows, failure_kind="numerical_mismatch"),
                          {"result": {"role": "candidate", "action": "compile", "status": "FAIL", "cases": [],
                                      "reason": "compile failed", "failure_kind": "compile_error"}}]
    findings: list = []
    deterministic.check_initial(context, None, findings)
    assert findings[0].evidence["failed"] == [{"role": "candidate", "action": "compile",
                                               "failure_kind": "compile_error", "reason": ""}]


def test_missing_revision_is_a_contract_failure(workspace, tmp_path):
    edit_task(workspace, lambda raw: raw["baseline"]["provenance"].pop("revision"))
    with pytest.raises(TaskConfigError, match="revision"):
        raw_contract(workspace)
    findings, _ = deterministic.run_deterministic(workspace, _context(accepted=False), tmp_path, controls_timeout_s=1)
    assert [item.check_id for item in findings] == ["QA-SPEC", "QA-INITIAL"] and "revision" in findings[0].detail


# --- counterexample case domain ------------------------------------------------------------------

@pytest.fixture
def stepped(workspace):
    """The pilot's resolved contract with n_tokens restricted to multiples of 16 in [16, 4096]."""
    contract = json.loads((workspace / "_aka_eval/contract.json").read_text())
    contract["axes"]["n_tokens"].update(min=16, max=4096, multiple_of=16)
    return contract


@pytest.mark.parametrize("case", [
    {"axes": {"n_tokens": 0}}, {"axes": {"n_tokens": 8}}, {"axes": {"n_tokens": 4112}},
    {"axes": {"n_tokens": 40}}, {"axes": {"n_tokens": 32.0}}, {"axes": {"n_tokens": "32"}},
    {"axes": {"n_tokens": True}}, {"axes": {}}, {"scalars": {"epsilon": 1e-5}},
    {"axes": {"n_tokens": 32, "hidden_size": 8192}}, {"axes": {"n_tokens": 32, "batch": 2}},
    {"axes": {"n_tokens": 32}, "scalars": {"weight": 1.0}}, {"axes": {"n_tokens": 32}, "scalars": {"gamma": 1.0}},
    {"axes": {"n_tokens": 32}, "seeds": [1, 2]}, {"axes": [("n_tokens", 32)]}, [("axes", {})], None,
])
def test_out_of_domain_counterexample_case_is_rejected(stepped, case):
    with pytest.raises(ValueError, match="counterexample"):
        review._validated_case(stepped, copy.deepcopy(case))


@pytest.mark.parametrize("case", [
    {"axes": {"n_tokens": 16}}, {"axes": {"n_tokens": 4096}, "scalars": {"epsilon": 1e-5}},
    {"axes": {"n_tokens": 48}, "scalars": {}},
])
def test_in_domain_counterexample_case_is_accepted(stepped, case):
    assert review._validated_case(stepped, case) == {"axes": case["axes"], "scalars": case.get("scalars", {})}


@pytest.mark.parametrize("counterexample, reason", [
    (None, "no counterexample solution"),
    ({"case": {"axes": {"n_tokens": 5}}}, "no counterexample solution"),
    ({"solution": {"kernel.py": WRONG}, "case": {"axes": {"n_tokens": 0}}}, "outside the declared domain"),
    ({"solution": {"kernel.py": WRONG}, "case": {"axes": {"n_tokens": 262145}}}, "outside the declared domain"),
    ({"solution": {"kernel.py": WRONG}, "case": {"axes": {"n_tokens": 5, "hidden_size": 8192}}}, "must name exactly"),
    ({"solution": {"kernel.py": WRONG}, "case": {"axes": {"n_tokens": 5}, "scalars": {"x": 1}}}, "scalar inputs"),
    ({"solution": {"../kernel.py": WRONG}, "case": {"axes": {"n_tokens": 5}}}, "flat names"),
    ({"solution": {".pth": WRONG}, "case": {"axes": {"n_tokens": 5}}}, "flat names"),
    ({"solution": {"kernel.py": None}, "case": {"axes": {"n_tokens": 5}}}, "flat names"),
])
def test_invalid_counterexample_is_rejected_before_any_evaluation(workspace, tmp_path, monkeypatch,
                                                                  counterexample, reason):
    monkeypatch.setattr(review, "_evaluate", lambda *args: pytest.fail("the evaluator was launched"))
    reproduced, why = review.verify_counterexample(workspace, tmp_path / "scratch", counterexample, 1)
    assert not reproduced and reason in why and not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("task_accepts, also_failed, reproduced, reason", [
    (True, [], True, "reproduced twice"),
    (False, [], False, "the task rejects the counterexample: t1 exceeds the bound"),
    (True, ["t1"], False, "did not isolate a failure (failed: ['qa_counterexample', 't1'])"),
])
def test_counterexample_must_pass_the_task_and_fail_only_the_added_case_twice(
        workspace, tmp_path, monkeypatch, task_accepts, also_failed, reproduced, reason):
    contract_before = (workspace / "_aka_eval/contract.json").read_text()
    added = {"id": review.COUNTEREXAMPLE_CASE_ID, "axes": {"n_tokens": 5}, "scalars": {}, "checks": ["correctness"],
             "seeds": case_seeds(PILOT_ID, review.COUNTEREXAMPLE_CASE_ID)}
    seen = []

    def evaluate(root, timeout_s):
        assert root.parent == tmp_path / "scratch" and [p.name for p in (root / "solution").iterdir()] == ["kernel.py"]
        assert (root / "solution/kernel.py").read_text() == WRONG
        cases = json.loads((root / "_aka_eval/contract.json").read_text())["cases"]
        seen.append([case for case in cases if case["id"] == added["id"]])
        if not seen[-1]:
            return {"status": "PASS" if task_accepts else "FAIL", "reason": "t1 exceeds the bound"}
        rows = [{"test_case_id": c, "status": "FAIL"} for c in [added["id"], *also_failed]]
        return {"status": "FAIL", "cases": rows + [{"test_case_id": "t3", "status": "PASS"}]}

    monkeypatch.setattr(review, "_evaluate", evaluate)
    result = review.verify_counterexample(
        workspace, tmp_path / "scratch", {"solution": {"kernel.py": WRONG}, "case": {"axes": {"n_tokens": 5}}}, 1)
    assert result[0] is reproduced and reason in result[1]
    assert seen == ([[], [added]] * 2 if reproduced else [[], [added]] if task_accepts else [[]])
    assert (workspace / "_aka_eval/contract.json").read_text() == contract_before
    assert (workspace / "solution/kernel.py").read_text() == KERNEL
