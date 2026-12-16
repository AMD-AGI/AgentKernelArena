"""PyTorch baselines: a schema-v3 baseline language and a second, reported baseline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from src.evaluator import _mean_cases, _pytorch_baseline_cases
from src.task_contract import load_task_contract, render_workspace, validate_task_contract
from src.task_spec import TaskConfigError, load_task_spec
from src.testcases import TestCaseResult, calculate_average_speedup

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "tasks/triton/normalization/rms_norm/bf16_h8192"
PILOT_ID = "triton/normalization/rms_norm/bf16_h8192"
EAGER = '''"""Eager PyTorch RMSNorm."""
import torch


def run(*, x, weight, epsilon, out):
    variance = x.float().square().mean(dim=-1, keepdim=True)
    out.copy_((x.float() * torch.rsqrt(variance + epsilon)).to(x.dtype) * weight)
'''
PROVENANCE = {"source": "huggingface/transformers", "revision": "v5.0.0",
              "path": "src/transformers/models/llama/modeling_llama.py", "license": "Apache-2.0"}


def _raw():
    return (yaml.safe_load((PILOT / "task.yaml").read_text()),
            json.loads((PILOT / "workloads.json").read_text()))


def _package(tmp_path, *, primary=False) -> tuple[Path, str]:
    """The pilot with a PyTorch baseline beside it, or as its only baseline."""
    raw, _ = _raw()
    task_id = PILOT_ID.replace("triton/", "pytorch/", 1) if primary else PILOT_ID
    package = tmp_path / task_id
    shutil.copytree(PILOT, package)
    if primary:
        (package / "baseline/kernel.py").write_text(EAGER)
        raw["baseline"] = {"language": "pytorch", "entry": "baseline/kernel.py", "provenance": PROVENANCE}
    else:
        (package / "pytorch_baseline").mkdir()
        (package / "pytorch_baseline/kernel.py").write_text(EAGER)
        raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": PROVENANCE}
    (package / "task.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    return package, task_id


def test_a_pytorch_baseline_resolves_beside_the_baseline(tmp_path):
    package, task_id = _package(tmp_path)
    contract = load_task_contract(package / "task.yaml", task_id=task_id)
    assert contract.pytorch_baseline_entry == "pytorch_baseline/kernel.py"
    workspace = tmp_path / "ws"
    shutil.copytree(package, workspace)
    render_workspace(package, workspace, task_id=task_id, target_language="hip")
    resolved = json.loads((workspace / "_aka_eval/contract.json").read_text())
    assert resolved["baseline"]["language"] == "triton"
    assert resolved["pytorch_baseline"] == {"language": "pytorch", "root": "pytorch_baseline",
                                            "entry_file": "pytorch_baseline/kernel.py", "symbol": "run"}
    assert "`pytorch_baseline/kernel.py` is a PyTorch implementation" in (
        workspace / "_aka_eval/CANDIDATE.md").read_text()


def test_tasks_without_a_pytorch_baseline_resolve_as_before(tmp_path):
    workspace = tmp_path / "ws"
    shutil.copytree(PILOT, workspace)
    render_workspace(PILOT, workspace, task_id=PILOT_ID, target_language="triton")
    assert "pytorch_baseline" not in json.loads((workspace / "_aka_eval/contract.json").read_text())
    assert "PyTorch implementation" not in (workspace / "_aka_eval/CANDIDATE.md").read_text()


def test_the_pytorch_baseline_entry_must_exist(tmp_path):
    package, task_id = _package(tmp_path)
    (package / "pytorch_baseline/kernel.py").unlink()
    with pytest.raises(TaskConfigError, match="lacks pytorch_baseline/kernel.py"):
        load_task_spec(package / "task.yaml", task_id=task_id, target_language="triton")


@pytest.mark.parametrize("change, message", [
    (lambda raw: raw["pytorch_baseline"].update(entry="baseline/torch.py"), "pytorch_baseline/kernel.py"),
    (lambda raw: raw["pytorch_baseline"].pop("provenance"), "missing fields"),
    (lambda raw: raw["pytorch_baseline"]["provenance"].pop("revision"), "missing fields"),
    (lambda raw: raw["pytorch_baseline"]["provenance"].update(code_objects={}), "unknown fields"),
    (lambda raw: raw["pytorch_baseline"].update(language="pytorch"), "unknown fields"),
    (lambda raw: raw["baseline"].update(language="pytorch"), "this baseline is PyTorch"),
])
def test_the_pytorch_baseline_block_is_validated(change, message):
    raw, workloads = _raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": copy.deepcopy(PROVENANCE)}
    validate_task_contract(copy.deepcopy(raw), workloads, task_id=PILOT_ID)
    change(raw)
    with pytest.raises(TaskConfigError, match=message):
        validate_task_contract(raw, workloads, task_id=PILOT_ID)


def test_the_reference_cannot_live_in_the_pytorch_baseline():
    raw, workloads = _raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": PROVENANCE}
    raw["reference"]["file"] = "pytorch_baseline/reference.py"
    with pytest.raises(TaskConfigError, match="at the task root"):
        validate_task_contract(raw, workloads, task_id=PILOT_ID)


def test_pytorch_may_be_the_only_baseline(tmp_path):
    package, task_id = _package(tmp_path, primary=True)
    contract = load_task_contract(package / "task.yaml", task_id=task_id)
    assert contract.baseline_language == "pytorch" and contract.layout_problem() is None
    spec = load_task_spec(package / "task.yaml", task_id=task_id, target_language="triton")
    assert spec.candidate.initial_state == "unimplemented"
    assert spec.to_mapping()["contract"]["baseline_language"] == "pytorch"


def test_the_evaluator_contract_names_the_pytorch_baseline_role(tmp_path):
    from src.tools.arena_eval.contract import ContractError, load_contract

    package, task_id = _package(tmp_path)
    workspace = tmp_path / "ws"
    shutil.copytree(package, workspace)
    render_workspace(package, workspace, task_id=task_id, target_language="triton")
    contract = load_contract(workspace / "_aka_eval/contract.json")
    secondary = contract.implementation("pytorch_baseline")
    assert (secondary.role, secondary.language, secondary.is_python) == ("pytorch_baseline", "pytorch", True)

    shutil.rmtree(workspace)
    shutil.copytree(PILOT, workspace)
    render_workspace(PILOT, workspace, task_id=PILOT_ID, target_language="triton")
    contract = load_contract(workspace / "_aka_eval/contract.json")
    assert contract.pytorch_baseline is None
    with pytest.raises(ContractError, match="Unknown role"):
        contract.implementation("pytorch_baseline")


def _timing(flush_bytes=1 << 30):
    from src.measurement import COLD_CACHE_POLICY

    return {"benchmark_method": "cuda_graph_cold_cache", **COLD_CACHE_POLICY,
            "benchmark_cache_flush_bytes": flush_bytes}


def _case(case_id, ms, pytorch_ms=None, pytorch_flush_bytes=1 << 30):
    metadata = {**_timing(), "params": {"n_tokens": 7}}
    if pytorch_ms is not None:
        metadata["pytorch_baseline"] = {"execution_time_ms": pytorch_ms, **_timing(pytorch_flush_bytes)}
    return TestCaseResult(case_id, None, ms, metadata)


def test_interleaved_rounds_average_the_pytorch_baseline_too():
    merged = _mean_cases([[_case("a", 1.0, 4.0), _case("b", 2.0, 6.0)],
                          [_case("a", 3.0, 8.0), _case("b", 2.0, 10.0)]])
    assert [c.execution_time_ms for c in merged] == [2.0, 2.0]
    assert [c.metadata["pytorch_baseline"]["execution_time_ms"] for c in merged] == [6.0, 8.0]
    assert merged[0].metadata["pytorch_baseline"]["round_times_ms"] == [4.0, 8.0]
    pytorch = _pytorch_baseline_cases(merged)
    candidate = [_case("a", 1.0), _case("b", 4.0)]
    assert calculate_average_speedup(merged, candidate) == pytest.approx((2.0 * 0.5) ** 0.5)
    assert calculate_average_speedup(pytorch, candidate) == pytest.approx((6.0 * 2.0) ** 0.5)


def test_no_pytorch_speedup_without_a_timing_for_every_case():
    assert _pytorch_baseline_cases([_case("a", 1.0, 4.0), _case("b", 2.0)]) is None
    assert "pytorch_baseline" not in _mean_cases([[_case("a", 1.0, 4.0)], [_case("a", 1.0)]])[0].metadata


def test_a_failure_of_the_pytorch_baseline_is_listed_and_withdraws_its_speedup():
    from src.evaluator import _pytorch_baseline_failures

    timed = _case("a", 1.0, 4.0)
    failed = _case("b", 2.0)
    failed.metadata["pytorch_baseline_failure"] = {"failure_kind": "execution_error", "error": "x"}
    # A failure in any interleaved round stays on the merged case, which then has no PyTorch time.
    merged = _mean_cases([[timed, _case("b", 2.0, 6.0)], [timed, failed]])
    assert _pytorch_baseline_cases(merged) is None
    assert merged[1].metadata["pytorch_baseline_failure"]["failure_kind"] == "execution_error"
    correctness = {"cases": [{"test_case_id": "c", "metrics": {"pytorch_baseline": {"passed": False}}},
                             {"test_case_id": "a", "metrics": {"pytorch_baseline": {"passed": True}}}]}
    assert _pytorch_baseline_failures(correctness, merged) == [
        {"test_case_id": "c", "action": "correctness", "failure_kind": "numerical_mismatch"},
        {"test_case_id": "b", "action": "performance", "failure_kind": "execution_error"}]
    assert _pytorch_baseline_failures(None, [timed]) == []


def test_the_pytorch_speedup_compares_the_pytorch_timing_identity():
    pytorch = _pytorch_baseline_cases([_case("a", 1.0, 4.0, pytorch_flush_bytes=1 << 20)])
    assert calculate_average_speedup(pytorch, [_case("a", 1.0)]) == 0.0


def test_a_rejected_review_zeroes_the_pytorch_speedup():
    from src.candidate_verification import apply_review

    result = {"average_speedup": 2.0, "pytorch_baseline_speedup": 9.0}
    apply_review(result, {"required": True, "status": "FAIL", "implementation_changed": True})
    assert result["average_speedup"] == 0.0 and result["pytorch_baseline_speedup"] == 0.0


def _qa_workspace(tmp_path, source=EAGER, primary=False):
    package, task_id = _package(tmp_path, primary=primary)
    target = package / ("baseline" if primary else "pytorch_baseline") / "kernel.py"
    target.write_text(source)
    return package, yaml.safe_load((package / "task.yaml").read_text())


@pytest.mark.parametrize("primary", [False, True])
def test_qa_accepts_eager_pytorch(tmp_path, primary):
    from agents.qa_auditor.deterministic import check_provenance, check_pytorch_baselines

    workspace, raw = _qa_workspace(tmp_path, primary=primary)
    findings = []
    check_pytorch_baselines(workspace, raw, findings)
    check_provenance(workspace, raw, findings)
    assert findings == []


@pytest.mark.parametrize("line, used", [
    ("import triton", "triton"),
    ("import aiter", "aiter"),
    ("import numpy", "numpy"),
    ("from torch.library import custom_op", "torch.library"),
    ("fast = torch.compile(lambda t: t)", "torch.compile"),
    ("op = torch.ops.aten.add", "torch.ops"),
    ("import torch._inductor", "torch._inductor"),
])
@pytest.mark.parametrize("primary", [False, True])
def test_qa_rejects_non_eager_pytorch(tmp_path, line, used, primary):
    from agents.qa_auditor.deterministic import check_pytorch_baselines

    workspace, raw = _qa_workspace(tmp_path, EAGER + line + "\n", primary=primary)
    findings = []
    check_pytorch_baselines(workspace, raw, findings)
    assert [f.check_id for f in findings] == ["QA-PYTORCH-BASELINE"]
    assert findings[0].detail.endswith(f"uses {used}")


def test_qa_rejects_binaries_in_the_pytorch_baseline(tmp_path):
    from agents.qa_auditor.deterministic import check_pytorch_baselines

    workspace, raw = _qa_workspace(tmp_path)
    (workspace / "pytorch_baseline/ops.so").write_bytes(b"\0")
    (workspace / "pytorch_baseline/LICENSE").write_text("Apache-2.0")
    findings = []
    check_pytorch_baselines(workspace, raw, findings)
    assert [f.detail for f in findings] == ["pytorch_baseline/ops.so is not Python source"]


def test_qa_checks_the_pytorch_baseline_provenance(tmp_path):
    from agents.qa_auditor.deterministic import check_provenance

    workspace, raw = _qa_workspace(tmp_path)
    raw["pytorch_baseline"]["provenance"].update(revision="main", license="MIT")
    findings = []
    check_provenance(workspace, raw, findings)
    assert [f.detail for f in findings] == [
        "pytorch_baseline revision 'main' is not a fixed commit or release",
        "MIT pytorch_baseline code needs pytorch_baseline/LICENSE"]


def test_qa_requires_the_baseline_timing_method_of_the_pytorch_baseline():
    """The PyTorch baseline is timed beside the baseline with the method QA requires of the task."""
    from agents.qa_auditor.deterministic import check_initial, timing_rule

    raw, _ = _raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": PROVENANCE}
    method, _ = timing_rule(raw)
    assert method == "cuda_graph_cold_cache_amortized"
    cases = [{"test_case_id": "t1", "benchmark_method": method, "execution_time_ms": 0.05,
              "metadata": {"pytorch_baseline": {"benchmark_method": method}}},
             {"test_case_id": "t2", "benchmark_method": method, "execution_time_ms": 0.05,
              "metadata": {}},
             {"test_case_id": "t3", "benchmark_method": method, "execution_time_ms": 0.05,
              "metadata": {"pytorch_baseline": {"benchmark_method": "cuda_graph_cold_cache"}}}]
    context = {"initial_validation": {"accepted": True, "candidate_checks": "PASS"},
               "actions": [{"result": {"role": "baseline", "action": "performance", "cases": cases}}]}
    findings = []
    check_initial(context, raw, findings)
    assert [(f.check_id, f.detail) for f in findings] == [
        ("QA-TIMING-METHOD", "pytorch_baseline t2: None"),
        ("QA-TIMING-METHOD", "pytorch_baseline t3: cuda_graph_cold_cache")]


def test_baseline_correctness_checks_the_pytorch_baseline_on_each_case(monkeypatch):
    import types

    from src.tools.arena_eval import evaluate

    case = types.SimpleNamespace(seeds=(1, 2), identity=lambda: {"test_case_id": "c0"})
    contract = types.SimpleNamespace(cases=[case])
    monkeypatch.setattr(evaluate, "_CaseData", lambda *args: object())

    def invoke(contract, role, call, case, data, device, rank=None):
        if call == "raise":
            raise RuntimeError("HIPBLAS_STATUS_INTERNAL_ERROR")
        return {"passed": call == "ok", "calls": [{"seed": 1, "outputs": {}, "role": role}]}

    monkeypatch.setattr(evaluate, "_invoke_and_check", invoke)
    rows, failures, kinds = evaluate.check_cases(contract, "baseline", "ok", None, False, "cpu", secondary="ok")
    assert failures == [] and rows[0]["metrics"]["pytorch_baseline"]["passed"] is True
    assert rows[0]["metrics"]["pytorch_baseline"]["calls"][0]["role"] == "pytorch_baseline"
    # The PyTorch baseline never sets the score: its failure is recorded, and the baseline's case stands.
    rows, failures, kinds = evaluate.check_cases(contract, "baseline", "ok", None, False, "cpu", secondary="wrong")
    assert failures == [] and rows[0]["status"] == "PASS"
    assert rows[0]["metrics"]["pytorch_baseline"]["passed"] is False
    assert rows[0]["metrics"]["pytorch_baseline"]["failure_kind"] == "numerical_mismatch"
    rows, failures, _ = evaluate.check_cases(contract, "baseline", "ok", None, False, "cpu", secondary="raise")
    assert failures == [] and rows[0]["metrics"]["pytorch_baseline"]["failure_kind"] == "execution_error"
    load_failure = {"failure_kind": "compile_error", "error": "SyntaxError"}
    rows, failures, _ = evaluate.check_cases(contract, "baseline", "ok", None, False, "cpu", secondary=load_failure)
    assert failures == [] and rows[0]["metrics"]["pytorch_baseline"] == {"passed": False, **load_failure}
    # The baseline's own failure still fails its case.
    rows, failures, kinds = evaluate.check_cases(contract, "baseline", "wrong", None, False, "cpu", secondary="ok")
    assert failures == ["c0"] and kinds == {"numerical_mismatch"}
    rows, failures, _ = evaluate.check_cases(contract, "baseline", "ok", None, False, "cpu")
    assert failures == [] and "pytorch_baseline" not in rows[0]["metrics"]


def test_qa_blocks_a_failure_of_the_pytorch_baseline():
    from agents.qa_auditor.deterministic import check_initial, timing_rule

    raw, _ = _raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": PROVENANCE}
    method, _ = timing_rule(raw)
    failed = {"sample": 2, "call": 3, "draw": 5, "outputs": {"out": {"passed": False, "bound": "baseline_sanity"}}}
    correctness = [{"test_case_id": "t1", "status": "PASS",
                    "metrics": {"calls": [{"seed": 1, "outputs": {}}],
                                "pytorch_baseline": {"passed": False, "failure_kind": "numerical_mismatch",
                                                     "calls": [{"seed": 7, "outputs": {
                                                         "out": {"passed": False, "bound": "baseline_sanity"}}}]}}},
                   {"test_case_id": "t2", "status": "PASS",
                    "metrics": {"calls": [], "pytorch_baseline": {"passed": True, "calls": []}}}]
    performance = [{"test_case_id": "t2", "status": "PASS", "benchmark_method": method, "execution_time_ms": 0.05,
                    "metadata": {"pytorch_baseline_failure": {"failure_kind": "numerical_mismatch",
                                                              "measured_output_failures": [failed]}}}]
    context = {"initial_validation": {"accepted": True, "candidate_checks": "PASS"},
               "actions": [{"result": {"role": "baseline", "action": "correctness", "cases": correctness}},
                           {"result": {"role": "baseline", "action": "performance", "cases": performance}}]}
    findings = []
    check_initial(context, raw, findings)
    assert [f.check_id for f in findings] == ["QA-PYTORCH-BASELINE"]
    assert findings[0].evidence["failed"] == [
        "correctness t1: numerical_mismatch (seed 7: out (baseline_sanity) failed)",
        "performance t2: numerical_mismatch (sample 2, call 3, draw 5: out (baseline_sanity) failed (1 failure "
        "record(s) kept, from 1 sample(s)))"]


def test_a_multi_gpu_task_cannot_declare_a_pytorch_baseline(tmp_path):
    from src.tools.arena_eval.contract import Contract, ContractError
    from tests.test_multi_gpu_tasks import TOY_ID, _raw as toy_raw, _validate as validate_toy, write_toy

    raw, _ = toy_raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": PROVENANCE}
    with pytest.raises(TaskConfigError, match="multi-GPU"):
        validate_toy(raw)
    # The evaluator refuses a resolved contract that carries both, rather than skip the PyTorch baseline.
    package = write_toy(tmp_path / "task")
    resolved = load_task_contract(package / "task.yaml", task_id=TOY_ID).resolved_contract("triton")
    resolved["pytorch_baseline"] = {"language": "pytorch", "root": "pytorch_baseline",
                                    "entry_file": "pytorch_baseline/kernel.py", "symbol": "run"}
    with pytest.raises(ContractError, match="pytorch_baseline"):
        Contract(resolved)


def test_a_pytorch_baseline_block_validates_beside_the_newer_contract_fields():
    raw, workloads = _raw()
    raw["pytorch_baseline"] = {"entry": "pytorch_baseline/kernel.py", "provenance": copy.deepcopy(PROVENANCE)}
    contract = validate_task_contract(raw, workloads, task_id=PILOT_ID)
    assert contract.world_size == 1
    assert contract.resolved_contract("triton")["pytorch_baseline"]["entry_file"] == "pytorch_baseline/kernel.py"
