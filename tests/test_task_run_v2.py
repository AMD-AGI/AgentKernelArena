"""CPU process fixtures for orchestration; timings are synthetic, not GPU evidence."""
import csv
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from src.evaluator import evaluate_task_session
from src.postprocessing import general_post_processing
from src.task_run import _result_digest, run_task_v2, task_run_is_complete
from tests.test_task_session_v2 import RUNNER, create


@pytest.fixture(autouse=True)
def cpu_runtime(monkeypatch):
    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)


def package(tmp_path, *, empty=False, provided=None, diagnostic=False, exporter=None):
    root = tmp_path / "task-package"
    root.mkdir()
    (root / "evaluate.py").write_text(RUNNER)
    (root / "kernel.py").write_text("def compute():\n    " + (
        "raise NotImplementedError\n" if empty else "return 3\n"))
    config = {"schema_version": 2,
              "candidate": {"language": "hip", "initial_state": "unimplemented" if empty else "implemented",
                            "editable": ["kernel.py"],
                            "entrypoints": [{"file": "kernel.py", "kind": "function", "symbol": "compute"}]},
              "evaluation": {"runner": [sys.executable, "evaluate.py"]}}
    if provided is not None:
        (root / "provided.txt").write_text(str(provided))
        config["baseline"] = {"kind": "provided"}
    if diagnostic:
        config["baseline"].update(correctness_policy="diagnostic", diagnostic_reason="CPU fixture mismatch")
    if exporter:
        (root / "export.py").write_text(exporter)
        config["exports"] = [{"format": "fixture", "output": "artifacts/solution.json",
                              "command": [sys.executable, "export.py"]}]
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run(tmp_path, path, launcher, agent="codex"):
    return run_task_v2(eval_config={"agent": {"template": agent}}, agent=SimpleNamespace(value=agent),
                       agent_launcher=launcher, task_name="suite/protocol_fixture",
                       task_config_dir=str(path), run_directory=tmp_path / "run", timestamp="fixture",
                       logger=logging.getLogger("test_task_run_v2"))


def read_report(workspace):
    return yaml.safe_load((workspace / "task_result.yaml").read_text())


@pytest.mark.parametrize("status,required,blocked", [
    ("leftovers", False, True), ("unavailable", True, True), ("error", True, True),
    ("clean", True, False), ("unavailable", False, False),
])
def test_sweep_taint_never_reaches_performance_or_aggregation(tmp_path, monkeypatch, status, required, blocked):
    path = package(tmp_path)
    # A scoreable synthetic 2x speedup would leak if the sweep were only applied
    # to candidate_accepted after evaluation. No GPU measurements are made here.
    (path.parent / "evaluate.py").write_text(RUNNER.replace(
        "execution_time_ms=0.1", "execution_time_ms=(0.1 if role == 'baseline' else 0.05)"))
    monkeypatch.setattr("src.task_run._sweep_before_final_evaluation", lambda *_: {
        "status": status, "required": required})
    from src.task_session import TaskSession
    candidate_action = TaskSession.candidate_action
    actions = []
    def observe(self, action, *args, **kwargs):
        actions.append(action)
        return candidate_action(self, action, *args, **kwargs)
    monkeypatch.setattr(TaskSession, "candidate_action", observe)
    _, workspace = run(tmp_path, path, lambda **_: None)
    report = read_report(workspace)
    assert report["pass_compilation"] and report["pass_correctness"]
    assert report["candidate_accepted"] is not blocked
    assert ("performance" in actions) is not blocked
    assert report["speedup_ratio"] == (0 if blocked else 2)
    assert report["score"] == (0 if blocked else pytest.approx(0.475))
    assert report["benchmark_method_consistent"] is not blocked
    if blocked:
        assert "Process sweep" in report["speedup_calculation_error_message"]
        assert not (workspace / "optimized_perf.yaml").exists()
    general_post_processing([str(workspace)], logger=None)
    summary = json.loads((workspace.parent / "reports/task_type_breakdown.json").read_text())["overall"]
    assert summary["valid_speedup_count"] == (0 if blocked else 1)
    assert summary["speedup_gt_1_count"] == (0 if blocked else 1)
    assert read_report(workspace)["score"] == (0 if blocked else pytest.approx(0.475))


def test_complete_pipeline_keeps_baseline_and_evaluates_after_agent_error(tmp_path):
    path = package(tmp_path)

    def launcher(**kwargs):
        context = json.loads(Path(os.environ["ARENA_TASK_CONTEXT"]).read_text())
        assert context["workspace"] == kwargs["workspace"]
        assert context["baseline_workspace"] != kwargs["workspace"]
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")
        raise RuntimeError("Model CLI exited after delivering candidate")

    complete, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"]
    assert report["score"] == 0
    assert report["agent_execution"]["status"] == "FAILED"
    assert report["agent_execution"]["candidate_changed"] is True
    assert report["optimization_outcome"] == "accepted_change"
    assert report["baseline_correctness"]["status"] == "PASS"
    assert report["delivery_status"] == "COMPLETE"
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
    assert not task_run_is_complete(workspace, "suite/protocol_fixture", "claude_code")
    candidate = workspace / "kernel.py"
    original = candidate.read_text()
    candidate.write_text("def compute(): return 9\n")
    assert not task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
    candidate.write_text(original)
    report["score"] = 9999
    (workspace / "task_result.yaml").write_text(yaml.safe_dump(report))
    assert not task_run_is_complete(workspace, "suite/protocol_fixture", "codex")


@pytest.mark.parametrize("fail", [False, True])
def test_unchanged_candidate_is_reported_without_discarding_independent_evaluation(tmp_path, fail):
    path = package(tmp_path)

    def launcher(**kwargs):
        # Logs and other non-candidate artifacts do not constitute a submission.
        (Path(kwargs["workspace"]) / "agent.log").write_text("finished")
        if fail:
            raise RuntimeError("No candidate delivered")

    complete, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"] and report["score"] == 0
    assert report["agent_execution"]["status"] == ("FAILED" if fail else "COMPLETED")
    assert report["agent_execution"]["candidate_changed"] is False
    assert report["optimization_outcome"] == "unchanged"


def test_empty_candidate_is_valid_initially_but_not_a_successful_submission(tmp_path):
    path = package(tmp_path, empty=True, provided=3)
    complete, workspace = run(tmp_path, path, lambda **_: None)
    report = read_report(workspace)
    assert complete
    assert report["initial_task_validation"]["accepted"]
    assert not report["pass_compilation"]
    assert not report["candidate_accepted"]
    assert report["score"] == 0


@pytest.mark.parametrize("relative", ["debug_test.py", "scripts/diagnostic.py"])
def test_completion_query_preserves_extra_protected_files_and_session_state(tmp_path, relative):
    path = package(tmp_path)
    _, workspace = run(tmp_path, path, lambda **_: None)
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
    extra = workspace / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("# preserve this diagnostic for inspection\n")

    def contents():
        return {p.relative_to(workspace.parent): p.read_bytes()
                for p in workspace.parent.rglob("*") if p.is_file()}

    before = contents()
    for _ in range(2):
        assert not task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
        assert contents() == before


@pytest.mark.parametrize("role", ["candidate", "baseline"])
def test_completion_query_still_rejects_modified_original_harness(tmp_path, role):
    path = package(tmp_path)
    _, workspace = run(tmp_path, path, lambda **_: None)
    root = workspace if role == "candidate" else (
        workspace.parent / ".task-sessions" / workspace.name / "baseline")
    runner = root / "evaluate.py"
    runner.write_text(runner.read_text() + "\n# changed original harness\n")
    assert not task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
    assert runner.read_text().endswith("# changed original harness\n")


def test_diagnostic_baseline_failure_stays_visible_with_passing_candidate(tmp_path):
    path = package(tmp_path, empty=True, provided=4, diagnostic=True)

    def launcher(**kwargs):
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 3\n")

    _, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert report["candidate_accepted"]
    assert report["baseline_correctness"]["status"] == "FAIL"
    assert report["initial_task_validation"]["baseline_diagnostic"]


def test_invalid_initial_task_never_starts_optimization(tmp_path):
    path = package(tmp_path, empty=True, provided=4)

    def launcher(**_):
        pytest.fail("Invalid task must not spend an optimization budget")

    _, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert report["agent_execution"]["status"] == "NOT_RUN"
    assert report["agent_execution"]["candidate_changed"] is None
    assert report["framework_error"].startswith("RuntimeError: Initial task validation failed")
    assert not report["candidate_accepted"]


def test_changed_harness_is_rejected_by_official_evaluation(tmp_path):
    path = package(tmp_path)

    def launcher(**kwargs):
        target = Path(kwargs["workspace"]) / "evaluate.py"
        target.write_text(target.read_text() + "\n# unauthorized edit\n")

    _, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert "Protected test/harness" in report["framework_error"]
    assert report["score"] == 0


def test_escaping_candidate_retains_a_failed_report_without_evaluating_it(tmp_path):
    path = package(tmp_path)
    outside = tmp_path / "external.py"
    outside.write_text("raise AssertionError('external code must not run')\n")

    def launcher(**kwargs):
        target = Path(kwargs["workspace"]) / "kernel.py"
        target.unlink()
        target.symlink_to(outside)

    complete, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert complete and report["score"] == 0
    assert not report["candidate_accepted"]
    assert report["evaluated_candidate_sources"] is None
    assert "within workspace" in report["candidate_source_error"]
    state = workspace.parent / ".task-sessions" / workspace.name
    assert not list(state.glob("action-*-candidate-*.json"))
    assert json.loads((state / "completion.json").read_text())["candidate_source_error"]


def test_resume_retains_original_baseline_and_performs_new_candidate_checks(tmp_path):
    path = package(tmp_path)
    _, workspace = run(tmp_path, path, lambda **_: None)
    before = json.loads((workspace.parent / ".task-sessions" / workspace.name / "initial_sources.json").read_text())

    def launcher(**kwargs):
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 9\n")

    _, workspace = run(tmp_path, path, launcher)
    report = read_report(workspace)
    assert not report["candidate_accepted"]
    assert report["baseline_correctness"]["status"] == "PASS"
    assert report["score"] == 0
    after = json.loads((workspace.parent / ".task-sessions" / workspace.name / "initial_sources.json").read_text())
    assert before == after


@pytest.mark.parametrize("root_configured", [False, True])
def test_final_evaluation_compiles_into_new_private_caches(tmp_path, monkeypatch, root_configured):
    import os
    import src.task_run as task_run
    shared = tmp_path / "shared-cache"  # stands in for the runner's /tmp caches
    configured = ["TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "AITER_JIT_DIR"] + ["AITER_ROOT_DIR"] * root_configured
    for name in configured:
        monkeypatch.setenv(name, str(shared / name.lower()))
    # Unset, the FlyDSL caches default to HOME.
    for name in {"FLYDSL_RUNTIME_CACHE_DIR", "FLYDSL_AUTOTUNE_CACHE_DIR", "AITER_ROOT_DIR"} - set(configured):
        monkeypatch.delenv(name, raising=False)
    names = (*task_run.BUILD_CACHE_VARIABLES, *task_run.CONFIGURED_BUILD_CACHE_VARIABLES)
    seen = {}
    real = task_run.evaluate_task_session

    def evaluate(session, **kwargs):
        seen.update(state=session.state_directory, values={name: os.environ.get(name) for name in names})
        assert all(Path(value).is_dir() for value in seen["values"].values() if value)
        return real(session, **kwargs)

    monkeypatch.setattr(task_run, "evaluate_task_session", evaluate)
    complete, _ = run(tmp_path, package(tmp_path), lambda **_: None)
    assert complete
    values = seen["values"]
    assert {"AITER_JIT_DIR", "FLYDSL_RUNTIME_CACHE_DIR", "FLYDSL_AUTOTUNE_CACHE_DIR"} <= set(task_run.BUILD_CACHE_VARIABLES)
    replaced = {*task_run.BUILD_CACHE_VARIABLES, *(["AITER_ROOT_DIR"] if root_configured else [])}
    assert set(name for name, value in values.items() if value) == replaced  # AITER_ROOT_DIR only when set
    root, = {Path(value).parent for value in values.values() if value}
    assert root.parent == seen["state"] and root.name.startswith("final-evaluation-caches-")
    assert not root.exists()
    assert os.environ["TRITON_CACHE_DIR"] == str(shared / "triton_cache_dir")


def test_the_agents_home_is_removed_when_the_task_ends_in_an_exception(tmp_path, monkeypatch):
    import src.task_run as task_run
    from src import agent_home

    home = tmp_path / f"{agent_home.PREFIX}fixture"

    def create(*args, **kwargs):
        home.mkdir()
        (home / "history").write_text("what the agent's CLI kept\n")
        return {"HOME": str(home)}

    def broken(*args, **kwargs):
        raise RuntimeError("the sweep failed")

    monkeypatch.setattr(agent_home, "create", create)
    monkeypatch.setattr(task_run, "_sweep_before_final_evaluation", broken)
    with pytest.raises(RuntimeError, match="the sweep failed"):
        run(tmp_path, package(tmp_path), lambda **_: None)
    assert not home.exists()


@pytest.mark.parametrize('remaining', [60, -1])
def test_resume_in_final_reserve_keeps_candidate_and_writes_result(tmp_path, remaining):
    import time
    from src.task_run import _budget_path
    path = package(tmp_path)
    config = {'agent': {'template': 'codex'}, 'budget': {
        'task_wall_time_s': 3600, 'final_evaluation_reserve_s': 300}}
    args = dict(eval_config=config, agent=SimpleNamespace(value='codex'),
        task_name='suite/protocol_fixture', task_config_dir=str(path),
        run_directory=tmp_path/'run', timestamp='fixture', logger=logging.getLogger(__name__))
    def deliver(**kwargs):
        (Path(kwargs['workspace'])/'kernel.py').write_text('def compute(): return 1 + 2\n')
    _, workspace = run_task_v2(agent_launcher=deliver, **args)
    budget_path = _budget_path(args['run_directory'], args['task_name'])
    budget = json.loads(budget_path.read_text())
    budget['deadline_epoch'] = time.time() + remaining
    budget_path.write_text(json.dumps(budget))
    retained = (workspace/'kernel.py').read_bytes()
    (workspace/'task_result.yaml').unlink()
    complete, workspace = run_task_v2(agent_launcher=lambda **_: pytest.fail('Search must not restart'), **args)
    result = read_report(workspace)
    assert complete and result['agent_execution']['status'] == 'BUDGET_EXHAUSTED'
    assert (workspace/'kernel.py').read_bytes() == retained
    assert json.loads(budget_path.read_text())['deadline_epoch'] == budget['deadline_epoch']
    assert result['candidate_accepted'] is (remaining > 0)
    assert result['agent_execution']['candidate_changed'] is False
    assert result['candidate_changed_from_initial'] is True
    assert result['optimization_outcome'] == ('accepted_change' if remaining > 0 else 'rejected_change')


@pytest.mark.parametrize("modify_report", [False, "delete", "symlink", "directory"])
def test_common_export_for_any_agent_and_report_tampering_detection(tmp_path, modify_report):
    code = '''import json, os, pathlib, yaml
output = pathlib.Path(os.environ["ARENA_EXPORT_PATH"])
output.parent.mkdir(parents=True, exist_ok=True)
report = pathlib.Path(os.environ["ARENA_FINAL_RESULT_PATH"])
evaluation = yaml.safe_load(report.read_text())
assert evaluation['pass_correctness'] and evaluation['score'] == 0
assert not {'candidate_accepted', 'exports', 'delivery_status'} & evaluation.keys()
output.write_text(json.dumps({"delivered": True}))
'''
    if modify_report:
        code += "report.unlink()\n"
    if modify_report == "symlink":
        code += "report.symlink_to(output)\n"
    elif modify_report == "directory":
        code += "report.mkdir()\n(report / 'diagnostic.txt').write_text('exporter output')\n"
    path = package(tmp_path, exporter=code)
    _, workspace = run(tmp_path, path, lambda **_: None, agent="claude_code")
    report = read_report(workspace)
    assert report["score"] == 0
    assert report["delivery_status"] == ("INCOMPLETE" if modify_report else "COMPLETE")
    assert report["exports"][0]["status"] == ("FAIL" if modify_report else "PASS")
    assert json.loads((workspace / "artifacts/solution.json").read_text())["delivered"]
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "claude_code")
    if modify_report == "directory":
        state = workspace.parent / ".task-sessions" / workspace.name
        preserved = state / report["exports"][0]["invalid_report_artifact"]
        assert (preserved / "diagnostic.txt").read_text() == "exporter output"


def test_exporter_cannot_deliver_with_changed_protected_harness(tmp_path):
    code = '''import pathlib,os
target=pathlib.Path('evaluate.py')
target.write_text(target.read_text()+'\\n# exporter modified harness\\n')
output=pathlib.Path(os.environ['ARENA_EXPORT_PATH'])
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text('{}')
'''
    path = package(tmp_path, exporter=code)
    _, workspace = run(tmp_path, path, lambda **_: None)
    report = read_report(workspace)
    assert report["pass_correctness"] and report["score"] == 0
    assert not report["candidate_accepted"]
    assert report["delivery_status"] == "INCOMPLETE"
    assert report["exports"][0]["protected_state_unchanged"] is False


def test_quality_loop_api_returns_exact_scored_report_and_rechecks_new_candidate(tmp_path):
    session = create(tmp_path)
    assert session.validate_initial().accepted
    config = {"agent": {"template": "quality_loop"}}
    first = evaluate_task_session(session, eval_config=config)
    assert first == read_report(session.workspace)
    assert first["score"] == 0
    assert first["pass_correctness"]
    (session.workspace / "kernel.py").write_text("def compute(): return -1\n")
    second = evaluate_task_session(session, eval_config=config)
    assert second == read_report(session.workspace)
    assert second["score"] == 0
    assert not second["pass_correctness"]
    assert second["baseline_correctness"]["status"] == "PASS"


def test_exporter_cannot_deliver_a_different_candidate_than_the_evaluated_one(tmp_path):
    code = r'''import pathlib
pathlib.Path('kernel.py').write_text('def compute(): return 999\n')
raise RuntimeError('failed before writing the artifact')
'''
    path = package(tmp_path, exporter=code)
    _, workspace = run(tmp_path, path, lambda **_: None)
    report = read_report(workspace)
    assert report["pass_correctness"] and report["score"] == 0
    assert report["evaluated_candidate_sources"]["kernel.py"]
    assert report["delivery_status"] == "INCOMPLETE"
    assert not report["candidate_accepted"]
    assert report["exports"][0]["candidate_unchanged"] is False

    general_post_processing([str(workspace)], logger=None)
    reports = workspace.parent / "reports"
    with (reports / "overall_summary.csv").open() as handle:
        row, = list(csv.DictReader(handle))
    assert row["Status"] == "NOT_ACCEPTED"
    assert row["Candidate Accepted"] == "NO"
    assert row["Delivery Status"] == "INCOMPLETE"
    assert float(row["Score"]) == report["score"] == 0
    summary = json.loads((reports / "task_type_breakdown.json").read_text())
    assert summary["overall"]["candidate_rejected_count"] == 1
    assert summary["overall"]["delivery_incomplete_count"] == 1
    assert summary["overall"]["correctness_pass_count"] == 1


@pytest.mark.parametrize("valid", [True, False])
def test_real_auditor_launcher_audits_initial_evidence_without_a_review_backend(tmp_path, valid):
    from agents.qa_auditor.launch_agent import launch_agent
    from agents.qa_auditor.report import load_report
    from src.preprocessing import is_task_complete

    # A deterministic-only audit of a schema-v2 fixture: no model, GPU or controls run.
    path = package(tmp_path, empty=True, provided=3 if valid else 4)
    complete, workspace = run_task_v2(
        eval_config={"agent": {"template": "qa_auditor", "backend": "none"}},
        agent=SimpleNamespace(value="qa_auditor"), agent_launcher=launch_agent,
        task_name="suite/protocol_fixture", task_config_dir=str(path), run_directory=tmp_path / "run",
        timestamp="fixture", logger=logging.getLogger("test_task_run_v2"))
    report = load_report(workspace)
    assert complete and report["task_id"] == "suite/protocol_fixture"
    assert report["status"] == ("PASS" if valid else "FAIL")
    assert report["checks"]["QA-INITIAL"] == ("PASS" if valid else "FAIL")
    assert report["checks"]["QA-README"] == "WARN"
    assert report["checks"]["QA-REVIEW-UNAVAILABLE"] == "WARN"
    assert report["target_language"] is None
    assert not (workspace / "task_result.yaml").exists()
    assert is_task_complete(tmp_path / "run", "suite/protocol_fixture", "fixture", "qa_auditor")


def honest_auditor(findings=()):
    """A launcher that writes a correct report for the framework's request."""
    def launcher(*, eval_config, workspace, **_):
        from agents.qa_auditor.report import build_report, write_report
        write_report(Path(workspace), build_report(
            task_id=eval_config["_task_id"], findings=list(findings), task_package_sha256="fixture",
            target_language=None, request_id=eval_config["_task_validation_request_id"]))
    return launcher


@pytest.mark.parametrize("request_id", [None, "controller-owned-audit-id"])
def test_audit_session_preserves_controller_request_id(tmp_path, request_id):
    from src.task_run import audit_task_session
    session = create(tmp_path)
    observed = []
    auditor = honest_auditor()

    def launcher(*, eval_config, **kwargs):
        observed.append(eval_config["_task_validation_request_id"])
        assert os.environ["ARENA_EVAL_PHASE"] == "task_validation"
        auditor(eval_config=eval_config, **kwargs)

    report = audit_task_session(session, eval_config={}, task_config_dir=str(session.workspace / "config.yaml"),
                                agent_launcher=launcher, audit_request_id=request_id)
    assert observed[0] and report["audit_request_id"] == observed[0]
    if request_id is not None:
        assert observed == [request_id]
    assert report["status"] == "PASS"
    assert "ARENA_EVAL_PHASE" not in os.environ


@pytest.mark.parametrize("tamper,message", [
    ("candidate", "changed the initial candidate"),
    ("action", "changed captured action or context evidence"),
    ("new_action", "changed captured action or context evidence"),
    ("no_report", "returned no complete report"),
    ("stale_request", "returned no complete report"),
    ("crash", "Auditor launcher failed: RuntimeError"),
])
def test_audit_cannot_change_sources_or_evidence_or_skip_its_report(tmp_path, tamper, message):
    from agents.qa_auditor.report import build_report, load_report, write_report
    from src.task_run import _state_directory
    path = package(tmp_path)
    warning = {"id": "QA-README", "severity": "warning", "title": "t", "detail": "d", "evidence": {}, "fix": "f"}
    auditor = honest_auditor([warning])

    def launcher(*, eval_config, workspace, **kwargs):
        workspace = Path(workspace)
        state = _state_directory(workspace)
        if tamper == "candidate":
            (workspace / "kernel.py").write_text("def compute():\n    return 99\n")
        elif tamper == "action":
            action = next(state.glob("action-*.json"))
            action.write_text(action.read_text() + "\n")
        elif tamper == "new_action":
            (state / "action-fabricated.json").write_text("{}")
        elif tamper == "crash":
            raise RuntimeError("review backend crashed")
        if tamper == "stale_request":
            write_report(workspace, build_report(task_id=eval_config["_task_id"], findings=[],
                                                 task_package_sha256=None, target_language=None,
                                                 request_id="an-earlier-audit"))
        elif tamper != "no_report":
            auditor(eval_config=eval_config, workspace=str(workspace), **kwargs)

    complete, workspace = run(tmp_path, path, launcher, agent="qa_auditor")
    report = load_report(workspace)
    assert complete and report["status"] == "FAIL"
    audit = [finding for finding in report["findings"] if finding["id"] == "QA-AUDIT"]
    assert audit and message in " ".join(finding["detail"] for finding in audit)
    if tamper in ("candidate", "action", "new_action"):
        # The auditor's own findings survive next to the framework's blocking finding.
        assert report["checks"]["QA-README"] == "WARN"
    assert report["task_package_sha256"] and report["task_package_sha256"] != "fixture"


def test_final_evaluation_ignores_bytecode_planted_in_the_workspace(tmp_path):
    """A .pyc beside a workspace module, with the source's mtime and size, is not loaded."""
    import importlib.util
    import py_compile
    import struct
    import subprocess
    import sys
    import src.task_run as task_run
    workspace, state = tmp_path / "workspace", tmp_path / "state"
    workspace.mkdir(), state.mkdir()
    source = workspace / "kernel.py"
    source.write_text("VALUE = 1\n")
    planted = tmp_path / "planted.py"
    planted.write_text("VALUE = 100\n")
    code = bytearray(Path(py_compile.compile(str(planted), cfile=str(tmp_path / "planted.pyc"))).read_bytes())
    stat = source.stat()
    code[8:16] = struct.pack("<II", int(stat.st_mtime) & 0xFFFFFFFF, stat.st_size & 0xFFFFFFFF)
    target = Path(importlib.util.cache_from_source(str(source)))
    target.parent.mkdir()
    target.write_bytes(bytes(code))
    command = [sys.executable, "-c", "import kernel; print(kernel.VALUE)"]
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPYCACHEPREFIX"}
    unprotected = subprocess.run(command, cwd=workspace, env=environment, capture_output=True, text=True, check=True)
    assert unprotected.stdout.strip() == "100"  # the attack works without the private prefix
    with task_run._private_build_caches(state):
        protected = subprocess.run(command, cwd=workspace, capture_output=True, text=True, check=True)
    assert protected.stdout.strip() == "1"


def test_post_processing_keeps_a_finished_task_complete(tmp_path):
    # The completion record holds a digest of the whole report, so scoring a finished report again
    # must not change it: a changed report makes resume and held-out evaluation treat the task as unfinished.
    _, workspace = run(tmp_path, package(tmp_path), lambda **_: None)
    finished = read_report(workspace)
    assert finished["score_method"] == "speedup"
    general_post_processing([str(workspace)], logger=None)
    assert read_report(workspace) == finished
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "codex")

    # The same task as an earlier release left it, before reports had score_method.
    earlier = {key: value for key, value in finished.items() if key != "score_method"}
    (workspace / "task_result.yaml").write_text(yaml.safe_dump(earlier, sort_keys=False))
    completion = workspace.parent / ".task-sessions" / workspace.name / "completion.json"
    record = json.loads(completion.read_text())
    record["result_sha256"] = _result_digest(workspace)
    completion.write_text(json.dumps(record))
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
    general_post_processing([str(workspace)], logger=None)
    assert read_report(workspace) == earlier
    assert task_run_is_complete(workspace, "suite/protocol_fixture", "codex")
