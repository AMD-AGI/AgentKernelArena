"""An agent is never given a task's roofline.

No workspace, session record or instruction holds the roofline's times; the evaluator reads them
from the task package and refuses to score a task whose roofline it cannot read. The run fixtures
are CPU processes with synthetic timings, not GPU evidence.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import yaml

from src.evaluator import evaluate_task_session
from src.preprocessing import setup_workspace
from src.prompt_builder import prompt_builder
from src.score import roofline_progress, task_result_scoring
from src.task_contract import ROOFLINE_FILE, load_task_contract, render_workspace
from src.task_materialization import (
    MaterializationError, load_materialization_record, materialization_state_directory, task_package_sha256,
)
from src.task_run import _evaluation_journal, _withhold_final_report, run_task_v2, task_run_is_complete
from src.task_session import TaskSession
from src.task_spec import ROOFLINE_SCHEMA, TaskConfigError, TaskSpec, load_task_spec
from tests.test_task_session_v2 import RUNNER

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "tasks/triton/normalization/rms_norm/bf16_h8192"
PILOT_ID = "triton/normalization/rms_norm/bf16_h8192"
LOG = logging.getLogger(__name__)
FIELDS = ("estimate_us", "bound_us", "data_dependent")


def _package(tmp_path: Path) -> tuple[Path, dict, list[str]]:
    """A copy of the pilot task whose roofline holds times that occur nowhere else."""
    package = tmp_path / "package"
    shutil.copytree(PILOT, package)
    workloads = json.loads((package / "workloads.json").read_text())
    timed = [case["id"] for case in workloads["cases"] if "performance" in case["checks"]]
    roofline = {"schema": ROOFLINE_SCHEMA, "version": "hidden.1", "arch": "gfx950", "method": "test",
                "cases": {case_id: {"estimate_us": 7919.03125 + 16 * index, "bound_us": 4099.015625 + 16 * index}
                          for index, case_id in enumerate(timed)}}
    roofline["cases"][timed[0]]["data_dependent"] = True
    (package / ROOFLINE_FILE).write_text(json.dumps(roofline, indent=2) + "\n")
    times = [json.dumps(case[key]) for case in roofline["cases"].values() for key in ("estimate_us", "bound_us")]
    return package, roofline, [*times, *FIELDS]


def _materialize(package: Path, tmp_path: Path, language: str = "triton") -> Path:
    return setup_workspace(str(package / "task.yaml"), tmp_path / "runs", "stamp", LOG, task_name=PILOT_ID,
                           target_language=language)


def _leaks(root: Path, words: list[str]) -> list[tuple[str, str]]:
    found = [(path.relative_to(root).as_posix(), "file") for path in root.rglob(ROOFLINE_FILE)]
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            found += [(path.relative_to(root).as_posix(), word) for word in words if word.encode() in data]
    return found


@pytest.mark.parametrize("language", ["triton", "hip"])
def test_no_file_of_a_run_that_an_agent_may_read_holds_the_roofline(tmp_path, language):
    package, roofline, words = _package(tmp_path)
    assert {name for name, _ in _leaks(package, words)} == {ROOFLINE_FILE}   # the check finds the times
    workspace = _materialize(package, tmp_path, language)
    spec = load_task_spec(package / "task.yaml", task_id=PILOT_ID, target_language=language)
    session = TaskSession.create(spec, workspace, workspace.parent / ".task-sessions" / workspace.name)
    # The workspace, the frozen baseline and the session's records (the agent's context files are
    # written from the same execution record), and the materialization record.
    assert _leaks(workspace, words) == []
    assert _leaks(session.state_directory, words) == []
    assert _leaks(materialization_state_directory(workspace), words) == []
    assert not any(word in json.dumps(spec.to_mapping()) for word in words)
    config = yaml.safe_load((workspace / "config.yaml").read_text())
    assert config["contract"]["roofline_version"] == "hidden.1" and "roofline" not in config["contract"]
    assert ROOFLINE_FILE not in config["baseline"]["source_files"]
    record = load_materialization_record(workspace)
    assert ROOFLINE_FILE not in record["protected_files"]
    assert (workspace / "workloads.json").is_file() and (workspace / "README.md").is_file()
    # The instructions and the prompt built from them still say what is scored, without the times.
    document = (workspace / "_aka_eval/CANDIDATE.md").read_text()
    assert "## Score" in document and "the lower the time of each performance case, the higher the score" in document
    prompt = prompt_builder(str(package / "task.yaml"), workspace,
                            {"target_gpu_model": "MI355X", "_task_id": PILOT_ID}, LOG)
    assert "These estimates are the evaluator's and are not given to you" in prompt
    assert ROOFLINE_FILE not in prompt and not any(word in prompt for word in words)
    # The evaluator's side: the package's record, and the package identity still covers the file.
    assert session.spec.roofline == roofline == load_task_contract(package / "task.yaml", task_id=PILOT_ID).roofline
    assert record["task_package_sha256"] == task_package_sha256(package)
    before = record["task_package_sha256"]
    roofline["cases"][next(iter(roofline["cases"]))]["estimate_us"] += 1.0
    (package / ROOFLINE_FILE).write_text(json.dumps(roofline, indent=2) + "\n")
    assert task_package_sha256(package) != before


def test_a_resumed_task_is_scored_against_the_package_and_refuses_a_changed_roofline(tmp_path):
    package, roofline, words = _package(tmp_path)
    workspace = _materialize(package, tmp_path)
    state = workspace.parent / ".task-sessions" / workspace.name
    TaskSession.create(load_task_spec(package / "task.yaml", task_id=PILOT_ID, target_language="triton"),
                       workspace, state)
    # The next invocation: the same workspace, the specification loaded from the package again.
    assert _materialize(package, tmp_path) == workspace
    spec = load_task_spec(package / "task.yaml", task_id=PILOT_ID, target_language="triton")
    resumed = TaskSession.load(spec, workspace, state)
    assert resumed.spec.roofline == roofline
    assert _leaks(workspace, words) == [] and _leaks(state, words) == []
    # What the session saved names the roofline and cannot stand in for it.
    saved = TaskSpec.from_mapping(json.loads((state / "task_spec.json").read_text()), task_id=PILOT_ID)
    assert saved.roofline_version == "hidden.1"
    with pytest.raises(TaskConfigError, match="load the task from its package"):
        TaskSession.load(saved, workspace, state, read_only=True).spec.roofline
    # A roofline edited between invocations is another package: the run does not continue on it.
    changed = json.loads(json.dumps(roofline))
    changed["cases"][next(iter(changed["cases"]))]["estimate_us"] += 1.0
    (package / ROOFLINE_FILE).write_text(json.dumps(changed, indent=2) + "\n")
    with pytest.raises(MaterializationError, match="package"):
        _materialize(package, tmp_path)


def test_rendering_takes_a_copied_roofline_out_of_the_workspace(tmp_path):
    workspace = tmp_path / "ws"
    shutil.copytree(PILOT, workspace)
    assert (workspace / ROOFLINE_FILE).is_file()
    generated = render_workspace(PILOT, workspace, task_id=PILOT_ID, target_language="triton")
    assert not (workspace / ROOFLINE_FILE).exists() and ROOFLINE_FILE not in generated
    assert not any(word in (workspace / name).read_text() for word in FIELDS
                   for name in ("config.yaml", "_aka_eval/contract.json", "_aka_eval/CANDIDATE.md"))
    # A workspace is a copy: the renderer never removes the package's own file.
    package = tmp_path / "package"
    shutil.copytree(PILOT, package)
    with pytest.raises(TaskConfigError, match="not the package itself"):
        render_workspace(package, package, task_id=PILOT_ID, target_language="triton")
    assert (package / ROOFLINE_FILE).read_bytes() == (PILOT / ROOFLINE_FILE).read_bytes()
    blocked = tmp_path / "blocked"
    shutil.copytree(PILOT, blocked)
    (blocked / ROOFLINE_FILE).unlink()
    (blocked / ROOFLINE_FILE).mkdir()
    with pytest.raises(TaskConfigError, match="must be a file"):
        render_workspace(PILOT, blocked, task_id=PILOT_ID, target_language="triton")


# --- The evaluator --------------------------------------------------------------------------------

ROOFLINE = {"schema": ROOFLINE_SCHEMA, "version": "fixture.1", "arch": "gfx950", "method": "fixture",
            "cases": {"one": {"estimate_us": 25.0, "bound_us": 12.5}}}


@pytest.fixture
def cpu_runtime(monkeypatch):
    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)


def _session(tmp_path: Path, *, held: bool, named: bool = True) -> TaskSession:
    """A CPU task whose candidate runs twice as fast as its baseline (100 us), resolved as schema v3.

    ``named``: the task's execution record names a roofline version; ``held``: the specification
    also holds the roofline's record, as one loaded from the task package does.
    """
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "evaluate.py").write_text(RUNNER.replace(
        "execution_time_ms=0.1", "execution_time_ms=(0.1 if role == 'baseline' else 0.05)"))
    (workspace / "kernel.py").write_text("def compute():\n    return 3\n")
    config = {"schema_version": 2,
              "candidate": {"language": "hip", "initial_state": "implemented", "editable": ["kernel.py"],
                            "entrypoints": [{"file": "kernel.py", "kind": "function", "symbol": "compute"}]},
              "evaluation": {"runner": [sys.executable, "evaluate.py"]},
              "contract": {"schema_version": 3, "task_file": "task.yaml", "target_language": "hip",
                           **({"roofline_version": ROOFLINE["version"]} if named else {})}}
    spec = TaskSpec.from_mapping(config, task_id="suite/cpu_fixture")
    if held:
        spec = spec.with_roofline(ROOFLINE)
    session = TaskSession.create(spec, workspace, tmp_path / "framework-state")
    assert session.validate_initial().accepted
    return session


def test_the_evaluator_scores_progress_toward_the_package_roofline(tmp_path, cpu_runtime):
    session = _session(tmp_path, held=True)
    # Before the final evaluation nothing the agent can read holds the times.
    words = ["25.0", "12.5", *FIELDS]
    assert _leaks(session.workspace, words) == []
    for name in ("task_spec.json", "agent_context.json", "validation_context.json"):
        text = (session.state_directory / name).read_text()
        assert "fixture.1" in text and not any(word in text for word in FIELDS)
    report = evaluate_task_session(session, eval_config={"agent": {"template": "codex"}})
    assert report["pass_compilation"] and report["pass_correctness"]
    assert report["speedup_ratio"] == pytest.approx(2.0)
    assert report["score_method"] == "roofline_progress" and report["roofline"] == ROOFLINE
    expected = roofline_progress(report["interleaved_rounds"], ROOFLINE, None, blank_start=False)
    assert report["score"] == pytest.approx(expected["score"])
    assert report["score"] == pytest.approx(0.4857, abs=1e-4)
    assert report["roofline_score"]["progress"] == pytest.approx(expected["progress"])
    assert report["score"] != pytest.approx(0.475)                      # not the speedup score of 2x
    # The report holds the roofline. An agent launched in this workspace again (a resumed task whose
    # earlier invocation ended after its final evaluation) does not find it there.
    assert "estimate_us" in (session.workspace / "task_result.yaml").read_text()
    assert _evaluation_journal(session, {"gpu_arch": "gfx950"}, session.workspace, session.state_directory,
                               None) is None                            # the CPU fixture has no v3 evaluator
    assert _leaks(session.workspace, list(FIELDS)) == []
    kept, = session.state_directory.glob("task-result-before-resume-*.yaml")
    assert yaml.safe_load(kept.read_text()) == report


def test_the_evaluator_fails_closed_without_the_roofline(tmp_path, cpu_runtime):
    """A specification that names a roofline but came without it is not scored by speedup instead."""
    session = _session(tmp_path, held=False)
    report = evaluate_task_session(session, eval_config={"agent": {"template": "codex"}})
    assert report["score"] == 0 and report["speedup_ratio"] == 0
    assert not report["pass_compilation"] and not report["pass_correctness"]
    assert "roofline" in report["framework_error"] and "load the task from its package" in report["framework_error"]
    assert "roofline" not in report and "roofline_score" not in report
    # The report still names the task's method: its 0 is a failed progress score, not a speedup score.
    assert report["score_method"] == "roofline_progress"
    assert task_result_scoring(str(session.workspace)) == 0
    assert yaml.safe_load((session.workspace / "task_result.yaml").read_text()) == report


@pytest.mark.parametrize("case", ["package_without_roofline", "roofline_of_another_gpu"])
def test_a_task_without_a_roofline_for_this_gpu_keeps_the_speedup_score(tmp_path, cpu_runtime, monkeypatch, case):
    """The two documented speedup cases: a package that ships no roofline, and a roofline whose
    times hold for another GPU architecture than the one the task runs on."""
    other_gpu = case == "roofline_of_another_gpu"
    if other_gpu:
        monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
            "gpu_arch": "gfx942", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    session = _session(tmp_path, held=other_gpu, named=other_gpu)
    report = evaluate_task_session(session, eval_config={"agent": {"template": "codex"}})
    assert report["pass_compilation"] and report["pass_correctness"] and "framework_error" not in report
    assert report["speedup_ratio"] == pytest.approx(2.0)
    assert report["score_method"] == "speedup" and report["score"] == pytest.approx(1 - 1.05 / 2.0)
    assert "roofline" not in report and "roofline_score" not in report
    assert _leaks(session.workspace, list(FIELDS)) == []
    # Scoring the report again keeps the method and the score.
    assert task_result_scoring(str(session.workspace)) == pytest.approx(report["score"])
    assert yaml.safe_load((session.workspace / "task_result.yaml").read_text()) == report


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_a_link_at_the_report_path_does_not_receive_the_final_report(tmp_path, cpu_runtime, alias):
    """The report is a new file put in place of whatever is at its path, before the first write too."""
    session = _session(tmp_path, held=True)
    report_path, other = session.workspace / "task_result.yaml", session.workspace / "notes.txt"
    if alias == "symlink":
        other.write_text("notes\n")
        report_path.symlink_to(other.name)
    else:
        report_path.write_text("notes\n")
        os.link(report_path, other)
    report = evaluate_task_session(session, eval_config={"agent": {"template": "codex"}})
    assert report["score_method"] == "roofline_progress" and report["score"] > 0
    assert report_path.is_file() and not report_path.is_symlink() and report_path.stat().st_nlink == 1
    assert yaml.safe_load(report_path.read_text()) == report and report["roofline"] == ROOFLINE
    # The other name holds what it held. Once the report is withheld from a resumed agent, no file
    # of the workspace shows the roofline, and no unfinished copy of the report is left beside it.
    assert other.read_text() == "notes\n"
    _withhold_final_report(session.workspace, session.state_directory)
    assert _leaks(session.workspace, list(FIELDS)) == []
    assert not list(session.workspace.glob(".task_result.yaml.*"))


def test_an_earlier_final_report_leaves_the_workspace_and_is_kept(tmp_path):
    workspace, state = tmp_path / "workspace", tmp_path / "state"
    workspace.mkdir()
    state.mkdir()
    _withhold_final_report(workspace, state)                            # a first launch: nothing to take out
    assert list(state.iterdir()) == []
    report = yaml.safe_dump({"score": 0.4, "roofline": ROOFLINE})
    (workspace / "task_result.yaml").write_text(report)
    _withhold_final_report(workspace, state)
    kept, = state.iterdir()
    assert kept.read_text() == report and not (workspace / "task_result.yaml").exists()
    (workspace / "task_result.yaml").symlink_to(kept)
    _withhold_final_report(workspace, state)
    assert not os.path.lexists(workspace / "task_result.yaml")
    assert [path.read_text() for path in state.iterdir()] == [report]
    # A report cut off while it was being written: its text does not stay under the temporary name.
    (workspace / ".task_result.yaml.0123abcd.tmp").write_text(report)
    (workspace / "notes.txt").write_text("kept\n")
    # A completion record of the earlier result does not outlive it: the reports go by that record.
    (state / "completion.json").write_text("{}")
    _withhold_final_report(workspace, state)
    assert [path.name for path in workspace.iterdir()] == ["notes.txt"]
    assert not (state / "completion.json").exists() and [path.read_text() for path in state.iterdir()] == [report]


# --- A whole run ------------------------------------------------------------------------------------

# Stands in for the generated evaluator of a schema-v3 workspace: the task's cases, synthetic times.
V3_RUNNER = '''import json, pathlib, sys
args = sys.argv[1:]
role, action = ("task", "validate-task") if args == ["validate-task"] else args
workloads = json.loads(pathlib.Path("workloads.json").read_text())["cases"]
fast = role == "candidate" and "# FAST" in pathlib.Path("solution/kernel.py").read_text()
def case(item):
    return {"test_case_id": item["id"], "shape": [2], "dtype": "float32", "status": "PASS"}
report = {"protocol": "arena-eval-v1", "role": role, "action": action, "status": "PASS", "cases": []}
if role == "task":
    report["cases"] = [dict(case(item), checks=item["checks"]) for item in workloads]
    report["metadata"] = {"candidate_state": "implemented"}
elif action == "correctness":
    report["cases"] = [case(item) for item in workloads if "correctness" in item["checks"]]
elif action == "performance":
    report["cases"] = [dict(case(item), execution_time_ms=50.0 if fast else 100.0, benchmark_method="cuda_graph")
                       for item in workloads if "performance" in item["checks"]]
print("ARENA_EVAL_RESULT=" + json.dumps(report))
'''


@pytest.fixture
def cpu_evaluator(monkeypatch, cpu_runtime):
    """Materialized v3 workspaces get the CPU stand-in for the GPU evaluator."""
    from src import task_contract

    real = task_contract.render_workspace

    def render(task_root, workspace, **kwargs):
        generated = real(task_root, workspace, **kwargs)
        (Path(workspace) / "_aka_eval/evaluate.py").write_text(V3_RUNNER)
        return generated

    monkeypatch.setattr(task_contract, "render_workspace", render)


def _run(tmp_path, package, launcher, agent="codex", **settings):
    config = {"agent": {"template": agent, **settings}, "target_language": "triton", "agent_sandbox": "none"}
    return run_task_v2(eval_config=config, agent=SimpleNamespace(value=agent), agent_launcher=launcher,
                       task_name=PILOT_ID, task_config_dir=str(package / "task.yaml"),
                       run_directory=tmp_path / "run", timestamp="fixture", logger=LOG)


def _scored_by_progress(workspace, roofline):
    report = yaml.safe_load((workspace / "task_result.yaml").read_text())
    assert report["candidate_accepted"] and report["speedup_ratio"] == pytest.approx(2.0)
    assert report["score_method"] == "roofline_progress" and report["roofline"] == roofline
    expected = roofline_progress(report["interleaved_rounds"], roofline, report.get("case_weights"),
                                 blank_start=False)["score"]
    assert report["score"] == pytest.approx(expected) and 0.2 < report["score"] < 0.3
    return report


def test_a_run_and_its_resumption_score_by_progress_and_show_the_agent_no_roofline(tmp_path, cpu_evaluator):
    package, roofline, words = _package(tmp_path)
    seen = []

    def launcher(**kwargs):
        workspace = Path(kwargs["workspace"])
        context_file = Path(os.environ["ARENA_TASK_CONTEXT"])
        context = json.loads(context_file.read_text())
        seen.append({"leaks": _leaks(workspace, words) + _leaks(Path(context["baseline_workspace"]), words),
                     "context": [word for word in words if word in context_file.read_text()],
                     "report": os.path.lexists(workspace / "task_result.yaml")})
        kernel = workspace / "solution/kernel.py"
        kernel.write_text(kernel.read_text() + "\n# FAST\n")

    complete, workspace = _run(tmp_path, package, launcher)
    assert complete and seen == [{"leaks": [], "context": [], "report": False}]
    first = _scored_by_progress(workspace, roofline)
    # The same task again, as when an invocation ended after its final evaluation: the agent's
    # workspace no longer holds that evaluation's report, and the new one is scored the same way.
    state = workspace.parent / ".task-sessions" / workspace.name
    (state / "completion.json").unlink()
    assert not task_run_is_complete(workspace, PILOT_ID, "codex")
    complete, again = _run(tmp_path, package, launcher)
    assert complete and again == workspace and seen[1] == {"leaks": [], "context": [], "report": False}
    assert _scored_by_progress(workspace, roofline)["score"] == pytest.approx(first["score"])
    assert task_run_is_complete(workspace, PILOT_ID, "codex")
    kept, = state.glob("task-result-before-resume-*.yaml")
    assert yaml.safe_load(kept.read_text())["roofline"] == roofline


def test_an_eval_only_run_scores_by_progress_toward_the_package_roofline(tmp_path, cpu_evaluator):
    from agents.eval_only import launch_agent as eval_only

    package, roofline, words = _package(tmp_path)
    solution = tmp_path / "solutions" / PILOT_ID / "solution/kernel.py"
    solution.parent.mkdir(parents=True)
    solution.write_text((package / "baseline/kernel.py").read_text() + "\n# FAST\n")
    complete, workspace = _run(tmp_path, package, eval_only.launch_agent, agent="eval_only",
                               source_dir=str(tmp_path / "solutions"))
    assert complete
    report = _scored_by_progress(workspace, roofline)
    assert report["agent_execution"]["status"] == "COMPLETED"
    assert not (workspace / ROOFLINE_FILE).exists()


# --- The other files the final evaluation leaves in the workspace -----------------------------------

def test_the_final_evaluation_replaces_a_link_or_a_pipe_at_its_performance_records(tmp_path, cpu_runtime):
    """The workspace is the agent's: what it left where the evaluation writes is replaced, not written through."""
    import threading

    session = _session(tmp_path, held=True)
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text("kept\n")
    (session.workspace / "baseline_perf.yaml").symlink_to(elsewhere)
    os.mkfifo(session.workspace / "optimized_perf.yaml")                # opening it to write waits for a reader
    reports = []
    worker = threading.Thread(target=lambda: reports.append(evaluate_task_session(
        session, eval_config={"agent": {"template": "codex"}})), daemon=True)
    worker.start()
    worker.join(120)
    assert not worker.is_alive(), "the final evaluation is waiting on a file of the workspace"
    report, = reports
    assert report["score_method"] == "roofline_progress" and report["score"] == pytest.approx(0.4857, abs=1e-4)
    for name in ("baseline_perf.yaml", "optimized_perf.yaml"):
        record = session.workspace / name
        assert record.is_file() and not record.is_symlink()
        assert yaml.safe_load(record.read_text())["test_cases"][0]["test_case_id"] == "one"
    assert elsewhere.read_text() == "kept\n"
    assert not list(session.workspace.glob(".*.tmp"))
