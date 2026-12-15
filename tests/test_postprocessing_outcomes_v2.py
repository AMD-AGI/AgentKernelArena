"""Synthetic reporting fixtures; these scores are not GPU validation evidence."""
import csv
import json

import pytest
import yaml

from src.postprocessing import general_post_processing
from src.visualization import build_data
from src.tools.compare_runs import compare_overall, compare_task_types


@pytest.mark.parametrize("recover_from_text", [False, True])
def test_final_outcomes_survive_all_report_formats_without_changing_scores(
    tmp_path, monkeypatch, recover_from_text,
):
    # A positive score exercises the four-decimal report and dashboard formats.
    speedup, expected_score = 1.1, 1 / 22  # 1 - 1.05/1.1, reported as 0.0455
    run = tmp_path / "workspace_MI355X_codex" / "run_20260916_120000"
    # Legacy results have numerical evidence, but no evidence of final acceptance.
    fixtures = [
        ("SIKL-task/accepted", True, "COMPLETE", True, "ACCEPTED"),
        ("SIKL-task/export_failed", True, "INCOMPLETE", True, "INCOMPLETE"),
        ("SIKL-task/export_mutated", False, "INCOMPLETE", True, "NOT_ACCEPTED"),
        ("normalization/rms_norm/rejected", False, "NOT_ACCEPTED", False, "NOT_ACCEPTED"),
        ("normalization/rms_norm/legacy", None, None, True, "PASS"),
    ]
    workspaces = []
    executions = [("COMPLETED", True), ("FAILED", True), ("FAILED", False),
                  ("NOT_RUN", None), (None, None)]
    sandboxes = ["enforced", "mixed", "not_applied", "some later status", None]
    for (task_name, accepted, delivery, correct, _), (execution, changed), sandbox in zip(
            fixtures, executions, sandboxes):
        workspace = run / task_name.replace("/", "_")
        workspace.mkdir(parents=True)
        result = {
            "task_name": task_name, "pass_compilation": True,
            "pass_correctness": correct, "base_execution_time": 10.0,
            "best_optimized_execution_time": 10.0 / speedup,
            "benchmark_method_consistent": True, "speedup_ratio": speedup if correct else 0.0,
        }
        if accepted is not None:
            result.update(candidate_accepted=accepted, delivery_status=delivery)
        if execution is not None:
            result["agent_execution"] = {"status": execution, "candidate_changed": changed}
        if sandbox is not None:
            result["agent_sandbox"] = {"mode": "auto", "status": sandbox}
        (workspace / "task_result.yaml").write_text(yaml.safe_dump(result))
        workspaces.append(str(workspace))

    general_post_processing(workspaces, logger=None)
    reports = run / "reports"
    summary = json.loads((reports / "task_type_breakdown.json").read_text())
    overall = summary["overall"]
    assert overall["total_score"] == pytest.approx(4 * expected_score)
    assert overall["correctness_pass_count"] == 4
    assert overall["valid_speedup_count"] == 4
    expected_counts = {
        "candidate_accepted_count": 2, "candidate_rejected_count": 2,
        "candidate_acceptance_unknown_count": 1, "delivery_complete_count": 1,
        "delivery_incomplete_count": 2, "delivery_not_accepted_count": 1,
        "delivery_unknown_count": 1,
        "agent_completed_count": 1, "agent_failed_count": 2,
        "agent_not_run_count": 1, "agent_execution_unknown_count": 1,
        "candidate_changed_count": 2, "candidate_unchanged_count": 1,
        "candidate_change_unknown_count": 2,
        "agent_sandbox_enforced_count": 1, "agent_sandbox_mixed_count": 1,
        "agent_sandbox_not_applied_count": 1, "agent_sandbox_off_count": 0,
        "agent_sandbox_unknown_count": 2,
    }
    for key, count in expected_counts.items():
        assert overall[key] == count
        assert sum(group[key] for group in summary["task_types"].values()) == count
    assert summary["task_types"]["normalization"]["candidate_acceptance_unknown_count"] == 1
    assert summary["task_types"]["SIKL-task"]["candidate_rejected_count"] == 1

    csv_path = reports / "overall_summary.csv"
    with csv_path.open() as handle:
        rows = {row["Task Name"]: row for row in csv.DictReader(handle)}
    text_rows = build_data.load_status_map(reports / "overall_report.txt")
    report_text = (reports / "overall_report.txt").read_text()
    assert "Sandbox: mixed" in report_text and "  mixed:                1" in report_text
    for (name, accepted, delivery, correct, status), (execution, changed), sandbox in zip(
            fixtures, executions, sandboxes):
        row = rows[name]
        assert row["Agent Sandbox"] == (sandbox if sandbox in ("enforced", "mixed", "not_applied") else "N/A")
        assert row["Status"] == text_rows[name]["status"] == status
        assert row["Candidate Accepted"] == ("N/A" if accepted is None else "YES" if accepted else "NO")
        assert row["Delivery Status"] == (delivery or "N/A")
        assert row["Agent Execution"] == (execution or "N/A")
        assert row["Candidate Changed"] == ("N/A" if changed is None else "YES" if changed else "NO")
        expected = round(expected_score, 4) if correct else 0.0
        assert float(row["Score"]) == text_rows[name]["score_from_report"] == expected
        assert text_rows[name]["candidateAccepted"] is accepted
        assert text_rows[name]["deliveryStatus"] == delivery

    if recover_from_text:
        # The dashboard supports recovering detail rows missing from the CSV.
        csv_path.write_text(csv_path.read_text().splitlines()[0] + "\n")
    monkeypatch.setattr(build_data, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(build_data, "REPORTS_ROOT", tmp_path / ".visualization/reports")
    dataset = build_data.build_dataset(include_workspace_runs=True)
    report, = dataset["reports"]
    assert report["overall"]["candidate_accepted_count"] == 2
    tasks = {task["taskName"]: task for task in report["tasks"]}
    for name, accepted, delivery, correct, status in fixtures:
        assert tasks[name]["status"] == status
        assert tasks[name]["candidateAccepted"] is accepted
        assert tasks[name]["deliveryStatus"] == delivery
        assert tasks[name]["score"] == (round(expected_score, 4) if correct else 0.0)


def test_execution_comparison_keeps_absent_historical_counts_unknown():
    old = {"overall": {}}
    new = {"overall": {"agent_failed_count": 2, "candidate_unchanged_count": 1}}
    lines = compare_overall(old, new)
    failure = next(line for line in lines if line.startswith("Agent failed"))
    assert failure.split() == ["Agent", "failed", "N/A", "2", "N/A"]
    compared = compare_overall(new, {"overall": {"agent_failed_count": 1}})
    failure = next(line for line in compared if line.startswith("Agent failed"))
    assert failure.split() == ["Agent", "failed", "2", "1", "-1"]


def test_mixed_measurements_have_separate_performance_statistics(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20260930_120000"
    workspaces = []
    for kind, ratio in [('kernel', 2.0), ('serving', 1.05)]:
        workspace = run / kind
        workspace.mkdir(parents=True)
        (workspace/'task_result.yaml').write_text(yaml.safe_dump(dict(
            task_name=kind+'/sample',measurement_kind=kind,pass_compilation=True,
            pass_correctness=True,base_execution_time=100,best_optimized_execution_time=80,
            benchmark_method_consistent=True,speedup_ratio=ratio)))
        workspaces.append(str(workspace))
    general_post_processing(workspaces, logger=None)
    data=json.loads((run/'reports/task_type_breakdown.json').read_text())
    assert data['mixed_measurements'] is True
    assert 'average_speedup' not in data['overall']
    assert 'average_score' not in data['overall']
    assert data['measurement_groups']['kernel']['average_speedup'] == 2.0
    assert data['measurement_groups']['serving']['average_speedup'] == 1.05
    assert 'no combined average' in (run/'reports/overall_report.txt').read_text()


def test_reports_carry_the_scoring_method_and_comparisons_say_when_it_differs(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261214_120000"
    rounds = {role: [[{"id": "c0", "ms": ms}]] for role, ms in (("baseline", 1.0), ("candidate", 0.5))}
    fixtures = {
        # Scored before score_method existed: the report keeps its fields and counts as speedup.
        "earlier": dict(score=1.0 - 1.05 / 2.0),
        "priced": dict(interleaved_rounds=rounds, candidate_initial_state="implemented", roofline={
            "schema": "roofline/1", "version": "fixture.1", "arch": "gfx950", "method": "fixture",
            "cases": {"c0": {"estimate_us": 250.0, "bound_us": 100.0}}}),
    }
    workspaces = []
    for name, extra in fixtures.items():
        workspace = run / name
        workspace.mkdir(parents=True)
        (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
            task_name=f"{name}/sample", measurement_kind="kernel", pass_compilation=True,
            pass_correctness=True, base_execution_time=100, best_optimized_execution_time=50,
            benchmark_method_consistent=True, speedup_ratio=2.0, **extra)))
        workspaces.append(str(workspace))
    general_post_processing(workspaces, logger=None)
    data = json.loads((run / "reports/task_type_breakdown.json").read_text())
    assert data["measurement_groups"]["kernel"]["score_methods"] == {"roofline_progress": 1, "speedup": 1}
    assert "score_method" not in yaml.safe_load((run / "earlier/task_result.yaml").read_text())
    assert yaml.safe_load((run / "priced/task_result.yaml").read_text())["score_method"] == "roofline_progress"

    def notes(run1, run2):
        return [line for line in compare_overall(run1, run2) if line.startswith("Note:")]

    def marks(run1, run2):
        return next(line for line in compare_overall(run1, run2) if line.startswith("Average Score")).split()[-1]

    earlier = {"overall": {"average_score": 0.2}, "measurement_groups": {"kernel": {"count": 1}}}
    priced = {"overall": {"average_score": 0.4},
              "measurement_groups": {"kernel": {"score_methods": {"roofline_progress": 2}}}}
    faster = {"overall": {"average_score": 0.6},
              "measurement_groups": {"kernel": {"score_methods": {"roofline_progress": 2}}}}
    note, = notes(earlier, priced)
    assert "run 1: speedup; run 2: roofline_progress" in note and "mixes" not in note
    assert marks(earlier, priced) != "↑"
    # One method on both sides: the scores compare, and a higher one is marked as better.
    assert not notes(priced, faster) and marks(priced, faster) == "↑"
    assert not notes(earlier, {"overall": {}})
    # The breakdowns by operator category and by target language follow the same rule.
    def breakdown_mark(run1, run2):
        rows = {"gemm": {"count": 2, "average_score": run1["overall"]["average_score"], "average_speedup": 2.0}}
        later = {"gemm": {"count": 2, "average_score": run2["overall"]["average_score"], "average_speedup": 2.0}}
        lines = compare_task_types({**run1, "task_types": rows}, {**run2, "task_types": later})
        return next(line for line in lines if line.strip().startswith("Average Score"))

    assert "improved" not in breakdown_mark(earlier, priced) and "regressed" not in breakdown_mark(priced, earlier)
    assert "↑ (improved)" in breakdown_mark(priced, faster)
    # A run that mixes methods within a group does not compare, even with itself.
    note, = notes(data, data)
    assert "run 1: roofline_progress, speedup; run 2: roofline_progress, speedup" in note and "mixes methods" in note
