"""Synthetic reporting fixtures; these scores are not GPU validation evidence."""
import csv
import json
import logging
import os
import threading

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

    earlier = {"overall": {"average_score": 0.2}, "measurement_groups": {"kernel": {"count": 1}}, "task_packages": {}, "harness_policies": {}}
    versions = {"gemm/x": {"triton": "build.1"}, "gemm/y": {"triton": "build.1"}}
    priced = {"overall": {"average_score": 0.4}, "roofline_versions": versions, "task_packages": {}, "harness_policies": {},
              "measurement_groups": {"kernel": {"score_methods": {"roofline_progress": 2}}}}
    faster = {"overall": {"average_score": 0.6}, "roofline_versions": versions, "task_packages": {}, "harness_policies": {},
              "measurement_groups": {"kernel": {"score_methods": {"roofline_progress": 2}}}}
    note, = notes(earlier, priced)
    assert "run 1: speedup; run 2: roofline_progress" in note and "mixes" not in note
    assert marks(earlier, priced) != "↑"
    # One method on both sides: the scores compare, and a higher one is marked as better.
    assert not notes(priced, faster) and marks(priced, faster) == "↑"
    assert not notes(earlier, {"overall": {}, "task_packages": {}, "harness_policies": {}})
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


def _materialized(workspace, package="1" * 64, policy={"enabled": True}):
    """The framework's records of a finished workspace: the task package it was made from and, in
    its session's state, the source policy its candidate is checked by."""
    from src import task_materialization

    state = task_materialization.materialization_state_directory(workspace)
    state.mkdir(parents=True, exist_ok=True)
    task_materialization._write_record(state, {
        "schema_version": task_materialization._RECORD_SCHEMA, "status": "complete", "task_package_sha256": package})
    if policy is not None:
        (_finished(workspace, workspace.name) / "harness.json").write_text(json.dumps(
            {"effective_guard": {"candidate_source_policy": policy}}))


def _finished(workspace, task_name):
    """The framework's completion record of a task, as a run that keeps session records writes it."""
    state = workspace.parent / ".task-sessions" / workspace.name
    state.mkdir(parents=True, exist_ok=True)
    (state / "completion.json").write_text(json.dumps(
        {"version": 1, "task_id": task_name, "agent": "codex", "result_sha256": "0" * 64, "candidate_sources": {}}))
    return state


def _budget_workspace(run, name, *, stop_reason, category=None, used_s=3600.0, output_tokens=120000, points=(),
                      mode="limits", limit_s=28800, token_limit=500000, token_record=None):
    workspace = run / name.replace("/", "_")
    workspace.mkdir(parents=True)
    budget = {
        "mode": mode, "stop_reason": stop_reason,
        "stop_report": {"category": category, "text": "nothing left to try"} if category else None,
        "time": {"limit_s": limit_s, "used_s": used_s,
                 "credited_s": {"gpu_queue": 12.0, "session_pauses": 0.0}},
        "tokens": {"limits": {"output_tokens": token_limit} if token_limit else {},
                   "used": {"output_tokens": output_tokens, "context_tokens": 9000000}, **(token_record or {})},
        "gateway": None, "sessions": [{"returncode": 0, "seconds": used_s}], "evaluations": None,
    }
    (workspace / "task_result.yaml").write_text(yaml.safe_dump({
        "task_name": name, "pass_compilation": True, "pass_correctness": True, "base_execution_time": 10.0,
        "best_optimized_execution_time": 5.0, "benchmark_method_consistent": True, "speedup_ratio": 2.0,
        "candidate_accepted": True, "delivery_status": "COMPLETE",
        "agent_execution": {"status": "COMPLETED", "candidate_changed": True, "budget": budget},
    }))
    state = _finished(workspace, name)
    _materialized(workspace)
    if points:
        (state / "agent_evaluations.jsonl").write_text("".join(json.dumps(point) + "\n" for point in points))
    return str(workspace)


def test_reports_name_each_roofline_version_and_comparisons_say_when_it_differs(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261217_120000"
    rounds = {role: [[{"id": "c0", "ms": ms}]] for role, ms in (("baseline", 1.0), ("candidate", 0.5))}
    workspaces = []
    def priced(case):
        return dict(interleaved_rounds=rounds, candidate_initial_state="implemented", roofline={
            "schema": "roofline/1", "version": "fixture.1", "arch": "gfx950", "method": "fixture",
            "cases": {case: {"estimate_us": 250.0, "bound_us": 100.0}}})

    # The third report's roofline names another case than its rounds timed: the scorer refuses it.
    for name, extra in {"unpriced": {}, "priced": priced("c0"), "damaged": priced("c9")}.items():
        workspace = run / name
        workspace.mkdir(parents=True)
        (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
            task_name=f"{name}/sample", measurement_kind="kernel", pass_compilation=True,
            pass_correctness=True, base_execution_time=100, best_optimized_execution_time=50,
            benchmark_method_consistent=True, speedup_ratio=2.0, **extra)))
        workspaces.append(str(workspace))
    general_post_processing(workspaces, logger=None)
    data = json.loads((run / "reports/task_type_breakdown.json").read_text())
    # Only a task scored by roofline progress is listed, under the target language of its result
    # ("" where the report names none), and one whose roofline the scorer refused has no version.
    assert data["roofline_versions"] == {"priced/sample": {"": "fixture.1"}, "damaged/sample": {"": None}}
    assert yaml.safe_load((run / "damaged/task_result.yaml").read_text())["roofline"]["version"] == "fixture.1"
    # No record names the package these workspaces were made from.
    assert data["task_packages"] == {name: {"": None} for name in ("unpriced/sample", "priced/sample", "damaged/sample")}

    group = {"kernel": {"score_methods": {"roofline_progress": 2}}}

    def report(score, versions=None):
        named = {} if versions is None else {
            "roofline_versions": {task: {"triton": version} for task, version in versions.items()}}
        return {"overall": {"average_score": score}, "measurement_groups": group, "task_packages": {}, "harness_policies": {}, **named}

    def notes(run1, run2):
        return [line for line in compare_overall(run1, run2) if line.startswith("Note:")]

    def marks(run1, run2):
        return next(line for line in compare_overall(run1, run2) if line.startswith("Average Score")).split()[-1]

    older = report(0.4, {"gemm/x": "build.1", "gemm/y": "build.1"})
    # The same timings score higher against a rebuilt roofline: no verdict on the score.
    rebuilt = report(0.6, {"gemm/x": "build.2", "gemm/y": "build.1", "gemm/z": "build.2"})
    note, = notes(older, rebuilt)
    assert "roofline version of 1 task(s)" in note and "gemm/x: run 1: build.1; run 2: build.2" in note
    assert "Compare the speedups." in note and marks(older, rebuilt) != "↑"
    rows = {"gemm": {"count": 2, "average_score": 0.4, "average_speedup": 2.0}}
    later = {"gemm": {"count": 2, "average_score": 0.6, "average_speedup": 2.0}}
    by_type = compare_task_types({**older, "task_types": rows}, {**rebuilt, "task_types": later})
    assert "improved" not in next(line for line in by_type if line.strip().startswith("Average Score"))
    # Tasks that only one run has say nothing about the tasks both have.
    other_tasks = report(0.6, {"gemm/x": "build.1", "moe/w": "build.9"})
    assert not notes(older, other_tasks) and marks(older, other_tasks) == "↑"
    # A report from before runs recorded the versions cannot show what its tasks were scored against.
    note, = notes(older, report(0.6))
    assert "roofline versions not recorded in the report of run 2" in note and marks(older, report(0.6)) != "↑"
    note, = notes(report(0.4), report(0.6))
    assert "the report of run 1; roofline versions not recorded in the report of run 2" in note
    # Nor can a report that names no version for a task it scored by roofline progress: the task
    # whose roofline the evaluator could not read, or one the list leaves out.
    for partial in ({"gemm/x": "build.1", "gemm/y": None}, {"gemm/x": "build.1"}):
        note, = notes(report(0.4, partial), older)
        assert "roofline version of 1 task(s) not recorded in the report of run 1" in note
        assert marks(report(0.4, partial), older) != "↑"
    # A report that lists versions by task alone is not one this comparison can read.
    flat = {**older, "roofline_versions": {"gemm/x": "build.1", "gemm/y": "build.1"}}
    assert "roofline versions not recorded in the report of run 2" in notes(older, flat)[0]
    # One result per target language: each is compared with the other run's result in that language.
    both = {**older, "roofline_versions": {"gemm/x": {"triton": "build.1", "gluon": "build.2"}, "gemm/y": {"triton": "build.1"}},
            "measurement_groups": {"kernel": {"score_methods": {"roofline_progress": 3}}}}
    assert not notes(older, both) and marks(older, {**both, "overall": {"average_score": 0.6}}) == "↑"
    # A run scored by speedup has no roofline to name.
    by_speedup = {"overall": {"average_score": 0.4}, "task_packages": {}, "harness_policies": {},
                  "measurement_groups": {"kernel": {"score_methods": {"speedup": 2}}}}
    assert not notes(by_speedup, {**by_speedup, "overall": {"average_score": 0.6}})


def test_reports_name_each_task_package_and_runs_of_different_packages_get_no_verdict(tmp_path):
    def report(name, packages):
        run = tmp_path / f"workspace_MI355X_{name}" / "run_20261217_130000"
        workspaces = []
        for name, package in packages.items():
            task, _, language = name.partition("@")
            workspace = run / name.replace("/", "_").replace("@", "_")
            workspace.mkdir(parents=True)
            (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
                task_name=task, measurement_kind="kernel", pass_compilation=True, pass_correctness=True,
                base_execution_time=100, best_optimized_execution_time=50, benchmark_method_consistent=True,
                speedup_ratio=2.0, **({"target_language": language} if language else {}))))
            _finished(workspace, task)
            if package:
                _materialized(workspace, package * 64)
            workspaces.append(str(workspace))
        general_post_processing(workspaces, logger=None)
        return json.loads((run / "reports/task_type_breakdown.json").read_text())

    def lines(run1, run2):
        return compare_overall(run1, run2) + compare_task_types(run1, run2)

    def note(run1, run2):
        found = [line for line in lines(run1, run2) if line.startswith("Note:")]
        return found[0] if found else ""

    verdicts = ("↑", "↓", "improved", "regressed", "(same)")
    first = report("first", {"gemm/x": "a", "gemm/y": "b"})
    assert first["task_packages"] == {"gemm/x": {"": "a" * 64}, "gemm/y": {"": "b" * 64}}
    # The same tasks from the same packages: every line gets its verdict.
    again = report("again", {"gemm/x": "a", "gemm/y": "b"})
    assert not note(first, again) and [line for line in lines(first, again) if any(mark in line for mark in verdicts)]
    # A task only one run has moves that run's sums and rates while no result of both runs
    # changed, so no line says better or worse.
    more = report("more", {"gemm/x": "a", "gemm/y": "b", "moe/w": "c"})
    assert "0 task(s) only run 1 has and 1 task(s) only run 2 has, for example moe/w" in note(first, more)
    assert "1 task(s) only run 1 has and 0 task(s) only run 2 has, for example moe/w" in note(more, first)
    for run1, run2 in ((first, more), (more, first)):
        assert "not like for like" in note(run1, run2)
        assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)]
    # A task of both runs from another package: its checks may differ, so a candidate that failed
    # one can pass the other. No line says better or worse, a pass rate's and a speedup's included.
    changed = report("changed", {"gemm/x": "a", "gemm/y": "d"})
    assert "task package or target languages of 1 task(s) both runs have differ or are not recorded, for example gemm/y" \
        in note(first, changed)
    assert "pass rates and the speedups are not like for like" in note(first, changed)
    assert not [line for line in lines(first, changed) if any(mark in line for mark in verdicts)]
    # A workspace with no record of its package, in either run, is not known to be the same task.
    unnamed = report("unnamed", {"gemm/x": "a", "gemm/y": None})
    assert unnamed["task_packages"]["gemm/y"] == {"": None}
    for run1, run2 in ((first, unnamed), (unnamed, first), (unnamed, unnamed)):
        assert "for example gemm/y" in note(run1, run2)
        assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)]
    # Nor is any task of a report from before runs listed their packages.
    before = {key: value for key, value in first.items() if key != "task_packages"}
    assert "task packages not recorded in the report of run 2" in note(first, before)
    assert "the report of run 1 and run 2" in note(before, before)
    assert not [line for line in lines(first, before) if any(mark in line for mark in verdicts)]
    # Two results of one task and language are counted twice in the run's sums and listed once:
    # the entry lists nothing, also where both ran from the same package.
    twice = report("twice", {"gemm/x": "a", "gemm/y": "b"})
    extra = tmp_path / "workspace_MI355X_twice" / "run_20261217_130000" / "gemm_x_again"
    extra.mkdir()
    (extra / "task_result.yaml").write_text(yaml.safe_dump(dict(
        task_name="gemm/x", measurement_kind="kernel", pass_compilation=True, pass_correctness=True,
        base_execution_time=100, best_optimized_execution_time=50, benchmark_method_consistent=True, speedup_ratio=2.0)))
    _materialized(extra, "a" * 64)
    general_post_processing([str(extra)], logger=None)
    twice = json.loads((extra.parent / "reports/task_type_breakdown.json").read_text())
    assert twice["overall"]["total_tasks"] == 3 and twice["task_packages"]["gemm/x"] == {"": None}
    assert "for example gemm/x" in note(first, twice)
    assert not [line for line in lines(first, twice) if any(mark in line for mark in verdicts)]

    # A run can hold a result of one task per target language: each is listed, and a task is the
    # same task in two runs only where both ran it in the same languages from the same package.
    two = report("two", {"gemm/x@triton": "a", "gemm/x@gluon": "a"})
    assert two["task_packages"] == {"gemm/x": {"triton": "a" * 64, "gluon": "a" * 64}}
    same = report("same", {"gemm/x@triton": "a", "gemm/x@gluon": "a"})
    assert not note(two, same) and [line for line in lines(two, same) if any(mark in line for mark in verdicts)]
    for name, other in {
            # Another package in one language, and the two revisions swapped between the languages.
            "moved": {"gemm/x@triton": "a", "gemm/x@gluon": "e"},
            "swapped": {"gemm/x@triton": "e", "gemm/x@gluon": "a"},
            "partly": {"gemm/x@triton": "a", "gemm/x@gluon": None},
            # Other languages: a candidate there starts from another state, and its score from another base.
            "fewer": {"gemm/x@triton": "a"},
            "others": {"gemm/x@triton": "a", "gemm/x@hip": "a"},
            "revised": {"gemm/x@hip": "e"}}.items():
        for run1, run2 in ((two, report(name, other)), (report(name + "2", other), two)):
            assert "for example gemm/x" in note(run1, run2), name
            assert "not like for like" in note(run1, run2), name
            assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)], name
    swapped = report("swapped3", {"gemm/x@triton": "e", "gemm/x@gluon": "a"})
    assert "for example gemm/x" in note(report("moved3", {"gemm/x@triton": "a", "gemm/x@gluon": "e"}), swapped)

    # A workspace whose report cannot be read is still listed under the task it was made from. No
    # record names its target language, so it is not known to be the same task as another run's.
    run = tmp_path / "workspace_MI355X_unreadable" / "run_20261217_130000"
    workspace = run / "gemm_x_20261217_130000"
    workspace.mkdir(parents=True)
    (workspace / "task_result.yaml").write_text("task_name: [unclosed\n")
    from src import task_materialization
    state = task_materialization.materialization_state_directory(workspace)
    state.mkdir(parents=True)
    task_materialization._write_record(state, {
        "schema_version": task_materialization._RECORD_SCHEMA, "status": "complete", "task_id": "gemm/x",
        "task_package_sha256": "e" * 64})
    general_post_processing([str(workspace)], logger=None)
    unreadable = json.loads((run / "reports/task_type_breakdown.json").read_text())
    assert unreadable["task_packages"] == {"gemm/x": {"": None}}
    assert "for example gemm/x" in note(first, unreadable)
    for run1, run2 in ((unreadable, unreadable), (unreadable, report("alone", {"gemm/x": "e"}))):
        assert "task package or target languages of 1 task(s) both runs have differ or are not recorded" in note(run1, run2)
        assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)]


def test_results_checked_by_another_harness_policy_get_no_verdict(tmp_path):
    def report(name, policy):
        run = tmp_path / f"workspace_MI355X_{name}" / "run_20261217_150000"
        workspace = run / "gemm_x"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
            task_name="gemm/x", measurement_kind="kernel", pass_compilation=True, pass_correctness=True,
            base_execution_time=100, best_optimized_execution_time=50, benchmark_method_consistent=True,
            speedup_ratio=2.0)))
        _materialized(workspace, "a" * 64, policy)
        general_post_processing([str(workspace)], logger=None)
        return json.loads((run / "reports/task_type_breakdown.json").read_text())

    def lines(run1, run2):
        return compare_overall(run1, run2) + compare_task_types(run1, run2)

    def note(run1, run2):
        found = [line for line in lines(run1, run2) if line.startswith("Note:")]
        return found[0] if found else ""

    verdicts = ("↑", "↓", "improved", "regressed", "(same)")
    earlier = {"enabled": True, "python_runtime_patching": "bare_qualified_and_import_aliased_calls"}
    labels = {**earlier, "python_kernel_labels": "own_kernel_not_counted"}
    one, same, other = report("one", labels), report("same", labels), report("other", earlier)
    assert len(one["harness_policies"]["gemm/x"][""]) == 64
    assert one["harness_policies"] == same["harness_policies"] != other["harness_policies"]
    assert not note(one, same) and [line for line in lines(one, same) if any(mark in line for mark in verdicts)]
    # The same task, package and budget: a candidate the earlier policy refused the later one may
    # accept, so no line says better or worse. Post-processing the earlier run again changes nothing.
    assert report("other", earlier) == other
    for run1, run2 in ((one, other), (other, one)):
        assert "harness policy of 1 result(s) both runs have differs or is not recorded, for example gemm/x" \
            in note(run1, run2)
        assert "not known to have been checked by the same harness policy" in note(run1, run2)
        assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)]
    # A run that kept no session record names no policy, and a report from before runs listed them none at all.
    unnamed = report("unnamed", None)
    assert unnamed["harness_policies"] == {"gemm/x": {"": None}}
    assert "for example gemm/x" in note(unnamed, unnamed)
    before = {key: value for key, value in one.items() if key != "harness_policies"}
    assert "harness policies not recorded in the report of run 2" in note(one, before)
    assert not [line for line in lines(one, before) if any(mark in line for mark in verdicts)]
    # A report that lists a result's package and leaves its policy out names no policy for it.
    for partial in ({**one, "harness_policies": {}}, {**one, "harness_policies": {"gemm/x": {}}}):
        for run1, run2 in ((one, partial), (partial, one), (partial, partial)):
            assert "harness policy of 1 result(s) both runs have differs or is not recorded, for example gemm/x" \
                in note(run1, run2)
            assert not [line for line in lines(run1, run2) if any(mark in line for mark in verdicts)]


def test_a_run_without_the_task_the_other_failed_is_not_marked_as_better(tmp_path):
    def report(name, results):
        run = tmp_path / f"workspace_MI355X_{name}" / "run_20261217_140000"
        workspaces = []
        for task, passed in results.items():
            workspace = run / task.replace("/", "_")
            workspace.mkdir(parents=True)
            (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
                task_name=task, measurement_kind="kernel", pass_compilation=True, pass_correctness=passed,
                base_execution_time=100, best_optimized_execution_time=50, benchmark_method_consistent=True,
                speedup_ratio=2.0)))
            _materialized(workspace, "a" * 64)
            workspaces.append(str(workspace))
        general_post_processing(workspaces, logger=None)
        return json.loads((run / "reports/task_type_breakdown.json").read_text())

    both, kept = report("both", {"gemm/x": True, "gemm/y": False}), report("kept", {"gemm/x": True})
    assert both["overall"]["correctness_pass_rate"] < kept["overall"]["correctness_pass_rate"]
    compared = compare_overall(both, kept) + compare_task_types(both, kept)
    assert not [line for line in compared if any(mark in line for mark in ("↑", "↓", "improved", "regressed", "(same)"))]
    assert "1 task(s) only run 1 has and 0 task(s) only run 2 has, for example gemm/y" in "".join(compared)


def test_a_result_that_names_no_task_or_language_as_text_is_listed_under_its_workspace():
    from src.postprocessing import _by_task_and_language

    rows = [dict(task_name=["gemm", "x"], workspace_path="/run/gemm_x_1", task_package_sha256="a" * 64),
            dict(task_name="gemm/y", target_language=["triton"], workspace_path="/run/gemm_y_1",
                 task_package_sha256="b" * 64),
            dict(task_name={"a": 1}, package_task_id="gemm/z", target_language="triton",
                 workspace_path="/run/gemm_z_1", task_package_sha256="c" * 64),
            dict(task_name="", workspace_path="", task_package_sha256="d" * 64)]
    assert _by_task_and_language(rows, "task_package_sha256") == {
        "gemm_x_1": {"": None}, "gemm_y_1": {"": None}, "gemm/z": {"triton": "c" * 64}, "": {"": None}}


def test_reports_say_why_each_search_ended_and_what_it_used(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261214_120000"
    measured = {"role": "candidate", "action": "performance", "status": "PASS", "context_tokens": 100}
    workspaces = [
        _budget_workspace(run, "normalization/rms_norm/a", stop_reason="agent_stopped", category="no_more_ideas",
                          used_s=5400.0, points=[
                              {**measured, "n": 3, "agent_seconds": 900.0, "output_tokens": 20000, "speedup": 1.4,
                               "progress": 0.2, "score": 0.2},
                              {"role": "candidate", "action": "correctness", "status": "PASS", "n": 4},
                              {**measured, "n": 5, "status": "FAIL", "agent_seconds": 1500.0},
                              {"role": "baseline", "action": "performance", "status": "PASS", "n": 6},
                              {**measured, "n": 7, "agent_seconds": 4000.0, "output_tokens": 90000, "speedup": 2.1}]),
        _budget_workspace(run, "normalization/rms_norm/b", stop_reason="agent_stopped"),
        _budget_workspace(run, "normalization/rms_norm/c", stop_reason="time_limit", used_s=28800.0),
        _budget_workspace(run, "normalization/rms_norm/d", stop_reason="output_token_limit", output_tokens=500210),
    ]
    legacy = run / "normalization_rms_norm_e"
    legacy.mkdir()
    (legacy / "task_result.yaml").write_text(yaml.safe_dump({
        "task_name": "normalization/rms_norm/e", "pass_compilation": True, "pass_correctness": True,
        "base_execution_time": 10.0, "best_optimized_execution_time": 5.0, "benchmark_method_consistent": True,
        "speedup_ratio": 2.0, "agent_execution": {"status": "BUDGET_EXHAUSTED"}}))
    _finished(legacy, "normalization/rms_norm/e")
    general_post_processing(workspaces + [str(legacy)], logger=None)
    reports = run / "reports"
    overall = json.loads((reports / "task_type_breakdown.json").read_text())["overall"]
    assert overall["agent_stop_agent_stopped_count"] == 2 and overall["agent_stop_time_limit_count"] == 1
    assert overall["agent_stop_output_token_limit_count"] == 1 and overall["agent_stop_agent_error_count"] == 0
    assert overall["agent_stop_unknown_count"] == 1
    assert overall["agent_stop_report_no_more_ideas_count"] == 1 and overall["agent_stop_report_missing_count"] == 1
    assert overall["agent_budget_exhausted_count"] == 1 and overall["agent_execution_unknown_count"] == 0
    text = (reports / "overall_report.txt").read_text()
    assert "Why each agent's search ended" in text
    assert "  agent_stopped:        2  [no_more_ideas 1, no report 1]" in text
    assert "  time_limit:           1" in text and "agent_error:" not in text
    assert "Search ended: agent_stopped (no_more_ideas)  Agent time: 1.50 h of 8.00 h  " \
           "Output tokens: 120,000 of 500,000" in text
    assert "Search ended: output_token_limit  Agent time: 1.00 h of 8.00 h  Output tokens: 500,210 of 500,000" in text
    with (reports / "overall_summary.csv").open() as handle:
        rows = {row["Task Name"]: row for row in csv.DictReader(handle)}
    first = rows["normalization/rms_norm/a"]
    assert (first["Stop Reason"], first["Stop Report"]) == ("agent_stopped", "no_more_ideas")
    assert (first["Agent Time (s)"], first["Output Tokens"]) == ("5400.0", "120000")
    last = rows["normalization/rms_norm/e"]
    assert (last["Stop Reason"], last["Agent Time (s)"], last["Agent Execution"]) == ("N/A", "N/A", "BUDGET_EXHAUSTED")
    # The full records, and the points of each task's curve: the agent's own passing measurements, then
    # the framework's final evaluation at what the whole search used.
    records = json.loads((reports / "agent_budget.json").read_text())
    assert [record["task_name"][-1] for record in records] == ["a", "b", "c", "d"]
    assert records[0]["stop_report"]["category"] == "no_more_ideas" and records[0]["score"] > 0
    assert records[0]["time"]["credited_s"]["gpu_queue"] == 12.0
    with (reports / "agent_evaluation_points.csv").open() as handle:
        points = [row for row in csv.DictReader(handle) if row["task_name"].endswith("/a")]
    assert [(row["kind"], row["n"], row["agent_seconds"], row["output_tokens"]) for row in points] == [
        ("agent", "3", "900.0", "20000"), ("agent", "7", "4000.0", "90000"), ("final", "", "5400.0", "120000")]
    assert points[0]["progress"] == "0.2" and points[1]["speedup"] == "2.1" and float(points[2]["speedup"]) == 2.0


def test_a_run_without_budget_records_gets_no_budget_report(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261214_130000"
    workspace = run / "normalization_rms_norm_a"
    workspace.mkdir(parents=True)
    (workspace / "task_result.yaml").write_text(yaml.safe_dump({
        "task_name": "normalization/rms_norm/a", "pass_compilation": True, "pass_correctness": True,
        "base_execution_time": 10.0, "best_optimized_execution_time": 5.0, "benchmark_method_consistent": True,
        "speedup_ratio": 2.0, "agent_execution": {"status": "COMPLETED"}}))
    general_post_processing([str(workspace)], logger=None)
    reports = run / "reports"
    text = (reports / "overall_report.txt").read_text()
    assert "Why each agent's search ended" not in text and "Search ended:" not in text
    assert not (reports / "agent_budget.json").exists() and not (reports / "agent_evaluation_points.csv").exists()


def test_token_use_that_no_source_reported_is_unknown_not_zero(tmp_path):
    run = tmp_path / "workspace_MI355X_cursor" / "run_20261216_130000"
    measured = {"role": "candidate", "action": "performance", "status": "PASS", "speedup": 1.4}
    # The agent's only session was stopped at the time limit, before the report that would have
    # carried its token use: the meter names no source (feed) and is left with a count of zero.
    unreported = _budget_workspace(
        run, "normalization/rms_norm/a", stop_reason="time_limit", used_s=28800.0, output_tokens=0,
        token_record={"feed": None},
        points=[{**measured, "n": 1, "agent_seconds": 900.0, "output_tokens": 0, "context_tokens": 0}])
    reported = _budget_workspace(run, "normalization/rms_norm/b", stop_reason="agent_stopped",
                                 token_record={"feed": "report"})
    general_post_processing([unreported, reported], logger=None)
    reports = run / "reports"
    text = (reports / "overall_report.txt").read_text()
    assert ("Search ended: time_limit  Agent time: 8.00 h of 8.00 h  "
            "Output tokens: unknown (not every session reported its usage), limit 500,000") in text
    assert "Output tokens: 0" not in text and "Output tokens: 120,000 of 500,000" in text
    with (reports / "overall_summary.csv").open() as handle:
        rows = {row["Task Name"]: row for row in csv.DictReader(handle)}
    assert rows["normalization/rms_norm/a"]["Output Tokens"] == "N/A"
    assert rows["normalization/rms_norm/a"]["Agent Time (s)"] == "28800.0"
    assert rows["normalization/rms_norm/b"]["Output Tokens"] == "120000"
    # The points of the curves have no place on the token axes where no use was reported.
    with (reports / "agent_evaluation_points.csv").open() as handle:
        points = list(csv.DictReader(handle))
    unknown = [row for row in points if row["task_name"].endswith("/a")]
    assert [(row["kind"], row["agent_seconds"], row["output_tokens"], row["context_tokens"]) for row in unknown] == [
        ("agent", "900.0", "", ""), ("final", "28800.0", "", "")]
    final, = [row for row in points if row["task_name"].endswith("/b")]
    assert (final["kind"], final["output_tokens"], final["context_tokens"]) == ("final", "120000", "9000000")
    # The record itself stays as the meter wrote it.
    record = json.loads((reports / "agent_budget.json").read_text())[0]
    assert record["tokens"]["feed"] is None and record["tokens"]["used"]["output_tokens"] == 0


def test_a_progress_report_that_lost_its_roofline_is_not_rescored_by_speedup(tmp_path):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261216_120000"
    workspace = run / "cut"
    workspace.mkdir(parents=True)
    # Scored by progress, then cut down. With its 2x speedup the speedup formula would give 0.475.
    (workspace / "task_result.yaml").write_text(yaml.safe_dump(dict(
        task_name="cut/sample", measurement_kind="kernel", pass_compilation=True, pass_correctness=True,
        base_execution_time=100, best_optimized_execution_time=50, benchmark_method_consistent=True,
        speedup_ratio=2.0, score_method="roofline_progress", score=0.4)))
    general_post_processing([str(workspace)], logger=None)
    data = json.loads((run / "reports/task_type_breakdown.json").read_text())
    assert data["measurement_groups"]["kernel"]["score_methods"] == {"roofline_progress": 1}
    assert data["overall"]["total_score"] == 0.0 and data["overall"]["average_score"] == 0.0
    report = yaml.safe_load((workspace / "task_result.yaml").read_text())
    assert report["score"] == 0.0 and report["score_method"] == "roofline_progress"
    assert "no usable roofline" in report["framework_error"]
    text = (run / "reports/overall_report.txt").read_text()
    assert "Score: 0.0000" in text
    assert "Error: Framework error: The report is scored by roofline progress and holds no usable roofline" in text
    with (run / "reports/overall_summary.csv").open() as handle:
        row, = csv.DictReader(handle)
    assert float(row["Score"]) == 0.0


def test_runs_compare_only_under_the_same_budget_mode_and_limits(tmp_path):
    def report(name, *, idle=False, **budget):
        run = tmp_path / f"workspace_MI355X_{name}" / "run_20261216_140000"
        workspaces = [_budget_workspace(run, "normalization/rms_norm/a", stop_reason="agent_stopped", **budget)]
        if idle:
            # A task whose agent was never launched has no budget record.
            workspace = run / "normalization_rms_norm_idle"
            workspace.mkdir()
            (workspace / "task_result.yaml").write_text(yaml.safe_dump({
                "task_name": "normalization/rms_norm/idle", "pass_compilation": True, "pass_correctness": True,
                "base_execution_time": 10.0, "best_optimized_execution_time": 5.0,
                "benchmark_method_consistent": True, "speedup_ratio": 2.0,
                "agent_execution": {"status": "NOT_RUN"}}))
            _finished(workspace, "normalization/rms_norm/idle")
            _materialized(workspace)
            workspaces.append(str(workspace))
        general_post_processing(workspaces, logger=None)
        return json.loads((run / "reports/task_type_breakdown.json").read_text())

    def notes(run1, run2):
        return [line for line in compare_overall(run1, run2) if line.startswith("Note:")]

    def mark(run1, run2):
        return next(line for line in compare_overall(run1, run2) if line.startswith("Average Score")).split()[-1]

    def breakdown(run1, run2):
        return next(line for line in compare_task_types(run1, run2) if line.strip().startswith("Average Score"))

    standard, again = report("standard"), report("again", idle=True)
    assert standard["measurement_groups"]["kernel"]["agent_budgets"] == {
        "modes": {"limits": 1}, "time_limits_s": {"28800": 1}, "output_token_limits": {"500000": 1}}
    assert again["measurement_groups"]["kernel"]["agent_budgets"] == \
        standard["measurement_groups"]["kernel"]["agent_budgets"]
    # The same mode and limits: the scores compare. A task that was never launched names no other
    # budget; a run that lacks that task is another set of tasks, which is all the note then says.
    twin, idle = report("twin"), report("idle", idle=True)
    assert not notes(standard, twin) and mark(standard, twin) == "=" and "= (same)" in breakdown(standard, twin)
    assert not notes(again, idle) and mark(again, idle) == "=" and "= (same)" in breakdown(again, idle)
    note, = notes(standard, again)
    assert "1 task(s) only run 2 has" in note and "budget mode" not in note and "agent time limit" not in note

    shorter = report("shorter", limit_s=7200)
    note, = notes(standard, shorter)
    assert "agent time limit, run 1: 28800 s; run 2: 7200 s" in note and "speedups are not like for like" in note
    assert "budget mode" not in note and "output-token limit" not in note and "scoring methods" not in note
    assert mark(standard, shorter) != "=" and "(same)" not in breakdown(standard, shorter)

    capped = report("capped", token_limit=200000)
    note, = notes(standard, capped)
    assert "output-token limit, run 1: 500000; run 2: 200000" in note and "agent time limit" not in note

    rounds = report("rounds", mode="iterations", limit_s=None, token_limit=None)
    note, = notes(standard, rounds)
    assert "budget mode, run 1: limits; run 2: iterations" in note
    assert "agent time limit, run 1: 28800 s; run 2: none" in note
    assert "output-token limit, run 1: 500000; run 2: none" in note

    # A report from before agents had budget records names none, and does not compare with one that does.
    earlier = {"overall": {"average_score": 0.4}, "task_packages": {}, "harness_policies": {},
               "measurement_groups": {"kernel": {"count": 1, "score_methods": {"speedup": 1}}}}
    note, = notes(earlier, standard)
    assert "budget mode, run 1: not recorded; run 2: limits" in note
    assert not notes(earlier, earlier)


def test_budgets_compare_within_each_measurement_group_and_differing_runs_get_no_verdict():
    def report(kernel_limit_s, serving_limit_s, score, speedup):
        def group(limit_s):
            return {"count": 2, "score_methods": {"speedup": 2}, "agent_budgets": {
                "modes": {"limits": 2}, "time_limits_s": {str(limit_s): 2}, "output_token_limits": {"500000": 2}}}

        numbers = {"average_score": score, "average_speedup": speedup, "median_speedup": speedup,
                   "p25_speedup": speedup, "p75_speedup": speedup, "p90_speedup": speedup, "std_dev_speedup": 0.1,
                   "compilation_pass_rate": 100.0, "correctness_pass_rate": 50.0 * speedup, "speedup_gt_1_rate": 50.0}
        return {"overall": {"total_tasks": 4, "total_score": 4 * score, **numbers}, "task_packages": {}, "harness_policies": {},
                "measurement_groups": {"kernel": group(kernel_limit_s), "serving": group(serving_limit_s)},
                "task_types": {"gemm": {"count": 4, **numbers}}}

    def lines(run1, run2):
        return compare_overall(run1, run2) + compare_task_types(run1, run2)

    verdicts = ("↑", "↓", "improved", "regressed", "(same)")
    # Between them the two runs name the same two limits; within each group they differ.
    kernel_long, serving_long = report(28800, 7200, 0.2, 1.5), report(7200, 28800, 0.4, 2.0)
    compared = lines(kernel_long, serving_long)
    note, = [line for line in compared if line.startswith("Note:")]
    assert "agent time limit of the kernel tasks, run 1: 28800 s; run 2: 7200 s" in note
    assert "agent time limit of the serving tasks, run 1: 7200 s; run 2: 28800 s" in note
    assert "budget mode" not in note and "output-token limit" not in note and "not like for like" in note
    # The second run's numbers are all higher, and no line calls that better: not the score's,
    # not a speedup's, not a pass rate's, in the summary or in the breakdown.
    assert not [line for line in compared if any(mark in line for mark in verdicts)]
    # Under one budget the same numbers are marked as before.
    alike = lines(kernel_long, report(28800, 7200, 0.4, 2.0))
    assert not [line for line in alike if line.startswith("Note:")]
    assert [line for line in alike if line.startswith("Average Speedup") and line.endswith(" ↑")]
    assert [line for line in alike if line.strip().startswith("Average Speedup") and "↑ (improved)" in line]
    assert [line for line in alike if line.strip().startswith("Std Dev Speedup") and "= (same)" in line]
    # A measurement group that only one run has records nothing in the other.
    kernel_only = {**kernel_long, "measurement_groups": {"kernel": kernel_long["measurement_groups"]["kernel"]}}
    note, = [line for line in lines(kernel_only, kernel_long) if line.startswith("Note:")]
    assert "budget mode of the serving tasks, run 1: not recorded; run 2: limits" in note
    assert "of the kernel tasks" not in note


def _plain_result(task_name, speedup=2.0):
    return {"task_name": task_name, "pass_compilation": True, "pass_correctness": True, "base_execution_time": 10.0,
            "best_optimized_execution_time": 10.0 / speedup, "benchmark_method_consistent": True,
            "speedup_ratio": speedup}


def _plain_workspace(run, name, speedup=2.0):
    workspace = run / name
    workspace.mkdir(parents=True)
    (workspace / "task_result.yaml").write_text(yaml.safe_dump(_plain_result(f"suite/{name}", speedup)))
    return workspace


def test_a_report_of_a_task_the_framework_did_not_finish_is_not_scored(tmp_path, caplog):
    log = logging.getLogger("test-reports")
    run = tmp_path / "workspace_MI355X_codex" / "run_20261216_150000"
    finished = _plain_workspace(run, "finished")
    _finished(finished, "suite/finished")
    # The framework started this task and did not finish it. What is at its report's path is the
    # agent's own file, or the report of an evaluation that was cut off: either way not its result.
    interrupted = _plain_workspace(run, "interrupted", speedup=50.0)
    (run / ".task-sessions" / "interrupted").mkdir()
    # A directory the framework holds no session of at all, in a run that keeps session records.
    stray = _plain_workspace(run, "stray", speedup=50.0)
    left = {path: (path / "task_result.yaml").read_text() for path in (interrupted, stray)}
    with caplog.at_level(logging.WARNING):
        general_post_processing([str(finished), str(interrupted), str(stray)], logger=log)
    overall = json.loads((run / "reports/task_type_breakdown.json").read_text())["overall"]
    assert overall["total_tasks"] == 1 and overall["average_speedup"] == 2.0
    assert overall["total_score"] == pytest.approx(1 - 1.05 / 2.0)
    with (run / "reports/overall_summary.csv").open() as handle:
        assert [row["Task Name"] for row in csv.DictReader(handle)] == ["suite/finished"]
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    for name in ("interrupted", "stray"):
        assert [text for text in warnings if f"Task {name} " in text and "did not finish this task" in text]
    # Not scored is not rewritten either: the scorer puts a new file at the path of a report it scores.
    assert {path: (path / "task_result.yaml").read_text() for path in left} == left
    assert "score" in yaml.safe_load((finished / "task_result.yaml").read_text())

    # A run with no finished task reports the task it was given, without a result.
    run = tmp_path / "workspace_MI355X_codex" / "run_20261216_160000"
    alone = _plain_workspace(run, "alone", speedup=50.0)
    (run / ".task-sessions" / "alone").mkdir(parents=True)
    given = (alone / "task_result.yaml").read_text()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        general_post_processing([str(alone)], logger=log)
    overall = json.loads((run / "reports/task_type_breakdown.json").read_text())["overall"]
    assert overall["total_tasks"] == 1 and overall["total_score"] == 0.0 and overall["valid_speedup_count"] == 0
    assert overall["correctness_pass_count"] == 0
    assert "Error: No framework result: the framework did not finish this task" in \
        (run / "reports/overall_report.txt").read_text()
    with (run / "reports/overall_summary.csv").open() as handle:
        row, = csv.DictReader(handle)
    assert (row["Task Name"], row["Status"], float(row["Score"]), float(row["Speedup"])) == ("alone", "FAIL", 0.0, 0.0)
    assert [record for record in caplog.records if "Task alone is not scored" in record.getMessage()]
    assert (alone / "task_result.yaml").read_text() == given

    # A run from before session records existed has no completion records, and is scored as it was.
    run = tmp_path / "workspace_MI355X_codex" / "run_20260916_120000"
    earlier = _plain_workspace(run, "earlier")
    general_post_processing([str(earlier)], logger=log)
    overall = json.loads((run / "reports/task_type_breakdown.json").read_text())["overall"]
    assert overall["total_tasks"] == 1 and overall["total_score"] == pytest.approx(1 - 1.05 / 2.0)


@pytest.mark.parametrize("planted", ["symlink", "pipe"])
def test_reports_neither_follow_a_link_nor_wait_on_a_pipe_at_a_report_path(tmp_path, planted):
    run = tmp_path / "workspace_MI355X_codex" / "run_20261216_170000"
    good, bad = _plain_workspace(run, "good"), run / "bad"
    bad.mkdir()
    # A scoreable report at the end of a link, outside the workspace.
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text(yaml.safe_dump(_plain_result("suite/elsewhere", 50.0)))
    if planted == "symlink":
        (bad / "task_result.yaml").symlink_to(elsewhere)
    else:
        os.mkfifo(bad / "task_result.yaml")                 # opening it to read waits for a writer
    worker = threading.Thread(target=general_post_processing, args=([str(good), str(bad)], None), daemon=True)
    worker.start()
    worker.join(60)
    assert not worker.is_alive(), "post-processing is waiting on what is at a report's path"
    overall = json.loads((run / "reports/task_type_breakdown.json").read_text())["overall"]
    assert overall["total_tasks"] == 2 and overall["valid_speedup_count"] == 1 and overall["average_speedup"] == 2.0
    assert overall["total_score"] == pytest.approx(1 - 1.05 / 2.0)
    assert "No usable task_result.yaml" in (run / "reports/overall_report.txt").read_text()
    with (run / "reports/overall_summary.csv").open() as handle:
        rows = {row["Task Name"]: row for row in csv.DictReader(handle)}
    assert (rows["bad"]["Status"], float(rows["bad"]["Score"]), float(rows["bad"]["Speedup"])) == ("FAIL", 0.0, 0.0)
    assert rows["suite/good"]["Status"] == "PASS" and "suite/elsewhere" not in rows
    # What the path held is still there, and the link's target was neither scored nor rewritten.
    assert (bad / "task_result.yaml").is_symlink() == (planted == "symlink")
    assert yaml.safe_load(elsewhere.read_text()) == _plain_result("suite/elsewhere", 50.0)
    assert [path.name for path in bad.iterdir()] == ["task_result.yaml"]


def test_token_use_is_unknown_where_a_later_session_ended_without_its_usage_report(tmp_path):
    run = tmp_path / "workspace_MI355X_cursor" / "run_20261216_180000"
    measured = {"role": "candidate", "action": "performance", "status": "PASS", "speedup": 1.4}
    # The CLI reports its use when a session ends. The first session did (40,000 output tokens);
    # the second was stopped at the time limit before it could. The meter keeps its source and the
    # first session's count, which is a part of what the task used.
    partial = _budget_workspace(
        run, "normalization/rms_norm/a", stop_reason="time_limit", used_s=28800.0, output_tokens=40000,
        token_record={"feed": "report", "session_reports": 1, "sessions_without_usage": 1},
        points=[{**measured, "n": 1, "agent_seconds": 900.0, "output_tokens": 0, "context_tokens": 0},
                {**measured, "n": 2, "agent_seconds": 20000.0, "output_tokens": 40000, "context_tokens": 700000}])
    whole = _budget_workspace(run, "normalization/rms_norm/b", stop_reason="agent_stopped",
                              token_record={"feed": "report", "session_reports": 2, "sessions_without_usage": 0})
    general_post_processing([partial, whole], logger=None)
    reports = run / "reports"
    text = (reports / "overall_report.txt").read_text()
    assert ("Search ended: time_limit  Agent time: 8.00 h of 8.00 h  "
            "Output tokens: unknown (not every session reported its usage), limit 500,000") in text
    assert "40,000" not in text and "Output tokens: 120,000 of 500,000" in text
    with (reports / "overall_summary.csv").open() as handle:
        rows = {row["Task Name"]: row for row in csv.DictReader(handle)}
    assert rows["normalization/rms_norm/a"]["Output Tokens"] == "N/A"
    assert rows["normalization/rms_norm/b"]["Output Tokens"] == "120000"
    # No point of the task's curve has a place on the token axes, the one measured after the
    # first session's report included: the second session's tokens were never counted.
    with (reports / "agent_evaluation_points.csv").open() as handle:
        points = list(csv.DictReader(handle))
    unknown = [row for row in points if row["task_name"].endswith("/a")]
    assert [(row["kind"], row["agent_seconds"], row["output_tokens"], row["context_tokens"]) for row in unknown] == [
        ("agent", "900.0", "", ""), ("agent", "20000.0", "", ""), ("final", "28800.0", "", "")]
    final, = [row for row in points if row["task_name"].endswith("/b")]
    assert (final["kind"], final["output_tokens"], final["context_tokens"]) == ("final", "120000", "9000000")
    # The record itself stays as the meter wrote it.
    record = json.loads((reports / "agent_budget.json").read_text())[0]
    assert record["tokens"]["used"]["output_tokens"] == 40000 and record["tokens"]["sessions_without_usage"] == 1
