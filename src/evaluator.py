# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""
Centralized evaluator for AgentKernelArena.

Every task runs through a framework ``TaskSession``: the candidate's compile,
correctness and performance actions execute through the task's declared runner
(the generated ``_aka_eval`` evaluator for schema-v3 kernel tasks, the serving
runner for schema-v2 e2e tasks), and the baseline measured during initial
validation (remeasured beside the candidate for schema v3) sets the speedup.
"""
import logging
import math
import statistics
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Mapping, TYPE_CHECKING

from .testcases import (
    TestCaseResult,
    analyze_benchmark_method_consistency,
    analyze_workload_consistency,
    calculate_average_speedup,
    collect_benchmark_methods,
    save_performance_results,
)

if TYPE_CHECKING:
    from .task_session import TaskSession
    from .eval_tools.config import EvalToolsConfig
    from .eval_tools.contracts import SourceEvidence
    from .eval_tools.manager import EvalToolManager


def _valid_perf_cases(cases: List[TestCaseResult]) -> List[TestCaseResult]:
    """Return only test cases with valid positive execution time."""
    valid_cases: List[TestCaseResult] = []
    for case in cases:
        if (
            case.execution_time_ms is not None
            and math.isfinite(case.execution_time_ms)
            and case.execution_time_ms > 0
        ):
            valid_cases.append(case)
    return valid_cases


def evaluate_kernel(
    workspace: Path,
    task_config: Dict[str, Any],
    baseline_cases: List[TestCaseResult],
    logger: Optional[logging.Logger] = None,
    *,
    tool_manager: Optional["EvalToolManager"] = None,
    eval_tools_config: Optional["EvalToolsConfig | Mapping[str, Any]"] = None,
    tool_source_evidence: Optional["SourceEvidence | Mapping[str, Any]"] = None,
    tool_artifact_root: Optional[Path] = None,
    gpu_arch: Optional[str] = None,
    task_session: Optional["TaskSession"] = None,
    final_evaluation_pairs: Optional[int] = None,
    performance_block_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Standardized evaluation of the candidate through its framework TaskSession.

    Args:
        workspace: Workspace directory containing the candidate
        task_config: The session's execution configuration (``spec.to_mapping()``)
        baseline_cases: Baseline performance cases from initial task validation;
            replaced by the remeasured baseline (schema v3) or the serving pairs
        logger: Optional logger
        task_session: The framework session that owns the case manifest, the
            frozen baseline and the harness snapshot (required)

    Returns:
        Dict with evaluation results:
        - pass_compilation: bool
        - pass_correctness: bool
        - best_optimized_execution_time: float (ms, average)
        - average_speedup: float
        - compilation_error_message: Optional[str]
        - correctness_error_message: Optional[str]
        - pass_tool_gate: bool (independent from numerical correctness)
        - tool_policy_satisfied: bool
        - tool_evaluation: Optional[dict]
    """
    if task_session is None:
        raise ValueError("Evaluation requires the framework TaskSession and original case manifest")
    log = logger or logging.getLogger(__name__)
    log.info("=" * 80)
    log.info("Starting centralized kernel evaluation")
    log.info("=" * 80)
    
    results = {
        'pass_compilation': False,
        'pass_correctness': False,
        'best_optimized_execution_time': 0.0,
        'average_speedup': 0.0,
        'valid_baseline_cases': 0,
        'valid_optimized_cases': 0,
        'compilation_error_message': None,
        'correctness_error_message': None,
        'speedup_calculation_error_message': None,
        'benchmark_method_consistent': False,
        'benchmark_method_mismatches': [],
        'workload_consistent': False,
        'workload_mismatches': [],
        'pass_tool_gate': True,
        'tool_policy_satisfied': True,
        'tool_evaluation': None,
    }
    
    # 1. Compilation check
    log.info("Step 1: Checking compilation...")
    pass_compilation, comp_error = _session_check(task_session, "compile")
    results['pass_compilation'] = pass_compilation
    results['compilation_error_message'] = comp_error
    
    if not pass_compilation:
        log.warning("Compilation failed, skipping correctness and performance checks")
        return results
    
    # 2. Correctness check
    log.info("Step 2: Checking correctness...")
    pass_correctness, corr_error = _session_check(task_session, "correctness")
    results['pass_correctness'] = pass_correctness
    results['correctness_error_message'] = corr_error
    
    if not pass_correctness:
        log.warning("Correctness failed, skipping performance measurement")
        return results

    # 3. Optional evaluation tools.  Keep their outcome separate from ordinary
    # correctness: a race/memory/numerical-semantic finding is distinct evidence,
    # and unsupported tooling must never be reported as a correctness failure.
    # The policy decides only whether performance may proceed.
    if eval_tools_config is not None:
        from .eval_tools.config import EvalToolsConfig, merge_task_tool_config
        from .eval_tools.manager import BASELINE_ALSO_FOUND

        parsed_tool_config = (
            eval_tools_config
            if isinstance(eval_tools_config, EvalToolsConfig)
            else EvalToolsConfig.from_mapping(eval_tools_config)
        )
        parsed_tool_config = merge_task_tool_config(
            parsed_tool_config, task_config
        )
        if parsed_tool_config.enabled:
            log.info("Step 3: Running isolated evaluation tools...")
            if tool_manager is None:
                raise ValueError(
                    "evaluation_tools are enabled but no EvalToolManager was provided"
                )
            report = tool_manager.evaluate(
                workspace=workspace,
                task_config=task_config,
                config=parsed_tool_config,
                gpu_arch=gpu_arch,
                artifact_root=tool_artifact_root,
                original_evidence=tool_source_evidence,
            )
            results['tool_evaluation'] = report.to_dict()
            for evaluation in report.evaluations:
                tool_result = evaluation.result
                if tool_result is not None and tool_result.metadata.get(BASELINE_ALSO_FOUND):
                    check = tool_result.metadata.get("baseline_check") or {}
                    log.warning(
                        "Evaluation tool %s: %s finding(s) in %d report(s) not blocking because the baseline "
                        "has each of them too: %s",
                        tool_result.tool, check.get("excused_distinct", "?"), tool_result.findings_count,
                        ", ".join(sorted({item.kind for item in tool_result.findings})),
                    )
            results['pass_tool_gate'] = report.decision.allowed
            results['tool_policy_satisfied'] = report.decision.policy_satisfied
            if not report.decision.allowed:
                log.warning(
                    "Evaluation-tool %s policy blocked performance: %s",
                    report.decision.policy.value,
                    ", ".join(report.decision.blocking or report.decision.reasons)
                    or "unspecified tool failure",
                )
                return results

    # 4. Performance measurement (only after compilation, correctness, and any
    # required tool policy have passed).
    if performance_block_reason:
        results['speedup_calculation_error_message'] = performance_block_reason
        log.warning("Skipping invalid performance measurement: %s", performance_block_reason)
        return results
    log.info("Step 4: Measuring performance...")
    from .task_protocol import performance_cases
    # Declared case weights of a weighted schema-v3 task; None weights every case equally.
    case_weights = None

    try:
        from .measurement import measurement_kind, paired_throughput
        if measurement_kind(task_config) == "serving":
            pairs = []
            from .measurement import serving_pair_count
            declared_pairs = task_config["evaluation"]["measurement"]["pairs"]
            count = serving_pair_count(task_config, final_evaluation_pairs)
            for index in range(count):
                measured = {}
                for role in (("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")):
                    if role == "candidate":
                        performance = task_session.candidate_action("performance").result
                    else:
                        performance = task_session.baseline_action("performance").result
                    if not performance.passed:
                        raise ValueError(performance.reason or "Serving performance failed")
                    measured[role] = performance_cases(performance)
                pairs.append((measured["baseline"], measured["candidate"]))
            results["serving_measurement"] = paired_throughput(pairs,
                minimum_speedup_ratio=task_config["evaluation"]["measurement"].get("minimum_speedup_ratio", 1.0))
            results["serving_measurement"].update(
                declared_pairs=declared_pairs,
                pair_count_override=final_evaluation_pairs,
                statistical_significance="not_assessed")
            save_performance_results(pairs[-1][0], workspace, "baseline_perf.yaml", logger)
            results["serving_measurement"]["raw_pairs"] = [
                {"baseline": [vars(c) for c in b], "candidate": [vars(c) for c in cnd]}
                for b, cnd in pairs]
            baseline_cases[:] = pairs[-1][0]
            optimized_cases = pairs[-1][1]
            limit = (task_config.get("evaluation", {}).get("measurement", {})).get("max_p99_tpot_ms")
            if limit is not None:
                latencies = [c.metadata.get("metrics", {}).get("p99_tpot_ms") for _, rows in pairs for c in rows]
                if any(value is None for value in latencies):
                    raise ValueError("Serving latency limit declared but a measurement omitted p99_tpot_ms")
                if any(value > limit for value in latencies):
                    raise ValueError("Serving latency limit exceeded")
        elif task_session.spec.contract is not None:
            case_weights = task_session.spec.case_weights
            # Schema-v3: remeasure the baseline next to the candidate in
            # fresh processes, in balanced B C C B blocks, and average each arm
            # per case, so drift cannot favor either side. Several processes
            # per arm average out process-to-process offsets; the per-case
            # spread and a paired interval are reported with the result.
            rounds = {"baseline": [], "candidate": []}
            for role in evaluation_order(task_session.spec.contract):
                if role == "candidate":
                    performance = task_session.candidate_action("performance").result
                else:
                    performance = task_session.baseline_action("performance").result
                if not performance.passed:
                    raise ValueError(performance.reason or f"{role} performance failed")
                rounds[role].append(performance_cases(performance))
            baseline_cases[:] = _mean_cases(rounds["baseline"])
            optimized_cases = _mean_cases(rounds["candidate"])
            results["interleaved_rounds"] = {
                role: [[{"id": c.test_case_id, "ms": c.execution_time_ms} for c in run] for run in runs]
                for role, runs in rounds.items()}
            results["interleaved_statistics"] = interleaved_statistics(rounds)
        else:
            performance = task_session.candidate_action("performance").result
            if not performance.passed:
                raise ValueError(performance.reason or "Candidate performance failed")
            optimized_cases = performance_cases(performance)
    except (ValueError, RuntimeError, OSError) as exc:
        results['speedup_calculation_error_message'] = str(exc)
        log.warning("V2 candidate performance failed: %s", exc)
        optimized_cases = []
    
    if optimized_cases:
        # Save optimized results
        save_performance_results(optimized_cases, workspace, "optimized_perf.yaml", logger, weights=case_weights)
        # Record the timing method(s) used for the optimized measurement so the final
        # task_result can flag mixed-method (baseline vs optimized) comparisons.
        results['optimized_benchmark_methods'] = collect_benchmark_methods(optimized_cases)
        # The baseline method is the immutable policy for each case. A
        # candidate that cannot replay a graph must remain incomparable; it may
        # not select a second Event baseline after seeing its own fallback.
        comparison_baseline_cases = baseline_cases
        valid_optimized_cases = _valid_perf_cases(optimized_cases)
        valid_baseline_cases = _valid_perf_cases(comparison_baseline_cases)
        results['valid_optimized_cases'] = len(valid_optimized_cases)
        results['valid_baseline_cases'] = len(valid_baseline_cases)
        method_consistent, method_mismatches = analyze_benchmark_method_consistency(
            valid_baseline_cases,
            valid_optimized_cases,
            logger,
            require_complete_match=True,
        )
        results['benchmark_method_consistent'] = method_consistent
        results['benchmark_method_mismatches'] = method_mismatches
        workload_consistent, workload_mismatches = analyze_workload_consistency(
            valid_baseline_cases, valid_optimized_cases, logger,
        )
        results['workload_consistent'] = workload_consistent
        results['workload_mismatches'] = workload_mismatches

        if not valid_optimized_cases:
            results['best_optimized_execution_time'] = 0.0
            log.warning(
                "No valid performance samples found (execution_time_ms <= 0 or invalid). "
                "best_optimized_execution_time is set to 0.0"
            )
        else:
            avg_optimized_time = sum(c.execution_time_ms for c in valid_optimized_cases) / len(valid_optimized_cases)
            results['best_optimized_execution_time'] = avg_optimized_time
            log.info(
                f"Performance: {len(valid_optimized_cases)}/{len(optimized_cases)} valid test case(s), "
                f"average time: {avg_optimized_time:.4f} ms"
            )

            # Calculate average speedup across valid test cases only
            if valid_baseline_cases:
                avg_baseline_time = sum(c.execution_time_ms for c in valid_baseline_cases) / len(valid_baseline_cases)
                log.info(
                    f"Baseline: {len(valid_baseline_cases)}/{len(comparison_baseline_cases)} valid test case(s), "
                    f"average time: {avg_baseline_time:.4f} ms"
                )

                if not workload_consistent:
                    error_msg = (
                        "Cannot calculate speedup because baseline and optimized "
                        "workloads differ or cases do not match completely: "
                        f"{workload_mismatches}"
                    )
                    results['speedup_calculation_error_message'] = error_msg
                    log.warning(error_msg)
                elif method_mismatches:
                    mismatch_parts = []
                    for item in method_mismatches:
                        if item.get('reason') == 'ambiguous_mixed_aggregate':
                            mismatch_parts.append(
                                f"{item['test_case_id']}: ambiguous aggregate "
                                f"{item['baseline_benchmark_method']!r}"
                            )
                        elif item.get('reason') == 'missing_or_unknown_benchmark_method':
                            mismatch_parts.append(
                                f"{item['test_case_id']}: missing or unknown method "
                                f"(baseline={item['baseline_benchmark_method']!r}, "
                                f"optimized={item['optimized_benchmark_method']!r})"
                            )
                        else:
                            mismatch_parts.append(
                                f"{item['test_case_id']}: "
                                f"{item['baseline_benchmark_method']!r} != "
                                f"{item['optimized_benchmark_method']!r}"
                            )
                    mismatch_summary = "; ".join(mismatch_parts)
                    error_msg = (
                        "Cannot calculate speedup because matched test cases used "
                        f"different benchmark methods: {mismatch_summary}"
                    )
                    results['speedup_calculation_error_message'] = error_msg
                    log.warning(error_msg)
                elif (
                    len(valid_baseline_cases) != len(comparison_baseline_cases)
                    or len(valid_optimized_cases) != len(optimized_cases)
                ):
                    error_msg = (
                        "Cannot calculate speedup because performance results contain invalid "
                        "test case timings: "
                        f"baseline_valid={len(valid_baseline_cases)}/{len(comparison_baseline_cases)}, "
                        f"optimized_valid={len(valid_optimized_cases)}/{len(optimized_cases)}"
                    )
                    results['speedup_calculation_error_message'] = error_msg
                    log.warning(error_msg)
                else:
                    if "serving_measurement" in results:
                        avg_speedup = results["serving_measurement"]["speedup_ratio"]
                    else:
                        avg_speedup = calculate_average_speedup(
                            valid_baseline_cases, valid_optimized_cases, logger,
                            require_complete_match=True, weights=case_weights,
                        )
                    if avg_speedup > 0:
                        results['average_speedup'] = avg_speedup
                        log.info(f"Average speedup: {avg_speedup:.2f}x")
                        pytorch_cases = _pytorch_baseline_cases(valid_baseline_cases)
                        pytorch_failures = _pytorch_baseline_failures(None, valid_baseline_cases)
                        if pytorch_failures:
                            results['pytorch_baseline_failures'] = pytorch_failures
                        elif pytorch_cases:
                            results['pytorch_baseline_speedup'] = calculate_average_speedup(
                                pytorch_cases, valid_optimized_cases, logger, require_complete_match=True,
                                weights=case_weights)
                            log.info(f"Speedup over the PyTorch baseline: "
                                     f"{results['pytorch_baseline_speedup']:.2f}x")
                        elif (task_config.get("contract") or {}).get("baseline_language") == "pytorch":
                            results['pytorch_baseline_speedup'] = avg_speedup
                    else:
                        error_msg = (
                            "Cannot calculate speedup because baseline and optimized "
                            "test cases did not match completely"
                        )
                        results['speedup_calculation_error_message'] = error_msg
                        log.warning(error_msg)
            else:
                if comparison_baseline_cases:
                    error_msg = (
                        "Baseline data exists but has no valid performance samples "
                        "(execution_time_ms <= 0 or invalid). Cannot calculate speedup."
                    )
                    results['speedup_calculation_error_message'] = error_msg
                    log.warning(error_msg)
                else:
                    error_msg = "Baseline not available, cannot calculate speedup"
                    results['speedup_calculation_error_message'] = error_msg
                    log.warning(error_msg)
    else:
        log.warning("Failed to measure optimized execution time")
    
    log.info("=" * 80)
    log.info("Evaluation completed")
    log.info("=" * 80)
    
    return results


# Final-evaluation order of fresh performance processes: four per arm in
# balanced B C C B blocks. A kernel-task performance action takes about
# 10-35 s, so this costs four more actions than the earlier B C B C.
FINAL_EVALUATION_ORDER = ("baseline", "candidate", "candidate", "baseline") * 2
# A multi-GPU task keeps the earlier two processes per arm: it holds a node's GPU group, and its
# evaluation must fit the QA auditor's budget (QA-EVAL-BUDGET), which counts two per role.
MULTI_GPU_EVALUATION_ORDER = ("baseline", "candidate") * 2


def evaluation_order(contract: dict | None) -> tuple[str, ...]:
    """The final (and held-out) evaluation's order of fresh performance processes for a task.

    ``contract`` is the task's ``TaskSpec.contract`` record, or None for a schema-v2 task.
    """
    return MULTI_GPU_EVALUATION_ORDER if (contract or {}).get("world_size", 1) > 1 else FINAL_EVALUATION_ORDER


# A case whose per-process times vary by more than this coefficient of
# variation in either arm is flagged; its speedup is less certain than the
# others'.
HIGH_VARIANCE_CV = 0.05
# Two-sided 95% Student t quantiles by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def interleaved_statistics(rounds: Dict[str, List[List[TestCaseResult]]]) -> Dict[str, Any]:
    """Per case: each arm's spread over its processes and a paired 95% speedup interval.

    The k-th baseline process is paired with the k-th candidate process (they
    are adjacent in the interleaved order); the interval is a t interval of the
    mean log ratio over those pairs. It describes run-to-run variation only.
    A case that is missing from a process or has an invalid time gets
    ``{"skipped": reason}`` instead; scoring checks case identity separately.
    """
    stats: Dict[str, Any] = {}
    by_role = {role: [{c.test_case_id: c.execution_time_ms for c in run} for run in runs]
               for role, runs in rounds.items()}
    pairs = min(len(by_role.get("baseline", [])), len(by_role.get("candidate", [])))
    if pairs == 0:
        return stats
    case_ids = sorted({case_id for runs in by_role.values() for run in runs for case_id in run})
    for case_id in case_ids:
        missing = {role: sum(case_id not in run for run in runs) for role, runs in by_role.items()}
        if any(missing.values()):
            stats[case_id] = {"skipped": "missing from " + ", ".join(
                f"{count} of {len(by_role[role])} {role} processes" for role, count in missing.items() if count)}
            continue
        times = {role: [run[case_id] for run in runs] for role, runs in by_role.items()}
        if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
               for values in times.values() for t in values):
            stats[case_id] = {"skipped": "a process reported a missing, non-finite or non-positive time"}
            continue
        cv = {role: (statistics.stdev(values) / statistics.fmean(values) if len(values) > 1 else 0.0)
              for role, values in times.items()}
        logs = [math.log(times["baseline"][k] / times["candidate"][k]) for k in range(pairs)]
        entry = {"baseline_cv": cv["baseline"], "candidate_cv": cv["candidate"],
                 "high_variance": max(cv.values()) > HIGH_VARIANCE_CV,
                 "speedup_paired_mean": math.exp(statistics.fmean(logs)), "pairs": pairs}
        if pairs > 1:
            half = _T95.get(pairs - 1, 1.96) * statistics.stdev(logs) / math.sqrt(pairs)
            entry["speedup_ci95"] = [math.exp(statistics.fmean(logs) - half), math.exp(statistics.fmean(logs) + half)]
        stats[case_id] = entry
    return stats


def _mean_cases(runs: List[List[TestCaseResult]]) -> List[TestCaseResult]:
    """Per-case mean time over repeated runs with identical case identities."""
    first = runs[0]
    by_id = [{case.test_case_id: case for case in run} for run in runs]
    if any(set(rows) != set(by_id[0]) for rows in by_id):
        raise ValueError("Repeated performance runs reported different cases")
    merged = []
    for case in first:
        times = [rows[case.test_case_id].execution_time_ms for rows in by_id]
        methods = {rows[case.test_case_id].metadata.get("benchmark_method") for rows in by_id}
        if len(methods) != 1:
            raise ValueError(f"Case {case.test_case_id} changed timing method between runs")
        metadata = dict(case.metadata)
        metadata["round_times_ms"] = times
        secondary = [rows[case.test_case_id].metadata.get("pytorch_baseline") for rows in by_id]
        metadata.pop("pytorch_baseline", None)
        if all(secondary):
            pytorch_times = [row["execution_time_ms"] for row in secondary]
            metadata["pytorch_baseline"] = {**secondary[0], "round_times_ms": pytorch_times,
                                            "execution_time_ms": sum(pytorch_times) / len(pytorch_times)}
        failed = [rows[case.test_case_id].metadata.get("pytorch_baseline_failure") for rows in by_id]
        metadata.pop("pytorch_baseline_failure", None)
        if any(failed):
            metadata["pytorch_baseline_failure"] = next(failure for failure in failed if failure)
        merged.append(TestCaseResult(case.test_case_id, case.shape, sum(times) / len(times), metadata))
    return merged


def _pytorch_baseline_cases(baseline_cases: List[TestCaseResult]) -> Optional[List[TestCaseResult]]:
    """The PyTorch baseline's times, measured beside every baseline case, or None."""
    rows = [case.metadata.get("pytorch_baseline") for case in baseline_cases]
    if not rows or not all(rows):
        return None
    # The PyTorch timing's own method and cache identity replace the baseline's.
    return [TestCaseResult(case.test_case_id, case.shape, row["execution_time_ms"], {**case.metadata, **row})
            for case, row in zip(baseline_cases, rows)]


def _pytorch_baseline_failures(correctness: Optional[dict],
                               baseline_cases: List[TestCaseResult]) -> List[Dict[str, Any]]:
    """The cases on which the PyTorch baseline failed its check (baseline correctness) or its timing (baseline
    performance), each {test_case_id, action, failure_kind}."""
    failures = []
    for row in (correctness or {}).get("cases") or []:
        secondary = (row.get("metrics") or {}).get("pytorch_baseline")
        if isinstance(secondary, dict) and not secondary.get("passed"):
            failures.append({"test_case_id": row.get("test_case_id"), "action": "correctness",
                             "failure_kind": secondary.get("failure_kind", "numerical_mismatch")})
    for case in baseline_cases:
        failure = case.metadata.get("pytorch_baseline_failure")
        if isinstance(failure, dict):
            failures.append({"test_case_id": case.test_case_id, "action": "performance",
                             "failure_kind": failure.get("failure_kind", "execution_error")})
    return failures


def _session_check(session: "TaskSession", action: str) -> Tuple[bool, Optional[str]]:
    try:
        result = session.candidate_action(action).result
        return result.passed, result.reason
    except (ValueError, RuntimeError, OSError) as exc:
        return False, str(exc)


def evaluate_task_session(session: "TaskSession", *, eval_config: dict,
                          logger: Optional[logging.Logger] = None,
                          result_metadata: Optional[dict] = None) -> Dict[str, Any]:
    """Run the same final candidate pipeline for main, quality_loop and retries.

    The session retains the original manifest, baseline and harness boundary.
    Each call executes fresh candidate actions and writes a new scored report.
    """
    from dataclasses import asdict
    from .eval_tools.config import EvalToolsConfig, merge_task_tool_config
    from .eval_tools.contracts import SourceEvidence
    from .eval_tools.evidence import capture_submission_evidence, load_submission_evidence
    from .score import ROOFLINE_PROGRESS, read_report, roofline_for_arch, task_result_scoring
    from .task_protocol import performance_cases
    from .task_runtime import bind_session_runtime

    log = logger or session.logger
    if result_metadata and set(result_metadata) - {"agent_execution", "process_sweep"}:
        raise ValueError("Unsupported supplemental evaluation metadata")
    sweep = (result_metadata or {}).get("process_sweep") or {}
    performance_block_reason = None
    if sweep.get("status") == "leftovers" or (sweep.get("required") and sweep.get("status") != "clean"):
        performance_block_reason = "Process sweep did not establish a clean measurement: " + str(sweep.get("status"))
    config = session.spec.to_mapping()
    tools = merge_task_tool_config(EvalToolsConfig.from_mapping(eval_config), config)
    baseline = session.results.get(("task_validation", "baseline", "performance"))
    baseline_cases = performance_cases(baseline.result) if baseline and baseline.result.passed else []
    if baseline_cases:
        save_performance_results(baseline_cases, session.workspace, "baseline_perf.yaml", log,
                                 weights=session.spec.case_weights)
    result = {"pass_compilation": False, "pass_correctness": False,
              "pass_tool_gate": not tools.enabled, "tool_policy_satisfied": not tools.enabled,
              "average_speedup": 0.0, "best_optimized_execution_time": 0.0}
    runtime = None
    initial = session.initial_validation
    try:
        runtime = bind_session_runtime(session)
        if initial is None or not initial.accepted:
            reasons = "; ".join(initial.errors) if initial else "not performed"
            raise RuntimeError("Initial task validation failed: " + reasons)
        session.verify_candidate_harness()
        session.verify_baseline_sources()
        manager, source, artifact_root = None, None, None
        if tools.enabled:
            from .eval_tools.factory import create_default_manager, task_artifact_root

            storage = session.state_directory / "tool_submission"
            original = (load_submission_evidence(storage, task_config=config,
                                                 protected_paths=session.harness.digests)
                        if storage.exists() else capture_submission_evidence(
                            session.workspace, config, storage, protected_paths=session.harness.digests,
                            original_workspace=session.baseline_workspace))
            if original.workspace != session.workspace:
                raise RuntimeError("Tool source evidence belongs to another candidate workspace")
            original.verify()
            source = SourceEvidence(
                original_root=str(original.files_dir), original_fingerprint=original.fingerprint,
                candidate_fingerprint=original.candidate_fingerprint(),
                metadata={"manifest": str(original.storage_dir / "manifest.json")})
            manager = create_default_manager()
            artifact_root = task_artifact_root(session.workspace)
        from .run_budget import budget_policy
        policy = budget_policy(eval_config) or {}
        result = evaluate_kernel(
            session.workspace, config, baseline_cases, log, tool_manager=manager,
            eval_tools_config=tools, tool_source_evidence=source, tool_artifact_root=artifact_root,
            gpu_arch=runtime["gpu_arch"], task_session=session,
            final_evaluation_pairs=policy.get("final_evaluation_pairs"),
            performance_block_reason=performance_block_reason)
        session.verify_candidate_harness()
        session.verify_baseline_sources()
    except (ValueError, RuntimeError, OSError) as exc:
        log.exception("V2 framework evaluation failed")
        result.update(pass_compilation=False, pass_correctness=False, average_speedup=0.0,
                      best_optimized_execution_time=0.0, framework_error=f"{type(exc).__name__}: {exc}",
                      compilation_error_message=str(exc), benchmark_method_consistent=False)
    from .measurement import measurement_kind
    result.update(measurement_kind=measurement_kind(config), task_schema_version=2, runtime_identity=runtime,
                  initial_task_validation=asdict(initial) if initial is not None else None)
    if session.spec.case_weights is not None:
        # The speedup_ratio of a weighted task is sum(w*t_baseline)/sum(w*t_candidate) over these cases.
        result["case_weights"] = session.spec.case_weights
    try:
        # The record read from the task package. An agent never has it: no workspace file holds it.
        roofline = session.spec.roofline
    except ValueError as exc:
        # Fail closed. A task with a roofline whose specification came without the record (it was
        # rebuilt from a workspace or session file) must not be scored by plain speedup instead.
        log.error("The task's roofline is not available to the evaluator: %s", exc)
        result.update(pass_compilation=False, pass_correctness=False, average_speedup=0.0,
                      best_optimized_execution_time=0.0, benchmark_method_consistent=False,
                      framework_error=result.get("framework_error") or f"{type(exc).__name__}: {exc}")
        roofline = None
        # The task is scored by progress and this evaluation could not be: the report names that
        # method with its score of 0, so a run does not look as if it had scored some tasks by speedup.
        result["score_method"] = ROOFLINE_PROGRESS
    if runtime is not None:
        # The roofline's times hold for one GPU architecture: on another one the task keeps the
        # speedup score. Without a bound runtime the evaluation has failed and scores 0 either way.
        roofline = roofline_for_arch(roofline, runtime.get("gpu_arch"))
    if roofline is not None:
        # A task with a roofline is scored by progress toward it (src/score.py). The record comes
        # from the task package, and the candidate's starting state decides the base of the score.
        # The method is recorded beside the record, not only implied by it: a report that later
        # loses its roofline is then still known to need one (task_result_scoring).
        result["roofline"] = roofline
        result["candidate_initial_state"] = session.spec.candidate.initial_state
        result["score_method"] = ROOFLINE_PROGRESS
    source_evidence = session.candidate_source_evidence()
    result["evaluated_candidate_sources"] = source_evidence["sources"]
    if source_evidence["error"]:
        result.update(candidate_source_error=source_evidence["error"],
                      pass_compilation=False, pass_correctness=False, average_speedup=0.0,
                      best_optimized_execution_time=0.0, benchmark_method_consistent=False)
    correctness = session.results.get(("task_validation", "baseline", "correctness"))
    if correctness is not None:
        result["baseline_correctness"] = correctness.result.to_mapping()
    pytorch_failures = _pytorch_baseline_failures(result.get("baseline_correctness"), baseline_cases)
    pytorch_failures += [item for item in result.get("pytorch_baseline_failures", [])
                         if item not in pytorch_failures]
    if pytorch_failures:
        # The PyTorch baseline never sets the score: its failure leaves the baseline standing and only
        # withdraws the speedup over it.
        result.pop("pytorch_baseline_speedup", None)
        result["pytorch_baseline_failures"] = pytorch_failures
        log.warning("The PyTorch baseline failed on %d case(s): %s; no pytorch_baseline_speedup",
                    len(pytorch_failures), [item["test_case_id"] for item in pytorch_failures[:8]])
    if result_metadata:
        # Only supplemental agent evidence is accepted; callers cannot replace
        # acceptance, timings, framework errors, or task/runtime identity.
        result.update(result_metadata)
    from .candidate_verification import verify_candidate, apply_review
    apply_review(result, verify_candidate(session, result, eval_config, log))
    agent_name = eval_config.get("agent", {}).get("template", "unknown")
    contract = session.spec.contract or {}
    write_task_result(session.workspace, result, baseline_cases, session.spec.task_id, agent_name, log,
                      target_language=session.spec.target_language or session.spec.candidate.language,
                      operator=(contract.get("operator") or {}).get("name"),
                      operator_category=(contract.get("operator") or {}).get("category"))
    task_result_scoring(str(session.workspace))
    # Read back like every report in a workspace: not through a link, not waiting on a pipe.
    report, unusable = read_report(session.workspace / "task_result.yaml")
    if report is None:
        raise RuntimeError("The scored task_result.yaml cannot be read back: " + (unusable or "it is missing"))
    return report


def write_task_result(
    workspace: Path,
    evaluation_results: Dict[str, Any],
    baseline_cases: List[TestCaseResult],
    task_name: str,
    agent_name: str,
    logger: Optional[logging.Logger] = None,
    create_plots: bool = True,
    target_language: Optional[str] = None,
    operator: Optional[str] = None,
    operator_category: Optional[str] = None,
) -> None:
    """
    Write standardized task_result.yaml file and optionally create performance plots.
    
    Args:
        workspace: Workspace directory
        evaluation_results: Results from evaluate_kernel()
        baseline_cases: Baseline test case results
        task_name: Name of the task
        agent_name: Name of the agent that generated the kernel
        logger: Optional logger
        create_plots: Whether to create performance comparison plots
        target_language: Language the candidate was written in (the run's target)
        operator: Schema-v3 operator name (None for tasks without a contract)
        operator_category: Schema-v3 operator category (None without a contract)
    """
    log = logger or logging.getLogger(__name__)
    
    # Get average baseline time
    avg_baseline_time = 0.0
    comparison_baseline_cases = baseline_cases
    valid_baseline_cases = _valid_perf_cases(comparison_baseline_cases)
    if valid_baseline_cases:
        avg_baseline_time = sum(c.execution_time_ms for c in valid_baseline_cases) / len(valid_baseline_cases)
    elif baseline_cases:
        log.warning(
            "No valid baseline performance samples found (execution_time_ms <= 0 or invalid). "
            "base_execution_time is set to 0.0"
        )
    
    # Get results
    optimized_time = evaluation_results.get('best_optimized_execution_time', 0.0)
    avg_speedup = evaluation_results.get('average_speedup', 0.0)
    speedup_error = evaluation_results.get('speedup_calculation_error_message')
    benchmark_method_consistent = bool(
        evaluation_results.get('benchmark_method_consistent', False)
    )
    workload_consistent = evaluation_results.get('workload_consistent', True)
    if not workload_consistent:
        avg_speedup = 0.0
    
    # Surface task-wide method sets for diagnostics, but enforce consistency on
    # matched cases.  One shape may use graph while another falls back to events;
    # that is fair as long as each baseline/optimized pair uses the same method.
    baseline_methods = collect_benchmark_methods(comparison_baseline_cases)
    optimized_methods = evaluation_results.get('optimized_benchmark_methods', [])
    benchmark_method_mismatches = evaluation_results.get(
        'benchmark_method_mismatches', []
    )
    if benchmark_method_mismatches:
        log.warning(
            "Benchmark method mismatch on matched case(s); speedup_ratio is disabled: %s",
            benchmark_method_mismatches,
        )

    task_result = {
        'task_name': task_name,
        'target_language': target_language,
        'operator': operator,
        'operator_category': operator_category,
        'pass_compilation': evaluation_results['pass_compilation'],
        'compilation_error_message': evaluation_results.get('compilation_error_message'),
        'pass_correctness': evaluation_results['pass_correctness'],
        'correctness_error_message': evaluation_results.get('correctness_error_message'),
        'pass_tool_gate': evaluation_results.get('pass_tool_gate', True),
        'tool_policy_satisfied': evaluation_results.get('tool_policy_satisfied', True),
        'base_execution_time': avg_baseline_time,  # Average baseline time
        'best_optimized_execution_time': optimized_time,  # Average optimized time
        'speedup_ratio': avg_speedup,  # Average speedup across test cases
        'baseline_benchmark_methods': baseline_methods,
        'optimized_benchmark_methods': optimized_methods,
        'benchmark_method_consistent': benchmark_method_consistent,
        'benchmark_method_mismatches': benchmark_method_mismatches,
        'workload_consistent': workload_consistent,
        'workload_mismatches': evaluation_results.get('workload_mismatches', []),
        'valid_baseline_cases': len(valid_baseline_cases),
        'valid_optimized_cases': evaluation_results.get('valid_optimized_cases', 0),
        'speedup_calculation_error_message': speedup_error,
        'optimization_summary': f'Optimized by {agent_name} using centralized evaluator'
    }
    tool_evaluation = evaluation_results.get('tool_evaluation')
    if tool_evaluation is not None:
        task_result['tool_evaluation'] = tool_evaluation
    for field in (
        'task_schema_version', 'runtime_identity', 'initial_task_validation',
        'baseline_correctness', 'agent_execution', 'framework_error',
        'evaluated_candidate_sources', 'candidate_source_error', 'serving_measurement', 'measurement_kind',
        'interleaved_statistics',
        'process_sweep', 'candidate_verification', 'pass_verification', 'case_weights',
        # Schema-v3 per-round case times: the task value is computed from their per-case means.
        'interleaved_rounds', 'pytorch_baseline_speedup', 'pytorch_baseline_failures',
        # The task's roofline and the candidate's starting state: inputs of the progress score.
        # score_method: set by the evaluator for a task that is scored against a roofline.
        'roofline', 'candidate_initial_state', 'score_method',
    ):
        if field in evaluation_results:
            task_result[field] = evaluation_results[field]
    
    from .score import publish_report

    result_file = workspace / 'task_result.yaml'
    # A new file renamed into place: the workspace may hold a link at this path (publish_report).
    publish_report(result_file, yaml.safe_dump(task_result, default_flow_style=False, sort_keys=False))
    
    log.info(f"Written task_result.yaml to {result_file}")
    
    # Create performance plots if requested and both baseline and optimized data exist
    if create_plots and evaluation_results.get("measurement_kind", "kernel") == "kernel":
        try:
            from .plotting import plot_performance_comparison
            
            # Only create plots if we have performance data
            if (
                evaluation_results.get('best_optimized_execution_time', 0.0) > 0
                and baseline_cases
                and benchmark_method_consistent
                and not speedup_error
            ):
                plot_file = plot_performance_comparison(workspace, task_name, logger)
                if plot_file:
                    log.info(f"Created performance comparison plot: {plot_file}")
            elif not benchmark_method_consistent:
                log.warning(
                    "Skipping performance plots because benchmark methods are "
                    "not consistently matched"
                )
        except ImportError as e:
            log.warning(f"Could not create plots (matplotlib may not be installed): {e}")
        except Exception as e:
            log.warning(f"Failed to create performance plots: {e}")
