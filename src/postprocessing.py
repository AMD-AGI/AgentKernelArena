# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import logging
import csv
import hashlib
import json
import sys
import statistics
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from collections import Counter, defaultdict
try:
    from src.score import read_report, resolve_speedup_ratio, scored_roofline_version, task_result_scoring
except ModuleNotFoundError:
    # Allow direct execution: `python src/postprocessing.py`
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.score import read_report, resolve_speedup_ratio, scored_roofline_version, task_result_scoring


# agent_sandbox.status values; see src/agent_sandbox.py.
SANDBOX_STATUSES = ("enforced", "mixed", "not_applied", "off", "not_launched", "unattested", "invalid")
# Why an agent's search ended (agent_execution.budget.stop_reason) and the reason the agent gave
# itself (its stop report); see src/tools/agent_time_budget.py and src/prompts/agent_budget.py.
STOP_REASONS = ("agent_stopped", "time_limit", "output_token_limit", "context_token_limit", "agent_error")
STOP_CATEGORIES = ("target_reached", "no_more_ideas", "budget", "blocked", "other")
# Per-task budget evidence and the agents' own evaluations, for score-against-budget curves.
BUDGET_REPORT_NAME = "agent_budget.json"
EVALUATION_POINTS_NAME = "agent_evaluation_points.csv"


def _number(value: Any) -> Optional[float]:
    return value if type(value) in (int, float) and value == value else None


def _budget_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    """What a task's agent used of its limits and why its search ended; ``None`` where a result has no record.

    Reads ``agent_execution.budget`` of a task result, or the same fields from an earlier call.
    ``agent_output_tokens`` is ``None`` with ``agent_tokens_unreported`` set where the record says
    that no source reported token use, or that a session ended without its usage report: the use
    is then unknown, and the meter's count is not it.
    """
    execution = result.get("agent_execution")
    budget = execution.get("budget") if isinstance(execution, dict) else None
    if not isinstance(budget, dict):
        names = ("agent_budget_mode", "agent_stop_reason", "agent_stop_category", "agent_time_used_s",
                 "agent_time_limit_s", "agent_output_tokens", "agent_output_token_limit",
                 "agent_tokens_unreported")
        return {name: result.get(name) for name in names}
    report = budget.get("stop_report") if isinstance(budget.get("stop_report"), dict) else {}
    time_record = budget.get("time") if isinstance(budget.get("time"), dict) else {}
    tokens = budget.get("tokens") if isinstance(budget.get("tokens"), dict) else {}
    used = tokens.get("used") if isinstance(tokens.get("used"), dict) else {}
    limits = tokens.get("limits") if isinstance(tokens.get("limits"), dict) else {}
    mode, reason, category = budget.get("mode"), budget.get("stop_reason"), report.get("category")
    # The meter names the source that counted the tokens (``feed``). Null means that none reported
    # anything in the launch, as when a session is stopped before its only usage report: the count
    # beside it is then what the meter was left with, not what the agent used. A CLI that reports
    # only at the end of a session keeps its feed once one session has reported; a later session
    # that was cut off is then counted in ``sessions_without_usage`` and its tokens in nothing, so
    # the count is a part of the use and stands for the whole no better.
    without_usage = tokens.get("sessions_without_usage")
    unreported = ("feed" in tokens and tokens["feed"] is None) or (
        type(without_usage) in (int, float) and without_usage > 0)
    return {
        "agent_budget_mode": mode if isinstance(mode, str) and mode else None,
        "agent_stop_reason": reason if reason in STOP_REASONS else None,
        "agent_stop_category": category if category in STOP_CATEGORIES else None,
        "agent_time_used_s": _number(time_record.get("used_s")),
        "agent_time_limit_s": _number(time_record.get("limit_s")),
        "agent_output_tokens": None if unreported else _number(used.get("output_tokens")),
        "agent_output_token_limit": _number(limits.get("output_tokens")),
        "agent_tokens_unreported": unreported,
    }


def _budget_label(budget: Dict[str, Any]) -> Optional[str]:
    """One report line about a task's search, or ``None`` for a result without budget evidence."""
    if budget["agent_stop_reason"] is None and budget["agent_time_used_s"] is None:
        return None
    reason = budget["agent_stop_reason"] or "N/A"
    if budget["agent_stop_category"]:
        reason += f" ({budget['agent_stop_category']})"
    parts = [f"Search ended: {reason}"]
    if budget["agent_time_used_s"] is not None:
        limit = budget["agent_time_limit_s"]
        parts.append(f"Agent time: {budget['agent_time_used_s'] / 3600:.2f} h"
                     + (f" of {limit / 3600:.2f} h" if limit else ""))
    limit = budget["agent_output_token_limit"]
    if budget["agent_output_tokens"] is not None:
        parts.append(f"Output tokens: {int(budget['agent_output_tokens']):,}"
                     + (f" of {int(limit):,}" if limit else ""))
    elif budget["agent_tokens_unreported"]:
        parts.append("Output tokens: unknown (not every session reported its usage)"
                     + (f", limit {int(limit):,}" if limit else ""))
    return "  ".join(parts)


def _limit_label(value: Optional[float]) -> str:
    return "none" if value is None else str(int(value)) if float(value).is_integer() else repr(float(value))


def _budget_census(tasks: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """How many of the tasks ran under each budget mode, agent time limit and output-token limit.

    Scores compare only between runs whose agents searched under the same mode and limits, and
    ``src/tools/compare_runs.py`` reads this to say so. A task without a budget record (its agent
    was not launched, or the run predates the record) is not counted; ``none`` is a record that
    names no such limit.
    """
    census = {"modes": Counter(), "time_limits_s": Counter(), "output_token_limits": Counter()}
    for task in tasks:
        budget = _budget_fields(task)
        if budget["agent_budget_mode"] is None:
            continue
        census["modes"][budget["agent_budget_mode"]] += 1
        census["time_limits_s"][_limit_label(budget["agent_time_limit_s"])] += 1
        census["output_token_limits"][_limit_label(budget["agent_output_token_limit"])] += 1
    return {name: dict(sorted(counts.items())) for name, counts in census.items()}


def _outcome_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    """Keep absent legacy outcomes unknown; never infer acceptance from timing."""
    accepted = result.get("candidate_accepted")
    delivery = result.get("delivery_status")
    execution = result.get("agent_execution")
    execution = execution if isinstance(execution, dict) else {}
    status = execution.get("status", result.get("agent_execution_status"))
    changed = execution.get("candidate_changed", result.get("candidate_changed"))
    sandbox = result.get("agent_sandbox")
    sandbox_status = sandbox.get("status") if isinstance(sandbox, dict) else result.get("agent_sandbox_status")
    return {
        "candidate_accepted": accepted if type(accepted) is bool else None,
        "delivery_status": delivery if delivery in ("COMPLETE", "INCOMPLETE", "NOT_ACCEPTED") else None,
        "agent_execution_status": status if status in ("COMPLETED", "FAILED", "NOT_RUN", "BUDGET_EXHAUSTED") else None,
        "candidate_changed": changed if type(changed) is bool else None,
        "agent_sandbox_status": sandbox_status if sandbox_status in SANDBOX_STATUSES else None,
        "optimization_outcome": result.get('optimization_outcome') if result.get('optimization_outcome') in
            {'unchanged', 'unchanged_computation', 'accepted_change', 'rejected_change', 'not_accepted', 'incomplete'} else None,
    }


def _outcome_counts(tasks: List[Dict[str, Any]]) -> Dict[str, int]:
    outcomes = [_outcome_fields(task) for task in tasks]
    return {
        "candidate_accepted_count": sum(row["candidate_accepted"] is True for row in outcomes),
        "candidate_rejected_count": sum(row["candidate_accepted"] is False for row in outcomes),
        "candidate_acceptance_unknown_count": sum(row["candidate_accepted"] is None for row in outcomes),
        "delivery_complete_count": sum(row["delivery_status"] == "COMPLETE" for row in outcomes),
        "delivery_incomplete_count": sum(row["delivery_status"] == "INCOMPLETE" for row in outcomes),
        "delivery_not_accepted_count": sum(row["delivery_status"] == "NOT_ACCEPTED" for row in outcomes),
        "delivery_unknown_count": sum(row["delivery_status"] is None for row in outcomes),
        "agent_completed_count": sum(row["agent_execution_status"] == "COMPLETED" for row in outcomes),
        "agent_failed_count": sum(row["agent_execution_status"] == "FAILED" for row in outcomes),
        "agent_not_run_count": sum(row["agent_execution_status"] == "NOT_RUN" for row in outcomes),
        "agent_budget_exhausted_count": sum(row["agent_execution_status"] == "BUDGET_EXHAUSTED" for row in outcomes),
        "agent_execution_unknown_count": sum(row["agent_execution_status"] is None for row in outcomes),
        "candidate_changed_count": sum(row["candidate_changed"] is True for row in outcomes),
        "candidate_unchanged_count": sum(row["candidate_changed"] is False for row in outcomes),
        "candidate_change_unknown_count": sum(row["candidate_changed"] is None for row in outcomes),
        **{f"agent_sandbox_{status}_count": sum(row["agent_sandbox_status"] == status for row in outcomes)
           for status in SANDBOX_STATUSES},
        "agent_sandbox_unknown_count": sum(row["agent_sandbox_status"] is None for row in outcomes),
        **_stop_counts(tasks),
    }


def _stop_counts(tasks: List[Dict[str, Any]]) -> Dict[str, int]:
    """Why the agents' searches ended, and the reasons the agents that stopped themselves gave."""
    budgets = [_budget_fields(task) for task in tasks]
    stopped = [row for row in budgets if row["agent_stop_reason"] == "agent_stopped"]
    return {
        **{f"agent_stop_{reason}_count": sum(row["agent_stop_reason"] == reason for row in budgets)
           for reason in STOP_REASONS},
        "agent_stop_unknown_count": sum(row["agent_stop_reason"] is None for row in budgets),
        **{f"agent_stop_report_{category}_count": sum(row["agent_stop_category"] == category for row in stopped)
           for category in STOP_CATEGORIES},
        "agent_stop_report_missing_count": sum(row["agent_stop_category"] is None for row in stopped),
    }


def _task_status(task: Dict[str, Any]) -> str:
    outcome = _outcome_fields(task)
    if outcome["candidate_accepted"] is False or outcome["delivery_status"] == "NOT_ACCEPTED":
        return "NOT_ACCEPTED"
    if outcome["delivery_status"] == "INCOMPLETE":
        return "INCOMPLETE"
    if outcome["candidate_accepted"] is True:
        return "ACCEPTED"
    return "PASS" if task.get("pass_correctness") else ("PARTIAL" if task.get("pass_compilation") else "FAIL")


def _acceptance_label(value: Any) -> str:
    return "YES" if value is True else "NO" if value is False else "N/A"


def _task_label(task: Dict[str, Any]) -> str:
    """Task id plus the target language: results are keyed by (task, language)."""
    language = task.get('target_language')
    return f"{task['task_name']} [{language}]" if language else str(task['task_name'])


def _timing_spread(stats: Any) -> Optional[Dict[str, Any]]:
    """Summary of a task's interleaved_statistics: high-variance cases and per-case 95% intervals."""
    if not isinstance(stats, dict) or not stats:
        return None
    measured = {case: entry for case, entry in stats.items()
                if isinstance(entry, dict) and "skipped" not in entry}
    return {
        "cases": len(measured),
        "high_variance": sorted(case for case, entry in measured.items() if entry.get("high_variance")),
        "speedup_ci95": {case: entry["speedup_ci95"] for case, entry in measured.items()
                         if isinstance(entry.get("speedup_ci95"), list)},
        "skipped": {case: entry["skipped"] for case, entry in stats.items()
                    if isinstance(entry, dict) and "skipped" in entry},
    }


def _timing_spread_label(spread: Optional[Dict[str, Any]]) -> str:
    if not spread:
        return "N/A"
    flagged = spread["high_variance"]
    text = (f"{len(flagged)}/{spread['cases']} cases high variance: {', '.join(flagged)}" if flagged
            else f"{spread['cases']} cases, none high variance")
    if spread["skipped"]:
        text += f"; {len(spread['skipped'])} not assessed"
    return text


def _build_general_report_lines(
    aggregate_result: Dict[str, Any], 
    run_metadata: Optional[Dict[str, str]] = None,
    task_type_breakdown: Optional[Dict[str, Dict[str, Any]]] = None
) -> List[str]:
    """Build report lines shared by logger output and fallback txt output."""
    lines = [
        "=" * 80,
        "AgentKernelArena Task Results Report",
        "=" * 80,
    ]
    
    # Add run metadata if available
    if run_metadata:
        lines.append(f"Run: {run_metadata.get('timestamp', 'unknown')}")
        lines.append(f"Agent: {run_metadata.get('agent', 'unknown')}")
        lines.append(f"Target GPU: {run_metadata.get('target_gpu', 'unknown')}")
        lines.append("=" * 80)
    
    lines.extend([
        "OVERALL STATISTICS:",
        f"  Total Tasks:           {aggregate_result['total_tasks']}",
        f"  Total Score:           {aggregate_result['total_score']:.4f}",
        f"  Average Score:         {aggregate_result['average_score']:.4f}",
        "Compilation:",
        f"  Pass Count:            {aggregate_result['compilation_pass_count']}/{aggregate_result['total_tasks']}",
        f"  Pass Rate:             {aggregate_result['compilation_pass_rate']:.1f}%",
        "Correctness:",
        f"  Pass Count:            {aggregate_result['correctness_pass_count']}/{aggregate_result['total_tasks']}",
        f"  Pass Rate:             {aggregate_result['correctness_pass_rate']:.1f}%",
        "Performance:",
        f"  Speedup > 1.0 Count:   {aggregate_result['speedup_gt_1_count']}/{aggregate_result['total_tasks']}",
        f"  Speedup > 1.0 Rate:    {aggregate_result['speedup_gt_1_rate']:.1f}%",
        f"  Average Speedup:       {aggregate_result['average_speedup']:.2f}x",
        f"  Median Speedup:        {aggregate_result.get('median_speedup', 0.0):.2f}x",
        f"  Std Dev Speedup:       {aggregate_result.get('std_dev_speedup', 0.0):.2f}x",
        f"  P25/P75/P90 Speedup:   {aggregate_result.get('p25_speedup', 0.0):.2f}x / {aggregate_result.get('p75_speedup', 0.0):.2f}x / {aggregate_result.get('p90_speedup', 0.0):.2f}x",
        f"  Valid Speedup Count:   {aggregate_result['valid_speedup_count']}",
    ])
    spreads = [task.get("timing_spread") for task in aggregate_result.get("task_details", [])]
    if any(spreads):
        flagged = sum(1 for spread in spreads if spread and spread["high_variance"])
        lines.append(f"  High-variance timing:  {flagged}/{sum(1 for spread in spreads if spread)} tasks have a case "
                     "whose per-process times vary by more than 5% (see TASK DETAILS)")
    if aggregate_result.get("mixed_measurements"):
        lines = [line for line in lines if not any(label in line for label in
                 ("Total Score:", "Average Score:", "Speedup", "Valid Speedup"))]
        lines.append("Performance and score are grouped by measurement; no combined average:")
        for kind, group in aggregate_result["measurement_groups"].items():
            lines.append(f"  {kind}: {group['count']} tasks; average speedup {group['average_speedup']:.3f}x; average score {group['average_score']:.4f}")
    outcomes = _outcome_counts(aggregate_result.get("task_details", []))
    lines.extend([
        "Final acceptance (separate from numerical results):",
        f"  Accepted:             {outcomes['candidate_accepted_count']}",
        f"  Rejected:             {outcomes['candidate_rejected_count']}",
        f"  Not reported / N/A:   {outcomes['candidate_acceptance_unknown_count']}",
        "Delivery:",
        f"  Complete:             {outcomes['delivery_complete_count']}",
        f"  Incomplete:           {outcomes['delivery_incomplete_count']}",
        f"  Not accepted:         {outcomes['delivery_not_accepted_count']}",
        f"  Not reported / N/A:   {outcomes['delivery_unknown_count']}",
        "Agent execution (separate from candidate acceptance and speedup):",
        f"  Completed:            {outcomes['agent_completed_count']}",
        f"  Failed:               {outcomes['agent_failed_count']}",
        f"  Not run:              {outcomes['agent_not_run_count']}",
        f"  Budget exhausted:     {outcomes['agent_budget_exhausted_count']}",
        f"  Not reported / N/A:   {outcomes['agent_execution_unknown_count']}",
        "Candidate source changes during the agent invocation:",
        f"  Changed:              {outcomes['candidate_changed_count']}",
        f"  Unchanged:            {outcomes['candidate_unchanged_count']}",
        f"  Not established:      {outcomes['candidate_change_unknown_count']}",
        "Agent sandbox (whether each task's agent ran confined):",
        *(f"  {status + ':':<22}{outcomes[f'agent_sandbox_{status}_count']}" for status in SANDBOX_STATUSES
          if outcomes[f"agent_sandbox_{status}_count"]),
        f"  Not reported / N/A:   {outcomes['agent_sandbox_unknown_count']}",
    ])
    if outcomes["agent_stop_unknown_count"] < aggregate_result["total_tasks"]:
        stopped = outcomes["agent_stop_agent_stopped_count"]
        given = ", ".join(f"{category} {outcomes[f'agent_stop_report_{category}_count']}"
                          for category in STOP_CATEGORIES if outcomes[f"agent_stop_report_{category}_count"])
        missing = outcomes["agent_stop_report_missing_count"]
        lines.extend([
            "Why each agent's search ended (the agent's own reason in brackets):",
            f"  {'agent_stopped:':<22}{stopped}"
            + (f"  [{', '.join(part for part in (given, f'no report {missing}' if missing else '') if part)}]"
               if stopped else ""),
            *(f"  {reason + ':':<22}{outcomes[f'agent_stop_{reason}_count']}" for reason in STOP_REASONS[1:]
              if outcomes[f"agent_stop_{reason}_count"]),
            f"  Not reported / N/A:   {outcomes['agent_stop_unknown_count']}",
        ])

    # Add task type breakdowns if available
    if task_type_breakdown:
        lines.append("")
        lines.append("TASK TYPE BREAKDOWN:")
        lines.append("")
        
        # Sort task types for consistent output
        sorted_types = sorted(task_type_breakdown.keys())
        for task_type in sorted_types:
            stats = task_type_breakdown[task_type]
            lines.append(f"  {task_type} ({stats['count']} tasks):")
            lines.append(f"    Average Speedup:     {stats['average_speedup']:.2f}x")
            lines.append(f"    Median Speedup:      {stats.get('median_speedup', 0.0):.2f}x")
            lines.append(f"    Std Dev Speedup:     {stats.get('std_dev_speedup', 0.0):.2f}x")
            lines.append(f"    P25/P75/P90 Speedup: {stats.get('p25_speedup', 0.0):.2f}x / {stats.get('p75_speedup', 0.0):.2f}x / {stats.get('p90_speedup', 0.0):.2f}x")
            lines.append(f"    Compilation Pass:     {stats['compilation_pass_count']}/{stats['count']}")
            lines.append(f"    Compilation Pass Rate: {stats['compilation_pass_rate']:.1f}%")
            lines.append(f"    Correctness Pass:     {stats['correctness_pass_count']}/{stats['count']}")
            lines.append(f"    Correctness Pass Rate: {stats['correctness_pass_rate']:.1f}%")
            lines.append(f"    Speedup > 1.0:        {stats['speedup_gt_1_count']}/{stats['count']} ({stats['speedup_gt_1_rate']:.1f}%)")
            lines.append(f"    Average Score:        {stats['average_score']:.4f}")
            if "candidate_accepted_count" in stats:
                lines.append(
                    f"    Accepted / Rejected / N/A: {stats['candidate_accepted_count']} / "
                    f"{stats['candidate_rejected_count']} / {stats['candidate_acceptance_unknown_count']}"
                )
                lines.append(
                    f"    Delivery complete / incomplete / not accepted / N/A: "
                    f"{stats['delivery_complete_count']} / {stats['delivery_incomplete_count']} / "
                    f"{stats['delivery_not_accepted_count']} / {stats['delivery_unknown_count']}"
                )
            lines.append("")
    
    # Add total performance summary
    lines.extend([
        "TOTAL PERFORMANCE SUMMARY:",
        f"  Overall Average Speedup:  {aggregate_result['average_speedup']:.2f}x",
        f"  Tasks with Speedup > 1.0: {aggregate_result['speedup_gt_1_count']}/{aggregate_result['total_tasks']} ({aggregate_result['speedup_gt_1_rate']:.1f}%)",
    ])
    
    # Find best and worst speedups
    speedups = []
    for task in aggregate_result.get('task_details', []):
        if task.get('pass_compilation') and task.get('pass_correctness'):
            speedup = task.get('speedup_ratio', 0.0)
            if speedup > 0:
                speedups.append((speedup, _task_label(task)))
    
    if speedups:
        best_speedup, best_task = max(speedups, key=lambda x: x[0])
        worst_speedup, worst_task = min(speedups, key=lambda x: x[0])
        lines.append(f"  Best Speedup:            {best_speedup:.2f}x (task: {best_task})")
        lines.append(f"  Worst Speedup:           {worst_speedup:.2f}x (task: {worst_task})")
    
    lines.extend([
        "",
        "TASK DETAILS:",
        "-" * 80,
    ])

    for task in aggregate_result["task_details"]:
        status = _task_status(task)
        outcome = _outcome_fields(task)
        lines.append(
            f"{status:<12} {_task_label(task):<48} Score: {task['score']:>6.4f}  Speedup: {task['speedup_ratio']:.2f}x"
            f"  Accepted: {_acceptance_label(outcome['candidate_accepted'])}"
            f"  Delivery: {outcome['delivery_status'] or 'N/A'}"
        )
        lines.append(
            f"         Agent: {outcome['agent_execution_status'] or 'N/A'}"
            f"  Source changed: {_acceptance_label(outcome['candidate_changed'])}"
            f"  Optimization: {outcome['optimization_outcome'] or 'N/A'}"
            f"  Sandbox: {outcome['agent_sandbox_status'] or 'N/A'}"
        )
        budget_line = _budget_label(_budget_fields(task))
        if budget_line:
            lines.append(f"         {budget_line}")
        spread = task.get("timing_spread")
        if spread:
            lines.append(f"         Timing spread (final evaluation): {_timing_spread_label(spread)}")
            for case, (low, high) in list(spread["speedup_ci95"].items())[:8]:
                flag = "  HIGH VARIANCE" if case in spread["high_variance"] else ""
                lines.append(f"           {case}: speedup 95% CI {low:.3f}x - {high:.3f}x{flag}")
            if len(spread["speedup_ci95"]) > 8:
                lines.append(f"           ... {len(spread['speedup_ci95']) - 8} more cases in task_result.yaml")
        if task["error"]:
            lines.append(f"         Error: {task['error']}")

    lines.append("=" * 80)
    return lines


def _get_run_directory(workspace_paths: List[str]) -> Path:
    """
    Extract run directory from workspace paths.
    
    Workspace paths are task directories like:
    workspace_MI300_cursor/run_20250115_143022/task_activation_silu_triton_20250115_143022/
    
    Returns the run directory: workspace_MI300_cursor/run_20250115_143022/
    """
    if not workspace_paths:
        raise ValueError("Cannot determine run directory: empty workspace_paths")
    
    # First workspace path is a task directory, its parent is the run directory
    first_workspace = Path(workspace_paths[0]).resolve()
    run_directory = first_workspace.parent
    
    # Validate that this looks like a run directory (contains task directories)
    if not run_directory.exists():
        raise ValueError(f"Run directory does not exist: {run_directory}")
    
    return run_directory


def _extract_run_metadata(run_directory: Path) -> Dict[str, str]:
    """
    Extract metadata from run directory structure.
    
    Returns dict with: timestamp, agent, target_gpu
    """
    # Extract timestamp from run directory name: run_20250115_143022 -> 20250115_143022
    run_dir_name = run_directory.name
    if run_dir_name.startswith("run_"):
        timestamp = run_dir_name[4:]  # Remove "run_" prefix
    else:
        timestamp = "unknown"
    
    # Extract agent and GPU from workspace directory name: workspace_MI300_cursor -> MI300, cursor
    workspace_dir = run_directory.parent
    workspace_name = workspace_dir.name
    parts = workspace_name.split("_")
    
    # Pattern: workspace_{GPU}_{agent}
    if len(parts) >= 3 and parts[0] == "workspace":
        target_gpu = parts[1]
        agent = "_".join(parts[2:])  # In case agent name has underscores
    else:
        target_gpu = "unknown"
        agent = "unknown"
    
    return {
        "timestamp": timestamp,
        "agent": agent,
        "target_gpu": target_gpu
    }


def _compute_speedup_stats(speedup_values: List[float]) -> Dict[str, float]:
    """
    Compute speedup statistics: average, median, std dev, and percentiles (P25, P75, P90).

    Args:
        speedup_values: List of valid speedup ratios (> 0).

    Returns:
        Dict with keys: average_speedup, median_speedup, std_dev_speedup,
        p25_speedup, p75_speedup, p90_speedup.
    """
    if not speedup_values:
        return {
            'average_speedup': 0.0,
            'median_speedup': 0.0,
            'std_dev_speedup': 0.0,
            'p25_speedup': 0.0,
            'p75_speedup': 0.0,
            'p90_speedup': 0.0,
        }

    average = sum(speedup_values) / len(speedup_values)

    try:
        median = statistics.median(speedup_values)
    except statistics.StatisticsError:
        median = 0.0

    try:
        std_dev = statistics.stdev(speedup_values) if len(speedup_values) > 1 else 0.0
    except statistics.StatisticsError:
        std_dev = 0.0

    if len(speedup_values) == 1:
        p25 = p75 = p90 = speedup_values[0]
    else:
        try:
            # statistics.quantiles with n=100 gives 99 cut points; index 24 = P25, etc.
            quantile_cuts = statistics.quantiles(speedup_values, n=100)
            p25 = quantile_cuts[24]
            p75 = quantile_cuts[74]
            p90 = quantile_cuts[89]
        except (statistics.StatisticsError, IndexError, ValueError):
            p25 = p75 = p90 = 0.0

    return {
        'average_speedup': average,
        'median_speedup': median,
        'std_dev_speedup': std_dev,
        'p25_speedup': p25,
        'p75_speedup': p75,
        'p90_speedup': p90,
    }


def _extract_task_type(task_name: str) -> str:
    """The operator category (or "e2e") of a task name; see src.tasks.task_category."""
    from src.tasks import task_category
    return task_category(task_name)


def _task_group_key(task: Dict[str, Any], by: str) -> str:
    if by == 'target_language':
        return task.get('target_language') or 'unknown'
    return task.get('operator_category') or _extract_task_type(task.get('task_name', '')) or 'unknown'


def _aggregate_by_task_type(
    task_details: List[Dict[str, Any]], by: str = 'task_type'
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate statistics by task type (operator category) or, with
    by='target_language', by the language the candidates were written in.
    
    Returns a dictionary mapping group -> statistics dict.
    """
    type_stats = defaultdict(lambda: {
        'count': 0,
        'total_score': 0.0,
        'compilation_pass_count': 0,
        'correctness_pass_count': 0,
        'speedup_gt_1_count': 0,
        'speedup_values': [],
        'outcomes': [],
        'task_names': []
    })
    
    for task in task_details:
        task_type = _task_group_key(task, by)
        
        stats = type_stats[task_type]
        stats['count'] += 1
        stats['total_score'] += task.get('score', 0.0)
        stats['task_names'].append(task.get('task_name', ''))
        stats['outcomes'].append(task)
        
        if task.get('pass_compilation', False):
            stats['compilation_pass_count'] += 1
        
        if task.get('pass_correctness', False):
            stats['correctness_pass_count'] += 1
        
        # Check speedup (only if both compilation and correctness passed)
        if task.get('pass_compilation', False) and task.get('pass_correctness', False):
            speedup = task.get('speedup_ratio', 0.0)
            if speedup > 1.0:
                stats['speedup_gt_1_count'] += 1
            if speedup > 0:  # Only include valid speedups
                stats['speedup_values'].append(speedup)
    
    # Calculate derived statistics for each task type
    result = {}
    for task_type, stats in type_stats.items():
        count = stats['count']
        speedup_values = stats['speedup_values']
        speed_stats = _compute_speedup_stats(speedup_values)

        result[task_type] = {
            'count': count,
            'total_score': stats['total_score'],
            'average_score': stats['total_score'] / count if count > 0 else 0.0,
            'compilation_pass_count': stats['compilation_pass_count'],
            'compilation_pass_rate': (stats['compilation_pass_count'] / count * 100) if count > 0 else 0.0,
            'correctness_pass_count': stats['correctness_pass_count'],
            'correctness_pass_rate': (stats['correctness_pass_count'] / count * 100) if count > 0 else 0.0,
            'speedup_gt_1_count': stats['speedup_gt_1_count'],
            'speedup_gt_1_rate': (stats['speedup_gt_1_count'] / count * 100) if count > 0 else 0.0,
            **speed_stats,
            'valid_speedup_count': len(speedup_values)
        }
        result[task_type].update(_outcome_counts(stats['outcomes']))
    
    return result


def _ensure_logger(logger: Optional[logging.Logger]) -> logging.Logger:
    """Return a usable logger when caller passes None."""
    if logger is not None:
        return logger

    fallback_logger = logging.getLogger("postprocessing_fallback")
    if not fallback_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        fallback_logger.addHandler(handler)
    fallback_logger.setLevel(logging.INFO)
    fallback_logger.propagate = False
    return fallback_logger


def _normalize_workspace_paths(workspace_paths: Union[str, List[str]]) -> List[str]:
    """
    Accept list of task workspace paths or a workspace root directory.
    """
    if isinstance(workspace_paths, str):
        root = Path(workspace_paths).resolve()
        if root.is_dir():
            subdirs = sorted([str(p) for p in root.iterdir() if p.is_dir()])
            return subdirs
        return [workspace_paths]
    return workspace_paths



def general_log_report(
    aggregate_result: Dict[str, Any], 
    logger: logging.Logger, 
    run_metadata: Optional[Dict[str, str]] = None,
    task_type_breakdown: Optional[Dict[str, Dict[str, Any]]] = None
) -> None:
    """
    Log a formatted report using the provided logger.

    Args:
        aggregate_result: Report dictionary from post_processing()
        logger: Logger instance to use for output
        run_metadata: Optional dict with timestamp, agent, target_gpu
        task_type_breakdown: Optional dict with task type statistics
    """
    for line in _build_general_report_lines(aggregate_result, run_metadata, task_type_breakdown):
        logger.info(line)


def _task_package(workspace: Path) -> tuple:
    """(task id, package digest) of the task package a workspace was made from; None where no framework record names one.

    The record is the framework's own, kept beside the run's workspaces and not inside one
    (``src/task_materialization.py``). The package is the task as the agent and the evaluator had
    it, so two results of one task compare only when their packages are the same. The record
    names the task even where the workspace's report cannot be read.
    """
    from src.task_materialization import MaterializationError, load_materialization_record

    try:
        record = load_materialization_record(workspace)
    except (MaterializationError, OSError, ValueError):
        return None, None
    task, digest = record.get("task_id"), record.get("task_package_sha256")
    return (task if isinstance(task, str) and task else None), (digest if isinstance(digest, str) and digest else None)


def _harness_policy(workspace: Path) -> Optional[str]:
    """Digest of the candidate source policy a task's session began under; None where no session record names one.

    A session's ``harness.json`` (``<run>/.task-sessions/<workspace>/``, the framework's own)
    describes the rules a candidate's sources are checked by (``src/harness_guard.py``). A
    candidate that one policy refuses another can accept, so two results of one task under two
    policies are not like for like. The policy is the one in force when the session was created;
    post-processing a run again reads the same record and never names today's policy instead.
    """
    try:
        saved = json.loads((workspace.parent / ".task-sessions" / workspace.name / "harness.json").read_text())
        policy = saved["effective_guard"]["candidate_source_policy"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    if not isinstance(policy, dict):
        return None
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()


def _by_task_and_language(task_details: list, field: str, listed=lambda task: True) -> Dict[str, Dict[str, Any]]:
    """{task name: {target language: value of ``field``}} over the results that ``listed`` accepts.

    A run can hold one result of a task per target language, so each is listed under its language,
    "" for a result that names none. Two results of one task and language list None, also where
    they agree: a run's sums count both, and the table names one.
    A result whose report could not be read is listed under the task its workspace was made from.
    Its target language is then not known (no framework record names it), so it lists None: it is
    not known to be the same task as any result of another run. A report can hold anything where
    its task name or target language belongs; a result that names neither its task nor its
    language as text is listed under its workspace's name, with None.
    """
    table: Dict[str, Dict[str, Any]] = {}
    for task in task_details:
        if not listed(task):
            continue
        names = [name for name in (task.get('package_task_id'), task.get('task_name')) if isinstance(name, str) and name]
        language, value = task.get('target_language') or '', task.get(field)
        if not task.get('report_read', True):
            language, value = '', None
        if not names or not isinstance(language, str):
            names, language, value = [Path(str(task.get('workspace_path') or '')).name], '', None
        entry = table.setdefault(names[0], {})
        entry[language] = None if language in entry else value
    return table


def _unfinished_task(workspace: Path) -> Optional[str]:
    """Why what is at a workspace's task_result.yaml is not the framework's result; None when it may be.

    A run that keeps session records (``<run>/.task-sessions/``) writes a task's
    ``completion.json`` into ``<run>/.task-sessions/<workspace>/`` once the task's final report
    is in place (``src/task_run.py``). Until then the framework has not finished the task, and a
    file at the report's path is an earlier step's or the agent's, whose workspace it is. A run
    from before session records existed has no such evidence either way: its reports are used
    as they always were.
    """
    sessions = workspace.parent / ".task-sessions"
    if not sessions.is_dir():
        return None
    try:
        completion = json.loads((sessions / workspace.name / "completion.json").read_text())
    except (OSError, ValueError, RecursionError):
        completion = None
    if not isinstance(completion, dict):
        return (f"the framework did not finish this task (no completion record in "
                f".task-sessions/{workspace.name}), so nothing at its task_result.yaml is its result")
    return None


def _finished_report(workspace: Path) -> Optional[Dict[str, Any]]:
    """The framework's finished report in a task workspace; None where there is none to use."""
    if _unfinished_task(workspace) is not None:
        return None
    return read_report(workspace / "task_result.yaml")[0]


def _collect_all_tasks_from_run(run_directory: Path, logger: Optional[logging.Logger] = None) -> List[str]:
    """
    Collect all task directories from a run directory that have a task_result.yaml of a finished task.

    A directory with a file at that path whose task the framework did not finish is left out,
    with a warning that names it (``_unfinished_task``).
    
    Args:
        run_directory: Run-level directory (e.g., workspace_MI300_cursor/run_20250115_143022/)
        logger: Where the tasks that are left out are named
    
    Returns:
        List of task directory paths (as strings) that have task_result.yaml
    """
    task_paths = []
    if not run_directory.exists():
        return task_paths
    
    for item in run_directory.iterdir():
        if item.is_dir():
            result_file = item / "task_result.yaml"
            if result_file.exists():
                unfinished = _unfinished_task(item)
                if unfinished is not None:
                    _ensure_logger(logger).warning(f"Task {item.name} is left out of the report: {unfinished}")
                    continue
                task_paths.append(str(item))
    
    return sorted(task_paths)


def general_post_processing(
    workspace_paths: Union[str, List[str]], logger: Optional[logging.Logger]
) -> None:
    """
    Process all task results and generate a comprehensive report.

    Args:
        workspace_paths: List of workspace directory paths
        logger: Logger instance to use for output
    Returns:
        dict: Report containing statistics and task details
            - total_tasks: Total number of tasks
            - total_score: Sum of all scores
            - compilation_pass_count: Number of tasks that passed compilation
            - compilation_pass_rate: Percentage of tasks that passed compilation
            - correctness_pass_count: Number of tasks that passed correctness tests
            - correctness_pass_rate: Percentage of tasks that passed correctness tests
            - speedup_gt_1_count: Number of tasks with speedup > 1.0
            - speedup_gt_1_rate: Percentage of tasks with speedup > 1.0
            - average_speedup: Average speedup ratio (only valid speedups)
            - task_details: List of detailed information for each task
    """
    logger = _ensure_logger(logger)
    normalized_workspace_paths = _normalize_workspace_paths(workspace_paths)
    
    # If we have workspace paths, try to detect the run directory and collect ALL tasks
    # This ensures that when resuming, we include previously completed tasks in the report
    if normalized_workspace_paths:
        try:
            run_directory = _get_run_directory(normalized_workspace_paths)
            # Collect all tasks from the run directory (including previously completed ones)
            all_task_paths = _collect_all_tasks_from_run(run_directory, logger)
            if all_task_paths:
                logger.info(f"Collected {len(all_task_paths)} total tasks from run directory (including previously completed)")
                normalized_workspace_paths = all_task_paths
        except Exception as e:
            logger.warning(f"Could not collect all tasks from run directory: {e}. Using provided workspace paths only.")
    total_tasks = len(normalized_workspace_paths)
    total_score = 0.0
    compilation_pass_count = 0
    correctness_pass_count = 0
    speedup_gt_1_count = 0
    speedup_values = []

    task_details = []

    for workspace_path in normalized_workspace_paths:
        workspace = Path(workspace_path)
        task_name = workspace.name  # Get task folder name

        task_info = {
            'task_name': task_name,
            'target_language': None,
            'operator': None,
            'operator_category': None,
            'workspace_path': str(workspace_path),
            'score': 0.0,
            'pass_compilation': False,
            'pass_correctness': False,
            'speedup_ratio': 0.0,
            'candidate_accepted': None,
            'delivery_status': None,
            'error': None
        }

        task_info['package_task_id'], task_info['task_package_sha256'] = _task_package(workspace)
        task_info['harness_policy'] = _harness_policy(workspace)
        # Until the framework's report is read, nothing names the result's target language.
        task_info['report_read'] = False
        unfinished = _unfinished_task(workspace)
        if unfinished is not None:
            # Neither scored nor read: scoring would also rewrite a file that is not the framework's.
            logger.warning(f"Task {task_name} is not scored: {unfinished}")
            task_info['error'] = f"No framework result: {unfinished}"
            task_details.append(task_info)
            continue

        try:
            # Try to calculate score (this will read task_result.yaml and update it with score)
            calculated_score = task_result_scoring(str(workspace_path))
            task_info['score'] = calculated_score

            # Read the task_result.yaml to get detailed information, as the scorer read it
            result_data, unusable = read_report(workspace / "task_result.yaml")
            if result_data is None:
                raise FileNotFoundError(unusable or "the scored report is missing")

            # Extract information
            task_info['report_read'] = True
            task_info['task_name'] = result_data.get('task_name', task_name)
            for key in ('target_language', 'operator', 'operator_category'):
                task_info[key] = result_data.get(key)
            task_info['measurement_kind'] = result_data.get('measurement_kind', 'kernel')
            # A report from before score_method existed was scored by speedup.
            task_info['score_method'] = result_data.get('score_method', 'speedup')
            # The build of the roofline the score is progress toward; None for a speedup score and
            # for a report whose roofline the scorer refused.
            task_info['roofline_version'] = scored_roofline_version(result_data)
            task_info['timing_spread'] = _timing_spread(result_data.get('interleaved_statistics'))
            task_info['pass_compilation'] = result_data.get('pass_compilation', False)
            task_info['pass_correctness'] = result_data.get('pass_correctness', False)
            task_info.update(_outcome_fields(result_data))
            task_info.update(_budget_fields(result_data))
            if result_data.get('framework_error'):
                # Why the framework could not evaluate or score the task, a report that is scored
                # against a roofline it no longer holds included: its score of 0 is not a result.
                task_info['error'] = "Framework error: " + " ".join(str(result_data['framework_error']).split())

            base_execution_time = result_data.get('base_execution_time', 0.0)
            best_optimized_execution_time = result_data.get('best_optimized_execution_time', 0.0)
            task_info['speedup_ratio'] = resolve_speedup_ratio(
                speedup_ratio=result_data.get('speedup_ratio'),
                base_execution_time=base_execution_time,
                best_optimized_execution_time=best_optimized_execution_time,
                benchmark_method_consistent=result_data.get(
                    'benchmark_method_consistent'
                ),
            )

            # Update counters
            total_score += calculated_score

            if task_info['pass_compilation']:
                compilation_pass_count += 1

            if task_info['pass_correctness']:
                correctness_pass_count += 1

            # Check speedup (only if both compilation and correctness passed)
            if task_info['pass_compilation'] and task_info['pass_correctness']:
                speedup = task_info['speedup_ratio']
                if speedup > 1.0:
                    speedup_gt_1_count += 1
                if speedup > 0:  # Only include valid speedups
                    speedup_values.append(speedup)

        except FileNotFoundError as e:
            task_info['error'] = f"task_result.yaml not found: {e}"
            task_info['score'] = 0.0

        except (KeyError, ValueError, TypeError) as e:
            task_info['error'] = f"Invalid or missing data in task_result.yaml: {e}"
            task_info['score'] = 0.0

        except Exception as e:
            task_info['error'] = f"Unexpected error: {e}"
            task_info['score'] = 0.0

        task_details.append(task_info)

    measurement_groups = {}
    for kind in sorted({task.get('measurement_kind', 'kernel') for task in task_details}):
        rows = [t for t in task_details if t.get('measurement_kind', 'kernel') == kind]
        values = [t['speedup_ratio'] for t in rows if t['pass_compilation'] and t['pass_correctness'] and t['speedup_ratio'] > 0]
        methods = Counter(t['score_method'] for t in rows if t.get('score_method'))
        measurement_groups[kind] = dict(count=len(rows), total_score=sum(t['score'] for t in rows),
                                       average_score=sum(t['score'] for t in rows)/len(rows),
                                       score_methods=dict(sorted(methods.items())),
                                       agent_budgets=_budget_census(rows),
                                       **_compute_speedup_stats(values))
        if len(methods) > 1:
            # For example a run resumed across a change of the scoring rule.
            logger.warning("The %s tasks of this run were scored by different methods (%s); their total and "
                           "average score mix scales that are not comparable", kind,
                           ", ".join(f"{name}: {count}" for name, count in sorted(methods.items())))
    mixed_measurements = len(measurement_groups) > 1
    if mixed_measurements:
        # Cross-unit averages are deliberately absent; group summaries are authoritative.
        speedup_values = []
        total_score = 0.0
        speedup_gt_1_count = 0

    # Calculate rates
    compilation_pass_rate = (compilation_pass_count / total_tasks * 100) if total_tasks > 0 else 0.0
    correctness_pass_rate = (correctness_pass_count / total_tasks * 100) if total_tasks > 0 else 0.0
    speedup_gt_1_rate = (speedup_gt_1_count / total_tasks * 100) if total_tasks > 0 else 0.0

    # Calculate speedup statistics using shared helper
    speed_stats = _compute_speedup_stats(speedup_values)

    # Generate aggregate_result
    aggregate_result = {
        'total_tasks': total_tasks,
        'total_score': total_score,
        'average_score': total_score / total_tasks if total_tasks > 0 else 0.0,

        'compilation_pass_count': compilation_pass_count,
        'compilation_pass_rate': compilation_pass_rate,

        'correctness_pass_count': correctness_pass_count,
        'correctness_pass_rate': correctness_pass_rate,

        'speedup_gt_1_count': speedup_gt_1_count,
        'speedup_gt_1_rate': speedup_gt_1_rate,

        **speed_stats,
        'valid_speedup_count': len(speedup_values),

        'measurement_groups': measurement_groups,
        'mixed_measurements': mixed_measurements,
        'task_details': task_details
    }

    # Aggregate statistics by task type
    aggregate_result.update(_outcome_counts(task_details))
    task_type_breakdown = _aggregate_by_task_type(task_details)
    language_breakdown = _aggregate_by_task_type(task_details, by='target_language')

    # Determine run directory and create reports subdirectory
    try:
        run_directory = _get_run_directory(normalized_workspace_paths)
        run_metadata = _extract_run_metadata(run_directory)
        
        # Create reports subdirectory
        reports_directory = run_directory / "reports"
        reports_directory.mkdir(parents=True, exist_ok=True)
        
        # Write overall_report.txt to reports directory
        report_lines = _build_general_report_lines(aggregate_result, run_metadata, task_type_breakdown)
        report_path = reports_directory / "overall_report.txt"
        with open(report_path, "w") as f:
            f.write("\n".join(report_lines) + "\n")
        logger.info(f"Report written to: {report_path}")
        
        # Write task_type_breakdown.json
        json_data = {
            'run_timestamp': run_metadata.get('timestamp', 'unknown'),
            'agent': run_metadata.get('agent', 'unknown'),
            'target_gpu': run_metadata.get('target_gpu', 'unknown'),
            'overall': {
                'total_tasks': aggregate_result['total_tasks'],
                'total_score': aggregate_result['total_score'],
                'average_score': aggregate_result['average_score'],
                'compilation_pass_count': aggregate_result['compilation_pass_count'],
                'compilation_pass_rate': aggregate_result['compilation_pass_rate'],
                'correctness_pass_count': aggregate_result['correctness_pass_count'],
                'correctness_pass_rate': aggregate_result['correctness_pass_rate'],
                'speedup_gt_1_count': aggregate_result['speedup_gt_1_count'],
                'speedup_gt_1_rate': aggregate_result['speedup_gt_1_rate'],
                'average_speedup': aggregate_result['average_speedup'],
                'median_speedup': aggregate_result.get('median_speedup', 0.0),
                'std_dev_speedup': aggregate_result.get('std_dev_speedup', 0.0),
                'p25_speedup': aggregate_result.get('p25_speedup', 0.0),
                'p75_speedup': aggregate_result.get('p75_speedup', 0.0),
                'p90_speedup': aggregate_result.get('p90_speedup', 0.0),
                'valid_speedup_count': aggregate_result['valid_speedup_count'],
                **_outcome_counts(task_details),
            },
            'measurement_groups': measurement_groups,
            'mixed_measurements': mixed_measurements,
            'task_types': task_type_breakdown,
            'target_languages': language_breakdown,
            'timing_spread': {task.get('task_name', ''): task['timing_spread'] for task in task_details
                              if task.get('timing_spread')},
            # A roofline's numbers change with its version, and the score of one timing with them:
            # every result scored by progress is listed, with None where it has no usable roofline.
            'roofline_versions': _by_task_and_language(
                task_details, 'roofline_version', lambda task: task.get('score_method') == 'roofline_progress'),
            # The package each result ran from, None where no record names it. Results of one task
            # from two packages are not like for like: the instructions or the checks changed.
            'task_packages': _by_task_and_language(task_details, 'task_package_sha256'),
            # The source policy each result's candidate was checked by, None where no session
            # record names it: a candidate one policy refuses another can accept.
            'harness_policies': _by_task_and_language(task_details, 'harness_policy'),
        }
        if mixed_measurements:
            for key in list(json_data['overall']):
                if 'speedup' in key or key in ('total_score', 'average_score'):
                    del json_data['overall'][key]
        json_path = reports_directory / "task_type_breakdown.json"
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)
        logger.info(f"Task type breakdown JSON written to: {json_path}")
        
    except Exception as e:
        logger.warning(f"Could not determine run directory or create reports: {e}")
        run_metadata = None
        reports_directory = None
        task_type_breakdown = None
    
    # Log report
    general_log_report(aggregate_result, logger, run_metadata, task_type_breakdown)
    
    # Export CSV to reports directory
    export_task_results_csv(task_details, normalized_workspace_paths, logger, reports_directory)
    if reports_directory:
        try:
            export_budget_records(task_details, reports_directory, logger)
        except Exception as e:  # noqa: BLE001 - a secondary report must not fail the run's report
            logger.warning(f"Could not export the agents' budget records: {e}")


def export_budget_records(task_details: List[Dict[str, Any]], reports_directory: Path,
                          logger: logging.Logger) -> None:
    """Write what each task's agent used of its limits, and the points of its score-against-budget curve.

    ``agent_budget.json`` holds one entry per task with a budget record: the record of
    ``agent_execution.budget`` and the task's final score. ``agent_evaluation_points.csv`` holds one
    row per passing performance run the agent made itself (``kind: agent``, from the framework's
    copy of the evaluation journal) and one row for the framework's final evaluation
    (``kind: final``), each with the agent time and the tokens used at that moment. The agent's own
    rows are its measurements against the task-validation baseline, not scores. A token column is
    empty where no use had been reported: the use is unknown there, not zero. Nothing is written
    for a run without budget records.
    """
    entries, points = [], []
    for task in task_details:
        workspace = Path(task.get("workspace_path", ""))
        result = _finished_report(workspace)
        if result is None:
            continue
        execution = result.get("agent_execution")
        budget = execution.get("budget") if isinstance(execution, dict) else None
        if not isinstance(budget, dict):
            continue
        name, score = task.get("task_name", workspace.name), task.get("score")
        entries.append({"task_name": name, "score": score, "speedup_ratio": task.get("speedup_ratio"),
                        "candidate_accepted": task.get("candidate_accepted"), **budget})
        used = _budget_fields(result)
        record = workspace.parent / ".task-sessions" / workspace.name / "agent_evaluations.jsonl"
        try:
            lines = record.read_text().splitlines()
        except OSError:
            lines = []
        # Where the task's use is unknown, so is the use at each of its points: a session that
        # ended without its report left its tokens out of every count taken after it began.
        unknown = used["agent_tokens_unreported"]
        for line in lines:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if (isinstance(row, dict) and row.get("role") == "candidate" and row.get("action") == "performance"
                    and row.get("status") == "PASS"):
                # An agent that has run an evaluation has generated tokens: a count of 0 is the
                # meter before any use was reported to it, and the point has no place on that axis.
                points.append({"task_name": name, "kind": "agent", "n": row.get("n"),
                               "agent_seconds": row.get("agent_seconds"),
                               "output_tokens": None if unknown else row.get("output_tokens") or None,
                               "context_tokens": None if unknown else row.get("context_tokens") or None,
                               "speedup": row.get("speedup"),
                               "progress": row.get("progress"), "score": row.get("score")})
        tokens = budget.get("tokens") if isinstance(budget.get("tokens"), dict) else {}
        points.append({"task_name": name, "kind": "final", "n": "",
                       "agent_seconds": used["agent_time_used_s"], "output_tokens": used["agent_output_tokens"],
                       "context_tokens": (None if used["agent_tokens_unreported"]
                                          else (tokens.get("used") or {}).get("context_tokens")),
                       "speedup": task.get("speedup_ratio"), "progress": (result.get("roofline_score") or {}).get("progress"),
                       "score": score})
    if not entries:
        return
    (reports_directory / BUDGET_REPORT_NAME).write_text(json.dumps(entries, indent=2, default=str) + "\n")
    with open(reports_directory / EVALUATION_POINTS_NAME, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task_name", "kind", "n", "agent_seconds", "output_tokens",
                                               "context_tokens", "speedup", "progress", "score"])
        writer.writeheader()
        writer.writerows(points)
    logger.info(f"Agent budget records written to: {reports_directory / BUDGET_REPORT_NAME}")


def export_task_results_csv(
    task_details: List[Dict[str, Any]],
    workspace_paths: List[str],
    logger: logging.Logger,
    reports_directory: Optional[Path] = None
) -> None:
    """
    Export per-task summary as CSV under the reports directory.

    CSV columns:
      - Task Name
      - Task Type (operator category, or e2e)
      - Target Language
      - Operator
      - Score
      - Speedup
      - Status (final outcome when available; otherwise numerical status)
      - Candidate Accepted (YES/NO/N/A)
      - Delivery Status
      - Agent Execution (COMPLETED/FAILED/NOT_RUN/BUDGET_EXHAUSTED/N/A)
      - Stop Reason, Stop Report (why the search ended, and the agent's own reason)
      - Agent Time (s), Output Tokens (what the agent used of its limits; N/A where no token
        use was reported, or not that of every session, which is an unknown use, not zero)
      - Candidate Changed (YES/NO/N/A; file content, not an optimization verdict)
      - Timing Spread (high-variance cases of the final evaluation's interleaved processes)
      - Optimization_summary
    """
    if not workspace_paths:
        logger.warning("CSV export skipped: empty workspace_paths")
        return

    # Use reports directory if provided, otherwise fall back to run directory
    if reports_directory:
        csv_path = reports_directory / "overall_summary.csv"
    else:
        # Fallback: use run directory (parent of first workspace)
        run_directory = Path(workspace_paths[0]).resolve().parent
        csv_path = run_directory / "task_results_summary.csv"

    rows: List[Dict[str, Any]] = []
    for task in task_details:
        workspace = Path(task.get("workspace_path", ""))

        task_name = task.get("task_name", workspace.name)
        task_type = _extract_task_type(task_name)
        target_language = task.get("target_language") or ""
        operator = task.get("operator") or ""
        score = task.get("score", 0.0) if isinstance(task.get("score", 0.0), (int, float)) else 0.0
        speedup = task.get("speedup_ratio", 0.0) if isinstance(task.get("speedup_ratio", 0.0), (int, float)) else 0.0
        optimization_summary = ""
        outcome = _outcome_fields(task)
        budget = _budget_fields(task)
        status = _task_status(task)

        # If task_result.yaml is missing, invalid or not the framework's finished report, force
        # score/speedup to 0.
        result_data = _finished_report(workspace)
        if result_data is not None:
            try:
                outcome = _outcome_fields(result_data)
                budget = _budget_fields(result_data)
                status = _task_status(result_data)
                optimization_summary = result_data.get("optimization_summary", "") or ""
                task_name = result_data.get("task_name", task_name)
                task_type = result_data.get("operator_category") or _extract_task_type(task_name)
                target_language = result_data.get("target_language") or ""
                operator = result_data.get("operator") or ""
            except Exception:
                score = 0.0
                speedup = 0.0
                optimization_summary = ""
                outcome = _outcome_fields({})
                status = "FAIL"
        else:
            score = 0.0
            speedup = 0.0
            outcome = _outcome_fields({})
            status = "FAIL"

        rows.append({
            "Task Name": task_name,
            "Task Type": task_type,
            "Target Language": target_language,
            "Operator": operator,
            "Measurement": task.get("measurement_kind", "kernel"),
            "Score": f"{float(score):.4f}",
            "Speedup": f"{float(speedup):.4f}",
            "Status": status,
            "Candidate Accepted": _acceptance_label(outcome["candidate_accepted"]),
            "Delivery Status": outcome["delivery_status"] or "N/A",
            "Agent Execution": outcome["agent_execution_status"] or "N/A",
            "Stop Reason": budget["agent_stop_reason"] or "N/A",
            "Stop Report": budget["agent_stop_category"] or "N/A",
            "Agent Time (s)": "N/A" if budget["agent_time_used_s"] is None else f"{budget['agent_time_used_s']:.1f}",
            "Output Tokens": "N/A" if budget["agent_output_tokens"] is None else str(int(budget["agent_output_tokens"])),
            "Agent Sandbox": outcome["agent_sandbox_status"] or "N/A",
            "Candidate Changed": _acceptance_label(outcome["candidate_changed"]),
            "Optimization Outcome": outcome['optimization_outcome'] or 'N/A',
            "Timing Spread": _timing_spread_label(task.get("timing_spread")),
            "Optimization_summary": optimization_summary.strip(),
        })

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Task Name", "Task Type", "Target Language", "Operator", "Measurement", "Score", "Speedup", "Status",
                        "Candidate Accepted", "Delivery Status", "Agent Execution", "Stop Reason", "Stop Report",
                        "Agent Time (s)", "Output Tokens", "Agent Sandbox",
                        "Candidate Changed", "Optimization Outcome", "Timing Spread", "Optimization_summary"]
        )
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"CSV report generated: {csv_path}")


if __name__ == "__main__":
    
    # manually generate report
    workspace_path = "workspace_MI300_claude_code"
    general_post_processing(workspace_path, logger = None)
