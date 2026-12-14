# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import yaml
import logging
import csv
import json
import sys
import statistics
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from collections import Counter, defaultdict
try:
    from src.score import resolve_speedup_ratio, task_result_scoring
except ModuleNotFoundError:
    # Allow direct execution: `python src/postprocessing.py`
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.score import resolve_speedup_ratio, task_result_scoring


# agent_sandbox.status values; see src/agent_sandbox.py.
SANDBOX_STATUSES = ("enforced", "mixed", "not_applied", "off", "not_launched", "unattested", "invalid")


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
        "agent_execution_status": status if status in ("COMPLETED", "FAILED", "NOT_RUN") else None,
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
        "agent_execution_unknown_count": sum(row["agent_execution_status"] is None for row in outcomes),
        "candidate_changed_count": sum(row["candidate_changed"] is True for row in outcomes),
        "candidate_unchanged_count": sum(row["candidate_changed"] is False for row in outcomes),
        "candidate_change_unknown_count": sum(row["candidate_changed"] is None for row in outcomes),
        **{f"agent_sandbox_{status}_count": sum(row["agent_sandbox_status"] == status for row in outcomes)
           for status in SANDBOX_STATUSES},
        "agent_sandbox_unknown_count": sum(row["agent_sandbox_status"] is None for row in outcomes),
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


def _collect_all_tasks_from_run(run_directory: Path) -> List[str]:
    """
    Collect all task directories from a run directory that have task_result.yaml.
    
    Args:
        run_directory: Run-level directory (e.g., workspace_MI300_cursor/run_20250115_143022/)
    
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
            all_task_paths = _collect_all_tasks_from_run(run_directory)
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

        try:
            # Try to calculate score (this will read task_result.yaml and update it with score)
            calculated_score = task_result_scoring(str(workspace_path))
            task_info['score'] = calculated_score

            # Read the task_result.yaml to get detailed information
            result_file = workspace / "task_result.yaml"
            with open(result_file, 'r') as f:
                result_data = yaml.safe_load(f)

            # Extract information
            task_info['task_name'] = result_data.get('task_name', task_name)
            for key in ('target_language', 'operator', 'operator_category'):
                task_info[key] = result_data.get(key)
            task_info['measurement_kind'] = result_data.get('measurement_kind', 'kernel')
            # A report from before score_method existed was scored by speedup.
            task_info['score_method'] = result_data.get('score_method', 'speedup')
            task_info['timing_spread'] = _timing_spread(result_data.get('interleaved_statistics'))
            task_info['pass_compilation'] = result_data.get('pass_compilation', False)
            task_info['pass_correctness'] = result_data.get('pass_correctness', False)
            task_info.update(_outcome_fields(result_data))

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
      - Agent Execution (COMPLETED/FAILED/NOT_RUN/N/A)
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
        result_file = workspace / "task_result.yaml"

        task_name = task.get("task_name", workspace.name)
        task_type = _extract_task_type(task_name)
        target_language = task.get("target_language") or ""
        operator = task.get("operator") or ""
        score = task.get("score", 0.0) if isinstance(task.get("score", 0.0), (int, float)) else 0.0
        speedup = task.get("speedup_ratio", 0.0) if isinstance(task.get("speedup_ratio", 0.0), (int, float)) else 0.0
        optimization_summary = ""
        outcome = _outcome_fields(task)
        status = _task_status(task)

        # If task_result.yaml is missing or invalid, force score/speedup to 0.
        if result_file.exists():
            try:
                with open(result_file, "r") as f:
                    result_data = yaml.safe_load(f) or {}
                outcome = _outcome_fields(result_data)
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
                        "Candidate Accepted", "Delivery Status", "Agent Execution", "Agent Sandbox",
                        "Candidate Changed", "Optimization Outcome", "Timing Spread", "Optimization_summary"]
        )
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"CSV report generated: {csv_path}")


if __name__ == "__main__":
    
    # manually generate report
    workspace_path = "workspace_MI300_claude_code"
    general_post_processing(workspace_path, logger = None)
