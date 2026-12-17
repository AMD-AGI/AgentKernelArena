# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""
Standalone script to compare two AgentKernelArena runs.

Usage:
    python3 src/tools/compare_runs.py run1_path run2_path
    python3 src/tools/compare_runs.py workspace_MI300_cursor/run_20260714_120000_baseline workspace_MI300_cursor/run_20260714_140000_treatment
"""

import json
import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional


def load_run_data(run_path: Path) -> Dict[str, Any]:
    """
    Load task_type_breakdown.json from a run directory.
    
    Args:
        run_path: Path to run directory (e.g., workspace_MI300_cursor/run_20260714_120000_baseline)
    
    Returns:
        Dictionary containing run data from JSON file
    
    Raises:
        FileNotFoundError: If JSON file doesn't exist
        json.JSONDecodeError: If JSON file is invalid
    """
    json_path = run_path / "reports" / "task_type_breakdown.json"
    
    if not json_path.exists():
        raise FileNotFoundError(
            f"task_type_breakdown.json not found in {run_path}/reports/\n"
            f"Make sure the run directory contains a reports/ subdirectory with task_type_breakdown.json"
        )
    
    with open(json_path, 'r') as f:
        return json.load(f)


def format_difference(value1: float, value2: float, is_percentage: bool = False) -> str:
    """
    Format the difference between two values.
    
    Args:
        value1: First value (baseline)
        value2: Second value (comparison)
        is_percentage: If True, format as percentage change
    
    Returns:
        Formatted string showing difference
    """
    diff = value2 - value1
    if is_percentage:
        if value1 == 0:
            return f"{diff:+.1f}pp" if diff != 0 else "0.0pp"
        pct_change = (diff / value1 * 100) if value1 != 0 else 0
        return f"{diff:+.1f}pp ({pct_change:+.1f}%)"
    else:
        pct_change = (diff / value1 * 100) if value1 != 0 else 0
        return f"{diff:+.3f} ({pct_change:+.1f}%)"


def _execution_comparison(stats1: Dict[str, Any], stats2: Dict[str, Any]) -> list:
    """Historical reports without execution evidence stay unknown, never zero."""
    lines = []
    for label, key in (
        ("Agent completed", "agent_completed_count"),
        ("Agent failed", "agent_failed_count"),
        ("Agent not run", "agent_not_run_count"),
        ("Agent budget exhausted", "agent_budget_exhausted_count"),
        ("Agent execution unknown", "agent_execution_unknown_count"),
        ("Candidate source changed", "candidate_changed_count"),
        ("Candidate source unchanged", "candidate_unchanged_count"),
        ("Candidate change unknown", "candidate_change_unknown_count"),
    ):
        if key not in stats1 and key not in stats2:
            continue
        values = [stats.get(key) for stats in (stats1, stats2)]
        values = [v if type(v) is int and v >= 0 else None for v in values]
        left, right = (str(v) if v is not None else "N/A" for v in values)
        difference = f"{values[1] - values[0]:+d}" if None not in values else "N/A"
        lines.append(f"{label:<40} {left:<15} {right:<15} {difference:<20}")
    return lines


def _score_methods(run_data: Dict[str, Any]) -> tuple:
    """(methods, mixed): how a run's tasks were scored, and whether one measurement group mixes methods.

    A report from before the field existed used the speedup score.
    """
    groups = run_data.get('measurement_groups')
    counts = [group.get('score_methods') or {} for group in (groups.values() if isinstance(groups, dict) else ())
              if isinstance(group, dict)]
    methods = sorted({name for group in counts for name in group}) or ['speedup']
    return methods, any(len(group) > 1 for group in counts)


# The parts of an agent's search budget that two runs must share for their scores to compare: the
# label of a difference, the key under measurement_groups.<kind>.agent_budgets, and the unit.
_BUDGET_PARTS = (
    ("budget mode", "modes", ""),
    ("agent time limit", "time_limits_s", " s"),
    ("output-token limit", "output_token_limits", ""),
)


def _agent_budgets(run_data: Dict[str, Any]) -> Dict[str, Dict[str, list]]:
    """Per measurement group and part of the budget, the values the group's tasks ran under.

    A part is empty where the report records none. A task whose agent was never launched has no
    budget record and is not among them, so it does not make two runs differ. A report from
    before agents had budget records has none at all.
    """
    groups = run_data.get('measurement_groups')
    budgets = {}
    for kind, group in (groups.items() if isinstance(groups, dict) else ()):
        census = group.get('agent_budgets') if isinstance(group, dict) else None
        census = census if isinstance(census, dict) else {}
        budgets[kind] = {name: sorted({str(value) for value in census[name]})
                         if isinstance(census.get(name), dict) else []
                         for _, name, _ in _BUDGET_PARTS}
    return budgets


def _budget_differences(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """The parts of the agents' budget in which the two runs differ, each naming both runs' values.

    A search that may run longer or generate more finds more, so a score reached under one budget
    says nothing about a score reached under another. The runs are compared measurement group by
    group: two runs whose kernel and serving tasks ran under swapped limits name the same values
    between them and share no budget. A group that only one run has records nothing in the other.
    """
    budgets1, budgets2 = _agent_budgets(run1_data), _agent_budgets(run2_data)
    kinds = sorted(set(budgets1) | set(budgets2))
    unrecorded = {name: [] for _, name, _ in _BUDGET_PARTS}

    def text(values: list, unit: str) -> str:
        return ", ".join(value if value == "none" else value + unit for value in values) or "not recorded"

    differences = []
    for kind in kinds:
        values1, values2 = budgets1.get(kind, unrecorded), budgets2.get(kind, unrecorded)
        # The group is named only where the runs have more than one.
        where = f" of the {kind} tasks" if len(kinds) > 1 else ""
        differences.extend(
            f"{label}{where}, run 1: {text(values1[name], unit)}; run 2: {text(values2[name], unit)}"
            for label, name, unit in _BUDGET_PARTS if values1[name] != values2[name])
    return differences


def _recorded(run_data: Dict[str, Any], field: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """{task: {target language: value}} as a run report lists ``field``; None where it lists none.

    A run can hold one result of a task per target language, so a report lists each under its
    language ("" for a result that names none).
    """
    table = run_data.get(field)
    if not isinstance(table, dict) or not all(isinstance(entry, dict) for entry in table.values()):
        return None
    return table


def _shared_results(table1: Dict[str, Dict[str, Any]], table2: Dict[str, Dict[str, Any]]) -> list:
    """(task, target language) of every result that both runs have."""
    return [(task, language) for task in sorted(table1.keys() & table2.keys())
            for language in sorted(table1[task].keys() & table2[task].keys())]


def _roofline_differences(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """Why the two runs' roofline scores do not compare: the versions differ, or are not known.

    A version names one build of a roofline's numbers, so the same timings score differently under
    another. Results that only one run has do not count. A report from before runs recorded the
    versions cannot show that its tasks were scored against the other run's, and neither can a
    report that names no version for a result it scored by roofline progress (one whose roofline
    the scorer refused scores 0). Such a run does not compare either; post-processing a run from
    before the versions were recorded writes a report that lists them.
    """
    versions1, versions2 = _recorded(run1_data, 'roofline_versions'), _recorded(run2_data, 'roofline_versions')
    unrecorded = []
    for number, run, versions in ((1, run1_data, versions1), (2, run2_data, versions2)):
        groups = run.get('measurement_groups')
        scored = sum((group.get('score_methods') or {}).get('roofline_progress', 0)
                     for group in (groups.values() if isinstance(groups, dict) else ()) if isinstance(group, dict))
        if versions is None:
            if scored or 'roofline_progress' in _score_methods(run)[0]:
                unrecorded.append(f"roofline versions not recorded in the report of run {number}")
            continue
        listed = [version for entry in versions.values() for version in entry.values()]
        unknown = max(sum(1 for version in listed if not version), scored - sum(1 for version in listed if version))
        if unknown > 0:
            unrecorded.append(f"roofline version of {unknown} task(s) not recorded in the report of run {number}")
    if unrecorded:
        return unrecorded
    if versions1 is None or versions2 is None:
        return []
    differing = [(task, language) for task, language in _shared_results(versions1, versions2)
                 if versions1[task][language] != versions2[task][language]]
    if not differing:
        return []
    task, language = differing[0]
    return [f"roofline version of {len(differing)} task(s) both runs have, "
            f"for example {task}: run 1: {versions1[task][language]}; run 2: {versions2[task][language]}"]


def _package_differences(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """Why the two runs did not run the same tasks: one run lacks a task, a package or a target language differs, or no record names it.

    A task package is the task as the agent and the evaluator had it: instructions, inputs,
    checks and tolerances. A candidate that fails the checks of one package can pass those of
    another, and a candidate in another target language starts from another state (the working
    baseline or an empty template) and its progress score from another base. So a task of both
    runs counts as the same task only where both ran it in the same target languages, each from
    the same package. Every line of the comparison is a sum, a rate or a spread over all results
    of a run, so a task that only one run has moves a line while no result of both runs changed:
    a run without the task the other failed shows a higher pass rate. Unless both runs hold the
    same tasks, each the same task in both, neither the scores, the pass rates nor the speedups
    are like for like. A report from before runs recorded the packages cannot show which ones
    its tasks ran from; post-processing the run again writes a report that lists them.
    """
    packages1, packages2 = _recorded(run1_data, 'task_packages'), _recorded(run2_data, 'task_packages')
    unrecorded = [f"run {number}" for number, packages in ((1, packages1), (2, packages2)) if packages is None]
    if unrecorded:
        return [f"task packages not recorded in the report of {' and '.join(unrecorded)}"]
    differences = []
    only1, only2 = packages1.keys() - packages2.keys(), packages2.keys() - packages1.keys()
    if only1 or only2:
        differences.append(f"{len(only1)} task(s) only run 1 has and {len(only2)} task(s) only run 2 has, "
                           f"for example {min(only1 | only2)}")
    tasks = sorted(task for task in packages1.keys() & packages2.keys()
                   if packages1[task] != packages2[task] or not all(packages1[task].values()))
    if tasks:
        differences.append(f"task package or target languages of {len(tasks)} task(s) both runs have differ "
                           f"or are not recorded, for example {tasks[0]}")
    return differences


def _policy_differences(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """Why the two runs' candidates were not checked by the same rules: a harness policy differs, or no record names it.

    The harness policy is the set of rules a candidate's sources are checked by; a run report
    lists, per result, the digest of the policy its session began under. A candidate that one
    policy refuses another accepts, so the same candidate's result can change from rejected to
    accepted between two runs with nothing else changed. Results that only one run has do not
    count here (the task packages name them); a result that the packages list and the policies
    leave out has no known policy. A report from before runs recorded the policies, or of a run
    that kept no session records, cannot show which policy its results were checked by. The
    policy is the one in force when a result's session began: a session resumed under a later
    framework is checked by that one's rules and still lists the earlier policy.
    """
    policies1, policies2 = _recorded(run1_data, 'harness_policies'), _recorded(run2_data, 'harness_policies')
    unrecorded = [f"run {number}" for number, policies in ((1, policies1), (2, policies2)) if policies is None]
    if unrecorded:
        return [f"harness policies not recorded in the report of {' and '.join(unrecorded)}"]
    compared = set(_shared_results(policies1, policies2))
    packages1, packages2 = _recorded(run1_data, 'task_packages'), _recorded(run2_data, 'task_packages')
    if packages1 is not None and packages2 is not None:
        compared.update(_shared_results(packages1, packages2))

    def policy(policies: Dict[str, Dict[str, Any]], task: str, language: str) -> Any:
        return policies.get(task, {}).get(language)

    differing = sorted(task for task, language in compared
                       if not policy(policies1, task, language)
                       or policy(policies1, task, language) != policy(policies2, task, language))
    if not differing:
        return []
    return [f"harness policy of {len(differing)} result(s) both runs have differs or is not recorded, "
            f"for example {differing[0]}"]


def _unlike_differences(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """Why no number of the two runs compares, the speedups and the pass rates included.

    The agents searched under different budgets, the runs did not run the same tasks (one lacks
    a task of the other, or a task of both ran from another package or in other target
    languages), or their candidates were not checked by the same harness policy.
    """
    return (_budget_differences(run1_data, run2_data) + _package_differences(run1_data, run2_data)
            + _policy_differences(run1_data, run2_data))


def _scores_comparable(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> bool:
    """Whether the two runs' scores compare: one scale, one search budget and the same tasks.

    One scale is the same single scoring method in every measurement group and the same roofline
    version for every result both runs scored against one; one budget is the same budget mode,
    agent time limit and output-token limit; the same tasks are the same task names in both runs,
    each in the same target languages from the same package, its candidate checked by the same
    harness policy.
    """
    (methods1, mixed1), (methods2, mixed2) = _score_methods(run1_data), _score_methods(run2_data)
    return (methods1 == methods2 and not mixed1 and not mixed2
            and not _roofline_differences(run1_data, run2_data)
            and not _unlike_differences(run1_data, run2_data))


def compare_overall(run1_data: Dict[str, Any], run2_data: Dict[str, Any]) -> list:
    """
    Compare overall statistics between two runs.
    
    Returns:
        List of formatted comparison lines
    """
    overall1 = run1_data.get('overall', {})
    overall2 = run2_data.get('overall', {})
    
    lines = [
        "=" * 80,
        "OVERALL STATISTICS COMPARISON",
        "=" * 80,
        f"Run 1: {run1_data.get('run_timestamp', 'unknown')} ({run1_data.get('agent', 'unknown')})",
        f"Run 2: {run2_data.get('run_timestamp', 'unknown')} ({run2_data.get('agent', 'unknown')})",
        "=" * 80,
        "",
        f"{'Metric':<40} {'Run 1':<15} {'Run 2':<15} {'Difference':<20}",
        "-" * 80,
    ]
    
    metrics = [
        ('Total Tasks', 'total_tasks', False),
        ('Total Score', 'total_score', False),
        ('Average Score', 'average_score', False),
        ('Compilation Pass Rate', 'compilation_pass_rate', True),
        ('Correctness Pass Rate', 'correctness_pass_rate', True),
        ('Speedup > 1.0 Rate', 'speedup_gt_1_rate', True),
        ('Average Speedup', 'average_speedup', False),
        ('Median Speedup', 'median_speedup', False),
        ('Std Dev Speedup', 'std_dev_speedup', False),
        ('P25 Speedup', 'p25_speedup', False),
        ('P75 Speedup', 'p75_speedup', False),
        ('P90 Speedup', 'p90_speedup', False),
    ]
    
    (methods1, mixed1), (methods2, mixed2) = _score_methods(run1_data), _score_methods(run2_data)
    scores_comparable = _scores_comparable(run1_data, run2_data)
    unlike = bool(_unlike_differences(run1_data, run2_data))

    for label, key, is_percentage in metrics:
        val1 = overall1.get(key, 0.0)
        val2 = overall2.get(key, 0.0)
        
        if is_percentage:
            fmt1 = f"{val1:.1f}%"
            fmt2 = f"{val2:.1f}%"
        elif key == 'total_tasks':
            fmt1 = f"{int(val1)}"
            fmt2 = f"{int(val2)}"
        elif key == 'total_score':
            fmt1 = f"{val1:.2f}"
            fmt2 = f"{val2:.2f}"
        else:
            fmt1 = f"{val1:.3f}"
            fmt2 = f"{val2:.3f}"
        
        diff_str = format_difference(val1, val2, is_percentage)
        
        # Determine if improvement (green) or regression (red) - for display purposes
        if key in ['average_score', 'compilation_pass_rate', 'correctness_pass_rate', 
                   'speedup_gt_1_rate', 'average_speedup', 'median_speedup', 
                   'p25_speedup', 'p75_speedup', 'p90_speedup']:
            if val2 > val1:
                indicator = "↑"
            elif val2 < val1:
                indicator = "↓"
            else:
                indicator = "="
        elif key == 'std_dev_speedup':
            # Lower std dev is better (more consistent), so reverse the logic
            if val2 < val1:
                indicator = "↑"
            elif val2 > val1:
                indicator = "↓"
            else:
                indicator = "="
        else:
            indicator = ""
        if key == 'average_score' and not scores_comparable:
            # A difference between scores on different scales is neither better nor worse.
            indicator = ""
        if unlike:
            # Nor is any difference between searches under different budgets or between runs of
            # different tasks: the speedups and the pass rates are not like for like either.
            indicator = ""
        
        lines.append(f"{label:<40} {fmt1:<15} {fmt2:<15} {diff_str:<20} {indicator}")
    
    lines.extend(_execution_comparison(overall1, overall2))
    if not scores_comparable:
        reasons = []
        if methods1 != methods2 or mixed1 or mixed2:
            reasons.append(f"scoring methods, run 1: {', '.join(methods1)}; run 2: {', '.join(methods2)}"
                           + ("; a run mixes methods within a measurement group" if mixed1 or mixed2 else ""))
        reasons.extend(_roofline_differences(run1_data, run2_data))
        budget_differences = _budget_differences(run1_data, run2_data)
        package_differences = _package_differences(run1_data, run2_data)
        policy_differences = _policy_differences(run1_data, run2_data)
        reasons.extend(budget_differences + package_differences + policy_differences)
        unlike_in = " and ".join(part for part, present in (
            ("the agents searched under different budgets", budget_differences),
            ("the runs are not known to hold the same tasks, each in the same target languages from the same package",
             package_differences),
            ("the candidates are not known to have been checked by the same harness policy",
             policy_differences)) if present)
        lines.append("")
        lines.append(f"Note: the scores of these runs are not comparable ({'; '.join(reasons)}). "
                     + (f"{unlike_in[0].upper()}{unlike_in[1:]}, so the pass rates and the speedups are not "
                        "like for like either." if unlike_in else "Compare the speedups."))
    lines.append("")
    return lines


def compare_task_types(
    run1_data: Dict[str, Any], run2_data: Dict[str, Any],
    key: str = 'task_types', title: str = 'TASK TYPE BREAKDOWN COMPARISON',
) -> list:
    """
    Compare grouped breakdowns between two runs: by task type (operator
    category, key='task_types') or by target language (key='target_languages').
    
    Returns:
        List of formatted comparison lines
    """
    types1 = run1_data.get(key, {})
    types2 = run2_data.get(key, {})
    scores_comparable = _scores_comparable(run1_data, run2_data)
    unlike = bool(_unlike_differences(run1_data, run2_data))
    
    # Get all unique task types from both runs
    all_types = set(types1.keys()) | set(types2.keys())
    
    if not all_types:
        return [f"No {key.replace('_', ' ')} data available for comparison.", ""]
    
    lines = [
        "=" * 80,
        title,
        "=" * 80,
        "",
    ]
    
    for task_type in sorted(all_types):
        stats1 = types1.get(task_type, {})
        stats2 = types2.get(task_type, {})
        
        count1 = stats1.get('count', 0)
        count2 = stats2.get('count', 0)
        
        lines.append(f"{task_type.upper()} ({count1} tasks → {count2} tasks):")
        lines.append("-" * 80)
        
        if count1 == 0 and count2 == 0:
            lines.append("  No tasks in either run")
            lines.append("")
            continue
        
        # Compare key metrics
        metrics = [
            ('Average Speedup', 'average_speedup', False),
            ('Median Speedup', 'median_speedup', False),
            ('Std Dev Speedup', 'std_dev_speedup', False),
            ('P25 Speedup', 'p25_speedup', False),
            ('P75 Speedup', 'p75_speedup', False),
            ('P90 Speedup', 'p90_speedup', False),
            ('Compilation Pass Rate', 'compilation_pass_rate', True),
            ('Correctness Pass Rate', 'correctness_pass_rate', True),
            ('Speedup > 1.0 Rate', 'speedup_gt_1_rate', True),
            ('Average Score', 'average_score', False),
        ]
        
        for label, key, is_percentage in metrics:
            val1 = stats1.get(key, 0.0)
            val2 = stats2.get(key, 0.0)

            # Format both values first, then override with N/A as needed
            if is_percentage:
                fmt1 = f"{val1:.1f}%"
                fmt2 = f"{val2:.1f}%"
            elif key == 'average_score':
                fmt1 = f"{val1:.2f}"
                fmt2 = f"{val2:.2f}"
            else:
                fmt1 = f"{val1:.3f}"
                fmt2 = f"{val2:.3f}"

            if count1 == 0:
                fmt1 = "N/A"
                diff_str = "N/A (new)"
            elif count2 == 0:
                fmt2 = "N/A"
                diff_str = "N/A (removed)"
            else:
                diff_str = format_difference(val1, val2, is_percentage)
            
            if count1 > 0 and count2 > 0:
                # For std_dev_speedup, lower is better (more consistent)
                if key == 'std_dev_speedup':
                    if val2 < val1:
                        indicator = "↑ (improved)"
                    elif val2 > val1:
                        indicator = "↓ (regressed)"
                    else:
                        indicator = "= (same)"
                # For percentiles and other speedup metrics, higher is better
                elif key in ['p25_speedup', 'p75_speedup', 'p90_speedup', 'average_speedup', 'median_speedup']:
                    if val2 > val1:
                        indicator = "↑ (improved)"
                    elif val2 < val1:
                        indicator = "↓ (regressed)"
                    else:
                        indicator = "= (same)"
                else:
                    if val2 > val1:
                        indicator = "↑ (improved)"
                    elif val2 < val1:
                        indicator = "↓ (regressed)"
                    else:
                        indicator = "= (same)"
            else:
                indicator = ""
            if key == 'average_score' and not scores_comparable:
                # A difference between scores on different scales is neither better nor worse.
                indicator = ""
            if unlike:
                # Nor is any difference between searches under different budgets or between tasks
                # from different packages: no line of the breakdown says improved or regressed.
                indicator = ""
            
            if count1 == 0:
                lines.append(f"  {label:<35} {'N/A':<15} {fmt2:<15} {diff_str:<20} {indicator}")
            elif count2 == 0:
                lines.append(f"  {label:<35} {fmt1:<15} {'N/A':<15} {diff_str:<20} {indicator}")
            else:
                lines.append(f"  {label:<35} {fmt1:<15} {fmt2:<15} {diff_str:<20} {indicator}")
        
        lines.extend("  " + line for line in _execution_comparison(stats1, stats2))
        lines.append("")
    
    return lines


def generate_comparison_report(run1_path: Path, run2_path: Path, output_path: Optional[Path] = None) -> str:
    """
    Generate a comparison report between two runs.
    
    Args:
        run1_path: Path to first run directory
        run2_path: Path to second run directory
        output_path: Optional path to save report (if None, auto-generates in comparisons/ directory)
    
    Returns:
        Comparison report as string
    """
    # Load data from both runs
    try:
        run1_data = load_run_data(run1_path)
    except Exception as e:
        return f"Error loading Run 1 data from {run1_path}:\n{str(e)}\n"
    
    try:
        run2_data = load_run_data(run2_path)
    except Exception as e:
        return f"Error loading Run 2 data from {run2_path}:\n{str(e)}\n"
    
    # Generate comparison report
    lines = [
        "=" * 80,
        "AgentKernelArena Run Comparison Report",
        "=" * 80,
        "",
    ]
    
    lines.extend(compare_overall(run1_data, run2_data))
    lines.extend(compare_task_types(run1_data, run2_data))
    if run1_data.get('target_languages') or run2_data.get('target_languages'):
        lines.extend(compare_task_types(
            run1_data, run2_data, key='target_languages', title='TARGET LANGUAGE BREAKDOWN COMPARISON'))
    
    lines.extend([
        "=" * 80,
        "Legend:",
        "  ↑ = Improvement (higher is better)",
        "  ↓ = Regression (lower is worse)",
        "  = = No change",
        "  pp = percentage points",
        "=" * 80,
    ])
    
    report = "\n".join(lines)
    
    # Determine output path
    if output_path is None:
        # Auto-generate path in comparisons/ directory at project root
        # Extract run directory names (e.g., "run_20260714_120000_baseline" from full path)
        run1_name = run1_path.name
        run2_name = run2_path.name
        
        # Keep generated comparisons at the project root even though this CLI
        # lives under src/tools/.
        project_root = Path(__file__).resolve().parents[2]
        
        comparisons_dir = project_root / "comparisons"
        comparisons_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename: comparison_report_{run1}_{run2}.txt
        filename = f"comparison_report_{run1_name}_{run2_name}.txt"
        output_path = comparisons_dir / filename
    
    # Write to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(report)
    print(f"Comparison report written to: {output_path}")
    
    return report


def main():
    """Main entry point for comparison script."""
    parser = argparse.ArgumentParser(
        description="Compare two AgentKernelArena runs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two runs
  python3 src/tools/compare_runs.py workspace_MI300_cursor/run_20260714_120000_baseline workspace_MI300_cursor/run_20260714_140000_treatment
  
  # Compare and save to file
  python3 src/tools/compare_runs.py run1 run2 --output comparison_report.txt
        """
    )
    
    parser.add_argument(
        'run1',
        type=str,
        help='Path to baseline/first run directory (e.g., workspace_MI300_cursor/run_20260714_120000_baseline)'
    )
    
    parser.add_argument(
        'run2',
        type=str,
        help='Path to treatment/second run directory (e.g., workspace_MI300_cursor/run_20260714_140000_treatment)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Optional output file path for comparison report (if not specified, auto-generates in comparisons/ directory)'
    )
    
    args = parser.parse_args()
    
    # Convert to Path objects
    run1_path = Path(args.run1).resolve()
    run2_path = Path(args.run2).resolve()
    
    # Validate paths exist
    if not run1_path.exists():
        print(f"Error: Run 1 directory does not exist: {run1_path}", file=sys.stderr)
        sys.exit(1)
    
    if not run2_path.exists():
        print(f"Error: Run 2 directory does not exist: {run2_path}", file=sys.stderr)
        sys.exit(1)
    
    # Generate and print comparison report
    output_path = Path(args.output).resolve() if args.output else None
    report = generate_comparison_report(run1_path, run2_path, output_path)
    
    # Print to stdout
    print(report)


if __name__ == "__main__":
    main()
