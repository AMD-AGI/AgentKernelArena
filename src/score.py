# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import math
import yaml
from pathlib import Path
from statistics import median


# Scoring; see docs/reference/api-reference.md#scoring.
#
# A kernel task that ships a roofline (roofline.json) is scored by how much of the way from the
# measured baseline to the roofline the candidate went. Every other task (the serving tasks, a
# kernel task without a roofline, held-out cases) keeps the speedup score below.
SCORE_POWER = 1.0
SCORE_SPEEDUP_THRESHOLD = 1.05

# Roofline progress score.
# A correct candidate written from an empty template earns this much before any speedup.
BLANK_START_BASE = 0.10
# ... and never less than this, however much slower than the baseline it is.
SLOWER_FLOOR = 0.01
# A case within this factor of the baseline, either way, has not moved (timing noise).
SPEEDUP_DEADBAND = 1.02
# A case whose baseline is closer to the estimate than this is scored as if it had this much room.
MIN_HEADROOM = 1.3
# The slowest case discounts the task: nothing at 0.95x of the baseline or faster, everything at 0.80x.
DISCOUNT_ZERO_SPEEDUP, DISCOUNT_FULL_SPEEDUP = 0.80, 0.95
# A time more than this fraction below a strict hard bound is reported as an alert.
BOUND_ALERT_MARGIN = 0.05


def resolve_speedup_ratio(
    speedup_ratio: float | int | None = None,
    base_execution_time: float = 0.0,
    best_optimized_execution_time: float = 0.0,
    benchmark_method_consistent: bool | None = None,
) -> float:
    """
    Resolve the speedup ratio to use for scoring/reporting.

    Prefer an explicit speedup_ratio written by the evaluator. This preserves the
    intended aggregation logic for multi-testcase tasks: each testcase contributes
    equally (geometric mean), or, for a task with case weights, by how often it runs in the
    recorded workload (serving-weighted total-time ratio). An explicit zero is authoritative: current evaluators use
    it when a comparison is invalid, so reconstructing from average times would
    bypass their fairness checks.

    Performance points require an explicit
    ``benchmark_method_consistent=True``. Missing or false method-consistency
    metadata fails closed, including for legacy result files: aggregate times do
    not prove that baseline and optimized kernels used comparable timing methods.
    """
    if benchmark_method_consistent is not True:
        return 0.0

    if speedup_ratio is not None:
        if (
            isinstance(speedup_ratio, (int, float))
            and math.isfinite(float(speedup_ratio))
            and speedup_ratio > 0
        ):
            return float(speedup_ratio)
        return 0.0

    return 0.0


def score(
    pass_compilation: bool,
    pass_correctness: bool,
    base_execution_time: float,
    best_optimized_execution_time: float,
    speedup_ratio: float | int | None = None,
    benchmark_method_consistent: bool | None = None,
) -> float:
    """
    Calculate a bounded power-family score for a correct, comparable candidate.

    The score is ``max(0, 1 - SCORE_SPEEDUP_THRESHOLD / speedup) ** SCORE_POWER``.
    Defaults use the linear curve (power 1), which scores the fraction of
    runtime saved beyond the threshold, and require more than 1.05x speedup
    for a positive score. Compilation/correctness failures and invalid
    performance comparisons receive zero, with no partial-credit bonuses.

    Args:
        pass_compilation: Whether compilation succeeded
        pass_correctness: Whether correctness tests passed
        base_execution_time: Retained for caller compatibility; not used to
            reconstruct missing or invalid speedup ratios.
        best_optimized_execution_time: Retained for caller compatibility.
        speedup_ratio: Explicit speedup ratio from evaluator output: the geometric
            mean over a multi-testcase task's cases, or the serving-weighted speedup
            of a task with case weights.
        benchmark_method_consistent: Whether matched baseline/optimized cases used
            comparable timing methods. Only explicit ``True`` enables performance
            points.

    Returns:
        float: Score in [0, 1]. Correctness and acceptance remain separate fields;
            a correct candidate at or below the speedup threshold also scores 0.

    Raises:
        ValueError: A scoring constant is not finite and positive.
    """
    for name, value in (
        ("SCORE_POWER", SCORE_POWER),
        ("SCORE_SPEEDUP_THRESHOLD", SCORE_SPEEDUP_THRESHOLD),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    if not pass_compilation or not pass_correctness:
        return 0.0

    effective_speedup = resolve_speedup_ratio(
        speedup_ratio=speedup_ratio,
        base_execution_time=base_execution_time,
        best_optimized_execution_time=best_optimized_execution_time,
        benchmark_method_consistent=benchmark_method_consistent,
    )
    if effective_speedup <= SCORE_SPEEDUP_THRESHOLD:
        return 0.0

    return (1.0 - SCORE_SPEEDUP_THRESHOLD / effective_speedup) ** SCORE_POWER


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def roofline_progress(
    rounds: dict,
    roofline: dict,
    weights: dict[str, float] | None = None,
    blank_start: bool = False,
) -> dict:
    """
    Score a correct candidate by its progress from the measured baseline toward the task's roofline.

    For performance case ``i``, with ``b_i`` the baseline time measured in this evaluation, ``s_i``
    the measured speedup, ``E_i`` the roofline estimate and ``L_i`` the hard lower bound::

        u_i = sign(ln s_i) * max(|ln s_i| - ln SPEEDUP_DEADBAND, 0)
        d_i = ln(max(MIN_HEADROOM, b_i / E_i))
        h_i = max(1, ln(b_i / L_i) / d_i)
        p_i = clip(u_i / d_i, -1, h_i)     # 0 at the baseline, 1 at the estimate, h_i at the bound
        P   = sum_i q_i * p_i              # q_i: the task's case weights, else 1 / n

        w   = clip((min_i s_i - 0.80) / 0.15, 0, 1)
        a   = BLANK_START_BASE for a candidate that started from an empty template, else 0
        score = min(1, a + (1 - a) * w * P)                      when P >= 0
              = max(SLOWER_FLOOR if a > 0 else 0, a * (1 + P))   when P < 0

    The k-th baseline process is paired with the k-th candidate process, as in the evaluation
    order. ``s_i`` is the median of the paired time ratios and ``b_i`` the median baseline time.

    Args:
        rounds: The evaluator's ``interleaved_rounds``: per role (``baseline``, ``candidate``), one
            list per fresh performance process of ``{"id": case, "ms": time}`` entries.
        roofline: The task's validated roofline record (``TaskSpec.roofline``).
        weights: Case ID -> weight of a weighted task; None weights every case equally.
        blank_start: The candidate started from an empty template (initial state ``unimplemented``).

    Returns:
        dict: ``score`` in [0, 1], the task ``progress`` P, the slowest case's speedup and discount,
        the base, per-case ``speedup``, ``baseline_us``, ``progress`` and ``progress_at_bound``, and
        ``alerts``: cases whose candidate or baseline time is more than BOUND_ALERT_MARGIN below a
        strict bound. An alert does not change the score; it asks for the measurement or the
        roofline to be checked.

    Raises:
        ValueError: The rounds do not cover the roofline's cases with valid paired times.
    """
    if not isinstance(rounds, dict) or not isinstance(roofline, dict):
        raise ValueError("Roofline scoring needs the interleaved rounds and the task's roofline")
    arms = {}
    for role in ("baseline", "candidate"):
        runs = rounds.get(role)
        if not isinstance(runs, list) or not runs or any(not isinstance(run, list) for run in runs):
            raise ValueError(f"Roofline scoring needs at least one {role} performance process")
        arms[role] = [{entry.get("id"): entry.get("ms") for entry in run if isinstance(entry, dict)}
                      for run in runs]
    pairs = min(len(arms["baseline"]), len(arms["candidate"]))
    case_ids = list(roofline["cases"])
    if weights is not None and set(weights) != set(case_ids):
        raise ValueError("Case weights and the roofline name different performance cases")
    total_weight = math.fsum(weights[case_id] for case_id in case_ids) if weights else float(len(case_ids))
    progress_terms, speedups, cases, alerts = [], [], {}, []
    for case_id in case_ids:
        entry = roofline["cases"][case_id]
        baseline = [arms["baseline"][k].get(case_id) for k in range(pairs)]
        candidate = [arms["candidate"][k].get(case_id) for k in range(pairs)]
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in baseline + candidate):
            raise ValueError(f"Performance case {case_id} lacks a valid time in every paired process")
        speedup = median(b / c for b, c in zip(baseline, candidate))
        baseline_us, candidate_us = median(baseline) * 1000.0, median(candidate) * 1000.0
        room = math.log(max(MIN_HEADROOM, baseline_us / entry["estimate_us"]))
        at_bound = max(1.0, (math.log(baseline_us) - math.log(entry["bound_us"])) / room)
        change = math.log(speedup)
        moved = math.copysign(max(abs(change) - math.log(SPEEDUP_DEADBAND), 0.0), change)
        case_progress = _clip(moved / room, -1.0, at_bound)
        if not entry.get("data_dependent", False):
            limit = entry["bound_us"] * (1.0 - BOUND_ALERT_MARGIN)
            if baseline_us < limit:
                alerts.append({"case": case_id, "kind": "baseline_below_bound"})
            if candidate_us < limit:
                alerts.append({"case": case_id, "kind": "candidate_below_bound"})
        share = (weights[case_id] if weights else 1.0) / total_weight
        progress_terms.append(share * case_progress)
        speedups.append(speedup)
        cases[case_id] = {"speedup": speedup, "baseline_us": baseline_us, "progress": case_progress,
                          "progress_at_bound": at_bound}
    progress = math.fsum(progress_terms)
    slowest = min(speedups)
    discount = _clip((slowest - DISCOUNT_ZERO_SPEEDUP) / (DISCOUNT_FULL_SPEEDUP - DISCOUNT_ZERO_SPEEDUP), 0.0, 1.0)
    base = BLANK_START_BASE if blank_start else 0.0
    if progress >= 0:
        value = min(1.0, base + (1.0 - base) * discount * progress)
    else:
        value = max(SLOWER_FLOOR if base > 0 else 0.0, base * (1.0 + progress))
    return {"score": value, "progress": progress, "slowest_case_speedup": slowest,
            "slowest_case_discount": discount, "blank_start_base": base, "cases": cases, "alerts": alerts}


def roofline_for_arch(roofline: dict | None, gpu_arch: str | None) -> dict | None:
    """The roofline a task is scored against on this GPU architecture, or None for the speedup score.

    A roofline's times hold for the architecture it names. A task that also runs elsewhere keeps
    the speedup score there instead of being measured against another GPU's targets.
    """
    if roofline is None or roofline.get("arch") != gpu_arch:
        return None
    return roofline


def task_result_scoring(workspace_path: str) -> float:
    """
    Read task_result.yaml from workspace, calculate score, and append it to the file.

    Args:
        workspace_path: Path to the workspace directory containing task_result.yaml

    Returns:
        float: Calculated score

    Raises:
        FileNotFoundError: If task_result.yaml doesn't exist
        KeyError: If required fields are missing from the YAML
    """
    workspace = Path(workspace_path)
    result_file = workspace / "task_result.yaml"

    # Check if file exists
    if not result_file.exists():
        raise FileNotFoundError(f"task_result.yaml not found in {workspace_path}")

    # Read the YAML file
    with open(result_file, 'r') as f:
        result_data = yaml.safe_load(f)

    # Extract required fields
    pass_compilation = result_data.get('pass_compilation', False)
    pass_correctness = result_data.get('pass_correctness', False)
    base_execution_time = result_data.get('base_execution_time', 0.0)
    best_optimized_execution_time = result_data.get('best_optimized_execution_time', 0.0)
    # Missing speedup or method consistency fails closed. Aggregate times alone
    # cannot establish that baseline and optimized measurements are comparable.
    speedup_ratio = result_data.get('speedup_ratio')
    benchmark_method_consistent = result_data.get(
        'benchmark_method_consistent'
    )

    if result_data.get('pass_verification') is False:
        speedup_ratio = 0.0
    # A blocking sanitizer finding skips performance; never let a stale or
    # partial measurement score it.
    if result_data.get('pass_tool_gate') is False:
        speedup_ratio = 0.0
    # A report scored before score_method existed keeps its fields: the run's completion record
    # holds a digest of the whole report, so a new field would make a finished task look unfinished.
    scored_before_score_method = 'score' in result_data and 'score_method' not in result_data
    roofline = result_data.get('roofline')
    if roofline is None:
        # No roofline (a serving task, a kernel task that ships none, another GPU architecture, or a
        # report from before tasks had rooflines): the speedup score.
        calculated_score = score(
            pass_compilation=pass_compilation,
            pass_correctness=pass_correctness,
            base_execution_time=base_execution_time,
            best_optimized_execution_time=best_optimized_execution_time,
            speedup_ratio=speedup_ratio,
            benchmark_method_consistent=benchmark_method_consistent,
        )
        if not scored_before_score_method:
            result_data['score_method'] = 'speedup'
        result_data.pop('roofline_score', None)
    else:
        # The same gates as the speedup score: an incorrect candidate or an invalid comparison
        # (the evaluator then reports no positive speedup) scores zero.
        calculated_score = 0.0
        detail = None
        if pass_compilation and pass_correctness and resolve_speedup_ratio(
                speedup_ratio=speedup_ratio, benchmark_method_consistent=benchmark_method_consistent) > 0:
            try:
                detail = roofline_progress(
                    result_data.get('interleaved_rounds'), roofline, result_data.get('case_weights'),
                    blank_start=result_data.get('candidate_initial_state') == 'unimplemented')
                calculated_score = detail.pop('score')
            except ValueError as exc:
                detail = {'error': str(exc)}
        result_data['score_method'] = 'roofline_progress'
        if detail is None:
            result_data.pop('roofline_score', None)
        else:
            result_data['roofline_score'] = detail

    # Add score to the data
    result_data['score'] = calculated_score

    # Write back to the YAML file
    with open(result_file, 'w') as f:
        yaml.dump(result_data, f, default_flow_style=False, sort_keys=False)

    return calculated_score
