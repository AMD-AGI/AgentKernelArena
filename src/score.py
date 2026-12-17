# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import contextlib
import logging
import math
import os
import stat
import uuid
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


class RooflineCaseMismatch(ValueError):
    """The timing rounds and the roofline do not cover the same performance cases, each once."""


def _paired_times(rounds: dict, roofline_cases: dict) -> dict:
    """Per role, the case times of each paired performance process: the k-th baseline with the k-th candidate.

    The progress score is a sum over the roofline's cases, so a case the roofline does not name
    is not scored at all. A record that lost a case while the rounds still time it would therefore
    be scored without that case, which raises the score when it was the slow one; and a process
    that lists a case twice would be scored on the later of its two times. Both are refused.

    Raises:
        ValueError: a role has no performance process.
        RooflineCaseMismatch: a process lists a case more than once, or the cases the paired
            processes timed are not exactly the roofline's cases.
    """
    arms = {}
    for role in ("baseline", "candidate"):
        runs = rounds.get(role)
        if not isinstance(runs, list) or not runs or any(not isinstance(run, list) for run in runs):
            raise ValueError(f"Roofline scoring needs at least one {role} performance process")
        arms[role] = []
        for run in runs:
            entries = [entry for entry in run if isinstance(entry, dict)]
            times = {entry.get("id"): entry.get("ms") for entry in entries}
            if len(times) != len(entries):
                raise RooflineCaseMismatch(f"a {role} performance process lists a case more than once")
            arms[role].append(times)
    pairs = min(len(arms["baseline"]), len(arms["candidate"]))
    arms = {role: runs[:pairs] for role, runs in arms.items()}
    timed = {case_id for runs in arms.values() for run in runs for case_id in run}
    if timed != set(roofline_cases):
        # str(): a damaged report may hold IDs of several types, which do not sort.
        only_timed, only_roofline = (sorted(str(case_id) for case_id in difference)
                                     for difference in (timed - set(roofline_cases), set(roofline_cases) - timed))
        raise RooflineCaseMismatch(
            "the timing rounds and the roofline name different performance cases"
            + (f"; timed without a roofline entry: {only_timed}" if only_timed else "")
            + (f"; in the roofline and never timed: {only_roofline}" if only_roofline else ""))
    return arms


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
        ValueError: The rounds do not cover the roofline's cases with valid paired times, or time
            a case more than once in a process or a case the roofline does not name.
    """
    if not isinstance(rounds, dict) or not isinstance(roofline, dict):
        raise ValueError("Roofline scoring needs the interleaved rounds and the task's roofline")
    arms = _paired_times(rounds, roofline["cases"])
    pairs = len(arms["baseline"])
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


# The score_method of a report scored by progress toward the task's roofline.
ROOFLINE_PROGRESS = "roofline_progress"


def publish_report(path: Path, text: str | bytes) -> None:
    """Put a final report at ``path`` as a new file of the framework's own, never through what is there.

    A workspace is the agent's to write, and the report holds the task's roofline and the score.
    Opening the path for writing writes through whatever was left at it: a symlink sends the text
    to the file it names, and a hard link goes on showing it under its other name after the report
    has been taken out of the workspace for a resumed agent. The text therefore goes into a new
    file beside the path, which is then renamed over it: a symlink at the path is replaced, not
    followed, and another name of the earlier file keeps the earlier content only. A reader sees
    the earlier report or the new one, never a part of one.

    Every file the final evaluation leaves in a workspace is put there this way (the performance
    records and the plots too, the latter as ``bytes``): opening a pipe left at such a path would
    also hold the worker until something read from it.
    """
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    # The mode an ordinary open() gives; O_EXCL and O_NOFOLLOW refuse anything already at the name.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)
    try:
        binary = isinstance(text, bytes)
        with os.fdopen(descriptor, "wb" if binary else "w", encoding=None if binary else "utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        # The text holds the roofline: it does not stay in the workspace under another name.
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


# No report the framework writes comes near this size: a larger file at a report's path is not one.
REPORT_SIZE_LIMIT = 64 * 1024 * 1024


def read_report(path: Path) -> tuple[dict | None, str | None]:
    """The mapping in the YAML file at ``path``, read as a file the agent may have put there.

    A workspace is the agent's to write. Opening a path in it the ordinary way follows a symlink
    to any file the framework can read, waits on a pipe until something writes to it, and reads a
    file of any size. The path is therefore opened without following a link and without waiting,
    and only a regular file of at most REPORT_SIZE_LIMIT bytes is read.

    Returns:
        ``(report, None)`` for a usable report; ``(None, None)`` where nothing is at the path; and
        ``(None, problem)`` for anything else there, with why it is not a usable report.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        # A symbolic link among them: O_NOFOLLOW refuses it (ELOOP).
        return None, f"it cannot be opened ({exc.strerror or type(exc).__name__})"
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            return None, "it is not a regular file"
        if status.st_size > REPORT_SIZE_LIMIT:
            return None, f"it is larger than {REPORT_SIZE_LIMIT} bytes"
        # One byte more than the limit, whatever size the file had a moment ago: it may still grow.
        chunks, wanted = [], REPORT_SIZE_LIMIT + 1
        while wanted > 0:
            chunk = os.read(descriptor, min(wanted, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            wanted -= len(chunk)
    except OSError as exc:
        return None, f"it cannot be read ({exc.strerror or type(exc).__name__})"
    finally:
        os.close(descriptor)
    if wanted <= 0:
        return None, f"it is larger than {REPORT_SIZE_LIMIT} bytes"
    try:
        report = yaml.safe_load(b"".join(chunks))
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        # RecursionError: nested deeper than the parser goes, which no report of the framework is.
        return None, f"it is not YAML ({type(exc).__name__})"
    if not isinstance(report, dict):
        return None, "it does not hold a mapping"
    return report, None


def _roofline_problem(roofline, rounds=None) -> str | None:
    """Why a report's roofline record cannot be scored against; None for a usable record.

    A usable record is a valid one that names exactly the cases the report's timing rounds timed
    (``_paired_times``). A report without rounds measured nothing, and rounds the evaluator would
    not write are refused by ``roofline_progress``: neither is judged here.
    """
    if roofline is None:
        return "the report holds no roofline"
    from .task_spec import validate_roofline
    try:
        validate_roofline(roofline, "roofline")
    except ValueError as exc:
        return str(exc)
    if isinstance(rounds, dict):
        try:
            _paired_times(rounds, roofline["cases"])
        except RooflineCaseMismatch as exc:
            return str(exc)
        except (TypeError, ValueError):
            pass
    return None


def scored_roofline_version(result_data: dict) -> str | None:
    """The version of the roofline a report is scored against; None where it holds no usable one.

    A report whose roofline the scorer refuses scores 0 with a framework error
    (``task_result_scoring``): no build of the numbers stands behind that score, whatever version
    the damaged record still names.
    """
    roofline = result_data.get('roofline')
    if not isinstance(roofline, dict) or _roofline_problem(roofline, result_data.get('interleaved_rounds')) is not None:
        return None
    version = roofline.get('version')
    return version if isinstance(version, str) and version else None


def task_result_scoring(workspace_path: str) -> float:
    """
    Read task_result.yaml from workspace, calculate score, and append it to the file.

    The method follows what the report records, not what it still holds: a report that names
    ``roofline_progress`` as its ``score_method``, or holds a roofline, is scored by progress or
    not at all. Without a usable roofline record it scores 0 with a ``framework_error`` and keeps
    the method, so a report that lost or damaged its roofline never gets the speedup score instead.
    A roofline that no longer names exactly the cases the report's rounds timed is such a record.

    Args:
        workspace_path: Path to the workspace directory containing task_result.yaml

    Returns:
        float: Calculated score

    Raises:
        FileNotFoundError: If task_result.yaml doesn't exist, or what is at its path is not a
            usable report (``read_report``): a link, a pipe, an oversized file, no YAML mapping.
            Nothing is scored or written then.
        KeyError: If required fields are missing from the YAML
    """
    workspace = Path(workspace_path)
    result_file = workspace / "task_result.yaml"

    # Read the YAML file as one the agent may have left: never through a link, never waiting on a pipe.
    result_data, unusable = read_report(result_file)
    if result_data is None:
        if unusable is None:
            raise FileNotFoundError(f"task_result.yaml not found in {workspace_path}")
        logging.getLogger(__name__).warning("No usable task_result.yaml in %s: %s", workspace_path, unusable)
        raise FileNotFoundError(f"No usable task_result.yaml in {workspace_path}: {unusable}")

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
    if roofline is None and result_data.get('score_method') != ROOFLINE_PROGRESS:
        # No roofline and no record of one (a serving task, a kernel task that ships none, another
        # GPU architecture, or a report from before tasks had rooflines): the speedup score.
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
        problem = _roofline_problem(roofline, result_data.get('interleaved_rounds'))
        if problem is not None:
            # Fail closed. The report is scored against a roofline it does not hold in a usable
            # form (the evaluator could not read it, or the report was cut or changed since): the
            # speedup formula is not a substitute, whatever speedup the report states. Nor is a
            # progress score over the cases that a cut record still names.
            result_data['framework_error'] = result_data.get('framework_error') or (
                f"The report is scored by roofline progress and holds no usable roofline ({problem}); "
                "it scores 0 and is not scored by speedup instead")
        elif pass_compilation and pass_correctness and resolve_speedup_ratio(
                speedup_ratio=speedup_ratio, benchmark_method_consistent=benchmark_method_consistent) > 0:
            try:
                detail = roofline_progress(
                    result_data.get('interleaved_rounds'), roofline, result_data.get('case_weights'),
                    blank_start=result_data.get('candidate_initial_state') == 'unimplemented')
                calculated_score = detail.pop('score')
            except ValueError as exc:
                detail = {'error': str(exc)}
            except (ArithmeticError, KeyError, TypeError) as exc:
                # Rounds or case weights that are not what the evaluator writes: no score from them.
                calculated_score, detail = 0.0, {'error': f"{type(exc).__name__}: {exc}"}
        result_data['score_method'] = ROOFLINE_PROGRESS
        if detail is None:
            result_data.pop('roofline_score', None)
        else:
            result_data['roofline_score'] = detail

    # Add score to the data
    result_data['score'] = calculated_score

    # Write back as a new file: never through a link at the report's path (publish_report).
    publish_report(result_file, yaml.dump(result_data, default_flow_style=False, sort_keys=False))

    return calculated_score
