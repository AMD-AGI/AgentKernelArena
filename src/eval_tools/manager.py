"""Policy-aware orchestration for registered evaluation tools."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import uuid
from typing import Any, Mapping

from .config import EvalToolsConfig, RUNTIME_OPTION_KEYS, build_evaluation_plan
from .contracts import (
    BASELINE_EXCUSABLE,
    BASELINE_OBJECT,
    BASELINE_PATTERN,
    BASELINE_SITE,
    CapabilityCheck,
    CapabilityState,
    EvaluationPlan,
    EvaluationPolicy,
    EvaluationReport,
    ExecutionRecord,
    ExecutionStatus,
    FindingStatus,
    PolicyDecision,
    RuntimeClient,
    SourceEvidence,
    TaskProfile,
    ToolCapability,
    ToolContext,
    ToolEvaluation,
    ToolInvocation,
    ToolRole,
    ToolRunResult,
)
from .registry import ToolRegistry
from .task_declarations import is_v3_task
from .task_profile import resolve_task_profile


BASELINE_ALSO_FOUND = "baseline_also_found"
# Findings listed per side in a baseline check record.
_LISTED_FINDINGS = 16
# Code objects of the baseline run listed in a baseline check record.
_LISTED_OBJECTS = 64


def _finding_signature(finding: Any) -> tuple[str, str | None, tuple[str, ...]]:
    """What a finding is matched on at the same place in the code: kind, kernel and site.

    The site is the finding's ``BASELINE_SITE`` when its tool sets one (a
    location that also says in which workgroup a race was first seen differs
    between two runs of one code object), and its locations otherwise.
    """
    metadata = finding.metadata or {}
    kernel = metadata.get("kernel")
    site = metadata.get(BASELINE_SITE)
    return finding.kind, str(kernel) if kernel else None, (str(site),) if site else tuple(finding.locations)


@dataclass(frozen=True)
class _Unit:
    """One finding of a side: the reports of one site in one kernel and code object.

    A tool repeats a report (another launch, another workgroup, another byte
    between the same instructions); the same site in two code objects is two
    findings.

    - ``pattern``: the reports' ``BASELINE_PATTERN``; ``None`` when none
      names its instructions.
    - ``conflicted``: two reports name different instructions. Such a
      finding matches nothing.
    - ``bare``: the site is a ``BASELINE_SITE`` (a place in the code object).
      Without a pattern it says nothing about the code there.
    - ``complete``: no report is marked ``BASELINE_EXCUSABLE: False``.
    - ``finding``: one of the reports, the same whatever their order.
    """

    kind: str
    kernel: str | None
    site: tuple[str, ...]
    code_object: str | None
    pattern: str | None
    conflicted: bool
    bare: bool
    complete: bool
    finding: Any


def _units(findings: tuple) -> list[_Unit]:
    """``findings`` as units, in an order that does not depend on the order of the reports."""
    merged: dict[tuple, list] = {}
    for item in findings:
        code_object = (item.metadata or {}).get(BASELINE_OBJECT)
        merged.setdefault((*_finding_signature(item), str(code_object) if code_object else None), []).append(item)
    units = []
    for key, reports in sorted(merged.items(), key=lambda pair: repr(pair[0])):
        described = [item.metadata or {} for item in reports]
        patterns = {str(metadata[BASELINE_PATTERN]) for metadata in described if metadata.get(BASELINE_PATTERN)}
        units.append(_Unit(
            *key,
            pattern=next(iter(patterns)) if len(patterns) == 1 else None,
            conflicted=len(patterns) > 1,
            bare=any(metadata.get(BASELINE_SITE) for metadata in described),
            complete=all(metadata.get(BASELINE_EXCUSABLE) is not False for metadata in described),
            finding=min(reports, key=lambda item: (tuple(item.locations), str(item.message))),
        ))
    return units


def _same_code(candidate: _Unit, baseline: _Unit) -> bool:
    return candidate.code_object is not None and candidate.code_object == baseline.code_object


def _at_its_site(candidate: _Unit, baseline: _Unit, retained: frozenset[str]) -> bool:
    """The baseline finding at the candidate finding's own site: same kind, kernel and site.

    In the same code object the instructions at a site are the same, whether
    or not both reports name them. A finding in a code object the baseline
    ran too (``retained``) is the baseline's only in that code object, and a
    baseline finding from an incomplete list stands only in its own: where
    the tool names no code object, such a finding excuses nothing. In
    code the baseline did not run, other instructions can lie at the same
    offsets: both findings then name their instructions and the names agree,
    or neither does and the site is not a bare place in a code object but
    describes the defect itself (the position a Volta run stopped at with
    what it did there, a TileLens location).
    """
    if candidate.conflicted or baseline.conflicted:
        return False
    if (candidate.kind, candidate.kernel, candidate.site) != (baseline.kind, baseline.kernel, baseline.site):
        return False
    if _same_code(candidate, baseline):
        return candidate.pattern is None or baseline.pattern is None or candidate.pattern == baseline.pattern
    if candidate.code_object in retained:
        return False
    if not baseline.complete:
        return False
    if candidate.pattern is not None and baseline.pattern is not None:
        return candidate.pattern == baseline.pattern
    return candidate.pattern is None and baseline.pattern is None and not (candidate.bare or baseline.bare)


def _moved(candidate: _Unit, baseline: _Unit, retained: frozenset[str]) -> bool:
    """The baseline finding elsewhere in changed code: same kind, kernel and pattern, in code the baseline did not run.

    A baseline finding from an incomplete list stands only where it is. In a
    code object the baseline ran too (``retained``) nothing moved, so a
    finding there is the baseline's only at its site. The kernel's name is
    the one thing that ties changed code to the baseline's: a finding in a
    kernel of another name is not the baseline's kernel laid out differently.
    """
    if candidate.conflicted or baseline.conflicted or candidate.pattern is None or not baseline.complete:
        return False
    if (candidate.kind, candidate.kernel, candidate.pattern) != (baseline.kind, baseline.kernel, baseline.pattern):
        return False
    return candidate.code_object is None or candidate.code_object not in retained


def _placeless(unit: _Unit) -> bool:
    """A finding with neither kernel, site nor pattern (a page fault): only its kind says what it is."""
    return unit.kernel is None and not unit.site and unit.pattern is None


def _of_its_kind(candidate: _Unit, baseline: _Unit) -> bool:
    """For a finding with neither kernel, site nor pattern (a page fault): a baseline finding of the same kind.

    Not one from an incomplete list or a report that could not be read whole:
    it has no site to stand at.
    """
    return (_placeless(candidate) and not candidate.conflicted and baseline.complete
            and candidate.kind == baseline.kind)


def _matching(edges: list[list[int]], owner: dict[int, int]) -> dict[int, int]:
    """Grow ``owner`` (baseline unit -> candidate unit) to a maximum matching along ``edges``.

    ``edges[i]`` lists the baseline units candidate unit ``i`` may take. Each
    unmatched candidate unit looks for a free baseline unit, moving matched
    ones to another of theirs where that frees one (an augmenting path). A
    unit that is matched stays matched, and the number matched at the end is
    the largest possible, whichever unit is tried first.
    """
    held = {candidate: baseline for baseline, candidate in owner.items()}
    for start in range(len(edges)):
        if start in held:
            continue
        reached: dict[int, int] = {}   # baseline unit -> the candidate unit that reached it
        queue, tried, free = [start], {start}, None
        while queue and free is None:
            candidate = queue.pop(0)
            for baseline in edges[candidate]:
                if baseline in reached:
                    continue
                reached[baseline] = candidate
                if baseline not in owner:
                    free = baseline
                    break
                if owner[baseline] not in tried:
                    tried.add(owner[baseline])
                    queue.append(owner[baseline])
        while free is not None:
            candidate = reached[free]
            owner[free], held[candidate], free = candidate, free, held.get(candidate)
    return owner


@dataclass(frozen=True)
class _Comparison:
    """A candidate's findings against its baseline's.

    - ``assigned``: how each candidate finding is one of the baseline's
      (``site``, ``pattern`` or ``kind``), or ``None`` when one is not.
    - ``unexcused``: the candidate findings one largest assignment leaves
      without a baseline finding, each with the reason.
    - ``retained``: the code objects the baseline run had.
    """

    assigned: list[tuple[_Unit, str]] | None
    unexcused: list[tuple[_Unit, str]]
    retained: frozenset[str]


# Why a candidate finding has no baseline finding, as recorded in a baseline check.
NOT_EXCUSABLE = "not_excusable"                       # its tool marks it: its location does not name the defect
REPORTS_DISAGREE = "reports_disagree"                 # reports of its site name different instructions
BASELINE_HAS_FEWER = "baseline_has_fewer"             # the baseline findings it could take are all taken
IN_BASELINE_CODE_OBJECT = "in_baseline_code_object"   # code the baseline ran: none at this site there
NO_BASELINE_FINDING = "no_baseline_finding"           # none of its kind, kernel and site or pattern


def _compare(candidate: tuple, baseline: tuple, baseline_objects: tuple = ()) -> _Comparison:
    """Compare a candidate's findings with its baseline's.

    Every candidate finding needs a baseline finding of its own; a baseline
    finding excuses one. The baseline finding is

    - the one at the same kind, kernel and site (``_at_its_site``); or
    - because the candidate's code is laid out differently (other offsets
      and registers), one of the same kind, kernel and pattern, for a
      finding in a code object the baseline did not run (``_moved``); or
    - for a finding with neither kernel, site nor pattern (a page fault, a
      CSAN race), one of the same kind.

    A finding in a code object the baseline ran too is the baseline's only
    in that code object, where nothing moved: ``baseline_objects`` are the
    code objects of the baseline run's capture inventory (loaded or
    launched, with or without a finding), next to those of its findings.

    Whether every finding can have one is decided by a maximum matching, so
    it does not depend on the order of the reports. The search tries the
    same site first; which of several possible baseline findings a finding
    is recorded with (and so ``site`` or ``pattern``) is that search's
    choice, not part of the verdict; a finding with neither kernel, site
    nor pattern is recorded as ``kind``. A candidate finding its tool marks
    ``BASELINE_EXCUSABLE: False`` (its location does not name the defect, or
    its list is incomplete) is never excused.
    """
    ours, theirs = _units(candidate), _units(baseline)
    retained = frozenset(str(item) for item in baseline_objects if item) | frozenset(
        unit.code_object for unit in theirs if unit.code_object)
    # A marked finding takes no baseline finding. The others are still
    # matched, so the record names every finding left over, not only the
    # marked ones.
    here = [[index for index, other in enumerate(theirs) if unit.complete and _at_its_site(unit, other, retained)]
            for unit in ours]
    elsewhere = [[index for index, other in enumerate(theirs)
                  if unit.complete and index not in here[position]
                  and (_moved(unit, other, retained) or _of_its_kind(unit, other))]
                 for position, unit in enumerate(ours)]
    edges = [first + second for first, second in zip(here, elsewhere)]
    owner = _matching(edges, _matching(here, {}))
    taken = {position: index for index, position in owner.items()}
    if len(owner) < len(ours):
        return _Comparison(None, [
            (unit, NOT_EXCUSABLE if not unit.complete else REPORTS_DISAGREE if unit.conflicted
             else BASELINE_HAS_FEWER if edges[position]
             else IN_BASELINE_CODE_OBJECT if unit.code_object in retained else NO_BASELINE_FINDING)
            for position, unit in enumerate(ours) if position not in taken], retained)
    return _Comparison(
        [(unit, "kind" if _placeless(unit) else "site" if taken[position] in here[position] else "pattern")
         for position, unit in enumerate(ours)], [], retained)


def _assignment(candidate: tuple, baseline: tuple, baseline_objects: tuple = ()) -> list[tuple[_Unit, str]] | None:
    """How each candidate finding is one of the baseline's (``site``, ``pattern`` or ``kind``), or ``None``."""
    return _compare(candidate, baseline, baseline_objects).assigned


def _moved_findings(candidate: tuple, baseline: tuple, baseline_objects: tuple = ()) -> tuple | None:
    """The candidate findings the baseline has elsewhere in its code, or ``None`` when it lacks one."""
    assigned = _assignment(candidate, baseline, baseline_objects)
    return None if assigned is None else tuple(unit.finding for unit, how in assigned if how == "pattern")


def _baseline_reports_every(candidate: tuple, baseline: tuple, baseline_objects: tuple = ()) -> bool:
    """Whether every candidate finding is also one of the baseline's (see ``_assignment``)."""
    return _assignment(candidate, baseline, baseline_objects) is not None


def _unit_identity(unit: _Unit) -> dict[str, Any]:
    """A finding as recorded in a baseline check: what the comparison matched on."""
    identity: dict[str, Any] = {"kind": unit.kind}
    if unit.kernel:
        identity["kernel"] = unit.kernel
    if unit.finding.locations:
        identity["locations"] = list(unit.finding.locations)
    if unit.site and unit.site != tuple(unit.finding.locations):
        identity["site"] = unit.site[0]
    if unit.pattern:
        identity["pattern"] = unit.pattern
    if unit.code_object:
        identity["code_object"] = unit.code_object
    if unit.conflicted:
        identity["conflicted"] = True
    if not unit.complete:
        identity["complete"] = False
    return identity


def evaluate_policy(
    policy: EvaluationPolicy,
    evaluations: tuple[ToolEvaluation, ...],
    roles: Mapping[str, ToolRole] | None = None,
) -> PolicyDecision:
    """Resolve whether performance may proceed.

    ``advisory`` never blocks and ``required`` blocks on anything but a
    completed clean result. ``gated`` blocks only on a ``gate`` tool's
    definite finding that the task's own baseline does not share; an
    unverified gate (unsupported path, tool error, timeout, inconclusive
    output) and every ``signal`` tool are recorded without blocking.
    """

    reasons: list[str] = []
    blocking: list[str] = []
    for evaluation in evaluations:
        result = evaluation.result
        if (
            policy == EvaluationPolicy.GATED
            and (roles or {}).get(evaluation.capability.tool, ToolRole.GATE) == ToolRole.GATE
            and evaluation.capability.ready
            and result is not None
            and result.finding == FindingStatus.FOUND
            and not result.metadata.get(BASELINE_ALSO_FOUND)
        ):
            blocking.append(f"{evaluation.capability.tool}:finding:found")
        capability = evaluation.capability
        assert capability.effective is not None
        if capability.effective.state == CapabilityState.NOT_APPLICABLE:
            continue
        if not capability.ready:
            reasons.append(
                f"{capability.tool}:capability:{capability.effective.state.value}"
            )
            continue
        result = evaluation.result
        if result is None:
            reasons.append(f"{capability.tool}:missing_result")
            continue
        if result.execution != ExecutionStatus.COMPLETED:
            reasons.append(f"{capability.tool}:execution:{result.execution.value}")
        if result.finding != FindingStatus.CLEAN:
            reasons.append(f"{capability.tool}:finding:{result.finding.value}")

    satisfied = not reasons
    if policy == EvaluationPolicy.ADVISORY:
        allowed = True
    elif policy == EvaluationPolicy.GATED:
        allowed = not blocking
    else:
        allowed = satisfied
    return PolicyDecision(
        policy=policy,
        allowed=allowed,
        policy_satisfied=satisfied,
        reasons=tuple(reasons),
        blocking=tuple(blocking),
    )


def _source_evidence(
    original_evidence: SourceEvidence | Mapping[str, Any] | None,
    *,
    original_root: str | Path | None,
    original_fingerprint: str | None,
    candidate_fingerprint: str | None,
) -> SourceEvidence:
    base = SourceEvidence.from_value(original_evidence)
    metadata = dict(base.metadata)
    scoring_runtime_ref = os.environ.get("AKA_SCORING_IMAGE_RUNTIME_REF")
    if scoring_runtime_ref:
        metadata["scoring_runtime"] = {
            "image_id": scoring_runtime_ref,
            "reference": os.environ.get("AKA_SCORING_IMAGE_REFERENCE"),
        }
    return SourceEvidence(
        original_root=(str(original_root) if original_root is not None else base.original_root),
        original_fingerprint=original_fingerprint or base.original_fingerprint,
        candidate_fingerprint=candidate_fingerprint or base.candidate_fingerprint,
        metadata=metadata,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _with_option_artifact_evidence(
    evidence: SourceEvidence,
    *,
    config: EvalToolsConfig,
    workspace: Path,
) -> SourceEvidence:
    """Bind pre-existing replay inputs to the plan fingerprint.

    Replay capsules and native code objects may be generated after the
    optimization agent has run, so their content is not necessarily present in
    the pre-agent submission snapshot. Hash them here so the exact analysis
    artifact participates in the plan fingerprint. Invalid/missing paths are
    recorded rather than raised so capability assessment can produce the
    normal fail-closed adapter reason.
    """

    records: dict[str, Any] = {}
    workspace = workspace.resolve(strict=False)
    for tool in config.tools:
        tool_records: dict[str, Any] = {}
        for option_name in ("capsule", "code_object"):
            raw = tool.options.get(option_name)
            if not raw:
                continue
            record: dict[str, Any] = {"configured_path": str(raw)}
            candidate = Path(str(raw))
            if not candidate.is_absolute():
                candidate = workspace / candidate
            candidate = candidate.resolve(strict=False)
            try:
                relative = candidate.relative_to(workspace)
            except ValueError:
                record["status"] = "outside_workspace"
            else:
                record["workspace_relative_path"] = relative.as_posix()
                if candidate.is_file():
                    record.update(
                        status="captured",
                        sha256=_sha256_file(candidate),
                        size=candidate.stat().st_size,
                    )
                else:
                    record["status"] = "missing"
            tool_records[option_name] = record
        if tool_records:
            records[tool.name] = tool_records
    if not records:
        return evidence
    metadata = dict(evidence.metadata)
    metadata["option_artifacts"] = records
    return SourceEvidence(
        original_root=evidence.original_root,
        original_fingerprint=evidence.original_fingerprint,
        candidate_fingerprint=evidence.candidate_fingerprint,
        metadata=metadata,
    )


def _exception_result(
    tool: str,
    message: str,
    *,
    execution_record: ExecutionRecord | None = None,
) -> ToolRunResult:
    return ToolRunResult(
        tool=tool,
        execution=(
            execution_record.status
            if execution_record is not None
            else ExecutionStatus.TOOL_ERROR
        ),
        finding=FindingStatus.INCONCLUSIVE,
        summary=message,
        execution_record=execution_record,
        metadata={"manager_error": message},
    )


def _truncated_streams(record: Any) -> tuple[str, ...]:
    """The output streams of a tool run that the worker cut at its byte limit."""

    runtime_execution = record.metadata.get("execution") if record is not None else None
    if not isinstance(runtime_execution, Mapping):
        return ()
    return tuple(
        name
        for name in ("stdout", "stderr")
        if isinstance(runtime_execution.get(name), Mapping)
        and runtime_execution[name].get("truncated") is True
    )


def _fail_closed_on_truncated_output(result: ToolRunResult) -> ToolRunResult:
    """Prevent a bounded log prefix from being accepted as clean evidence.

    A finding seen in the retained prefix remains valid.  By contrast, a clean
    parser result is only meaningful when both streams were observed in full;
    a sanitizer report may have appeared after the worker's byte limit.
    """

    if result.finding != FindingStatus.CLEAN:
        return result
    truncated_streams = _truncated_streams(result.execution_record)
    if not truncated_streams:
        return result
    metadata = dict(result.metadata)
    metadata.update(
        reason_code="OUTPUT_TRUNCATED",
        truncated_streams=list(truncated_streams),
    )
    return replace(
        result,
        finding=FindingStatus.INCONCLUSIVE,
        summary=(
            "sanitizer output was truncated; absence of a finding cannot be trusted "
            f"({', '.join(truncated_streams)})"
        ),
        metadata=metadata,
    )


class EvalToolManager:
    """Run tool plugins using an injected runtime transport.

    The manager never imports Docker or mutates the parent process environment.
    A local test client, Unix-socket sidecar client, or future remote worker can
    implement the same :class:`RuntimeClient` protocol.
    """

    def __init__(self, registry: ToolRegistry, runtime_client: RuntimeClient) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        for method in ("probe", "execute"):
            if not callable(getattr(runtime_client, method, None)):
                raise TypeError(f"runtime_client must provide callable {method}()")
        self.registry = registry
        self.runtime_client = runtime_client

    def build_plan(
        self,
        *,
        config: EvalToolsConfig | Mapping[str, Any],
        task_config: Mapping[str, Any],
        profile: TaskProfile | None = None,
        source_evidence: SourceEvidence | Mapping[str, Any] | None = None,
    ) -> EvaluationPlan:
        parsed = config if isinstance(config, EvalToolsConfig) else EvalToolsConfig.from_mapping(config)
        resolved_profile = profile or resolve_task_profile(task_config)
        versions = self.registry.versions(list(parsed.enabled))
        return build_evaluation_plan(
            config=parsed,
            profile=resolved_profile,
            plugin_versions=versions,
            source_evidence=source_evidence,
        )

    def evaluate(
        self,
        *,
        workspace: str | Path,
        task_config: Mapping[str, Any],
        config: EvalToolsConfig | Mapping[str, Any],
        profile: TaskProfile | None = None,
        gpu_arch: str | None = None,
        artifact_root: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        original_evidence: SourceEvidence | Mapping[str, Any] | None = None,
        original_root: str | Path | None = None,
        original_fingerprint: str | None = None,
        candidate_fingerprint: str | None = None,
    ) -> EvaluationReport:
        parsed = config if isinstance(config, EvalToolsConfig) else EvalToolsConfig.from_mapping(config)
        resolved_profile = profile or resolve_task_profile(task_config)
        workspace_path = Path(workspace).absolute()
        evidence = _source_evidence(
            original_evidence,
            original_root=original_root,
            original_fingerprint=original_fingerprint,
            candidate_fingerprint=candidate_fingerprint,
        )
        evidence = _with_option_artifact_evidence(
            evidence,
            config=parsed,
            workspace=workspace_path,
        )
        plan = self.build_plan(
            config=parsed,
            task_config=task_config,
            profile=resolved_profile,
            source_evidence=evidence,
        )

        root = Path(artifact_root).absolute() if artifact_root else workspace_path / "tool_reports"
        evaluations: list[ToolEvaluation] = []

        for tool_plan in plan.tools:
            plugin = self.registry.get(tool_plan.tool)
            artifact_dir = (
                root
                / tool_plan.tool
                / plan.fingerprint
                / uuid.uuid4().hex
            )
            # Every execution receives a never-before-used directory. A command
            # that fails to emit current evidence therefore cannot inherit an
            # attestation, race report, cache entry, or log from an older run.
            artifact_dir.mkdir(parents=True, exist_ok=False)
            context = ToolContext(
                workspace=str(workspace_path),
                task_config=task_config,
                profile=resolved_profile,
                artifact_dir=str(artifact_dir),
                gpu_arch=gpu_arch,
                runtime_ref=tool_plan.runtime_ref,
                env=env or {},
                # The plan's deadline, so an adapter can bound its own steps
                # inside it (the invocation's timeout is set from it below).
                options={**dict(tool_plan.options), "timeout_s": tool_plan.timeout_s},
                source_evidence=evidence,
            )

            try:
                runtime = self.runtime_client.probe(tool_plan.tool, context)
                if not isinstance(runtime, CapabilityCheck):
                    raise TypeError(
                        f"runtime probe returned {type(runtime).__name__}, expected CapabilityCheck"
                    )
            except Exception as exc:  # runtime unavailability is reportable, not fatal
                runtime = CapabilityCheck.blocked(
                    CapabilityState.UNAVAILABLE_RUNTIME,
                    "RUNTIME_PROBE_ERROR",
                    str(exc),
                )

            # Runtime probes execute inside the tool image and are the authority
            # for container-internal paths (binaries, architecture configs,
            # headers, sanitizer runtimes). Only a narrow allow-list crosses
            # into plugin options so unrelated evidence cannot collide with an
            # adapter option; the selected runtime keys remain authoritative.
            runtime_options = {
                key: value
                for key, value in runtime.evidence.items()
                if key in RUNTIME_OPTION_KEYS.get(tool_plan.tool, frozenset())
            }
            context = replace(
                context,
                options={**dict(context.options), **runtime_options},
            )

            try:
                capability = plugin.assess(context, runtime)
                if not isinstance(capability, ToolCapability):
                    raise TypeError(
                        f"plugin assess returned {type(capability).__name__}, expected ToolCapability"
                    )
                if capability.tool != tool_plan.tool:
                    raise ValueError(
                        f"plugin returned capability for {capability.tool}, expected {tool_plan.tool}"
                    )
            except Exception as exc:
                capability = ToolCapability(
                    tool=tool_plan.tool,
                    engine=CapabilityCheck.blocked(
                        CapabilityState.UNSUPPORTED,
                        "PLUGIN_ASSESS_ERROR",
                        str(exc),
                    ),
                    adapter=CapabilityCheck.ready(),
                    runtime=runtime,
                )

            if not capability.ready:
                evaluations.append(ToolEvaluation(capability=capability))
                continue

            try:
                invocation = plugin.build_invocation(context)
                if not isinstance(invocation, ToolInvocation):
                    raise TypeError(
                        f"plugin invocation is {type(invocation).__name__}, expected ToolInvocation"
                    )
                if invocation.tool != tool_plan.tool:
                    raise ValueError(
                        f"plugin built invocation for {invocation.tool}, expected {tool_plan.tool}"
                    )
                # Run configuration is authoritative for isolation/timeouts and
                # cannot be bypassed accidentally by a plugin default.
                invocation = replace(
                    invocation,
                    timeout_s=tool_plan.timeout_s,
                    artifact_dir=str(artifact_dir),
                )
            except Exception as exc:
                evaluations.append(
                    ToolEvaluation(
                        capability=capability,
                        result=_exception_result(
                            tool_plan.tool, f"failed to build invocation: {exc}"
                        ),
                    )
                )
                continue

            try:
                execution = self.runtime_client.execute(invocation, context)
                if not isinstance(execution, ExecutionRecord):
                    raise TypeError(
                        f"runtime returned {type(execution).__name__}, expected ExecutionRecord"
                    )
            except Exception as exc:
                execution = ExecutionRecord(
                    command=invocation.command,
                    returncode=None,
                    stderr=str(exc),
                    metadata={"runtime_execute_error": str(exc)},
                )
                evaluations.append(
                    ToolEvaluation(
                        capability=capability,
                        result=_exception_result(
                            tool_plan.tool,
                            f"runtime execution failed: {exc}",
                            execution_record=execution,
                        ),
                    )
                )
                continue

            try:
                result = plugin.parse(context, execution)
                if not isinstance(result, ToolRunResult):
                    raise TypeError(
                        f"plugin parse returned {type(result).__name__}, expected ToolRunResult"
                    )
                if result.tool != tool_plan.tool:
                    raise ValueError(
                        f"plugin parsed result for {result.tool}, expected {tool_plan.tool}"
                    )
                if result.execution_record is None:
                    result = replace(result, execution_record=execution)
                result = _fail_closed_on_truncated_output(result)
            except Exception as exc:
                result = _exception_result(
                    tool_plan.tool,
                    f"failed to parse tool output: {exc}",
                    execution_record=execution,
                )
            if (
                plan.policy == EvaluationPolicy.GATED
                and tool_plan.role == ToolRole.GATE
                and result.finding == FindingStatus.FOUND
                and plugin.baseline_check
                # Only a schema-v3 task has a baseline to rerun on: its
                # generated runner takes the role. A task that declares its
                # own adapter (a command, a code object, a replay capsule)
                # names one artifact, the candidate's; rerunning the tool on
                # it would find the candidate's own finding again.
                and is_v3_task(context.task_config)
            ):
                cut = _truncated_streams(result.execution_record)
                if cut:
                    # The findings are those of the beginning of its output:
                    # what the rest said is unknown, so they are not compared
                    # with a baseline's and stand.
                    result = replace(result, metadata={**dict(result.metadata), "baseline_check": {
                        "execution": "not_run", "reason": "candidate_output_truncated",
                        "truncated_streams": list(cut)}})
                else:
                    result = self._baseline_check(plugin, tool_plan, context, root, plan.fingerprint, result)
            evaluations.append(ToolEvaluation(capability=capability, result=result))

        frozen_evaluations = tuple(evaluations)
        decision = evaluate_policy(
            plan.policy,
            frozen_evaluations,
            {item.tool: item.role for item in plan.tools},
        )
        return EvaluationReport(
            plan=plan,
            evaluations=frozen_evaluations,
            decision=decision,
        )

    def _baseline_check(
        self,
        plugin: Any,
        tool_plan: Any,
        context: ToolContext,
        root: Path,
        fingerprint: str,
        result: ToolRunResult,
    ) -> ToolRunResult:
        """Rerun a gate tool on a schema-v3 task's baseline after a candidate finding.

        A finding the baseline shares (same kind, kernel and site, or the same
        kind between the same instructions of the kernel where the code moved) is a
        property of the task: its reference implementation does the same. It
        is recorded but does not block the candidate. The baseline run is otherwise identical: same tool,
        runtime, options and timeout, in a fresh artifact directory.
        """

        artifact_dir = root / tool_plan.tool / fingerprint / f"baseline-{uuid.uuid4().hex}"
        artifact_dir.mkdir(parents=True, exist_ok=False)
        baseline_context = replace(
            context,
            artifact_dir=str(artifact_dir),
            options={**dict(context.options), "aka_role": "baseline"},
        )
        cut: tuple[str, ...] = ()
        try:
            invocation = replace(
                plugin.build_invocation(baseline_context),
                timeout_s=tool_plan.timeout_s,
                artifact_dir=str(artifact_dir),
            )
            execution = self.runtime_client.execute(invocation, baseline_context)
            baseline = plugin.parse(baseline_context, execution)
            if baseline.execution_record is None:
                baseline = replace(baseline, execution_record=execution)
            # As for the candidate, a clean verdict from the beginning of an
            # output is no verdict.
            baseline = _fail_closed_on_truncated_output(baseline)
            cut = _truncated_streams(baseline.execution_record)
            check = {
                "execution": baseline.execution.value,
                "finding": baseline.finding.value,
                "findings_count": baseline.findings_count,
                "summary": baseline.summary,
                "artifact_dir": str(artifact_dir),
            }
        except Exception as exc:  # an unrunnable baseline check leaves the finding blocking
            baseline = None
            check = {"execution": "tool_error", "error": f"{type(exc).__name__}: {exc}"[:2000]}
        if cut:
            # Findings from the beginning of the baseline's output do not say
            # what the baseline has: they excuse nothing.
            check["truncated_streams"] = list(cut)
        metadata = {**dict(result.metadata), "baseline_check": check}
        # Shared means every candidate finding has a baseline finding of its
        # own: in the same kernel at the same site, or, where the candidate's
        # code moved, of the same kind between the same instructions. A race
        # or out-of-bounds access of another kind, or between other
        # instructions, is not excused by an older one.
        # A baseline run that gave a verdict is compared, found or clean: a
        # clean one excuses nothing, and the record still names each
        # candidate finding it leaves.
        if baseline is not None and not cut and baseline.finding in (FindingStatus.FOUND, FindingStatus.CLEAN):
            found = baseline.finding == FindingStatus.FOUND
            if found:
                theirs = _units(baseline.findings)
                check["kinds"] = sorted({item.kind for item in baseline.findings})
                # ``findings_count`` counts the tool's reports; the comparison
                # counts each site of a kernel and code object once.
                check["distinct_findings"] = len(theirs)
                check["findings"] = [_unit_identity(unit) for unit in theirs[:_LISTED_FINDINGS]]
            # The code objects the baseline run had (a v3 tool lists its
            # capture inventory): a candidate finding in one of them did not
            # move.
            objects = baseline.metadata.get("code_objects")
            compared = _compare(result.findings, baseline.findings if found else (),
                                tuple(objects) if isinstance(objects, (list, tuple)) else ())
            assigned = compared.assigned if found else None
            # What decided the comparison, so a block can be read from the
            # record: the code objects the baseline run had, and each
            # candidate finding left without a baseline finding with why.
            check["code_objects"] = sorted(compared.retained)[:_LISTED_OBJECTS]
            check["code_objects_count"] = len(compared.retained)
            if compared.unexcused:
                check["unexcused"] = [{**_unit_identity(unit), "reason": reason}
                                      for unit, reason in compared.unexcused[:_LISTED_FINDINGS]]
                check["unexcused_distinct"] = len(compared.unexcused)
            if assigned is not None:
                metadata[BASELINE_ALSO_FOUND] = True
                # The candidate findings this excuses, once each, so a report
                # shows them; one not matched at its own site says how.
                check["excused"] = [{**_unit_identity(unit), **({} if how == "site" else {"matched_by": how})}
                                    for unit, how in assigned[:_LISTED_FINDINGS]]
                check["excused_distinct"] = len(assigned)
                by_pattern = sum(how == "pattern" for _, how in assigned)
                if by_pattern:
                    check["excused_by_pattern"] = by_pattern
        return replace(result, metadata=metadata)

    # ``execute`` reads naturally at evaluator integration sites and remains an
    # alias rather than a second orchestration implementation.
    execute = evaluate


ToolManager = EvalToolManager


__all__ = ["BASELINE_ALSO_FOUND", "EvalToolManager", "ToolManager", "evaluate_policy"]
