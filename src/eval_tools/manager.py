"""Policy-aware orchestration for registered evaluation tools."""

from __future__ import annotations

from dataclasses import replace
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
    BASELINE_PLACE,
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
from .task_profile import resolve_task_profile


BASELINE_ALSO_FOUND = "baseline_also_found"
# Findings listed per side in a baseline check record.
_LISTED_FINDINGS = 16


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


def _finding_pattern(finding: Any) -> tuple[str, str] | None:
    """A finding's kind and ``BASELINE_PATTERN``, or ``None`` for one that names no instructions."""
    pattern = (finding.metadata or {}).get(BASELINE_PATTERN)
    return (finding.kind, str(pattern)) if pattern else None


def _finding_unit(finding: Any) -> tuple:
    """One finding of a side: its signature in its code object.

    Reports of one site in one code object are one finding however often a
    tool repeats them (another launch, another workgroup). The same site in
    two code objects is two.
    """
    return (*_finding_signature(finding), (finding.metadata or {}).get(BASELINE_OBJECT))


def _finding_place(finding: Any) -> tuple:
    """The instructions a finding lies between, in its kernel and code object (``BASELINE_PLACE``, or its site)."""
    kind, kernel, site = _finding_signature(finding)
    metadata = finding.metadata or {}
    place = metadata.get(BASELINE_PLACE)
    return kernel, metadata.get(BASELINE_OBJECT), (str(place),) if place else site


def _moved_findings(candidate: tuple, baseline: tuple) -> tuple | None:
    """The candidate findings the baseline has elsewhere in its code, or ``None`` when it lacks one.

    Each side's findings are counted once per site and code object. Every
    candidate finding needs a baseline finding of its own:

    - One with the same kind, kernel and site (and, where both name their
      instructions, the same pattern). A baseline finding excuses one
      candidate finding, so the same site in two candidate code objects needs
      it in two baseline code objects.
    - Failing that, because the candidate's code is laid out differently
      (other offsets and registers, a renamed kernel), one of the same kind
      and pattern that no candidate finding matched at its site. The
      candidate may also not have more places of that pattern (pairs of
      instructions) than the baseline. A finding without a pattern is not
      excused this way, and a baseline finding marked
      ``BASELINE_EXCUSABLE: False`` (an incomplete list) excuses none.

    A finding with neither kernel, location nor pattern (a page fault, a CSAN
    race) matches a baseline finding of the same kind. A candidate finding
    its tool marks ``BASELINE_EXCUSABLE: False`` (its location does not name
    the defect) is never excused.
    """
    kinds = {item.kind for item in baseline}
    free: dict[tuple, dict[tuple, Any]] = {}
    for item in baseline:
        free.setdefault(_finding_signature(item), {}).setdefault(_finding_unit(item), item)
    units: dict[tuple, Any] = {}
    for item in candidate:
        if (item.metadata or {}).get(BASELINE_EXCUSABLE) is False:
            return None
        units.setdefault(_finding_unit(item), item)
    moved = []
    for item in units.values():
        signature = _finding_signature(item)
        kind, kernel, site = signature
        pattern = _finding_pattern(item)
        if kernel is None and not site and pattern is None:
            if kind not in kinds:
                return None
            continue
        same = free.get(signature, {})
        match = next((unit for unit, found in same.items()
                      if pattern is None or _finding_pattern(found) in (None, pattern)), None)
        if match is not None:
            del same[match]
        elif pattern is None:
            return None
        else:
            moved.append(item)

    def complete(group: tuple, items) -> list:
        return [item for item in items
                if _finding_pattern(item) == group and (item.metadata or {}).get(BASELINE_EXCUSABLE) is not False]

    left = [item for same in free.values() for item in same.values()]
    for group in {_finding_pattern(item) for item in moved}:
        # Each moved finding takes a baseline finding of the pattern that no
        # candidate finding matched at its site.
        if len(complete(group, moved)) > len(complete(group, left)):
            return None
        # Several witnesses between one pair of baseline instructions do not
        # pay for a conflict between another pair.
        if len({_finding_place(item) for item in complete(group, candidate)}) \
                > len({_finding_place(item) for item in complete(group, baseline)}):
            return None
    return tuple(moved)


def _baseline_reports_every(candidate: tuple, baseline: tuple) -> bool:
    """Whether every candidate finding is also one of the baseline's (see ``_moved_findings``)."""
    return _moved_findings(candidate, baseline) is not None


def _finding_identity(finding: Any) -> dict[str, Any]:
    """A finding's kind, kernel, locations and pattern, as recorded in a baseline check."""
    identity: dict[str, Any] = {"kind": finding.kind}
    kernel = (finding.metadata or {}).get("kernel")
    if kernel:
        identity["kernel"] = str(kernel)
    if finding.locations:
        identity["locations"] = list(finding.locations)
    pattern = (finding.metadata or {}).get(BASELINE_PATTERN)
    if pattern:
        identity["pattern"] = str(pattern)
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


def _fail_closed_on_truncated_output(result: ToolRunResult) -> ToolRunResult:
    """Prevent a bounded log prefix from being accepted as clean evidence.

    A finding seen in the retained prefix remains valid.  By contrast, a clean
    parser result is only meaningful when both streams were observed in full;
    a sanitizer report may have appeared after the worker's byte limit.
    """

    if result.finding != FindingStatus.CLEAN or result.execution_record is None:
        return result
    runtime_execution = result.execution_record.metadata.get("execution")
    if not isinstance(runtime_execution, Mapping):
        return result
    truncated_streams = tuple(
        name
        for name in ("stdout", "stderr")
        if isinstance(runtime_execution.get(name), Mapping)
        and runtime_execution[name].get("truncated") is True
    )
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
            ):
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
        """Rerun a gate tool on the task's baseline after a candidate finding.

        A finding the baseline shares (same kind, kernel and site, or the same
        kind between the same instructions where the code moved) is a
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
        try:
            invocation = replace(
                plugin.build_invocation(baseline_context),
                timeout_s=tool_plan.timeout_s,
                artifact_dir=str(artifact_dir),
            )
            execution = self.runtime_client.execute(invocation, baseline_context)
            baseline = plugin.parse(baseline_context, execution)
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
        metadata = {**dict(result.metadata), "baseline_check": check}
        # Shared means the baseline reports every candidate finding: in the same
        # kernel at the same site, or, where the candidate's code moved, of the
        # same kind between the same instructions and no more of them. A race
        # or out-of-bounds access of another kind, or between other
        # instructions, is not excused by an older one.
        if baseline is not None and baseline.finding == FindingStatus.FOUND:
            check["kinds"] = sorted({item.kind for item in baseline.findings})
            check["findings"] = [_finding_identity(item) for item in baseline.findings[:_LISTED_FINDINGS]]
            moved = _moved_findings(result.findings, baseline.findings)
            if moved is not None:
                metadata[BASELINE_ALSO_FOUND] = True
                # The candidate findings this excuses, so a report shows them,
                # and how many of them matched by pattern, not at the same site.
                check["excused"] = [_finding_identity(item) for item in result.findings[:_LISTED_FINDINGS]]
                if moved:
                    check["excused_by_pattern"] = len(moved)
        return replace(result, metadata=metadata)

    # ``execute`` reads naturally at evaluator integration sites and remains an
    # alias rather than a second orchestration implementation.
    execute = evaluate


ToolManager = EvalToolManager


__all__ = ["BASELINE_ALSO_FOUND", "EvalToolManager", "ToolManager", "evaluate_policy"]
