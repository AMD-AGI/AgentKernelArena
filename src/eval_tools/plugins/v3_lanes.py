"""Sanitizer lanes that exist only for schema-v3 tasks.

``page_fault_guard``, ``csan`` and ``tilelens`` run the generated workspace
runner's ``sanitize`` action (see ``src/tools/arena_eval/sanitize.py``) in
their own sidecar. Each judges the lane process from its exit status, stderr
and single report together; a clean verdict needs a completed report whose
environment evidence matches what this plugin set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..contracts import (
    BASELINE_EXCUSABLE,
    CapabilityCheck,
    CapabilityState,
    ToolCapability,
    ToolContext,
    ToolInvocation,
    ToolName,
    ToolRunResult,
)
from . import aka_v3
from .base import (
    FINDING,
    INCONCLUSIVE,
    PASS,
    TOOL_ERROR,
    FindingRecord,
    ParseResult,
    blocked_check,
    parsed_to_run_result,
    ready_check,
)


def _v3_engine(context: ToolContext, tool: str, languages: frozenset[str],
               unsupported: Mapping[str, str] | None = None) -> CapabilityCheck:
    unsupported = unsupported or {}
    if not aka_v3.is_v3(context):
        return blocked_check(
            CapabilityState.NOT_APPLICABLE,
            f"{tool}_requires_v3_runner",
            f"{tool} runs the generated schema-v3 workspace runner; this task has none.",
        )
    multi_gpu = aka_v3.multi_gpu_check(context, tool)
    if multi_gpu is not None:
        return multi_gpu
    language = aka_v3.role_language(context)
    if language not in aka_v3.V3_LANGUAGES:
        return blocked_check(
            CapabilityState.UNSUPPORTED,
            f"{tool}_language_unsupported",
            f"{tool} supports {', '.join(sorted(aka_v3.V3_LANGUAGES))}, not {language!r}.",
        )
    if language in unsupported:
        return blocked_check(CapabilityState.UNSUPPORTED, f"{tool}_{language}_unsupported", unsupported[language])
    if language not in languages:
        return blocked_check(
            CapabilityState.NOT_APPLICABLE,
            f"{tool}_language_not_applicable",
            f"{tool} does not apply to {language} kernels.",
        )
    return ready_check(adapter=aka_v3.ADAPTER, language=language)


def _runtime(runtime: CapabilityCheck) -> CapabilityCheck:
    control = runtime.evidence.get("positive_control") if runtime.evidence else None
    if runtime.state == CapabilityState.READY and isinstance(control, dict) and control.get("passed") is False:
        return blocked_check(
            CapabilityState.UNAVAILABLE_RUNTIME,
            "positive_control_failed",
            f"the sidecar's startup control failed: {control.get('detail')}",
            **dict(runtime.evidence),
        )
    return runtime


def _report_or_error(execution, lane: str) -> tuple[dict | None, ParseResult | None]:
    if execution.timed_out:
        return None, ParseResult(TOOL_ERROR, reason_code=f"{lane}_timeout", details=execution.stderr[-4000:])
    report, problem = aka_v3.lane_report(execution.stdout, lane=lane)
    if report is None:
        return None, ParseResult(TOOL_ERROR, reason_code=f"{lane}_{problem}", details=execution.stderr[-4000:])
    return report, None


def _rows(report: dict) -> list[dict]:
    """The report's case rows; anything else in their place is not a row."""
    rows = report.get("cases")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _strings(value) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _failure_text(report: dict) -> str:
    errors = [str(_mapping(row.get("metadata")).get("error", "")) for row in _rows(report)]
    return "\n".join([str(report.get("reason", ""))] + errors)


class _LanePlugin:
    lane = ""
    languages: frozenset[str] = aka_v3.V3_LANGUAGES
    # Languages the tool applies to but cannot check yet, with the reason.
    unsupported_languages: Mapping[str, str] = {}
    timeout_s = 1800
    # The manager may rerun this gate on the baseline after a finding.
    baseline_check = True

    def assess(self, context: ToolContext, runtime: CapabilityCheck) -> ToolCapability:
        engine = _v3_engine(context, self.name, self.languages, self.unsupported_languages)
        adapter = ready_check(adapter=aka_v3.ADAPTER) if engine.state == CapabilityState.READY else ready_check()
        return ToolCapability(self.name, engine, adapter, _runtime(runtime))

    def lane_env(self, context: ToolContext) -> dict[str, str]:
        return {}

    def build_invocation(self, context: ToolContext) -> ToolInvocation:
        return aka_v3.lane_invocation(
            self.name, context, self.lane, env=self.lane_env(context),
            timeout_s=int(context.options.get("timeout_s", self.timeout_s)),
        )

    def judge(self, context: ToolContext, execution) -> ParseResult:
        raise NotImplementedError

    def parse(self, context: ToolContext, execution) -> ToolRunResult:
        parsed = self.judge(context, execution)
        return parsed_to_run_result(self.name, parsed, execution, metadata={"adapter": aka_v3.ADAPTER,
                                                                             "role": aka_v3.role(context)})


class PageFaultGuardPlugin(_LanePlugin):
    """Correctness cases with the caching allocators off.

    With caching on, an access past a tensor's end usually lands silently in a
    neighbouring allocation. Off, it reaches an unmapped page and the GPU
    faults; a result that changes with the allocator also means the role
    reads memory it does not own. Accesses inside an allocation's rounding
    slack, and buffer instructions whose descriptor carries the real size
    (they clamp instead of faulting), are outside this check.
    """

    name = ToolName.PAGE_FAULT_GUARD.value
    version = "1"
    lane = "page_fault_guard"

    def lane_env(self, context: ToolContext) -> dict[str, str]:
        return dict(aka_v3.NO_CACHING)

    def judge(self, context: ToolContext, execution) -> ParseResult:
        fault = aka_v3.fault_excerpt(execution.stderr) or aka_v3.fault_excerpt(execution.stdout)
        try:
            return self._judge(execution, fault)
        except Exception:
            if not fault:
                raise
            # The fault the process printed stands whatever its report holds.
            # A report that cannot be read may say more than the fault, so a
            # baseline's fault does not excuse this one.
            return ParseResult(FINDING, (self._printed_fault(fault, whole=False),), "page_fault_guard_fault",
                               attested=True)

    @staticmethod
    def _printed_fault(fault: str, *, whole: bool) -> FindingRecord:
        return FindingRecord(kind="gpu-memory-fault", message="the GPU faulted on an address outside every "
                             "allocation while the caching allocators were off", raw=fault,
                             metadata={} if whole else {BASELINE_EXCUSABLE: False})

    def _judge(self, execution, fault: str | None) -> ParseResult:
        report, error = _report_or_error(execution, self.lane)
        whole = True
        if error is not None:
            if not fault:
                return error
            # A process that ended at the fault leaves no report: the fault is
            # all it says. A report that is there and cannot be used (a second
            # one, another action's) may say more.
            whole = error.reason_code in (f"{self.lane}_timeout", f"{self.lane}_lane_report_missing")
            report = {}
        failed = bool(report) and report.get("status") != "PASS"
        kind = report.get("failure_kind") if isinstance(report.get("failure_kind"), str) else None
        text = _failure_text(report) if failed else ""
        # A role can fault in one case and return other outputs in another:
        # each is a finding of its own, and a baseline that only faults does
        # not excuse the changed outputs.
        findings = []
        if fault:
            findings.append(self._printed_fault(fault, whole=whole))
        elif failed and aka_v3.FAULT_RE.search(text):
            findings.append(FindingRecord(kind="gpu-memory-fault", message="an illegal device memory access was "
                                          "reported while the caching allocators were off", raw=text[:4000]))
        # A ``mixed`` report is judged by the kinds of its failed cases.
        kinds = (_failed_kinds(report) if kind == "mixed" else {kind}) if failed else set()
        if "input_mutation" in kinds or ("numerical_mismatch" in kinds and _gross_mismatch(report)):
            findings.append(FindingRecord(kind="allocator-sensitive-output", message="outputs that passed "
                                          "correctness changed when the caching allocators were off: the role "
                                          "reads memory it does not own", raw=text[:4000]))
        if findings:
            return ParseResult(FINDING, tuple(findings),
                               "page_fault_guard_fault" if findings[0].kind == "gpu-memory-fault"
                               else "page_fault_guard_allocator_sensitive", attested=True)
        environment = _mapping(_mapping(report.get("metadata")).get("environment"))
        if report.get("status") == "PASS":
            if any(environment.get(key) != value for key, value in aka_v3.NO_CACHING.items()):
                return ParseResult(INCONCLUSIVE, reason_code="page_fault_guard_environment_not_attested")
            return ParseResult(PASS, reason_code="page_fault_guard_clean", attested=True)
        if "numerical_mismatch" in kinds:
            # A small excess over the case's bound is indistinguishable from
            # the task's own run-to-run variation (split-K, atomics).
            return ParseResult(INCONCLUSIVE, reason_code="page_fault_guard_marginal_mismatch",
                               details=text[:4000], attested=True)
        return ParseResult(TOOL_ERROR, reason_code=f"page_fault_guard_{kind or 'failed'}", details=text[:4000])


# Reading memory the role does not own yields values unrelated to the result.
GROSS_BOUND_MULTIPLE = 10.0
GROSS_VIOLATION_FRACTION = 0.01
# The fraction counts only with enough elements: one marginal miss in a
# one-element output (a per-row mean of one row) is a 100% fraction.
GROSS_MIN_ELEMENTS = 8


def _failed_kinds(report: dict) -> set:
    return {row.get("failure_kind") if isinstance(row.get("failure_kind"), str) else None
            for row in _rows(report) if row.get("status") != "PASS"}


def _gross_mismatch(report: dict) -> bool:
    """Whether a numerically failed output is far outside its bound, not a marginal miss.

    Gross: a non-finite value where the reference is finite, an error over
    ``GROSS_BOUND_MULTIPLE`` times the case's bound, more than
    ``GROSS_VIOLATION_FRACTION`` of the elements (and at least
    ``GROSS_MIN_ELEMENTS``) outside it, or a failure without these metrics.
    Cases that failed another way (an execution error) are not judged here.
    """

    failing = [row for row in _rows(report) if row.get("status") != "PASS"
               and row.get("failure_kind", "numerical_mismatch") == "numerical_mismatch"]
    if not failing:
        return True
    for row in failing:
        calls = _mapping(row.get("metrics")).get("calls")
        failed = [output for call in (calls if isinstance(calls, list) else [])
                  for output in _mapping(_mapping(call).get("outputs")).values()
                  if isinstance(output, dict) and output.get("passed") is False]
        if not failed:
            return True
        for output in failed:
            try:
                mismatched = output.get("mismatched_elements")
                many = mismatched is None or int(mismatched) >= GROSS_MIN_ELEMENTS
                if (int(output.get("nonfinite_mismatches") or 0) > 0
                        or float(output.get("peak_bound_multiple", float("inf"))) > GROSS_BOUND_MULTIPLE
                        or (many and float(output.get("violation_fraction", 1.0)) > GROSS_VIOLATION_FRACTION)):
                    return True
            except (TypeError, ValueError):
                return True
    return False


class CsanPlugin(_LanePlugin):
    """Correctness cases under PyTorch's CUDA Sanitizer.

    CSAN tracks PyTorch dispatches on each stream, including a HIP
    candidate's custom op; raw Triton, Gluon and FlyDSL launches are not
    visible to it, so on those paths it checks the PyTorch work around them.
    """

    name = ToolName.CSAN.value
    version = "1"
    lane = "csan"

    def judge(self, context: ToolContext, execution) -> ParseResult:
        report, error = _report_or_error(execution, self.lane)
        if error is not None:
            return error
        metadata = _mapping(report.get("metadata"))
        if report.get("failure_kind") == "data_race":
            finding = FindingRecord(kind="stream-data-race", message="CSAN reported an unsynchronized access "
                                    "between streams", raw="\n".join(_strings(metadata.get("races")))[:4000])
            return ParseResult(FINDING, (finding,), "csan_race", attested=True)
        if report.get("status") == "PASS":
            if metadata.get("enabled") is not True:
                return ParseResult(INCONCLUSIVE, reason_code="csan_not_enabled")
            return ParseResult(PASS, reason_code="csan_clean", attested=True)
        return ParseResult(TOOL_ERROR, reason_code=f"csan_{report.get('failure_kind') or 'failed'}",
                           details=_failure_text(report)[:4000])


class TileLensPlugin(_LanePlugin):
    """TileLens's symbolic out-of-bounds check of each Triton kernel.

    The smallest correctness case runs in Triton's CPU interpreter, where
    every load and store address is checked against its tensor (z3 over the
    symbolic program id, mask and loop bounds). No GPU time is used.

    A symbolic violation is a finding only when the lane's concrete rerun
    (the ``bounds`` lane: the same case in Triton's interpreter, every active
    address checked against the launch's argument buffers) reproduces an
    out-of-bounds access. TileLens over-approximates loop-carried pointer
    updates and loaded indices, so it can report an access that no execution
    reaches. An unreproduced violation is recorded as unverified.

    Gluon is reported unsupported: TileLens 3.1.1's interpreter failed on
    every Gluon task kernel tried (symbolic program ids, tuple values and
    ``@triton.jit`` helpers called from Gluon).
    """

    name = ToolName.TILELENS.value
    version = "1"
    lane = "tilelens"
    languages = frozenset({"triton"})
    unsupported_languages = {
        "gluon": "TileLens 3.1.1's interpreter cannot run schema-v3 Gluon kernels; Gluon is unchecked by TileLens.",
    }
    timeout_s = 3600
    TILELENS_ROOT = "/opt/tilelens/site-packages"

    def lane_env(self, context: ToolContext) -> dict[str, str]:
        return {"PYTHONPATH": self.TILELENS_ROOT, "TILELENS_NUM_SMS": str(context.options.get("num_sms", 4))}

    def judge(self, context: ToolContext, execution) -> ParseResult:
        report, error = _report_or_error(execution, self.lane)
        if error is not None:
            return error
        metadata = _mapping(report.get("metadata"))
        confirmation = _mapping(metadata.get("confirmation"))
        if report.get("failure_kind") == "out_of_bounds":
            if confirmation.get("status") != "confirmed":
                return ParseResult(INCONCLUSIVE, reason_code="tilelens_unconfirmed",
                                   details="out-of-bounds report without a concrete confirmation")
            # An entry that is not an access record is dropped; the count
            # below then says that the list is not whole.
            violations = confirmation.get("violations")
            listed = [item for item in (violations if isinstance(violations, list) else [])[:16]
                      if isinstance(item, dict)]
            records = confirmation.get("violation_records")
            # The concrete run lists its first stray accesses and counts them
            # all. With more counted than listed, or a run that stopped at a
            # stray access, one at another place can be among those not
            # listed: the list does not say what this role does, so none of
            # it is excused by a baseline finding. A finding without a listed
            # access names no place at all.
            whole = type(records) is int and records == len(listed) and not confirmation.get("stopped_early")
            marks = {} if whole else {BASELINE_EXCUSABLE: False}
            findings = tuple(
                FindingRecord(kind="out-of-bounds",
                              message=f"{item.get('op')} of {item.get('bytes')} byte(s) at {item.get('address')} "
                                      f"({item.get('lanes')} lane(s)) outside every argument buffer of "
                                      f"{item.get('kernel')}",
                              kernel=str(item.get("kernel")) if item.get("kernel") else None,
                              location="; ".join(_strings(item.get("location")))[:600] or None,
                              metadata=marks)
                for item in listed
            ) or (FindingRecord(kind="out-of-bounds", message="An interpreter run accessed outside every buffer",
                                metadata={BASELINE_EXCUSABLE: False}),)
            return ParseResult(FINDING, findings, "tilelens_out_of_bounds", attested=True)
        if report.get("failure_kind") == "unconfirmed":
            symbolic = "; ".join(f"{item.get('op')} on {item.get('tensor')}"
                                 for item in (metadata.get("violations") or [])[:8])
            return ParseResult(INCONCLUSIVE, reason_code="tilelens_unconfirmed",
                               details=(f"concrete rerun: {confirmation.get('status')}"
                                        f"{' (' + str(confirmation.get('error')) + ')' if confirmation.get('error') else ''}"
                                        f"; symbolic: {symbolic}")[:4000])
        if report.get("failure_kind") == "unanalyzable":
            return ParseResult(INCONCLUSIVE, reason_code="tilelens_unanalyzable", details=_failure_text(report)[:4000])
        if report.get("status") == "PASS":
            if metadata.get("approximations"):
                return ParseResult(INCONCLUSIVE, reason_code="tilelens_approximated",
                                   details="; ".join(metadata["approximations"])[:4000])
            return ParseResult(PASS, reason_code="tilelens_clean", attested=True)
        return ParseResult(TOOL_ERROR, reason_code=f"tilelens_{report.get('failure_kind') or 'failed'}",
                           details=_failure_text(report)[:4000])


__all__ = ["CsanPlugin", "PageFaultGuardPlugin", "TileLensPlugin"]
