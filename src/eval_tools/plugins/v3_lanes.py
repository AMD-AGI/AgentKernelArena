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


class _Read:
    """Reads a lane report leniently and notes what is not as the runner writes it.

    A judge must not lose a finding to an entry of another shape, and must
    not take what it skipped for absent. A report with such an entry may say
    more than was read, so the findings judged from it are not excused by a
    baseline's (``marks``).
    """

    def __init__(self) -> None:
        self.odd = False

    def mapping(self, value) -> dict:
        if isinstance(value, dict):
            return value
        self.odd = self.odd or value is not None
        return {}

    def mappings(self, value) -> list[dict]:
        """The mappings of a list: case rows, calls, access records."""
        if not isinstance(value, list):
            self.odd = self.odd or value is not None
            return []
        rows = [row for row in value if isinstance(row, dict)]
        self.odd = self.odd or len(rows) != len(value)
        return rows

    def strings(self, value) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return list(value)
        self.odd = True
        return [str(item) for item in value] if isinstance(value, (list, tuple, dict)) else [str(value)]

    def name(self, value) -> str | None:
        if value is None or isinstance(value, str):
            return value
        self.odd = True
        return None

    def metadata(self, report: dict, lane: str) -> dict:
        """The report's metadata.

        A failure before the lane started names no lane; a report that names
        another lane is not this run's.
        """
        metadata = self.mapping(report.get("metadata"))
        self.odd = self.odd or metadata.get("lane") not in (None, lane)
        return metadata

    def marks(self) -> dict:
        return {BASELINE_EXCUSABLE: False} if self.odd else {}


def _failure_text(report: dict, read: _Read | None = None) -> str:
    read = read or _Read()
    errors = [str(read.mapping(row.get("metadata")).get("error", "")) for row in read.mappings(report.get("cases"))]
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
            # A report whose reading fails may say more than the fault, so a
            # baseline's fault does not excuse this one.
            finding = FindingRecord(kind="gpu-memory-fault", message=self.PRINTED, raw=fault,
                                    metadata={BASELINE_EXCUSABLE: False})
            return ParseResult(FINDING, (finding,), "page_fault_guard_fault", attested=True)

    PRINTED = "the GPU faulted on an address outside every allocation while the caching allocators were off"
    REPORTED = "an illegal device memory access was reported while the caching allocators were off"

    def _judge(self, execution, fault: str | None) -> ParseResult:
        read = _Read()
        report, error = _report_or_error(execution, self.lane)
        if error is not None:
            if not fault:
                return error
            # A process that ended at the fault leaves no report: the fault is
            # all it says. A report that is there and cannot be used (a second
            # one, another action's) may say more.
            read.odd = error.reason_code not in (f"{self.lane}_timeout", f"{self.lane}_lane_report_missing")
            report = {}
        metadata = read.metadata(report, self.lane)
        read.mappings(report.get("cases"))  # their shape counts for a report that passed too
        failed = bool(report) and report.get("status") != "PASS"
        kind = read.name(report.get("failure_kind"))
        text = _failure_text(report, read) if failed else ""
        # A role can fault in one case and return other outputs in another:
        # each is a finding of its own, and a baseline that only faults does
        # not excuse the changed outputs.
        faulted = (self.PRINTED, fault) if fault else (
            (self.REPORTED, text[:4000]) if failed and aka_v3.FAULT_RE.search(text) else None)
        # A ``mixed`` report is judged by the kinds of its failed cases.
        kinds = (_failed_kinds(report, read) if kind == "mixed" else {kind}) if failed else set()
        try:
            gross = "numerical_mismatch" in kinds and _gross_mismatch(report, read)
            changed = "input_mutation" in kinds or gross
        except Exception:
            if faulted is None:
                raise
            changed, read.odd = False, True  # the fault stands; what else the report says was not read
        # Marked last: what was skipped anywhere in the report counts for every finding.
        findings = []
        if faulted is not None:
            findings.append(FindingRecord(kind="gpu-memory-fault", message=faulted[0], raw=faulted[1],
                                          metadata=read.marks()))
        if changed:
            # A run that faulted is no whole run: the fault ended a case, and
            # the outputs of the others do not say what the role returns
            # without it. Changed outputs next to a fault are therefore not
            # excused by a baseline's, and in a baseline they excuse nothing.
            marks = {BASELINE_EXCUSABLE: False} if faulted is not None else read.marks()
            findings.append(FindingRecord(kind="allocator-sensitive-output", message="outputs that passed "
                                          "correctness changed when the caching allocators were off: the role "
                                          "reads memory it does not own", raw=text[:4000], metadata=marks))
        if findings:
            return ParseResult(FINDING, tuple(findings),
                               "page_fault_guard_fault" if findings[0].kind == "gpu-memory-fault"
                               else "page_fault_guard_allocator_sensitive", attested=True)
        environment = read.mapping(metadata.get("environment"))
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


def _failed_kinds(report: dict, read: _Read) -> set:
    return {read.name(row.get("failure_kind")) for row in read.mappings(report.get("cases"))
            if row.get("status") != "PASS"}


def _gross_mismatch(report: dict, read: _Read) -> bool:
    """Whether a numerically failed output is far outside its bound, not a marginal miss.

    Gross: a non-finite value where the reference is finite, an error over
    ``GROSS_BOUND_MULTIPLE`` times the case's bound, more than
    ``GROSS_VIOLATION_FRACTION`` of the elements (and at least
    ``GROSS_MIN_ELEMENTS``) outside it, or a failure without these metrics.
    Cases that failed another way (an execution error) are not judged here.
    """

    failing = [row for row in read.mappings(report.get("cases")) if row.get("status") != "PASS"
               and row.get("failure_kind", "numerical_mismatch") == "numerical_mismatch"]
    if not failing:
        return True
    gross = False
    # Every failed output is read, also after a gross one: a metric further
    # on that cannot be read marks the report as not the runner's.
    for row in failing:
        calls = read.mappings(read.mapping(row.get("metrics")).get("calls"))
        failed = [output for call in calls for output in read.mapping(call.get("outputs")).values()
                  if isinstance(output, dict) and output.get("passed") is False]
        gross = gross or not failed
        for output in failed:
            try:
                mismatched = output.get("mismatched_elements")
                many = mismatched is None or int(mismatched) >= GROSS_MIN_ELEMENTS
                gross = (int(output.get("nonfinite_mismatches") or 0) > 0
                         or float(output.get("peak_bound_multiple", float("inf"))) > GROSS_BOUND_MULTIPLE
                         or (many and float(output.get("violation_fraction", 1.0)) > GROSS_VIOLATION_FRACTION)
                         or gross)
            except (TypeError, ValueError, OverflowError):
                read.odd = gross = True  # a metric that cannot be read: gross, and not as the runner writes it
    return gross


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
        read = _Read()
        metadata = read.metadata(report, self.lane)
        read.mappings(report.get("cases"))  # the races are in the metadata; the rows' shape counts all the same
        if report.get("failure_kind") == "data_race":
            raw = "\n".join(read.strings(metadata.get("races")))[:4000]
            finding = FindingRecord(kind="stream-data-race", message="CSAN reported an unsynchronized access "
                                    "between streams", raw=raw, metadata=read.marks())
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
        read = _Read()
        metadata = read.metadata(report, self.lane)
        read.mappings(report.get("cases"))  # the accesses are in the metadata; the rows' shape counts all the same
        confirmation = read.mapping(metadata.get("confirmation"))
        if report.get("failure_kind") == "out_of_bounds":
            if confirmation.get("status") != "confirmed":
                return ParseResult(INCONCLUSIVE, reason_code="tilelens_unconfirmed",
                                   details="out-of-bounds report without a concrete confirmation")
            listed = [(item, read.name(item.get("kernel")), read.strings(item.get("location")))
                      for item in read.mappings(confirmation.get("violations"))[:16]]
            records = confirmation.get("violation_records")
            # The concrete run lists its first stray accesses and counts them
            # all. With more counted than listed, or a run that stopped at a
            # stray access, one at another place can be among those not
            # listed: the list does not say what this role does, so none of
            # it is excused by a baseline finding. A finding without a listed
            # access names no place at all. Nor is a list whole that holds
            # anything but access records as the concrete run writes them.
            whole = (not read.odd and type(records) is int and records == len(listed)
                     and confirmation.get("stopped_early") is False)
            marks = {} if whole else {BASELINE_EXCUSABLE: False}
            findings = tuple(
                FindingRecord(kind="out-of-bounds",
                              message=f"{item.get('op')} of {item.get('bytes')} byte(s) at {item.get('address')} "
                                      f"({item.get('lanes')} lane(s)) outside every argument buffer of "
                                      f"{item.get('kernel')}",
                              kernel=kernel or None, location="; ".join(location)[:600] or None,
                              metadata=marks)
                for item, kernel, location in listed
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
