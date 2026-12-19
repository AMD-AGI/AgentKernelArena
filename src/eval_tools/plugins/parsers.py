"""Parsers for sanitizer output.

Parsers distinguish a clean, *attested* run from an inconclusive run.  This is
essential for GPU tools: an uninstrumented HSACO normally exits zero even when
it contains the exact bug the tool was expected to catch.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Iterable, Optional, Sequence

from ..contracts import BASELINE_EXCUSABLE, BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE
from .base import FINDING, INCONCLUSIVE, PASS, TOOL_ERROR, FindingRecord, ParseResult


_ASAN_HEAD_RE = re.compile(r"\bERROR:\s*(?:GPU\s+)?AddressSanitizer\b", re.I)
_ASAN_KIND_RE = re.compile(
    r"\b(heap-buffer-overflow|global-buffer-overflow|stack-buffer-overflow|"
    r"use-after-free|use-after-return|double-free|invalid-free|"
    r"container-overflow|unknown-crash)\b",
    re.I,
)
_ASAN_LOCATION_RE = re.compile(r"(?:pc|address)\s+(0x[0-9a-f]+)", re.I)


def parse_gpu_asan(
    stdout: str,
    stderr: str,
    returncode: Optional[int],
    *,
    attested: bool,
    timed_out: bool = False,
) -> ParseResult:
    combined = "\n".join(part for part in (stdout, stderr) if part)
    asan_marker = _ASAN_HEAD_RE.search(combined)
    if asan_marker:
        kind_match = _ASAN_KIND_RE.search(combined)
        location_match = _ASAN_LOCATION_RE.search(combined)
        kind = kind_match.group(1).lower() if kind_match else "gpu-memory-error"
        finding = FindingRecord(
            kind=kind,
            message="GPU AddressSanitizer reported an invalid memory access",
            location=location_match.group(1) if location_match else None,
            raw=combined,
        )
        return ParseResult(FINDING, (finding,), "gpu_asan_finding", attested=attested)
    if timed_out:
        return ParseResult(TOOL_ERROR, reason_code="gpu_asan_timeout", details=combined, attested=attested)
    if not attested:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="gpu_asan_instrumentation_not_attested",
            details="A clean exit cannot prove safety for an uninstrumented code object.",
        )
    if returncode != 0:
        return ParseResult(
            TOOL_ERROR,
            reason_code="gpu_asan_process_failed_without_report",
            details=combined,
            attested=True,
        )
    return ParseResult(PASS, reason_code="gpu_asan_clean", attested=True)


# rocJITsu race reports. A report starts with a structured header line,
#   RACE kernel=K symbol=S dispatch=D type=LDS access=read reg=508 wave=0 lane=0 wg=0,0,0 conflict=unknown
# (register hazards add producer_pc=, consumer_pc=, counter=, required_wait=, width=,
# lanes= and bytes=; an older release wrote only type=, reg=, wave=, lane=, wg= and
# conflict=), continues with a human-readable explanation and trace, and ends
# with END_RACE. A sink may prefix each line with a bracketed tag.
_RACE_START_RE = re.compile(r"^[ \t]*(?:\[[^\]\n]*\][ \t]*)?RACE[ \t]+(?P<fields>\S[^\n]*)$", re.M)
_RACE_FIELD_RE = re.compile(r"(\w+)=(\S*)")
_RACE_KIND_RE = re.compile(r"\((RAW|WAR|WAW)\)")
_KERNEL_RE = re.compile(
    r'^\[rocjitsu\]\s+Kernel dispatch:\s+"(?P<kernel>[^"]+)"(?:\s+symbol="(?P<symbol>[^"]*)")?', re.M)


def _kernel_symbol(name: Optional[str]) -> Optional[str]:
    if not name or name == "?":
        return None
    return name[:-3] if name.endswith(".kd") else name


def rocjitsu_dispatch_kernels(text: str, *, symbols: bool = False) -> tuple[str, ...]:
    """Return kernels (display names and ELF symbols) from canonical rocJITsu dispatch records only.

    With ``symbols``, a record that names its ELF symbol gives only that symbol;
    its display name counts only when the record names no symbol. A capsule's
    kernel is an ELF symbol, so a record whose display name matches it but whose
    symbol is another kernel's does not attest its dispatch.
    """

    names: list[str] = []
    for match in _KERNEL_RE.finditer(text):
        symbol = _kernel_symbol(match.group("symbol"))
        values = (symbol,) if symbols and symbol else (match.group("kernel"), match.group("symbol"))
        for value in values:
            value = _kernel_symbol(value)
            if value and value not in names:
                names.append(value)
    return tuple(names)


# A display name may hold spaces (``copy<float, int>``): it runs to the next field.
_RACE_KERNEL_RE = re.compile(r"(?:^|\s)kernel=(.*?)(?=\s+\w+=|\s*$)")


def _race_blocks(text: str) -> Iterable[tuple[re.Match[str], dict[str, str], str]]:
    for match in _RACE_START_RE.finditer(text):
        fields = dict(_RACE_FIELD_RE.findall(match.group("fields")))
        if (kernel := _RACE_KERNEL_RE.search(match.group("fields"))) is not None:
            fields["kernel"] = kernel.group(1)
        if "type" not in fields:
            continue  # prose that happens to start with RACE
        end = text.find("END_RACE", match.end())
        yield match, fields, text[match.start() : (end + len("END_RACE") if end >= 0 else len(text))]


_TRACE_ROW_RE = re.compile(r"^[ \t]*(?:==>)?[ \t]*0x([0-9a-fA-F]+)[ \t]+([^;\n]*?)[ \t]*(?:;[^\n]*)?$", re.M)
_CURRENT_PC_RE = re.compile(r"Current access:[^\n]*? at PC 0x([0-9a-fA-F]+)")
_CONFLICT_PC_RE = re.compile(r"Conflict:[^\n]*? at PC 0x([0-9a-fA-F]+)")
_CONFLICT_WAVE_RE = re.compile(r"Conflict:[^\n]*?\bwave (\d+)")


_LOADED_RE = re.compile(r"^AKA_REPLAY_LOADED base=0x([0-9a-fA-F]+) size=0x([0-9a-fA-F]+) delta=(-?\d+)\s*$", re.M)


def instruction_name(text: object) -> str:
    """What an instruction does, without its operands: the mnemonic, and ``lds`` for a load into LDS.

    ``""`` for a missing or unknown (``?``) instruction. Two instructions of
    one name at other offsets, with other registers, are the same step of a
    kernel that was laid out differently.
    """
    words = str(text or "").replace(",", " ").split()
    if not words or words[0] == "?":
        return ""
    return words[0] + (" lds" if "lds" in words[1:] else "")


def in_code_object(result: ParseResult, sha256: str) -> ParseResult:
    """``result`` with each finding marked as found in the code object ``sha256`` (``BASELINE_OBJECT``).

    Several code objects of one role can export a kernel of the same name; a
    finding at the same site in each is a finding of its own.
    """
    if not sha256 or not result.findings:
        return result
    return replace(result, findings=tuple(replace(item, metadata={**dict(item.metadata), BASELINE_OBJECT: sha256})
                                          for item in result.findings))


def _loaded_code_objects(text: str) -> tuple[tuple[int, int, int], ...]:
    """(start, end, delta) of each code object the replay launcher found loaded."""
    return tuple((int(base, 16), int(base, 16) + int(size, 16), int(delta))
                 for base, size, delta in _LOADED_RE.findall(text))


def _race_accesses(fields: dict[str, str], raw: str,
                   loaded: Sequence[tuple[int, int, int]] = ()) -> tuple[list[tuple[str, str, int]], bool]:
    """A report's accesses, stably across runs of the same code object, and whether they are placed.

    The current access comes first, then the conflicting one when the report
    names it; each is (instruction text or ``?``, place, PC). PCs are absolute
    and move with the load address, so the place of an access is its offset
    in the code object it was loaded from (the replay launcher prints where
    each code object lies). Two copies of one instruction sequence stay
    apart. The text is ``?`` for a report without its trace rows: the two
    offsets alone say which accesses these are. Without the launcher's
    record the places stay absolute PCs (not placed) and differ from run to
    run: such a report is not compared with a baseline's. No access at all
    for a report without a program counter.
    """
    def pc(name: str, pattern: re.Pattern[str]) -> Optional[int]:
        value = _int_field(fields, name)
        if value is None and (found := pattern.search(raw)) is not None:
            value = int(found.group(1), 16)
        return value

    current, conflict = pc("consumer_pc", _CURRENT_PC_RE), pc("producer_pc", _CONFLICT_PC_RE)
    rows = {int(row.group(1), 16): " ".join(row.group(2).split()) for row in _TRACE_ROW_RE.finditer(raw)}
    if current is None:
        return [], False
    pcs = [current] if conflict is None else [current, conflict]
    region = next((item for item in loaded if all(item[0] <= value < item[1] for value in pcs)), None)

    def where(value: int) -> str:
        return f"@{value - region[2]:#x}" if region is not None else f"@pc={value:#x}"

    return [(rows.get(value, "?"), where(value), value) for value in pcs], region is not None


def _int_field(fields: dict[str, str], name: str) -> Optional[int]:
    try:
        return int(fields[name], 0)
    except (KeyError, ValueError):
        return None


def parse_rocjitsu(
    stdout: str,
    stderr: str,
    returncode: Optional[int],
    *,
    attested: bool,
    report_text: str = "",
    timed_out: bool = False,
    only_kernel: Optional[str] = None,
) -> ParseResult:
    """``only_kernel``: the ELF symbol of the one kernel whose reports count. A
    report of another kernel (a ROCm helper the run dispatched, such as a fill)
    is not a finding of it. A report that names only a display name is
    resolved through the dispatch records; one that cannot be attributed
    leaves a run with no attributed finding inconclusive."""
    combined = "\n".join(part for part in (stdout, stderr, report_text) if part)
    kernel_matches = list(_KERNEL_RE.finditer(combined))
    symbols_of: dict[str, set[str]] = {}   # display name -> the ELF symbols dispatched under it
    for record in kernel_matches:
        display, symbol = _kernel_symbol(record.group("kernel")), _kernel_symbol(record.group("symbol"))
        if display and symbol:
            symbols_of.setdefault(display, set()).add(symbol)
    loaded = _loaded_code_objects(combined)
    findings = []
    unattributed = 0
    seen_findings: set[tuple[object, ...]] = set()
    for match, fields, raw in _race_blocks(combined):
        kernel = _kernel_symbol(fields.get("symbol")) or _kernel_symbol(fields.get("kernel"))
        if only_kernel is not None:
            # The report's own fields only: the log and the report are separate
            # files, so the dispatch printed before it says nothing.
            kernel = _kernel_symbol(fields.get("symbol"))
            display = _kernel_symbol(fields.get("kernel"))
            if kernel is None and display is not None:
                # The dispatch records' mapping first; a display name that
                # several symbols share is not attributed. One no record maps
                # counts only when it is the symbol itself.
                symbols = symbols_of.get(display, set())
                kernel = (next(iter(symbols)) if len(symbols) == 1 else None) if symbols else \
                    (display if display == only_kernel else None)
            if kernel is None:
                unattributed += 1
            if kernel != only_kernel:
                continue
        if kernel is None:
            for candidate in kernel_matches:
                if candidate.start() < match.start():
                    kernel = _kernel_symbol(candidate.group("symbol")) or _kernel_symbol(candidate.group("kernel"))
                else:
                    break
        memory = fields.get("type", "unknown")
        reg, wave, lane = _int_field(fields, "reg"), _int_field(fields, "wave"), _int_field(fields, "lane")
        hazard = _RACE_KIND_RE.search(raw)
        accesses, placed = _race_accesses(fields, raw, loaded)
        hazard_name = hazard.group(1) if hazard else ""
        # The report's own order: the current access, then the conflicting one.
        site = "<-".join(text + place for text, place, _ in accesses) or "?"
        # What the baseline comparison reads. A write-after-write is the same
        # defect whichever of its two stores a run saw second, so the pair is
        # named in one order: the site by the stores' offsets, and the pattern
        # by their names, since another build can lay the two stores out the
        # other way round.
        unordered = hazard_name == "WAW"
        offsets = "<-".join(place for _, place, _ in (sorted(accesses, key=lambda access: access[2])
                                                      if unordered else accesses))
        names = [instruction_name(text) for text, _, _ in accesses]
        pattern = "<-".join(sorted(names) if unordered else names) if len(names) == 2 and all(names) else ""
        # The wave on the other side of the race, when the report names it.
        against = (found.group(1) if (found := _CONFLICT_WAVE_RE.search(raw)) is not None else None)
        # Where the report saw the race: the workgroup, wave and lane, the byte
        # or register (and the wait counter of a register hazard), and the site
        # of the two accesses as offsets into their code object.
        location = (f"wg=({fields.get('wg', '?')}),wave={fields.get('wave', '?')},lane={fields.get('lane', '?')},"
                    f"{memory.lower()}={fields.get('reg', '?')}"
                    + (f",counter={fields['counter']}" if fields.get("counter") else "")
                    + (f",against_wave={against}" if against is not None else "")
                    + f",site={site}")
        # The hazard is part of what a report is: a write-after-read and a
        # write-after-write between the same two accesses are two reports.
        finding_key = (memory.lower(), fields.get("access"), reg, wave, lane, fields.get("wg"), kernel,
                       fields.get("counter"), site, against, hazard_name)
        if finding_key in seen_findings:
            continue
        seen_findings.add(finding_key)
        register = memory.upper() != "LDS"
        findings.append(
            FindingRecord(
                kind=f"{memory.lower()}-race",
                message=(
                    f"rocJITsu reported a{' ' + hazard.group(1) if hazard else ''} {memory} "
                    f"{'register' if register else 'byte'} {fields.get('reg', '?')} "
                    f"{fields.get('access', 'access')} hazard in workgroup {fields.get('wg', '?')}"
                ),
                kernel=kernel,
                location=location,
                raw=raw,
                metadata={
                    "memory": memory,
                    "access": fields.get("access"),
                    "hazard": hazard.group(1) if hazard else None,
                    "register_or_byte": reg,
                    "wave": wave,
                    "lane": lane,
                    "workgroup": fields.get("wg"),
                    "conflict": fields.get("conflict"),
                    "counter": fields.get("counter"),
                    "required_wait": fields.get("required_wait"),
                    "dispatch": fields.get("dispatch"),
                    "against_wave": against,
                    # Without both accesses' sites, a baseline race on the same
                    # byte and lane could come from other instructions (another
                    # write racing with the same read): it excuses nothing. Nor
                    # does a report whose PCs stayed absolute (the runtime did
                    # not say where the code object was loaded): they differ
                    # from run to run, so they are not a place in it.
                    **({BASELINE_EXCUSABLE: False} if len(accesses) < 2 or not placed else {
                        # The baseline comparison matches on the hazard and
                        # the two accesses' offsets (and the kind of memory
                        # and wait counter). rocJITsu reports a race once, in
                        # the workgroup, wave and lane that reached it first,
                        # and which one that is differs from run to run of
                        # one code object: they are not part of the defect.
                        # Nor is the instructions' text, which a report
                        # without its trace rows lacks.
                        BASELINE_SITE: ",".join(part for part in (
                            memory.lower(), hazard_name,
                            f"counter={fields['counter']}" if fields.get("counter") else "",
                            f"site={offsets}") if part),
                        # The same hazard between the same instructions, for a
                        # candidate whose code lies at other offsets.
                        **({BASELINE_PATTERN: " ".join(part for part in (
                            hazard_name, memory.lower(), fields.get("counter") or "", pattern) if part)}
                           if pattern else {}),
                    }),
                },
            )
        )
    if findings:
        # A report that could not be attributed does not erase an attributed one.
        return ParseResult(FINDING, tuple(findings), "rocjitsu_race", attested=attested,
                           details=f"{unattributed} other report(s) could not be attributed" if unattributed else "")
    if unattributed:
        return ParseResult(INCONCLUSIVE, reason_code="rocjitsu_race_not_attributed",
                           details=f"{unattributed} report(s) could not be attributed to a kernel", attested=attested)
    if timed_out:
        return ParseResult(TOOL_ERROR, reason_code="rocjitsu_timeout", details=combined, attested=attested)
    if not attested:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="rocjitsu_dispatch_not_attested",
            details="No matching simulated kernel dispatch was attested.",
        )
    if returncode != 0:
        return ParseResult(
            TOOL_ERROR,
            reason_code="rocjitsu_process_failed_without_race_report",
            details=combined,
            attested=True,
        )
    if not kernel_matches:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="rocjitsu_no_dispatch_observed",
            details=(
                "The launcher exited cleanly but no canonical "
                "[rocjitsu] Kernel dispatch record was observed."
            ),
            attested=True,
        )
    return ParseResult(PASS, reason_code="rocjitsu_clean", attested=True)


_FPSAN_PREFIX = "AKA_FPSAN_RESULT "


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant: {value}")


def parse_fpsan_comparison(
    stdout: str,
    stderr: str,
    returncode: Optional[int],
    *,
    attested: bool,
    timed_out: bool = False,
) -> ParseResult:
    combined = "\n".join(part for part in (stdout, stderr) if part)
    payloads: list[object] = []
    for line in combined.splitlines():
        if line.startswith(_FPSAN_PREFIX):
            try:
                payloads.append(
                    json.loads(
                        line[len(_FPSAN_PREFIX) :],
                        parse_constant=_reject_json_constant,
                    )
                )
            except (json.JSONDecodeError, ValueError) as exc:
                return ParseResult(
                    TOOL_ERROR,
                    reason_code="fpsan_invalid_result_json",
                    details=str(exc),
                    attested=attested,
                )
    if timed_out:
        return ParseResult(TOOL_ERROR, reason_code="fpsan_timeout", details=combined, attested=attested)
    if returncode != 0:
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_process_failed",
            details=combined,
            attested=attested,
        )
    if not attested:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="fpsan_instrumentation_not_attested",
            details="FPSan outputs are meaningful only when both compared kernels were instrumented.",
        )
    if len(payloads) > 1:
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_multiple_results",
            details=combined,
            attested=True,
        )
    if not payloads:
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_comparison_missing",
            details="Expected an AKA_FPSAN_RESULT JSON line from the comparison harness.",
            attested=True,
        )
    payload = payloads[0]
    if not isinstance(payload, dict):
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_result_not_an_object",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if payload.get("instrumented") is not True:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="fpsan_harness_did_not_attest_instrumentation",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    reference = payload.get("reference_digest")
    candidate = payload.get("candidate_digest")
    if not isinstance(reference, str) or not isinstance(candidate, str):
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_digest_missing",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if not reference or not candidate:
        return ParseResult(
            TOOL_ERROR,
            reason_code="fpsan_digest_empty",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if reference != candidate:
        finding = FindingRecord(
            kind="floating-point-semantic-mismatch",
            message="FPSan payloads differ between reference and optimized kernels",
            raw=json.dumps(payload, sort_keys=True),
            metadata={"reference_digest": reference, "candidate_digest": candidate},
        )
        return ParseResult(FINDING, (finding,), "fpsan_semantic_mismatch", attested=True)
    return ParseResult(PASS, reason_code="fpsan_equivalent", attested=True)


_WAITCHECK_PREFIX = "AKA_WAITCHECK_RESULT "
_CONSAN_RUN_PREFIX = "AKA_CONSAN_RUN "
_CONSAN_PREFIX = "ConSan "
_UNSIGNED_RE = re.compile(r"(?:0|[1-9][0-9]*)\Z")
_PAIR_RE = re.compile(r"(0|[1-9][0-9]*)/(0|[1-9][0-9]*)\Z")
_CONSAN_SITE_KINDS = ("access", "barrier", "atomic", "fence")
_CONSAN_RECORD_FIRST_FIELD = {
    "patch end": "reader",
    "coverage": "reader",
    "analysis verdict": "applicable",
    "MOI auto report": "reader",
    "MOI auto replay diagnostic": "reader",
}


def _json_payloads(text: str, prefix: str) -> list[object]:
    payloads: list[object] = []
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        payloads.append(
            json.loads(line[len(prefix) :], parse_constant=_reject_json_constant)
        )
    return payloads


def _waitcheck_site(item: dict) -> dict[str, str]:
    """``BASELINE_SITE`` and ``BASELINE_PATTERN`` of a diagnostic (its ``section_offset`` is an integer).

    The site is the wait counter and the offsets of the instruction and of
    the one whose result it uses: two results used by one instruction are two
    missing waits, which the location (the using instruction alone) does not
    tell apart. A diagnostic without the producer's offset says ``?`` for it,
    and so matches only another that lacks it, for the same counter. The
    pattern is the counter and the two instructions by name, for a diagnostic
    that names both.
    """
    section = item.get("section_name", ".text")
    counter = f"counter {item['counter']} " if item.get("counter") is not None else ""
    producer = item.get("producer_section_offset")
    known = isinstance(producer, int) and not isinstance(producer, bool)
    found = {BASELINE_SITE: f"{counter}{section}+0x{item['section_offset']:x}<-"
                            + (f"{section}+0x{producer:x}" if known else "?")}
    names = [instruction_name(item.get(key)) for key in ("instruction", "producer_instruction")]
    if all(names):
        found[BASELINE_PATTERN] = f"{counter}{names[0]}<-{names[1]}"
    return found


def parse_waitcheck(
    stdout: str,
    stderr: str,
    returncode: Optional[int],
    *,
    expected_sha256: str,
    expected_target: str,
    expected_kernel: str,
    expected_entry: int,
    expected_discovered: int = 1,
    timed_out: bool = False,
) -> ParseResult:
    """Parse the single JSON record emitted by the image-owned C API bridge.

    ``expected_discovered`` is the number of kernels in the code object's
    inventory: the bridge analyzes one selected kernel of a multi-kernel code
    object, so ``kernels_discovered`` counts them all.
    """

    combined = "\n".join(part for part in (stdout, stderr) if part)
    if timed_out:
        return ParseResult(
            TOOL_ERROR, reason_code="waitcheck_timeout", details=combined
        )
    try:
        payloads = _json_payloads(combined, _WAITCHECK_PREFIX)
    except (json.JSONDecodeError, ValueError) as error:
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_invalid_result_json",
            details=str(error),
        )
    if len(payloads) != 1 or not isinstance(payloads[0], dict):
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_result_record_invalid",
            details=f"expected one result object, observed {len(payloads)}",
        )
    payload = payloads[0]
    identity_matches = (
        payload.get("schema_version") == 1
        and payload.get("code_object_sha256") == expected_sha256
        and payload.get("target") == expected_target
        and payload.get("expected_kernel") == expected_kernel
        and payload.get("kernel_entry") == expected_entry
        and payload.get("inventory_attested") is True
    )
    if not identity_matches:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="waitcheck_artifact_identity_not_attested",
            details=json.dumps(payload, sort_keys=True),
        )
    if returncode != 0 or payload.get("api_status") != 0:
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_analysis_failed",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    counts = (
        "instructions_analyzed",
        "memory_events_tracked",
        "kernels_discovered",
        "kernels_analyzed",
        "diagnostics_observed",
        "diagnostics_reported",
    )
    if any(
        isinstance(payload.get(name), bool)
        or not isinstance(payload.get(name), int)
        or int(payload[name]) < 0
        for name in counts
    ):
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_invalid_result_counts",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if (
        payload.get("analysis_complete") is not True
        or payload.get("diagnostics_truncated") is not False
        or payload.get("stopped_early") is not False
        or payload.get("kernels_discovered") != expected_discovered
        or payload.get("kernels_analyzed") != 1
    ):
        return ParseResult(
            INCONCLUSIVE,
            reason_code="waitcheck_analysis_incomplete",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, list) or len(diagnostics) != payload.get(
        "diagnostics_reported"
    ):
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_diagnostic_count_mismatch",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if payload.get("diagnostics_observed") != len(diagnostics):
        return ParseResult(
            INCONCLUSIVE,
            reason_code="waitcheck_diagnostics_not_lossless",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    findings: list[FindingRecord] = []
    # Diagnostics that do not say where they are: they cannot be compared
    # with a baseline's, but they do not erase the ones that do.
    unplaced = 0
    for item in diagnostics:
        # Where the diagnostic is: without it, it names no place in the code.
        # Asked before anything else of it: a record that says nothing at all
        # is one of these, not a diagnostic of another kernel.
        offset = item.get("section_offset") if isinstance(item, dict) else None
        if isinstance(offset, bool) or not isinstance(offset, int):
            unplaced += 1
            continue
        kernel = item.get("kernel_name")
        entry = item.get("kernel_entry")
        if kernel != expected_kernel or entry != expected_entry:
            return ParseResult(
                INCONCLUSIVE,
                reason_code="waitcheck_diagnostic_kernel_mismatch",
                details=json.dumps(item, sort_keys=True),
                attested=True,
            )
        code = str(item.get("code") or "unknown")
        findings.append(
            FindingRecord(
                kind=f"wait-hazard-{code}",
                message=str(item.get("message") or "Waitcheck reported an AMDGPU wait hazard"),
                kernel=expected_kernel,
                location=f"{item.get('section_name', '.text')}+0x{offset:x}",
                raw=json.dumps(item, sort_keys=True),
                metadata={
                    # The tool's own record sets no key of the baseline comparison.
                    **{key: value for key, value in item.items()
                       if key not in {"message", "kernel_name", BASELINE_PATTERN, BASELINE_SITE, BASELINE_OBJECT,
                                      BASELINE_EXCUSABLE}},
                    # Which missing wait this is (both instructions), and the
                    # same one between the same instructions for a candidate
                    # whose code lies at other offsets.
                    **_waitcheck_site(item),
                    BASELINE_OBJECT: expected_sha256,
                },
            )
        )
    if unplaced and not findings:
        return ParseResult(
            TOOL_ERROR,
            reason_code="waitcheck_diagnostic_invalid",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    if findings:
        if payload.get("passed") is not False:
            return ParseResult(
                TOOL_ERROR,
                reason_code="waitcheck_verdict_disagrees_with_diagnostics",
                details=json.dumps(payload, sort_keys=True),
                attested=True,
            )
        if unplaced:
            # The hazards that say where they are stand as findings. The list
            # is not all of them, so no baseline excuses these (in a
            # candidate), and they excuse only what is at their site in
            # their own code object (in a baseline).
            findings = [replace(item, metadata={**dict(item.metadata), BASELINE_EXCUSABLE: False})
                        for item in findings]
        return ParseResult(
            FINDING,
            tuple(findings),
            "waitcheck_wait_hazard",
            attested=True,
            details=f"{unplaced} other diagnostic(s) did not say where they are" if unplaced else "",
        )
    if payload.get("passed") is not True:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="waitcheck_clean_verdict_missing",
            details=json.dumps(payload, sort_keys=True),
            attested=True,
        )
    return ParseResult(PASS, reason_code="waitcheck_clean", attested=True)


def _key_value_fields(payload: str, context: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in payload.split():
        if "=" not in token:
            raise ValueError(f"{context}: malformed field {token!r}")
        key, value = token.split("=", 1)
        if not key or not value or key in result:
            raise ValueError(f"{context}: invalid or duplicate field {token!r}")
        result[key] = value
    return result


def _uint(fields: dict[str, str], name: str, context: str) -> int:
    value = fields.get(name, "")
    if not _UNSIGNED_RE.fullmatch(value):
        raise ValueError(f"{context}: {name} is not an unsigned count")
    return int(value)


def _boolean(fields: dict[str, str], name: str, context: str) -> bool:
    value = fields.get(name)
    if value not in {"true", "false"}:
        raise ValueError(f"{context}: {name} is not a boolean")
    return value == "true"


def _consan_records(text: str, kind: str) -> list[dict[str, str]]:
    first_field = _CONSAN_RECORD_FIRST_FIELD[kind]
    marker = f"{_CONSAN_PREFIX}{kind} {first_field}="
    records: list[dict[str, str]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        offset = line.find(marker)
        if offset >= 0:
            records.append(
                _key_value_fields(
                    f"{first_field}={line[offset + len(marker) :]}",
                    f"ConSan {kind} line {line_number}",
                )
            )
    return records


def _validate_coverage(records: list[dict[str, str]]) -> tuple[set[int], bool]:
    if not records:
        raise ValueError("missing ConSan coverage record")
    applicable_readers: set[int] = set()
    all_complete = True
    for index, fields in enumerate(records, 1):
        context = f"ConSan coverage record {index}"
        reader = _uint(fields, "reader", context)
        if fields.get("flavor") != "moi" or fields.get("engine") != "record_replay":
            raise ValueError(f"{context}: unexpected flavor or engine")
        derived_complete = True
        discovered_total = 0
        for kind in _CONSAN_SITE_KINDS:
            discovered = _uint(fields, f"{kind}_discovered", context)
            supported = _uint(fields, f"{kind}_supported", context)
            selected = _uint(fields, f"{kind}_selected", context)
            patched = _uint(fields, f"{kind}_patched", context)
            unsupported = _uint(fields, f"{kind}_unsupported", context)
            resource_failed = _uint(fields, f"{kind}_resource_failed", context)
            lowering_failed = _uint(
                fields, f"{kind}_placement_or_lowering_failed", context
            )
            expert_omitted = _uint(fields, f"{kind}_expert_limit_omitted", context)
            if discovered != supported + unsupported:
                raise ValueError(f"{context}: {kind} discovery accounting mismatch")
            if supported != selected + expert_omitted:
                raise ValueError(f"{context}: {kind} selection accounting mismatch")
            if selected != patched + resource_failed + lowering_failed:
                raise ValueError(f"{context}: {kind} patch accounting mismatch")
            derived_complete &= not any(
                (unsupported, resource_failed, lowering_failed, expert_omitted)
            )
            discovered_total += discovered
        reported_complete = _boolean(fields, "analysis_complete", context)
        if reported_complete != derived_complete:
            raise ValueError(f"{context}: completeness disagrees with counters")
        if _boolean(fields, "expert_limit", context):
            derived_complete = False
        if discovered_total:
            applicable_readers.add(reader)
            all_complete &= derived_complete
    return applicable_readers, all_complete


def _validate_verdict(records: list[dict[str, str]], applicable_count: int) -> bool:
    if len(records) != 1:
        raise ValueError(
            f"expected one ConSan process verdict, observed {len(records)}"
        )
    fields = records[0]
    context = "ConSan analysis verdict"
    for name in (
        "applicable",
        "analysis_complete",
        "static_complete",
        "dynamic_complete",
    ):
        if not _boolean(fields, name, context):
            return False
    if _uint(fields, "applicable_code_objects", context) != applicable_count:
        raise ValueError("ConSan applicable-code-object count mismatch")
    if _uint(fields, "incomplete_code_objects", context) != 0:
        return False
    for name in (
        "dynamic_incomplete",
        "replay_unsupported_access",
        "replay_unsupported_atomics",
        "replay_unsupported_fences",
        "replay_metadata_full",
    ):
        if _uint(fields, name, context) != 0:
            return False
    for kind in _CONSAN_SITE_KINDS:
        pair = fields.get(kind, "")
        match = _PAIR_RE.fullmatch(pair)
        if match is None or match.group(1) != match.group(2):
            return False
    return True


def parse_consan(
    stdout: str,
    stderr: str,
    returncode: Optional[int],
    *,
    expected_sha256: str,
    expected_fingerprint: str,
    timed_out: bool = False,
) -> ParseResult:
    """Parse strict record/replay evidence for one evaluator-selected HSACO."""

    combined = "\n".join(part for part in (stdout, stderr) if part)
    if timed_out:
        return ParseResult(TOOL_ERROR, reason_code="consan_timeout", details=combined)
    try:
        run_payloads = _json_payloads(combined, _CONSAN_RUN_PREFIX)
    except (json.JSONDecodeError, ValueError) as error:
        return ParseResult(
            TOOL_ERROR, reason_code="consan_invalid_run_json", details=str(error)
        )
    if len(run_payloads) != 1 or not isinstance(run_payloads[0], dict):
        return ParseResult(
            TOOL_ERROR,
            reason_code="consan_run_record_invalid",
            details=f"expected one run object, observed {len(run_payloads)}",
        )
    run = run_payloads[0]
    attested = (
        run.get("schema_version") == 1
        and run.get("code_object_sha256") == expected_sha256
        and run.get("code_object_fingerprint") == expected_fingerprint
        and run.get("mode") == "record-replay"
    )
    if not attested:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="consan_artifact_identity_not_attested",
            details=json.dumps(run, sort_keys=True),
        )
    if (
        returncode != 0
        or run.get("instrumented_returncode") != 0
        or run.get("oracle_returncode") != 0
        or run.get("oracle_passed") is not True
    ):
        return ParseResult(
            TOOL_ERROR,
            reason_code="consan_execution_or_oracle_failed",
            details=combined,
            attested=True,
        )

    try:
        patch_records = _consan_records(combined, "patch end")
        coverage_records = _consan_records(combined, "coverage")
        verdict_records = _consan_records(combined, "analysis verdict")
        report_records = _consan_records(combined, "MOI auto report")
        diagnostic_records = _consan_records(
            combined, "MOI auto replay diagnostic"
        )
        applicable_readers, coverage_complete = _validate_coverage(coverage_records)
        expected_reports = [
            record
            for record in report_records
            if record.get("code_object") == expected_fingerprint
            and _uint(record, "reader", "ConSan MOI report") in applicable_readers
        ]
        if len(expected_reports) != 1:
            raise ValueError(
                "expected exactly one dynamic report for the selected code object"
            )
        expected_reader = _uint(expected_reports[0], "reader", "ConSan MOI report")
        dispatch_pair = expected_reports[0].get("dispatch_tokens", "")
        dispatch_match = _PAIR_RE.fullmatch(dispatch_pair)
        if dispatch_match is None or int(dispatch_match.group(1)) < 1:
            raise ValueError("selected code object has no attested dispatch token")
        matching_patches = [
            record
            for record in patch_records
            if _uint(record, "reader", "ConSan patch end") == expected_reader
            and record.get("outcome") == "modified-valid"
            and record.get("modified") == "true"
            and _uint(record, "patches", "ConSan patch end") > 0
        ]
        if len(matching_patches) != 1:
            raise ValueError("selected code object lacks one modified-valid patch record")
        verdict_complete = _validate_verdict(
            verdict_records, len(applicable_readers)
        )
    except ValueError as error:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="consan_evidence_incomplete_or_invalid",
            details=str(error),
            attested=True,
        )

    findings: list[FindingRecord] = []
    for record in diagnostic_records:
        if record.get("code_object") != expected_fingerprint:
            continue
        if _uint(record, "reader", "ConSan diagnostic") != expected_reader:
            continue
        index = _uint(record, "index", "ConSan diagnostic")
        findings.append(
            FindingRecord(
                kind="lds-concurrency-race",
                message="rocJITsu ConSan reported conflicting LDS accesses",
                location=(
                    f"first_inst={record.get('first_inst')},"
                    f"second_inst={record.get('second_inst')}"
                ),
                raw=" ".join(f"{key}={value}" for key, value in record.items()),
                metadata={**record, "diagnostic_index": index},
            )
        )
    if findings:
        return ParseResult(
            FINDING,
            tuple(findings),
            "consan_lds_race",
            attested=True,
        )
    if not coverage_complete or not verdict_complete:
        return ParseResult(
            INCONCLUSIVE,
            reason_code="consan_analysis_incomplete",
            details=combined,
            attested=True,
        )
    return ParseResult(PASS, reason_code="consan_clean", attested=True)
