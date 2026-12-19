"""Volta: symbolic execution of each captured kernel launch's ISA (schema-v3 tasks).

The image-owned entry point (``adapters/aka_v3_entrypoint.py volta``) captures
the role's launches on the GPU, builds a replay capsule per launch, rewrites
the code object as assembly and the launch as Volta's JSON description, and
runs ``volta solve``. This plugin judges each run with six rules:

VR1 ``lds_race``
    Volta's memory-conflict check fails with a read/write conflict, or the run
    aborts at an LDS race other than two lanes writing one word. A
    write/write conflict alone is unverified: Volta cannot compare the values
    written or whether the word is read afterwards.
VR2 ``barrier_epoch``
    The named-barrier epoch check fails, or the trace deadlocks.
VR3 ``pending_read``
    The run aborts reading a register that still has a load pending.
VR4 ``lds_bounds``
    The run aborts at an LDS access outside the allocation (or an aligned one
    Volta could not place).
VR5 ``lds_uninitialized_read``
    A read of an LDS word no wave wrote; never a finding (padding and masked
    lanes read such words legitimately), only unverified.
VR6 ``global_bounds``
    The run aborts at a global access past the end of an array (inside its
    alignment padding).

A rejected rule is a finding; a run Volta could not complete (unsupported
instruction, memory or CPU limit, an undecided check) is unverified. Arrays
are whole allocations, so an access past a tensor but inside its allocation
is not out of bounds here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

from ..adapters.aka_v3_capsules import launch_code_object_sha256
from ..adapters.replay_capsule import CapsuleValidationError, ReplayCapsule
from ..contracts import (
    BASELINE_EXCUSABLE,
    BASELINE_PATTERN,
    BASELINE_SITE,
    CapabilityCheck,
    CapabilityState,
    ToolCapability,
    ToolContext,
    ToolInvocation,
    ToolName,
    ToolRunResult,
)
from . import aka_v3, v3_tools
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
    sidecar_path,
)
from .parsers import in_code_object, instruction_name

ARRAY_ALIGNMENT = 1 << 32
_CHECK = re.compile(r"^  (\S.*?) \([^()\n]*\)\s+(PASS|FAIL|UNKNOWN)\n((?: {6}.*\n)*)", re.MULTILINE)
_EVENT = re.compile(r"^\s+e\d+\s+(t\d+|async op \d+|generation \d+)\s+(.*)$")
_CONFLICT = re.compile(r"MemoryConflict \{ kind: (\w+), location: ByteLocation \{ space: (\w+), addr: (\d+) \}")
_WRITE_WRITE = re.compile(r"MemoryConflict \{ kind: WriteWrite, ")
_LANES_WRITE_ONE_WORD = re.compile(
    r": LDS race at 0x[0-9a-f]+: wave \d+ lanes \d+ and \d+ both write it at instruction \d+, in no specified order$")
_EPOCH = re.compile(r"EpochViolation \{ barrier: SyncObjectId\((\d+)\), generation: GenerationId\((\d+)\),"
                    r" next: GenerationId\((\d+)\)")
_EXIT_CODES = {"VERIFIED": 0, "REJECTED": 1, "UNKNOWN": 2}
# The checks a rule reads; a failure of any other check leaves every rule unproved.
_RULE_CHECKS = frozenset({"memory-conflict freedom", "barrier epochs (named barriers)"})
WAW_UNVERIFIED = "waw-unverified: Volta cannot compare concurrent write values or read liveness"


class VoltaLogError(ValueError):
    """Volta's log contradicts itself; the run is not evidence either way."""


@dataclass(frozen=True)
class VoltaCheck:
    status: str
    witnesses: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = ()
    omitted: int = 0


@dataclass(frozen=True)
class VoltaLog:
    failure: str = ""
    checks: dict[str, VoltaCheck] = field(default_factory=dict)
    abort: str = ""
    deadlock: str = ""
    arrays: tuple[tuple[int, int], ...] = ()
    conclusion: str = ""
    kernel_line: int = 0   # the assembly line of the kernel's label: witness lines are counted from it
    # Each array's extent on the GPU, where the capture read it (None for
    # scratch, which it did not read), in the order of ``arrays``.
    captured: tuple[tuple[int, int] | None, ...] = ()

    @property
    def incomplete(self) -> str:
        if self.abort:
            return f"aborted: {self.abort}"
        return f"deadlocked: {self.deadlock}" if self.deadlock else ""

    def is_past_an_array(self, address: int) -> bool:
        return any(end <= address < (end // ARRAY_ALIGNMENT + 1) * ARRAY_ALIGNMENT for _, end in self.arrays)

    def relocated(self, address: int) -> str:
        """Why an access past an array may have been inside another allocation on the GPU, or ``""``.

        The layout moves allocations apart, so an offset from one array that
        ran past its end into a neighbouring allocation on the GPU lands in
        padding here. Taken from the array it is past, the access is mapped
        back to the captured addresses; when it falls in another allocation
        of the launch there, the overflow is not definite.
        """
        for index, (base, end) in enumerate(self.arrays):
            if not end <= address < (end // ARRAY_ALIGNMENT + 1) * ARRAY_ALIGNMENT:
                continue
            extent = self.captured[index] if index < len(self.captured) else None
            if extent is None:
                continue
            device = extent[0] + address - base
            for other, neighbour in enumerate(self.captured):
                if other != index and neighbour is not None and neighbour[0] <= device < neighbour[1]:
                    return (f"relocated: a{index}+{address - base:#x} is inside a{other} "
                            f"(a{other}+{device - neighbour[0]:#x}) at the captured addresses")
        return ""


def _check(status: str, listed: str) -> VoltaCheck:
    witnesses: list[tuple[str, list[str], list[str]]] = []
    omitted = 0
    for line in listed.splitlines():
        event = _EVENT.match(line)
        more = re.fullmatch(r"\s+\.\.\. \((\d+) more\)", line)
        if event is not None and witnesses:
            witnesses[-1][1].append(" ".join(event[2].split()))
            witnesses[-1][2].append(event[1])
        elif more is not None:
            omitted += int(more[1])
        else:
            witnesses.append((line.strip(), [], []))
    return VoltaCheck(status, tuple((text, tuple(events), tuple(sources)) for text, events, sources in witnesses),
                      omitted)


def kernel_line(assembly: str, kernel: str) -> int:
    """The line of ``kernel``'s label in ``assembly``, found as Volta finds it (0 when it is not there)."""
    for number, line in enumerate(assembly.splitlines(), 1):
        if line.partition(";")[0].strip() == f"{kernel}:":
            return number
    return 0


def read_log(log: str, returncode: int | None, arrays: tuple[tuple[int, int], ...], failure: str = "",
             kernel_line: int = 0, captured: tuple[tuple[int, int] | None, ...] = ()) -> VoltaLog:
    """The checks, abort and deadlock of one ``volta solve`` run (``kernel_line``: see :func:`kernel_line`;
    ``captured``: see :class:`VoltaLog`)."""
    if failure:
        return VoltaLog(failure=failure)
    conclusion = re.search(r"^GRAPH VERIFICATION: (\w+)", log, re.MULTILINE)
    if conclusion is None:
        error = re.search(r"^error: (.*)$", log, re.MULTILINE)
        if error is not None:
            return VoltaLog(failure=f"unsupported: {error[1].strip()}"[:600])
        return VoltaLog(failure=f"crashed: volta exited {returncode} without a conclusion")
    if _EXIT_CODES.get(conclusion[1]) != returncode:
        raise VoltaLogError(f"volta concluded {conclusion[1]} and exited {returncode}")
    checks = {name: _check(status, listed) for name, status, listed in _CHECK.findall(log)}
    if not checks:
        raise VoltaLogError("volta listed no check")
    failed = sorted(name for name, check in checks.items() if check.status == "FAIL")
    deadlock = re.search(r"^  trace: deadlock, (.*)$", log, re.MULTILINE)
    if (conclusion[1] == "REJECTED") != bool(failed or deadlock):
        raise VoltaLogError(f"volta concluded {conclusion[1]} with the checks {failed} failed")
    # The wave that aborted is part of where: the same register and lane at
    # the same instruction in another wave is another access.
    aborted = re.search(r"(?:\bwave (\d+) )?aborted at (instruction \d+: )(.*)", log)
    abort = "" if aborted is None else (aborted[2] + (f"wave {aborted[1]}: " if aborted[1] else "")
                                        + aborted[3].strip())
    return VoltaLog(checks=checks, abort=abort,
                    deadlock=f"the trace deadlocked, {deadlock[1].strip()}" if deadlock else "", arrays=arrays,
                    conclusion=conclusion[1], kernel_line=kernel_line, captured=captured)


def conflict_text(text: str, events: tuple[str, ...], sources: tuple[str, ...]) -> str:
    """A conflict's identity: its kind and byte, and each access's instruction and the thread (or
    asynchronous operation) that made it, so races of other threads on the same instructions stay apart."""
    conflict = _CONFLICT.match(text)
    if conflict is None or len(events) != 2:
        return text
    tags = [f" ({source})" for source in sources] + [""] * (2 - len(sources))
    return (f"{conflict[1]} conflict at {conflict[2]} 0x{int(conflict[3]):x}"
            f" between `{events[0]}`{tags[0]} and `{events[1]}`{tags[1]}")


@dataclass(frozen=True)
class Verdict:
    rule: str
    number: int
    status: str  # proved | rejected | unchecked
    detail: str = ""
    site: str = ""  # the witness of a rejection, without what the run did afterwards
    excusable: bool = True  # whether a baseline finding at the same location excuses it


def _distinct(texts) -> list[str]:
    return list(dict.fromkeys(texts))


def _listed(rule: str, number: int, check_name: str, check: VoltaCheck, texts: list[str],
            aborted: str) -> tuple[Verdict, ...]:
    """A rejection per listed witness, and the witnesses Volta counted but did not print.

    The pinned build lists every witness; an unpatched one lists three per
    check and counts the rest. A count names no conflict, so it neither
    matches across layouts nor proves anything: it leaves the rule
    unverified. The baseline check compares findings one by one, so with
    the list incomplete a baseline that shares the listed witnesses could
    excuse a new conflict among the rest: no baseline finding excuses them.
    """
    listed = tuple(Verdict(rule, number, "rejected", text + aborted, site=text, excusable=not check.omitted)
                   for text in texts)
    if not check.omitted:
        return listed
    return listed + (Verdict(rule, number, "unchecked", f"undecided: volta omitted {check.omitted} witnesses of "
                                                        f"{check_name} after the {len(check.witnesses)} listed"),)


def _graph_rule(run: VoltaLog, number: int, rule: str, check_name: str) -> tuple[Verdict, ...]:
    """The rule's verdicts: one rejection per distinct witness, so the baseline check compares each one."""
    check = run.checks.get(check_name)
    if check is None:
        return (Verdict(rule, number, "unchecked", f"volta did not run its check of {check_name}"),)
    aborted = f"; the run aborted at {run.abort}" if run.abort else ""
    # Where the run itself stopped on this rule's defect: a site of its own.
    if rule == "lds_race":
        stopped = run.abort if re.search(r": LDS race at ", run.abort) and not _LANES_WRITE_ONE_WORD.search(run.abort) \
            else ""
    else:
        # Volta reports a deadlock by its count of blocked threads only: with
        # no barrier or instruction to name, two different deadlocks would
        # match each other (across layouts and against the baseline), so a
        # deadlock alone leaves the rule unverified rather than rejected.
        stopped = run.deadlock if _DEADLOCK_SITE.search(run.deadlock) else ""
    also = (Verdict(rule, number, "rejected", stopped),) if stopped else ()
    status, witness = "", ""
    if check.status == "FAIL":
        if rule == "lds_race":
            read_writes = _distinct(conflict_text(*w) for w in check.witnesses if _WRITE_WRITE.match(w[0]) is None)
            if read_writes:
                return _listed(rule, number, check_name, check, read_writes, aborted) + also
            if check.witnesses:
                first = conflict_text(*check.witnesses[0])
                status = "unchecked"
                witness = (f"undecided: volta omitted {check.omitted} more conflicts after {first}" if check.omitted
                           else f"{WAW_UNVERIFIED}: {first}")
            else:
                status, witness = "unchecked", f"volta failed {check_name} without naming a witness"
        else:
            texts = []
            for text, events, sources in check.witnesses:
                violation = _EPOCH.match(text)
                if violation is not None:
                    text = (f"generation {violation[2]} of barrier {violation[1]}"
                            f" is not separated from generation {violation[3]}")
                # Each event with the thread that made it: two threads' violations stay apart.
                texts.append(text + (": " + ", ".join(f"`{e}` ({s})" for e, s in zip(events, sources))
                                     if events else ""))
            if texts:
                return _listed(rule, number, check_name, check, _distinct(texts), aborted) + also
            # A failure that names no witness would match any other one.
            status, witness = "unchecked", f"volta failed {check_name} without naming a witness"
    if stopped:
        return also
    if status:
        return (Verdict(rule, number, status, witness + aborted),)
    if rule == "lds_race" and _LANES_WRITE_ONE_WORD.search(run.abort):
        return (Verdict(rule, number, "unchecked", f"{WAW_UNVERIFIED}: the run aborted at {run.abort}"),)
    if run.incomplete:
        return (Verdict(rule, number, "unchecked", run.incomplete),)
    if check.status == "UNKNOWN":
        return (Verdict(rule, number, "unchecked", "unknown: " + "; ".join(text for text, _, _ in check.witnesses)),)
    return (Verdict(rule, number, "proved"),)


def _abort_rule(run: VoltaLog, number: int, rule: str, defect: bool) -> Verdict:
    if run.abort and defect:
        return Verdict(rule, number, "rejected", run.abort)
    if run.incomplete:
        return Verdict(rule, number, "unchecked", run.incomplete)
    return Verdict(rule, number, "proved")


def judge(run: VoltaLog) -> tuple[Verdict, ...]:
    """VR1-VR6 for one Volta run (a rule rejected at several sites has a verdict per site)."""
    names = ("lds_race", "barrier_epoch", "pending_read", "lds_bounds", "lds_uninitialized_read", "global_bounds")
    if run.failure:
        return tuple(Verdict(name, number, "unchecked", run.failure) for number, name in enumerate(names, 1))
    pending = re.search(r": (?:scalar|vector) register \S+ (?:in lane \d+ )?has a pending load$", run.abort)
    lds = re.search(r": LDS access at 0x([0-9a-f]+) is misaligned or outside the (\d+)-byte allocation$", run.abort)
    lds_defect = lds is not None and (int(lds[1], 16) % 4 == 0 or int(lds[1], 16) >= int(lds[2]))
    uninitialized = re.search(r": LDS read at 0x[0-9a-f]+ of a word no wave has written$", run.abort)
    global_access = re.search(r": 4-byte (read|write) at 0x([0-9a-f]+) is not an element of an (?:input|output) "
                              r"array$", run.abort)
    global_defect = global_access is not None and run.is_past_an_array(int(global_access[2], 16))
    relocated = run.relocated(int(global_access[2], 16)) if global_defect else ""
    if uninitialized:
        vr5 = Verdict(names[4], 5, "unchecked", f"uninitialized-read: {run.abort}")
    elif run.incomplete:
        vr5 = Verdict(names[4], 5, "unchecked", run.incomplete)
    else:
        vr5 = Verdict(names[4], 5, "proved")
    verdicts = (
        *_graph_rule(run, 1, names[0], "memory-conflict freedom"),
        *_graph_rule(run, 2, names[1], "barrier epochs (named barriers)"),
        _abort_rule(run, 3, names[2], pending is not None),
        _abort_rule(run, 4, names[3], lds_defect),
        vr5,
        Verdict(names[5], 6, "unchecked", relocated) if relocated else _abort_rule(run, 6, names[5], global_defect),
    )
    unread = sorted(name for name, check in run.checks.items()
                    if check.status != "PASS" and name not in _RULE_CHECKS)
    if run.conclusion == "UNKNOWN" or unread:
        # Volta did not verify the launch: a check it could not decide, or one
        # no rule reads (resource lifetime) that failed. A rule's own
        # rejection stands; nothing else is proved.
        why = f"unknown: volta concluded {run.conclusion}" + (f" ({', '.join(unread)})" if unread else "")
        verdicts = tuple(Verdict(item.rule, item.number, "unchecked", why) if item.status == "proved" else item
                         for item in verdicts)
    return _with_kernel_lines(_with_array_sites(verdicts, run.arrays), run.kernel_line)


# A deadlock report that names where the threads are blocked.
_DEADLOCK_SITE = re.compile(r"\b(?:instruction|barrier|line) \d+")

# A global address in an abort ("4-byte read at 0x...") or a conflict ("at Global 0x...").
_GLOBAL_ACCESS = re.compile(r"(\d+-byte (?:read|write) at |\bGlobal )0x([0-9a-fA-F]+)")


def _relative_to_arrays(text: str, arrays: Sequence[tuple[int, int]]) -> str:
    """``text`` with each global address as its array and the offset into it (``a1+0x40``).

    Arrays are laid out in argument order, so the same name is the same
    allocation of the launch in any layout; an address past an array's end
    (up to the next alignment boundary) is named from that array.
    """
    def named(match: re.Match[str]) -> str:
        address = int(match[2], 16)
        # An array that holds the address, else the nearest one below whose
        # alignment block it is in (arrays share a block in the captured layout).
        inside = [index for index, (start, end) in enumerate(arrays) if start <= address < end]
        past = sorted((start, index) for index, (start, end) in enumerate(arrays)
                      if start <= address < max(end, (end // ARRAY_ALIGNMENT + 1) * ARRAY_ALIGNMENT))
        index = inside[0] if inside else past[-1][1] if past else None
        if index is None:
            return match[0]
        return f"{match[1]}a{index}+{address - arrays[index][0]:#x}"

    return _GLOBAL_ACCESS.sub(named, text)


def finding_location(item: Verdict) -> str:
    """Where a rejected rule's defect is, stably across runs of the same code.

    The instruction a run stopped at with what it did there (the register and
    lane of a pending read, the LDS offset of an access outside the
    allocation), or else the witness. Only global addresses are masked, since
    they move with the allocation layout; the assembly (and so its line and
    instruction numbers, and immediates) and LDS offsets are the code object's.
    """
    text = item.detail if re.match(r"instruction \d+: ", item.detail) is not None and not item.site \
        else item.site or item.detail
    return f"VR{item.number}@" + _GLOBAL_ACCESS.sub(r"\g<1>0x?", text)[:400]


def _with_array_sites(verdicts: tuple[Verdict, ...], arrays: Sequence[tuple[int, int]]) -> tuple[Verdict, ...]:
    """Rejections that name a global address get it as an array and offset in their site."""
    result = []
    for item in verdicts:
        text = item.site or item.detail
        if item.status == "rejected" and _GLOBAL_ACCESS.search(text):
            item = replace(item, site=_relative_to_arrays(text, arrays))
        result.append(item)
    return tuple(result)


def _distinct_verdicts(verdicts: tuple[Verdict, ...]) -> tuple[Verdict, ...]:
    """``verdicts`` without a repeated rejection (the same rule at the same site)."""
    seen: dict[tuple[str, str], int] = {}
    result = []
    for item in verdicts:
        if item.status == "rejected":
            key = (item.rule, finding_location(item))
            if key in seen:
                # A repeat from a run that left witnesses unnamed keeps the
                # site unexcusable, whichever run is listed first.
                if not item.excusable and result[seen[key]].excusable:
                    result[seen[key]] = replace(result[seen[key]], excusable=False)
                continue
            seen[key] = len(result)
        result.append(item)
    return tuple(result)


_SOURCE_LINE = re.compile(r"\bline (\d+): ")


def _with_kernel_lines(verdicts: tuple[Verdict, ...], start: int) -> tuple[Verdict, ...]:
    """Sites whose witness lines are counted from the kernel's label (``line +12:``).

    Volta numbers a witness's instruction by its line in the whole code
    object's assembly, which moves when code before the kernel changes; the
    detail keeps the line in the analysed assembly.
    """
    if not start:
        return verdicts
    return tuple(replace(item, site=_SOURCE_LINE.sub(lambda match: f"line {int(match[1]) - start:+d}: ", item.site))
                 if item.site else item for item in verdicts)


_WITNESS_QUOTED = re.compile(r"`([^`]*)`")
_WITNESS_LINE = re.compile(r"^line [+-]?\d+: ")
_WITNESS_THREAD = re.compile(r" \((?:t\d+|async op \d+|generation \d+)\)")
# An address, an offset or a count: 0x100, a masked global (0x?), an array offset (a0+0x10), a barrier number.
_WITNESS_NUMBER = re.compile(r"(?<![\w?])(?:a\d+\+)?(?:0x[0-9a-fA-F?]+|\d+)(?![\w?])")


_WITNESS_BARRIER = re.compile(r"(\bbarrier \d+\b)")


def _witness(location: str, barriers: bool = False) -> tuple[str, list[str], list[str]] | None:
    """A witness location as its rule, the text around its instructions and the instructions.

    The text is without the byte and the threads behind the accesses (numbers
    masked, thread tags removed). With ``barriers``, the number of a barrier
    stays: it says which barrier of the kernel a generation violation is
    about, where the generations are instances of it. ``None`` for a location
    that names no instruction (the position a run stopped at), or one cut
    inside an instruction, which names it only in part.
    """
    rule, at, witness = location.partition("@")
    pieces = _WITNESS_QUOTED.split(witness)   # text, instruction, text, instruction, ..., text
    if not at or len(pieces) < 3 or location.count("`") % 2:
        return None

    def masked(piece: str) -> str:
        piece = _WITNESS_THREAD.sub("", piece)
        if not barriers:
            return _WITNESS_NUMBER.sub("#", piece)
        return "".join(part if index % 2 else _WITNESS_NUMBER.sub("#", part)
                       for index, part in enumerate(_WITNESS_BARRIER.split(piece)))

    return rule + at, [masked(piece) for piece in pieces[::2]], pieces[1::2]


def _joined(prefix: str, texts: list[str], instructions: list[str]) -> str:
    return prefix + "".join(text + (f"`{instructions[index]}`" if index < len(instructions) else "")
                            for index, text in enumerate(texts))


def finding_site(location: str) -> str:
    """The instructions a witness lies between: its location without the byte and the threads.

    Volta lists a witness per byte and per pair of threads, so one pair of
    instructions can have several: they are one defect in the code, the
    missing synchronization between the two. Violations at two barriers of
    the kernel are two, also between the same instructions. ``""`` for a
    location that names no instruction.
    """
    parts = _witness(location, barriers=True)
    return "" if parts is None else _joined(*parts)


def finding_pattern(location: str) -> str:
    """What a witness shows without where: its rule and conflict, and each instruction by name.

    ``""`` for a location that names no instruction (the position a run
    stopped at): only the same position matches it. Line numbers, operands,
    addresses, offsets and the threads behind the accesses are left out, so a
    candidate whose kernel was laid out differently has the same pattern for
    the same conflict between the same instructions.
    """
    parts = _witness(location)
    if parts is None:
        return ""
    names = [instruction_name(_WITNESS_LINE.sub("", item)) for item in parts[2]]
    return _joined(parts[0], parts[1], names) if all(names) else ""


def _comparison_keys(item: Verdict) -> dict[str, str]:
    """``BASELINE_SITE`` and ``BASELINE_PATTERN`` of a rejection whose witness names its instructions.

    The site is the pair of instructions with their lines, so the witnesses
    between one pair are one finding in the baseline comparison. A rejection
    that names no instruction has neither and matches only at its location.
    """
    location = finding_location(item)
    site, pattern = finding_site(location), finding_pattern(location)
    return {**({BASELINE_SITE: site} if site else {}), **({BASELINE_PATTERN: pattern} if pattern else {})}


def judged_result(verdicts: tuple[Verdict, ...], kernel: str) -> ParseResult:
    # The baseline comparison matches on kind, kernel and site (the pair of
    # instructions a witness lies between, or the location), so the location
    # names the defect, not just its rule: a baseline defect must not excuse
    # a different one of the same rule in the candidate. Where the
    # candidate's code moved it matches on the pattern (the same conflict
    # between the same instructions), one baseline pair for each of its own.
    # A witness from a list Volta cut short is marked: in a candidate it is
    # never excused, and in a baseline it stands only where it is.
    rejected = [item for item in verdicts if item.status == "rejected"]
    if rejected:
        findings = tuple(
            FindingRecord(kind=f"volta-{item.rule}", message=f"Volta VR{item.number} {item.rule}: {item.detail}"[:2000],
                          kernel=kernel, location=finding_location(item),
                          metadata={"rule": f"VR{item.number}", "detail": item.detail[:2000],
                                    **({} if item.excusable else {BASELINE_EXCUSABLE: False}),
                                    **_comparison_keys(item)})
            for item in rejected)
        return ParseResult(FINDING, findings, "volta_rejected", attested=True)
    unchecked = [item for item in verdicts if item.status == "unchecked"]
    # VR5 is never decided; an otherwise complete run is clean.
    decisive = [item for item in unchecked if item.rule != "lds_uninitialized_read"]
    if decisive:
        reasons = sorted({f"VR{item.number} {item.detail.partition(':')[0]}" for item in decisive})
        return ParseResult(INCONCLUSIVE, reason_code="volta_unchecked", details="; ".join(reasons)[:4000],
                           attested=True)
    return ParseResult(PASS, reason_code="volta_proved", attested=True)


def _arrays(config: dict) -> tuple[tuple[int, int], ...]:
    extents = []
    for array in config.get("arrays", []):
        base = int(str(array["base"]), 16)
        extents.append((base, base + 4 * int(array["shape"][0])))
    return tuple(extents)


def _input_mismatch(output: Path, entry: dict, capsule: ReplayCapsule) -> str:
    """Why the analysed files are not the capsule's launch, or an empty string when they are.

    The capsule, the assembly and the launch description must be the files the
    entry point analysed (their digests), and the description must be the one
    the capsule's launch gives (recomputed here), so a verdict is never read
    for another launch of the same code.
    """
    from src.tools.arena_eval import codeobject

    from ..adapters import volta as volta_adapter

    for name, digest in (("capsule", "capsule_sha256"), ("isa", "isa_sha256"), ("launch_config", "launch_config_sha256")):
        if not entry.get(name) or not entry.get(digest):
            return f"the entry does not record the analysed {name}"
        if hashlib.sha256(v3_tools.artifact_file(output, entry[name]).read_bytes()).hexdigest() != entry[digest]:
            return f"the analysed {name} changed"
    code = capsule.resolve(capsule.code_object.path).read_bytes()
    info = codeobject.kernels(code)[capsule.code_object.kernel_name]
    # An allocation is an output when the launch changed its bytes, or when a
    # run stopped writing it as an input and the entry point described it again.
    written = entry.get("written_allocations") or []
    if not isinstance(written, list) or not all(isinstance(item, str) for item in written):
        return "the entry's written allocations are not a list of allocation ids"
    expected = volta_adapter.launch_config(
        capsule, info, {**volta_adapter.changed_allocations(capsule), **dict.fromkeys(written, True)})
    if json.loads((output / entry["launch_config"]).read_text(encoding="utf-8")) != expected:
        return "the analysed launch description is not the capsule's launch"
    return ""


def _description(capsule: ReplayCapsule) -> tuple[dict, list[str]]:
    """The capsule's launch description and the allocation (or scratch) of each of its arrays."""
    from src.tools.arena_eval import codeobject

    from ..adapters import volta as volta_adapter

    code = capsule.resolve(capsule.code_object.path).read_bytes()
    info = codeobject.kernels(code)[capsule.code_object.kernel_name]
    return volta_adapter.describe_launch(capsule, info, volta_adapter.changed_allocations(capsule))


def _launch_key(capsule: ReplayCapsule) -> str:
    """The key the entry point deduplicates launches on: code object and launch description."""
    from ..adapters import volta as volta_adapter

    return volta_adapter.launch_key(capsule.code_object.sha256, _description(capsule)[0])


def _captured_extents(capsule: ReplayCapsule) -> tuple[tuple[int, int] | None, ...]:
    """Each analysed array's extent where the capture read it (``None`` for scratch); see :class:`VoltaLog`."""
    from ..adapters import volta as volta_adapter

    sizes = {item.id: item.byte_size for item in capsule.allocations}
    extents = []
    for key in _description(capsule)[1]:
        start = volta_adapter.captured_address(key) if key in sizes else None
        extents.append(None if start is None else (start, start + sizes[key]))
    return tuple(extents)


def _duplicate_problem(output: Path, entry: dict, captured: dict, verified: dict) -> str:
    """Why a launch the entry point did not analyse is not the identical launch it names, at the same
    captured addresses (its verdict is then that launch's), or "" when it is."""
    twin = entry.get("duplicate_of")
    if twin not in verified:
        return f"the launch it repeats ({twin}) was not verified"
    try:
        capsule = ReplayCapsule.load(output / entry["capsule"], verify_files=True)
        if captured.get(entry["directory"]) != capsule.code_object.sha256:
            return "the capsule's code object is not the captured one"
        problem = v3_tools.capsule_digest_mismatch(output, entry) or v3_tools.capsule_mismatch(output, entry, capsule)
        if problem:
            return problem
        key, twin_extents = verified[twin]
        if _launch_key(capsule) != key:
            return f"the launch is not identical to {twin}, the one analysed"
        if _captured_extents(capsule) != twin_extents:
            # VR6 and the run at the captured addresses depend on them.
            return f"its allocations lie at other addresses than {twin}'s"
    except (OSError, ValueError, KeyError, TypeError, CapsuleValidationError) as error:
        return f"{type(error).__name__}: {error}"[:600]
    return ""


def _judged_runs(runs: list[VoltaLog], kernel: str, confirms: list[VoltaLog | None],
                 unconfirmed: str = "") -> tuple[ParseResult | None, str]:
    """The verdict of a launch's runs (earlier runs a repeat replaced, then the last), or why there is none.

    ``confirms[i]`` is ``runs[i]``'s description run with every allocation at
    its captured address. A rule is proved only when the last run's proved
    it too, and a rejection counts only when its own run's rejects the same
    rule at the same instruction and access; any other verdict is unverified
    (``unconfirmed`` says why when there is no such run).
    """
    indexed: dict[int, tuple[str, dict, set, dict]] = {}

    def index(confirm: VoltaLog | None) -> tuple[str, dict, set, dict]:
        """A confirming run's verdicts, judged once: (why it confirms nothing, rejections' keys, proved
        rules, rejections by rule)."""
        if id(confirm) not in indexed:
            if confirm is None or confirm.failure:
                why = unconfirmed or "no run at the captured addresses" if confirm is None else \
                    f"the run at the captured addresses did not conclude ({confirm.failure})"
                indexed[id(confirm)] = (why, {}, set(), {})
            else:
                there = judge(confirm)
                # A rule whose witnesses this run listed incompletely: what it
                # confirms is no more excusable than what it found.
                incomplete = {other.rule for other in there if not other.excusable}
                indexed[id(confirm)] = (
                    "", {_confirmation_key(other, confirm.captured): other.rule not in incomplete
                         for other in there if other.status == "rejected"},
                    {other.rule for other in there if other.status == "proved"},
                    {other.rule: other for other in there if other.status == "rejected"})
        return indexed[id(confirm)]

    def agreed(item: Verdict, run: VoltaLog, confirm: VoltaLog | None) -> Verdict:
        why, found, proved, rejected = index(confirm)
        key = _confirmation_key(item, run.captured) if item.status == "rejected" else None
        if key is not None and key in found:
            return item if found[key] else replace(item, excusable=False)
        if key is not None:
            detail = why or "the run at the captured addresses did not reproduce it"
        elif item.status == "proved" and item.rule not in proved:
            detail = why or (f"the run at the captured addresses rejected it: "
                             f"{rejected[item.rule].site or rejected[item.rule].detail}" if item.rule in rejected
                             else "the run at the captured addresses did not prove it")
        else:
            return item
        return Verdict(item.rule, item.number, "unchecked", f"unconfirmed: {detail}"[:2000])

    confirms = list(confirms) + [None] * (len(runs) - len(confirms))
    # What an earlier run found before it stopped is a witness too.
    earlier = [agreed(item, run, confirm) for run, confirm in zip(runs[:-1], confirms[:-1]) if not run.failure
               for item in judge(run) if item.status == "rejected"]
    run = runs[-1]
    if run.failure and not earlier:
        return None, f"{kernel}: {run.failure}"
    verdicts = tuple(agreed(item, run, confirms[-1]) for item in (() if run.failure else judge(run)))
    return judged_result(_distinct_verdicts(verdicts + tuple(earlier)), kernel), ""


def _confirmation_key(item: Verdict, captured: tuple[tuple[int, int] | None, ...]) -> tuple[str, str]:
    """A rejection's rule and site with each global access at the address the GPU would have used.

    The two layouts can name one access by different arrays (an overrun past
    a neighbour is named from the nearest array below it), so each array and
    offset is taken back to the captured addresses: a rejection is confirmed
    by the same rule at the same instruction, the same access and the same
    LDS offsets.
    """
    def device(match: re.Match[str]) -> str:
        index = int(match[1])
        extent = captured[index] if index < len(captured) else None
        return match[0] if extent is None else f"@{extent[0] + int(match[2], 16):#x}"

    return item.rule, re.sub(r"\ba(\d+)\+0x([0-9a-f]+)", device, finding_location(item))


def _confirm_log(output: Path, entry: dict, capsule: ReplayCapsule, line: int,
                 extents: tuple[tuple[int, int] | None, ...]) -> tuple[VoltaLog | None, str]:
    """The entry's run at the captured addresses, checked to be the capsule's launch, or why there is none."""
    from src.tools.arena_eval import codeobject

    from ..adapters import volta as volta_adapter

    confirm = entry.get("confirm")
    if confirm is None:
        return None, ""
    if not isinstance(confirm, dict) or not confirm.get("launch_config") or not confirm.get("launch_config_sha256"):
        return None, "the entry does not record the run at the captured addresses"
    path = v3_tools.artifact_file(output, confirm["launch_config"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != confirm["launch_config_sha256"]:
        return None, "the description of the run at the captured addresses changed"
    code = capsule.resolve(capsule.code_object.path).read_bytes()
    info = codeobject.kernels(code)[capsule.code_object.kernel_name]
    written = dict.fromkeys(entry.get("written_allocations") or [], True)
    expected = volta_adapter.launch_config(capsule, info, {**volta_adapter.changed_allocations(capsule), **written},
                                           exact=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config != expected:
        return None, "the run at the captured addresses is not the capsule's launch"
    return read_log(v3_tools.verified_text(output, confirm.get("log"), confirm.get("log_sha256")), confirm.get("returncode"),
                    _arrays(config), str(confirm.get("failure") or ""), line, extents), ""


# ---------------------------------------------------------------- plugin


def volta_engine(context: ToolContext) -> CapabilityCheck:
    if not aka_v3.is_v3(context):
        return blocked_check(CapabilityState.NOT_APPLICABLE, "volta_requires_v3_runner",
                             "Volta analyses launches captured by the schema-v3 workspace runner; this task has none.")
    return v3_tools._engine(context, "volta", {"triton", "gluon", "hip", "flydsl", "asm"}, {})


class VoltaPlugin:
    name = ToolName.VOLTA.value
    version = "1"
    baseline_check = True
    # Volta runs on the CPU after one GPU capture; the entry point bounds the
    # analysis inside this deadline.
    timeout_s = 1800
    analysis_budget_s = 900

    def assess(self, context: ToolContext, runtime: CapabilityCheck) -> ToolCapability:
        return v3_tools.capability(self, context, runtime, volta_engine(context))

    def build_invocation(self, context: ToolContext) -> ToolInvocation:
        binary = sidecar_path(context, "volta_binary", required=True)
        budget = int(context.options.get("analysis_budget_s", self.analysis_budget_s))
        invocation = v3_tools.entrypoint_invocation(
            self, context, "volta", ["--volta", str(binary), "--analysis-budget", str(budget)])
        return invocation

    def parse(self, context: ToolContext, execution) -> ToolRunResult:
        if execution.timed_out:
            return parsed_to_run_result(self.name, ParseResult(TOOL_ERROR, reason_code="volta_v3_timeout"), execution)
        index, manifest, problem = v3_tools._load_index(context, "volta")
        if problem is not None:
            return parsed_to_run_result(self.name, problem, v3_tools.index_problem(execution, index),
                                        metadata=v3_tools._metadata(index, []))
        output = v3_tools._output_dir(context, "volta")
        captured = {item["directory"]: launch_code_object_sha256(item) for item in manifest.get("launches", [])}
        parsed, seconds, crashed = [], 0.0, 0
        unverified = list(index.get("skipped") or []) + v3_tools.unaccounted(manifest, index)
        # analysed launch -> description key, runs, run at the captured addresses, captured extents
        verified: dict[str, tuple[str, list[VoltaLog], VoltaLog | None, tuple]] = {}
        duplicates = []
        for entry in index.get("entries", []):
            if "duplicate_of" in entry:
                duplicates.append(entry)
                continue
            if "error" in entry:
                unverified.append(f"{entry.get('directory')}: {entry['error']}")
                continue
            try:
                capsule = ReplayCapsule.load(output / entry["capsule"], verify_files=True)
            except (OSError, ValueError, CapsuleValidationError) as error:
                unverified.append(f"{entry['directory']}: capsule revalidation failed: {error}")
                continue
            if captured.get(entry["directory"]) != capsule.code_object.sha256 or \
                    entry.get("code_object_sha256") != capsule.code_object.sha256:
                unverified.append(f"{entry['directory']}: the analysed code object is not the captured one")
                continue
            try:
                mismatch = v3_tools.capsule_mismatch(output, entry, capsule)
            except (OSError, ValueError, TypeError) as error:
                mismatch = f"the launch record cannot be read: {error}"
            if mismatch:
                unverified.append(f"{entry['directory']}: {mismatch}")
                continue
            seconds += float(entry.get("seconds") or 0)
            kernel = capsule.code_object.kernel_name
            try:
                # Earlier runs a repeat replaced (an allocation described as
                # an input was written), each checked like the last one.
                attempts = entry.get("attempts") or []
                if not isinstance(attempts, list) or not all(isinstance(item, dict) for item in attempts):
                    raise ValueError("the entry's earlier runs are not a list of runs")
                # Each with its own run at the captured addresses, if any.
                runs = [{**entry, **attempt, "confirm": attempt.get("confirm")} for attempt in attempts] + [entry]
                seconds += sum(float(item["confirm"].get("seconds") or 0) for item in runs
                               if isinstance(item.get("confirm"), dict))
                problem = next((found for item in runs if (found := _input_mismatch(output, item, capsule))), "")
                if problem:
                    unverified.append(f"{entry['directory']}: {problem}")
                    continue
                key = _launch_key(capsule)
                extents = _captured_extents(capsule)
                line = kernel_line((output / entry["isa"]).read_text(encoding="utf-8", errors="replace"), kernel)
                # Each log must be the file the entry point wrote for that run.
                logs = [read_log(v3_tools.verified_text(output, item.get("log"), item.get("log_sha256")),
                                 item.get("returncode"),
                                 _arrays(json.loads(v3_tools.artifact_file(output, item["launch_config"])
                                                    .read_text(encoding="utf-8"))),
                                 str(item.get("failure") or ""), line, extents) for item in runs]
                checked = [_confirm_log(output, item, capsule, line, extents) for item in runs]
            except (OSError, ValueError, KeyError, TypeError) as error:
                unverified.append(f"{entry['directory']}: {type(error).__name__}: {error}"[:600])
                continue
            confirms = [confirm for confirm, _ in checked]
            result, problem = _judged_runs(logs, kernel, confirms, checked[-1][1])
            # A crash in either layout that left the launch without a verdict.
            crashed += (result is None or result.status == INCONCLUSIVE) and \
                any(item is not None and item.failure.startswith("crashed") for item in [*logs, *confirms])
            if result is None:
                unverified.append(f"{entry['directory']} {problem}"[:600])
                continue
            parsed.append(in_code_object(result, capsule.code_object.sha256))
            verified[entry["directory"]] = (key, extents)
        # A launch identical to an analysed one, at the same addresses, has
        # its verdict: it is covered, and its findings are not counted twice.
        repeats = 0
        for entry in duplicates:
            problem = _duplicate_problem(output, entry, captured, verified)
            if problem:
                unverified.append(f"{entry.get('directory')}: {problem}"[:600])
            else:
                repeats += 1
        metadata = {**v3_tools._metadata(index, parsed, manifest), "volta_version": index.get("volta_version"),
                    "analysis_seconds": round(seconds, 1), "repeated_launches": repeats}
        # When time limits left no launch with a verdict (in both layouts), the
        # tool timed out: that blocks a baseline promotion.
        execution = v3_tools.with_timeout(execution, parsed, index.get("entries", []), metadata)
        result = v3_tools.aggregate("volta", parsed, unverified)
        # A solver that crashed (exited without a conclusion) and left no
        # launch with a verdict is a tool error, not an unsupported kernel: it
        # blocks a baseline promotion, and scoring still records it unverified.
        if crashed and result.status == INCONCLUSIVE and not any(item.status in (PASS, FINDING) for item in parsed):
            metadata["crashed_launches"] = crashed
            result = ParseResult(TOOL_ERROR, reason_code="volta_v3_solver_crashed", details=result.details)
        return parsed_to_run_result(self.name, result, execution, metadata=metadata)


__all__ = ["VoltaLog", "VoltaLogError", "VoltaPlugin", "Verdict", "finding_location", "finding_pattern",
           "finding_site", "judge", "judged_result",
           "kernel_line", "read_log",
           "volta_engine"]
