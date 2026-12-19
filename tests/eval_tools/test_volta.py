"""Volta: launch descriptions, the VR1-VR6 judgement and the plugin's parse."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from src.eval_tools.adapters import volta as volta_adapter
from src.eval_tools.adapters.aka_v3_capsules import build_capsule
from src.eval_tools.adapters.replay_capsule import ReplayCapsule
from src.eval_tools.contracts import CapabilityCheck, CapabilityState, ExecutionStatus, FindingStatus
from src.eval_tools.plugins import get_plugin
from src.eval_tools.plugins import volta as volta_plugin
from src.eval_tools.plugins.volta import VoltaLog, VoltaLogError, judge, judged_result, kernel_line, read_log
from src.tools.arena_eval import codeobject
from tests.eval_tools.test_hip_launch_capture import (
    _DESTINATION, _SOURCE, _copy_buffer, _record_copy, recorded_copy_capsule)
from tests.eval_tools.test_v3_sanitizers import execution, v3_context

# The check table `volta solve` prints for an AMD kernel, then its conclusion.
_CHECKS = (
    "barrier epochs (named barriers) (Algorithm 1)",
    "memory-conflict freedom (Algorithm 3)",
    "resource lifetime (Algorithm 7)",
)
_READ_AFTER_WRITE = """\
      MemoryConflict { kind: WriteRead, location: ByteLocation { space: Shared, addr: 256 }, earlier: EventId(67), later: EventId(136) }
        e67 async op 1   line 348: ds_write_b32 v1, v2
        e136 async op 2   line 352: ds_read_b32 v0, v0
"""
_ONE_STORE_TWO_LANES = """\
      MemoryConflict { kind: WriteWrite, location: ByteLocation { space: Shared, addr: 0 }, earlier: EventId(9), later: EventId(10) }
        e9 async op 3   line 440: ds_write_b32 v21, v19
        e10 async op 3   line 440: ds_write_b32 v21, v19
"""
_EPOCH = """\
      EpochViolation { barrier: SyncObjectId(0), generation: GenerationId(0), next: GenerationId(1), synchronization: EventId(70), operation: EventId(140), predecessor: Some(EventId(139)) }
        e70 generation 0  line 18: s_barrier
        e140 t1           line 20: ds_write_b32 v1, v2
"""


def volta_log(failed: dict[str, str] | None = None, abort: str = "", deadlock: bool = False,
              unknown: tuple[str, ...] = ()) -> tuple[str, int]:
    failed = failed or {}
    lines = ["kernel.s: AMD gfx950 kernel", f"  no outputs: {abort}" if abort else "  output 'a1': 4 element(s)",
             "kernel: graph verification"]
    for check in _CHECKS:
        witness = next((text for name, text in failed.items() if check.startswith(name)), None)
        status = "FAIL" if witness is not None else "UNKNOWN" if any(check.startswith(n) for n in unknown) else "PASS"
        lines.append(f"  {check:<55} {status}")
        lines += (witness or "").splitlines()
    if deadlock:
        lines.append("  trace: deadlock, 2 blocked thread(s)")
    conclusion = "REJECTED" if failed or deadlock else "UNKNOWN" if abort or unknown else "VERIFIED"
    lines.append(f"GRAPH VERIFICATION: {conclusion} (no equivalence check requested)")
    return "\n".join(lines) + "\n", {"VERIFIED": 0, "REJECTED": 1, "UNKNOWN": 2}[conclusion]


def statuses(log: str, returncode: int, arrays=((0x10000, 0x10010),)) -> dict[str, str]:
    return {verdict.rule: verdict.status for verdict in judge(read_log(log, returncode, arrays))}


_RULES = ("lds_race", "barrier_epoch", "pending_read", "lds_bounds", "lds_uninitialized_read", "global_bounds")


def test_a_verified_run_proves_every_rule_and_is_clean():
    log, code = volta_log()
    assert set(statuses(log, code).values()) == {"proved"}
    assert judged_result(judge(read_log(log, code, ())), "k").status == "pass"


def test_a_read_after_write_lds_conflict_rejects_vr1_with_a_stable_location():
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    assert statuses(log, code) == dict.fromkeys(_RULES, "proved") | {"lds_race": "rejected"}
    result = judged_result(judge(read_log(log, code, ())), "k")
    (finding,) = result.findings
    # The location names the defect, its LDS offset included, not just the rule.
    assert finding.kind == "volta-lds_race" and finding.kernel == "k"
    assert finding.location == ("VR1@WriteRead conflict at Shared 0x100 between `line 348: ds_write_b32 v1, v2`"
                                " (async op 1) and `line 352: ds_read_b32 v0, v0` (async op 2)")
    assert "WriteRead conflict at Shared 0x100" in finding.message
    assert "ds_write_b32 v1, v2" in finding.metadata["detail"]


def test_every_distinct_conflict_is_its_own_finding():
    second = _READ_AFTER_WRITE.replace("addr: 256", "addr: 512").replace("line 352", "line 360")
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE + second + _READ_AFTER_WRITE})
    result = judged_result(judge(read_log(log, code, ())), "k")
    # A baseline that shares the first conflict cannot excuse the second.
    assert [item.location for item in result.findings] == [
        "VR1@WriteRead conflict at Shared 0x100 between `line 348: ds_write_b32 v1, v2` (async op 1) and "
        "`line 352: ds_read_b32 v0, v0` (async op 2)",
        "VR1@WriteRead conflict at Shared 0x200 between `line 348: ds_write_b32 v1, v2` (async op 1) and "
        "`line 360: ds_read_b32 v0, v0` (async op 2)"]
    # Nor does one between other threads on the same instructions and byte.
    threads = _READ_AFTER_WRITE.replace("async op 1", "t3   ").replace("async op 2", "t70  ")
    others = threads.replace("t3   ", "t5   ").replace("t70  ", "t72  ")
    log, code = volta_log({"memory-conflict freedom": threads + others})
    assert len(judged_result(judge(read_log(log, code, ())), "k").findings) == 2


def test_a_witness_pattern_names_the_conflict_and_its_instructions_without_positions():
    from src.eval_tools.plugins.volta import finding_pattern

    assert finding_pattern(
        "VR1@WriteRead conflict at Shared 0x4010 between `line +179: buffer_load_dwordx4 v1, s[12:15], s28 offen lds`"
        " (async op 16) and `line +243: ds_read_b128 v[26:29], v3 offset:15360` (async op 24)") == (
        "VR1@WriteRead conflict at Shared # between `buffer_load_dwordx4 lds` and `ds_read_b128`")
    assert finding_pattern("VR2@generation 0 of barrier 0 is not separated from generation 1: `line 18: s_barrier`"
                           " (generation 0), `line 20: ds_write_b32 v1, v2` (t1)") == (
        "VR2@generation # of barrier 0 is not separated from generation #: `s_barrier`, `ds_write_b32`")
    # The position a run stopped at names no instruction: only the same position matches it.
    assert finding_pattern("VR3@instruction 7: wave 0: vector register v1 in lane 0 has a pending load") == ""
    # A location cut inside an instruction names it only in part.
    assert finding_pattern("VR1@WriteRead conflict at Shared 0x100 between `line 348: ds_write_b32 v1, v2` (t3) and "
                           "`line 360: ds_read_b") == ""
    # A global address, as an array and offset or masked (it moves with the allocation layout), is no part of it.
    between = " between `line 9: global_store_dword v1, v2, s[0:1]` (t0) and `line +12: global_load_dword v3, v4` (t1)"
    assert finding_pattern("VR1@WriteRead conflict at Global a0+0x10" + between) == finding_pattern(
        "VR1@WriteRead conflict at Global 0x?" + between) == (
        "VR1@WriteRead conflict at Global # between `global_store_dword` and `global_load_dword`")


def test_a_witness_site_is_its_instructions_without_the_byte_and_the_threads():
    from src.eval_tools.plugins.volta import finding_site

    first = ("VR1@WriteRead conflict at Shared 0x100 between `line 348: ds_write_b32 v1, v2` (async op 1) and "
             "`line 352: ds_read_b32 v0, v0` (async op 2)")
    # Another byte, other threads: the same pair of instructions.
    assert finding_site(first) == finding_site(first.replace("0x100", "0x101").replace("async op 2", "t7")) == (
        "VR1@WriteRead conflict at Shared # between `line 348: ds_write_b32 v1, v2` and `line 352: ds_read_b32 v0, v0`")
    # Another line is another site.
    assert finding_site(first.replace("line 352", "line 372")) != finding_site(first)
    assert finding_site("VR3@instruction 7: wave 0: vector register v1 in lane 0 has a pending load") == ""
    # A generation violation says which barrier of the kernel it is about: two barriers between the same
    # instructions are two sites. The generations are instances of it, and are left out. The pattern keeps
    # the barrier too: a violation at one barrier is not the baseline's at another, wherever the code lies.
    from src.eval_tools.plugins.volta import finding_pattern
    epoch = ("VR2@generation 3 of barrier 0 is not separated from generation 4: `line 40: ds_write_b32 v1, v2` "
             "(generation 3), `line 44: ds_read_b32 v0, v0` (generation 4)")
    assert finding_site(epoch) == finding_site(epoch.replace("generation 3", "generation 5")) == (
        "VR2@generation # of barrier 0 is not separated from generation #: `line 40: ds_write_b32 v1, v2`, "
        "`line 44: ds_read_b32 v0, v0`")
    assert finding_site(epoch.replace("barrier 0", "barrier 1")) != finding_site(epoch)
    assert finding_pattern(epoch) == (
        "VR2@generation # of barrier 0 is not separated from generation #: `ds_write_b32`, `ds_read_b32`")
    assert finding_pattern(epoch.replace("barrier 0", "barrier 1")) != finding_pattern(epoch)
    assert finding_pattern(epoch.replace("generation 3", "generation 5")) == finding_pattern(epoch)


def test_violations_at_two_barriers_do_not_excuse_two_at_one_barrier():
    from src.eval_tools.contracts import BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE, Finding, FindingSeverity
    from src.eval_tools.manager import _baseline_reports_every
    from src.eval_tools.plugins.volta import finding_pattern, finding_site

    def violation(barrier: int, lines: tuple[int, int], code_object: str) -> Finding:
        location = (f"VR2@generation 0 of barrier {barrier} is not separated from generation 1: "
                    f"`line {lines[0]}: ds_write_b32 v1, v2` (generation 0), `line {lines[1]}: ds_read_b32 v0, v0` (t1)")
        return Finding(kind="volta-barrier_epoch", severity=FindingSeverity.ERROR, message="epoch",
                       locations=(location,),
                       metadata={"kernel": "k", BASELINE_SITE: finding_site(location),
                                 BASELINE_PATTERN: finding_pattern(location), BASELINE_OBJECT: code_object})

    b, c = "b" * 64, "c" * 64
    baseline = (violation(0, (40, 44), b), violation(1, (40, 44), b))
    # The candidate's code changed. It has the baseline's two violations, one at each barrier, at other lines.
    assert _baseline_reports_every((violation(0, (50, 54), c), violation(1, (50, 54), c)), baseline)
    # Two pairs of instructions at one barrier are not those two: the second barrier's violation is gone and
    # the first barrier has one the baseline lacks.
    assert not _baseline_reports_every((violation(0, (50, 54), c), violation(0, (60, 64), c)), baseline)
    assert not _baseline_reports_every((violation(0, (40, 44), c), violation(0, (60, 64), c)), baseline)


def test_a_conflict_in_a_kernel_that_moved_matches_the_baseline_by_pattern():
    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings, _units
    from src.eval_tools.plugins.base import parsed_to_run_result

    def findings(conflicts: str):
        log, code = volta_log({"memory-conflict freedom": conflicts})
        return parsed_to_run_result("volta", judged_result(judge(read_log(log, code, ())), "k"), execution()).findings

    baseline = findings(_READ_AFTER_WRITE)
    assert baseline[0].metadata[BASELINE_PATTERN] == (
        "VR1@WriteRead conflict at Shared # between `ds_write_b32` and `ds_read_b32`")
    assert baseline[0].metadata[BASELINE_SITE] == (
        "VR1@WriteRead conflict at Shared # between `line 348: ds_write_b32 v1, v2` and "
        "`line 352: ds_read_b32 v0, v0`")
    # The same conflict after the candidate changed the code before it: other
    # lines and registers, another LDS offset.
    moved = _READ_AFTER_WRITE.replace("line 348: ds_write_b32 v1, v2", "line 361: ds_write_b32 v7, v6").replace(
        "line 352: ds_read_b32 v0, v0", "line 367: ds_read_b32 v6, v6").replace("addr: 256", "addr: 512")
    assert findings(moved)[0].locations != baseline[0].locations
    assert _moved_findings(findings(moved), baseline) == findings(moved)
    # A second pair of instructions of the pattern, which the baseline has once, is the candidate's own.
    second = moved.replace("addr: 512", "addr: 768").replace("line 367", "line 380")
    assert len(findings(moved + second)) == 2 and not _baseline_reports_every(findings(moved + second), baseline)
    # So is a conflict between other instructions.
    other = moved.replace("ds_read_b32 v6, v6", "ds_read_b64 v6, v6")
    assert not _baseline_reports_every(findings(other), baseline)
    # Two witnesses between the baseline's instructions (two bytes) are one finding: they do not pay for a
    # conflict between another pair, which the candidate adds next to the one it keeps.
    two_bytes = findings(_READ_AFTER_WRITE + _READ_AFTER_WRITE.replace("addr: 256", "addr: 257"))
    assert len(two_bytes) == 2 and len(_units(two_bytes)) == 1
    added = _READ_AFTER_WRITE + _READ_AFTER_WRITE.replace("line 348", "line 368").replace("line 352", "line 372")
    assert len(findings(added)) == 2 and not _baseline_reports_every(findings(added), two_bytes)
    # Nor do they pay for the pair moved twice.
    twice = moved + moved.replace("line 361", "line 381").replace("line 367", "line 387")
    assert not _baseline_reports_every(findings(twice), two_bytes)
    # Both witnesses, moved together, are the baseline's; so is a third byte between its own instructions.
    both_moved = (moved + moved.replace("addr: 512", "addr: 513"))
    assert _baseline_reports_every(findings(both_moved), two_bytes)
    third = _READ_AFTER_WRITE + _READ_AFTER_WRITE.replace("addr: 256", "addr: 258")
    assert _moved_findings(findings(third), two_bytes) == ()


def test_witnesses_volta_did_not_list_leave_the_rule_unverified_and_the_listed_unexcusable():
    from dataclasses import replace

    from src.eval_tools.contracts import BASELINE_EXCUSABLE, BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE
    from src.eval_tools.manager import _baseline_reports_every
    from src.eval_tools.plugins.base import parsed_to_run_result

    b, c = "b" * 64, "c" * 64

    def placed(items, code_object):
        return tuple(replace(item, metadata={**item.metadata, BASELINE_OBJECT: code_object}) for item in items)

    def findings(conflicts: str, code_object: str = b):
        log, code = volta_log({"memory-conflict freedom": conflicts})
        return placed(parsed_to_run_result("volta", judged_result(judge(read_log(log, code, ())), "k"),
                                           execution()).findings, code_object)

    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE + "      ... (125 more)\n"})
    verdicts = judge(read_log(log, code, ()))
    # A count names no conflict: it is no finding, and it proves nothing.
    assert [item.status for item in verdicts if item.rule == "lds_race"] == ["rejected", "unchecked"]
    parsed = judged_result(verdicts, "k")
    assert [item.metadata.get(BASELINE_EXCUSABLE) for item in parsed.findings] == [False]
    unplaced = parsed_to_run_result("volta", parsed, execution()).findings
    cut = placed(unplaced, b)
    # With the list incomplete, even a baseline listing the same conflict does not excuse it.
    assert not _baseline_reports_every(cut, cut)
    listed = findings(_READ_AFTER_WRITE)
    assert BASELINE_EXCUSABLE not in listed[0].metadata and _baseline_reports_every(listed, cut)
    # Its own code object is where an incomplete list stands: without one it excuses nothing.
    assert not _baseline_reports_every(tuple(replace(item, metadata={
        key: value for key, value in item.metadata.items() if key != BASELINE_OBJECT}) for item in listed), unplaced)
    # The listed witness says where it is and between which instructions, like a complete one: the incomplete
    # list excuses that conflict where it is, not one that moved (what was cut off could be the moved one's).
    assert cut[0].metadata[BASELINE_SITE] == listed[0].metadata[BASELINE_SITE]
    assert cut[0].metadata[BASELINE_PATTERN] == listed[0].metadata[BASELINE_PATTERN]
    elsewhere = findings(_READ_AFTER_WRITE.replace("line 348", "line 361").replace("line 352", "line 367"), c)
    assert not _baseline_reports_every(elsewhere, cut) and _baseline_reports_every(elsewhere, listed)
    # A conflict the cut list names stays matched where it is while another, between other instructions of a
    # rule whose list is complete, moves.
    other = ("VR1@WriteRead conflict at Shared 0x200 between `line 400: ds_write_b64 v1, v2` (async op 1) and "
             "`line 404: ds_read_b64 v0, v0` (async op 2)")
    from tests.eval_tools.test_v3_sanitizers import _witness
    kept = _witness(listed[0].metadata[BASELINE_SITE], "0x100", listed[0].metadata[BASELINE_PATTERN], code_object=b)
    partial = _witness(listed[0].metadata[BASELINE_SITE], "0x100", listed[0].metadata[BASELINE_PATTERN],
                       complete=False, code_object=b)
    whole = _witness("pair 400/404", "0x200", "VR1@conflict between `ds_write_b64` and `ds_read_b64`", code_object=b)
    moved = _witness("pair 420/424", "0x200", "VR1@conflict between `ds_write_b64` and `ds_read_b64`", code_object=c)
    assert other and _baseline_reports_every((kept, moved), (partial, whole))
    # A failure that names no witness would match any other one: unverified.
    bare, code = volta_log({"memory-conflict freedom": ""})
    assert statuses(bare, code)["lds_race"] == "unchecked"


def test_conflicts_of_one_instruction_pair_on_different_lds_words_are_apart():
    other_word = _READ_AFTER_WRITE.replace("addr: 256", "addr: 512")
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE + other_word})
    locations = [item.location for item in judged_result(judge(read_log(log, code, ())), "k").findings]
    assert len(locations) == 2 and len(set(locations)) == 2


def test_only_global_addresses_are_masked():
    from src.eval_tools.plugins.volta import Verdict, finding_location

    assert finding_location(Verdict("lds_race", 1, "rejected", site="WriteRead conflict at Global 0x10010 between "
                                    "`line 9: global_store_dword v1, v2, s[0:1] offset:0x40`")) == (
        "VR1@WriteRead conflict at Global 0x? between `line 9: global_store_dword v1, v2, s[0:1] offset:0x40`")


def test_a_conflict_keeps_its_location_when_the_run_also_stopped():
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE},
                          abort="wave 0 aborted at instruction 3: unsupported instruction")
    (finding,) = judged_result(judge(read_log(log, code, ())), "k").findings
    assert finding.location.startswith("VR1@WriteRead conflict") and "aborted" not in finding.location


def test_lanes_of_one_store_writing_one_word_are_unverified_not_a_finding():
    log, code = volta_log({"memory-conflict freedom": _ONE_STORE_TWO_LANES})
    assert statuses(log, code)["lds_race"] == "unchecked"
    result = judged_result(judge(read_log(log, code, ())), "k")
    assert result.status == "inconclusive" and "VR1 waw-unverified" in result.details


def test_a_barrier_epoch_violation_rejects_vr2_and_a_bare_deadlock_leaves_it_unverified():
    log, code = volta_log({"barrier epochs (named barriers)": _EPOCH})
    verdicts = {verdict.rule: verdict for verdict in judge(read_log(log, code, ()))}
    assert verdicts["barrier_epoch"].status == "rejected"
    assert verdicts["barrier_epoch"].detail.startswith("generation 0 of barrier 0 is not separated from generation 1")
    # "2 blocked thread(s)" names no barrier or instruction: another deadlock would match it.
    log, code = volta_log(deadlock=True)
    assert statuses(log, code)["barrier_epoch"] == "unchecked"
    sited = log.replace("2 blocked thread(s)", "2 blocked thread(s) at barrier 0, instruction 12")
    assert statuses(sited, code)["barrier_epoch"] == "rejected"


@pytest.mark.parametrize("abort,rule", [
    ("wave 0 aborted at instruction 7: vector register v2 in lane 0 has a pending load", "pending_read"),
    ("wave 0 aborted at instruction 5: scalar register s0 has a pending load", "pending_read"),
    ("wave 1 aborted at instruction 8: LDS access at 0x100 is misaligned or outside the 256-byte allocation",
     "lds_bounds"),
    ("wave 1 aborted at instruction 6: 4-byte read at 0x10010 is not an element of an input array", "global_bounds"),
])
def test_a_run_stopped_at_a_defect_rejects_its_rule_and_leaves_the_others_unverified(abort, rule):
    log, code = volta_log(abort=abort)
    assert statuses(log, code) == dict.fromkeys(_RULES, "unchecked") | {rule: "rejected"}


def test_barrier_epoch_violations_of_two_threads_are_apart():
    other = _EPOCH.replace("e140 t1 ", "e141 t2 ")
    log, code = volta_log({"barrier epochs (named barriers)": _EPOCH + other})
    locations = [item.location for item in judged_result(judge(read_log(log, code, ())), "k").findings]
    assert len(locations) == 2 and "(t1)" in locations[0] and "(t2)" in locations[1]


def test_a_confirmation_that_lists_witnesses_incompletely_leaves_them_unexcusable():
    from src.eval_tools.contracts import BASELINE_EXCUSABLE
    from src.eval_tools.plugins.volta import _judged_runs

    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    there, there_code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE + "      ... (3 more)\n"})
    result, _ = _judged_runs([read_log(log, code, ())], "k", [read_log(there, there_code, ())])
    assert [item.metadata.get(BASELINE_EXCUSABLE) for item in result.findings] == [False]
    result, _ = _judged_runs([read_log(log, code, ())], "k", [read_log(log, code, ())])
    assert [item.metadata.get(BASELINE_EXCUSABLE) for item in result.findings] == [None]


def test_a_defect_a_run_stopped_at_is_located_at_its_instruction():
    log, code = volta_log(abort="wave 1 aborted at instruction 6: 4-byte read at 0x10010 is not an element of an "
                                "input array")
    (finding,) = judged_result(judge(read_log(log, code, ((0x10000, 0x10010),))), "k").findings
    assert finding.kind == "volta-global_bounds"
    # The address is named by its array and offset, which do not move with the layout; the wave is kept.
    assert finding.location == ("VR6@instruction 6: wave 1: 4-byte read at a0+0x10 is not an element of an "
                                "input array")
    other = log.replace("wave 1 aborted", "wave 2 aborted")
    (elsewhere,) = judged_result(judge(read_log(other, code, ((0x10000, 0x10010),))), "k").findings
    assert elsewhere.location != finding.location


def test_reads_past_different_arrays_at_one_instruction_are_apart():
    arrays = ((0x100100000, 0x100100010), (0x200200000, 0x200200010))  # each in its own 4 GiB block

    def location(address: int) -> str:
        log, code = volta_log(abort=f"wave 1 aborted at instruction 6: 4-byte read at {address:#x} is not an "
                                    "element of an input array")
        (finding,) = judged_result(judge(read_log(log, code, arrays)), "k").findings
        return finding.location

    assert location(0x100100010) != location(0x200200010)
    assert location(0x200200010).endswith("read at a1+0x10 is not an element of an input array")


def test_an_overflow_into_a_neighbouring_allocation_on_the_gpu_is_not_definite():
    # On the GPU a1 sat 0x100 bytes after a0's start; the layout moved it to
    # its own block. A read 0x100 bytes past a0 hit a1 there, padding here.
    arrays = ((0x100100000, 0x100100010), (0x200200000, 0x200200010))
    log, code = volta_log(abort="wave 1 aborted at instruction 6: 4-byte read at 0x100100100 is not an element of "
                                "an input array")
    adjacent = ((0x7F0000100000, 0x7F0000100010), (0x7F0000100100, 0x7F0000100110))
    verdicts = {item.rule: item for item in judge(read_log(log, code, arrays, captured=adjacent))}
    assert verdicts["global_bounds"].status == "unchecked"
    assert verdicts["global_bounds"].detail == "relocated: a0+0x100 is inside a1 (a1+0x0) at the captured addresses"
    assert judged_result(tuple(verdicts.values()), "k").status == "inconclusive"
    # Apart on the GPU too, or with no captured address (scratch): definite.
    apart = ((0x7F0000100000, 0x7F0000100010), (0x7F0000200000, 0x7F0000200010))
    for captured in (apart, (None, adjacent[1]), ()):
        assert judged_result(judge(read_log(log, code, arrays, captured=captured)), "k").status == "finding"


def test_the_captured_extents_follow_the_launch_description(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    extents = volta_plugin._captured_extents(capsule)
    description, keys = volta_plugin._description(capsule)
    assert extents and len(extents) == len(description["arrays"]) == len(keys)
    sizes = {item.id: item.byte_size for item in capsule.allocations}
    for key, extent in zip(keys, extents):
        start = volta_adapter.captured_address(key)
        assert extent == (start, start + sizes[key])


def test_defects_at_one_instruction_number_on_different_resources_are_apart():
    # A pending read of v1 and one of v9, both at instruction 7, are two
    # defects: a baseline with the first must not excuse the second.
    def location(abort: str) -> str:
        log, code = volta_log(abort=abort)
        (finding,) = judged_result(judge(read_log(log, code, ())), "k").findings
        return finding.location

    first = location("wave 0 aborted at instruction 7: vector register v1 in lane 0 has a pending load")
    assert first == "VR3@instruction 7: wave 0: vector register v1 in lane 0 has a pending load"
    assert first != location("wave 0 aborted at instruction 7: vector register v9 in lane 0 has a pending load")
    # LDS offsets are the kernel's own and stay in the location.
    assert location("wave 1 aborted at instruction 8: LDS access at 0x100 is misaligned or outside the "
                    "256-byte allocation").endswith("LDS access at 0x100 is misaligned or outside the "
                                                    "256-byte allocation")


def test_a_rejection_no_rule_reads_proves_nothing():
    # Volta rejected the launch on a check no rule maps (resource lifetime): unverified, never clean.
    log, code = volta_log({"resource lifetime": "      LeakedResource { resource: 3 }\n"})
    assert code == 1 and set(statuses(log, code).values()) == {"unchecked"}
    result = judged_result(judge(read_log(log, code, ())), "k")
    assert result.status == "inconclusive" and "VR1 unknown" in result.details


def test_an_unknown_conclusion_proves_nothing():
    # A check no rule reads (resource lifetime) stayed undecided: Volta did not verify the launch.
    log, code = volta_log(unknown=("resource lifetime",))
    assert set(statuses(log, code).values()) == {"unchecked"}
    result = judged_result(judge(read_log(log, code, ())), "k")
    assert result.status == "inconclusive" and "VR1 unknown" in result.details


@pytest.mark.parametrize("abort", [
    "wave 0 aborted at instruction 9: LDS access at 0x2 is misaligned or outside the 256-byte allocation",
    "wave 0 aborted at instruction 6: 4-byte write at 0x0 is not an element of an output array",
    "wave 0 aborted at instruction 7: 4-byte read at 0xff00 is not an element of an input array",  # before it
    "wave 0 aborted at instruction 3: unsupported instruction",
    "wave 0 aborted at instruction 10: LDS read at 0x100 of a word no wave has written",
])
def test_a_run_stopped_at_what_volta_does_not_model_is_unverified(abort):
    log, code = volta_log(abort=abort)
    assert set(statuses(log, code).values()) == {"unchecked"}
    assert judged_result(judge(read_log(log, code, ((0x10000, 0x10010),))), "k").status == "inconclusive"


def test_a_race_found_before_the_run_stopped_is_still_rejected():
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE},
                          abort="wave 0 aborted at instruction 3: unsupported instruction")
    assert statuses(log, code)["lds_race"] == "rejected"


def test_a_witness_line_is_counted_from_the_kernels_label():
    assert kernel_line("\t.text\n\t.globl k\nk:   ; @k\n\ts_nop 0\n", "k") == 3
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    (near,) = judged_result(judge(read_log(log, code, (), kernel_line=340)), "k").findings
    # Code added before the kernel moves its lines in the assembly, not the defect.
    shifted = _READ_AFTER_WRITE.replace("line 348", "line 448").replace("line 352", "line 452")
    log, code = volta_log({"memory-conflict freedom": shifted})
    (far,) = judged_result(judge(read_log(log, code, (), kernel_line=440)), "k").findings
    assert near.location == far.location and "`line +8: ds_write_b32 v1, v2`" in near.location
    assert "line 448: ds_write_b32" in far.metadata["detail"]  # the detail keeps the analysed assembly's line


def test_a_deadlock_at_a_named_site_is_a_finding_next_to_the_epoch_witnesses():
    log, code = volta_log({"barrier epochs (named barriers)": _EPOCH}, deadlock=True)
    log = log.replace("2 blocked thread(s)", "2 blocked thread(s) at barrier 0, instruction 12")
    locations = [item.location for item in judged_result(judge(read_log(log, code, ())), "k").findings
                 if item.kind == "volta-barrier_epoch"]
    # A baseline with only the epoch violation does not excuse the deadlock.
    assert len(locations) == 2 and sum("deadlocked" in item for item in locations) == 1


def test_a_run_without_a_conclusion_is_a_failure_and_a_contradiction_is_an_error():
    unsupported = read_log("error: unknown instruction v_foo\n", 1, ())
    assert unsupported.failure.startswith("unsupported: unknown instruction")
    assert set(statuses("error: unknown instruction v_foo\n", 1).values()) == {"unchecked"}
    assert read_log("", -9, ()).failure.startswith("crashed")
    log, _ = volta_log()
    with pytest.raises(VoltaLogError):
        read_log(log, 1, ())
    assert read_log(log, None, (), failure="timeout: volta ran 360 s") == VoltaLog(failure="timeout: volta ran 360 s")


# ------------------------------------------------------- launch descriptions


def test_a_hip_launch_is_described_as_the_hip_runtime_passes_it(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    info = codeobject.kernels(capsule.resolve(capsule.code_object.path).read_bytes())[capsule.code_object.kernel_name]
    config = volta_adapter.launch_config(capsule, info, {f"a{_SOURCE:x}": False, f"a{_DESTINATION:x}": True})
    assert config["kernel"] == "_Z4copyPKfPfiS_" and config["grid"] == [2, 1, 1] and config["block"] == [64, 1, 1]
    source, destination = config["arrays"]
    # Each array keeps the low 32 bits of its captured address, in a 4 GiB block of its own.
    assert (source["kind"], source["base"], source["shape"]) == ("in", "0x100100000", [4])
    assert source["contents"] == [0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C]
    assert (destination["kind"], destination["base"], "contents" in destination) == ("out", "0x200200000", False)
    params = config["params"]
    # 256 kernarg bytes: two pointers, the count, padding, a null pointer as two zero words, then the
    # hidden block counts (2, 1, 1), group sizes (64, 1, 1) packed in 16-bit halves and grid dims 3.
    assert params[:2] == [{"ptr": source["name"]}, {"ptr": destination["name"]}]
    assert params[2:6] == [{"int": 4}, {"int": 0}, {"int": 0}, {"int": 0}]
    assert params[6:12] == [{"int": 2}, {"int": 1}, {"int": 1}, {"int": 64 | 1 << 16}, {"int": 1}, {"int": 0}]
    assert params[14] == {"int": 3} and params[18] == {"int": 0}
    assert sum(8 if "ptr" in item else 4 for item in params) == 256


def _copy_capsule(tmp_path: Path, packed: bytes) -> ReplayCapsule:
    recorder = _record_copy(tmp_path, packed)
    directory = recorder.output / recorder.launches[0]["directory"]
    return ReplayCapsule.load(build_capsule(directory, manifest={"case": "t1", "seed": 3, "role": "candidate"},
                                            task_id="t", image_digest="sha256:image", rocm_version="10.0.0",
                                            framework_version="hip"), verify_files=True)


def _info(capsule: ReplayCapsule):
    return codeobject.kernels(capsule.resolve(capsule.code_object.path).read_bytes())[capsule.code_object.kernel_name]


@pytest.mark.parametrize("target", ["amdgcn-amd-amdhsa--gfx950", "amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-",
                                    "amdgcn-amd-amdhsa-unknown-gfx950", "amdgcn-amd-amdhsa-unknown-gfx950:xnack-"])
def test_the_disassembler_is_given_the_processor_of_any_target_spelling(target):
    assert volta_adapter.processor(target) == "gfx950"


def test_an_array_keeps_the_low_bits_of_its_captured_address():
    arrays = [{"name": "a0", "shape": [4]}, {"name": "a1", "shape": [0x8000]}]
    # A kernel that branches on a pointer's alignment takes the path it took on the GPU.
    assert [item["base"] for item in volta_adapter.lay_out(arrays, [0x7F0000101100, 0x7F010000FF00])] == \
        ["0x100101100", "0x20000ff00"]
    assert volta_adapter.captured_address("a7f0000101100") == 0x7F0000101100
    with pytest.raises(volta_adapter.VoltaInputError, match="device address"):
        volta_adapter.captured_address("buffer")


def test_arrays_are_placed_in_the_order_of_their_captured_addresses():
    arrays = [{"name": "a0", "shape": [4]}, {"name": "a1", "shape": [4]}, {"name": "scratch", "shape": [4]}]
    # The second argument's buffer was below the first's on the GPU; scratch has no address and goes last.
    bases = [int(item["base"], 16) for item in volta_adapter.lay_out(arrays, [0x7F0200000040, 0x7F0100000080, None])]
    assert bases[1] < bases[0] < bases[2]
    assert [base % (1 << 32) for base in bases] == [0x40, 0x80, 0]


def test_an_interior_pointer_is_its_address_into_the_whole_allocation(tmp_path):
    capsule = _copy_capsule(tmp_path, _copy_buffer(destination=_DESTINATION + 4))
    config = volta_adapter.launch_config(capsule, _info(capsule), {f"a{_DESTINATION:x}": True})
    source, destination = config["arrays"]
    # The whole 16-byte allocation is the array, so an access before the pointer is still inside it.
    assert (destination["kind"], destination["base"], destination["shape"]) == ("out", "0x200200000", [4])
    assert config["params"][0] == {"ptr": source["name"]}
    assert config["params"][1:3] == [{"int": 0x200004}, {"int": 2}]


def test_pointers_into_one_allocation_reach_one_array(tmp_path):
    capsule = _copy_capsule(tmp_path, _copy_buffer(destination=_SOURCE + 8))
    config = volta_adapter.launch_config(capsule, _info(capsule), {f"a{_SOURCE:x}": True})
    (array,) = config["arrays"]
    assert (array["kind"], array["base"], array["shape"]) == ("out", "0x100100000", [4])
    assert config["params"][0] == {"ptr": array["name"]}
    assert config["params"][1:3] == [{"int": 0x100008}, {"int": 1}]


def test_an_allocation_of_a_partial_word_is_not_described(tmp_path):
    from dataclasses import replace

    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    odd = replace(capsule, allocations=tuple(replace(item, byte_size=14) for item in capsule.allocations))
    with pytest.raises(volta_adapter.VoltaInputError, match="whole 32-bit words"):
        volta_adapter.launch_config(odd, _info(capsule), {})


def test_launches_are_the_same_for_volta_only_when_their_descriptions_are(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    config = volta_adapter.launch_config(capsule, _info(capsule), {f"a{_DESTINATION:x}": True})
    key = volta_adapter.launch_key(capsule.code_object.sha256, config)
    assert volta_adapter.launch_key(capsule.code_object.sha256, json.loads(json.dumps(config))) == key
    other = json.loads(json.dumps(config))
    other["arrays"][0]["contents"][0] += 1  # the same arguments over other input values
    assert volta_adapter.launch_key(capsule.code_object.sha256, other) != key
    assert volta_adapter.launch_key("0" * 64, config) != key


def test_a_launch_whose_arguments_disagree_with_the_kernel_is_not_described(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    info = codeobject.KernelInfo("k", "k.kd", 8, 0, (codeobject.KernelArgument(0, 8, "global_buffer"),))
    with pytest.raises(volta_adapter.VoltaInputError):
        volta_adapter.launch_config(capsule, info, {})


_ASM_CODE_OBJECTS = sorted(Path(__file__).resolve().parents[2].glob("tasks/asm/**/baseline/*.co"))


def test_the_vendored_asm_code_objects_name_their_target_only_in_the_elf_header():
    assert _ASM_CODE_OBJECTS
    for path in _ASM_CODE_OBJECTS:
        data = path.read_bytes()
        assert "amdhsa.target" not in codeobject.metadata(data), path
        assert volta_adapter.elf_target(data) == "amdgcn-amd-amdhsa--gfx950", path


def test_elf_target_spells_the_feature_settings():
    header = bytearray(_ASM_CODE_OBJECTS[0].read_bytes()[:0x40])
    header[0x30:0x34] = (0x04F | 0x300 | 0x800).to_bytes(4, "little")  # xnack on, sramecc off
    assert volta_adapter.elf_target(bytes(header)) == "amdgcn-amd-amdhsa--gfx950:sramecc-:xnack+"
    header[0x30:0x34] = (0x041).to_bytes(4, "little")
    with pytest.raises(volta_adapter.VoltaInputError):
        volta_adapter.elf_target(bytes(header))


def test_volta_assembles_a_code_object_whose_metadata_names_no_target(monkeypatch):
    calls = []

    def run_tool(*argv, deadline=None):
        calls.append(argv)
        return "---\namdhsa.version: [ 1, 0 ]\n...\n" if "--notes" in argv else ""

    monkeypatch.setattr(volta_adapter, "_tool", lambda name: name)
    monkeypatch.setattr(volta_adapter, "_run_tool", run_tool)
    source = volta_adapter.assembly(_ASM_CODE_OBJECTS[0].read_bytes())
    assert source.startswith('\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"')
    assert all("--mcpu=gfx950" in argv for argv in calls[1:])


def test_a_call_into_another_function_names_that_function(monkeypatch):
    disassembly = """
kernel.co:\tfile format elf64-amdgpu

Disassembly of section .text:

0000000000001000 <helper>:
\ts_nop 0                                                    // 000000001000: BF800000
\ts_setpc_b64 s[30:31]                                      // 000000001004: BE801D1E

0000000000001100 <kernel>:
\ts_call_b64 s[30:31], 65471                                // 000000001100: BA9EFFBF
\ts_cbranch_scc0 65matching                                 // 000000001104: BF840000
"""
    # The call's target is helper's entry (0x1104 - 4 * 65); the branch below goes to helper's second word.
    disassembly = disassembly.replace("65471", str(0x10000 - (0x1104 - 0x1000) // 4))
    disassembly = disassembly.replace("65matching", str(0x10000 - (0x1108 - 0x1004) // 4))

    def run_tool(*argv, deadline=None):
        if "--notes" in argv:
            return "---\namdhsa.target: amdgcn-amd-amdhsa--gfx950\n...\n"
        return disassembly if "-j" not in argv else ""

    monkeypatch.setattr(volta_adapter, "_tool", lambda name: name)
    monkeypatch.setattr(volta_adapter, "_run_tool", run_tool)
    monkeypatch.setattr(volta_adapter, "_descriptors", lambda data: {})
    source = volta_adapter.assembly(b"")
    assert "\ts_call_b64 s[30:31], helper\n" in source
    assert "\ts_cbranch_scc0 .Lhelper_1004\n" in source and ".Lhelper_1004:\n\ts_setpc_b64" in source


def _entrypoint_args(tmp_path: Path, monkeypatch, launches: int, *, budget: float = 900):
    from types import SimpleNamespace

    from src.eval_tools.adapters import aka_v3_entrypoint

    capsule = recorded_copy_capsule(tmp_path / "out")
    monkeypatch.setattr(aka_v3_entrypoint, "_capsule", lambda args, output, manifest, launch: capsule)
    manifest = {"launches": [{"directory": f"launch-{index:02d}", "kernel_name": "_Z4copyPKfPfiS_"}
                             for index in range(launches)]}
    args = SimpleNamespace(analysis_budget=budget, deadline=float("inf"), max_launches=8, volta="volta",
                           cpu_seconds=60)
    return aka_v3_entrypoint, args, manifest  # the capsule lies inside the output directory, as captured


def test_volta_disassembles_each_code_object_once_inside_the_budget(tmp_path, monkeypatch):
    import itertools
    import time

    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 2, budget=120)
    keys, calls = itertools.count(), []
    monkeypatch.setattr(volta_adapter, "launch_key", lambda sha, config: str(next(keys)))

    def assembly(data, *, deadline=None):
        calls.append(deadline - time.monotonic())
        return "\t.text\n"

    monkeypatch.setattr(volta_adapter, "assembly", assembly)
    monkeypatch.setattr(volta_adapter, "run", lambda binary, isa, config, **kwargs: volta_adapter.VoltaRun(
        returncode=0, log="", memory_bytes=0, seconds=0.1))
    entries = entrypoint._volta(args, tmp_path / "out", manifest)
    assert [entry.get("error") for entry in entries] == [None, None]
    assert len(calls) == 1 and 100 < calls[0] <= 120


def test_volta_records_an_identical_launch_as_a_repeat_of_the_analysed_one(tmp_path, monkeypatch):
    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 2)
    monkeypatch.setattr(volta_adapter, "launch_key", lambda sha, config: "same")
    monkeypatch.setattr(volta_adapter, "assembly", lambda data, *, deadline=None: "\t.text\n")
    monkeypatch.setattr(volta_adapter, "run", lambda binary, isa, config, **kwargs: volta_adapter.VoltaRun(
        returncode=0, log="", memory_bytes=0, seconds=0.1))
    first, repeat = entrypoint._volta(args, tmp_path / "out", manifest)
    assert "duplicate_of" not in first and "log" in first
    assert repeat["duplicate_of"] == first["directory"] and repeat["capsule_sha256"]


def test_volta_analyses_an_identical_launch_at_other_captured_addresses_again(tmp_path, monkeypatch):
    import itertools

    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 2)
    monkeypatch.setattr(volta_adapter, "launch_key", lambda sha, config: "same")
    monkeypatch.setattr(volta_adapter, "assembly", lambda data, *, deadline=None: "\t.text\n")
    monkeypatch.setattr(volta_adapter, "run", lambda binary, isa, config, **kwargs: volta_adapter.VoltaRun(
        returncode=0, log="", memory_bytes=0, seconds=0.1))
    original, launches = volta_adapter.describe_launch, itertools.count()

    def describe(capsule, info, changed, exact=False):
        description, keys = original(capsule, info, changed, exact)
        if not exact:  # the second launch's allocations lie 4 GiB higher: the same separated description
            shift = next(launches) << 32
            keys = [f"a{int(key[1:], 16) + shift:x}" if key.startswith("a") else key for key in keys]
        return description, keys

    monkeypatch.setattr(volta_adapter, "describe_launch", describe)
    first, second = entrypoint._volta(args, tmp_path / "out", manifest)
    assert "duplicate_of" not in first and "duplicate_of" not in second and second["confirm"]


def test_volta_records_a_launch_whose_disassembly_ran_out_of_time(tmp_path, monkeypatch):
    import subprocess

    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 1)

    def assembly(data, *, deadline=None):
        raise subprocess.TimeoutExpired("llvm-objdump", 1)

    monkeypatch.setattr(volta_adapter, "assembly", assembly)
    monkeypatch.setattr(volta_adapter, "run", lambda *args, **kwargs: pytest.fail("Volta ran without inputs"))
    (entry,) = entrypoint._volta(args, tmp_path / "out", manifest)
    assert entry["error"].startswith("volta input: TimeoutExpired")


def test_llvm_tools_get_only_the_time_that_remains(monkeypatch):
    import time

    seen = {}

    def fake_run(argv, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return type("Done", (), {"stdout": ""})()

    monkeypatch.setattr(volta_adapter.subprocess, "run", fake_run)
    volta_adapter._run_tool("llvm-objdump", deadline=time.monotonic() + 7)
    assert 6 < seen["timeout"] <= 7
    volta_adapter._run_tool("llvm-objdump")
    assert seen["timeout"] == 300


# ------------------------------------------------------------------ plugin


def _at_captured_addresses(log: str, relocated: list[dict], exact: list[dict]) -> str:
    """``log`` with each global address past or in a relocated array moved to that array in the exact layout."""
    import re

    def moved(match):
        address = int(match[2], 16)
        for old, new in zip(relocated, exact):
            base = int(old["base"], 16)
            if base <= address < (base // volta_adapter.ARRAY_ALIGNMENT + 1) * volta_adapter.ARRAY_ALIGNMENT:
                return f"{match[1]}{int(new['base'], 16) + address - base:#x}"
        return match[0]

    return re.sub(r"(\d+-byte (?:read|write) at |\bGlobal )0x([0-9a-fA-F]+)", moved, log)


def _volta_artifacts(tmp_path: Path, log: str, returncode: int | None, *, failure: str = "",
                     captured_sha: str | None = None, edit_config=None, written=(), recorded_written=None,
                     attempts=(), confirm: tuple[str, int | None, str] | bool | None = True,
                     attempt_confirm: bool = True):
    """``confirm``: the (log, return code, failure) of the run at the captured addresses (True: the same run
    there; None: no such run). ``attempt_confirm``: each earlier run has its own, the same run there."""
    context = v3_context(tmp_path / "workspace", "hip", "hip")
    output = Path(context.artifact_dir) / "v3-volta"
    capsule_path = recorded_copy_capsule(output)
    capsule = ReplayCapsule.load(capsule_path, verify_files=True)
    directory = capsule_path.parent.name
    (output / "capture" / "capture.json").write_text(json.dumps({
        "schema_version": 1, "code_objects": [], "skipped": [],
        "launches": [{"directory": directory, "kernel_name": capsule.code_object.kernel_name,
                      "recorder": "hip_runtime", "code_object": f"{directory}/kernel.co",
                      "code_object_sha256": captured_sha or capsule.code_object.sha256}]}))
    runs = output / "volta" / directory
    runs.mkdir(parents=True)
    (runs / "volta.log").write_text(log)
    config = volta_adapter.launch_config(capsule, _info(capsule), {**volta_adapter.changed_allocations(capsule),
                                                                    **dict.fromkeys(written, True)})
    if edit_config is not None:
        edit_config(config)
    (runs / "launch.json").write_text(json.dumps(config))
    (runs / "kernel.s").write_text("\t.text\n")

    def digest(name: str) -> str:
        return hashlib.sha256((runs / name).read_bytes()).hexdigest()

    earlier = []
    for number, (attempt_log, attempt_code, attempt_written, *recorded) in enumerate(attempts):
        (runs / f"volta-{number}.log").write_text(attempt_log)
        (runs / f"launch-{number}.json").write_text(json.dumps(volta_adapter.launch_config(
            capsule, _info(capsule), {**volta_adapter.changed_allocations(capsule),
                                      **dict.fromkeys(attempt_written, True)})))
        earlier.append({"returncode": attempt_code, "failure": "", "log": f"volta/{directory}/volta-{number}.log",
                        "log_sha256": digest(f"volta-{number}.log"),
                        "launch_config": f"volta/{directory}/launch-{number}.json",
                        "launch_config_sha256": digest(f"launch-{number}.json"),
                        "written_allocations": list(recorded[0] if recorded else attempt_written)})
        if attempt_confirm:
            exact = volta_adapter.launch_config(capsule, _info(capsule), {
                **volta_adapter.changed_allocations(capsule), **dict.fromkeys(attempt_written, True)}, exact=True)
            relocated = json.loads((runs / f"launch-{number}.json").read_text())["arrays"]
            (runs / f"volta-confirm-{number}.log").write_text(
                _at_captured_addresses(attempt_log, relocated, exact["arrays"]))
            (runs / f"launch-confirm-{number}.json").write_text(json.dumps(exact))
            earlier[-1]["confirm"] = {"returncode": attempt_code, "failure": "", "seconds": 0.5,
                                      "log": f"volta/{directory}/volta-confirm-{number}.log",
                                      "log_sha256": digest(f"volta-confirm-{number}.log"),
                                      "launch_config": f"volta/{directory}/launch-confirm-{number}.json",
                                      "launch_config_sha256": digest(f"launch-confirm-{number}.json")}

    confirmation = {}
    if confirm is not None:
        exact = volta_adapter.launch_config(capsule, _info(capsule), {**volta_adapter.changed_allocations(capsule),
                                                                      **dict.fromkeys(written, True)}, exact=True)
        text, confirm_code, confirm_failure = ((_at_captured_addresses(log, config["arrays"], exact["arrays"]),
                                                returncode, failure) if confirm is True else confirm)
        (runs / "volta-confirm.log").write_text(text)
        (runs / "launch-confirm.json").write_text(json.dumps(exact))
        confirmation = {"confirm": {"returncode": confirm_code, "failure": confirm_failure,
                                    "log": f"volta/{directory}/volta-confirm.log",
                                    "log_sha256": digest("volta-confirm.log"),
                                    "launch_config": f"volta/{directory}/launch-confirm.json",
                                    "launch_config_sha256": digest("launch-confirm.json")}}
    (output / "index.json").write_text(json.dumps({"schema_version": 1, "skipped": [], "volta_version": "volta 0.1.0",
                                                   "entries": [{
        "directory": directory, "kernel_name": capsule.code_object.kernel_name,
        "capsule": capsule_path.relative_to(output).as_posix(),
        "capsule_sha256": hashlib.sha256(capsule_path.read_bytes()).hexdigest(),
        "code_object_sha256": capsule.code_object.sha256, "returncode": returncode, "failure": failure,
        "seconds": 1.5, "log": f"volta/{directory}/volta.log", "log_sha256": digest("volta.log"),
        "launch_config": f"volta/{directory}/launch.json",
        "launch_config_sha256": digest("launch.json"), "isa": f"volta/{directory}/kernel.s",
        "isa_sha256": digest("kernel.s"),
        "written_allocations": list(written if recorded_written is None else recorded_written),
        "attempts": earlier, **confirmation}]}))
    return context


def test_volta_reports_a_rejected_rule_as_a_finding(tmp_path):
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    result = get_plugin("volta").parse(_volta_artifacts(tmp_path, log, code), execution())
    assert result.finding == FindingStatus.FOUND
    assert result.findings[0].kind == "volta-lds_race"
    assert result.metadata["volta_version"] == "volta 0.1.0" and result.metadata["analysis_seconds"] == 1.5


def test_volta_is_clean_only_when_every_launch_was_proved(tmp_path):
    log, code = volta_log()
    clean = get_plugin("volta").parse(_volta_artifacts(tmp_path / "clean", log, code), execution())
    assert clean.finding == FindingStatus.CLEAN
    timed_out = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "timeout", "", None, failure="timeout: volta ran 360 s"), execution())
    assert timed_out.finding == FindingStatus.INCONCLUSIVE
    # No launch has a verdict because Volta ran out of time: the tool timed out,
    # which blocks a baseline promotion (a completed inconclusive analysis does not).
    assert timed_out.execution == ExecutionStatus.TIMEOUT and timed_out.metadata["timed_out_launches"] == 1
    from agents.quality_loop.orchestrator import tool_evidence_allows_promotion

    plan = {"plan": {"tools": [{"tool": "volta", "role": "gate"}]}}
    state = {"capability": {"effective": {"state": "ready"}}}
    assert not tool_evidence_allows_promotion(
        {"tool_evaluation": {**plan, "tools": {"volta": {**state, "result": timed_out.to_dict()}}}})
    # A launch whose run at the captured addresses timed out has no confirmed verdict either.
    unconfirmed = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "unconfirmed", log, code, confirm=("", None, "timeout: volta ran 360 s")),
        execution())
    assert unconfirmed.finding == FindingStatus.INCONCLUSIVE and unconfirmed.execution == ExecutionStatus.TIMEOUT
    # A solver that crashed on every launch is a tool error, not an unsupported kernel.
    crashed = get_plugin("volta").parse(_volta_artifacts(tmp_path / "crashed", "thread panicked\n", 101), execution())
    assert crashed.finding == FindingStatus.INCONCLUSIVE and crashed.execution == ExecutionStatus.TOOL_ERROR
    assert crashed.metadata["crashed_launches"] == 1
    # So is one whose run at the captured addresses crashed after the first layout concluded.
    log, code = volta_log()
    confirm_crashed = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "confirm-crashed", log, code, confirm=("thread panicked\n", 101, "")), execution())
    assert confirm_crashed.finding == FindingStatus.INCONCLUSIVE
    assert confirm_crashed.execution == ExecutionStatus.TOOL_ERROR
    # A capture that timed out leaves every analysis undone: a timeout.
    context = _volta_artifacts(tmp_path / "capture", log, code)
    index_path = Path(context.artifact_dir) / "v3-volta" / "index.json"
    index = json.loads(index_path.read_text())
    index_path.write_text(json.dumps({**index, "error": "capture failed: timed out after 900 s"}))
    capture = get_plugin("volta").parse(context, execution())
    assert capture.execution == ExecutionStatus.TIMEOUT
    # A launch Volta could not describe is unverified without a timeout.
    other = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "other", "", None, failure="report: volta wrote more than 4096 bytes"), execution())
    assert other.finding == FindingStatus.INCONCLUSIVE and other.execution == ExecutionStatus.COMPLETED


def _repeat_launch(context, *, entry: dict | None) -> None:
    """Add a second captured launch identical to the first, with ``entry`` (if any) for it in the index."""
    output = Path(context.artifact_dir) / "v3-volta"
    capture = output / "capture"
    manifest = json.loads((capture / "capture.json").read_text())
    first = manifest["launches"][0]
    shutil.copytree(capture / first["directory"], capture / "repeat")
    manifest["launches"].append({**first, "directory": "repeat", "code_object": "repeat/kernel.co"})
    (capture / "capture.json").write_text(json.dumps(manifest))
    if entry is not None:
        index = json.loads((output / "index.json").read_text())
        index["entries"].append({"directory": "repeat", "kernel_name": first["kernel_name"],
                                 "duplicate_of": first["directory"], "capsule": "capture/repeat/capsule.json",
                                 "capsule_sha256": hashlib.sha256((capture / "repeat" / "capsule.json").read_bytes())
                                 .hexdigest(), **entry})
        (output / "index.json").write_text(json.dumps(index))


def test_volta_is_clean_only_when_every_captured_launch_is_accounted_for(tmp_path):
    log, code = volta_log()
    # An identical launch the entry point analysed once shares that verdict.
    context = _volta_artifacts(tmp_path / "repeat", log, code)
    _repeat_launch(context, entry={})
    assert get_plugin("volta").parse(context, execution()).finding == FindingStatus.CLEAN
    # A captured launch the index leaves out was not checked.
    context = _volta_artifacts(tmp_path / "missing", log, code)
    _repeat_launch(context, entry=None)
    missing = get_plugin("volta").parse(context, execution())
    assert missing.finding == FindingStatus.INCONCLUSIVE and "not in the tool's index" in missing.summary
    # Nor is one that names a launch nothing analysed.
    context = _volta_artifacts(tmp_path / "orphan", log, code)
    _repeat_launch(context, entry={"duplicate_of": "elsewhere"})
    orphan = get_plugin("volta").parse(context, execution())
    assert orphan.finding == FindingStatus.INCONCLUSIVE and "was not verified" in orphan.summary


def test_a_repeated_launch_shares_the_verdict_only_at_the_same_captured_addresses(tmp_path, monkeypatch):
    # VR6 and the run at the captured addresses depend on where the
    # allocations lie, so a repeat elsewhere is not covered by the verdict.
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path / "probe"), verify_files=True)
    arrays = volta_adapter.launch_config(capsule, _info(capsule), volta_adapter.changed_allocations(capsule))["arrays"]
    base = int(arrays[0]["base"], 16)
    size = 4 * arrays[0]["shape"][0]
    log, code = volta_log(abort=f"wave 1 aborted at instruction 6: 4-byte read at {base + size:#x} is not an "
                                "element of an input array")
    adjacent = ((0x1000, 0x1000 + size), (0x1000 + size, 0x1000 + 2 * size))
    apart = ((0x1000, 0x1000 + size), (0x900000000, 0x900000000 + size))
    shifted = tuple((start + (1 << 40), end + (1 << 40)) for start, end in apart)  # the same distances

    def parse(name, first, repeat, run=(log, code)):
        context = _volta_artifacts(tmp_path / name, *run)
        _repeat_launch(context, entry={})
        monkeypatch.setattr(volta_plugin, "_captured_extents",
                            lambda item: repeat if item.base_dir.name == "repeat" else first)
        return get_plugin("volta").parse(context, execution())

    # At the same addresses the repeat has the analysed launch's verdict,
    # whose findings are counted once.
    result = parse("apart", apart, apart)
    assert result.finding == FindingStatus.FOUND
    assert [item.kind for item in result.findings] == ["volta-global_bounds"]
    assert result.metadata["repeated_launches"] == 1
    # The analysed launch's overflow hit a neighbour (unverified); the
    # repeat's allocations lie elsewhere: unverified too.
    result = parse("other", adjacent, apart)
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    # A clean run covers a repeat only at the same captured addresses, not at
    # the same distances 1 TiB higher (the run there could take another path).
    clean = volta_log()
    assert parse("clean", apart, apart, clean).finding == FindingStatus.CLEAN
    assert parse("shifted", apart, shifted, clean).finding == FindingStatus.INCONCLUSIVE


def test_a_repeated_launch_must_be_the_one_its_twin_analysed(tmp_path):
    log, code = volta_log()
    context = _volta_artifacts(tmp_path, log, code)
    _repeat_launch(context, entry={})
    record = Path(context.artifact_dir) / "v3-volta" / "capture" / "repeat" / "launch.json"
    changed = json.loads(record.read_text())
    changed["grid"] = [9, 1, 1]
    record.write_text(json.dumps(changed))
    result = get_plugin("volta").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and "kernel and grid" in result.summary


def test_volta_reads_a_verdict_only_for_the_capsules_own_launch(tmp_path):
    log, code = volta_log()
    # A description of other geometry (another launch of the same code) is not this capsule's launch.
    other = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "other", log, code, edit_config=lambda config: config.update(grid=[1, 1, 1])),
        execution())
    assert other.finding == FindingStatus.INCONCLUSIVE and "not the capsule's launch" in other.summary
    # A file changed after the analysis is not evidence either.
    context = _volta_artifacts(tmp_path / "changed", log, code)
    (next((Path(context.artifact_dir) / "v3-volta" / "volta").iterdir()) / "kernel.s").write_text("changed\n")
    changed = get_plugin("volta").parse(context, execution())
    assert changed.finding == FindingStatus.INCONCLUSIVE and "the analysed isa changed" in changed.summary


def _edit_argument(record, index, **change):
    record["arguments"][index].update(change)


@pytest.mark.parametrize("edit, message", [
    (lambda record: record.update(grid=[9, 1, 1]), "kernel and grid"),  # another launch of the same code object
    (lambda record: record.update(block=[128, 1, 1]), "block or dynamic LDS"),
    (lambda record: record.update(dynamic_shared_bytes=256), "block or dynamic LDS"),
    (lambda record: _edit_argument(record, 2, bytes_hex="08000000"), "arguments are not"),
    (lambda record: _edit_argument(record, 1, byte_offset=4), "arguments are not"),
    (lambda record: record.update(code_object_sha256="0" * 64), "code object is not"),
    # Files the record names outside the capsule's are never opened.
    (lambda record: record.update(code_object="../../../../outside.co"), "code object is not"),
    (lambda record: record["allocations"][0].update(before_blob="/dev/zero"), "memory is not"),
])
def test_volta_reads_a_verdict_only_for_its_own_launch_record(tmp_path, edit, message):
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    context = _volta_artifacts(tmp_path, log, code)
    record_path = next((Path(context.artifact_dir) / "v3-volta" / "capture").glob("*/launch.json"))
    record = json.loads(record_path.read_text())
    edit(record)
    record_path.write_text(json.dumps(record))
    result = get_plugin("volta").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and message in result.summary


def test_volta_reads_the_launch_as_the_entry_point_described_it_again(tmp_path):
    log, code = volta_log()
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path / "probe"), verify_files=True)
    source = next(key for key, changed in volta_adapter.changed_allocations(capsule).items() if not changed)
    # An allocation a run stopped writing is an output in the description the scoring side recomputes.
    rewritten = get_plugin("volta").parse(_volta_artifacts(tmp_path / "rewritten", log, code, written=[source]),
                                          execution())
    assert rewritten.finding == FindingStatus.CLEAN
    # The description must be the one the recorded evidence gives.
    unrecorded = get_plugin("volta").parse(
        _volta_artifacts(tmp_path / "unrecorded", log, code, written=[source], recorded_written=[]), execution())
    assert unrecorded.finding == FindingStatus.INCONCLUSIVE and "not the capsule's launch" in unrecorded.summary


def test_what_a_repeated_run_found_before_it_stopped_stands_when_the_repeat_fails(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path / "probe"), verify_files=True)
    source = next(key for key, changed in volta_adapter.changed_allocations(capsule).items() if not changed)
    stop = "wave 0 aborted at instruction 6: 4-byte write at 0x10000 is not an element of an output array"
    first, first_code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE}, abort=stop)
    confirmed, confirmed_code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    result = get_plugin("volta").parse(_volta_artifacts(
        tmp_path / "timeout", "", None, failure="timeout: volta ran 360 s", written=[source],
        attempts=[(first, first_code, [])], confirm=(confirmed, confirmed_code, "")), execution())
    assert result.finding == FindingStatus.FOUND and result.findings[0].kind == "volta-lds_race"
    # Unless its own run at the captured addresses reproduces it: the last
    # one's describes the written allocation as an output, which can stop
    # before the witness, and does not confirm it.
    result = get_plugin("volta").parse(_volta_artifacts(
        tmp_path / "unconfirmed", "", None, failure="timeout: volta ran 360 s", written=[source],
        attempts=[(first, first_code, [])], confirm=(confirmed, confirmed_code, ""), attempt_confirm=False),
        execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    # Found again by the repeat, it is one finding.
    again, again_code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    result = get_plugin("volta").parse(_volta_artifacts(
        tmp_path / "again", again, again_code, written=[source], attempts=[(first, first_code, [])]), execution())
    assert [item.kind for item in result.findings] == ["volta-lds_race"]
    # An earlier run is read only for the description it records.
    result = get_plugin("volta").parse(_volta_artifacts(
        tmp_path / "other", again, again_code, written=[source], attempts=[(first, first_code, [], [source])]),
        execution())
    assert result.finding == FindingStatus.INCONCLUSIVE


def test_written_input_finds_the_input_array_a_run_stopped_writing():
    config = {"arrays": [{"name": "a0", "kind": "in", "base": "0x10000", "shape": [4]},
                         {"name": "a1", "kind": "out", "base": "0x20000", "shape": [4]}]}
    keys = ["source", "destination"]

    def stop(address: int) -> str:
        return f"wave 0 aborted at instruction 6: 4-byte write at {address:#x} is not an element of an output array"

    assert volta_adapter.written_input(stop(0x10008), config, keys) == "source"
    assert volta_adapter.written_input(stop(0x10010), config, keys) is None  # past the input: a defect
    assert volta_adapter.written_input(stop(0x10008).replace("write", "read"), config, keys) is None
    assert volta_adapter.written_input("", config, keys) is None


def test_volta_describes_an_unchanged_allocation_it_wrote_as_an_output_and_runs_again(tmp_path, monkeypatch):
    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 1)
    monkeypatch.setattr(volta_adapter, "assembly", lambda data, *, deadline=None: "\t.text\n")
    kinds = []

    def run(binary, isa, config, **kwargs):
        description = json.loads(Path(config).read_text())
        kinds.append([array["kind"] for array in description["arrays"]])
        source = description["arrays"][0]
        log = (f"wave 0 aborted at instruction 6: 4-byte write at {source['base']} is not an element of an "
               "output array") if source["kind"] == "in" else "verified"
        return volta_adapter.VoltaRun(returncode=0, log=log, memory_bytes=0, seconds=0.1)

    monkeypatch.setattr(volta_adapter, "run", run)
    (entry,) = entrypoint._volta(args, tmp_path / "out", manifest)
    # The earlier run is confirmed under its own description, the last one
    # with the written allocation as an output too.
    assert kinds == [["in", "out"], ["in", "out"], ["out", "out"], ["out", "out"]]
    assert len(entry["written_allocations"]) == 1
    assert json.loads((tmp_path / "out" / entry["confirm"]["launch_config"]).read_text())["arrays"][0]["kind"] == "out"
    (earlier,) = entry["attempts"]
    assert earlier["written_allocations"] == [] and "aborted at instruction 6" in (
        tmp_path / "out" / earlier["log"]).read_text()
    assert json.loads((tmp_path / "out" / earlier["confirm"]["launch_config"]).read_text())["arrays"][0]["kind"] == "in"
    assert json.loads((tmp_path / "out" / earlier["launch_config"]).read_text())["arrays"][0]["kind"] == "in"
    assert json.loads((tmp_path / "out" / entry["launch_config"]).read_text())["arrays"][0]["kind"] == "out"
    assert (tmp_path / "out" / entry["log"]).read_text() == "verified"


@pytest.mark.parametrize("change, problem", [
    ("outside", "not inside the tool's output"),
    ("edited", "is not the file its index entry names"),
    ("link", "symbolic link"),
    ("confirm", "is not the file its index entry names"),
])
def test_volta_reads_a_verdict_only_from_the_log_its_entry_point_wrote(tmp_path, change, problem):
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    context = _volta_artifacts(tmp_path, log, code)
    output = Path(context.artifact_dir) / "v3-volta"
    index = json.loads((output / "index.json").read_text())
    entry = index["entries"][0]
    if change == "outside":
        (tmp_path / "other.log").write_text(log)
        entry["log"] = "../../other.log"
    elif change == "edited":
        (output / entry["log"]).write_text(volta_log()[0])
    elif change == "link":
        (output / "elsewhere.log").write_text(log)
        (output / entry["log"]).unlink()
        (output / entry["log"]).symlink_to(output / "elsewhere.log")
    else:
        (output / entry["confirm"]["log"]).write_text(volta_log()[0])
    (output / "index.json").write_text(json.dumps(index))
    result = get_plugin("volta").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    assert problem in result.summary or change == "confirm"


def test_volta_ignores_an_analysis_of_a_code_object_that_was_not_captured(tmp_path):
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    result = get_plugin("volta").parse(_volta_artifacts(tmp_path, log, code, captured_sha="b" * 64), execution())
    assert result.finding == FindingStatus.INCONCLUSIVE


def test_volta_invocation_runs_the_image_entry_point_inside_the_tool_deadline(tmp_path):
    context = v3_context(tmp_path, "flydsl", "flydsl",
                         options={"volta_binary": "/opt/volta/bin/volta", "timeout_s": 1800})
    invocation = get_plugin("volta").build_invocation(context)
    command = list(invocation.command)
    assert command[3] == "volta"
    assert command[command.index("--volta") + 1] == "/opt/volta/bin/volta"
    assert command[command.index("--analysis-budget") + 1] == "900"
    assert command[command.index("--tool-timeout") + 1] == "1800"


def test_volta_needs_the_v3_runner(tmp_path):
    from dataclasses import replace

    from src.eval_tools.plugins.volta import volta_engine

    context = replace(v3_context(tmp_path), task_config={"schema_version": 2})
    assert volta_engine(context).state == CapabilityState.NOT_APPLICABLE
    assert get_plugin("volta").assess(context, CapabilityCheck.ready()).effective.state == \
        CapabilityState.NOT_APPLICABLE


def test_a_finding_counts_only_when_the_run_at_the_captured_addresses_reproduces_it(tmp_path):
    log, code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    clean, clean_code = volta_log()
    # The run at the captured addresses took another path and found nothing.
    result = get_plugin("volta").parse(_volta_artifacts(tmp_path / "other", log, code,
                                                        confirm=(clean, clean_code, "")), execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    # It did not conclude, or there was none: unverified as well.
    for name, confirm in (("failed", ("", None, "timeout: volta ran 360 s")), ("none", None)):
        result = get_plugin("volta").parse(_volta_artifacts(tmp_path / name, log, code, confirm=confirm),
                                           execution())
        assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    # A run at the captured addresses is read only for the capsule's own layout.
    context = _volta_artifacts(tmp_path / "moved", log, code)
    output = Path(context.artifact_dir) / "v3-volta"
    index = json.loads((output / "index.json").read_text())
    confirm = index["entries"][0]["confirm"]
    moved = json.loads((output / confirm["launch_config"]).read_text())
    moved["arrays"][0]["base"] = hex(int(moved["arrays"][0]["base"], 16) + 0x1000)
    (output / confirm["launch_config"]).write_text(json.dumps(moved))
    confirm["launch_config_sha256"] = hashlib.sha256((output / confirm["launch_config"]).read_bytes()).hexdigest()
    (output / "index.json").write_text(json.dumps(index))
    result = get_plugin("volta").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings


def test_the_exact_layout_puts_each_array_at_its_captured_address():
    arrays = [{"name": "a0", "shape": [4]}, {"name": "a1", "shape": [8]}, {"name": "a2", "shape": [2]}]
    laid = volta_adapter.lay_out(arrays, [0x7F0000100100, None, 0x7F0000100000], exact=True)
    assert [item["base"] for item in laid[::2]] == ["0x7f0000100100", "0x7f0000100000"]
    # The array with no captured address (scratch) lies past them all, in a block of its own.
    assert int(laid[1]["base"], 16) == (0x7F0000100110 // volta_adapter.ARRAY_ALIGNMENT + 1) * \
        volta_adapter.ARRAY_ALIGNMENT


def test_an_address_is_named_by_the_array_that_holds_it_even_in_a_shared_block():
    from src.eval_tools.plugins.volta import _relative_to_arrays

    arrays = ((0x7F0000100000, 0x7F0000100010), (0x7F0000100100, 0x7F0000100110))
    assert _relative_to_arrays("4-byte read at 0x7f0000100104 x", arrays) == "4-byte read at a1+0x4 x"
    assert _relative_to_arrays("4-byte read at 0x7f0000100020 x", arrays) == "4-byte read at a0+0x20 x"
    assert _relative_to_arrays("4-byte read at 0x7f0000100200 x", arrays) == "4-byte read at a1+0x100 x"


def test_a_proof_counts_only_when_the_run_at_the_captured_addresses_proves_it_too(tmp_path):
    clean, clean_code = volta_log()
    found, found_code = volta_log({"memory-conflict freedom": _READ_AFTER_WRITE})
    result = get_plugin("volta").parse(_volta_artifacts(tmp_path / "both", clean, clean_code), execution())
    assert result.finding == FindingStatus.CLEAN
    # Apart the allocations proved it; at the captured addresses the kernel took another path.
    for name, confirm in (("rejected", (found, found_code, "")), ("failed", ("", None, "timeout: volta ran 360 s")),
                          ("none", None)):
        result = get_plugin("volta").parse(_volta_artifacts(tmp_path / name, clean, clean_code, confirm=confirm),
                                           execution())
        assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings, name


def test_the_entry_point_runs_every_launch_again_at_the_captured_addresses(tmp_path, monkeypatch):
    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 1)
    monkeypatch.setattr(volta_adapter, "assembly", lambda data, *, deadline=None: "\t.text\n")
    configs = []

    def run(binary, isa, config, **kwargs):
        configs.append(json.loads(Path(config).read_text()))
        return volta_adapter.VoltaRun(returncode=1, log="GRAPH VERIFICATION: REJECTED (x)\n", memory_bytes=0,
                                      seconds=0.1)

    monkeypatch.setattr(volta_adapter, "run", run)
    (entry,) = entrypoint._volta(args, tmp_path / "out", manifest)
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path / "probe"), verify_files=True)
    exact = volta_adapter.launch_config(capsule, _info(capsule), volta_adapter.changed_allocations(capsule),
                                        exact=True)
    assert len(configs) == 2 and configs[1] == exact
    assert json.loads((tmp_path / "out" / entry["confirm"]["launch_config"]).read_text()) == exact
    # A run that found nothing is run again too: a proof must hold at the captured addresses.
    configs.clear()
    entrypoint, args, manifest = _entrypoint_args(tmp_path / "again", monkeypatch, 1)
    monkeypatch.setattr(volta_adapter, "run", lambda binary, isa, config, **kwargs: (
        configs.append(config), volta_adapter.VoltaRun(0, "GRAPH VERIFICATION: VERIFIED (x)\n", 0, 0.1))[1])
    (entry,) = entrypoint._volta(args, tmp_path / "again" / "out", manifest)
    assert len(configs) == 2 and entry["confirm"]["failure"] == ""


def test_the_entry_points_check_the_deadline_before_building_a_capsule(tmp_path, monkeypatch):
    entrypoint, args, manifest = _entrypoint_args(tmp_path, monkeypatch, 2)
    monkeypatch.setattr(entrypoint, "_capsule", lambda *a: pytest.fail("a capsule was built after the deadline"))
    args.deadline = 0.0
    assert all(entry["error"].startswith("not analysed") for entry in entrypoint._volta(args, tmp_path, manifest))
    assert all(entry["error"].startswith("not analysed") for entry in entrypoint._rocjitsu(args, tmp_path, manifest))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the memory limit Volta runs under is Linux's")
def test_a_report_longer_than_the_limit_stops_the_run(tmp_path, monkeypatch):
    script = tmp_path / "volta"
    script.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write('x' * 100000)\nsys.stdout.flush()\n")
    script.chmod(0o755)
    monkeypatch.setattr(volta_adapter, "LOG_LIMIT_BYTES", 4096)
    run = volta_adapter.run(str(script), tmp_path / "kernel.s", tmp_path / "launch.json", cpu_seconds=10)
    assert run.failure.startswith("report: volta wrote more than 4096 bytes") and len(run.log) <= 4096


def test_an_overrun_named_by_another_array_at_the_captured_addresses_is_still_confirmed():
    from src.eval_tools.plugins.volta import _judged_runs

    captured = ((0x1000, 0x1010), (0x1100, 0x1110))
    # Read 0x200 bytes past a0: a0+0x200 apart, but past a1 (a1+0x100) at the captured addresses.
    log, code = volta_log(abort="wave 1 aborted at instruction 6: 4-byte read at 0x100000200 is not an element of "
                                "an input array")
    run = read_log(log, code, ((0x100000000, 0x100000010), (0x200000000, 0x200000010)), captured=captured)
    there, there_code = volta_log(abort="wave 1 aborted at instruction 6: 4-byte read at 0x1200 is not an element "
                                        "of an input array")
    confirm = read_log(there, there_code, captured, captured=captured)
    result, _ = _judged_runs([run], "k", [confirm])
    assert result.status == "finding"
    # Another instruction there is not a confirmation, nor the same instruction reading another address.
    elsewhere = read_log(there.replace("instruction 6", "instruction 9"), there_code, captured, captured=captured)
    assert _judged_runs([run], "k", [elsewhere])[0].status == "inconclusive"
    other = read_log(there.replace("0x1200", "0x1204"), there_code, captured, captured=captured)
    assert _judged_runs([run], "k", [other])[0].status == "inconclusive"


def test_a_repeated_conflict_stays_unexcusable_when_any_run_left_witnesses_unnamed():
    from src.eval_tools.plugins.volta import Verdict, _distinct_verdicts

    site = "`x` (t1) <- `y` (t2)"
    listed = Verdict("memory-conflict freedom", 3, "rejected", site, site=site)
    partial = Verdict("memory-conflict freedom", 3, "rejected", site, site=site, excusable=False)
    for order in ((listed, partial), (partial, listed)):
        (kept,) = _distinct_verdicts(order)
        assert kept.excusable is False


def test_a_report_with_thousands_of_witnesses_is_confirmed_in_one_pass():
    import time

    from src.eval_tools.plugins.volta import _judged_runs

    witnesses = "".join(_READ_AFTER_WRITE.replace("addr: 256", f"addr: {4 * index}") for index in range(2048))
    log, code = volta_log({"memory-conflict freedom": witnesses})
    run = read_log(log, code, ())
    started = time.monotonic()
    result, _ = _judged_runs([run], "k", [run])
    # Each confirming run is judged once, not once per witness.
    assert time.monotonic() - started < 5 and len(result.findings) == 2048


def test_a_hidden_argument_the_capture_does_not_record_makes_the_launch_undescribable():
    from src.tools.arena_eval import codeobject
    from tests.eval_tools.test_hip_launch_capture import code_object, kernel_metadata

    known = [(0, 8, "global_buffer"), (8, 4, "hidden_block_count_x"), (20, 2, "hidden_group_size_x"),
             (26, 2, "hidden_remainder_x"), (40, 8, "hidden_global_offset_x")]
    info = codeobject.kernels(code_object(kernel_metadata("k", known, 64)))["k"]
    params = volta_adapter.kernel_arguments(info, (3, 1, 1), (64, 1, 1), 0, {0: "a0"}, {})
    assert params[:2] == [{"ptr": "a0"}, {"int": 3}]
    # A hostcall buffer (printf, assert) holds a runtime address the capture does not record.
    unknown = known + [(48, 8, "hidden_hostcall_buffer")]
    info = codeobject.kernels(code_object(kernel_metadata("k", unknown, 64)))["k"]
    with pytest.raises(volta_adapter.VoltaInputError, match="hidden_hostcall_buffer"):
        volta_adapter.kernel_arguments(info, (3, 1, 1), (64, 1, 1), 0, {0: "a0"}, {})
