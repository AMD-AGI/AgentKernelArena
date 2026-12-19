import json

import pytest

from src.eval_tools.plugins.base import FINDING, INCONCLUSIVE, PASS, TOOL_ERROR
from src.eval_tools.plugins.parsers import (
    parse_consan,
    parse_fpsan_comparison,
    parse_gpu_asan,
    parse_rocjitsu,
    parse_waitcheck,
    rocjitsu_dispatch_kernels,
)


def test_gpu_asan_extracts_memory_finding():
    stderr = "ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1234"
    result = parse_gpu_asan("", stderr, 1, attested=True)
    assert result.status == FINDING
    assert result.findings[0].kind == "heap-buffer-overflow"


def test_gpu_asan_clean_requires_build_attestation():
    assert parse_gpu_asan("safe", "", 0, attested=False).status == INCONCLUSIVE
    assert parse_gpu_asan("safe", "", 0, attested=True).status == PASS


@pytest.mark.parametrize(
    "output",
    (
        "AddressSanitizer initialized successfully",
        "Begin function __asan_report_load4",
    ),
)
def test_gpu_asan_does_not_treat_non_report_markers_as_findings(output):
    result = parse_gpu_asan(output, "", 0, attested=True)
    assert result.status == PASS
    assert not result.findings


def test_rocjitsu_parses_structured_race_block():
    report = '''
[rocjitsu] Kernel dispatch: "lds_race_kernel_0"
RACE type=LDS reg=508 wave=0 lane=0 wg=0,0,0 conflict=unknown
Race on LDS byte 508
  ==> ds_write_b32 v2, v0
  ==> ds_read_b32 v0, v0
END_RACE
'''
    result = parse_rocjitsu("", "", 0, attested=True, report_text=report)
    assert result.status == FINDING
    assert result.findings[0].kind == "lds-race"
    assert result.findings[0].kernel == "lds_race_kernel_0"
    assert result.findings[0].metadata["register_or_byte"] == 508


def test_rocjitsu_clean_requires_dispatch_attestation():
    assert parse_rocjitsu("done", "", 0, attested=False).status == INCONCLUSIVE
    result = parse_rocjitsu('[rocjitsu] Kernel dispatch: "safe"', "", 0, attested=True)
    assert result.status == PASS


def test_rocjitsu_parser_rejects_unstructured_dispatch_even_if_pre_attested():
    result = parse_rocjitsu(
        'Kernel dispatch: "safe"\nrocjitsu launcher output',
        "",
        0,
        attested=True,
    )
    assert result.status == INCONCLUSIVE
    assert result.reason_code == "rocjitsu_no_dispatch_observed"


def test_rocjitsu_deduplicates_races_repeated_across_sinks():
    race = '''
[rocjitsu] Kernel dispatch: "kernel"
RACE type=LDS reg=12 wave=0 lane=1 wg=0,0,0 conflict=unknown
END_RACE
'''
    result = parse_rocjitsu("", race, 0, attested=True, report_text=race)
    assert result.status == FINDING
    assert len(result.findings) == 1


_CURRENT_LDS_RACE = """[rocjitsu] Kernel dispatch: "transpose_lds" symbol="_Z13transpose_ldsPKiPi"
RACE kernel=transpose_lds symbol=_Z13transpose_ldsPKiPi dispatch=2 type=LDS access=read reg=508 wave=0 lane=0 \
wg=0,0,0 conflict=unknown
Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW).
  Current access: read at PC 0x73aee4951728.
  Conflict: transfer from VGPRs into LDS at PC 0x73aee495171c, wave 1.
  ==>  0x73aee495171c  ds_write_b32 v0, v1  ; <-- wave 1
  ==>  0x73aee4951728  ds_read_b32 v1, v1 offset:508  ; <-- wave 0 lane 0
END_RACE
"""

_CURRENT_REGISTER_RACE = """[rocjitsu] Kernel dispatch: "mfma_tail" symbol="mfma_tail.kd"
RACE kernel=mfma_tail symbol=? dispatch=1 type=VGPR access=read reg=12 wave=3 lane=0 wg=1,0,0 conflict=unknown \
producer_pc=0x7f00001000 consumer_pc=0x7f00001020 checker=core counter=vmcnt required_wait=0 width=2 \
lanes=0xffffffffffffffff bytes=0xf
Race on VGPR v12 [workgroup (1, 0, 0), wave 3, lane 0]: read-after-write (RAW).
  Current access: read at PC 0x7f00001020.
  Conflict: pending register result at PC 0x7f00001000, wave 3.
END_RACE
"""


def _loaded(base: int, size: int = 0x20000) -> str:
    """The line the replay launcher prints for a code object loaded at ``base``."""
    return f"AKA_REPLAY_LOADED base={base:#x} size={size:#x} delta={base}\n"


def test_rocjitsu_parses_the_current_lds_report_with_its_elf_symbol():
    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    result = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_LDS_RACE)
    assert result.status == FINDING
    finding = result.findings[0]
    assert finding.kind == "lds-race"
    assert finding.kernel == "_Z13transpose_ldsPKiPi"
    # The site names both instructions by their offsets in the code object
    # that holds them, never by the absolute PCs.
    assert finding.location == ("wg=(0,0,0),wave=0,lane=0,lds=508,against_wave=1,site=ds_read_b32 v1, v1 offset:508@0x11728"
                                "<-ds_write_b32 v0, v1@0x1171c")
    assert finding.metadata["access"] == "read" and finding.metadata["hazard"] == "RAW"
    assert finding.metadata["register_or_byte"] == 508 and finding.metadata["dispatch"] == "2"
    assert rocjitsu_dispatch_kernels(_CURRENT_LDS_RACE) == ("transpose_lds", "_Z13transpose_ldsPKiPi")


def test_rocjitsu_dispatch_attestation_prefers_the_elf_symbol():
    # A record whose display name is the capsule's kernel but whose symbol is another's attests nothing.
    other = '[rocjitsu] Kernel dispatch: "_Z13transpose_ldsPKiPi" symbol="_Z5otherv"\n'
    assert "_Z13transpose_ldsPKiPi" not in rocjitsu_dispatch_kernels(other, symbols=True)
    assert rocjitsu_dispatch_kernels(_CURRENT_LDS_RACE, symbols=True) == ("_Z13transpose_ldsPKiPi",)
    # A record that names no symbol counts by its display name.
    assert rocjitsu_dispatch_kernels('[rocjitsu] Kernel dispatch: "k"\n', symbols=True) == ("k",)


def test_rocjitsu_race_without_its_conflicting_access_excuses_nothing():
    from src.eval_tools.contracts import BASELINE_EXCUSABLE

    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    both = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_LDS_RACE).findings[0]
    assert BASELINE_EXCUSABLE not in both.metadata
    # The same read racing with an unnamed write: another write could race with it.
    current_only = _CURRENT_LDS_RACE.replace("  Conflict: transfer from VGPRs into LDS at PC 0x73aee495171c, wave 1.\n",
                                             "")
    finding = parse_rocjitsu(stdout, "", 0, attested=True, report_text=current_only).findings[0]
    assert "<-" not in finding.location and finding.metadata[BASELINE_EXCUSABLE] is False
    # It has no site or pattern for the baseline comparison either.
    assert "baseline_site" not in finding.metadata and "baseline_pattern" not in finding.metadata


def test_rocjitsu_races_in_different_workgroups_are_apart():
    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    race = _CURRENT_LDS_RACE.partition("RACE ")[2]
    other = "RACE " + race.replace("wg=0,0,0", "wg=1,0,0")
    result = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_LDS_RACE + other)
    # The same race on another workgroup's LDS is a report of its own.
    assert [item.location.split(",wave=")[0] for item in result.findings] == ["wg=(0,0,0)", "wg=(1,0,0)"]


def test_rocjitsu_baseline_site_leaves_out_where_a_run_first_saw_the_race():
    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE

    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    first = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_LDS_RACE).findings[0]
    # rocJITsu reports a race once, from the workgroup, wave and lane that
    # reached it first; another run of the same code object names others.
    again = _CURRENT_LDS_RACE.replace("wave=0 lane=0 wg=0,0,0", "wave=2 lane=5 wg=37,0,0").replace(
        "reg=508", "reg=636").replace("wave 1.", "wave 3.")
    assert again != _CURRENT_LDS_RACE and "wg=37,0,0" in again
    second = parse_rocjitsu(stdout, "", 0, attested=True, report_text=again).findings[0]
    assert second.location.startswith("wg=(37,0,0),wave=2,lane=5,lds=636,against_wave=3,site=")
    assert first.location != second.location
    # What the baseline comparison matches on is the two accesses' offsets in their code object.
    assert first.metadata[BASELINE_SITE] == second.metadata[BASELINE_SITE] == "lds,RAW,site=@0x11728<-@0x1171c"
    # And, for code that moved, the hazard between the two instructions by name.
    assert first.metadata[BASELINE_PATTERN] == second.metadata[BASELINE_PATTERN] == "RAW lds ds_read_b32<-ds_write_b32"
    assert second.metadata["workgroup"] == "37,0,0" and second.metadata["against_wave"] == "3"


def test_rocjitsu_pattern_names_a_load_into_lds_and_needs_both_instructions():
    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE
    from src.eval_tools.plugins.parsers import instruction_name

    assert instruction_name("buffer_load_dwordx4 v178, s[16:19], s22 offen lds") == "buffer_load_dwordx4 lds"
    # Wherever the modifier stands among the operands.
    assert instruction_name("buffer_load_dwordx4 v178, s[16:19], s22 offen lds glc") == "buffer_load_dwordx4 lds"
    assert instruction_name("buffer_load_dwordx4 v178, s[16:19], s22 offen") == "buffer_load_dwordx4"
    assert instruction_name("ds_read_b64_tr_b8 v[122:123], v102 offset:2048") == "ds_read_b64_tr_b8"
    assert instruction_name("?") == instruction_name("") == instruction_name(None) == ""
    # A register hazard whose trace rows are missing has a site (the two
    # offsets) but no pattern: only the same offsets match it.
    register = parse_rocjitsu(_loaded(0x7F00000000), "", 0, attested=True,
                              report_text=_CURRENT_REGISTER_RACE).findings[0]
    assert register.metadata[BASELINE_SITE] == "vgpr,RAW,counter=vmcnt,site=@0x1020<-@0x1000"
    assert BASELINE_PATTERN not in register.metadata
    assert register.location.endswith(",site=?@0x1020<-?@0x1000")


def test_rocjitsu_site_is_the_same_with_and_without_the_trace_rows():
    from src.eval_tools.contracts import BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE, ExecutionRecord
    from src.eval_tools.manager import _baseline_reports_every
    from src.eval_tools.plugins.base import parsed_to_run_result
    from src.eval_tools.plugins.parsers import in_code_object

    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    # The same report with the disassembly rows of its two accesses cut off (a truncated trace).
    bare = "\n".join(line for line in _CURRENT_LDS_RACE.splitlines()
                     if "ds_read_b32" not in line and "ds_write_b32" not in line) + "\n"
    assert bare != _CURRENT_LDS_RACE and "Current access" in bare

    def findings(report: str, code_object: str):
        parsed = in_code_object(parse_rocjitsu(stdout, "", 0, attested=True, report_text=report), code_object)
        return parsed_to_run_result("rocjitsu", parsed, ExecutionRecord(command=("rocjitsu",), returncode=0)).findings

    full, cut = findings(_CURRENT_LDS_RACE, "c" * 64), findings(bare, "c" * 64)
    assert full[0].metadata[BASELINE_SITE] == cut[0].metadata[BASELINE_SITE]
    assert BASELINE_PATTERN in full[0].metadata and BASELINE_PATTERN not in cut[0].metadata
    assert full[0].metadata[BASELINE_OBJECT] == cut[0].metadata[BASELINE_OBJECT] == "c" * 64
    # In one code object the two offsets say which accesses these are: the same race, either way round.
    assert _baseline_reports_every(cut, full) and _baseline_reports_every(full, cut)
    # In another code object other instructions can lie at these offsets.
    assert not _baseline_reports_every(findings(bare, "d" * 64), full)
    # Also when neither report has all its rows: here one names a ds_read_b32 and the other a ds_read_b64
    # at the same offset, and neither names the write.
    half = "\n".join(line for line in _CURRENT_LDS_RACE.splitlines() if "ds_write_b32" not in line) + "\n"
    other = half.replace("ds_read_b32", "ds_read_b64")
    assert findings(half, "c" * 64)[0].metadata[BASELINE_SITE] == findings(other, "d" * 64)[0].metadata[BASELINE_SITE]
    assert BASELINE_PATTERN not in findings(half, "c" * 64)[0].metadata
    assert not _baseline_reports_every(findings(other, "d" * 64), findings(half, "c" * 64))
    assert _baseline_reports_every(findings(half, "c" * 64), findings(half, "c" * 64))


def test_rocjitsu_report_without_a_load_address_is_not_compared():
    from src.eval_tools.contracts import BASELINE_EXCUSABLE, BASELINE_PATTERN, BASELINE_SITE, ExecutionRecord
    from src.eval_tools.manager import _baseline_reports_every
    from src.eval_tools.plugins.base import parsed_to_run_result
    from src.eval_tools.plugins.parsers import in_code_object

    def findings(stdout: str, report: str = _CURRENT_LDS_RACE):
        parsed = in_code_object(parse_rocjitsu(stdout, "", 0, attested=True, report_text=report), "c" * 64)
        return parsed_to_run_result("rocjitsu", parsed, ExecutionRecord(command=("rocjitsu",), returncode=0)).findings

    placed = findings(_loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000))
    assert BASELINE_EXCUSABLE not in placed[0].metadata and BASELINE_SITE in placed[0].metadata
    # A runtime without the loader extension: the launcher prints no load record and the PCs stay absolute.
    # They differ from run to run, so the report is not a place in its code object: still a finding, with
    # nothing to compare it on.
    absolute = findings("")
    assert "@pc=0x73aee4951728<-" in absolute[0].locations[0] and absolute[0].locations[0].endswith("@pc=0x73aee495171c")
    assert absolute[0].metadata[BASELINE_EXCUSABLE] is False
    assert BASELINE_SITE not in absolute[0].metadata and BASELINE_PATTERN not in absolute[0].metadata
    # Neither the placed report of the same race nor the same absolute report excuses it, and it excuses
    # neither: another pair of the same instructions in the code object would look the same.
    assert not _baseline_reports_every(absolute, placed) and not _baseline_reports_every(placed, absolute)
    assert not _baseline_reports_every(absolute, absolute)
    elsewhere = findings("", _CURRENT_LDS_RACE.replace("0x73aee495", "0x71aee495"))
    assert not _baseline_reports_every(elsewhere, absolute)


def test_rocjitsu_keeps_two_hazards_between_the_same_accesses_apart():
    from itertools import permutations

    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE

    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    race = "RACE " + _CURRENT_LDS_RACE.partition("RACE ")[2]
    head = _CURRENT_LDS_RACE.partition("RACE ")[0]
    other = race.replace("read-after-write (RAW)", "write-after-read (WAR)")
    assert other != race
    sites = []
    for reports in permutations((race, other)):
        found = parse_rocjitsu(stdout, "", 0, attested=True, report_text=head + "".join(reports)).findings
        # Neither report is dropped for the other, whichever comes first, and each is a finding of its own.
        assert sorted(item.metadata["hazard"] for item in found) == ["RAW", "WAR"]
        assert len({item.metadata[BASELINE_SITE] for item in found}) == 2
        assert len({item.metadata[BASELINE_PATTERN] for item in found}) == 2
        sites.append(sorted(item.metadata[BASELINE_SITE] for item in found))
    assert sites[0] == sites[1] == ["lds,RAW,site=@0x11728<-@0x1171c", "lds,WAR,site=@0x11728<-@0x1171c"]


# Two stores of different widths to one LDS byte, from two waves.
_WAW_LDS_RACE = """[rocjitsu] Kernel dispatch: "transpose_lds" symbol="_Z13transpose_ldsPKiPi"
RACE kernel=transpose_lds symbol=_Z13transpose_ldsPKiPi dispatch=2 type=LDS access=write reg=508 wave=0 lane=0 \
wg=0,0,0 conflict=unknown
Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: write-after-write (WAW).
  Current access: write at PC 0x73aee4951728.
  Conflict: transfer from VGPRs into LDS at PC 0x73aee495171c, wave 1.
  ==>  0x73aee495171c  ds_write_b32 v0, v1  ; <-- wave 1
  ==>  0x73aee4951728  ds_write_b64 v1, v[2:3] offset:504  ; <-- wave 0 lane 0
END_RACE
"""


def test_rocjitsu_names_a_write_after_write_pair_in_one_order():
    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE, ExecutionRecord
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings
    from src.eval_tools.plugins.base import parsed_to_run_result
    from src.eval_tools.plugins.parsers import in_code_object

    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    first, second = "0x73aee4951728", "0x73aee495171c"

    def findings(report: str, code_object: str = "c" * 64):
        parsed = in_code_object(parse_rocjitsu(stdout, "", 0, attested=True, report_text=report), code_object)
        return parsed_to_run_result("rocjitsu", parsed, ExecutionRecord(command=("rocjitsu",), returncode=0)).findings

    def swapped(report: str, first: str = first, second: str = second) -> str:
        # The same two accesses, seen in the other order: the PCs of the two access lines change places.
        lines = []
        for line in report.splitlines():
            if line.lstrip().startswith("Current access:"):
                line = line.replace(first, second)
            elif line.lstrip().startswith("Conflict:"):
                line = line.replace(second, first)
            lines.append(line)
        return "\n".join(lines) + "\n"

    assert swapped(_WAW_LDS_RACE) != _WAW_LDS_RACE
    one, other = findings(_WAW_LDS_RACE), findings(swapped(_WAW_LDS_RACE))
    # Two stores that race are the same defect whichever of them a run saw second.
    assert one[0].locations != other[0].locations
    assert one[0].metadata[BASELINE_SITE] == other[0].metadata[BASELINE_SITE] == "lds,WAW,site=@0x1171c<-@0x11728"
    assert one[0].metadata[BASELINE_PATTERN] == other[0].metadata[BASELINE_PATTERN] == "WAW lds ds_write_b32<-ds_write_b64"
    assert _baseline_reports_every(other, one) and _baseline_reports_every(one, other)
    # Another build has the two stores elsewhere and the other way round (the wide one first): the site is
    # another, the pattern the same, so the race is the baseline's moved, whichever store that build's run
    # saw second.
    low, high = "0x73aee4951800", "0x73aee4951810"
    rebuilt = (_WAW_LDS_RACE.replace(second, low).replace(first, high)
               .replace("ds_write_b32 v0, v1", "@WIDE@").replace("ds_write_b64 v1, v[2:3] offset:504", "ds_write_b32 v4, v5")
               .replace("@WIDE@", "ds_write_b64 v6, v[8:9] offset:504"))
    for report in (rebuilt, swapped(rebuilt, high, low)):
        moved = findings(report, "d" * 64)
        assert moved[0].metadata[BASELINE_SITE] == "lds,WAW,site=@0x11800<-@0x11810"
        assert moved[0].metadata[BASELINE_PATTERN] == "WAW lds ds_write_b32<-ds_write_b64"
        assert _moved_findings(moved, one) == moved
    # A store racing with another partner is another pair.
    partner = findings(_WAW_LDS_RACE.replace(f"at PC {second}, wave 1", "at PC 0x73aee4951730, wave 1"))
    assert partner[0].metadata[BASELINE_SITE] == "lds,WAW,site=@0x11728<-@0x11730"
    assert not _baseline_reports_every(partner, one)
    # A read after a write keeps its direction: which access came second is what the hazard is.
    raw, back = findings(_CURRENT_LDS_RACE), findings(swapped(_CURRENT_LDS_RACE))
    assert raw[0].metadata[BASELINE_SITE] == "lds,RAW,site=@0x11728<-@0x1171c"
    assert raw[0].metadata[BASELINE_PATTERN] == "RAW lds ds_read_b32<-ds_write_b32"
    assert back[0].metadata[BASELINE_SITE] == "lds,RAW,site=@0x1171c<-@0x11728"
    assert not _baseline_reports_every(back, raw)


def test_findings_are_marked_with_their_code_object():
    from src.eval_tools.contracts import BASELINE_OBJECT
    from src.eval_tools.plugins.parsers import in_code_object

    result = parse_rocjitsu(_loaded(0x7F00000000), "", 0, attested=True, report_text=_CURRENT_REGISTER_RACE)
    marked = in_code_object(result, "c" * 64)
    assert [item.metadata[BASELINE_OBJECT] for item in marked.findings] == ["c" * 64]
    assert marked.findings[0].location == result.findings[0].location
    assert BASELINE_OBJECT not in result.findings[0].metadata and in_code_object(result, "") is result


def test_rocjitsu_races_with_different_opposing_waves_are_apart():
    stdout = _loaded(0x73AEE4900000, 0x9000) + _loaded(0x73AEE4940000)
    race = _CURRENT_LDS_RACE.partition("RACE ")[2]
    other = "RACE " + race.replace("wave 1.", "wave 2.")
    result = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_LDS_RACE + other)
    # The same instructions and byte racing with another wave is another report, with a location of its own.
    assert [item.location.split(",site=")[0] for item in result.findings] == [
        "wg=(0,0,0),wave=0,lane=0,lds=508,against_wave=1", "wg=(0,0,0),wave=0,lane=0,lds=508,against_wave=2"]
    # For the baseline comparison both are the race between these two instructions: which wave, lane and
    # byte a report names is what a run saw first, not another defect in the code.
    from src.eval_tools.contracts import BASELINE_SITE
    assert len({item.metadata[BASELINE_SITE] for item in result.findings}) == 1


def test_rocjitsu_parses_a_register_wait_hazard():
    result = parse_rocjitsu(_loaded(0x7F00000000), "", 0, attested=True, report_text=_CURRENT_REGISTER_RACE)
    assert result.status == FINDING
    finding = result.findings[0]
    # An unresolved symbol ("?") falls back to the display name.
    assert finding.kind == "vgpr-race" and finding.kernel == "mfma_tail"
    assert finding.metadata["counter"] == "vmcnt" and finding.metadata["required_wait"] == "0"
    assert "register 12" in finding.message
    # PCs move between runs; they stay out of the identity the baseline matches on.
    assert "0x7f" not in finding.location
    assert finding.location == "wg=(1,0,0),wave=3,lane=0,vgpr=12,counter=vmcnt,against_wave=3,site=?@0x1020<-?@0x1000"


def test_rocjitsu_keeps_reports_of_one_register_at_different_sites_apart():
    moved = _CURRENT_REGISTER_RACE.replace("consumer_pc=0x7f00001020", "consumer_pc=0x7f00001040")
    result = parse_rocjitsu(_loaded(0x7F00000000), _CURRENT_REGISTER_RACE, 0, attested=True, report_text=moved)
    assert len(result.findings) == 2 and len({item.location for item in result.findings}) == 2


def test_rocjitsu_tells_hazards_at_different_instructions_apart():
    # Same wave, lane, register and counter; another consumer instruction is another defect.
    moved = _CURRENT_REGISTER_RACE.replace("consumer_pc=0x7f00001020", "consumer_pc=0x7f00001040")
    stdout = _loaded(0x7F00000000)
    first = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_REGISTER_RACE).findings[0]
    second = parse_rocjitsu(stdout, "", 0, attested=True, report_text=moved).findings[0]
    assert first.location != second.location
    # The same code loaded at another address keeps its location.
    relocated = _CURRENT_REGISTER_RACE.replace("0x7f0000", "0x5a0000")
    assert parse_rocjitsu(_loaded(0x5A00000000), "", 0, attested=True,
                          report_text=relocated).findings[0].location == first.location


def test_rocjitsu_tells_copies_of_one_instruction_sequence_apart():
    # The same two instructions the same distance apart, at another offset
    # in the kernel: another defect, which a baseline report of the first
    # copy must not excuse.
    copy = _CURRENT_REGISTER_RACE.replace("0x7f00001020", "0x7f00002020").replace("0x7f00001000", "0x7f00002000")
    stdout = _loaded(0x7F00000000)
    first = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_REGISTER_RACE).findings[0]
    second = parse_rocjitsu(stdout, "", 0, attested=True, report_text=copy).findings[0]
    assert first.location != second.location


def test_rocjitsu_keeps_absolute_pcs_when_the_load_address_is_unknown():
    # Without the launcher's load addresses, a site matches a baseline's only
    # at the same address; a report outside every loaded code object too.
    for stdout in ("", _loaded(0x5A00000000)):
        finding = parse_rocjitsu(stdout, "", 0, attested=True, report_text=_CURRENT_REGISTER_RACE).findings[0]
        assert finding.location.endswith("site=?@pc=0x7f00001020<-?@pc=0x7f00001000")


def test_rocjitsu_keeps_reports_from_different_wait_counters_apart():
    other = _CURRENT_REGISTER_RACE.replace("counter=vmcnt", "counter=lgkmcnt")
    result = parse_rocjitsu("", _CURRENT_REGISTER_RACE, 0, attested=True, report_text=other)
    assert len(result.findings) == 2


def test_rocjitsu_ignores_prose_lines_that_start_with_race():
    text = '[rocjitsu] Kernel dispatch: "k"\nRACE DETECTION SUMMARY: no races\n'
    assert parse_rocjitsu(text, "", 0, attested=True).status == PASS


def test_rocjitsu_parses_a_sink_tagged_header():
    tagged = "\n".join(f"[race] {line}" if line.startswith("RACE ") else line
                       for line in _CURRENT_LDS_RACE.splitlines())
    result = parse_rocjitsu("", "", 0, attested=True, report_text=tagged)
    assert result.status == FINDING and result.findings[0].kernel == "_Z13transpose_ldsPKiPi"


def fpsan_line(reference="abc", candidate="abc", instrumented=True):
    return "AKA_FPSAN_RESULT " + json.dumps(
        {"instrumented": instrumented, "reference_digest": reference, "candidate_digest": candidate}
    )


def test_fpsan_parser_detects_semantic_mismatch():
    result = parse_fpsan_comparison(fpsan_line("abc", "def"), "", 0, attested=True)
    assert result.status == FINDING
    assert result.findings[0].kind == "floating-point-semantic-mismatch"


def test_fpsan_parser_requires_comparison_and_attestation():
    assert parse_fpsan_comparison(fpsan_line(), "", 0, attested=False).status == INCONCLUSIVE
    assert parse_fpsan_comparison("ordinary correctness pass", "", 0, attested=True).status == TOOL_ERROR
    assert parse_fpsan_comparison(fpsan_line(), "", 0, attested=True).status == PASS
    assert parse_fpsan_comparison("", "crash", 2, attested=True).status == TOOL_ERROR


def test_fpsan_parser_rejects_multiple_result_records():
    result = parse_fpsan_comparison(
        "\n".join((fpsan_line("abc", "def"), fpsan_line("abc", "abc"))),
        "",
        0,
        attested=True,
    )
    assert result.status == TOOL_ERROR
    assert result.reason_code == "fpsan_multiple_results"


def test_fpsan_parser_never_reports_clean_after_process_failure():
    for returncode in (139, None):
        result = parse_fpsan_comparison(
            fpsan_line(), "", returncode, attested=True
        )
        assert result.status == TOOL_ERROR
        assert result.reason_code == "fpsan_process_failed"


@pytest.mark.parametrize(
    ("reference", "candidate"),
    (("", ""), ("abc", ""), ("", "abc")),
)
def test_fpsan_parser_rejects_empty_digests(reference, candidate):
    result = parse_fpsan_comparison(
        fpsan_line(reference, candidate), "", 0, attested=True
    )
    assert result.status == TOOL_ERROR
    assert result.reason_code == "fpsan_digest_empty"


def waitcheck_line(*, diagnostics=None, passed=True, complete=True):
    diagnostics = diagnostics or []
    payload = {
        "schema_version": 1,
        "code_object_sha256": "a" * 64,
        "target": "gfx950",
        "expected_kernel": "kernel",
        "kernel_entry": 64,
        "inventory_attested": True,
        "api_status": 0,
        "analysis_complete": complete,
        "instructions_analyzed": 8,
        "memory_events_tracked": 1,
        "kernels_discovered": 1,
        "kernels_analyzed": 1,
        "diagnostics_observed": len(diagnostics),
        "diagnostics_reported": len(diagnostics),
        "diagnostics_truncated": False,
        "stopped_early": False,
        "passed": passed,
        "diagnostics": diagnostics,
    }
    return "AKA_WAITCHECK_RESULT " + json.dumps(payload)


def parse_waitcheck_fixture(text, returncode=0):
    return parse_waitcheck(
        text,
        "",
        returncode,
        expected_sha256="a" * 64,
        expected_target="gfx950",
        expected_kernel="kernel",
        expected_entry=64,
    )


def test_waitcheck_clean_requires_lossless_complete_exact_kernel_analysis():
    assert parse_waitcheck_fixture(waitcheck_line()).status == PASS
    incomplete = parse_waitcheck_fixture(waitcheck_line(complete=False))
    assert incomplete.status == INCONCLUSIVE
    assert incomplete.reason_code == "waitcheck_analysis_incomplete"


def test_waitcheck_returns_structured_hazard():
    diagnostic = {
        "code": "wait-counter",
        "kernel_name": "kernel",
        "kernel_entry": 64,
        "section_name": ".text",
        "section_offset": 80,
        "message": "missing s_wait_kmcnt <= 0",
    }
    result = parse_waitcheck_fixture(
        waitcheck_line(diagnostics=[diagnostic], passed=False)
    )
    assert result.status == FINDING
    assert result.findings[0].kind == "wait-hazard-wait-counter"
    assert result.findings[0].kernel == "kernel"
    # A diagnostic that names neither the producer's offset nor its
    # instructions has no pattern, and a site that says so.
    assert "baseline_pattern" not in result.findings[0].metadata
    assert result.findings[0].metadata["baseline_site"] == ".text+0x50<-?"
    assert result.findings[0].location == ".text+0x50"
    # The code object it was found in.
    assert result.findings[0].metadata["baseline_object"] == "a" * 64
    # An offset that is not a number is an invalid diagnostic, not a crash.
    broken = parse_waitcheck_fixture(waitcheck_line(diagnostics=[{**diagnostic, "section_offset": None}],
                                                    passed=False))
    assert (broken.status, broken.reason_code) == (TOOL_ERROR, "waitcheck_diagnostic_invalid")
    # Nor is one without an offset a hazard at the start of the section.
    unplaced = {key: value for key, value in diagnostic.items() if key != "section_offset"}
    absent = parse_waitcheck_fixture(waitcheck_line(diagnostics=[unplaced], passed=False))
    assert (absent.status, absent.reason_code) == (TOOL_ERROR, "waitcheck_diagnostic_invalid")
    # Next to a hazard that says where it is, that hazard stays a finding. The list is then not all of the
    # kernel's hazards, so no baseline excuses it. A record that says nothing at all is one of these, not a
    # diagnostic of another kernel.
    for extra in (unplaced, "not a record", {}, {"section_offset": "80"}):
        for diagnostics in ([extra, diagnostic], [diagnostic, extra]):
            both = parse_waitcheck_fixture(waitcheck_line(diagnostics=diagnostics, passed=False))
            assert both.status == FINDING and [item.location for item in both.findings] == [".text+0x50"]
            assert both.findings[0].metadata["baseline_excusable"] is False
            assert both.details == "1 other diagnostic(s) did not say where they are"
    assert "baseline_excusable" not in result.findings[0].metadata
    # A diagnostic that says where it is and names another kernel still leaves the record unattributed.
    foreign = parse_waitcheck_fixture(waitcheck_line(
        diagnostics=[diagnostic, {**diagnostic, "kernel_name": "other"}], passed=False))
    assert (foreign.status, foreign.reason_code) == (INCONCLUSIVE, "waitcheck_diagnostic_kernel_mismatch")
    # The tool's record does not set the comparison's own keys.
    marked = parse_waitcheck_fixture(waitcheck_line(
        diagnostics=[{**diagnostic, "baseline_excusable": False, "baseline_object": "f" * 64}], passed=False))
    assert "baseline_excusable" not in marked.findings[0].metadata
    assert marked.findings[0].metadata["baseline_object"] == "a" * 64


def test_waitcheck_hazard_pattern_names_the_two_instructions_without_operands():
    from src.eval_tools.contracts import BASELINE_PATTERN, BASELINE_SITE

    def diagnostic(offset: int, register: int, **extra) -> dict:
        return {"code": "wait-counter", "kernel_name": "kernel", "kernel_entry": 64, "section_name": ".text",
                "section_offset": offset, "counter": 2, "register_index": register,
                "message": f"missing s_waitcnt lgkmcnt(14) before use of v{register}",
                "instruction": f"v_mfma_scale_f32_32x32x64_f8f6f4 v[48:63], v[{register - 2}:{register + 5}], v[64:71]",
                "producer_instruction": f"ds_read_b64_tr_b8 v[{register}:{register + 1}], v102 offset:2048",
                "producer_section_offset": offset - 580, **extra}

    here = parse_waitcheck_fixture(waitcheck_line(diagnostics=[diagnostic(0x12B0, 122)], passed=False)).findings[0]
    # The same hazard in a kernel laid out differently: other offsets and registers.
    moved = parse_waitcheck_fixture(waitcheck_line(diagnostics=[diagnostic(0x1200, 124)], passed=False)).findings[0]
    assert here.location == ".text+0x12b0" and moved.location == ".text+0x1200"
    assert here.metadata[BASELINE_PATTERN] == moved.metadata[BASELINE_PATTERN] == (
        "counter 2 v_mfma_scale_f32_32x32x64_f8f6f4<-ds_read_b64_tr_b8")
    # The site is both instructions: the one that uses the result and the one that produced it.
    assert here.metadata[BASELINE_SITE] == "counter 2 .text+0x12b0<-.text+0x106c"
    # Two results used by one instruction are two missing waits, at one location.
    second = diagnostic(0x12B0, 124)
    second["producer_section_offset"] += 8
    both = parse_waitcheck_fixture(waitcheck_line(diagnostics=[diagnostic(0x12B0, 122), second], passed=False)).findings
    assert both[0].location == both[1].location
    assert [item.metadata[BASELINE_SITE] for item in both] == [
        "counter 2 .text+0x12b0<-.text+0x106c", "counter 2 .text+0x12b0<-.text+0x1074"]
    # Without the producer's offset the diagnostic still says which counter and which instruction: it is not
    # the finding of another counter at this offset, nor one whose producer is known.
    half = diagnostic(0x12B0, 122)
    del half["producer_section_offset"]
    half = parse_waitcheck_fixture(waitcheck_line(diagnostics=[half], passed=False)).findings[0]
    assert half.metadata[BASELINE_SITE] == "counter 2 .text+0x12b0<-?"
    assert half.metadata[BASELINE_PATTERN] == here.metadata[BASELINE_PATTERN]
    other_counter = diagnostic(0x12B0, 122, counter=1)
    del other_counter["producer_section_offset"]
    other_counter = parse_waitcheck_fixture(waitcheck_line(diagnostics=[other_counter], passed=False)).findings[0]
    assert other_counter.metadata[BASELINE_SITE] == "counter 1 .text+0x12b0<-?"
    assert other_counter.location == half.location
    assert len({item.metadata[BASELINE_SITE] for item in (here, half, other_counter)}) == 3
    # The tool's own record cannot set the pattern.
    forged = parse_waitcheck_fixture(waitcheck_line(
        diagnostics=[diagnostic(0x1200, 124, baseline_pattern="anything", producer_instruction="")],
        passed=False)).findings[0]
    assert BASELINE_PATTERN not in forged.metadata


def _coverage_line():
    values = {
        "reader": "7",
        "flavor": "moi",
        "engine": "record_replay",
        "analysis_complete": "true",
        "expert_limit": "false",
    }
    for kind in ("access", "barrier", "atomic", "fence"):
        discovered = 1 if kind == "access" else 0
        values.update(
            {
                f"{kind}_discovered": str(discovered),
                f"{kind}_supported": str(discovered),
                f"{kind}_selected": str(discovered),
                f"{kind}_patched": str(discovered),
                f"{kind}_unsupported": "0",
                f"{kind}_resource_failed": "0",
                f"{kind}_placement_or_lowering_failed": "0",
                f"{kind}_expert_limit_omitted": "0",
            }
        )
    values["load"] = "1"
    return "[rocjitsu-dbi-hooks] ConSan coverage " + " ".join(
        f"{key}={value}" for key, value in values.items()
    )


def consan_log(*, diagnostic=False, complete=True, oracle=True):
    fingerprint = "fnv1a64:0123456789abcdef"
    run = "AKA_CONSAN_RUN " + json.dumps(
        {
            "schema_version": 1,
            "code_object_sha256": "b" * 64,
            "code_object_fingerprint": fingerprint,
            "mode": "record-replay",
            "instrumented_returncode": 0,
            "oracle_returncode": 0 if oracle else 1,
            "oracle_passed": oracle,
        }
    )
    patch = (
        "[rocjitsu-dbi-hooks] ConSan patch end reader=7 visited=true "
        "modified=true outcome=modified-valid errors=0 warnings=0 patches=3 patch_ms=1.0"
    )
    report = (
        "[rocjitsu-dbi-hooks] ConSan MOI auto report reader=7 "
        f"code_object={fingerprint} dispatch_tokens=1/2048"
    )
    true_or_false = "true" if complete else "false"
    incomplete = "0" if complete else "1"
    verdict = (
        "[rocjitsu-dbi-hooks] ConSan analysis verdict applicable=true "
        f"analysis_complete={true_or_false} static_complete={true_or_false} "
        f"dynamic_complete={true_or_false} applicable_code_objects=1 "
        f"incomplete_code_objects={incomplete} access=1/1 barrier=0/0 "
        "atomic=0/0 fence=0/0 visible_evidence=1 "
        f"dynamic_incomplete={incomplete} record_replay_bank_saturation=0 "
        "record_replay_invalid_site_tokens=0 replay_unsupported_access=0 "
        "replay_unsupported_atomics=0 replay_unsupported_fences=0 replay_metadata_full=0"
    )
    report_setup_noise = (
        "[rocjitsu-dbi-hooks] ConSan MOI auto report plan reader=7 "
        "outcome=complete required_bytes=4096"
    )
    report_buffer_noise = (
        "[rocjitsu-dbi-hooks] ConSan MOI auto report buffer reader=7 "
        "bytes=4096 allocation_outcome=allocated"
    )
    lines = [
        patch,
        _coverage_line(),
        report_setup_noise,
        report_buffer_noise,
        report,
    ]
    if diagnostic:
        lines.append(
            "[rocjitsu-dbi-hooks] ConSan MOI auto replay diagnostic reader=7 "
            f"index=0 kind=1 code_object={fingerprint} first_inst=0x40 "
            "second_inst=0x48 first_lds=[0,4) second_lds=[0,4)"
        )
    lines.extend((verdict, run))
    return "\n".join(lines)


def parse_consan_fixture(text, returncode=0):
    return parse_consan(
        text,
        "",
        returncode,
        expected_sha256="b" * 64,
        expected_fingerprint="fnv1a64:0123456789abcdef",
    )


def test_consan_clean_requires_complete_coverage_dispatch_and_oracle():
    assert parse_consan_fixture(consan_log()).status == PASS
    assert parse_consan_fixture(consan_log(complete=False)).status == INCONCLUSIVE
    failed_oracle = parse_consan_fixture(consan_log(oracle=False), returncode=1)
    assert failed_oracle.status == TOOL_ERROR


def test_consan_reports_only_exact_code_object_diagnostics():
    result = parse_consan_fixture(consan_log(diagnostic=True))
    assert result.status == FINDING
    assert result.findings[0].kind == "lds-concurrency-race"
    unrelated = consan_log(diagnostic=True).replace(
        "code_object=fnv1a64:0123456789abcdef first_inst",
        "code_object=fnv1a64:ffffffffffffffff first_inst",
    )
    assert parse_consan_fixture(unrelated).status == PASS
