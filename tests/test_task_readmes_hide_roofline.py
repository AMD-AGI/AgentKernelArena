"""A task's README is part of the agent's prompt, so it does not give the task's roofline away.

It does not name the roofline, state a time of the task's ``roofline.json``, compute a time from the
device's peak rates (the roofline's own formula) or call a figure a limit. An estimate of the
baseline's time that names no rate is refused only where it equals a time of the roofline at the
digits it is written with. The workspace also gets ``workload_evidence.json``, which is held to the
same rules. Reads every task README and evidence file and the ``roofline.json`` beside it; nothing
is run.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks"
READMES = sorted(TASKS.glob("**/README.md"))
EVIDENCE = sorted(TASKS.glob("**/workload_evidence.json"))
TIME = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(us|µs|μs|ms)\b")
KEYS = ("estimate_us", "bound_us")
SENTENCE = re.compile(r"(?<=[.;])\s+|\n\s*\n")
# The first time of a range: "10 to 12 us", "15-30 us".
RANGE_START = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:-|to|/|\.\.)\s*(?=\d+(?:\.\d+)?\s*(us|µs|μs|ms)\b)")
# "bytes / 4.5 TB/s + flops at 2 PFLOP/s + 4 us": a time at the device's peak bandwidth or matrix rate.
# A measured rate is refused as well: the estimate is the operator's work at the rates the device sustains.
DEVICE_RATE = re.compile(r"\d\s*[TG]B/s|[PTG]FLOP/s|[PTG]FLOPS\b|e1\d\s*(?:B|flops?|FLOPs?)/s|/\s*\d(?:\.\d+)?e1\d\b")
# Measured times that happen to agree with a value of the task's roofline to the digits they are
# written with: task -> the passages of its README that report them, as written ("the QA audit
# measured 13.58 us"). Only that passage is exempt: the same figure elsewhere in the README is
# checked like any other. Name the measurement (the QA report, the source repository's benchmark)
# in a comment beside each entry.
MEASURED: dict[str, tuple[str, ...]] = {
    # The source repository's benchmark of its assembly kernel at 1 to 64 rows; the two times agree
    # with roofline values of the 256- and 1024-row cases at three digits.
    "flydsl/gemm/gemm_a16w16/n3072_k6144": ("AITER's tuned assembly kernel measures 13.6 to 15.4 us",),
}
STATED_LIMIT = re.compile(
    r"\bideal\b|lower bounds? of|(?:matrix|MFMA|HBM) peak|peak (?:HBM|MFMA)|far from peak|near-peak|achievable HBM|"
    r"(?:at|below) (?:the )?(?:full |HBM )?bandwidth\b|bandwidth (?:roofline|limit|estimate|model|formula)", re.I)


def _task(readme: Path) -> str:
    return readme.parent.relative_to(TASKS).as_posix()


def _lines(pattern: re.Pattern) -> list[str]:
    return [f"{_task(readme)}:{number}" for readme in READMES
            for number, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]


def _quoted_roofline_times(text: str, roofline: dict, measured: tuple[str, ...] = ()) -> set[str]:
    """The roofline times that ``text`` states.

    A time counts when it equals a roofline value rounded to the digits it is written with. One
    such time of four or more significant digits is a quotation; a time of three may also be a
    measurement that happens to agree, so three digits count only when two different written
    times each agree with a roofline value. A passage of ``measured`` ("the QA audit measured
    13.58 us") reports a recorded measurement: its first occurrence is not read, and the same
    time anywhere else in the text counts.
    """
    values = {f"{case}.{key}": float(entry[key]) for case, entry in roofline.get("cases", {}).items()
              for key in KEYS if isinstance(entry.get(key), (int, float))}
    for passage in measured:
        text = text.replace(passage, " ", 1)
    strong, weak = set(), {}
    # "6.05 to 983 us" writes two times with one unit.
    for number, unit in [*TIME.findall(text), *RANGE_START.findall(text)]:
        whole, _, fraction = number.partition(".")
        digits = (whole + fraction).lstrip("0") if fraction else whole.strip("0")
        if len(digits) < 3:
            continue
        scale = 1000.0 if unit == "ms" else 1.0
        stated = {name for name, value in values.items() if f"{value / scale:.{len(fraction)}f}" == number}
        if len(digits) >= 4:
            strong.update(stated)
        elif stated:
            weak[f"{float(number) * scale:.6g}"] = stated
    return strong.union(*weak.values()) if strong or len(weak) >= 2 else set()


def _estimated_roofline_times(text: str, roofline: dict, measured: tuple[str, ...] = ()) -> set[str]:
    """The roofline times that an estimate in ``text`` equals at the digits it is written with.

    An estimate is a time of two or more significant digits in a sentence that says "estimate",
    unless "measured" comes right before the time. Authors estimated a case's time from its bytes
    and FLOPs before QA measured it, with much the same arithmetic as the roofline's, so such a
    figure can be the hidden value. ``10 us`` is the timing floor and is not an estimate. The
    first occurrence of a passage of ``measured`` is not read, as in the quotation check.
    """
    values = {f"{case}.{key}": float(entry[key]) for case, entry in roofline.get("cases", {}).items()
              for key in KEYS if isinstance(entry.get(key), (int, float))}
    for passage in measured:
        text = text.replace(passage, " ", 1)
    stated = set()
    for sentence in SENTENCE.split(text):
        if not re.search("estimat", sentence, re.I):
            continue
        for match in [*TIME.finditer(sentence), *RANGE_START.finditer(sentence)]:
            number, unit = match.groups()
            before = sentence[max(0, match.start() - 40):match.start()].lower()
            if "measur" in before and "estimat" not in before.rsplit("measur", 1)[1]:
                continue
            whole, _, fraction = number.partition(".")
            if len((whole + fraction).lstrip("0")) < 2 or (number == "10" and unit != "ms"):
                continue
            scale = 1000.0 if unit == "ms" else 1.0
            stated.update(name for name, value in values.items() if f"{value / scale:.{len(fraction)}f}" == number)
    return stated


def test_the_task_readmes_are_found():
    assert len(READMES) > 400


def test_no_task_readme_names_the_roofline():
    named = [_task(readme) for readme in READMES if re.search("roofline", readme.read_text(encoding="utf-8"), re.I)]
    assert named == []


def _roofline_times_in_task_text(check) -> dict[str, list[str]]:
    """Per README and workload-evidence file beside a roofline, the roofline times ``check`` finds in it."""
    stated = {}
    for path in [*READMES, *EVIDENCE]:
        roofline = path.parent / "roofline.json"
        if roofline.is_file():
            times = check(path, path.read_text(encoding="utf-8"), json.loads(roofline.read_text()))
            if times:
                stated[path.relative_to(TASKS).as_posix()] = sorted(times)
    return stated


def _recorded(path: Path) -> tuple[str, ...]:
    """The passages of a README that ``MEASURED`` records as measurements; none for another file."""
    return MEASURED.get(_task(path), ()) if path.name == "README.md" else ()


def test_no_task_text_states_a_time_of_its_own_roofline():
    assert _roofline_times_in_task_text(
        lambda path, text, roofline: _quoted_roofline_times(text, roofline, _recorded(path))) == {}


def test_no_task_text_estimates_a_time_of_its_own_roofline():
    assert _roofline_times_in_task_text(
        lambda path, text, roofline: _estimated_roofline_times(text, roofline, _recorded(path))) == {}


def test_every_recorded_measurement_is_still_in_its_readme():
    stale = {task: [passage for passage in passages
                    if passage not in (TASKS / task / "README.md").read_text(encoding="utf-8") or not TIME.search(passage)]
             for task, passages in MEASURED.items()}
    assert {task: passages for task, passages in stale.items() if passages} == {}


def test_no_task_readme_computes_a_time_from_the_device_s_peak_rates():
    assert _lines(DEVICE_RATE) == []


def test_no_workload_evidence_names_the_roofline_or_states_a_device_rate_or_a_limit():
    # The agent's workspace gets this file with the README.
    stated = [path.parent.relative_to(TASKS).as_posix() for path in EVIDENCE
              if any(pattern.search(path.read_text(encoding="utf-8"))
                     for pattern in (DEVICE_RATE, STATED_LIMIT, re.compile("roofline", re.I)))]
    assert stated == []


def test_no_task_readme_calls_a_figure_a_limit():
    assert _lines(STATED_LIMIT) == []


def test_peak_rates_and_limits_are_recognised():
    for text in ("35 MB: 7.9 us at 4.5 TB/s plus the 4 us fixed cost", "21 us at 1 PFLOP/s", "bytes / 4.5e12 B/s plus 4 us",
                 "fp8 flops / 2e15 plus a 4 us floor", "2e15 flop/s",
                 "upstream measures 14.6 us at m = 1 (the 75 MB weight at about 5 TB/s)",
                 "about 20-40 us at 30-60 TFLOP/s of float32 MFMA", "upstream reports about 560 TFLOPS",
                 "reads its weights at 900 GB/s"):
        assert DEVICE_RATE.search(text), text
    for text in ("17 us ideal", "give lower bounds of 2 .. 136 us", "at the MI355X float32 matrix peak",
                 "11 us at the MI355X peak HBM bandwidth", "the baseline is far from peak", "slower than the bandwidth estimate",
                 "about 13 us at full bandwidth"):
        assert STATED_LIMIT.search(text), text
    # Work and a regime are not rates or limits.
    for text in ("the largest is about 4.3e12 flops", "the 8192-token case is about 0.55 TFLOP", "1.17 GFLOP for batch 2",
                 "6.3M / 49152 = 128x",
                 "latency-bound rather than bandwidth-bound", "the peak limit (16x the bound)", "lower bound -5"):
        assert not DEVICE_RATE.search(text) and not STATED_LIMIT.search(text), text


def test_a_stated_roofline_time_is_recognised():
    roofline = {"cases": {"m64": {"estimate_us": 13.5841, "bound_us": 6.0472},
                          "m4096": {"estimate_us": 1016.89, "bound_us": 983.03}}}
    assert _quoted_roofline_times("the smallest case could reach 13.58 us", roofline) == {"m64.estimate_us"}
    assert _quoted_roofline_times("about 1.017 ms at best", roofline) == {"m4096.estimate_us"}
    assert _quoted_roofline_times("from 6.05 us to 983 us", roofline) == {"m64.bound_us", "m4096.bound_us"}
    # A range written with one unit states both of its ends.
    for written in ("from 6.05 to 983 us", "6.05-983 us", "6.05 .. 983 us", "between 0.00605 to 0.983 ms"):
        assert _quoted_roofline_times(written, roofline) == {"m64.bound_us", "m4096.bound_us"}, written
    assert _quoted_roofline_times("13.58 to 20 us", roofline) == {"m64.estimate_us"}
    # A passage recorded as a measurement is not a quotation. Another figure still is, and so is
    # the same figure anywhere else, in other words or in the same ones a second time.
    recorded = ("the QA audit measured 13.58 us",)
    assert _quoted_roofline_times("the QA audit measured 13.58 us", roofline, recorded) == set()
    assert _quoted_roofline_times("the QA audit measured 13.58 us; at best 1.017 ms", roofline, recorded) == {
        "m4096.estimate_us"}
    assert _quoted_roofline_times("the QA audit measured 13.58 us. A kernel could reach 13.58 us.", roofline,
                                  recorded) == {"m64.estimate_us"}
    assert _quoted_roofline_times("the QA audit measured 13.58 us, and the QA audit measured 13.58 us", roofline,
                                  recorded) == {"m64.estimate_us"}
    # One three-digit agreement, a coarser figure and a round number are not quotations.
    assert _quoted_roofline_times("the baseline measured 6.05 us", roofline) == set()
    shared = {"cases": {"l1024": {"estimate_us": 4.7053, "bound_us": 2.1}, "l16384": {"estimate_us": 4.7053, "bound_us": 2.3}}}
    assert _quoted_roofline_times("the baseline measured 4.71 us", shared) == set()
    assert _quoted_roofline_times("from 2.10 us to 4.71 us", shared) == {
        "l1024.bound_us", "l1024.estimate_us", "l16384.estimate_us"}
    # An estimate needs only two digits: it was made with the roofline's own arithmetic.
    assert _estimated_roofline_times("the smallest case (M = 64, estimated about 14 us) is tight", roofline) == {
        "m64.estimate_us"}
    assert _estimated_roofline_times("the smallest case is estimated at 6.0 to 12 us", roofline) == {"m64.bound_us"}
    assert _estimated_roofline_times("estimated at about 1.0 ms for the largest case", roofline) == {
        "m4096.estimate_us", "m4096.bound_us"}
    # A measurement beside an estimate, the timing floor and a time that no value rounds to are not.
    assert _estimated_roofline_times("is estimated above 10 us (upstream measures 13.6 to 14 us there)", roofline) == set()
    assert _estimated_roofline_times("The baseline takes 14 us. The largest case is estimated at 2 ms.", roofline) == set()
    assert _estimated_roofline_times("upstream measured 9 us, so the case is estimated at 14 us", roofline) == {
        "m64.estimate_us"}
    # A recorded measurement in a sentence that also speaks of an estimate is not one; the same
    # figure a second time, and another estimate in that sentence, still are.
    timed = ("QA timed the baseline at 13.58 us",)
    assert _estimated_roofline_times("QA timed the baseline at 13.58 us (the estimate was higher)", roofline) == {
        "m64.estimate_us"}
    assert _estimated_roofline_times("QA timed the baseline at 13.58 us (the estimate was higher)", roofline, timed) == set()
    assert _estimated_roofline_times("QA timed the baseline at 13.58 us (the estimate was 6.0 us)", roofline, timed) == {
        "m64.bound_us"}
    assert _estimated_roofline_times(
        "QA timed the baseline at 13.58 us. QA timed the baseline at 13.58 us, as estimated.", roofline, timed) == {
            "m64.estimate_us"}
    close = {"cases": {"m256": {"estimate_us": 12.9832, "bound_us": 5.2}, "m512": {"estimate_us": 12.9999, "bound_us": 6.6}}}
    assert _quoted_roofline_times("the baseline measured 13.0 us, and 13.0 us again", close) == set()
    assert _quoted_roofline_times("about 14 us, 6.0 us and 1000 us", roofline) == set()
