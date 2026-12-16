"""The record of the evaluations an agent runs during its own session. No GPU, no model."""
import json
import math
import os
import threading
import time

import pytest

from src.testcases import TestCaseResult as CaseResult, calculate_average_speedup
from src.tools import agent_eval_journal as journal
from src.tools import agent_token_budget as tokens
from src.tools.arena_eval import evaluate


def note(action="performance", role="candidate", status="PASS", cases=None, **extra):
    """A line as the task's evaluator writes it."""
    cases = [{"id": "small", "status": status, "ms": 2.0}, {"id": "large", "status": status, "ms": 8.0}] \
        if cases is None else cases
    return json.dumps({"t": time.time(), "role": role, "action": action, "status": status, "cases": cases,
                       **extra}) + "\n"


def follow(tmp_path, **settings):
    return journal.EvaluationJournal(tmp_path / journal.JOURNAL_NAME, tmp_path / journal.RECORD_NAME, **settings)


# -- the evaluator's side ----------------------------------------------------------------------------

def report(status="PASS"):
    return {"protocol": "arena-eval-v1", "role": "candidate", "action": "performance", "status": status,
            "cases": [{"test_case_id": "small", "status": status, "execution_time_ms": 1.25, "samples": [1.2, 1.3]}],
            "reason": "a long explanation that the journal does not need"}


def test_the_evaluator_notes_an_action_only_where_the_framework_asked(tmp_path, monkeypatch):
    path = tmp_path / "journal.jsonl"
    monkeypatch.delenv(evaluate.JOURNAL_ENV, raising=False)
    evaluate._journal(report())
    assert not path.exists()  # the framework's own evaluations set no journal
    monkeypatch.setenv(evaluate.JOURNAL_ENV, str(path))
    before = time.time()
    evaluate._journal(report())
    evaluate._journal({**report("FAIL"), "failure_kind": "correctness"})
    first, second = [json.loads(line) for line in path.read_text().splitlines()]
    assert first["role"] == "candidate" and first["action"] == "performance" and first["status"] == "PASS"
    assert first["cases"] == [{"id": "small", "status": "PASS", "ms": 1.25}]  # no samples, no reason
    assert before <= first["t"] <= time.time() and first["failure_kind"] is None
    assert second["status"] == "FAIL" and second["failure_kind"] == "correctness"


@pytest.mark.parametrize("broken", ["directory", "nan"])
def test_a_journal_that_cannot_be_written_never_changes_the_action(tmp_path, monkeypatch, broken):
    path = tmp_path / "missing" / "journal.jsonl" if broken == "directory" else tmp_path / "journal.jsonl"
    monkeypatch.setenv(evaluate.JOURNAL_ENV, str(path))
    damaged = report()
    if broken == "nan":
        damaged["cases"][0]["execution_time_ms"] = math.nan
    evaluate._journal(damaged)  # does not raise
    assert not path.exists() or path.read_text() == ""


def test_the_action_result_is_printed_after_its_note(tmp_path, monkeypatch, capsys):
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv(evaluate.JOURNAL_ENV, str(path))
    monkeypatch.setattr(evaluate, "run", lambda argv: (report(), 0))
    assert evaluate.main() == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1 and printed[0].startswith(evaluate.PREFIX)
    assert json.loads(printed[0][len(evaluate.PREFIX):]) == report()  # the note adds nothing to the result
    assert len(path.read_text().splitlines()) == 1


# -- the framework's copy -----------------------------------------------------------------------------

def test_each_action_is_kept_with_the_frameworks_clock_the_budget_used_and_the_sources(tmp_path):
    used = {"agent_seconds": 120.0, "output_tokens": 3000, "context_tokens": 90000}
    record = follow(tmp_path, snapshot=lambda: dict(used), digest=lambda: {"kernel.py": "sha256:aa"})
    source = record.source
    source.write_text(note("compile", cases=[]) + note("correctness") + note("performance", t=1.0))
    record.collect()
    used.update(agent_seconds=900.0, output_tokens=20000)
    with source.open("a") as stream:
        stream.write(note("performance", role="baseline"))
    record.collect()
    compile_, correctness, performance, baseline = record.records
    assert [row["n"] for row in record.records] == [1, 2, 3, 4]
    assert [row["action"] for row in record.records] == ["compile", "correctness", "performance", "performance"]
    # The time is the framework's, not the one the workspace file claims.
    assert abs(performance["t_epoch"] - time.time()) < 60
    assert performance["agent_seconds"] == 120.0 and performance["output_tokens"] == 3000
    assert baseline["agent_seconds"] == 900.0 and baseline["output_tokens"] == 20000
    # Times are kept for performance actions; the other actions keep how many cases there were.
    assert performance["cases"] == [{"id": "small", "status": "PASS", "ms": 2.0},
                                    {"id": "large", "status": "PASS", "ms": 8.0}]
    assert correctness["cases"] == 2 and correctness["cases_passed"] == 2 and compile_["cases"] == 0
    assert performance["candidate_sources"] == {"kernel.py": "sha256:aa"}
    assert "candidate_sources" not in baseline  # the baseline does not run the candidate's files
    kept = [json.loads(line) for line in record.target.read_text().splitlines()]
    assert kept == json.loads(json.dumps(record.records))


def test_rewriting_the_workspace_file_does_not_change_what_was_recorded(tmp_path):
    record = follow(tmp_path)
    source = record.source
    source.write_text(note("correctness") + note("performance"))
    record.collect()
    kept = record.target.read_text()
    source.write_text("")  # the agent may write its workspace as it likes
    record.collect()
    assert record.rewrites == 1 and len(record.records) == 2 and record.target.read_text() == kept
    with source.open("a") as stream:
        stream.write(note("performance", status="FAIL"))
    record.collect()
    assert [row["status"] for row in record.records] == ["PASS", "PASS", "FAIL"]
    source.unlink()
    record.collect()  # a missing file is not an error
    assert len(record.records) == 3


def test_the_workspace_file_is_read_as_the_agents_own(tmp_path, monkeypatch):
    """A link, a pipe or a file that claims a huge size is never followed, waited on or read whole."""
    import os

    from src.tools import agent_eval_journal

    record = follow(tmp_path)
    source = record.source
    elsewhere = tmp_path / "elsewhere.jsonl"
    elsewhere.write_text(note("performance"))
    source.symlink_to(elsewhere)
    record.collect()
    assert record.records == []                       # a link at the name is not followed
    source.unlink()
    os.mkfifo(source)
    record.collect()                                  # returns at once: a pipe is not opened for its data
    assert record.records == []
    source.unlink()
    source.write_text(note("correctness"))
    record.collect()
    assert len(record.records) == 1
    # More than one look may hold: nothing of it is read into memory, and later lines are still taken.
    monkeypatch.setattr(agent_eval_journal, "MAX_APPEND_BYTES", 4096)
    with source.open("ab") as stream:
        stream.truncate(source.stat().st_size + (1 << 30))  # a sparse gigabyte
    record.collect()
    assert len(record.records) == 1 and record.unreadable_lines == 1
    with source.open("a") as stream:
        stream.write("\n" + note("performance"))
    record.collect()
    assert [row["action"] for row in record.records] == ["correctness", "performance"]


def test_lines_still_being_written_wait_and_lines_that_are_not_notes_are_counted(tmp_path):
    record = follow(tmp_path)
    source = record.source
    line = note("performance")
    source.write_text(line[:25])
    record.collect()
    assert record.records == []
    with source.open("a") as stream:
        stream.write(line[25:] + "not json\n" + json.dumps(["a", "list"]) + "\n" + json.dumps({"x": 1}) + "\n\n")
    record.collect()
    assert len(record.records) == 1 and record.unreadable_lines == 3
    # A broken callback loses one field, not the record.
    (tmp_path / "other").mkdir()
    broken = follow(tmp_path / "other", snapshot=lambda: 1 / 0)
    broken.source.write_text(note("compile"))
    broken.collect()
    assert broken.records[0]["record_error"] == "ZeroDivisionError" and broken.records[0]["n"] == 1


def test_the_thread_follows_the_file_while_the_agent_works_and_refreshes_the_status(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "TICK_SECONDS", 0.05)
    ticks = []
    record = follow(tmp_path, tick=lambda: ticks.append(1), poll_seconds=0.01).start()
    try:
        record.source.write_text(note("performance"))
        deadline = time.monotonic() + 5
        while (not record.records or not ticks) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(record.records) == 1 and ticks
        with record.source.open("a") as stream:
            stream.write(note("correctness"))
    finally:
        record.stop()  # reads what is left
    assert len(record.records) == 2


def test_a_meter_snapshot_is_the_point_on_the_budget_axes():
    meter = tokens.TokenMeter({"output_tokens": 1000})
    assert meter.snapshot() == {"agent_seconds": None, "context_tokens": 0, "output_tokens": 0}
    meter.start_clock(3600, lambda: 42.26)
    meter.observe({"input_tokens": 70, "output_tokens": 9}, convention="cache_separate", source="stream")
    assert meter.snapshot() == {"agent_seconds": 42.3, "context_tokens": 70, "output_tokens": 9}


# -- what a recorded performance action is worth -----------------------------------------------------

BASELINE = {"small": 4.0, "large": 16.0}
ROOFLINE = {"arch": "gfx950", "cases": {
    "small": {"estimate_us": 1000.0, "bound_us": 500.0}, "large": {"estimate_us": 4000.0, "bound_us": 2000.0}}}


def entry(**changes):
    return {**json.loads(note("performance")), **changes}


def test_a_candidate_performance_action_is_compared_with_the_frameworks_baseline():
    measured = journal.measured_progress(entry(), BASELINE, roofline=None, weights=None, blank_start=False)
    assert measured == {"speedup": 2.0}  # 4 / 2 and 16 / 8
    scored = journal.measured_progress(entry(), BASELINE, roofline=ROOFLINE, weights=None, blank_start=False)
    # Half of the way, in log time, from the baseline (4 ms) to the estimate (1 ms), less the deadband.
    assert scored["speedup"] == 2.0 and 0.4 < scored["progress"] < 0.5 and scored["score"] == scored["progress"]
    at_estimate = entry(cases=[{"id": "small", "status": "PASS", "ms": 1.0}, {"id": "large", "status": "PASS", "ms": 4.0}])
    assert journal.measured_progress(at_estimate, BASELINE, roofline=ROOFLINE, weights=None,
                                     blank_start=False)["progress"] == pytest.approx(1.0, abs=0.02)
    weighted = journal.measured_progress(entry(), BASELINE, roofline=ROOFLINE, weights={"small": 3.0, "large": 1.0},
                                         blank_start=True)
    assert weighted["progress"] == pytest.approx(scored["progress"]) and weighted["score"] > scored["score"]


def test_the_speedup_of_a_weighted_task_is_the_final_evaluations(tmp_path):
    # The frequent case runs twice as fast and the rare one twice as slow. Unweighted, the two
    # cancel; weighted, the total time of the recorded workload falls from 10 to 6.5.
    baseline = {"often": 1.0, "rarely": 1.0}
    cases = [{"id": "often", "status": "PASS", "ms": 0.5}, {"id": "rarely", "status": "PASS", "ms": 2.0}]
    weights = {"often": 9.0, "rarely": 1.0}

    def measured(case_weights):
        return journal.measured_progress(entry(cases=cases), baseline, roofline=None, weights=case_weights,
                                         blank_start=False)

    assert measured(None) == {"speedup": 1.0}
    assert measured(weights) == {"speedup": pytest.approx(10 / 6.5, abs=1e-6)}
    # The same times through the computation the final evaluation uses.
    arms = [[CaseResult(case_id, None, ms, {"benchmark_method": "cuda_graph"}) for case_id, ms in times.items()]
            for times in (baseline, {case["id"]: case["ms"] for case in cases})]
    for case_weights in (None, weights):
        assert measured(case_weights)["speedup"] == pytest.approx(
            calculate_average_speedup(*arms, weights=case_weights), abs=1e-6)
    # Weights that do not name exactly the cases give no speedup, there and here.
    assert calculate_average_speedup(*arms, weights={"often": 9.0}) == 0.0
    assert measured({"often": 9.0}) is None and measured({"often": 9.0, "rarely": 0.0}) is None
    # The record of a weighted task's run carries that speedup.
    record = follow(tmp_path, progress=lambda row: journal.measured_progress(
        row, baseline, roofline=None, weights=weights, blank_start=False))
    record.source.write_text(note("performance", cases=cases))
    record.collect()
    assert record.records[0]["speedup"] == pytest.approx(10 / 6.5, abs=1e-6)
    assert record.summary()["best_speedup"] == record.records[0]["speedup"]


@pytest.mark.parametrize("changes", [
    {"role": "baseline"}, {"action": "correctness"}, {"status": "FAIL"},
    {"cases": [{"id": "small", "status": "PASS", "ms": 2.0}]},  # not every case
    {"cases": [{"id": "small", "status": "PASS", "ms": 0.0}, {"id": "large", "status": "PASS", "ms": 8.0}]},
    {"cases": [{"id": "small", "status": "PASS", "ms": "fast"}, {"id": "large", "status": "PASS", "ms": 8.0}]},
    {"cases": None},
])
def test_what_is_not_a_full_passing_candidate_measurement_has_no_progress(changes):
    assert journal.measured_progress(entry(**changes), BASELINE, roofline=ROOFLINE, weights=None,
                                     blank_start=False) is None


def test_the_summary_names_the_best_and_the_last_measurement_and_when_they_were_made(tmp_path):
    used = {"agent_seconds": 0.0, "output_tokens": 0}
    record = follow(tmp_path, snapshot=lambda: dict(used),
                    progress=lambda row: journal.measured_progress(row, BASELINE, roofline=ROOFLINE, weights=None,
                                                                   blank_start=False))
    times = [(600.0, 5000, 2.0, 8.0, "PASS"), (1800.0, 20000, 1.0, 4.0, "PASS"),
             (2400.0, 30000, 1.5, 6.0, "PASS"), (3000.0, 40000, 0.5, 2.0, "FAIL")]
    with record.source.open("a") as stream:
        stream.write(note("compile", cases=[]) + note("performance", role="baseline"))
    record.collect()
    for seconds, output, small, large, status in times:
        used.update(agent_seconds=seconds, output_tokens=output)
        with record.source.open("a") as stream:
            stream.write(note("correctness") + note("performance", status=status, cases=[
                {"id": "small", "status": status, "ms": small}, {"id": "large", "status": status, "ms": large}]))
        record.collect()
    summary = record.summary()
    assert summary["record"] == journal.RECORD_NAME and summary["actions"] == 10
    assert summary["by_action"] == {"compile": 1, "correctness": 4, "performance": 4}  # the candidate's own
    assert summary["performance_passes"] == 3 and summary["rewrites"] == 0 and summary["unreadable_lines"] == 0
    # The best measurement was the second; the agent went on and ended on a slower one.
    assert summary["best_speedup"] == 4.0 and summary["last_speedup"] == pytest.approx(8 / 3, abs=1e-5)
    assert summary["best_speedup_at"] == {"n": 6, "agent_seconds": 1800.0, "output_tokens": 20000}
    assert summary["best_progress"] > summary["last_progress"] > 0
    assert summary["best_score_at"]["agent_seconds"] == 1800.0
    (tmp_path / "other").mkdir()
    empty = follow(tmp_path / "other").summary()
    assert empty["actions"] == 0 and "best_score" not in empty


def test_a_resumed_task_goes_on_from_the_record_of_its_earlier_launches(tmp_path):
    used = {"agent_seconds": 600.0, "output_tokens": 5000}
    settings = dict(snapshot=lambda: dict(used), progress=lambda row: journal.measured_progress(
        row, BASELINE, roofline=ROOFLINE, weights=None, blank_start=False))
    first = follow(tmp_path, **settings)
    first.source.write_text(note("correctness") + note("performance", cases=[
        {"id": "small", "status": "PASS", "ms": 1.0}, {"id": "large", "status": "PASS", "ms": 4.0}]))
    first.collect()
    assert [row["n"] for row in first.records] == [1, 2] and first.summary()["best_speedup"] == 4.0
    # The task is resumed: the workspace file starts anew and the framework's record goes on.
    first.source.unlink()
    used.update(agent_seconds=4000.0, output_tokens=60000)
    second = follow(tmp_path, **settings)
    assert [row["n"] for row in second.earlier] == [1, 2] and second.records == []
    second.source.write_text(note("performance"))  # 2x: slower than the best of the first launch
    second.collect()
    assert [row["n"] for row in second.records] == [3]
    kept = [json.loads(line) for line in second.target.read_text().splitlines()]
    assert [row["n"] for row in kept] == [1, 2, 3]  # no number twice
    # The summary is the task's: the best measurement was made before the resumption.
    summary = second.summary()
    assert summary["actions"] == 3 and summary["performance_passes"] == 2
    assert summary["by_action"] == {"compile": 0, "correctness": 1, "performance": 2}
    assert summary["best_speedup"] == 4.0 and summary["last_speedup"] == 2.0
    assert summary["best_speedup_at"] == {"n": 2, "agent_seconds": 600.0, "output_tokens": 5000}
    assert summary["best_score"] > summary["last_score"] > 0
    # A launch that was interrupted inside a line: the next entry starts on a line of its own.
    with second.target.open("a") as stream:
        stream.write('{"n": 4, "action": "perfor')
    third = follow(tmp_path)
    assert len(third.earlier) == 3
    third.source.write_text(note("compile", cases=[]))
    third.collect()
    lines = third.target.read_text().splitlines()
    assert len(lines) == 5 and json.loads(lines[-1])["n"] == 4 and third.summary()["actions"] == 4
    # Numbers go on past the largest one kept, also where earlier lines are missing or unreadable.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / journal.RECORD_NAME).write_text(
        "not json\n" + json.dumps({"n": 7, "role": "candidate", "action": "compile"}) + "\n")
    other = follow(tmp_path / "other")
    other.source.write_text(note("correctness"))
    other.collect()
    assert other.records[0]["n"] == 8 and other.summary()["actions"] == 2


# -- lines and looks that must not end or split the record ---------------------------------------------

def _until(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_a_line_nested_deeper_than_the_parser_goes_is_counted_and_the_record_goes_on(tmp_path):
    deep = '{"action": "performance", "cases": ' + "[" * 100000 + "]" * 100000 + "}\n"
    assert len(deep) < journal.MAX_LINE_BYTES
    with pytest.raises(RecursionError):
        json.loads(deep)                                  # not a ValueError: it used to leave the look
    record = follow(tmp_path)
    record.source.write_text(note("compile", cases=[]) + deep + note("correctness"))
    record.collect()
    assert record.unreadable_lines == 1
    assert [row["action"] for row in record.records] == ["compile", "correctness"]
    # The thread that follows the file takes such a line and goes on following.
    (tmp_path / "followed").mkdir()
    followed = follow(tmp_path / "followed", poll_seconds=0.01).start()
    try:
        followed.source.write_text(deep)
        assert _until(lambda: followed.unreadable_lines == 1)
        with followed.source.open("a") as stream:
            stream.write(note("performance"))
        assert _until(lambda: len(followed.records) == 1) and followed._thread.is_alive()
    finally:
        followed.stop()
    assert followed.unreadable_lines == 1 and [row["n"] for row in followed.records] == [1]
    # The record of an earlier launch is read the same way when a task is resumed.
    (tmp_path / "resumed").mkdir()
    (tmp_path / "resumed" / journal.RECORD_NAME).write_text(deep + json.dumps({"n": 3, "action": "compile"}) + "\n")
    assert [row["n"] for row in follow(tmp_path / "resumed").earlier] == [3]


def test_a_case_keeps_a_status_word_and_a_time_and_nothing_nested(tmp_path):
    record = follow(tmp_path)
    record.source.write_text(note("performance", cases=[
        {"id": "small", "status": {"deep": [["PASS"]]}, "ms": [[2.0]]},
        {"id": "large", "status": "PASS", "ms": 8.0}, {"id": "flag", "status": "PASS", "ms": True}]))
    record.collect()
    kept, = record.records
    assert kept["cases"] == [{"id": "small", "status": None, "ms": None}, {"id": "large", "status": "PASS", "ms": 8.0},
                             {"id": "flag", "status": "PASS", "ms": None}]
    assert kept["cases_passed"] == 2 and "record_error" not in kept
    assert json.loads(record.target.read_text()) == json.loads(json.dumps(kept))


def _held_look(tmp_path, monkeypatch):
    """A journal whose following thread is inside a look, about to read two lines; and what lets it go on."""
    reading, release, pread = threading.Event(), threading.Event(), os.pread

    def held(*arguments):
        if not reading.is_set():                          # the first read is the following thread's
            reading.set()
            release.wait(10)
        return pread(*arguments)

    monkeypatch.setattr(journal.os, "pread", held)
    record = follow(tmp_path, poll_seconds=0.01).start()
    record.source.write_text(note("compile", cases=[]) + note("correctness"))
    assert reading.wait(10)
    return record, release


def test_the_last_look_waits_for_a_look_that_is_still_under_way(tmp_path, monkeypatch):
    """Stopping gives up waiting for the following thread after a while; it must not read beside it."""
    record, release = _held_look(tmp_path, monkeypatch)
    stopper = threading.Thread(target=record.stop, daemon=True)
    monkeypatch.setattr(record._thread, "join", lambda timeout=None: None)  # the wait for the thread is over
    stopper.start()
    time.sleep(0.5)
    assert stopper.is_alive()                             # the last look has not gone ahead on its own
    release.set()
    stopper.join(10)
    threading.Thread.join(record._thread, 10)
    assert not stopper.is_alive() and not record._thread.is_alive()
    # Each line was taken once, by one look, and has one number.
    assert [(row["n"], row["action"]) for row in record.records] == [(1, "compile"), (2, "correctness")]
    assert len(record.target.read_text().splitlines()) == 2


def test_stopping_does_not_wait_without_end_for_a_look_that_does_not_finish(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "STOP_JOIN_SECONDS", 0.05)
    record, release = _held_look(tmp_path, monkeypatch)
    began = time.monotonic()
    record.stop()                                         # the task goes on to its final evaluation
    assert time.monotonic() - began < 5
    assert record.records == []                           # and nothing was read beside the look under way
    summary = record.summary()
    release.set()
    record._thread.join(10)
    assert not record._thread.is_alive()
    # The look that was under way adds nothing after that: the record and the summary the task
    # result took say the same.
    assert record.records == [] and not record.target.exists()
    assert record.summary() == summary and summary["actions"] == 0
