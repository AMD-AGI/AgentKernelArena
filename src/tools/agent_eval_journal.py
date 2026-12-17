# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Record of the evaluations an agent runs during its own session.

An agent may run the task's compile, correctness and performance actions whenever it likes. The
task's evaluator (``src/tools/arena_eval/evaluate.py``, materialized into the workspace) appends a
short line about every action to the file named by ``ARENA_EVAL_JOURNAL``, which the worker sets
for the agent's session only. That file is the agent's to write, like everything in its workspace,
so the worker keeps its own copy outside the agent's reach: a thread follows the file and stores
each new line with the framework's own clock, what the run has used of its limits at that moment
and the digests of the candidate sources. Rewriting the workspace file later changes nothing in
that copy.

The records are the agent's own measurements. They show how a run went, as points of score against
time and tokens used, and they are not scores: a run's score is the evaluator's fresh measurement of
the final files. ``measured_progress`` turns a recorded performance action into the roofline
progress it would correspond to, using the framework's baseline measurement from task validation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import threading
import time
from typing import Any, Callable, Mapping

JOURNAL_NAME = ".aka_eval_journal.jsonl"
RECORD_NAME = "agent_evaluations.jsonl"
POLL_SECONDS = 1.0
# The status file tells the agent its time: refresh it this often even when no model response arrives.
TICK_SECONDS = 15.0
# One line of the workspace file is read up to this size; a longer one is not an evaluator line.
MAX_LINE_BYTES = 1 << 20
# One look at the workspace file takes at most this much of what was appended. The evaluator adds a
# short line per action, so more than this between two looks is not its writing: it is skipped.
MAX_APPEND_BYTES = 16 << 20
# How long stopping waits for the following thread before it takes the last look itself.
STOP_JOIN_SECONDS = 10.0


def measured_progress(entry: Mapping[str, Any], baseline_ms: Mapping[str, float], *, roofline: Mapping | None,
                      weights: Mapping[str, float] | None, blank_start: bool) -> dict[str, float] | None:
    """What a passing candidate performance action corresponds to on the task's score scale.

    The agent's run measured only the candidate, so its times are compared with the baseline times
    the framework measured at task validation, not with a baseline measured beside them as in the
    final evaluation. Returns ``speedup``, and ``progress`` and ``score`` for a task with a
    roofline; ``None`` when the entry does not cover the cases. The speedup is computed as the
    final evaluation computes it (``src.testcases.calculate_average_speedup``), with the same
    functions: the geometric mean over the cases, or for a task with case weights the ratio of the
    weighted total times. The same times give the same speedup here and there.
    """
    if entry.get("role") != "candidate" or entry.get("action") != "performance" or entry.get("status") != "PASS":
        return None
    candidate = {case.get("id"): case.get("ms") for case in entry.get("cases") or [] if isinstance(case, Mapping)}
    ids = [case_id for case_id in baseline_ms if case_id in candidate]
    if not ids or len(ids) != len(baseline_ms):
        return None
    try:
        ratios = [baseline_ms[case_id] / candidate[case_id] for case_id in ids]
        if any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios):
            return None
        if weights:
            # As the evaluator does: every scored case has exactly one weight, or there is no speedup.
            if set(weights) != set(ids):
                return None
            from src.testcases import serving_weighted_speedup
            speedup = serving_weighted_speedup([(baseline_ms[case_id], candidate[case_id]) for case_id in ids],
                                               [weights[case_id] for case_id in ids])
        else:
            from src.measurement import geometric_mean
            speedup = geometric_mean(ratios)
        result = {"speedup": speedup}
        if roofline is not None:
            from src.score import roofline_progress
            rounds = {role: [[{"id": case_id, "ms": times[case_id]} for case_id in ids]]
                      for role, times in (("baseline", baseline_ms), ("candidate", candidate))}
            scored = roofline_progress(rounds, dict(roofline), dict(weights) if weights else None, blank_start)
            result.update(progress=scored["progress"], score=scored["score"])
        return {name: round(value, 6) for name, value in result.items()}
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None


class EvaluationJournal:
    """Follows the workspace journal of one agent launch and keeps the framework's record of it.

    The record at ``target`` is the task's, not the launch's: a resumed task's next launch appends
    to what the earlier ones recorded. ``earlier`` holds those entries as read when the launch
    began and ``records`` the ones of this launch; the numbers go on from the earlier ones, and
    the summary covers both.
    """

    def __init__(self, source: Path, target: Path, *, snapshot: Callable[[], Mapping[str, Any]] | None = None,
                 digest: Callable[[], Any] | None = None,
                 progress: Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
                 tick: Callable[[], None] | None = None, poll_seconds: float | None = None):
        self.source, self.target = Path(source), Path(target)
        self._snapshot, self._digest, self._progress, self._tick = snapshot, digest, progress, tick
        self._poll = POLL_SECONDS if poll_seconds is None else poll_seconds
        self._offset = 0
        self._pending = b""
        # One look at a time: the following thread and the last look of stop() share the offset,
        # the pending bytes and the numbering.
        self._look = threading.Lock()
        # Set when stop() gave up waiting for a look: that look adds nothing to the record any
        # more, so the summary taken after stop() and the record say the same.
        self._closing = threading.Lock()
        self._closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.earlier, self._unterminated = self._read_record()
        # No number is given twice, whatever an earlier launch left: go on past the largest one and
        # past the count of entries.
        self._last_n = max([len(self.earlier), *(record["n"] for record in self.earlier
                                                 if type(record.get("n")) is int)])
        self.records: list[dict[str, Any]] = []
        self.rewrites = 0
        self.unreadable_lines = 0

    def _read_record(self) -> tuple[list[dict[str, Any]], bool]:
        """The entries earlier launches of the task recorded, and whether the file ends inside a line."""
        try:
            data = self.target.read_bytes()
        except OSError:
            return [], False
        earlier = []
        for line in data.split(b"\n"):
            try:
                record = json.loads(line) if line.strip() else None
            except (ValueError, RecursionError):
                record = None  # a line cut off when an earlier launch was interrupted
            if isinstance(record, dict):
                earlier.append(record)
        return earlier, bool(data) and not data.endswith(b"\n")

    def start(self) -> "EvaluationJournal":
        self._thread = threading.Thread(target=self._follow, name="aka-eval-journal", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Read what is left and stop following.

        The following thread may still be inside a look when the wait for it ends. The last look
        then waits for that one to finish (``collect``) instead of reading beside it, for a
        bounded time; a look still under way after that is left out of the record.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=STOP_JOIN_SECONDS)
        # Not without end either: the task goes on, and a look that has not finished by then adds
        # nothing to the record after this.
        if self._look.acquire(timeout=STOP_JOIN_SECONDS):
            try:
                self._collect()
            finally:
                self._look.release()
        else:
            with self._closing:
                self._closed = True

    def _follow(self) -> None:
        ticked = time.monotonic()
        while not self._stop.wait(self._poll):
            self.collect()
            if self._tick is not None and time.monotonic() - ticked >= TICK_SECONDS:
                ticked = time.monotonic()
                try:
                    self._tick()
                except Exception:  # noqa: BLE001 - a status refresh must not end the record
                    pass

    def collect(self) -> None:
        """Take the lines the evaluator has appended since the last look.

        The file is the agent's to write, so it is read as one: a link at its name is not followed,
        only a regular file is read (never a pipe or a device, which could hold the thread), and
        one look reads a bounded number of bytes whatever size the file claims. Looks do not
        overlap: two at once would read the same lines and give them two numbers each.
        """
        with self._look:
            self._collect()

    def _collect(self) -> None:
        try:
            descriptor = os.open(self.source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            return
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                return
            size = info.st_size
            if size < self._offset:
                # The file was replaced or cut: what was recorded stays, and reading goes on at its end.
                self.rewrites += 1
                self._offset, self._pending = size, b""
                return
            if size == self._offset:
                return
            if size - self._offset > MAX_APPEND_BYTES:
                # Not the evaluator's lines: nothing of it is read, and reading goes on at its end.
                self.unreadable_lines += 1
                self._offset, self._pending = size, b""
                return
            data = os.pread(descriptor, size - self._offset, self._offset)
        except OSError:
            return
        finally:
            os.close(descriptor)
        self._offset += len(data)
        *lines, self._pending = (self._pending + data).split(b"\n")
        if len(self._pending) > MAX_LINE_BYTES:
            self._pending = b""
            self.unreadable_lines += 1
        for line in lines:
            self._take(line)

    def _take(self, line: bytes) -> None:
        if not line.strip():
            return
        try:
            entry = json.loads(line) if len(line) <= MAX_LINE_BYTES else None
        except (ValueError, RecursionError):
            # RecursionError: nested deeper than the parser goes. Not an evaluator line, and not a
            # reason to end the thread that follows the file.
            entry = None
        if not isinstance(entry, dict) or not isinstance(entry.get("action"), str):
            self.unreadable_lines += 1
            return
        self._last_n += 1
        record: dict[str, Any] = {"n": self._last_n, "t_epoch": round(time.time(), 3)}
        try:
            if self._snapshot is not None:
                record.update(self._snapshot())
            for name in ("role", "action", "status", "failure_kind"):
                if isinstance(entry.get(name), str):
                    record[name] = entry[name][:80]
            # The evaluator writes a status word and a time. Anything else there is dropped: the
            # record keeps no nested value of the agent's, which could be too deep to write out.
            cases = [{"id": str(case.get("id"))[:200],
                      "status": case.get("status") if isinstance(case.get("status"), str) else None,
                      "ms": case.get("ms") if type(case.get("ms")) in (int, float) else None}
                     for case in entry.get("cases") or [] if isinstance(case, dict)][:10000]
            record["cases_passed"] = sum(case["status"] == "PASS" for case in cases)
            record["cases"] = cases if entry.get("action") == "performance" else len(cases)
            if self._progress is not None:
                measured = self._progress({**entry, "cases": cases})
                if measured:
                    record.update(measured)
            if self._digest is not None and entry.get("role") == "candidate":
                record["candidate_sources"] = self._digest()
        except Exception as error:  # noqa: BLE001 - one malformed line must not end the record
            record["record_error"] = type(error).__name__
        with self._closing:
            if self._closed:
                return
            self.records.append(record)
        try:
            with self.target.open("a", encoding="utf-8") as log:
                # An entry starts on a line of its own, also after a line an interrupted launch cut off.
                log.write(("\n" if self._unterminated else "") + json.dumps(record, sort_keys=True, default=str) + "\n")
            self._unterminated = False
        except OSError:
            pass  # the records are in memory for the summary

    def summary(self) -> dict[str, Any]:
        """What the task result keeps; the full record stays in the task's state directory.

        The counts and the best and last measurements are those of the whole task, the launches
        before a resumption included. ``rewrites`` and ``unreadable_lines`` describe the workspace
        file, which every launch starts anew, so they count this launch only.
        """
        records = self.earlier + self.records
        candidate = [record for record in records if record.get("role") == "candidate"]
        measured = [record for record in candidate if record.get("action") == "performance"
                    and record.get("status") == "PASS"]
        summary: dict[str, Any] = {
            "record": self.target.name, "actions": len(records),
            "by_action": {action: sum(record.get("action") == action for record in candidate)
                          for action in ("compile", "correctness", "performance")},
            "performance_passes": len(measured), "rewrites": self.rewrites,
            "unreadable_lines": self.unreadable_lines,
        }
        for name in ("score", "progress", "speedup"):
            values = [(record[name], record) for record in measured if isinstance(record.get(name), (int, float))]
            if values:
                best, at = max(values, key=lambda item: item[0])
                summary[f"best_{name}"] = best
                summary[f"best_{name}_at"] = {key: at.get(key) for key in ("n", "agent_seconds", "output_tokens")}
                summary[f"last_{name}"] = values[-1][0]
        return summary
