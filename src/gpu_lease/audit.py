"""Read the host sampler's records (``host_audit.py``) for one window of a worker's task."""
from __future__ import annotations

import json
import time
from pathlib import Path

SAMPLES = "samples.jsonl"
# The sampler writes twice a second. A window whose samples leave a longer hole than this, or do not reach
# both of its ends, was not observed and counts as unavailable.
MAX_GAP_S = 5.0
SETTLE_S = 5.0
# One isolated sample may show memory that a process which has just ended still holds; an owner seen twice
# was there for a sampling interval or more. Owners are counted by name, so processes the sampler could not
# place (``unidentified/<pid>``) are counted one by one.
MIN_SAMPLES = 2
RELEASE_SLACK_S = 3.0

CLEAN, FOREIGN, VIOLATION, UNAVAILABLE = "clean", "foreign_gpu_user", "violation", "unavailable"


def mark(directory: Path) -> int:
    """Where the sample file ends now; pass it to a later report so only the window is read."""
    try:
        return (Path(directory) / SAMPLES).stat().st_size
    except OSError:
        return 0


def _samples(directory: Path, offset: int, start: float, end: float, settle_s: float) -> tuple[list[dict], bool]:
    """Samples in [start, end] and whether the sampler wrote one at or after ``end``."""
    path = Path(directory) / SAMPLES
    deadline = time.monotonic() + settle_s
    while True:
        rows, reached = [], False
        try:
            with open(path, "rb") as source:
                source.seek(offset)
                for line in source:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # the line being written
                    if not isinstance(row, dict) or not isinstance(row.get("t"), (int, float)):
                        continue
                    reached = reached or row["t"] >= end
                    if start <= row["t"] <= end:
                        rows.append(row)
        except OSError:
            pass
        if reached or time.monotonic() >= deadline:
            return rows, reached
        time.sleep(0.25)


def _coverage(rows: list[dict], start: float, end: float, reached: bool) -> tuple[float, str | None]:
    if any("error" in row for row in rows):
        return 0.0, "the sampler could not read the kernel interface"
    if not reached:
        return 0.0, "the sampler wrote nothing after the window ended"
    times = [start, *(row["t"] for row in rows), end]
    longest = max(later - earlier for earlier, later in zip(times, times[1:]))
    return longest, (f"the samples leave a hole of {longest:.1f} s" if longest > MAX_GAP_S else None)


def evaluation_report(directory: Path, *, offset: int, start: float, end: float, gpu: str, owner: str,
                      settle_s: float = SETTLE_S) -> dict:
    """Who else held memory on ``gpu`` while ``owner`` (``<run>/<worker>``) evaluated on it."""
    rows, reached = _samples(directory, offset, start, end, settle_s)
    longest, problem = _coverage(rows, start, end, reached)
    report = {"status": UNAVAILABLE, "gpu": str(gpu), "owner": owner, "samples": len(rows),
              "longest_gap_s": round(longest, 3), "foreign": {}}
    if problem:
        return {**report, "reason": problem}
    foreign: dict[str, dict] = {}
    for row in rows:
        for name, used in (row["gpus"].get(str(gpu)) or {}).items():
            if name == owner:
                continue
            entry = foreign.setdefault(name, {"samples": 0, "max_bytes": 0, "first_epoch": row["t"]})
            entry["samples"] += 1
            entry["max_bytes"] = max(entry["max_bytes"], used)
    report["foreign"] = foreign
    report["status"] = FOREIGN if any(entry["samples"] >= MIN_SAMPLES for entry in foreign.values()) else CLEAN
    return report


def lock_intervals(events: list[dict], end: float) -> list[tuple[float, float]]:
    """[acquire, release] spans of the GPU lock from a broker's event rows."""
    spans, opened = [], None
    for row in events:
        if row.get("event") == "acquire" and opened is None:
            opened = row["t"]
        elif row.get("event") == "release" and opened is not None:
            spans.append((opened, row["t"]))
            opened = None
    if opened is not None:
        spans.append((opened, end))
    return spans


def agent_report(directory: Path, *, offset: int, start: float, end: float, gpu: str, owner: str,
                 holds: list[tuple[float, float]], settle_s: float = SETTLE_S) -> dict:
    """Device memory this worker's container held without a lease during its agent phase.

    A process that bypasses the shim shows up here: memory on another GPU than the worker's, or memory on
    its GPU at a time when its broker did not hold the GPU lock.
    """
    rows, reached = _samples(directory, offset, start, end, settle_s)
    longest, problem = _coverage(rows, start, end, reached)
    report = {"status": UNAVAILABLE, "samples": len(rows), "longest_gap_s": round(longest, 3),
              "wrong_gpu_samples": 0, "unleased_samples": 0}
    if problem:
        return {**report, "reason": problem}
    for row in rows:
        for index, users in row["gpus"].items():
            if owner not in users:
                continue
            if index != str(gpu):
                report["wrong_gpu_samples"] += 1
            elif not any(first <= row["t"] <= last + RELEASE_SLACK_S for first, last in holds):
                report["unleased_samples"] += 1
    bypassed = max(report["wrong_gpu_samples"], report["unleased_samples"]) >= MIN_SAMPLES
    report["status"] = VIOLATION if bypassed else CLEAN
    return report
