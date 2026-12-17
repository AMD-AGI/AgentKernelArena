# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Copies of a candidate's source files at fixed points of agent time.

A ``limits`` run is scored once, on the files the agent leaves behind. To see what a run would
have scored had it been stopped earlier, the worker keeps what was at the candidate paths when
the run's agent time passed each mark of ``MARKS_SECONDS``. Nothing is evaluated at that moment
and the agent is not interrupted: a copy costs no GPU time, so it does not change the run.

The copies live in the task's state directory, outside the agent's reach::

    <run>/.task-sessions/<workspace>/snapshots/
        index.json                      every mark the run has passed, and the agent time it ended at
        t003600/<task id>/<files>       the candidate files at 3600 s of agent time

The index gives every mark the run has passed a status. Only ``copied`` is a snapshot to score:
every file at the editable paths, read while none of them changed. ``incomplete`` lacks something
(a file too large, a symlink, a directory or file that cannot be read, an editable path without a
file), ``unstable`` was still being written to after ``COPY_ATTEMPTS`` passes, ``failed`` could not
be made, and ``missed`` is a mark the run passed with no copy taken in time. ``ended_s`` is the
agent time at which the task's last launch ended; a launch that is cut off leaves none.

Each ``t<seconds>`` directory has the layout the ``eval_only`` agent reads (``agent.source_dir``,
one directory per task), so a snapshot is scored later by the same evaluator as any candidate.
``collect`` gathers one mark of every task of a run into a single source directory and writes
``collect.json`` there, which names the tasks to evaluate and says what became of the others::

    python3 -m src.tools.agent_snapshots <run directory> 3600 <destination>

A copy is what the files were at that moment. The agent may have been in the middle of an edit,
so a snapshot can fail to compile where the final files do not; that is part of the answer to
"what if the run had been stopped here".
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import threading
import time
from typing import Any, Callable

SNAPSHOT_DIR = "snapshots"
INDEX_NAME = "index.json"
MANIFEST_NAME = "collect.json"
# What the task runner keeps in a state directory: the task the session was created for
# (``TaskSession.create``), and the record written once the final evaluation has its result
# (``src/task_run.py``).
SESSION_NAME = "session.json"
COMPLETION_NAME = "completion.json"
# Agent time of the copies: half an hour, then every full hour below the standard time limit.
MARKS_SECONDS = (1800, 3600, 7200, 10800, 14400, 18000, 21600, 25200)
POLL_SECONDS = 5.0
# How often the clock is asked until it gives the agent time a launch starts at.
START_POLL_SECONDS = 0.05
# A copy stands for its mark only when it is taken this soon after the clock passed the mark.
LATE_SECONDS = 60.0
# A pass over the files during which one of them changed is made again, this many passes in all.
COPY_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 0.2
# A candidate is source text. A file or a snapshot beyond these sizes is not copied, and the index says so.
MAX_FILE_BYTES = 8 << 20
MAX_SNAPSHOT_BYTES = 64 << 20
MAX_INDEX_BYTES = 16 << 20
# Directories the evaluator ignores inside an editable tree (see ``TaskSession._candidate_sources``).
RUNTIME_DIRECTORIES = frozenset({"__pycache__", ".pytest_cache", ".git", "build"})
# What an index entry says became of its mark, and what ``collect`` says became of a task at a mark.
ENTRY_STATUSES = ("copied", "incomplete", "unstable", "missed", "failed")
COLLECT_STATUSES = ("copied", "ended_earlier", "missed", "incomplete", "unstable", "failed", "unfinished",
                    "no_index")


def label(seconds: int) -> str:
    return f"t{int(seconds):06d}"


def _is_regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:  # gone since it was listed
        return False


def _open_below(root: Path, parts: tuple[str, ...], flags: int) -> int:
    """Open ``parts`` below the directory ``root`` without following a symlink at any of them.

    Each part is opened relative to the descriptor of the one before it. The agent can replace a
    directory by a link at any moment, also between a look at a path and its use, and a path
    opened by name would then lead out of the workspace.
    """
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            deeper = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = deeper
        return os.open(parts[-1], flags | os.O_NOFOLLOW, dir_fd=descriptor)
    finally:
        os.close(descriptor)


def _list_directory(descriptor: int, name: str, root: Path, files: dict[str, Path], skipped: list[str]) -> list[str]:
    """Add the regular files in the open directory ``descriptor``, which is ``name`` in the workspace.

    Returns the directories in it that are to be listed in their turn.
    """
    with os.scandir(descriptor) as listing:
        entries = sorted(listing, key=lambda entry: entry.name)
    below: list[str] = []
    for entry in entries:
        relative = f"{name}/{entry.name}"
        try:
            if entry.is_file(follow_symlinks=False):
                files[relative] = root / relative
            # A link is asked what it leads to, because the evaluator's rules go by that; it is never opened.
            elif not entry.is_dir():
                skipped.append(f"{relative}: not a regular file")
            elif entry.name in RUNTIME_DIRECTORIES:
                continue
            elif entry.is_symlink():
                # The evaluator would read what the link leads to; a copy without it is not the candidate.
                skipped.append(f"{relative}: symlink")
            else:
                below.append(relative)
        except OSError as exc:
            skipped.append(f"{relative}: {type(exc).__name__}")
    return below


def _list_tree(root: Path, top: str, files: dict[str, Path], skipped: list[str]) -> None:
    """Add the regular files of the tree ``top`` of the workspace ``root``, and what could not be listed.

    A directory that cannot be opened or listed goes to ``skipped``. ``os.walk`` passes over such a
    directory in silence, and a copy without its files would look whole.
    """
    pending = [top]
    while pending:
        name = pending.pop()
        try:
            # Opened from the workspace down each time, so that one descriptor is held however deep the tree is.
            descriptor = _open_below(root, tuple(name.split("/")), os.O_RDONLY | os.O_DIRECTORY)
            try:
                below = _list_directory(descriptor, name, root, files, skipped)
            finally:
                os.close(descriptor)
        except OSError as exc:
            # A tree that is not there at all is no directory left out: ``take`` reports the path as absent.
            if not (name == top and isinstance(exc, FileNotFoundError)):
                skipped.append(f"{name}: {type(exc).__name__}")
            continue
        pending.extend(reversed(below))


def _candidate_files(workspace: Path, editable) -> tuple[dict[str, Path], list[str]]:
    """Regular files at the editable paths, by workspace-relative name, and what could not be listed.

    Symlinks are never followed. A directory that cannot be opened or listed is named in the second
    list, like every other thing the copy will lack: the files below it are not in the first.
    """
    files: dict[str, Path] = {}
    skipped: list[str] = []
    root = Path(workspace)
    for edit in editable:
        parts = edit.path.split("/")
        top = root.joinpath(*parts)
        # These looks name the plain cases. A link that appears after them is refused where the path is opened.
        if any(root.joinpath(*parts[:depth]).is_symlink() for depth in range(1, len(parts))):
            skipped.append(f"{edit.path}: reached through a symlink")
            continue
        if top.is_symlink():
            skipped.append(f"{edit.path}: symlink")
            continue
        if edit.scope != "tree":
            if _is_regular(top):
                files[edit.path] = top
            continue
        _list_tree(root, edit.path, files, skipped)
    return files, skipped


def _read_regular(path: Path, limit: int, below: Path | None = None,
                  ) -> tuple[bytes, tuple[int, int, int, int]] | None:
    """Up to ``limit + 1`` bytes of a regular file and what identifies its state; ``None`` for anything else.

    With ``below``, a directory ``path`` lies in, no symlink is followed on the way from there to the file.
    """
    # The path may have become a symlink since it was listed (O_NOFOLLOW), or a FIFO, whose open
    # would wait for a writer (O_NONBLOCK).
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(path, flags) if below is None else _open_below(below, path.relative_to(below).parts, flags)
    with os.fdopen(descriptor, "rb") as handle:
        status = os.fstat(handle.fileno())
        if not stat.S_ISREG(status.st_mode):
            return None
        return handle.read(limit + 1), (status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def _held_still(workspace: Path, editable, listed: tuple[list[str], list[str]],
                seen: dict[str, tuple[int, int, int, int]], digests: dict[str, str]) -> bool:
    """Whether the candidate files are, after a pass over them, still what the pass read.

    The files are read one after another while the agent may be writing them, so a pass can hold
    one file from before an edit and another from after it. It is one state of the candidate when
    the same files are listed again and none that was read has changed since: the inode, size and
    times it was opened with, and for a copied file the same bytes.
    """
    files, skipped = _candidate_files(workspace, editable)
    if (sorted(files), skipped) != listed:
        return False
    for relative, signature in seen.items():
        try:
            again = _read_regular(files[relative], MAX_FILE_BYTES, Path(workspace))
        except OSError:
            return False
        if again is None or again[1] != signature:
            return False
        if relative in digests and hashlib.sha256(again[0]).hexdigest() != digests[relative]:
            return False
    return True


def _copy_once(workspace: Path, editable, partial: Path) -> dict[str, Any]:
    """One pass over the candidate files into ``partial``, and whether they held still meanwhile."""
    files, skipped = _candidate_files(workspace, editable)
    listed = (sorted(files), list(skipped))
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    seen: dict[str, tuple[int, int, int, int]] = {}
    total = 0
    for relative, source in files.items():
        try:
            content = _read_regular(source, MAX_FILE_BYTES, Path(workspace))
        except OSError as exc:
            skipped.append(f"{relative}: {type(exc).__name__}")
            continue
        if content is None:
            skipped.append(f"{relative}: not a regular file")
            continue
        data, seen[relative] = content
        if len(data) > MAX_FILE_BYTES or total + len(data) > MAX_SNAPSHOT_BYTES:
            skipped.append(f"{relative}: too large for a snapshot")
            continue
        total += len(data)
        target = partial.joinpath(*relative.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        digests[relative] = hashlib.sha256(data).hexdigest()
    return {"files": digests, "bytes": total, "skipped": skipped,
            "stable": _held_still(workspace, editable, listed, seen, digests)}


def take(workspace: Path, editable, destination: Path) -> dict[str, Any]:
    """Copy the candidate files below ``destination``; return their digests and what the copy lacks.

    A pass during which a file changed is made again, ``COPY_ATTEMPTS`` passes in all, and the last
    pass is kept: ``stable`` says whether it is one state of the candidate. ``skipped`` names the
    files and directories left out, and ``absent`` the editable paths the copy has no file for. The ``eval_only``
    agent keeps a task's starting files at such a path, so the copy cannot be replayed as it was.
    """
    editable = tuple(editable)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, COPY_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(RETRY_PAUSE_SECONDS)
        record = _copy_once(workspace, editable, partial)
        if record["stable"]:
            break
    shutil.rmtree(destination, ignore_errors=True)
    partial.rename(destination)
    names = record["files"]
    record["absent"] = [edit.path for edit in editable if not (
        any(name.startswith(edit.path + "/") for name in names) if edit.scope == "tree" else edit.path in names)]
    record["attempts"] = attempt
    return record


def _copy_status(record: dict[str, Any]) -> str:
    """What a finished copy is: ``copied`` only when it has every file and is of one moment."""
    if record.get("skipped") or record.get("absent") or not record.get("files"):
        return "incomplete"
    return "copied" if record.get("stable", True) else "unstable"


def _status(entry: Any) -> str:
    """The status of an index entry; one that is not understood counts as a failed copy."""
    if not isinstance(entry, dict):
        return "failed"
    status = entry.get("status")
    if status == "copied":
        # The entry's own account of the copy decides: an index can hold ``copied`` entries that name files left out.
        return _copy_status(entry)
    return status if status in ENTRY_STATUSES else "failed"


def _missed(mark: int, seconds: float) -> dict[str, Any]:
    """The entry of a mark passed with no copy; ``seconds`` is the agent time at which that was seen."""
    return {"mark_s": mark, "status": "missed", "seen_s": round(seconds, 1), "seen_epoch": round(time.time(), 1)}


class CandidateSnapshots:
    """Take a copy of the candidate files whenever the run's agent time passes a mark.

    ``agent_seconds`` is the run's agent clock (earlier launches of a resumed task included) and
    ``usage`` what the run has used at that moment, both from the task's meter. ``start_seconds``
    is the agent time the task had used when this launch starts; without it the clock's first
    answer stands for it. The marks above that time are this launch's to copy. A mark at or below
    it that has no entry was passed by an earlier launch that was cut off before the copy: it is
    recorded as ``missed``, because a copy made now would not be the state at that time.
    """

    def __init__(self, workspace: Path, state_directory: Path, *, task_id: str, editable,
                 agent_seconds: Callable[[], float | None], usage: Callable[[], dict[str, Any]],
                 marks: tuple[int, ...] = MARKS_SECONDS, interval: float = POLL_SECONDS,
                 start_seconds: float | None = None):
        self._workspace, self._task_id, self._editable = Path(workspace), task_id, tuple(editable)
        self._root = Path(state_directory) / SNAPSHOT_DIR
        self._agent_seconds, self._usage, self._interval = agent_seconds, usage, interval
        self._start_seconds = None if start_seconds is None else float(start_seconds)
        self._index = self._read_index()
        self._marks = [mark for mark in sorted(marks) if label(mark) not in self._index["snapshots"]]
        self._begun = self._cut_off = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_index(self) -> dict[str, Any]:
        try:
            index = json.loads((self._root / INDEX_NAME).read_text(encoding="utf-8"))
            if isinstance(index, dict) and isinstance(index.get("snapshots"), dict):
                return index
        except (OSError, ValueError):
            pass
        return {"version": 1, "task_id": self._task_id, "snapshots": {}}

    def _save(self) -> None:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            partial = self._root / (INDEX_NAME + ".part")
            partial.write_text(json.dumps(self._index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            partial.replace(self._root / INDEX_NAME)
        except (OSError, TypeError, ValueError):  # the next entry writes the index again
            pass

    def _clock(self) -> float | None:
        try:
            used = self._agent_seconds()
        except Exception:  # noqa: BLE001 - a clock that cannot answer takes no snapshot now
            return None
        return None if used is None else float(used)

    def _begin(self, used: float | None) -> bool:
        """Settle, once, which marks are this launch's to copy; False while its starting time is unknown."""
        if self._begun:
            return True
        start = self._start_seconds if self._start_seconds is not None else used
        if start is None:
            return False
        self._begun = True
        for mark in [mark for mark in self._marks if mark <= start]:
            self._marks.remove(mark)
            self._index["snapshots"][label(mark)] = _missed(mark, start)
        return True

    def start(self) -> "CandidateSnapshots":
        # The search goes on: the end an earlier launch recorded no longer says where the task stands.
        self._index.pop("ended_s", None)
        self._index.pop("ended_epoch", None)
        self._begin(self._clock())
        # Written at once, so that ``collect`` finds every task of a run, also one that ended before any mark.
        self._save()
        self._thread = threading.Thread(target=self._run, name="aka-candidate-snapshots", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """End the watch: one last look, then the agent time at the end goes on record."""
        # An interrupt on its way through the caller cuts the search off; that is not its end.
        leaving = sys.exc_info()[1]
        self._cut_off = leaving is not None and not isinstance(leaving, Exception)
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is None:
            self._finish()
        else:
            # The watching thread takes the last look itself, so that two looks never run at once.
            thread.join(timeout=30)

    def _run(self) -> None:
        # Until the clock has given the launch's starting time it is asked often: a mark passed
        # before its first answer would count as passed before the launch.
        while not self._stop.wait(self._interval if self._begun else min(self._interval, START_POLL_SECONDS)):
            self.look()
        self._finish()

    def _finish(self) -> None:
        used = self._clock()
        # The agent's processes have ended, so the files are still what they were when the clock
        # passed a mark since the previous look: that mark gets its copy now.
        self._look(used)
        if used is None or self._cut_off:
            return
        # The reading of the last look, so that every mark at or below ``ended_s`` has an entry.
        self._index["ended_s"], self._index["ended_epoch"] = used, round(time.time(), 1)
        self._save()

    def look(self) -> None:
        """Copy the files for every mark the agent clock has passed since the last look."""
        self._look(self._clock())

    def _look(self, used: float | None) -> None:
        if not self._begun:
            if not self._begin(used):
                return
            self._save()
        if used is None:
            return
        for mark in [mark for mark in self._marks if mark <= used]:
            self._marks.remove(mark)
            if used - mark > LATE_SECONDS:
                # Nobody looked when the mark was passed (the worker was held up, or the clock
                # jumped): the files are no longer those of that time.
                entry = _missed(mark, used)
            else:
                entry = {"mark_s": mark, "agent_seconds": round(used, 1), "taken_epoch": round(time.time(), 1)}
                try:
                    entry["used"] = self._usage()
                    entry.update(take(self._workspace, self._editable, self._root / label(mark) / self._task_id))
                    entry["status"] = _copy_status(entry)
                except Exception as exc:  # noqa: BLE001 - a failed copy must never stop the agent's run
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self._index["snapshots"][label(mark)] = entry
            self._save()

    def summary(self) -> dict[str, Any]:
        """For the task result: the marks on record, by what became of each."""
        marks: dict[str, list[str]] = {status: [] for status in ENTRY_STATUSES}
        for name, entry in sorted(list(self._index["snapshots"].items())):
            marks[_status(entry)].append(name)
        return {"directory": SNAPSHOT_DIR, **marks}


class _Rejected(Exception):
    """A snapshot on disk is not what its index records."""


def _relative_parts(name: Any) -> tuple[str, ...] | None:
    """The parts of a relative path that cannot leave the directory it is joined to, else ``None``."""
    if not isinstance(name, str) or "\\" in name or "\x00" in name:
        return None
    parts = tuple(name.split("/"))
    return None if any(part in ("", ".", "..") for part in parts) else parts


def _json_object(path: Path) -> dict[str, Any] | None:
    """The JSON object in a regular file of a state directory, or ``None``."""
    try:
        content = _read_regular(path, MAX_INDEX_BYTES)
        value = None if content is None else json.loads(content[0].decode("utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _load_index(path: Path) -> dict[str, Any] | None:
    """A task's index as ``collect`` can use it, or ``None``."""
    index = _json_object(path)
    if index is None or not isinstance(index.get("snapshots"), dict):
        return None
    parts = _relative_parts(index.get("task_id"))
    # The manifest takes its own name at the top of the destination.
    return index if parts is not None and parts[0] != MANIFEST_NAME else None


def _session_task(state: Path) -> str | None:
    """The task a state directory was created for, by the session's own record, or ``None``."""
    task_id = (_json_object(state / SESSION_NAME) or {}).get("task_id")
    return task_id if _relative_parts(task_id) is not None else None


def _completed(state: Path, task_id: str) -> bool:
    """Whether the task's completion record is in its state directory: its final evaluation has a result."""
    return (_json_object(state / COMPLETION_NAME) or {}).get("task_id") == task_id


def _verified_files(snapshot: Path, task_id: str, recorded: Any) -> dict[str, bytes]:
    """The files of one task's snapshot below ``snapshot``, as the index records them, or ``_Rejected``.

    What is on disk is taken only as far as the index confirms it: the task's directory holds
    exactly the recorded names, each a regular file with the recorded digest, and no symlink
    leads to any of them.
    """
    if not isinstance(recorded, dict) or not recorded:
        raise _Rejected("the index records no files")
    for name, digest in recorded.items():
        if _relative_parts(name) is None or not isinstance(digest, str):
            raise _Rejected(f"the index records an unusable file name: {name!r}")
    directory = snapshot
    for part in ("", *task_id.split("/")):
        directory = directory / part if part else directory
        if directory.is_symlink() or not directory.is_dir():
            raise _Rejected(f"no directory {directory.relative_to(snapshot.parent).as_posix()} in the snapshots")

    def unlisted(error: OSError) -> None:
        # ``os.walk`` would pass over a directory it cannot list, and what is in it would go unchecked.
        named = isinstance(error.filename, str)
        where = Path(error.filename).relative_to(directory).as_posix() if named else "a directory"
        raise _Rejected(f"{where}: {type(error).__name__}") from error

    present: set[str] = set()
    for current, names, file_names in os.walk(directory, followlinks=False, onerror=unlisted):
        for name in (*names, *file_names):
            if Path(current, name).is_symlink():
                raise _Rejected(f"{Path(current, name).relative_to(directory).as_posix()}: symlink")
        present.update(Path(current, name).relative_to(directory).as_posix() for name in file_names)
    if present != set(recorded):
        raise _Rejected("the files are not the ones the index records: "
                        + ", ".join(sorted(present ^ set(recorded))[:5]))
    files: dict[str, bytes] = {}
    for name in sorted(recorded):
        try:
            content = _read_regular(directory.joinpath(*name.split("/")), MAX_FILE_BYTES)
        except OSError as exc:
            raise _Rejected(f"{name}: {type(exc).__name__}") from exc
        if content is None:
            raise _Rejected(f"{name}: not a regular file")
        if hashlib.sha256(content[0]).hexdigest() != recorded[name]:
            raise _Rejected(f"{name}: not the bytes the index records")
        files[name] = content[0]
    return files


def _install(files: dict[str, bytes], root: Path, task_id: str) -> None:
    """Write one task's verified files below ``root``; on a failure nothing of the task stays there."""
    target = root.joinpath(*task_id.split("/"))
    try:
        for name, data in files.items():
            path = target.joinpath(*name.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            if root not in path.parent.resolve().parents:
                raise _Rejected(f"{name} would be written outside the destination")
            with open(path, "xb") as handle:
                handle.write(data)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def collect(run_directory: Path, mark_seconds: int, destination: Path) -> dict[str, Any]:
    """Gather one mark's snapshots of a run into an ``eval_only`` source directory, with a manifest.

    The manifest is returned and written to ``<destination>/collect.json``; the ``eval_only`` agent
    reads the task directories only. The tasks the run has launched are those with a state directory
    under ``.task-sessions``, with or without an index. The manifest puts each in exactly one list:

    ``copied``         the snapshot is what the index records and is in ``destination``. These, and
                       only these, are the tasks to evaluate; ``evaluate`` repeats the list.
    ``ended_earlier``  the task's search ended before the mark and the task has its completion
                       record: its final result in the run is its score at that budget.
    ``missed``         the run passed the mark and no copy was taken in time.
    ``incomplete``     the copy lacks files.
    ``unstable``       the copy may hold files of two moments.
    ``failed``         the copy could not be made, or is not what the index records.
    ``unfinished``     no end of the search is on record, or no completion record after it: the
                       task is still running, or was cut off.
    ``no_index``       the task's state directory has no index: no snapshot was ever due (the agent
                       was not launched, or not in ``limits`` mode), or the index was lost.

    Only ``copied`` and ``ended_earlier`` tasks have a score at the mark. ``unreadable`` names the
    state directories no task can be read from: the index is there and cannot be used, or there is
    neither an index nor a session record. ``tasks`` says what is on record for each task;
    ``completed`` there is whether the task has its completion record.
    """
    run_directory, destination, mark = Path(run_directory), Path(destination), int(mark_seconds)
    if mark not in MARKS_SECONDS:
        raise ValueError(f"{mark} is not a snapshot mark; the marks are {', '.join(map(str, MARKS_SECONDS))}")
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"destination is not a directory: {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"destination is not empty: {destination}")
    name = label(mark)
    # The state directories, not the indexes found in them, say which tasks the run launched: a task
    # whose index is missing would otherwise be in no list at all.
    sessions: dict[str, tuple[Path, dict[str, Any] | None]] = {}
    unreadable: list[str] = []
    for state in sorted(path for path in run_directory.glob(".task-sessions/*") if path.is_dir()):
        index_path = state / SNAPSHOT_DIR / INDEX_NAME
        index = _load_index(index_path)
        if index is not None:
            task_id = index["task_id"]
        else:
            # Without an index the session's own record names the task. It does not stand in for an
            # index that is there and cannot be used.
            task_id = None if os.path.lexists(index_path) else _session_task(state)
        if task_id is None:
            unreadable.append(state.name)
            continue
        if task_id in sessions:
            raise ValueError(f"two state directories of the run record task {task_id}")
        sessions[task_id] = (state, index)
    indexed = [task_id for task_id, (_, index) in sessions.items() if index is not None]
    for task_id in indexed:
        parts = task_id.split("/")
        for depth in range(1, len(parts)):
            if "/".join(parts[:depth]) in indexed:
                # One task's files would land among the other's.
                raise ValueError(f"task {task_id} lies inside task {'/'.join(parts[:depth])}")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    lists: dict[str, list[str]] = {status: [] for status in COLLECT_STATUSES}
    tasks: dict[str, dict[str, Any]] = {}
    for task_id, (state, index) in sorted(sessions.items()):
        completed = _completed(state, task_id)
        entry, ended = (None, None) if index is None else (index["snapshots"].get(name), index.get("ended_s"))
        if isinstance(ended, bool) or not isinstance(ended, (int, float)):
            ended = None
        if index is None:
            status = "no_index"
        elif entry is not None:
            status = _status(entry)
        elif ended is None:
            status = "unfinished"
        elif ended < mark:
            # The final result stands for this mark only when the task has one. A worker that died
            # after the search, before the final evaluation had its result, leaves ``ended_s`` and none.
            status = "ended_earlier" if completed else "unfinished"
        else:
            status = "missed"
        record: dict[str, Any] = {"status": status, "ended_s": ended, "completed": completed}
        if isinstance(entry, dict):
            record.update({key: entry[key] for key in ("agent_seconds", "files", "skipped", "absent", "error")
                           if key in entry})
        if status == "copied":
            try:
                _install(_verified_files(state / SNAPSHOT_DIR / name, task_id, entry.get("files")), root, task_id)
            except _Rejected as exc:
                record.update(status="failed", error=str(exc))
        lists[record["status"]].append(task_id)
        tasks[task_id] = record
    manifest = {"version": 1, "mark_s": mark, "evaluate": list(lists["copied"]), **lists,
                "unreadable": unreadable, "tasks": tasks}
    with open(destination / MANIFEST_NAME, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 3 or not arguments[1].isdigit():
        print("usage: python3 -m src.tools.agent_snapshots RUN_DIRECTORY MARK_SECONDS DESTINATION", file=sys.stderr)
        return 2
    try:
        manifest = collect(Path(arguments[0]), int(arguments[1]), Path(arguments[2]))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
