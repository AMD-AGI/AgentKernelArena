# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Copies of the candidate files at fixed points of agent time."""
import errno
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from src.task_spec import EditScope
from src.tools import agent_snapshots as snapshots

TASK = "triton/attention/example_task"
EDITABLE = (EditScope("solution", scope="tree"), EditScope("kernel.py"))
# The marks of a summary that are not copies to score.
NONE = {"incomplete": [], "unstable": [], "missed": [], "failed": []}


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "run" / "workspace"
    (root / "solution" / "nested").mkdir(parents=True)
    (root / "solution" / "kernel.py").write_text("v1\n")
    (root / "solution" / "nested" / "helper.py").write_text("helper\n")
    (root / "solution" / "__pycache__").mkdir()
    (root / "solution" / "__pycache__" / "kernel.pyc").write_bytes(b"\x00")
    (root / "kernel.py").write_text("top\n")
    (root / "harness.py").write_text("protected\n")
    return root


class Clock:
    def __init__(self, seconds=0.0):
        self.seconds = seconds

    def __call__(self):
        return self.seconds


def watcher(workspace, clock, **options):
    state = workspace.parent / ".task-sessions" / workspace.name
    state.mkdir(parents=True, exist_ok=True)
    return snapshots.CandidateSnapshots(
        workspace, state, task_id=TASK, editable=EDITABLE, agent_seconds=clock,
        usage=lambda: {"agent_seconds": clock.seconds, "output_tokens": 7}, **options), state


def read_index(state: Path) -> dict:
    return json.loads((state / "snapshots" / "index.json").read_text())


def copy_at_1800(workspace: Path) -> Path:
    """Run a task past 1800 s; the directory of its copy at that mark."""
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800,))
    watch.look()
    clock.seconds = 1800.0
    watch.look()
    return state / "snapshots" / "t001800" / TASK


def record_task(run: Path, name: str, task_id, marks: dict | None = None, *, completed: bool = False,
                **index) -> Path:
    """Write the index of another task of the run, in a state directory of its own."""
    directory = run / ".task-sessions" / name / "snapshots"
    directory.mkdir(parents=True)
    (directory / "index.json").write_text(json.dumps(
        {"version": 1, "task_id": task_id, "snapshots": marks or {}, **index}))
    if completed:
        complete(directory.parent, task_id)
    return directory


def complete(state: Path, task_id: str) -> None:
    """Write the record the task runner leaves in a state directory once the final evaluation has its result."""
    (state / "completion.json").write_text(json.dumps(
        {"version": 1, "task_id": task_id, "agent": "claude_code", "result_sha256": "0" * 64, "candidate_sources": {}}))


def launch_without_an_index(run: Path, name: str, task_id: str) -> Path:
    """Write what a launch leaves in a state directory before the snapshot watch has written its index."""
    state = run / ".task-sessions" / name
    state.mkdir(parents=True)
    (state / "session.json").write_text(json.dumps({"version": 1, "task_id": task_id, "workspace": str(run / name)}))
    (state / f"agent-{'0' * 32}.json").write_text(json.dumps({"status": "RUNNING"}))
    return state


def unlistable(monkeypatch, directory: Path) -> None:
    """Have every listing of ``directory`` fail, as on a disk that answers with an I/O error."""
    listing, locked = os.scandir, os.stat(directory)

    def scandir(where="."):
        # ``where`` is a path or the descriptor of an open directory.
        if os.path.samestat(os.stat(where), locked):
            raise OSError(errno.EIO, os.strerror(errno.EIO), where)
        return listing(where)

    monkeypatch.setattr(os, "scandir", scandir)


def edits_during_the_copy(monkeypatch, workspace: Path, passes: int) -> None:
    """Have the agent rewrite a file while each of the first ``passes`` passes over the files is under way."""
    listing, calls = snapshots._candidate_files, []

    def listed(*arguments):
        calls.append(None)
        # A pass lists the files twice: before it reads them and after it has copied them.
        if len(calls) % 2 == 0 and len(calls) // 2 <= passes:
            (workspace / "solution" / "kernel.py").write_text(f"edit {len(calls) // 2} of the agent\n")
        return listing(*arguments)

    monkeypatch.setattr(snapshots, "_candidate_files", listed)
    monkeypatch.setattr(snapshots, "RETRY_PAUSE_SECONDS", 0)


def test_take_copies_the_editable_files_and_nothing_else(workspace, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("not the candidate's\n")
    os.symlink(secret, workspace / "solution" / "link.py")
    os.symlink(tmp_path, workspace / "solution" / "outside")
    record = snapshots.take(workspace, EDITABLE, tmp_path / "copy" / TASK)
    copied = sorted(path.relative_to(tmp_path / "copy" / TASK).as_posix()
                    for path in (tmp_path / "copy" / TASK).rglob("*") if path.is_file())
    # The protected harness, the evaluator's runtime directories and anything behind a symlink stay out.
    assert copied == ["kernel.py", "solution/kernel.py", "solution/nested/helper.py"] == sorted(record["files"])
    assert record["files"]["solution/kernel.py"] == hashlib.sha256(b"v1\n").hexdigest()
    assert record["bytes"] == len("v1\n") + len("helper\n") + len("top\n")
    # Both links are named: the evaluator would read what they lead to, so the copy is not the whole candidate.
    assert sorted(record["skipped"]) == ["solution/link.py: not a regular file", "solution/outside: symlink"]
    assert record["stable"] and record["attempts"] == 1 and record["absent"] == []
    assert not (tmp_path / "copy" / (TASK + ".part")).exists()


def test_an_editable_path_that_is_a_symlink_is_not_followed(workspace, tmp_path):
    (workspace / "kernel.py").unlink()
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    os.symlink(secret, workspace / "kernel.py")
    record = snapshots.take(workspace, EDITABLE, tmp_path / "copy")
    assert "kernel.py" not in record["files"] and "kernel.py: symlink" in record["skipped"]
    assert record["absent"] == ["kernel.py"]


@pytest.mark.parametrize("moment", ["opened", "listed"])
def test_a_directory_that_becomes_a_link_during_a_pass_is_not_followed(workspace, tmp_path, monkeypatch, moment):
    """The agent replaces a directory by a link out of the workspace just before the pass opens or lists it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "helper.py").write_text("not the candidate's\n")
    nested = workspace / "solution" / "nested"
    inside, opening, listing = os.stat(nested), os.open, os.scandir

    def replace():
        if not nested.is_symlink():
            nested.rename(tmp_path / "moved")
            os.symlink(outside, nested)

    def opened(path, flags, mode=0o777, *, dir_fd=None):
        if moment == "opened" and path == "nested" and dir_fd is not None:
            replace()
        return opening(path, flags, mode, dir_fd=dir_fd)

    def listed(where="."):
        # ``where`` is a path or the descriptor of an open directory.
        if moment == "listed" and os.path.samestat(os.stat(where), inside):
            replace()
        return listing(where)

    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opened)
        patched.setattr(os, "scandir", listed)
        record = snapshots._copy_once(workspace, EDITABLE, tmp_path / "copy")
    # One pass is enough to tell: nothing from behind the link is read, the pass names what it
    # could not reach, and it is not one state of the candidate.
    assert nested.is_symlink() and sorted(record["files"]) == ["kernel.py", "solution/kernel.py"]
    assert not (tmp_path / "copy" / "solution" / "nested").exists()
    assert [lack.split(": ")[0] for lack in record["skipped"]] == [
        "solution/nested" if moment == "opened" else "solution/nested/helper.py"]
    assert not record["stable"]


def test_a_file_too_large_for_a_snapshot_is_left_out_and_reported(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(snapshots, "MAX_FILE_BYTES", 4)
    record = snapshots.take(workspace, EDITABLE, tmp_path / "copy")
    assert sorted(record["files"]) == ["kernel.py", "solution/kernel.py"]
    assert record["skipped"] == ["solution/nested/helper.py: too large for a snapshot"]


@pytest.mark.parametrize("times_show_it", [True, False])
def test_a_copy_during_which_a_file_changed_is_made_again(workspace, tmp_path, monkeypatch, times_show_it):
    edits_during_the_copy(monkeypatch, workspace, passes=1)
    if not times_show_it:
        # A file system whose times do not move with a write: the bytes still tell.
        read = snapshots._read_regular
        monkeypatch.setattr(snapshots, "_read_regular", lambda *arguments: (read(*arguments)[0], (0, 0, 0, 0)))
    record = snapshots.take(workspace, EDITABLE, tmp_path / "copy")
    # The first pass held one file from before the edit; the second pass is one state of the candidate.
    assert record["stable"] and record["attempts"] == 2
    assert (tmp_path / "copy" / "solution" / "kernel.py").read_text() == "edit 1 of the agent\n"
    assert record["files"]["solution/kernel.py"] == hashlib.sha256(b"edit 1 of the agent\n").hexdigest()


def test_a_copy_that_never_holds_still_is_unstable_and_not_collected(workspace, tmp_path, monkeypatch):
    edits_during_the_copy(monkeypatch, workspace, passes=snapshots.COPY_ATTEMPTS)
    copy = copy_at_1800(workspace)
    state = workspace.parent / ".task-sessions" / workspace.name
    entry = read_index(state)["snapshots"]["t001800"]
    assert entry["status"] == "unstable" and entry["attempts"] == snapshots.COPY_ATTEMPTS and not entry["stable"]
    # The last pass is kept to look at; it is not a snapshot to score.
    assert (copy / "solution" / "kernel.py").read_text() == "edit 2 of the agent\n"
    watch, _ = watcher(workspace, Clock(1800.0), marks=(1800,))
    assert watch.summary() == {"directory": "snapshots", "copied": [], **NONE, "unstable": ["t001800"]}
    report = snapshots.collect(workspace.parent, 1800, tmp_path / "at-1800")
    assert report["unstable"] == [TASK] and report["evaluate"] == []
    assert [path.name for path in (tmp_path / "at-1800").iterdir()] == ["collect.json"]


@pytest.mark.parametrize("lack", [
    "too large", "symlink", "no file",
    pytest.param("unreadable directory", marks=pytest.mark.skipif(
        os.geteuid() == 0, reason="root opens a directory whatever its mode")),
    "unlistable directory"])
def test_a_copy_that_lacks_a_file_is_incomplete_and_not_collected(workspace, tmp_path, monkeypatch, request, lack):
    if lack == "too large":
        monkeypatch.setattr(snapshots, "MAX_FILE_BYTES", 4)
    elif lack == "symlink":
        os.symlink(workspace / "harness.py", workspace / "solution" / "link.py")
    elif lack == "unreadable directory":
        # Beside readable files: a walk that passes over it in silence leaves a copy that looks whole.
        (workspace / "solution" / "nested").chmod(0)
        request.addfinalizer(lambda: (workspace / "solution" / "nested").chmod(0o755))
    elif lack == "unlistable directory":
        unlistable(monkeypatch, workspace / "solution" / "nested")
    else:
        # The eval_only agent would keep the task's starting file at this path.
        (workspace / "kernel.py").unlink()
    copy_at_1800(workspace)
    state = workspace.parent / ".task-sessions" / workspace.name
    entry = read_index(state)["snapshots"]["t001800"]
    assert entry["status"] == "incomplete"
    assert entry["skipped"] == {"too large": ["solution/nested/helper.py: too large for a snapshot"],
                                "symlink": ["solution/link.py: not a regular file"], "no file": [],
                                "unreadable directory": ["solution/nested: PermissionError"],
                                "unlistable directory": ["solution/nested: OSError"]}[lack]
    if "directory" in lack:
        # The files beside the directory are copied, and the pass was of one moment: only ``skipped`` tells.
        assert sorted(entry["files"]) == ["kernel.py", "solution/kernel.py"] and entry["stable"]
    assert entry["absent"] == (["kernel.py"] if lack == "no file" else [])
    watch, _ = watcher(workspace, Clock(1800.0), marks=(1800,))
    assert watch.summary() == {"directory": "snapshots", "copied": [], **NONE, "incomplete": ["t001800"]}
    report = snapshots.collect(workspace.parent, 1800, tmp_path / "at-1800")
    assert report["incomplete"] == [TASK] and report["evaluate"] == []
    assert report["tasks"][TASK]["skipped"] == entry["skipped"] and report["tasks"][TASK]["absent"] == entry["absent"]
    assert not (tmp_path / "at-1800" / TASK).exists()


def test_a_copy_is_taken_when_the_agent_clock_passes_a_mark(workspace):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800, 3600))
    watch.look()                                   # the first look only notes where the run stands
    clock.seconds = 1799.0
    watch.look()
    assert not (state / "snapshots" / "t001800").exists()
    clock.seconds = 1801.5
    watch.look()
    copy = state / "snapshots" / "t001800" / TASK
    assert (copy / "solution" / "kernel.py").read_text() == "v1\n"
    # The agent goes on; the copy keeps what was there at the mark, and is not taken again.
    (workspace / "solution" / "kernel.py").write_text("v2\n")
    clock.seconds = 2500.0
    watch.look()
    assert (copy / "solution" / "kernel.py").read_text() == "v1\n"
    clock.seconds = 3600.0
    watch.look()
    assert (state / "snapshots" / "t003600" / TASK / "solution" / "kernel.py").read_text() == "v2\n"
    index = read_index(state)
    assert index["task_id"] == TASK and sorted(index["snapshots"]) == ["t001800", "t003600"]
    first = index["snapshots"]["t001800"]
    assert first["status"] == "copied" and first["mark_s"] == 1800 and first["agent_seconds"] == 1801.5
    assert first["used"] == {"agent_seconds": 1801.5, "output_tokens": 7}
    assert first["files"]["solution/kernel.py"] == hashlib.sha256(b"v1\n").hexdigest()
    assert first["stable"] is True and first["skipped"] == [] and first["absent"] == []
    assert watch.summary() == {"directory": "snapshots", "copied": ["t001800", "t003600"], **NONE}


def test_a_resumed_launch_copies_the_mark_just_above_its_starting_time(workspace):
    # The launch starts at 1798 s; the first look comes one poll later, when the clock is past the mark.
    clock = Clock(1803.0)
    watch, state = watcher(workspace, clock, marks=(1800, 3600), start_seconds=1798.0)
    watch.look()
    assert (state / "snapshots" / "t001800" / TASK / "kernel.py").read_text() == "top\n"
    assert watch.summary() == {"directory": "snapshots", "copied": ["t001800"], **NONE}


def test_without_a_given_starting_time_the_clock_is_read_as_the_launch_starts(workspace):
    clock = Clock(1798.0)
    watch, _ = watcher(workspace, clock, marks=(1800,), interval=3600)
    watch.start()
    clock.seconds = 1801.0
    watch.stop()
    assert watch.summary()["copied"] == ["t001800"]


def test_a_clock_that_answers_late_is_asked_often_for_the_starting_time(workspace):
    clock = Clock(None)
    watch, state = watcher(workspace, clock, marks=(900, 1800), interval=3600)
    watch.start()
    try:
        clock.seconds = 1798.0
        # 900 s lies before this launch: its entry shows that the starting time has been taken.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and "t000900" not in read_index(state)["snapshots"]:
            time.sleep(0.01)
        clock.seconds = 1801.0
    finally:
        watch.stop()
    assert watch.summary() == {"directory": "snapshots", "copied": ["t001800"], **NONE, "missed": ["t000900"]}


@pytest.mark.parametrize("given", [True, False])
def test_a_resumed_task_does_not_take_marks_it_is_already_past(workspace, given):
    clock = Clock()
    first, state = watcher(workspace, clock, marks=(1800, 3600, 7200))
    first.look()
    clock.seconds = 1805.0
    first.look()
    # The task is resumed at 4000 s of agent time: 1800 is on record, 3600 passed while nobody looked.
    clock.seconds = 4000.0
    resumed, _ = watcher(workspace, clock, marks=(1800, 3600, 7200), **({"start_seconds": 4000.0} if given else {}))
    resumed.look()
    resumed.look()
    assert not (state / "snapshots" / "t003600").exists()   # a copy now would not be the state at 3600 s
    missed = read_index(state)["snapshots"]["t003600"]
    assert missed["status"] == "missed" and missed["mark_s"] == 3600 and missed["seen_s"] == 4000.0
    clock.seconds = 7200.0
    resumed.look()
    assert resumed.summary() == {
        "directory": "snapshots", "copied": ["t001800", "t007200"], **NONE, "missed": ["t003600"]}


def test_a_mark_seen_long_after_the_clock_passed_it_is_missed(workspace):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800, 3600))
    watch.look()
    # Nobody looked for an hour: the files are those of 3601 s, not those of 1800 s.
    clock.seconds = 3601.0
    watch.look()
    assert watch.summary() == {"directory": "snapshots", "copied": ["t003600"], **NONE, "missed": ["t001800"]}
    assert not (state / "snapshots" / "t001800").exists()


def test_stopping_takes_a_last_look_and_records_the_end(workspace):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800, 3600), interval=3600)
    watch.start()
    clock.seconds = 1801.0                         # the agent stops between two looks
    watch.stop()
    index = read_index(state)
    assert index["snapshots"]["t001800"]["status"] == "copied"
    assert index["ended_s"] == 1801.0 and index["ended_epoch"] > 0
    # The task is resumed: while its search runs again, no end is on record.
    resumed, _ = watcher(workspace, clock, marks=(1800, 3600), start_seconds=1801.0)
    resumed.start()
    assert "ended_s" not in read_index(state)
    clock.seconds = 2000.0
    resumed.stop()
    assert read_index(state)["ended_s"] == 2000.0


@pytest.mark.parametrize("leaving, ends", [(KeyboardInterrupt, False), (RuntimeError, True)])
def test_only_an_interrupt_leaves_a_launch_without_an_end(workspace, leaving, ends):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800,), interval=3600)
    watch.start()
    clock.seconds = 1801.0
    with pytest.raises(leaving):
        try:
            raise leaving("how the agent's launcher is left")
        finally:
            watch.stop()
    index = read_index(state)
    # Either way the mark the launch had passed has its copy. A failed agent's search has ended and
    # its files are evaluated; an interrupt cuts the search off.
    assert index["snapshots"]["t001800"]["status"] == "copied" and ("ended_s" in index) is ends


def test_a_clock_that_has_not_started_takes_no_copy(workspace):
    watch, state = watcher(workspace, lambda: None, marks=(1800,))
    watch.look()
    watch.look()
    watch.stop()
    assert watch.summary()["copied"] == []
    # Without a clock nothing is known about the end either.
    assert not (state / "snapshots" / "index.json").exists()


def test_a_failed_copy_is_recorded_and_does_not_raise(workspace, monkeypatch):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800,))
    watch.look()
    monkeypatch.setattr(snapshots, "take", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    clock.seconds = 1800.0
    watch.look()
    assert watch.summary() == {"directory": "snapshots", "copied": [], **NONE, "failed": ["t001800"]}
    assert read_index(state)["snapshots"]["t001800"]["error"] == "OSError: disk full"


def test_the_thread_takes_the_copies_and_writes_the_index_at_once(workspace):
    clock = Clock()
    watch, state = watcher(workspace, clock, marks=(1800,), interval=0.01)
    watch.start()
    try:
        assert read_index(state)["snapshots"] == {}
        time.sleep(0.05)
        clock.seconds = 1800.0
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not (state / "snapshots" / "t001800" / TASK).is_dir():
            time.sleep(0.01)
    finally:
        watch.stop()
    assert watch.summary()["copied"] == ["t001800"]


def test_collect_gathers_one_mark_of_a_run_for_the_eval_only_agent(workspace, tmp_path, capsys):
    from agents.eval_only.launch_agent import collect as read_solution

    run = workspace.parent
    clock = Clock()
    watch, _ = watcher(workspace, clock, marks=(1800, 3600))
    watch.start()
    clock.seconds = 1800.0
    watch.stop()
    # The final evaluation of the watched task has its result.
    complete(run / ".task-sessions" / workspace.name, TASK)
    # Other tasks of the same run, each with what its index says about 1800 s.
    record_task(run, "a", "hip/ended_at_900", ended_s=900.0, completed=True)
    record_task(run, "b", "hip/still_running")
    record_task(run, "c", "hip/passed_without_a_copy", ended_s=1800.0, completed=True)
    record_task(run, "d", "hip/cut_off_at_the_mark", {"t001800": {"mark_s": 1800, "status": "missed"}})
    record_task(run, "e", "hip/copy_failed", {"t001800": {"status": "failed", "error": "OSError: disk full"}},
                ended_s=5000.0)
    record_task(run, "f", "hip/left_a_file_out", {"t001800": {
        "status": "copied", "files": {"kernel.py": "0" * 64}, "skipped": ["big.py: too large for a snapshot"]}})
    (record_task(run, "g", "hip/unreadable") / "index.json").write_text("{not json")

    destination = tmp_path / "at-1800"
    report = snapshots.collect(run, 1800, destination)
    assert {name: report[name] for name in snapshots.COLLECT_STATUSES} == {
        "copied": [TASK], "ended_earlier": ["hip/ended_at_900"],
        "missed": ["hip/cut_off_at_the_mark", "hip/passed_without_a_copy"],
        "incomplete": ["hip/left_a_file_out"], "unstable": [], "failed": ["hip/copy_failed"],
        "unfinished": ["hip/still_running"], "no_index": []}
    assert report["mark_s"] == 1800 and report["evaluate"] == [TASK] and report["unreadable"] == ["g"]
    assert report["tasks"]["hip/ended_at_900"] == {"status": "ended_earlier", "ended_s": 900.0, "completed": True}
    assert report["tasks"]["hip/copy_failed"]["error"] == "OSError: disk full"
    assert report["tasks"][TASK]["files"]["solution/kernel.py"] == hashlib.sha256(b"v1\n").hexdigest()
    assert json.loads((destination / "collect.json").read_text()) == report
    # The layout is the eval_only agent's source directory: it accepts the files as this task's solution,
    # and the manifest beside the task directories is not in its way.
    spec = SimpleNamespace(candidate=SimpleNamespace(editable=EDITABLE))
    files = read_solution(destination / TASK, spec)
    assert sorted(files) == ["kernel.py", "solution/kernel.py", "solution/nested/helper.py"]
    assert files["solution/kernel.py"] == b"v1\n"
    with pytest.raises(ValueError, match="not empty"):
        snapshots.collect(run, 1800, destination)
    # At 3600 s the watched task had ended: nothing of it is evaluated again, its final result stands.
    assert snapshots.main([str(run), "3600", str(tmp_path / "at-3600")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["evaluate"] == [] and printed["missed"] == ["hip/copy_failed"]
    assert printed["ended_earlier"] == ["hip/ended_at_900", "hip/passed_without_a_copy", TASK]
    assert printed["unfinished"] == ["hip/cut_off_at_the_mark", "hip/left_a_file_out", "hip/still_running"]
    assert printed == json.loads((tmp_path / "at-3600" / "collect.json").read_text())
    assert snapshots.main([str(run), "soon", str(tmp_path / "x")]) == 2


def test_collect_lists_a_launched_task_that_has_no_index(workspace, tmp_path):
    run = workspace.parent
    record_task(run, "indexed", "hip/still_running")
    # The worker of one task died before the watch wrote its index. Another ran to its final result
    # without a watch. A third directory holds nothing that names a task.
    launch_without_an_index(run, "died", "hip/died_at_the_launch")
    complete(launch_without_an_index(run, "plain", "hip/completed_without_a_watch"), "hip/completed_without_a_watch")
    (run / ".task-sessions" / "stray").mkdir()
    report = snapshots.collect(run, 1800, tmp_path / "at-1800")
    assert report["no_index"] == ["hip/completed_without_a_watch", "hip/died_at_the_launch"]
    assert report["tasks"]["hip/died_at_the_launch"] == {"status": "no_index", "ended_s": None, "completed": False}
    assert report["tasks"]["hip/completed_without_a_watch"]["completed"] is True
    assert report["unfinished"] == ["hip/still_running"] and report["unreadable"] == ["stray"]
    # Every state directory of the run is in one list, and none of these tasks is to be evaluated.
    assert sorted(report["tasks"]) == sorted(
        task for status in snapshots.COLLECT_STATUSES for task in report[status])
    assert len(report["tasks"]) + len(report["unreadable"]) == len(list((run / ".task-sessions").iterdir()))
    assert report["evaluate"] == [] and [path.name for path in (tmp_path / "at-1800").iterdir()] == ["collect.json"]
    # A task is in one list only: two state directories for it are an error, with or without an index.
    launch_without_an_index(run, "again", "hip/still_running")
    with pytest.raises(ValueError, match="two state directories of the run record task hip/still_running"):
        snapshots.collect(run, 1800, tmp_path / "again")


@pytest.mark.parametrize("completion", [None, "{not json", json.dumps({"version": 1, "task_id": "hip/another_task"})])
def test_a_search_that_ended_is_ended_earlier_only_with_the_completion_record(workspace, tmp_path, completion):
    run = workspace.parent
    # The worker died after the agent stopped, before the final evaluation had its result.
    state = record_task(run, "died", "hip/died_before_the_final_result", ended_s=900.0).parent
    if completion is not None:
        (state / "completion.json").write_text(completion)
    record_task(run, "done", "hip/has_its_final_result", ended_s=900.0, completed=True)
    report = snapshots.collect(run, 1800, tmp_path / "at-1800")
    # Without the record there is no final result in the run that could stand for the mark.
    assert report["ended_earlier"] == ["hip/has_its_final_result"]
    assert report["unfinished"] == ["hip/died_before_the_final_result"]
    assert report["tasks"]["hip/died_before_the_final_result"] == {
        "status": "unfinished", "ended_s": 900.0, "completed": False}


@pytest.mark.parametrize("damage, reason", [
    ("changed", "solution/kernel.py: not the bytes the index records"),
    ("added", "not the ones the index records: solution/extra.py"),
    ("removed", "not the ones the index records: kernel.py"),
    ("link", "solution/kernel.py: symlink"),
    ("linked directory", "solution/more: symlink"),
    ("directory link", "no directory"),
    ("unlistable directory", "solution/more: OSError"),
])
def test_collect_takes_only_a_snapshot_that_is_what_the_index_records(workspace, tmp_path, monkeypatch, damage,
                                                                      reason):
    copy = copy_at_1800(workspace)
    if damage == "unlistable directory":
        # What is in it cannot be checked against the index.
        (copy / "solution" / "more").mkdir()
        unlistable(monkeypatch, copy / "solution" / "more")
    elif damage == "changed":
        (copy / "solution" / "kernel.py").write_text("v2\n")
    elif damage == "added":
        (copy / "solution" / "extra.py").write_text("x\n")
    elif damage == "removed":
        (copy / "kernel.py").unlink()
    elif damage == "link":
        # The recorded bytes are behind the link, and still it is refused: a link can lead anywhere later.
        outside = tmp_path / "outside.py"
        outside.write_text("v1\n")
        (copy / "solution" / "kernel.py").unlink()
        os.symlink(outside, copy / "solution" / "kernel.py")
    elif damage == "linked directory":
        os.symlink(tmp_path, copy / "solution" / "more")
    else:
        moved = tmp_path / "moved"
        copy.rename(moved)
        os.symlink(moved, copy)
    report = snapshots.collect(workspace.parent, 1800, tmp_path / "at-1800")
    assert report["failed"] == [TASK] and report["copied"] == report["evaluate"] == []
    assert reason in report["tasks"][TASK]["error"]
    assert not (tmp_path / "at-1800" / TASK).exists()


@pytest.mark.parametrize("task_id", ["../escape", "/escape", "hip//task", "hip/./task", "hip/../../escape", "", 7,
                                     "collect.json"])
def test_collect_does_not_follow_a_task_id_out_of_the_destination(workspace, tmp_path, task_id):
    run = workspace.parent
    record_task(run, "odd", task_id, {"t001800": {"status": "copied", "files": {"kernel.py": "0" * 64}}})
    report = snapshots.collect(run, 1800, tmp_path / "out" / "at-1800")
    assert report["unreadable"] == ["odd"] and report["evaluate"] == [] and report["tasks"] == {}
    assert sorted(path.name for path in (tmp_path / "out").rglob("*")) == ["at-1800", "collect.json"]


def test_collect_refuses_a_recorded_file_name_that_leaves_the_task_directory(workspace, tmp_path):
    run = workspace.parent
    directory = record_task(run, "odd", "hip/task", {"t001800": {
        "status": "copied", "files": {"../escape.py": hashlib.sha256(b"x").hexdigest()}}})
    (directory / "t001800" / "hip" / "task").mkdir(parents=True)
    (directory / "t001800" / "hip" / "escape.py").write_bytes(b"x")
    report = snapshots.collect(run, 1800, tmp_path / "out" / "at-1800")
    assert report["failed"] == ["hip/task"] and "unusable file name" in report["tasks"]["hip/task"]["error"]
    assert sorted(path.name for path in (tmp_path / "out").rglob("*")) == ["at-1800", "collect.json"]


def test_collect_knows_only_the_marks_of_the_protocol(workspace, tmp_path):
    with pytest.raises(ValueError, match="2700 is not a snapshot mark"):
        snapshots.collect(workspace.parent, 2700, tmp_path / "at-2700")
    assert snapshots.main([str(workspace.parent), "2700", str(tmp_path / "at-2700")]) == 2
    assert not (tmp_path / "at-2700").exists()


@pytest.mark.parametrize("second, problem", [("hip/task", "two state directories"),
                                             ("hip/task/inner", "lies inside task hip/task")])
def test_collect_stops_when_the_files_of_two_tasks_would_meet(workspace, tmp_path, second, problem):
    run = workspace.parent
    record_task(run, "first", "hip/task", ended_s=10.0)
    record_task(run, "second", second, ended_s=20.0)
    with pytest.raises(ValueError, match=problem):
        snapshots.collect(run, 1800, tmp_path / "at-1800")
    assert not (tmp_path / "at-1800").exists()


def test_an_entry_that_states_only_its_status_and_files_is_read(workspace, tmp_path):
    copy_at_1800(workspace)
    state = workspace.parent / ".task-sessions" / workspace.name
    index = read_index(state)
    entry = index["snapshots"]["t001800"]
    index["snapshots"]["t001800"] = {key: entry[key] for key in ("mark_s", "files", "skipped", "status")}
    (state / "snapshots" / "index.json").write_text(json.dumps(index))
    watch, _ = watcher(workspace, Clock(1900.0), marks=(1800, 3600))
    assert watch.summary() == {"directory": "snapshots", "copied": ["t001800"], **NONE}
    assert snapshots.collect(workspace.parent, 1800, tmp_path / "at-1800")["evaluate"] == [TASK]
    # No end of the search is on record, so nothing can be said about the mark after it.
    assert snapshots.collect(workspace.parent, 3600, tmp_path / "at-3600")["unfinished"] == [TASK]
