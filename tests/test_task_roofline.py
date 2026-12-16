"""A schema-v3 task's roofline.json: validation, resolution and coverage of the repository's tasks."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import shutil

import pytest
import yaml

from src.task_contract import ROOFLINE_FILE, load_task_contract, render_workspace, validate_task_contract
from src.task_spec import ROOFLINE_SCHEMA, TaskConfigError, TaskSpec, load_task_spec, validate_roofline

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "tasks/triton/normalization/rms_norm/bf16_h8192"
PILOT_ID = "triton/normalization/rms_norm/bf16_h8192"


def _parts():
    raw = yaml.safe_load((PILOT / "task.yaml").read_text())
    workloads = json.loads((PILOT / "workloads.json").read_text())
    timed = [case["id"] for case in workloads["cases"] if "performance" in case["checks"]]
    roofline = {"schema": ROOFLINE_SCHEMA, "version": "test.1", "arch": "gfx950", "method": "test",
                "cases": {case_id: {"estimate_us": 20.0 + index, "bound_us": 10.0}
                          for index, case_id in enumerate(timed)}}
    return raw, workloads, timed, roofline


def _validate(raw, workloads, roofline):
    return validate_task_contract(raw, workloads, task_id=PILOT_ID, roofline=roofline)


def test_the_execution_spec_names_the_roofline_and_never_holds_its_times():
    raw, workloads, timed, roofline = _parts()
    roofline["cases"][timed[0]]["data_dependent"] = True
    # The file may list the cases in any order; the record follows workloads.json.
    shuffled = dict(roofline, cases=dict(reversed(list(roofline["cases"].items()))))
    contract = _validate(raw, workloads, shuffled)
    assert contract.roofline == roofline and list(contract.roofline["cases"]) == timed
    # The execution record is written into the workspace and the agent's context files.
    config = contract.execution_config("hip", ["task.yaml", "workloads.json", ROOFLINE_FILE])
    assert config["contract"]["roofline_version"] == "test.1" and "roofline" not in config["contract"]
    assert ROOFLINE_FILE not in config["baseline"]["source_files"]      # no workspace holds the file
    assert not any(word in json.dumps(config) for word in ("estimate_us", "bound_us", "data_dependent"))
    spec = TaskSpec.from_mapping(config, task_id=PILOT_ID)
    assert spec.roofline_version == "test.1"
    with pytest.raises(TaskConfigError, match="load the task from its package"):
        spec.roofline                                                   # known to exist, not held: no None
    held = spec.with_roofline(contract.roofline)
    assert held.roofline == roofline
    assert held.to_mapping() == spec.to_mapping()                       # the times never enter the record
    assert "estimate_us" not in json.dumps(held.to_mapping())
    assert "estimate_us" not in repr(held)
    held.roofline["cases"].clear()                                      # a copy
    assert held.roofline == roofline
    with pytest.raises(TaskConfigError, match="provides no roofline"):
        spec.with_roofline(None)
    with pytest.raises(TaskConfigError, match="version"):
        spec.with_roofline(dict(roofline, version="test.2"))
    with pytest.raises(TaskConfigError, match="missing fields"):
        spec.with_roofline({"schema": ROOFLINE_SCHEMA})


def test_a_task_without_a_roofline_keeps_its_execution_spec():
    raw, workloads, _, roofline = _parts()
    contract = _validate(raw, workloads, None)
    assert contract.roofline is None
    config = contract.execution_config("triton", ["task.yaml", "workloads.json"])
    assert "roofline" not in config["contract"] and "roofline_version" not in config["contract"]
    spec = TaskSpec.from_mapping(config, task_id=PILOT_ID)
    assert spec.roofline is None and spec.roofline_version is None
    assert spec.with_roofline(None) is spec
    with pytest.raises(TaskConfigError, match="version"):
        spec.with_roofline(roofline)                                    # a record the task does not name


def test_the_loader_attaches_the_package_record():
    """The evaluator's copy comes from the task package; nothing rebuilt from the record has it."""
    spec = load_task_spec(PILOT / "task.yaml", task_id=PILOT_ID, target_language="hip")
    record = load_task_contract(PILOT / "task.yaml", task_id=PILOT_ID).roofline
    assert spec.roofline == record and spec.roofline_version == record["version"]
    assert spec.contract["roofline_version"] == record["version"] and "roofline" not in spec.contract
    rebuilt = TaskSpec.from_mapping(spec.to_mapping(), task_id=PILOT_ID)
    assert rebuilt.to_mapping() == spec.to_mapping()
    with pytest.raises(TaskConfigError, match="load the task from its package"):
        rebuilt.roofline


def _edit(path, value):
    def apply(roofline):
        target = roofline
        for key in path[:-1]:
            target = target[key]
        if value is _DROP:
            del target[path[-1]]
        else:
            target[path[-1]] = value
    return apply


_DROP = object()
FIRST = "__first__"


@pytest.mark.parametrize("path, value, message", [
    (("schema",), "roofline/2", "schema"),
    (("schema",), _DROP, "missing fields"),
    (("version",), "", "version"),
    (("arch",), 950, "arch"),
    (("arch",), "gfx942", "required_arch"),
    (("method",), _DROP, "missing fields"),
    (("tier",), "T1", "unknown fields"),
    (("cases",), {}, "cases"),
    (("cases",), [], "cases"),
    (("cases", "not_a_case"), {"estimate_us": 2.0, "bound_us": 1.0}, "not performance cases"),
    (("cases", FIRST), _DROP, "missing"),
    (("cases", FIRST, "estimate_us"), _DROP, "bound_us <= estimate_us"),
    (("cases", FIRST, "estimate_us"), 0.0, "bound_us <= estimate_us"),
    (("cases", FIRST, "estimate_us"), "20", "bound_us <= estimate_us"),
    (("cases", FIRST, "estimate_us"), True, "bound_us <= estimate_us"),
    (("cases", FIRST, "estimate_us"), math.inf, "bound_us <= estimate_us"),
    (("cases", FIRST, "bound_us"), -1.0, "bound_us <= estimate_us"),
    (("cases", FIRST, "bound_us"), 1000.0, "bound_us <= estimate_us"),     # above the estimate
    (("cases", FIRST, "data_dependent"), "yes", "data_dependent"),
    (("cases", FIRST, "baseline_us"), 30.0, "unknown fields"),
])
def test_invalid_rooflines_are_rejected(path, value, message):
    raw, workloads, timed, roofline = _parts()
    path = tuple(timed[0] if key is FIRST else key for key in path)
    _edit(path, value)(roofline)
    with pytest.raises(TaskConfigError, match=message):
        _validate(raw, workloads, roofline)


def test_the_roofline_covers_exactly_the_performance_cases():
    raw, workloads, timed, roofline = _parts()
    correctness_only = next(case["id"] for case in workloads["cases"] if "performance" not in case["checks"])
    roofline["cases"][correctness_only] = {"estimate_us": 2.0, "bound_us": 1.0}
    with pytest.raises(TaskConfigError, match="not performance cases"):
        _validate(raw, workloads, roofline)


def test_a_bound_equal_to_the_estimate_is_valid():
    raw, workloads, timed, roofline = _parts()
    roofline["cases"][timed[0]] = {"estimate_us": 10, "bound_us": 10, "data_dependent": False}
    assert _validate(raw, workloads, roofline).roofline["cases"][timed[0]]["bound_us"] == 10


def test_task_spec_rejects_a_roofline_in_the_execution_record():
    spec = load_task_spec(PILOT / "task.yaml", task_id=PILOT_ID, target_language="hip")
    mapping = spec.to_mapping()
    mapping["contract"]["roofline"] = spec.roofline                     # the times are not part of the record
    with pytest.raises(TaskConfigError, match="roofline"):
        TaskSpec.from_mapping(mapping, task_id=PILOT_ID)
    mapping = spec.to_mapping()
    mapping["contract"]["roofline_version"] = ""
    with pytest.raises(TaskConfigError, match="roofline_version"):
        TaskSpec.from_mapping(mapping, task_id=PILOT_ID)
    with pytest.raises(TaskConfigError, match="mapping"):
        validate_roofline([])


def _package(tmp_path, roofline_text=None):
    package = tmp_path / "task"
    shutil.copytree(PILOT, package)
    (package / ROOFLINE_FILE).unlink()
    if roofline_text is not None:
        (package / ROOFLINE_FILE).write_text(roofline_text)
    return package


def test_the_loader_reads_the_package_file(tmp_path):
    _, _, timed, roofline = _parts()
    package = _package(tmp_path, json.dumps(roofline))
    assert load_task_contract(package / "task.yaml", task_id=PILOT_ID).roofline == roofline
    assert load_task_contract(_package(tmp_path / "without") / "task.yaml", task_id=PILOT_ID).roofline is None


@pytest.mark.parametrize("text, message", [
    ("{not json", "Cannot read roofline.json"),
    ("null", "roofline.json must be a mapping"),
    ("[]", "must be a mapping"),
    ('{"schema": "roofline/1", "schema": "roofline/1"}', "Cannot read roofline.json|[Dd]uplicate"),
    ('{"schema": "roofline/1", "version": "v", "arch": "gfx950", "method": "m", "cases": {"a": '
     '{"estimate_us": NaN, "bound_us": 1}}}', "Invalid JSON constant"),
])
def test_the_loader_rejects_an_unreadable_file(tmp_path, text, message):
    with pytest.raises(TaskConfigError, match=message):
        load_task_contract(_package(tmp_path, text) / "task.yaml", task_id=PILOT_ID)


def test_the_file_cannot_be_a_symlink_or_a_directory(tmp_path):
    package = _package(tmp_path)
    (package / ROOFLINE_FILE).mkdir()
    with pytest.raises(TaskConfigError, match="regular file"):
        load_task_contract(package / "task.yaml", task_id=PILOT_ID)
    (package / ROOFLINE_FILE).rmdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_parts()[3]))
    (package / ROOFLINE_FILE).symlink_to(outside)
    with pytest.raises(TaskConfigError, match="regular file"):
        load_task_contract(package / "task.yaml", task_id=PILOT_ID)


@pytest.mark.parametrize("language, blank", [("triton", False), ("hip", True)])
def test_the_candidate_instructions_explain_the_score(tmp_path, language, blank):
    workspace = tmp_path / "ws"
    shutil.copytree(PILOT, workspace)
    render_workspace(PILOT, workspace, task_id=PILOT_ID, target_language=language)
    document = (workspace / "_aka_eval/CANDIDATE.md").read_text()
    assert "## Score" in document and "gfx950" in document
    # The objective is stated; the times it is measured against are not, nor where they live.
    assert "the lower the time of each performance case, the higher the score" in document
    assert "These estimates are the evaluator's and are not given to you" in document
    assert not any(word in document for word in ("roofline", "estimate_us", "bound_us", "data_dependent"))
    assert ("starts from an empty template" in document) is blank
    assert ("the score is 0.10 + 0.90 * that progress, at most 1." in document) is blank
    assert ("the score is that progress, kept between 0 and 1." in document) is not blank
    assert "On another GPU architecture" not in document
    assert not (workspace / ROOFLINE_FILE).exists()                     # the copy that came with the package
    assert (PILOT / ROOFLINE_FILE).is_file()

    # A task that may also run on another architecture says which score applies there.
    wider = _package(tmp_path / "wider", json.dumps(_parts()[3]))
    raw = yaml.safe_load((wider / "task.yaml").read_text())
    raw["platform_support"] = {"required_arch": ["gfx950", "gfx942"]}
    (wider / "task.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    workspace = tmp_path / "wider_ws"
    shutil.copytree(wider, workspace)
    render_workspace(wider, workspace, task_id=PILOT_ID, target_language=language)
    assert ("On another GPU architecture they do not apply: the score is the speedup score"
            in (workspace / "_aka_eval/CANDIDATE.md").read_text())

    # Which cases are marked data_dependent is part of the roofline, so the instructions do not say.
    _, _, timed, roofline = _parts()
    roofline["cases"][timed[0]]["data_dependent"] = True
    marked = _package(tmp_path / "marked", json.dumps(roofline))
    workspace = tmp_path / "marked_ws"
    shutil.copytree(marked, workspace)
    render_workspace(marked, workspace, task_id=PILOT_ID, target_language=language)
    assert (workspace / "_aka_eval/CANDIDATE.md").read_text() == document

    bare = _package(tmp_path)
    workspace = tmp_path / "bare_ws"
    shutil.copytree(bare, workspace)
    render_workspace(bare, workspace, task_id=PILOT_ID, target_language=language)
    assert "## Score" not in (workspace / "_aka_eval/CANDIDATE.md").read_text()


def _task_files():
    return sorted((ROOT / "tasks").glob("**/task.yaml"))


def test_every_kernel_task_in_the_repository_ships_a_valid_roofline():
    """Scores of the repository's kernel tasks are comparable only if each task has its roofline."""
    task_files = _task_files()
    assert len(task_files) >= 400
    missing, versions = [], set()
    for task_file in task_files:
        task_id = task_file.parent.relative_to(ROOT / "tasks").as_posix()
        contract = load_task_contract(task_file, task_id=task_id)       # raises on an invalid file
        if contract.roofline is None:
            missing.append(task_id)
            continue
        versions.add(contract.roofline["version"])
        text = (task_file.parent / ROOFLINE_FILE).read_text()
        assert text.endswith("}\n") and json.loads(text) == contract.roofline, task_id
    assert not missing, f"tasks without {ROOFLINE_FILE}: {missing}"
    assert versions and all(version.strip() == version for version in versions)
