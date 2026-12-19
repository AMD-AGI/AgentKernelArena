"""Schema-v3 sanitizer lanes: defaults, gate/signal roles, baseline rechecks and v3 adapters."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from src.eval_tools import defaults
from src.eval_tools.adapters.aka_v3_capsules import build_capsule, code_object_target
from src.eval_tools.adapters.replay_capsule import CapsuleValidationError, ReplayCapsule
from src.eval_tools.config import PLAN_SCHEMA_VERSION, EvalToolsConfig, build_evaluation_plan
from src.eval_tools.contracts import (
    BASELINE_EXCUSABLE,
    CapabilityCheck,
    CapabilityState,
    EvaluationPolicy,
    ExecutionRecord,
    ExecutionStatus,
    Finding,
    FindingSeverity,
    FindingStatus,
    ToolCapability,
    ToolContext,
    ToolEvaluation,
    ToolInvocation,
    ToolRole,
    ToolRunResult,
)
from src.eval_tools.manager import BASELINE_ALSO_FOUND, EvalToolManager, evaluate_policy
from src.eval_tools.plugins import aka_v3, get_plugin, v3_lanes, v3_tools
from src.eval_tools.registry import ToolRegistry
from src.eval_tools.task_profile import resolve_task_profile

PREFIX = "ARENA_EVAL_RESULT="


def v3_config(target: str = "triton", baseline: str = "triton") -> dict:
    entry = "solution/kernel.hip" if target == "hip" else "solution/kernel.py"
    return {
        "schema_version": 2,
        "task_id": "activation/silu/f32",
        "candidate": {"language": target, "initial_state": "implemented",
                      "editable": [{"path": "solution", "scope": "tree"}],
                      "entrypoints": [{"file": entry, "kind": "function", "symbol": "run"}]},
        "baseline": {"kind": "provided", "language": baseline, "source_files": ["baseline/kernel.py"]},
        "evaluation": {"workloads": "workloads.json"},
        "contract": {"schema_version": 3, "task_file": "task.yaml", "target_language": target,
                     "baseline_language": baseline, "operator": {"name": "silu", "category": "activation"}},
    }


def v3_context(tmp_path: Path, target="triton", baseline="triton", options=None, gpu_arch="gfx950") -> ToolContext:
    config = v3_config(target, baseline)
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=str(tmp_path), task_config=config, profile=resolve_task_profile(config),
                       artifact_dir=str(tmp_path / "artifacts"), gpu_arch=gpu_arch, options=options or {})


def report(lane: str, status: str = "PASS", **fields) -> str:
    body = {"protocol": "arena-eval-v1", "role": "candidate", "action": "sanitize", "status": status,
            "cases": fields.pop("cases", []), "metadata": {"lane": lane, **fields.pop("metadata", {})}, **fields}
    return PREFIX + json.dumps(body)


def execution(stdout="", stderr="", returncode=0, timed_out=False) -> ExecutionRecord:
    return ExecutionRecord(command=("python",), returncode=returncode, stdout=stdout, stderr=stderr,
                           timed_out=timed_out)


# ------------------------------------------------------------------ defaults


V3_TASK = "triton/normalization/rms_norm/bf16_h8192"


def test_runner_starts_defaults_only_without_a_section_on_a_default_architecture():
    kernel = {"tasks": [V3_TASK]}
    assert defaults.runner_selection(kernel, "gfx950") == defaults.DEFAULT_ENABLED
    assert defaults.runner_selection({**kernel, "agent": {}}, "gfx942") == ()
    assert defaults.runner_selection({"evaluation_tools": False}, "gfx950") == ()
    assert defaults.runner_selection({"evaluation_tools": {"enabled": []}}, "gfx950") == ()
    assert defaults.runner_selection({"evaluation_tools": {"enabled": ["gpu_asan"]}}, "gfx950") == ("gpu_asan",)
    assert defaults.runner_selection({"evaluation_tools": {"enabled": True}}, "gfx950") == defaults.ALL_TOOLS
    assert "gpu_asan" not in defaults.DEFAULT_ENABLED
    # A QA audit never evaluates a candidate; an explicit section still applies.
    qa = {**kernel, "agent": {"template": "qa_auditor"}}
    assert defaults.runner_selection(qa, "gfx950") == ()
    assert defaults.runner_selection({**qa, "evaluation_tools": {"enabled": ["csan"]}}, "gfx950") == ("csan",)


@pytest.mark.parametrize("tasks", [
    ["all"],
    "triton/normalization",
    ["*/normalization/"],
    [{"path": V3_TASK, "target_language": "hip"}],
])
def test_defaults_start_for_every_selector_that_reaches_a_v3_kernel_task(tasks):
    assert defaults.runner_selection({"tasks": tasks}, "gfx950") == defaults.DEFAULT_ENABLED


@pytest.mark.parametrize("config", [
    {},
    {"tasks": []},
    {"tasks": ["e2e"]},
    {"tasks": ["e2e/qwen3_0_6b_sglang"]},
    {"tasks": [{"path": "e2e/magpie", "target_language": "triton"}]},
    {"tasks": ["no/such/task"]},
])
def test_defaults_stay_off_without_a_v3_kernel_task(config):
    # Serving tasks keep schema v2 and run on their own runtime image, where the
    # pinned-scoring-image check would stop the run before any task starts.
    assert defaults.runner_selection(config, "gfx950") == ()


def test_serving_example_configs_start_no_default_tools():
    import yaml

    for name in ("e2e_qwen3_codex_mi355x", "e2e_qwen3_next_80b_codex_mi355x", "e2e_qwen3_smoke_mi355x"):
        path = Path(__file__).resolve().parents[2] / "example_configs" / f"{name}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "evaluation_tools" not in config
        assert defaults.runner_selection(config, "gfx950") == (), name


def test_quality_loop_config_without_tasks_audits_every_task():
    assert defaults.runner_selection({"quality_loop": {}}, "gfx950") == defaults.DEFAULT_ENABLED
    assert defaults.runner_selection({"quality_loop": {}, "tasks": ["e2e"]}, "gfx950") == ()


def test_selection_reads_only_the_v3_task_file(tmp_path):
    (tmp_path / "triton/op/case").mkdir(parents=True)
    (tmp_path / "triton/op/case/task.yaml").write_text("schema_version: 3\n")
    (tmp_path / "e2e/model").mkdir(parents=True)
    (tmp_path / "e2e/model/config.yaml").write_text("schema_version: 2\n")
    assert defaults.runner_selection({"tasks": ["all"]}, "gfx950", tmp_path) == defaults.DEFAULT_ENABLED
    assert defaults.runner_selection({"tasks": ["triton"]}, "gfx950", tmp_path) == defaults.DEFAULT_ENABLED
    assert defaults.runner_selection({"tasks": ["e2e"]}, "gfx950", tmp_path) == ()
    assert defaults.runner_selection({"tasks": ["triton/op/cas"]}, "gfx950", tmp_path) == ()


def test_defaults_name_every_registered_tool():
    from src.eval_tools.contracts import ToolName

    assert set(defaults.ALL_TOOLS) == {tool.value for tool in ToolName}
    assert set(defaults.DEFAULT_ENABLED) <= set(defaults.ALL_TOOLS)


def test_missing_section_plans_the_runner_started_set_under_the_gated_policy(monkeypatch):
    monkeypatch.delenv("AKA_EVAL_TOOLS_SELECTED", raising=False)
    assert EvalToolsConfig.from_mapping({"agent": {"template": "x"}}).enabled == ()
    monkeypatch.setenv("AKA_EVAL_TOOLS_SELECTED", ",".join(defaults.DEFAULT_ENABLED))
    parsed = EvalToolsConfig.from_mapping({"agent": {"template": "x"}})
    assert parsed.enabled == defaults.DEFAULT_ENABLED
    assert parsed.policy == EvaluationPolicy.GATED
    roles = {tool.name: tool.role for tool in parsed.tools}
    assert roles["triton_fpsan"] == ToolRole.SIGNAL
    assert roles["page_fault_guard"] == roles["rocjitsu"] == ToolRole.GATE


def test_role_is_configurable_validated_and_part_of_the_plan():
    parsed = EvalToolsConfig.from_mapping({"evaluation_tools": {
        "policy": "gated", "enabled": ["csan", "triton_fpsan"],
        "tools": {"csan": {"role": "signal"}}}})
    assert {tool.name: tool.role for tool in parsed.tools} == {"csan": ToolRole.SIGNAL,
                                                                "triton_fpsan": ToolRole.SIGNAL}
    plan = build_evaluation_plan(config=parsed, profile=resolve_task_profile(v3_config()),
                                 plugin_versions={"csan": "1", "triton_fpsan": "2"})
    assert plan.schema_version == PLAN_SCHEMA_VERSION == 3
    assert [item.to_dict()["role"] for item in plan.tools] == ["signal", "signal"]
    with pytest.raises(ValueError, match="role must be gate or signal"):
        EvalToolsConfig.from_mapping({"evaluation_tools": {"enabled": ["csan"], "tools": {"csan": {"role": "x"}}}})


# -------------------------------------------------------------------- policy


def _evaluation(tool: str, finding: FindingStatus, *, metadata=None, ready=True) -> ToolEvaluation:
    runtime = CapabilityCheck.ready() if ready else CapabilityCheck.blocked(
        CapabilityState.UNAVAILABLE_RUNTIME, "down", "down")
    capability = ToolCapability(tool, CapabilityCheck.ready(), CapabilityCheck.ready(), runtime)
    if not ready:
        return ToolEvaluation(capability=capability)
    findings = (Finding(kind="x", severity=FindingSeverity.ERROR, message="x"),) \
        if finding == FindingStatus.FOUND else ()
    execution_status = ExecutionStatus.COMPLETED if finding != FindingStatus.INCONCLUSIVE else ExecutionStatus.TOOL_ERROR
    return ToolEvaluation(capability=capability, result=ToolRunResult(
        tool=tool, execution=execution_status, finding=finding, findings=findings, metadata=metadata or {}))


def test_gated_policy_blocks_only_on_an_unshared_gate_finding():
    roles = {"page_fault_guard": ToolRole.GATE, "triton_fpsan": ToolRole.SIGNAL, "csan": ToolRole.GATE}
    clean = evaluate_policy(EvaluationPolicy.GATED, (_evaluation("page_fault_guard", FindingStatus.CLEAN),), roles)
    assert clean.allowed and clean.policy_satisfied
    found = evaluate_policy(EvaluationPolicy.GATED, (_evaluation("page_fault_guard", FindingStatus.FOUND),), roles)
    assert not found.allowed and found.blocking == ("page_fault_guard:finding:found",)
    shared = evaluate_policy(EvaluationPolicy.GATED, (_evaluation(
        "page_fault_guard", FindingStatus.FOUND, metadata={BASELINE_ALSO_FOUND: True}),), roles)
    assert shared.allowed and not shared.policy_satisfied
    signal = evaluate_policy(EvaluationPolicy.GATED, (_evaluation("triton_fpsan", FindingStatus.FOUND),), roles)
    assert signal.allowed and not signal.policy_satisfied
    unverified = evaluate_policy(EvaluationPolicy.GATED, (
        _evaluation("csan", FindingStatus.INCONCLUSIVE), _evaluation("page_fault_guard", FindingStatus.CLEAN,
                                                                      ready=False)), roles)
    assert unverified.allowed and not unverified.policy_satisfied and unverified.blocking == ()
    assert "csan:execution:tool_error" in unverified.reasons


@dataclass
class RolePlugin:
    """Finds a bug for each role in ``found_for``."""

    found_for: tuple = ("candidate",)
    baseline_kind: str = "fault"
    name: str = "page_fault_guard"
    version: str = "1"
    baseline_check: bool = True

    def assess(self, context, runtime):
        return ToolCapability(self.name, CapabilityCheck.ready(), CapabilityCheck.ready(), runtime)

    def build_invocation(self, context):
        return ToolInvocation(tool=self.name, command=("lane", aka_v3.role(context)), cwd=context.workspace,
                              timeout_s=5)

    def parse(self, context, execution):
        role = execution.command[-1]
        if role in self.found_for:
            kind = self.baseline_kind if role == "baseline" else "fault"
            return ToolRunResult(tool=self.name, execution=ExecutionStatus.COMPLETED, finding=FindingStatus.FOUND,
                                 findings=(Finding(kind=kind, severity=FindingSeverity.ERROR, message=role),))
        return ToolRunResult(tool=self.name, execution=ExecutionStatus.COMPLETED, finding=FindingStatus.CLEAN)


class EchoRuntime:
    def __init__(self):
        self.commands = []

    def probe(self, tool, context):
        return CapabilityCheck.ready()

    def execute(self, invocation, context):
        self.commands.append(invocation.command)
        return ExecutionRecord(command=invocation.command, returncode=0)


def _race(site: str, pattern: str | None = "RAW vgpr lgkmcnt v_mfma<-ds_read", *, where: str = "wg=(0,0,0)",
          kernel: str = "k", kind: str = "vgpr-race", code_object: str = "", excusable: bool = True) -> Finding:
    """A race finding as the rocJITsu parser builds it: ``where`` is the part of the location a run decides."""
    from src.eval_tools.contracts import BASELINE_EXCUSABLE, BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE

    metadata = {"kernel": kernel, BASELINE_SITE: f"vgpr,counter=lgkmcnt,site={site}"}
    if pattern:
        metadata[BASELINE_PATTERN] = pattern
    if code_object:
        metadata[BASELINE_OBJECT] = code_object
    if not excusable:
        metadata[BASELINE_EXCUSABLE] = False
    return Finding(kind=kind, severity=FindingSeverity.ERROR, message="race", locations=(f"{where},site={site}",),
                   metadata=metadata)


def _witness(pair: str, byte: str, pattern: str = "VR1@conflict between `ds_write_b32` and `ds_read_b32`", *,
             complete: bool = True, code_object: str = "") -> Finding:
    """A Volta witness: its site is the pair of instructions, its location also names the byte."""
    from src.eval_tools.contracts import BASELINE_EXCUSABLE, BASELINE_OBJECT, BASELINE_PATTERN, BASELINE_SITE

    metadata = {"kernel": "k", BASELINE_SITE: pair, BASELINE_PATTERN: pattern,
                **({} if complete else {BASELINE_EXCUSABLE: False}),
                **({BASELINE_OBJECT: code_object} if code_object else {})}
    return Finding(kind="volta-lds_race", severity=FindingSeverity.ERROR, message="conflict",
                   locations=(f"{pair} at {byte}",), metadata=metadata)


def test_a_baseline_race_first_seen_in_another_workgroup_is_the_same_race():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    baseline = (_race("mfma@0x2db0<-read@0x2b6c", where="wg=(10,0,0)"),
                _race("mfma@0x2ef0<-read@0x2bd4", where="wg=(10,0,0)"))
    # An unchanged candidate: the same two races, reported from another workgroup.
    candidate = (_race("mfma@0x2db0<-read@0x2b6c", where="wg=(15,0,0)"),
                 _race("mfma@0x2ef0<-read@0x2bd4", where="wg=(46,0,0)"))
    assert [item.locations for item in candidate] != [item.locations for item in baseline]
    assert _baseline_reports_every(candidate, baseline) and _moved_findings(candidate, baseline) == ()
    # A site the baseline does not have, in a finding without a pattern, is a new race.
    assert not _baseline_reports_every(candidate + (_race("mfma@0x3000<-read@0x2c00", None),), baseline)


def test_a_candidate_whose_code_moved_is_matched_by_pattern_one_for_one():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    baseline = (_race("mfma@0x2db0<-read@0x2b6c"), _race("mfma@0x2ef0<-read@0x2bd4"))
    # The same two hazards in the kernel laid out differently.
    moved = (_race("mfma@0x2d00<-read@0x2abc"), _race("mfma@0x2d90<-read@0x2af4"))
    assert _moved_findings(moved, baseline) == moved
    # In a kernel of another name they are not the baseline's kernel moved: the name is what ties changed
    # code to the baseline's.
    assert not _baseline_reports_every((_race("mfma@0x2d00<-read@0x2abc", kernel="other"),), baseline)
    # One of them at its old place, the other moved.
    assert _moved_findings((baseline[0], moved[1]), baseline) == (moved[1],)
    # Fewer than the baseline: the candidate removed one.
    assert _baseline_reports_every(moved[:1], baseline)
    # More of the pattern than the baseline has: the candidate added one.
    assert not _baseline_reports_every(moved + (_race("mfma@0x2e00<-read@0x2b00"),), baseline)
    assert not _baseline_reports_every(baseline + moved[:1], baseline)
    # The same report twice (two lanes of one site) is one finding of the pattern.
    assert _baseline_reports_every(moved + (_race("mfma@0x2d00<-read@0x2abc", where="wg=(3,0,0)"),), baseline)
    # Another hazard between the same instructions, another kind of race, or
    # other instructions: the baseline's findings do not cover it.
    assert not _baseline_reports_every((_race("mfma@0x2d00<-read@0x2abc", "WAR vgpr lgkmcnt v_mfma<-ds_read"),), baseline)
    assert not _baseline_reports_every((_race("mfma@0x2d00<-read@0x2abc", kind="lds-race"),), baseline)
    assert not _baseline_reports_every((_race("read@0x2198<-load@0x1e08", "RAW vgpr lgkmcnt ds_read<-buffer_load lds"),),
                                       baseline)
    # A moved finding its tool marks as not naming its defect is never excused.
    from src.eval_tools.contracts import BASELINE_EXCUSABLE
    unnamed = replace(moved[0], metadata={**moved[0].metadata, BASELINE_EXCUSABLE: False})
    assert not _baseline_reports_every((unnamed,), baseline)
    # A baseline finding without a pattern covers only its own site.
    assert not _baseline_reports_every(moved[:1], (_race("mfma@0x2db0<-read@0x2b6c", None),))


def test_a_baseline_finding_excuses_one_candidate_finding():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    baseline = (_race("mfma@0x80<-read@0x60", code_object="b" * 64),)
    # Two results used by one instruction are two missing waits: one baseline finding does not cover both.
    assert not _baseline_reports_every((_race("mfma@0x90<-read@0x70"), _race("mfma@0x90<-read@0x78")), baseline)
    # The baseline's finding matched at its site is not there again for a moved one.
    assert not _baseline_reports_every((baseline[0], _race("mfma@0x90<-read@0x70")), baseline)
    # At the baseline's site, but between other instructions (other code lies there in a changed code
    # object): the site match needs the same pattern, and the baseline has no finding of this one.
    other = _race("mfma@0x80<-read@0x60", "RAW vgpr lgkmcnt v_mfma<-buffer_load")
    assert not _baseline_reports_every((other,), baseline)
    assert not _baseline_reports_every((other, _race("mfma@0x90<-read@0x70")), baseline)
    # A report that names no instructions (its trace rows are missing) is the baseline's finding at the same
    # site of the same code object, and no one's in another code object: other code can lie there.
    assert _moved_findings((_race("mfma@0x80<-read@0x60", None, code_object="b" * 64),), baseline) == ()
    assert not _baseline_reports_every((_race("mfma@0x80<-read@0x60", None, code_object="c" * 64),), baseline)
    assert not _baseline_reports_every((_race("mfma@0x80<-read@0x60", None),), baseline)
    # The other way round: the baseline's report lacks them.
    bare = (_race("mfma@0x80<-read@0x60", None, code_object="b" * 64),)
    assert _baseline_reports_every(baseline, bare) and not _baseline_reports_every((other,), bare)


def test_the_same_site_in_two_code_objects_is_two_findings():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    site = "mfma@0x2db0<-read@0x2b6c"
    one = (_race(site, code_object="b" * 64),)
    two = (_race(site, code_object="c" * 64), _race(site, code_object="d" * 64))
    # Two candidate code objects that export the kernel, each with the race: the baseline has it in one.
    assert not _baseline_reports_every(two, one)
    # The baseline has it in two code objects as well.
    assert _moved_findings(two, (_race(site, code_object="b" * 64), _race(site, code_object="e" * 64))) == ()
    # Launches of one code object repeat its report: one finding.
    assert _moved_findings((two[0], _race(site, code_object="c" * 64, where="wg=(9,0,0)")), one) == ()
    # Fewer code objects than the baseline.
    assert _baseline_reports_every(one, two)


def test_within_one_code_object_nothing_moved():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    baseline = (_race("mfma@0x11728<-read@0x1171c", code_object="b" * 64),)
    elsewhere = "mfma@0x11748<-read@0x1173c"
    # The candidate runs the baseline's own code object and reports the hazard between another pair of the same
    # instructions: that is not the baseline's finding at another offset, it is one the baseline's run lacks.
    assert not _baseline_reports_every((_race(elsewhere, code_object="b" * 64),), baseline)
    # In a changed code object the offsets differ because the code moved.
    assert _moved_findings((_race(elsewhere, code_object="c" * 64),), baseline) == (_race(elsewhere, code_object="c" * 64),)
    # Another workgroup at the baseline's own pair stays the baseline's.
    assert _moved_findings((_race("mfma@0x11728<-read@0x1171c", code_object="b" * 64, where="wg=(7,0,0)"),), baseline) == ()


def test_a_finding_in_code_the_baseline_ran_does_not_borrow_from_another_code_object():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    a, b, c = "a" * 64, "b" * 64, "c" * 64
    x, y, z = "mfma@0x100<-read@0x80", "mfma@0x200<-read@0x180", "mfma@0x300<-read@0x280"
    baseline = (_race(x, code_object=a), _race(y, code_object=b))
    # The candidate changed the first code object (its finding moved) and kept the second, where it now has
    # the hazard at another site: that one is not the first object's finding moved, though the counts agree.
    assert not _baseline_reports_every((_race(x, code_object=c), _race(z, code_object=b)), baseline)
    # Kept as it was, the second object's finding is at its site and the first one's moved.
    moved = _race(z, code_object=c)
    assert _moved_findings((moved, _race(y, code_object=b)), baseline) == (moved,)
    # A code object the baseline ran without a finding in it is the baseline's code too: a v3 tool lists
    # what its run captured.
    only = (_race(x, code_object=a),)
    assert not _baseline_reports_every((_race(z, code_object=b),), only, (a, b))
    assert _baseline_reports_every((_race(z, code_object=b),), only, (a,))
    assert _baseline_reports_every((_race(z, code_object=c),), only, (a, b))
    # Nor is a finding in a kept code object another code object's because the offsets happen to agree.
    assert not _baseline_reports_every((_race(x, code_object=b),), only, (a, b))
    assert not _baseline_reports_every((_race(x, code_object=b), _race(y, code_object=b)), baseline)
    assert _baseline_reports_every((_race(x, code_object=c),), only, (a, b))


def test_a_report_that_could_not_be_placed_is_not_compared():
    from src.eval_tools.manager import _baseline_reports_every

    b = "b" * 64
    placed = (_race("mfma@0x100<-read@0x80", code_object=b),)
    # The runtime did not say where the code object was loaded: the report's PCs are absolute and differ from
    # run to run. The parser marks such a report as not naming its defect. Any pair of the same instructions
    # in the code object would have its pattern, so it is not the baseline's by pattern either.
    absolute = _race("mfma@pc=0x7f0000000100<-read@pc=0x7f0000000080", code_object=b, excusable=False)
    assert not _baseline_reports_every((absolute,), placed)
    # Nor does it excuse anything in a baseline: not the placed report of its own code object, not one in
    # changed code, not a report at the same absolute address.
    assert not _baseline_reports_every(placed, (absolute,))
    assert not _baseline_reports_every((_race("mfma@0x140<-read@0xc0", code_object="c" * 64),), (absolute,))
    assert not _baseline_reports_every((absolute,), (absolute,))
    # Two reports of one race, one placed and one not, do not make two baseline findings to spend.
    two = (_race("mfma@0x140<-read@0xc0", code_object="c" * 64), _race("mfma@0x180<-read@0x100", code_object="c" * 64))
    assert not _baseline_reports_every(two, placed + (absolute,))


def test_a_bare_site_says_nothing_about_another_code_object():
    from src.eval_tools.manager import _baseline_reports_every

    site = "mfma@0x80<-read@0x60"
    # Two reports without their trace rows at the same offsets of two code objects: the offsets alone do
    # not say that the same instructions lie there.
    assert not _baseline_reports_every((_race(site, None, code_object="c" * 64),),
                                       (_race(site, None, code_object="b" * 64),))
    assert _baseline_reports_every((_race(site, None, code_object="b" * 64),),
                                   (_race(site, None, code_object="b" * 64, where="wg=(4,0,0)"),))
    # A site that describes the defect itself (where a Volta run stopped and what it did there, a TileLens
    # location) is the finding's location, and matches in a changed code object.
    def stopped(code_object: str) -> Finding:
        return Finding(kind="volta-pending_read", severity=FindingSeverity.ERROR, message="stopped",
                       locations=("VR3@instruction 7: wave 0: vector register v1 in lane 0 has a pending load",),
                       metadata={"kernel": "k", "baseline_object": code_object})

    assert _baseline_reports_every((stopped("c" * 64),), (stopped("b" * 64),))


def test_reports_of_one_site_that_name_different_instructions_match_nothing():
    from itertools import permutations

    from src.eval_tools.manager import _baseline_reports_every, _units

    site, b = "mfma@0x80<-read@0x60", "b" * 64
    one = _race(site, "RAW vgpr lgkmcnt v_mfma<-ds_read", code_object=b)
    other = _race(site, "RAW vgpr lgkmcnt v_mfma<-buffer_load", code_object=b, where="wg=(1,0,0)")
    assert [unit.conflicted for unit in _units((one, other))] == [True]
    # Whichever report comes first: the finding is not the baseline's one or the other.
    for reports in permutations((one, other)):
        assert not _baseline_reports_every(reports, (one,))
        assert not _baseline_reports_every(reports, (other,))
        assert not _baseline_reports_every((one,), reports)
        # The record shows the same report of the finding either way.
        assert _units(reports)[0].finding is one


def test_the_matching_moves_an_earlier_match_to_cover_every_finding():
    from itertools import permutations, product

    from src.eval_tools.manager import _assignment, _baseline_reports_every, _matching

    # The first finding can take either baseline finding and takes the first; the second can take only that
    # one. A search that never moves an earlier match leaves the second without one.
    assert _matching([[0, 1], [0]], {}) == {0: 1, 1: 0}
    # The same when the first match was made in the same-site pass.
    assert _matching([[0, 1], [0]], _matching([[0], []], {})) == {0: 1, 1: 0}
    # Against a search over every assignment, for every graph of three findings a side in which an edge is
    # absent, a same-site edge or another edge.
    for kinds in product((0, 1, 2), repeat=9):
        here = [[b for b in range(3) if kinds[3 * c + b] == 1] for c in range(3)]
        every = [[b for b in range(3) if kinds[3 * c + b]] for c in range(3)]
        # Any matching is part of an assignment of all three, so the largest is the best of those.
        best = max(sum(order[c] in every[c] for c in range(3)) for order in permutations(range(3)))
        owner = _matching(every, _matching(here, {}))
        assert len(owner) == best and all(b in every[c] for b, c in owner.items()), kinds
        # One baseline finding each: no candidate finding holds two.
        assert len(set(owner.values())) == len(owner), kinds

    # In the rule itself. The candidate's first finding (by order) is in changed code at the site of the
    # baseline's first, and could also be its second, moved. The candidate's second is in the baseline's own
    # first code object, where only that object's finding at the site excuses it: the first has to give way.
    a, c, e = "a" * 64, "c" * 64, "e" * 64
    baseline = (_race("mfma@0x100<-read@0x80", code_object=c), _race("mfma@0x200<-read@0x180", code_object=e))
    candidate = (_race("mfma@0x100<-read@0x80", code_object=a), _race("mfma@0x100<-read@0x80", code_object=c))
    for ours in permutations(candidate):
        for theirs in permutations(baseline):
            assigned = _assignment(ours, theirs)
            assert assigned is not None
            assert {unit.code_object: how for unit, how in assigned} == {a: "pattern", c: "site"}
    assert not _baseline_reports_every(candidate, baseline[:1])


def test_another_report_of_one_instruction_pair_is_the_same_race():
    from src.eval_tools.manager import _moved_findings

    site = "ds_read@0x1728<-ds_write@0x171c"
    baseline = (_race(site, "RAW lds ds_read<-ds_write", kind="lds-race", where="wg=(0,0,0),lds=508,against_wave=1"),)
    # rocJITsu names a race by the first access it saw: another byte, lane or opposing wave of the same two
    # instructions is not another defect in the code.
    again = _race(site, "RAW lds ds_read<-ds_write", kind="lds-race", where="wg=(0,0,0),lds=512,against_wave=3")
    assert _moved_findings((baseline[0], again), baseline) == ()


def test_the_witnesses_between_one_pair_of_instructions_are_one_finding():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    baseline = (_witness("lines 348 and 352", "0x100"), _witness("lines 348 and 352", "0x101"))
    # The kernel moved: the same conflict between the same instructions at other lines.
    moved = (_witness("lines 360 and 364", "0x100"), _witness("lines 360 and 364", "0x101"))
    assert _moved_findings(moved, baseline) == moved[:1]
    # One pair kept, and a conflict between another pair of instructions of the same names: the baseline has
    # one pair, however many bytes it lists for it.
    assert not _baseline_reports_every((baseline[0], _witness("lines 368 and 372", "0x100")), baseline)
    assert not _baseline_reports_every(moved + (_witness("lines 368 and 372", "0x100"),), baseline)
    # Another byte between the baseline's own instructions is the same missing synchronization.
    assert _moved_findings(baseline + (_witness("lines 348 and 352", "0x102"),), baseline) == ()
    # The pair in two candidate code objects, a byte each, where the baseline has it in one.
    two = (_witness("lines 348 and 352", "0x100", code_object="c" * 64),
           _witness("lines 348 and 352", "0x101", code_object="d" * 64))
    assert not _baseline_reports_every(two, tuple(replace(item, metadata={**item.metadata, "baseline_object": "b" * 64})
                                                  for item in baseline))
    # Two baseline pairs of a pattern cover two candidate pairs, whatever each lists.
    pairs = baseline + (_witness("lines 400 and 404", "0x200"),)
    assert _baseline_reports_every((baseline[0], _witness("lines 420 and 424", "0x300"),
                                    _witness("lines 420 and 424", "0x301")), pairs)


def test_an_incomplete_baseline_list_excuses_only_what_it_lists():
    from src.eval_tools.manager import _baseline_reports_every, _moved_findings

    b, c = "b" * 64, "c" * 64
    listed = _witness("lines 348 and 352", "0x100", complete=False, code_object=b)
    complete = _witness("lines 348 and 352", "0x100", code_object=b)
    # The witness the baseline lists, at its site in its code object.
    assert _moved_findings((complete,), (listed,)) == ()
    # Not where the tool names no code object: there the finding has no place of its own to stand at.
    assert not _baseline_reports_every((_witness("lines 348 and 352", "0x100"),),
                                       (_witness("lines 348 and 352", "0x100", complete=False),))
    # The same conflict at other lines: the baseline's list was cut short, so it stands only where it is.
    elsewhere = _witness("lines 360 and 364", "0x100", code_object=b)
    assert not _baseline_reports_every((elsewhere,), (listed,))
    # Whichever report of the pair comes first, a complete one next to an incomplete one adds nothing.
    assert not _baseline_reports_every((elsewhere,), (complete, listed))
    assert not _baseline_reports_every((elsewhere,), (listed, complete))
    # And the candidate's own incomplete list is never excused.
    assert not _baseline_reports_every((listed,), (complete,))
    # A listed witness matched where it is leaves a complete finding of the pattern for a moved one.
    other = _witness("lines 400 and 404", "0x200", code_object=b)
    assert _moved_findings((complete, _witness("lines 420 and 424", "0x200", code_object=c)), (listed, other)) == (
        _witness("lines 420 and 424", "0x200", code_object=c),)
    # Where it is means in its own code object: the same lines and instructions of a changed code object are
    # that object's, and what the baseline's list left out is unknown.
    kept = _witness("lines 348 and 352", "0x100", complete=False, code_object=b)
    assert _moved_findings((_witness("lines 348 and 352", "0x100", code_object=b),), (kept,)) == ()
    assert not _baseline_reports_every((_witness("lines 348 and 352", "0x100", code_object=c),), (kept,))
    assert _baseline_reports_every((_witness("lines 348 and 352", "0x100", code_object=c),),
                                   (_witness("lines 348 and 352", "0x100", code_object=b),))


def test_the_assignment_does_not_depend_on_the_order_of_the_reports():
    from itertools import permutations

    from src.eval_tools.manager import _baseline_reports_every

    site = "mfma@0x80<-read@0x60"
    # The report without instruction text can only be the baseline's finding in its own code object; the named
    # one can be either. Tried in the wrong order, the first takes what the second needs.
    baseline = (_race(site, code_object="b" * 64), _race(site, code_object="c" * 64))
    candidate = (_race(site, code_object="d" * 64), _race(site, None, code_object="b" * 64))
    assert all(_baseline_reports_every(ours, theirs)
               for ours in permutations(candidate) for theirs in permutations(baseline))
    # A finding at its own site and a moved one that could take the same baseline finding.
    baseline = (_race("mfma@0x2db0<-read@0x2b6c", code_object="b" * 64), _race("mfma@0x2ef0<-read@0x2bd4",
                                                                                 code_object="b" * 64))
    candidate = (_race("mfma@0x2d00<-read@0x2abc", code_object="c" * 64),
                 _race("mfma@0x2db0<-read@0x2b6c", code_object="c" * 64))
    assert all(_baseline_reports_every(ours, theirs)
               for ours in permutations(candidate) for theirs in permutations(baseline))
    assert not any(_baseline_reports_every(ours + (_race("mfma@0x2e00<-read@0x2b00", code_object="c" * 64),), theirs)
                   for ours in permutations(candidate) for theirs in permutations(baseline))


def test_a_finding_without_a_place_takes_a_baseline_finding_of_its_kind():
    from src.eval_tools.contracts import BASELINE_PATTERN
    from src.eval_tools.manager import _assignment, _baseline_reports_every

    def unlocated(pattern=None):
        return Finding(kind="vgpr-race", severity=FindingSeverity.ERROR, message="race",
                       metadata={BASELINE_PATTERN: pattern} if pattern else {})

    baseline = (_race("mfma@0x2db0<-read@0x2b6c"),)
    # A finding with no kernel, location or pattern (a page fault) matches a baseline finding of its kind.
    assert _baseline_reports_every((unlocated(),), baseline)
    # It is recorded as matched by kind, also when the baseline's finding has no place either.
    assert [how for _, how in _assignment((unlocated(),), baseline)] == ["kind"]
    assert [how for _, how in _assignment((unlocated(),), (unlocated(),))] == ["kind"]
    # It takes that finding: the baseline's one finding does not also cover a copy of itself.
    assert not _baseline_reports_every((baseline[0], unlocated()), baseline)
    assert _baseline_reports_every((baseline[0], unlocated()), baseline + (unlocated(),))
    # Not the other way round: a finding with a place needs one at its place.
    assert not _baseline_reports_every(baseline, (unlocated(),))
    # One that names its instructions is matched on them, in its kernel: a finding its tool could not
    # attribute to a kernel is not the baseline's in kernel k.
    named = unlocated("RAW vgpr lgkmcnt v_mfma<-ds_read")
    assert _baseline_reports_every((named,), (named,))
    assert not _baseline_reports_every((named,), baseline)
    assert not _baseline_reports_every((unlocated("RAW vgpr lgkmcnt v_mfma<-buffer_load"),), (named,))


@dataclass
class MovedRacePlugin(RolePlugin):
    """The baseline's race at one offset, the candidate's at another (its kernel was laid out differently)."""

    pattern: str | None = "RAW vgpr lgkmcnt v_mfma<-ds_read"

    candidate_object: str = ""
    baseline_objects: tuple = ()

    def parse(self, context, execution):
        baseline = execution.command[-1] == "baseline"
        site = "mfma@0x2db0<-read@0x2b6c" if baseline else "mfma@0x2d00<-read@0x2abc"
        return ToolRunResult(tool=self.name, execution=ExecutionStatus.COMPLETED, finding=FindingStatus.FOUND,
                             findings=(_race(site, self.pattern, code_object="" if baseline else self.candidate_object),),
                             metadata={"code_objects": list(self.baseline_objects)} if baseline else {})


@pytest.mark.parametrize("pattern,allowed", [("RAW vgpr lgkmcnt v_mfma<-ds_read", True), (None, False)])
def test_the_baseline_check_records_findings_excused_by_pattern(tmp_path, pattern, allowed):
    registry = ToolRegistry()
    registry.register(MovedRacePlugin(pattern=pattern))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    report = EvalToolManager(registry, EchoRuntime()).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    result = report.evaluations[0].result
    check = result.metadata["baseline_check"]
    assert report.decision.allowed is allowed and bool(result.metadata.get(BASELINE_ALSO_FOUND)) is allowed
    assert check.get("excused_by_pattern") == (1 if allowed else None)
    # The record names what the comparison matched on, once per finding.
    assert check["distinct_findings"] == 1 and check["findings"][0].get("pattern") == pattern
    assert check["findings"][0]["site"] == "vgpr,counter=lgkmcnt,site=mfma@0x2db0<-read@0x2b6c"
    if allowed:
        assert check["excused_distinct"] == 1 and check["excused"][0]["matched_by"] == "pattern"
        assert check["excused"][0]["locations"] == ["wg=(0,0,0),site=mfma@0x2d00<-read@0x2abc"]
        assert "unexcused" not in check
    else:
        # A block can be read from the record: the finding left without a baseline finding, and why.
        assert check["unexcused_distinct"] == 1 and check["unexcused"][0]["reason"] == "no_baseline_finding"
        assert check["unexcused"][0]["locations"] == ["wg=(0,0,0),site=mfma@0x2d00<-read@0x2abc"]


def test_the_baseline_inventory_keeps_a_module_that_was_loaded_and_never_launched():
    from src.eval_tools.manager import _baseline_reports_every
    from src.eval_tools.plugins import v3_tools

    a, b, c = "a" * 64, "b" * 64, "c" * 64
    # The baseline run loaded modules a and b and launched b only (a replay tool has nothing to say about a).
    manifest = {"code_objects": [{"code_object": "a.hsaco", "sha256": a}, {"code_object": "b.hsaco", "sha256": b}],
                "launches": [{"directory": "launch-00", "hsaco_sha256": b}, {"directory": "launch-01", "hsaco_sha256": b}]}
    assert v3_tools.captured_code_objects(manifest) == [a, b]
    assert v3_tools._metadata({}, [], manifest)["code_objects"] == [a, b] and "code_objects" not in v3_tools._metadata({}, [])
    # A launched code object that is in no module list is in the inventory too.
    assert v3_tools.captured_code_objects({"code_objects": [], "launches": manifest["launches"]}) == [b]
    baseline = (_race("mfma@0x180<-read@0x100", code_object=b),)
    # The candidate launches the module the baseline only loaded and has a race of the same pattern there:
    # that is code the baseline had, with no finding of the baseline's in it, not the race of b moved.
    assert not _baseline_reports_every((_race("mfma@0x380<-read@0x300", code_object=a),), baseline,
                                       tuple(v3_tools.captured_code_objects(manifest)))
    # In a code object the baseline did not have, the race moved.
    assert _baseline_reports_every((_race("mfma@0x380<-read@0x300", code_object=c),), baseline,
                                   tuple(v3_tools.captured_code_objects(manifest)))


@pytest.mark.parametrize("captured,allowed", [(("b" * 64,), False), (("a" * 64,), True), ((), True)])
def test_the_baseline_check_reads_the_code_objects_the_baseline_ran(tmp_path, captured, allowed):
    # The candidate's finding is in code object b at another site than the baseline's. When the baseline run
    # captured b too, nothing moved there.
    registry = ToolRegistry()
    registry.register(MovedRacePlugin(candidate_object="b" * 64, baseline_objects=captured))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    report = EvalToolManager(registry, EchoRuntime()).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    assert report.decision.allowed is allowed
    # The record carries what decided it: the code objects the baseline run had, and for a block the reason.
    check = report.evaluations[0].result.metadata["baseline_check"]
    assert check["code_objects"] == sorted(captured) and check["code_objects_count"] == len(captured)
    assert [item["reason"] for item in check.get("unexcused", [])] == ([] if allowed else ["in_baseline_code_object"])


def test_the_reasons_a_finding_is_left_without_a_baseline_finding():
    from src.eval_tools.manager import _compare

    baseline = (_race("mfma@0x2db0<-read@0x2b6c", code_object="b" * 64),)
    moved = _race("mfma@0x2d00<-read@0x2abc", code_object="c" * 64)

    def reasons(candidate, objects=()):
        compared = _compare(candidate, baseline, objects)
        assert compared.assigned is None
        return [(unit.site[0].rpartition("site=")[2], reason) for unit, reason in compared.unexcused]

    # Two findings of the pattern where the baseline has one: one of them is left over.
    assert reasons((moved, _race("mfma@0x2e00<-read@0x2b00", code_object="c" * 64))) == [
        ("mfma@0x2e00<-read@0x2b00", "baseline_has_fewer")]
    # A finding in a code object the baseline run had is compared at its site only.
    assert reasons((moved,), ("c" * 64,)) == [("mfma@0x2d00<-read@0x2abc", "in_baseline_code_object")]
    # Another kernel, or other instructions: the baseline has nothing for it.
    assert reasons((_race("mfma@0x2d00<-read@0x2abc", kernel="other", code_object="c" * 64),)) == [
        ("mfma@0x2d00<-read@0x2abc", "no_baseline_finding")]
    # A finding its tool marks is never excused, whatever the baseline has.
    assert reasons((_race("mfma@0x2db0<-read@0x2b6c", code_object="b" * 64, excusable=False),)) == [
        ("mfma@0x2db0<-read@0x2b6c", "not_excusable")]
    # The others are still compared: one more that the baseline lacks is listed next to the marked one, and
    # one the baseline has is not.
    assert sorted(reasons((_race("mfma@0x2db0<-read@0x2b6c", code_object="b" * 64, excusable=False),
                           _race("mfma@0x2d00<-read@0x2abc", kernel="other", code_object="c" * 64)))) == [
        ("mfma@0x2d00<-read@0x2abc", "no_baseline_finding"), ("mfma@0x2db0<-read@0x2b6c", "not_excusable")]
    assert reasons((_race("mfma@0x2e00<-read@0x2b00", code_object="d" * 64, excusable=False), moved)) == [
        ("mfma@0x2e00<-read@0x2b00", "not_excusable")]
    # Reports of one site that name different instructions.
    assert reasons((_race("mfma@0x2db0<-read@0x2b6c", code_object="b" * 64),
                    _race("mfma@0x2db0<-read@0x2b6c", "RAW vgpr lgkmcnt v_mfma<-buffer_load", code_object="b" * 64))) == [
        ("mfma@0x2db0<-read@0x2b6c", "reports_disagree")]
    assert _compare(baseline, baseline).unexcused == []


def test_a_task_that_declares_its_own_adapter_has_no_baseline_to_rerun_on(tmp_path):
    # Outside schema v3 a tool analyses the one artifact the task names, the candidate's: rerunning it "on
    # the baseline" would find the candidate's own finding again and excuse it.
    registry = ToolRegistry()
    registry.register(RolePlugin(found_for=("candidate", "baseline")))
    runtime = EchoRuntime()
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    declared = {key: value for key, value in v3_config().items() if key != "contract"}
    report = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=declared, config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    result = report.evaluations[0].result
    assert runtime.commands == [("lane", "candidate")]
    assert report.decision.allowed is False and "baseline_check" not in result.metadata
    assert not result.metadata.get(BASELINE_ALSO_FOUND)


@pytest.mark.parametrize("found_for,baseline_kind,allowed,shared", [
    (("candidate",), "fault", False, False),
    (("candidate", "baseline"), "fault", True, True),
    # A baseline finding of another kind does not excuse the candidate's.
    (("candidate", "baseline"), "allocator-sensitive-output", False, False),
    ((), "fault", True, False),
])
def test_a_gate_finding_is_rechecked_on_the_baseline(tmp_path, found_for, baseline_kind, allowed, shared):
    registry = ToolRegistry()
    registry.register(RolePlugin(found_for=found_for, baseline_kind=baseline_kind))
    runtime = EchoRuntime()
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    report = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    assert report.decision.allowed is allowed
    result = report.evaluations[0].result
    if found_for:
        assert runtime.commands == [("lane", "candidate"), ("lane", "baseline")]
        assert bool(result.metadata.get(BASELINE_ALSO_FOUND)) is shared
        check = result.metadata["baseline_check"]
        assert check["finding"] == ("found" if "baseline" in found_for else "clean")
        if "baseline" in found_for:
            assert check["findings"] == [{"kind": baseline_kind}]
        # The excused candidate findings are listed only when they are excused. One with no place says
        # that only its kind was matched.
        assert check.get("excused") == ([{"kind": "fault", "matched_by": "kind"}] if shared else None)
        # A finding the baseline run leaves is named with the reason, whether that run found something
        # else or nothing.
        assert check.get("unexcused") == (None if shared else [{"kind": "fault", "reason": "no_baseline_finding"}])
    else:
        assert runtime.commands == [("lane", "candidate")]


def _located(kind="wait-hazard-vmcnt", kernel="k", location=".text+0x40"):
    return Finding(kind=kind, severity=FindingSeverity.ERROR, message="x",
                   locations=(location,) if location else (), metadata={"kernel": kernel} if kernel else {})


@pytest.mark.parametrize("candidate,baseline,shared", [
    ((_located(),), (_located(),), True),
    # The same kind elsewhere, or in another kernel, is a new finding.
    ((_located(),), (_located(location=".text+0x80"),), False),
    ((_located(),), (_located(kernel="other"),), False),
    ((_located(), _located(location=".text+0x80")), (_located(),), False),
    # An unlocated finding (a fault) matches the same kind.
    ((_located("gpu-memory-fault", None, None),), (_located("gpu-memory-fault", None, None),), True),
    ((_located("gpu-memory-fault", None, None),), (_located("allocator-sensitive-output", None, None),), False),
])
def test_a_baseline_shares_a_finding_only_in_the_same_kernel_and_location(candidate, baseline, shared):
    from src.eval_tools.manager import _baseline_reports_every

    assert _baseline_reports_every(candidate, baseline) is shared


def test_bounds_locations_are_relative_to_the_role_directory():
    from src.tools.arena_eval import sanitize

    def hook(root):  # stands for the interpreter hook that records a violation
        return sanitize._bounds_location(root)

    found = {}
    for root in ("solution", "baseline"):
        namespace = {"hook": hook, "root": root}
        exec(compile("def probe():\n    return hook(root)\n", f"/w/{root}/kernel.py", "exec"), namespace)
        found[root] = namespace["probe"]()
    assert found["solution"] == found["baseline"] == ["kernel.py:2 probe: "]


# ----------------------------------------------------------- v3 lane plugins


@pytest.mark.parametrize("tool,language,state", [
    ("page_fault_guard", "flydsl", CapabilityState.READY),
    ("page_fault_guard", "gluon", CapabilityState.READY),
    ("csan", "hip", CapabilityState.READY),
    ("tilelens", "triton", CapabilityState.READY),
    ("tilelens", "gluon", CapabilityState.UNSUPPORTED),
    ("tilelens", "hip", CapabilityState.NOT_APPLICABLE),
    ("tilelens", "flydsl", CapabilityState.NOT_APPLICABLE),
    ("csan", "tilelang", CapabilityState.UNSUPPORTED),
])
def test_v3_lane_capability_by_language(tmp_path, tool, language, state):
    capability = get_plugin(tool).assess(v3_context(tmp_path, target=language), CapabilityCheck.ready())
    assert capability.effective.state == state


def _multi_gpu_context(tmp_path, target="triton"):
    context = v3_context(tmp_path, target=target)
    config = {**context.task_config, "contract": {**context.task_config["contract"], "world_size": 4}}
    return replace(context, task_config=config)


@pytest.mark.parametrize("tool", [*defaults.DEFAULT_ENABLED, "gpu_asan"])
def test_every_v3_tool_reports_a_multi_gpu_task_unsupported(tmp_path, tool):
    # Each lane calls the operator in one process without a rank.
    capability = get_plugin(tool).assess(_multi_gpu_context(tmp_path), CapabilityCheck.ready())
    assert capability.effective.state == CapabilityState.UNSUPPORTED
    assert capability.effective.reason_code == f"{tool}_multi_gpu_unsupported"
    assert get_plugin(tool).assess(v3_context(tmp_path), CapabilityCheck.ready()).effective.state \
        == CapabilityState.READY


@pytest.mark.parametrize("tool", ["page_fault_guard", "csan", "tilelens", "rocjitsu_waitcheck", "rocjitsu",
                                  "gpu_asan"])
def test_an_unqualified_target_language_is_unsupported_not_skipped(tmp_path, tool):
    capability = get_plugin(tool).assess(v3_context(tmp_path, target="tilelang"), CapabilityCheck.ready())
    assert capability.effective.state == CapabilityState.UNSUPPORTED


@pytest.mark.parametrize("tool,state", [
    ("page_fault_guard", CapabilityState.READY),
    ("csan", CapabilityState.READY),
    ("rocjitsu_waitcheck", CapabilityState.READY),
    ("rocjitsu", CapabilityState.READY),
    ("volta", CapabilityState.READY),
    ("gpu_asan", CapabilityState.UNSUPPORTED),
    ("tilelens", CapabilityState.NOT_APPLICABLE),
    ("triton_fpsan", CapabilityState.NOT_APPLICABLE),
])
def test_asm_candidates_get_the_language_independent_lanes(tmp_path, tool, state):
    capability = get_plugin(tool).assess(v3_context(tmp_path, target="asm", baseline="asm"), CapabilityCheck.ready())
    assert capability.effective.state == state


def test_a_multi_gpu_task_is_unverified_but_not_blocked_by_the_gated_policy(tmp_path):
    capability = get_plugin("page_fault_guard").assess(_multi_gpu_context(tmp_path), CapabilityCheck.ready())
    decision = evaluate_policy(EvaluationPolicy.GATED, (ToolEvaluation(capability=capability),),
                               {"page_fault_guard": ToolRole.GATE})
    assert decision.allowed and not decision.policy_satisfied
    assert decision.reasons == ("page_fault_guard:capability:unsupported",)


def test_v3_lanes_do_not_apply_without_the_v3_runner(tmp_path):
    plain = replace(v3_context(tmp_path), task_config={"schema_version": 2})
    capability = get_plugin("page_fault_guard").assess(plain, CapabilityCheck.ready())
    assert capability.effective.state == CapabilityState.NOT_APPLICABLE


def test_lane_invocation_runs_the_workspace_runner_with_the_lane_environment(tmp_path):
    invocation = get_plugin("page_fault_guard").build_invocation(v3_context(tmp_path))
    assert invocation.command[1:] == ("-m", "_aka_eval.evaluate", "candidate", "sanitize", "page_fault_guard")
    assert invocation.cwd == str(tmp_path)
    assert invocation.env["PYTHONPATH"] == ""
    assert all(invocation.env[key] == value for key, value in aka_v3.NO_CACHING.items())
    baseline = get_plugin("page_fault_guard").build_invocation(v3_context(tmp_path, options={"aka_role": "baseline"}))
    assert baseline.command[3] == "baseline"
    with pytest.raises(ValueError):
        aka_v3.role(v3_context(tmp_path, options={"aka_role": "reference"}))


def _parse(tool, tmp_path, record):
    return get_plugin(tool).parse(v3_context(tmp_path), record)


def _mismatch_case(**output):
    metrics = {"passed": False, "peak_bound_multiple": 1.14, "violation_fraction": 3e-05, "nonfinite_mismatches": 0}
    metrics.update(output)
    return {"test_case_id": "m512", "status": "FAIL", "failure_kind": "numerical_mismatch",
            "metrics": {"calls": [{"outputs": {"out": {"passed": True}}}, {"outputs": {"out": metrics}}]}}


@pytest.mark.parametrize("output,finding", [
    ({}, FindingStatus.INCONCLUSIVE),  # one element 14% over a baseline-relative bound
    ({"peak_bound_multiple": 50.0}, FindingStatus.FOUND),
    ({"violation_fraction": 0.2}, FindingStatus.FOUND),
    ({"violation_fraction": 0.2, "mismatched_elements": 100}, FindingStatus.FOUND),
    # A one-row mean 11% over its bound: one element is a 100% fraction, not gross.
    ({"violation_fraction": 1.0, "mismatched_elements": 1, "peak_bound_multiple": 1.11}, FindingStatus.INCONCLUSIVE),
    ({"nonfinite_mismatches": 3}, FindingStatus.FOUND),
])
def test_page_fault_guard_flags_only_gross_output_changes(tmp_path, output, finding):
    result = _parse("page_fault_guard", tmp_path, execution(report(
        "page_fault_guard", "FAIL", failure_kind="numerical_mismatch", reason="1 case failed",
        cases=[_mismatch_case(**output)]), returncode=1))
    assert result.finding == finding


def test_page_fault_guard_verdicts(tmp_path):
    fault = _parse("page_fault_guard", tmp_path, execution(stderr="Memory access fault by GPU node-2 on address 0x7f",
                                                           returncode=-6))
    assert fault.finding == FindingStatus.FOUND and fault.findings[0].kind == "gpu-memory-fault"
    environment = dict(aka_v3.NO_CACHING)
    clean = _parse("page_fault_guard", tmp_path, execution(report("page_fault_guard",
                                                                  metadata={"environment": environment})))
    assert clean.finding == FindingStatus.CLEAN
    unattested = _parse("page_fault_guard", tmp_path, execution(report("page_fault_guard")))
    assert unattested.finding == FindingStatus.INCONCLUSIVE
    sensitive = _parse("page_fault_guard", tmp_path, execution(report(
        "page_fault_guard", "FAIL", failure_kind="numerical_mismatch", reason="1 case failed"), returncode=1))
    assert sensitive.finding == FindingStatus.FOUND and sensitive.findings[0].kind == "allocator-sensitive-output"
    crashed = _parse("page_fault_guard", tmp_path, execution(report(
        "page_fault_guard", "FAIL", failure_kind="execution_error", reason="x",
        cases=[{"metadata": {"error": "AcceleratorError: CUDA error: an illegal memory access was encountered"}}]),
        returncode=1))
    assert crashed.finding == FindingStatus.FOUND


def test_page_fault_guard_judges_a_mixed_report_by_its_cases(tmp_path):
    crash = {"test_case_id": "m1", "status": "FAIL", "failure_kind": "execution_error",
             "metadata": {"error": "RuntimeError: launch failed"}}

    def judge(*cases):
        return _parse("page_fault_guard", tmp_path, execution(report(
            "page_fault_guard", "FAIL", failure_kind="mixed", reason=f"{len(cases)} cases failed",
            cases=list(cases)), returncode=1))

    # A marginal mismatch and an error without a fault are each unverified, so together too.
    assert judge(_mismatch_case(), crash).finding == FindingStatus.INCONCLUSIVE
    assert judge(_mismatch_case(peak_bound_multiple=50.0), crash).finding == FindingStatus.FOUND
    mutated = {"test_case_id": "m2", "status": "FAIL", "failure_kind": "input_mutation"}
    assert judge(mutated, crash).finding == FindingStatus.FOUND
    errors = judge(crash, {**crash, "failure_kind": "policy_violation"})
    assert errors.finding == FindingStatus.INCONCLUSIVE and errors.execution == ExecutionStatus.TOOL_ERROR


def _guard_report(role: str, *cases) -> ExecutionRecord:
    return execution(report("page_fault_guard", "FAIL", role=role, failure_kind="mixed",
                            reason=f"{len(cases)} cases failed", cases=list(cases)), returncode=1)


def test_page_fault_guard_keeps_both_findings_of_a_role_that_faults_and_changes_outputs(tmp_path):
    faulted = {"test_case_id": "m2", "status": "FAIL", "failure_kind": "execution_error",
               "metadata": {"error": "AcceleratorError: CUDA error: an illegal memory access was encountered"}}
    gross = _mismatch_case(peak_bound_multiple=50.0)
    both = _parse("page_fault_guard", tmp_path, _guard_report("candidate", gross, faulted))
    assert [item.kind for item in both.findings] == ["gpu-memory-fault", "allocator-sensitive-output"]
    # Next to the fault the changed outputs are no whole picture of the run: only they are marked.
    assert [item.metadata.get(BASELINE_EXCUSABLE) for item in both.findings] == [None, False]
    # The same next to a fault the process itself printed.
    printed = replace(_guard_report("candidate", gross), stderr="Memory access fault by GPU node-2 on address 0x7f")
    assert [item.kind for item in _parse("page_fault_guard", tmp_path, printed).findings] == [
        "gpu-memory-fault", "allocator-sensitive-output"]
    # A marginal mismatch next to a fault is no second finding.
    assert [item.kind for item in _parse("page_fault_guard", tmp_path, _guard_report(
        "candidate", _mismatch_case(), faulted)).findings] == ["gpu-memory-fault"]

    runs = iter(range(100))

    def decide(candidate, baseline=(faulted,)):
        registry = ToolRegistry()
        registry.register(get_plugin("page_fault_guard"))
        runtime = LaneRuntime(candidate=_guard_report("candidate", *candidate),
                              baseline=_guard_report("baseline", *baseline))
        config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated",
                                                                    "enabled": ["page_fault_guard"]}})
        outcome = EvalToolManager(registry, runtime).evaluate(
            workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
            artifact_root=tmp_path / f"reports-{next(runs)}")
        return outcome.decision.allowed, outcome.evaluations[0].result.metadata["baseline_check"]

    # A baseline that only faults excuses the candidate's fault, not its changed outputs.
    allowed, check = decide([faulted])
    assert allowed is True and check["excused"] == [{"kind": "gpu-memory-fault", "matched_by": "kind"}]
    allowed, check = decide([gross, faulted])
    assert allowed is False
    assert check["unexcused"] == [{"kind": "allocator-sensitive-output", "complete": False,
                                   "reason": "not_excusable"}]
    # A baseline that faults and changes outputs excuses a fault and nothing else: its changed outputs
    # stand next to a fault, so a candidate that only changes outputs has no baseline finding to take.
    allowed, check = decide([faulted], baseline=[gross, faulted])
    assert allowed is True and check["excused"] == [{"kind": "gpu-memory-fault", "matched_by": "kind"}]
    allowed, check = decide([gross], baseline=[gross, faulted])
    assert allowed is False
    assert check["unexcused"] == [{"kind": "allocator-sensitive-output", "reason": "no_baseline_finding"}]
    allowed, check = decide([gross, faulted], baseline=[gross, faulted])
    assert allowed is False
    assert check["unexcused"] == [{"kind": "allocator-sensitive-output", "complete": False,
                                   "reason": "not_excusable"}]
    # Without a fault on either side the changed outputs are the baseline's.
    assert decide([gross], baseline=[gross])[0] is True


FAULT_LINE = "Memory access fault by GPU node-2 on address 0x7f"


@pytest.mark.parametrize("fields", [
    {"cases": [None]},
    {"cases": "m1"},
    {"cases": [{"status": "FAIL", "failure_kind": ["numerical_mismatch"], "metadata": "x"}]},
    {"cases": [{"status": "FAIL", "failure_kind": "numerical_mismatch", "metrics": ["x"]}]},
    {"cases": [{"status": "FAIL", "metrics": {"calls": [None, {"outputs": ["x"]}]}}]},
    {"failure_kind": ["mixed"]},
    {"metadata": {"environment": "x"}},
])
def test_page_fault_guard_keeps_a_printed_fault_whatever_the_report_holds(tmp_path, fields):
    # A report next to the fault is read for a second finding. Whatever stands in it, the fault stays a finding.
    stdout = report("page_fault_guard", "FAIL", **{"failure_kind": "execution_error", "reason": "x", **fields})
    result = _parse("page_fault_guard", tmp_path, execution(stdout, stderr=FAULT_LINE, returncode=1))
    assert result.finding == FindingStatus.FOUND and result.findings[0].kind == "gpu-memory-fault"

    registry = ToolRegistry()
    registry.register(get_plugin("page_fault_guard"))
    clean = execution(report("page_fault_guard", role="baseline", metadata={"environment": dict(aka_v3.NO_CACHING)}))
    runtime = LaneRuntime(candidate=execution(stdout, stderr=FAULT_LINE, returncode=1), baseline=clean)
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    outcome = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    assert outcome.decision.allowed is False


def test_page_fault_guard_does_not_excuse_a_fault_next_to_a_report_it_cannot_use(tmp_path, monkeypatch):
    def marked(record):
        result = _parse("page_fault_guard", tmp_path, record)
        assert result.finding == FindingStatus.FOUND
        assert [item.kind for item in result.findings] == ["gpu-memory-fault"]
        return result.findings[0].metadata.get(BASELINE_EXCUSABLE) is False

    # A process that ended at the fault leaves no report, or did not end: the fault is all it says.
    assert not marked(execution(stderr=FAULT_LINE, returncode=-6))
    assert not marked(execution(stderr=FAULT_LINE, timed_out=True))
    # A second report, a line that is no report, another action's: the output may say more than the fault.
    line = report("page_fault_guard", "FAIL", failure_kind="execution_error", reason="x")
    assert marked(execution(line + "\n" + line, stderr=FAULT_LINE, returncode=1))
    assert marked(execution(PREFIX + "{", stderr=FAULT_LINE, returncode=1))
    assert marked(execution(line.replace('"sanitize"', '"correctness"'), stderr=FAULT_LINE, returncode=1))
    # A report of another lane, or one with an entry of another shape.
    assert marked(execution(line.replace('"lane": "page_fault_guard"', '"lane": "bounds"'), stderr=FAULT_LINE,
                            returncode=1))
    assert marked(execution(report("page_fault_guard", "FAIL", failure_kind="execution_error", cases=[None]),
                            stderr=FAULT_LINE, returncode=1))
    assert not marked(execution(line, stderr=FAULT_LINE, returncode=1))
    # So does a report whose reading fails.
    monkeypatch.setattr(v3_lanes, "_failure_text", lambda report, read=None: 1 / 0)
    assert marked(execution(line, stderr=FAULT_LINE, returncode=1))
    with pytest.raises(ZeroDivisionError):  # without a fault there is nothing to keep
        _parse("page_fault_guard", tmp_path, execution(line, returncode=1))

    registry = ToolRegistry()
    registry.register(get_plugin("page_fault_guard"))
    faulted = execution(stderr=FAULT_LINE, returncode=-6)
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})

    def decide(candidate, name):
        outcome = EvalToolManager(registry, LaneRuntime(candidate=candidate, baseline=faulted)).evaluate(
            workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
            artifact_root=tmp_path / name)
        return outcome.decision.allowed, outcome.evaluations[0].result.metadata["baseline_check"]

    # A baseline that faults excuses a candidate that only faults, not one whose report cannot be used.
    assert decide(faulted, "same")[0] is True
    for name, stdout in (("second", line + "\n" + line),
                         ("lane", line.replace('"lane": "page_fault_guard"', '"lane": "bounds"'))):
        allowed, check = decide(execution(stdout, stderr=FAULT_LINE, returncode=1), name)
        assert allowed is False
        assert check["unexcused"] == [{"kind": "gpu-memory-fault", "complete": False, "reason": "not_excusable"}]


def test_page_fault_guard_keeps_a_fault_that_only_the_decoded_report_names(tmp_path):
    # The fault stands in the report's reason alone, and a metric next to it cannot be read as a number.
    case = _mismatch_case(peak_bound_multiple=10 ** 350)
    stdout = report("page_fault_guard", "FAIL", failure_kind="numerical_mismatch", cases=[case],
                    reason="CUDA error: an illegal memory access was encountered")
    stdout = stdout.replace("illegal memory", "illegal\\u0020memory")
    assert aka_v3.fault_excerpt(stdout) is None and "e+" not in stdout
    result = _parse("page_fault_guard", tmp_path, execution(stdout, returncode=1))
    assert result.finding == FindingStatus.FOUND
    assert [item.kind for item in result.findings] == ["gpu-memory-fault", "allocator-sensitive-output"]


@pytest.mark.parametrize("tool,fields,kind", [
    ("csan", {"failure_kind": "data_race", "metadata": {"races": [None, {"a": 1}]}}, "stream-data-race"),
    ("csan", {"failure_kind": "data_race", "metadata": {"races": "x"}}, "stream-data-race"),
    # The races are as CSAN prints them; a case row next to them is no mapping.
    ("csan", {"failure_kind": "data_race", "metadata": {"races": ["race"]}, "cases": [None]}, "stream-data-race"),
    ("tilelens", {"failure_kind": "out_of_bounds", "cases": [None], "metadata": {"confirmation": {
        "status": "confirmed", "violation_records": 1, "stopped_early": False,
        "violations": [{"op": "store", "kernel": "k", "location": ["kernel.py:27"]}]}}}, "out-of-bounds"),
    ("tilelens", {"failure_kind": "out_of_bounds", "metadata": {"confirmation": {
        "status": "confirmed", "violation_records": 2, "violations": [None, {"op": "store", "location": 7}]}}},
     "out-of-bounds"),
    ("tilelens", {"failure_kind": "out_of_bounds", "metadata": {"confirmation": {
        "status": "confirmed", "violation_records": 1, "violations": {"op": "store"}}}}, "out-of-bounds"),
    # The count agrees with the access records that are left once the other entry is skipped.
    ("tilelens", {"failure_kind": "out_of_bounds", "metadata": {"confirmation": {
        "status": "confirmed", "violation_records": 1, "violations": [{"op": "store", "kernel": "k"}, None]}}},
     "out-of-bounds"),
    ("tilelens", {"failure_kind": "out_of_bounds", "metadata": {"confirmation": {
        "status": "confirmed", "violation_records": 1, "violations": [{"op": "store", "kernel": ["k"]}]}}},
     "out-of-bounds"),
])
def test_a_finding_report_with_entries_of_another_shape_is_still_a_finding(tmp_path, tool, fields, kind):
    # What a judge skipped it does not take for absent: the report may say more than was read, so its
    # findings are not excused by a baseline's.
    result = _parse(tool, tmp_path, execution(report(tool, "FAIL", reason="x", **fields), returncode=1))
    assert result.finding == FindingStatus.FOUND and {item.kind for item in result.findings} == {kind}
    assert all(item.metadata.get(BASELINE_EXCUSABLE) is False for item in result.findings)


def _decide(tmp_path, tool, candidate, baseline, name="reports"):
    registry = ToolRegistry()
    registry.register(get_plugin(tool))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": [tool]}})
    outcome = EvalToolManager(registry, LaneRuntime(candidate=candidate, baseline=baseline)).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / name)
    return outcome.decision.allowed


def test_a_baseline_report_of_another_shape_excuses_nothing(tmp_path):
    # The findings read from such a baseline report are marked like a candidate's, and a marked baseline
    # finding without a code object has no place of its own to stand at.
    access = {"op": "store", "kernel": "k", "address": "0x2000", "bytes": 4, "lanes": 1, "location": ["kernel.py:27"]}

    def bounds(role, violations):
        confirmation = {"status": "confirmed", "violation_records": 1, "stopped_early": False,
                        "violations": violations}
        return execution(report("tilelens", "FAIL", role=role, failure_kind="out_of_bounds",
                                metadata={"confirmation": confirmation}), returncode=1)

    assert _decide(tmp_path, "tilelens", bounds("candidate", [access]), bounds("baseline", [access]), "t1") is True
    assert _decide(tmp_path, "tilelens", bounds("candidate", [access]), bounds("baseline", [access, None]),
                   "t2") is False

    def race(role, races, cases=()):
        return execution(report("csan", "FAIL", role=role, failure_kind="data_race", metadata={"races": races},
                                cases=list(cases)), returncode=1)

    assert _decide(tmp_path, "csan", race("candidate", ["race"]), race("baseline", ["race"]), "c1") is True
    assert _decide(tmp_path, "csan", race("candidate", ["race"]), race("baseline", ["race", None]), "c2") is False
    assert _decide(tmp_path, "csan", race("candidate", ["race"]), race("baseline", ["race"], cases=[None]),
                   "c3") is False

    def mismatch(role, *multiples):
        return execution(report("page_fault_guard", "FAIL", role=role, failure_kind="numerical_mismatch",
                                cases=[_mismatch_case(peak_bound_multiple=multiple) for multiple in multiples]),
                         returncode=1)

    assert _decide(tmp_path, "page_fault_guard", mismatch("candidate", 50.0), mismatch("baseline", 50.0),
                   "p1") is True
    assert _decide(tmp_path, "page_fault_guard", mismatch("candidate", 50.0), mismatch("baseline", 10 ** 350),
                   "p2") is False
    # A metric that cannot be read counts also behind a case that is gross by itself.
    assert _decide(tmp_path, "page_fault_guard", mismatch("candidate", 50.0),
                   mismatch("baseline", 50.0, 10 ** 350), "p3") is False
    assert _decide(tmp_path, "page_fault_guard", mismatch("candidate", 50.0), mismatch("baseline", 50.0, 60.0),
                   "p4") is True


def test_a_tilelens_location_of_another_shape_is_kept_and_not_excused(tmp_path):
    def found(location):
        confirmation = {"status": "confirmed", "violation_records": 1, "stopped_early": False,
                        "violations": [{"op": "store", "kernel": "k", "location": location}]}
        result = _parse("tilelens", tmp_path, execution(report(
            "tilelens", "FAIL", failure_kind="out_of_bounds", reason="x",
            metadata={"confirmation": confirmation}), returncode=1))
        return result.findings[0]

    whole = found(["kernel.py:27 run: store"])
    assert "kernel.py:27 run: store" in whole.locations[0] and BASELINE_EXCUSABLE not in whole.metadata
    for location in ({"kernel.py:27": None}, "kernel.py:27", ["kernel.py:27", 3]):
        finding = found(location)
        assert "kernel.py:27" in finding.locations[0] and finding.metadata[BASELINE_EXCUSABLE] is False


class CutRuntime(EchoRuntime):
    """Marks the output of each role in ``cut`` as cut at the worker's byte limit."""

    def __init__(self, *cut):
        super().__init__()
        self.cut = cut

    def execute(self, invocation, context):
        record = super().execute(invocation, context)
        if invocation.command[-1] not in self.cut:
            return record
        return replace(record, metadata={"execution": {"stdout": {"truncated": True}, "stderr": {"truncated": False}}})


@pytest.mark.parametrize("cut,commands,reason", [
    # The candidate's findings are those of the beginning of its output: the baseline is not asked.
    (("candidate",), [("lane", "candidate")], "candidate_output_truncated"),
    # Findings from the beginning of the baseline's output excuse nothing.
    (("baseline",), [("lane", "candidate"), ("lane", "baseline")], None),
])
def test_a_run_whose_output_was_cut_short_is_not_compared(tmp_path, cut, commands, reason):
    registry = ToolRegistry()
    registry.register(RolePlugin(found_for=("candidate", "baseline")))
    runtime = CutRuntime(*cut)
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    outcome = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    result = outcome.evaluations[0].result
    assert runtime.commands == commands
    assert outcome.decision.allowed is False and not result.metadata.get(BASELINE_ALSO_FOUND)
    check = result.metadata["baseline_check"]
    assert check["truncated_streams"] == ["stdout"] and check.get("reason") == reason
    assert "excused" not in check and "unexcused" not in check


def test_a_clean_baseline_verdict_from_a_cut_output_is_no_verdict(tmp_path):
    registry = ToolRegistry()
    registry.register(RolePlugin(found_for=("candidate",)))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["page_fault_guard"]}})
    outcome = EvalToolManager(registry, CutRuntime("baseline")).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    check = outcome.evaluations[0].result.metadata["baseline_check"]
    assert outcome.decision.allowed is False
    assert check["finding"] == "inconclusive" and check["truncated_streams"] == ["stdout"]


@pytest.mark.parametrize("stdout", [
    "",
    report("page_fault_guard") + "\nprinted after the report",
    report("page_fault_guard") + "\n" + report("page_fault_guard"),
    PREFIX + "{not json",
])
def test_an_unusable_lane_report_is_never_clean(tmp_path, stdout):
    result = _parse("page_fault_guard", tmp_path, execution(stdout))
    assert result.finding == FindingStatus.INCONCLUSIVE
    assert result.execution == ExecutionStatus.TOOL_ERROR


def test_csan_verdicts(tmp_path):
    race = _parse("csan", tmp_path, execution(report("csan", "FAIL", failure_kind="data_race",
                                                     metadata={"races": ["CUDASanitizerErrors: detected 1 errors"]}),
                                              returncode=1))
    assert race.finding == FindingStatus.FOUND and race.findings[0].kind == "stream-data-race"
    assert _parse("csan", tmp_path, execution(report("csan", metadata={"enabled": True}))).finding == \
        FindingStatus.CLEAN
    assert _parse("csan", tmp_path, execution(report("csan", metadata={"enabled": False}))).finding == \
        FindingStatus.INCONCLUSIVE


def test_tilelens_verdicts(tmp_path):
    violation = {"op": "Load", "tensor": "x", "address": "0x10", "location": ["kernel.py:18"]}
    concrete = {"op": "store", "kernel": "k", "address": "0x2000", "bytes": 4, "lanes": 1,
                "location": ["solution/kernel.py:21 k: tl.store(out_ptrs + 1, o)"]}
    def confirmed(**confirmation):
        return _parse("tilelens", tmp_path, execution(report(
            "tilelens", "FAIL", failure_kind="out_of_bounds", metadata={
                "violations": [violation],
                "confirmation": {"status": "confirmed", "violation_count": 1, "violations": [concrete],
                                 **confirmation}}), returncode=1))

    found = confirmed(violation_records=1, stopped_early=False)
    assert found.finding == FindingStatus.FOUND and "kernel.py:21" in found.findings[0].locations[0]
    # The concrete run lists its first stray accesses. Only a whole list can be compared with a baseline's:
    # more counted than listed, a run that stopped at a stray access, or no count at all leave it open
    # what else the role does.
    assert BASELINE_EXCUSABLE not in found.findings[0].metadata
    for partial in ({"violation_records": 2, "stopped_early": False}, {"violation_records": 1, "stopped_early": True},
                    {}, {"violation_records": True, "stopped_early": False}, {"violation_records": 1},
                    {"violation_records": 1, "stopped_early": []}):
        cut = confirmed(**partial)
        assert cut.finding == FindingStatus.FOUND and cut.findings[0].metadata[BASELINE_EXCUSABLE] is False
    nowhere = confirmed(violations=[], violation_records=0)
    assert nowhere.finding == FindingStatus.FOUND and nowhere.findings[0].metadata[BASELINE_EXCUSABLE] is False
    # A symbolic violation that a concrete interpreter run does not reproduce
    # (TileLens over-approximates loop-carried pointers) is unverified.
    for status in ("reproduced_nothing", "error", "timeout"):
        unconfirmed = _parse("tilelens", tmp_path, execution(report("tilelens", "FAIL", failure_kind="unconfirmed",
                                                                    metadata={"violations": [violation],
                                                                              "confirmation": {"status": status}}),
                                                             returncode=1))
        assert unconfirmed.finding == FindingStatus.INCONCLUSIVE
        assert unconfirmed.metadata["reason_code"] == "tilelens_unconfirmed"
    unattested = _parse("tilelens", tmp_path, execution(report("tilelens", "FAIL", failure_kind="out_of_bounds",
                                                               metadata={"violations": [violation]}), returncode=1))
    assert unattested.finding == FindingStatus.INCONCLUSIVE
    unanalyzable = _parse("tilelens", tmp_path, execution(report("tilelens", "FAIL", failure_kind="unanalyzable"),
                                                          returncode=1))
    assert unanalyzable.finding == FindingStatus.INCONCLUSIVE
    approximated = _parse("tilelens", tmp_path, execution(report("tilelens", metadata={
        "approximations": ["Triton inline assembly is approximated"]})))
    assert approximated.finding == FindingStatus.INCONCLUSIVE
    assert _parse("tilelens", tmp_path, execution(report("tilelens"))).finding == FindingStatus.CLEAN


def _bounds_report(role: str, lines, *, records=None, stopped=False) -> ExecutionRecord:
    """A TileLens lane report whose concrete run met one stray store per entry of ``lines``, in that order."""
    met = [{"op": "store", "kernel": "k", "address": hex(0x2000 + 4 * index), "bytes": 4, "lanes": 1,
            "location": [f"kernel.py:{line} k: tl.store(out_ptrs + {line}, o)"]} for index, line in enumerate(lines)]
    confirmation = {"status": "confirmed", "violation_count": len(met), "violations": met[:16],
                    "violation_records": len(met) if records is None else records, "stopped_early": stopped}
    return execution(report("tilelens", "FAIL", role=role, failure_kind="out_of_bounds",
                            metadata={"violations": [], "confirmation": confirmation}), returncode=1)


class LaneRuntime(EchoRuntime):
    """Answers each role's lane with the report given for it."""

    def __init__(self, **reports):
        super().__init__()
        self.reports = reports

    def execute(self, invocation, context):
        self.commands.append(invocation.command)
        return replace(self.reports[invocation.command[3]], command=invocation.command)


@pytest.mark.parametrize("candidate,allowed,reasons", [
    # The baseline's own stray store, as often as the baseline has it.
    ([21] * 16, True, []),
    # One more site, in a list that is whole: that finding has no baseline finding.
    ([21, 30], False, ["no_baseline_finding"]),
    # One more site as the seventeenth stray access: the list ends before it, so nothing in it is excused.
    ([21] * 16 + [30], False, ["not_excusable"]),
    # The same extra site met second: it is listed, and the list is still only a beginning.
    ([21, 30] + [21] * 15, False, ["not_excusable", "not_excusable"]),
])
def test_a_tilelens_list_that_is_cut_short_is_not_excused(tmp_path, candidate, allowed, reasons):
    registry = ToolRegistry()
    registry.register(get_plugin("tilelens"))
    runtime = LaneRuntime(candidate=_bounds_report("candidate", candidate),
                          baseline=_bounds_report("baseline", [21] * 16))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["tilelens"]}})
    outcome = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    result = outcome.evaluations[0].result
    assert [command[3] for command in runtime.commands] == ["candidate", "baseline"]
    assert outcome.decision.allowed is allowed and bool(result.metadata.get(BASELINE_ALSO_FOUND)) is allowed
    check = result.metadata["baseline_check"]
    assert [item["reason"] for item in check.get("unexcused", [])] == reasons
    assert check.get("unexcused_distinct", 0) == len(reasons)


def test_a_tilelens_run_that_stopped_at_a_stray_access_is_not_excused(tmp_path):
    registry = ToolRegistry()
    registry.register(get_plugin("tilelens"))
    runtime = LaneRuntime(candidate=_bounds_report("candidate", [21], stopped=True),
                          baseline=_bounds_report("baseline", [21]))
    config = EvalToolsConfig.from_mapping({"evaluation_tools": {"policy": "gated", "enabled": ["tilelens"]}})
    outcome = EvalToolManager(registry, runtime).evaluate(
        workspace=tmp_path, task_config=v3_config(), config=config, gpu_arch="gfx950",
        artifact_root=tmp_path / "reports")
    assert outcome.decision.allowed is False
    assert [item["reason"] for item in outcome.evaluations[0].result.metadata["baseline_check"]["unexcused"]] == [
        "not_excusable"]


# -------------------------------------------------- original tools on v3


@pytest.mark.parametrize("target,baseline,state", [
    ("triton", "triton", CapabilityState.READY),
    ("gluon", "triton", CapabilityState.READY),
    ("triton", "hip", CapabilityState.NOT_APPLICABLE),
    ("hip", "hip", CapabilityState.NOT_APPLICABLE),
])
def test_fpsan_compares_only_triton_or_gluon_pairs(tmp_path, target, baseline, state):
    capability = get_plugin("triton_fpsan").assess(v3_context(tmp_path, target, baseline),
                                                   CapabilityCheck.ready(triton_fpsan=True))
    assert capability.effective.state == state


def test_fpsan_v3_invocation_is_the_fpsan_lane(tmp_path):
    invocation = get_plugin("triton_fpsan").build_invocation(v3_context(tmp_path, "gluon", "triton"))
    assert invocation.command[-3:] == ("candidate", "sanitize", "fpsan")
    assert invocation.env["TRITON_INSTRUMENTATION_MODE"] == "fpsan"
    assert invocation.env["AKA_BUILD_ATTESTATION_PATH"].endswith("build_attestation.json")


_ASAN_RUNTIME = {"host_asan_preload": "/opt/rocm-asan/lib/libclang_rt.asan-x86_64.so",
                 "hip_asan_runtime": "/opt/rocm-asan/lib/libamdhip64.so",
                 "hsa_asan_runtime": "/opt/rocm-asan/lib/libhsa-runtime64.so",
                 "asan_runtime_dir": "/opt/rocm-asan/lib"}


@pytest.mark.parametrize("language,state", [("hip", CapabilityState.READY), ("gluon", CapabilityState.READY),
                                            ("flydsl", CapabilityState.UNSUPPORTED)])
def test_gpu_asan_v3_languages(tmp_path, language, state):
    capability = get_plugin("gpu_asan").assess(v3_context(tmp_path, language, language),
                                               CapabilityCheck.ready(xnack_supported=True, triton_asan=True))
    assert capability.effective.state == state


def test_gpu_asan_v3_invocations(tmp_path):
    hip = get_plugin("gpu_asan").build_invocation(v3_context(tmp_path, "hip", "hip", options=_ASAN_RUNTIME))
    assert hip.command[-3:] == ("candidate", "sanitize", "gpu_asan")
    assert hip.env["AKA_HIP_SANITIZER_CFLAGS"] == "-fsanitize=address -shared-libsan"
    assert hip.env["AKA_HIP_OFFLOAD_ARCH"] == "gfx950:xnack+"
    assert hip.env["HSA_XNACK"] == "1" and "libamdhip64.so" in hip.env["LD_PRELOAD"]
    gluon = get_plugin("gpu_asan").build_invocation(v3_context(tmp_path, "gluon", "gluon", options=_ASAN_RUNTIME))
    assert gluon.env["TRITON_ENABLE_ASAN"] == "1" and gluon.env["AMDGCN_USE_BUFFER_OPS"] == "0"
    assert all(gluon.env[key] == value for key, value in aka_v3.NO_CACHING.items())


@pytest.mark.parametrize("tool", ["rocjitsu", "volta"])
@pytest.mark.parametrize("language", ["triton", "gluon", "hip", "flydsl", "asm"])
def test_launch_replay_tools_run_on_every_v3_language(tmp_path, tool, language):
    # Triton and Gluon launches come from the AOT recorder; HIP, FlyDSL and asm
    # launches come from the HIP runtime recorder. Both become replay capsules.
    assert get_plugin(tool).assess(v3_context(tmp_path, language, language),
                                   CapabilityCheck.ready()).effective.state == CapabilityState.READY


@pytest.mark.parametrize("tool", ["rocjitsu", "volta"])
def test_launch_replay_tools_are_gfx950_only(tmp_path, tool):
    other = get_plugin(tool).assess(v3_context(tmp_path, gpu_arch="gfx942"), CapabilityCheck.ready())
    assert other.effective.state == CapabilityState.UNSUPPORTED


def test_waitcheck_v3_runs_on_every_language_and_only_on_gfx950(tmp_path):
    for language in ("triton", "gluon", "hip", "flydsl"):
        assert get_plugin("rocjitsu_waitcheck").assess(v3_context(tmp_path, language, language),
                                                       CapabilityCheck.ready()).ready
    other = get_plugin("rocjitsu_waitcheck").assess(v3_context(tmp_path, gpu_arch="gfx942"), CapabilityCheck.ready())
    assert other.effective.state == CapabilityState.UNSUPPORTED


def _waitcheck_payload(sha: str, kernel: str, diagnostics=(), discovered=1):
    payload = {"schema_version": 1, "code_object_sha256": sha, "target": "gfx950", "expected_kernel": kernel,
               "kernel_entry": 64, "inventory_attested": True, "api_status": 0, "analysis_complete": True,
               "diagnostics_truncated": False, "stopped_early": False, "kernels_discovered": discovered,
               "kernels_analyzed": 1, "instructions_analyzed": 10, "memory_events_tracked": 2,
               "diagnostics_observed": len(diagnostics), "diagnostics_reported": len(diagnostics),
               "diagnostics": list(diagnostics), "passed": not diagnostics}
    return "AKA_WAITCHECK_RESULT " + json.dumps(payload)


def _waitcheck_artifacts(tmp_path, entries, *, sha="a" * 64, inventory_size=None):
    context = v3_context(tmp_path)
    output = Path(context.artifact_dir) / "v3-waitcheck"
    (output / "capture").mkdir(parents=True)
    (output / "capture" / "capture.json").write_text(json.dumps({
        "schema_version": 1, "code_objects": [{"code_object": "k.hsaco", "sha256": sha, "kernels": ["k"]}],
        "launches": [], "skipped": []}))
    index = {"schema_version": 1, "entries": [], "skipped": []}
    for number, text in enumerate(entries):
        log = output / "kernels" / f"{number}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text)
        entry = {"code_object": "k.hsaco", "code_object_sha256": sha, "kernel_name": "k",
                 "kernel_entry": 64, "returncode": 0, "log": f"kernels/{number}.log"}
        if inventory_size is not None:
            entry["kernels_in_code_object"] = inventory_size
        index["entries"].append(entry)
    (output / "index.json").write_text(json.dumps(index))
    return context


def test_waitcheck_v3_aggregates_one_parse_per_kernel(tmp_path):
    sha = "a" * 64
    clean = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "clean", [_waitcheck_payload(sha, "k")]), execution())
    assert clean.finding == FindingStatus.CLEAN
    hazard = {"kernel_name": "k", "kernel_entry": 64, "code": "missing_wait", "message": "s_waitcnt missing",
              "section_name": ".text", "section_offset": 32}
    found = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "found", [_waitcheck_payload(sha, "k"),
                                                  _waitcheck_payload(sha, "k", [hazard])]), execution())
    assert found.finding == FindingStatus.FOUND and found.findings[0].kind == "wait-hazard-missing_wait"
    nothing = get_plugin("rocjitsu_waitcheck").parse(_waitcheck_artifacts(tmp_path / "none", []), execution())
    assert nothing.finding == FindingStatus.INCONCLUSIVE
    # A diagnostic that does not say where it is cannot be compared with a baseline's: the kernel has no
    # verdict (neither clean nor a finding at an invented offset), which the gate records as unverified.
    unplaced = {key: value for key, value in hazard.items() if key != "section_offset"}
    invalid = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "invalid", [_waitcheck_payload(sha, "k", [unplaced])]), execution())
    assert invalid.finding == FindingStatus.INCONCLUSIVE and not invalid.findings
    assert invalid.metadata["reason_code"] == "waitcheck_v3_partial"
    assert "waitcheck_diagnostic_invalid" in invalid.summary
    # Next to a kernel with a placed hazard, the finding stands.
    mixed = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "mixed", [_waitcheck_payload(sha, "k", [unplaced]),
                                                  _waitcheck_payload(sha, "k", [hazard])]), execution())
    assert mixed.finding == FindingStatus.FOUND and len(mixed.findings) == 1
    # In one kernel's list, too: the placed hazard is a finding. With the list not all placed, no baseline
    # excuses it.
    from src.eval_tools.contracts import BASELINE_EXCUSABLE
    from src.eval_tools.manager import _baseline_reports_every
    together = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "together", [_waitcheck_payload(sha, "k", [hazard, unplaced])]), execution())
    assert together.finding == FindingStatus.FOUND and len(together.findings) == 1
    assert together.findings[0].metadata[BASELINE_EXCUSABLE] is False
    assert BASELINE_EXCUSABLE not in found.findings[0].metadata
    assert not _baseline_reports_every(together.findings, found.findings)
    assert _baseline_reports_every(found.findings, together.findings)
    # The result lists the code objects the run captured, for the baseline comparison.
    assert found.metadata["code_objects"] == clean.metadata["code_objects"] == [sha]


def test_waitcheck_v3_accepts_one_analyzed_kernel_of_a_multi_kernel_code_object(tmp_path):
    # A HIP extension's code object holds every kernel of the source file; the
    # bridge analyzes the selected one and counts them all as discovered.
    sha = "a" * 64
    two = [_waitcheck_payload(sha, "k", discovered=2)]
    clean = get_plugin("rocjitsu_waitcheck").parse(_waitcheck_artifacts(tmp_path / "two", two, inventory_size=2),
                                                   execution())
    assert clean.finding == FindingStatus.CLEAN
    # Without the entry point's inventory size, the count must be exactly one.
    legacy = get_plugin("rocjitsu_waitcheck").parse(_waitcheck_artifacts(tmp_path / "legacy", two), execution())
    assert legacy.finding == FindingStatus.INCONCLUSIVE
    short = get_plugin("rocjitsu_waitcheck").parse(
        _waitcheck_artifacts(tmp_path / "short", two, inventory_size=3), execution())
    assert short.finding == FindingStatus.INCONCLUSIVE


def test_waitcheck_v3_rejects_a_code_object_that_was_not_captured(tmp_path):
    context = _waitcheck_artifacts(tmp_path, [_waitcheck_payload("b" * 64, "k")])
    index_path = Path(context.artifact_dir) / "v3-waitcheck" / "index.json"
    index = json.loads(index_path.read_text())
    index["entries"][0]["code_object_sha256"] = "b" * 64
    index_path.write_text(json.dumps(index))
    assert get_plugin("rocjitsu_waitcheck").parse(context, execution()).finding == FindingStatus.INCONCLUSIVE


# ----------------------------------------------------------------- capsules


def _hsaco(abi_version: int = 3, xnack_on: bool = False) -> bytes:
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[8] = abi_version
    header[0x30:0x34] = (0x300 if xnack_on else 0x200).to_bytes(4, "little")
    return bytes(header)


def _launch_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "launch-00"
    directory.mkdir()
    hsaco = _hsaco()
    (directory / "copy_kernel.hsaco").write_bytes(hsaco)
    before, after = bytes(range(16)), bytes(range(16, 32))
    for key in ("a1", "a2"):
        (directory / f"{key}.before.bin").write_bytes(before)
        (directory / f"{key}.after.bin").write_bytes(after if key == "a2" else before)
    record = {
        "kernel_name": "copy_kernel", "hsaco": "copy_kernel.hsaco", "hsaco_sha256": hashlib.sha256(hsaco).hexdigest(),
        "grid": [4, 1, 1], "metadata": {"num_warps": 4, "warp_size": 64, "shared": 0, "profile_scratch_size": 0,
                                        "profile_scratch_align": 1, "global_scratch_size": 0},
        "signature": {"source": "*fp32", "destination": "*fp32", "n": "i32", "BLOCK": "constexpr"},
        "constants": {json.dumps(["BLOCK"]): 1024}, "arg_names": ["source", "destination", "n", "BLOCK"],
        "arguments": [{"index": 0, "kind": "tensor", "allocation": "a1", "byte_offset": 0},
                      {"index": 1, "kind": "tensor", "allocation": "a2", "byte_offset": 0},
                      {"index": 2, "kind": "value", "value": 4}, {"index": 3, "kind": "value", "value": 1024}],
        "allocations": [{"id": key, "byte_size": 16, "before_blob": f"{key}.before.bin",
                         "expected_blob": f"{key}.after.bin", "changed": key == "a2"} for key in ("a1", "a2")],
    }
    (directory / "launch.json").write_text(json.dumps(record))
    return directory


def test_a_captured_launch_becomes_a_validated_replay_capsule(tmp_path):
    directory = _launch_dir(tmp_path)
    path = build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"}, task_id="t",
                         image_digest="sha256:image", rocm_version="10.0.0", framework_version="3.8.0")
    capsule = ReplayCapsule.load(path, verify_files=True)
    assert capsule.code_object.kernel_name == "copy_kernel"
    assert capsule.launch.grid == (4, 1, 1) and capsule.launch.block == (256, 1, 1)
    assert [arg.kind for arg in capsule.abi] == ["pointer", "pointer", "scalar", "implicit", "implicit"]
    assert capsule.target.code_object_version == 5 and capsule.target.xnack is False


@pytest.mark.parametrize("value, payload", [(1.5, 0x3FC0), (2, 0x4000), (-0.0, 0x8000), (0.1, None), (1e40, None)])
def test_a_triton_bf16_scalar_becomes_the_payload_the_kernel_receives(tmp_path, value, payload):
    from src.eval_tools.adapters.native_launcher import _scalar_bytes

    directory = _launch_dir(tmp_path)
    path = directory / "launch.json"
    record = json.loads(path.read_text())
    record["signature"]["n"] = "bf16"
    record["arguments"][2]["value"] = value
    path.write_text(json.dumps(record))
    build = lambda: build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"}, task_id="t",
                                  image_digest="sha256:image", rocm_version="10.0.0", framework_version="3.8.0")
    if payload is None:
        # A value bf16 does not represent exactly: truncating and rounding launchers disagree on its bits.
        with pytest.raises(CapsuleValidationError, match="bf16"):
            build()
        return
    (scalar,) = [arg for arg in ReplayCapsule.load(build(), verify_files=True).abi if arg.kind == "scalar"]
    assert _scalar_bytes(scalar) == payload.to_bytes(2, "little")


def test_a_triton_bf16_scalar_capsule_matches_its_launch_record(tmp_path):
    from src.eval_tools.plugins import v3_tools

    directory = _launch_dir(tmp_path)
    path = directory / "launch.json"
    record = json.loads(path.read_text())
    record["signature"]["n"] = "bf16"
    record["arguments"][2]["value"] = 1.5
    path.write_text(json.dumps(record))
    capsule = ReplayCapsule.load(build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"},
                                               task_id="t", image_digest="sha256:image", rocm_version="10.0.0",
                                               framework_version="3.8.0"), verify_files=True)
    # Validation lowers the recorded number as the capsule builder did.
    assert v3_tools._record_mismatch(directory, record, capsule) == ""
    record["arguments"][2]["value"] = 2.5
    assert "argument arg2" in v3_tools._record_mismatch(directory, record, capsule)


def test_a_changed_captured_hsaco_is_rejected(tmp_path):
    directory = _launch_dir(tmp_path)
    (directory / "copy_kernel.hsaco").write_bytes(_hsaco(abi_version=4))
    with pytest.raises(CapsuleValidationError, match="hash"):
        build_capsule(directory, manifest={}, task_id="t", image_digest="d", rocm_version="r", framework_version="f")


@pytest.mark.parametrize("change, message", [
    (lambda d, r: r["allocations"][0].update(before_blob="../outside.bin"), "not inside its launch directory"),
    (lambda d, r: r["allocations"][0].update(before_blob=str(d / "a1.before.bin")), "not inside its launch directory"),
    (lambda d, r: (d / "a1.after.bin").write_bytes(bytes(8)), "holds 8 bytes, not 16"),
    (lambda d, r: ((d / "a1.before.bin").unlink(), (d / "a1.before.bin").symlink_to(d / "a2.before.bin")),
     "symbolic link"),
    (lambda d, r: r.update(hsaco="."), "not a regular file"),
    (lambda d, r: ((d / "blobs").mkdir(), r.update(hsaco="blobs")), "not a regular file"),
])
def test_a_record_naming_a_file_outside_its_launch_or_of_another_size_is_rejected(tmp_path, change, message):
    directory = _launch_dir(tmp_path)
    (tmp_path / "outside.bin").write_bytes(bytes(16))
    record = json.loads((directory / "launch.json").read_text())
    change(directory, record)
    (directory / "launch.json").write_text(json.dumps(record))
    with pytest.raises(CapsuleValidationError, match=message):
        build_capsule(directory, manifest={}, task_id="t", image_digest="d", rocm_version="r", framework_version="f")


_RACE_REPORT = ("RACE kernel=copy_kernel symbol=copy_kernel dispatch=3 type=LDS access=read reg=508 wave=0 lane=0 "
                "wg=0,0,0 conflict=unknown\n  write ds_write_b32\nEND_RACE\n")


def _rocjitsu_artifacts(tmp_path: Path, *, replay: str):
    context = v3_context(tmp_path)
    output = Path(context.artifact_dir) / "v3-rocjitsu"
    capture = output / "capture"
    capture.mkdir(parents=True)
    directory = _launch_dir(capture)
    capsule = build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"}, task_id="t",
                            image_digest="sha256:image", rocm_version="10.0.0", framework_version="3.8.0")
    loaded = ReplayCapsule.load(capsule, verify_files=True)
    capsule_sha = hashlib.sha256(capsule.read_bytes()).hexdigest()
    (capture / "capture.json").write_text(json.dumps({
        # A module the run loaded and never launched, next to the launched one.
        "schema_version": 1, "code_objects": [{"code_object": "unused.hsaco", "sha256": "f" * 64, "kernels": ["unused"]}],
        "launches": [{"directory": "launch-00", "kernel_name": "copy_kernel",
                      "hsaco_sha256": loaded.code_object.sha256}], "skipped": []}))
    log_lines = ['[rocjitsu] Kernel dispatch: "copy_kernel"',
                 f"AKA_REPLAY_CAPSULE sha256={capsule_sha} code_sha256={loaded.code_object.sha256} "
                 "adapter=triton_aot arch=gfx950 kernel=copy_kernel",
                 *{"pass": ["AKA_REPLAY_RESULT pass"],
                   "differs": ["AKA_REPLAY_OUTPUT allocation=a2 bytes=16 differing=3", "AKA_REPLAY_RESULT differs"],
                   "crashed": [], "timeout": []}[replay]]
    (output / "replay.log").write_text("\n".join(log_lines) + "\n")
    (output / "race.log").write_text(_RACE_REPORT)
    (output / "index.json").write_text(json.dumps({"schema_version": 1, "skipped": [], "entries": [{
        "directory": "launch-00", "kernel_name": "copy_kernel", "capsule": capsule.relative_to(output).as_posix(),
        "capsule_sha256": capsule_sha, "returncode": {"pass": 0, "differs": 4, "crashed": 245, "timeout": None}[replay],
        "log": "replay.log", "race_log": "race.log"}]}))
    return context


def test_rocjitsu_v3_reports_a_race_only_from_a_replay_that_reproduced_the_gpu(tmp_path):
    exact = get_plugin("rocjitsu").parse(_rocjitsu_artifacts(tmp_path / "pass", replay="pass"), execution())
    assert exact.finding == FindingStatus.FOUND and exact.findings[0].kind == "lds-race"
    assert exact.metadata["replay_outputs"] == {"exact": 1, "differs": 0, "incomplete": 0}
    assert exact.metadata["unattested_races"] == []
    # The run's capture inventory: the launched code object and the module that was only loaded.
    assert exact.metadata["code_objects"] == sorted([exact.findings[0].metadata["baseline_object"], "f" * 64])
    # A replay whose outputs differ from the GPU's took another path somewhere;
    # its race is kept as a signal, not reported as a finding.
    differs = get_plugin("rocjitsu").parse(_rocjitsu_artifacts(tmp_path / "differs", replay="differs"), execution())
    assert differs.finding == FindingStatus.INCONCLUSIVE and not differs.findings
    assert "rocjitsu_v3_race_on_differing_replay" in differs.summary
    assert differs.metadata["replay_outputs"] == {"exact": 0, "differs": 1, "incomplete": 0}
    assert differs.metadata["unattested_races"] == ["launch-00 copy_kernel: lds-race wg=(0,0,0),wave=0,lane=0,lds=508,site=?"]
    # A replay that stopped before the launch completed is not evidence either way.
    crashed = get_plugin("rocjitsu").parse(_rocjitsu_artifacts(tmp_path / "crashed", replay="crashed"), execution())
    assert crashed.finding == FindingStatus.INCONCLUSIVE
    assert "rocjitsu_v3_race_on_unattested_replay" in crashed.summary
    assert crashed.execution == ExecutionStatus.COMPLETED


def test_v3_replay_and_waitcheck_timeouts_are_timeouts_when_nothing_has_a_verdict(tmp_path):
    # A replay killed at its deadline: no launch has a verdict, so the tool timed
    # out, which blocks a baseline promotion (a completed inconclusive run does not).
    timed_out = get_plugin("rocjitsu").parse(_rocjitsu_artifacts(tmp_path / "timeout", replay="timeout"),
                                             execution())
    assert timed_out.finding == FindingStatus.INCONCLUSIVE and timed_out.execution == ExecutionStatus.TIMEOUT
    assert timed_out.metadata["timed_out_launches"] == 1
    sha = "a" * 64
    context = _waitcheck_artifacts(tmp_path / "waitcheck", [""], sha=sha)
    index_path = Path(context.artifact_dir) / "v3-waitcheck" / "index.json"
    index = json.loads(index_path.read_text())
    index["entries"][0]["returncode"] = None
    index_path.write_text(json.dumps(index))
    waited = get_plugin("rocjitsu_waitcheck").parse(context, execution())
    assert waited.finding == FindingStatus.INCONCLUSIVE and waited.execution == ExecutionStatus.TIMEOUT
    # So is an inventory that timed out before any kernel was analysed.
    index["entries"] = [{"code_object": "k.hsaco",
                         "error": "inventory: Command '['waitcheck']' timed out after 300 seconds"}]
    index_path.write_text(json.dumps(index))
    listed = get_plugin("rocjitsu_waitcheck").parse(context, execution())
    assert listed.finding == FindingStatus.INCONCLUSIVE and listed.execution == ExecutionStatus.TIMEOUT
    # One kernel with a verdict: what timed out is unverified, the run completed.
    context = _waitcheck_artifacts(tmp_path / "partial", [_waitcheck_payload(sha, "k"), ""], sha=sha)
    index_path = Path(context.artifact_dir) / "v3-waitcheck" / "index.json"
    index = json.loads(index_path.read_text())
    index["entries"][1]["returncode"] = None
    index_path.write_text(json.dumps(index))
    partial = get_plugin("rocjitsu_waitcheck").parse(context, execution())
    assert partial.finding == FindingStatus.INCONCLUSIVE and partial.execution == ExecutionStatus.COMPLETED


@pytest.mark.parametrize("index, change, message", [
    (1, {"byte_offset": 4}, "argument arg1"),       # the destination pointer moved inside its allocation
    (2, {"value": 8}, "argument arg2"),             # another element count
    (1, {"kind": "value", "value": 0}, "pointer arguments"),
])
def test_rocjitsu_v3_reads_a_race_only_for_the_launch_its_triton_capsule_describes(tmp_path, index, change, message):
    context = _rocjitsu_artifacts(tmp_path, replay="pass")
    path = Path(context.artifact_dir) / "v3-rocjitsu" / "capture" / "launch-00" / "launch.json"
    record = json.loads(path.read_text())
    record["arguments"][index].update(change)
    path.write_text(json.dumps(record))
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings and message in result.summary


@pytest.mark.parametrize("change", [{"num_warps": 8}, {"warp_size": 32}, {"shared": 4096}])
def test_rocjitsu_v3_reads_a_race_only_for_its_launchs_workgroup_and_lds(tmp_path, change):
    # A capsule run with another workgroup size or LDS size can make or hide a cross-wave race.
    context = _rocjitsu_artifacts(tmp_path, replay="pass")
    path = Path(context.artifact_dir) / "v3-rocjitsu" / "capture" / "launch-00" / "launch.json"
    record = json.loads(path.read_text())
    record["metadata"].update(change)
    path.write_text(json.dumps(record))
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    assert "block or dynamic LDS" in result.summary


def test_rocjitsu_v3_counts_only_its_capsules_kernel(tmp_path):
    # A ROCm helper the replay launcher dispatched (a fill) is not the candidate's kernel.
    helper = _RACE_REPORT.replace("kernel=copy_kernel symbol=copy_kernel",
                                  "kernel=__amd_rocclr_fillBufferUnAligned symbol=__amd_rocclr_fillBufferUnAligned")
    context = _rocjitsu_artifacts(tmp_path / "helper", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(helper)
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.CLEAN and not result.findings
    assert result.metadata["other_kernel_races"]
    # A report naming no kernel cannot be attributed: alone it leaves the
    # launch unverified, beside an attributed one it erases nothing.
    unnamed = _RACE_REPORT.replace("kernel=copy_kernel symbol=copy_kernel dispatch=3 ", "")
    context = _rocjitsu_artifacts(tmp_path / "unnamed", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(unnamed)
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE and not result.findings
    assert "rocjitsu_race_not_attributed" in result.summary
    context = _rocjitsu_artifacts(tmp_path / "both", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(unnamed + _RACE_REPORT)
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.FOUND and len(result.findings) == 1
    # A report that names only a display name is resolved through the dispatch records.
    context = _rocjitsu_artifacts(tmp_path / "display", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(
        '[rocjitsu] Kernel dispatch: "copy<float>" symbol="copy_kernel"\n'
        + _RACE_REPORT.replace("kernel=copy_kernel symbol=copy_kernel", "kernel=copy<float> symbol=?"))
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.FOUND and "copy_kernel" in repr(result.findings[0])
    # A display name the dispatch records map to another symbol is that symbol's, even when it
    # spells the capsule's kernel.
    context = _rocjitsu_artifacts(tmp_path / "mapped", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(
        '[rocjitsu] Kernel dispatch: "copy_kernel" symbol="__amd_rocclr_copyBuffer"\n'
        + _RACE_REPORT.replace("symbol=copy_kernel", "symbol=?"))
    assert get_plugin("rocjitsu").parse(context, execution()).finding == FindingStatus.CLEAN
    # Also a display name with spaces.
    context = _rocjitsu_artifacts(tmp_path / "spaces", replay="pass")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text(
        '[rocjitsu] Kernel dispatch: "copy<float, int>" symbol="copy_kernel"\n'
        + _RACE_REPORT.replace("kernel=copy_kernel symbol=copy_kernel", "kernel=copy<float, int> symbol=?"))
    assert get_plugin("rocjitsu").parse(context, execution()).finding == FindingStatus.FOUND


@pytest.mark.parametrize("built, recorded, same", [
    (float("nan"), float("nan"), True),   # NaN is not equal to itself as a number, but its bytes are
    (0.0, -0.0, False),                   # equal as numbers, not as the bytes the kernel receives
    (1.5, 1.5, True),
])
def test_a_triton_scalar_is_compared_as_the_bytes_the_kernel_receives(tmp_path, built, recorded, same):
    from src.eval_tools.plugins import v3_tools

    directory = _launch_dir(tmp_path)
    path = directory / "launch.json"
    record = json.loads(path.read_text())
    record["signature"]["n"] = "fp32"
    record["arguments"][2]["value"] = built
    path.write_text(json.dumps(record))
    capsule = ReplayCapsule.load(build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"},
                                               task_id="t", image_digest="sha256:image", rocm_version="10.0.0",
                                               framework_version="3.8.0"), verify_files=True)
    record["arguments"][2]["value"] = recorded
    path.write_text(json.dumps(record))
    mismatch = v3_tools._record_mismatch(directory, json.loads(path.read_text()), capsule)
    assert (mismatch == "") is same
    assert same or "argument arg2" in mismatch


def test_rocjitsu_v3_accounts_for_every_captured_launch_and_its_own_capsule(tmp_path):
    context = _rocjitsu_artifacts(tmp_path / "missing", replay="pass")
    capture = Path(context.artifact_dir) / "v3-rocjitsu" / "capture" / "capture.json"
    manifest = json.loads(capture.read_text())
    manifest["launches"].append({**manifest["launches"][0], "directory": "launch-01"})
    capture.write_text(json.dumps(manifest))
    (capture.parent.parent / "race.log").write_text('[rocjitsu] Kernel dispatch: "copy_kernel"\n')  # no race
    missing = get_plugin("rocjitsu").parse(context, execution())
    assert missing.finding == FindingStatus.INCONCLUSIVE
    assert "launch-01: the captured launch is not in the tool's index" in missing.summary
    # The replay marker and the index name a digest; the capsule replayed must have it.
    context = _rocjitsu_artifacts(tmp_path / "other", replay="pass")
    output = Path(context.artifact_dir) / "v3-rocjitsu"
    index = json.loads((output / "index.json").read_text())
    old = index["entries"][0]["capsule_sha256"]
    index["entries"][0]["capsule_sha256"] = "0" * 64
    (output / "index.json").write_text(json.dumps(index))
    (output / "replay.log").write_text((output / "replay.log").read_text().replace(old, "0" * 64))
    other = get_plugin("rocjitsu").parse(context, execution())
    assert other.finding == FindingStatus.INCONCLUSIVE and not other.findings
    assert "not the one its index entry names" in other.summary


def test_rocjitsu_v3_is_unverified_on_a_replay_with_differing_outputs(tmp_path):
    context = _rocjitsu_artifacts(tmp_path, replay="differs")
    (Path(context.artifact_dir) / "v3-rocjitsu" / "race.log").write_text('[rocjitsu] Kernel dispatch: "copy_kernel"\n')
    result = get_plugin("rocjitsu").parse(context, execution())
    assert result.finding == FindingStatus.INCONCLUSIVE
    assert "rocjitsu_v3_replay_output_differs" in result.summary


def test_code_object_target_reads_the_elf_header():
    assert code_object_target(_hsaco(2, True)) == (4, True)
    with pytest.raises(CapsuleValidationError):
        code_object_target(b"\x00" * 64)


def test_v3_aggregate_is_partial_when_any_kernel_is_unverified():
    from src.eval_tools.plugins.base import PASS, ParseResult

    clean = ParseResult(PASS, reason_code="ok", attested=True)
    assert v3_tools.aggregate("x", [clean], []).status == PASS
    assert v3_tools.aggregate("x", [clean], ["launch-01: capsule: tensor descriptor"]).status == "inconclusive"


def test_race_config_enables_the_race_plugin_and_keeps_the_base_settings(tmp_path):
    from src.eval_tools.adapters.aka_v3_entrypoint import race_config

    base = tmp_path / "gfx950_mi350x.json"
    base.write_text(json.dumps({"arch": "gfx950", "wait_checking": "off",
                                "plugins": {"throughput": {}, "race": {"trace_context": 64}}}))
    config = race_config(base, tmp_path / "reports")
    assert config["arch"] == "gfx950" and config["wait_checking"] == "on" and config["require_all_plugins"] is True
    assert config["plugins"] == {"throughput": {}, "race": {"trace_context": 64, "lds_waw": True}}
    assert config["sinks"] == {"types": ["stderr", "file"], "dir": str(tmp_path / "reports")}


@pytest.mark.parametrize("tool,expected", [
    ("waitcheck", ["no code object"]),
    ("rocjitsu", ["no code object", "a launch was not recorded"]),
    ("volta", ["no code object", "a launch was not recorded"]),
])
def test_an_unrecorded_launch_leaves_only_the_replays_short(tmp_path, monkeypatch, tool, expected):
    from src.eval_tools.adapters import aka_v3_entrypoint

    manifest = {"language": "hip", "code_objects": [], "launches": [], "skipped": ["no code object"],
                "replay_skipped": ["a launch was not recorded"]}
    monkeypatch.setattr(aka_v3_entrypoint, "_capture", lambda args, output: (manifest, None))
    for name in ("_waitcheck", "_rocjitsu", "_volta"):
        monkeypatch.setattr(aka_v3_entrypoint, name, lambda args, output, manifest: [])
    monkeypatch.setattr("src.eval_tools.adapters.volta.describe", lambda binary, **kwargs: "volta")
    assert aka_v3_entrypoint.main([tool, "--workspace", str(tmp_path), "--role", "candidate",
                                   "--output-dir", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "index.json").read_text())["skipped"] == expected


def test_volta_verdicts_are_written_before_the_version_query(tmp_path, monkeypatch):
    from src.eval_tools.adapters import aka_v3_entrypoint

    manifest = {"language": "hip", "code_objects": [], "launches": [], "skipped": []}
    monkeypatch.setattr(aka_v3_entrypoint, "_capture", lambda args, output: (manifest, None))
    monkeypatch.setattr(aka_v3_entrypoint, "_volta", lambda args, output, manifest: [{"directory": "launch-00"}])
    index = tmp_path / "out" / "index.json"
    seen = {}

    def describe(binary, *, timeout):
        seen["entries"], seen["timeout"] = json.loads(index.read_text())["entries"], timeout
        return "volta 0.1.0"

    monkeypatch.setattr("src.eval_tools.adapters.volta.describe", describe)
    aka_v3_entrypoint.main(["volta", "--workspace", str(tmp_path), "--role", "candidate",
                            "--output-dir", str(tmp_path / "out"), "--tool-timeout", "60"])
    assert seen["entries"] == [{"directory": "launch-00"}] and seen["timeout"] <= 30
    assert json.loads(index.read_text())["volta_version"] == "volta 0.1.0"


def test_waitcheck_starts_nothing_after_the_deadline_and_records_what_it_did_not_analyse(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.eval_tools.adapters import aka_v3_entrypoint

    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "k.co").write_bytes(b"code")
    digest = hashlib.sha256(b"code").hexdigest()
    manifest = {"code_objects": [{"code_object": "k.co", "sha256": digest, "kernels": None}]}
    started = []
    monkeypatch.setattr(aka_v3_entrypoint, "_inventory", lambda *a, **k: (started.append("inventory"), [
        {"kernel_name": "a", "kernel_entry": 0}, {"kernel_name": "b", "kernel_entry": 256}])[1])
    monkeypatch.setattr(aka_v3_entrypoint, "run_bounded", lambda *a, **k: (started.append("kernel"), (0, "", ""))[1])
    args = SimpleNamespace(deadline=aka_v3_entrypoint.time.monotonic(), waitcheck="w", capi_wrapper="c",
                           python="python3", target="gfx950", kernel_timeout=900)
    (entry,) = aka_v3_entrypoint._waitcheck(args, tmp_path, manifest)
    assert started == [] and entry["error"].startswith("not analysed")
    # With the inventory listed but no time for the kernels, each kernel is recorded as not analysed.
    clock = iter([0.0])  # the inventory starts at 0 s; every later reading is past the deadline
    args.deadline = 50.0
    monkeypatch.setattr(aka_v3_entrypoint, "time", SimpleNamespace(monotonic=lambda: next(clock, 99.0)))
    entries = aka_v3_entrypoint._waitcheck(args, tmp_path, manifest)
    assert started == ["inventory"] and [item["kernel_name"] for item in entries] == ["a", "b"]
    assert all(item["error"].startswith("not analysed") for item in entries)


@pytest.mark.parametrize("tool,code_only", [("waitcheck", True), ("rocjitsu", False), ("volta", False)])
def test_only_the_waitcheck_capture_is_code_only(tmp_path, monkeypatch, tool, code_only):
    from types import SimpleNamespace

    from src.eval_tools.adapters import aka_v3_entrypoint

    environments = []
    monkeypatch.setattr(aka_v3_entrypoint, "_recorder_library", lambda *a, **k: (None, "no compiler"))
    monkeypatch.setattr(aka_v3_entrypoint, "run_bounded",
                        lambda argv, **kwargs: (environments.append(kwargs["env"]), (1, "", "stopped"))[1])
    monkeypatch.delenv("AKA_SANITIZE_CODE_ONLY", raising=False)
    args = SimpleNamespace(tool=tool, deadline=float("inf"), capture_timeout=60, python="python3",
                           role="candidate", workspace=tmp_path)
    assert aka_v3_entrypoint._capture(args, tmp_path / "out") == (None, "capture failed: stopped")
    (env,) = environments
    assert (env.get("AKA_SANITIZE_CODE_ONLY") == "1") is code_only


def test_the_recorder_build_keeps_to_a_quarter_of_the_time_left(tmp_path, monkeypatch):
    from src.eval_tools.adapters import aka_v3_entrypoint

    timeouts = []

    def run(argv, **kwargs):
        timeouts.append(kwargs["timeout"])
        raise aka_v3_entrypoint.subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(aka_v3_entrypoint.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(aka_v3_entrypoint.subprocess, "run", run)
    library, problem = aka_v3_entrypoint._recorder_library(tmp_path, aka_v3_entrypoint.time.monotonic() + 40)
    assert library is None and "timed out" in problem
    assert timeouts and all(timeout <= 10 for timeout in timeouts)
    timeouts.clear()
    library, problem = aka_v3_entrypoint._recorder_library(tmp_path, aka_v3_entrypoint.time.monotonic())
    assert library is None and timeouts == [] and "no time left" in problem


def test_a_short_tool_timeout_leaves_time_for_the_analysis(tmp_path, monkeypatch):
    from src.eval_tools.adapters import aka_v3_entrypoint

    seen = {}

    def capture(args, output):
        seen["capture"] = args.deadline - aka_v3_entrypoint.time.monotonic()
        return {"language": "hip", "code_objects": [], "launches": [], "skipped": []}, None

    monkeypatch.setattr(aka_v3_entrypoint, "_capture", capture)
    monkeypatch.setattr(aka_v3_entrypoint, "_rocjitsu", lambda args, output, manifest: [])
    aka_v3_entrypoint.main(["rocjitsu", "--workspace", str(tmp_path), "--role", "candidate",
                            "--output-dir", str(tmp_path / "out"), "--tool-timeout", "60"])
    # A 60 s timeout keeps 15 s for the index, not a fixed minute.
    assert 40 < seen["capture"] <= 45


def test_a_timed_out_helper_is_killed_with_everything_it_started(tmp_path):
    import os
    import sys
    import time

    from src.eval_tools.adapters.aka_v3_entrypoint import run_bounded

    marker = tmp_path / "grandchild.pid"
    script = ("import subprocess, sys, time; "
              f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
              f"open({str(marker)!r}, 'w').write(str(child.pid)); time.sleep(60)")
    started = time.monotonic()
    returncode, _, stderr = run_bounded([sys.executable, "-c", script], timeout=2)
    assert returncode is None and "process group was killed" in stderr and time.monotonic() - started < 30
    grandchild = int(marker.read_text())

    def alive() -> bool:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            return False
        stat = Path(f"/proc/{grandchild}/stat")  # a killed orphan nobody reaped yet is a zombie
        return not (stat.is_file() and stat.read_text().rpartition(")")[2].split()[0] == "Z")

    for _ in range(50):
        if not alive():
            break
        time.sleep(0.1)
    else:
        pytest.fail("the helper's own child outlived the timeout")


def _hip_rocjitsu_artifacts(tmp_path: Path, *, adapter: str = "hip_launch", entry_adapter: str | None = None):
    from tests.eval_tools.test_hip_launch_capture import recorded_copy_capsule

    context = v3_context(tmp_path / "workspace", "hip", "hip")
    output = Path(context.artifact_dir) / "v3-rocjitsu"
    capsule = recorded_copy_capsule(output)
    loaded = ReplayCapsule.load(capsule, verify_files=True)
    directory = capsule.parent.name
    capsule_sha = hashlib.sha256(capsule.read_bytes()).hexdigest()
    kernel = loaded.code_object.kernel_name
    (output / "capture" / "capture.json").write_text(json.dumps({
        "schema_version": 1, "code_objects": [], "skipped": [],
        "launches": [{"directory": directory, "kernel_name": kernel, "recorder": "hip_runtime",
                      "code_object": f"{directory}/kernel.co", "code_object_sha256": loaded.code_object.sha256}]}))
    (output / "replay.log").write_text("\n".join([
        f'[rocjitsu] Kernel dispatch: "copy" symbol="{kernel}"',
        f"AKA_REPLAY_CAPSULE sha256={capsule_sha} code_sha256={loaded.code_object.sha256} adapter={adapter} "
        f"arch=gfx950 kernel={kernel}", "AKA_REPLAY_RESULT pass"]) + "\n")
    (output / "race.log").write_text(
        f"RACE kernel=copy symbol={kernel} dispatch=1 type=LDS access=read reg=8 wave=1 lane=3 wg=0,0,0 "
        "conflict=unknown\n  Conflict: load into LDS at PC 0x10, wave 0.\nEND_RACE\n")
    (output / "index.json").write_text(json.dumps({"schema_version": 1, "skipped": [], "entries": [{
        "directory": directory, "kernel_name": kernel, "capsule": capsule.relative_to(output).as_posix(),
        "capsule_sha256": capsule_sha, "adapter": entry_adapter or adapter, "returncode": 0,
        "log": "replay.log", "race_log": "race.log"}]}))
    return context


def test_rocjitsu_v3_reports_a_race_in_an_attested_hip_launch_replay(tmp_path):
    found = get_plugin("rocjitsu").parse(_hip_rocjitsu_artifacts(tmp_path / "hip"), execution())
    assert found.finding == FindingStatus.FOUND
    assert found.findings[0].kind == "lds-race" and found.findings[0].locations == (
        "wg=(0,0,0),wave=1,lane=3,lds=8,against_wave=0,site=?",)
    # With no site, a baseline race on the same byte and lane may be another defect: it excuses nothing.
    from src.eval_tools.contracts import BASELINE_EXCUSABLE
    from src.eval_tools.manager import _baseline_reports_every

    assert found.findings[0].metadata[BASELINE_EXCUSABLE] is False
    assert not _baseline_reports_every(found.findings, found.findings)
    # The replay must name the adapter the capsule was built by.
    wrong = get_plugin("rocjitsu").parse(_hip_rocjitsu_artifacts(tmp_path / "wrong", adapter="triton_aot"),
                                         execution())
    assert wrong.finding == FindingStatus.INCONCLUSIVE
    mixed = get_plugin("rocjitsu").parse(
        _hip_rocjitsu_artifacts(tmp_path / "mixed", entry_adapter="triton_aot"), execution())
    assert mixed.finding == FindingStatus.INCONCLUSIVE


def test_a_triton_capsule_must_hold_each_argument_in_its_launchs_slot(tmp_path):
    from dataclasses import replace

    from src.eval_tools.plugins import v3_tools

    directory = _launch_dir(tmp_path)
    record = json.loads((directory / "launch.json").read_text())
    capsule = ReplayCapsule.load(build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"},
                                               task_id="t", image_digest="sha256:image", rocm_version="10.0.0",
                                               framework_version="3.8.0"), verify_files=True)
    assert v3_tools._record_mismatch(directory, record, capsule) == ""
    # The two pointers swapped slots but kept their names and allocations:
    # Volta and the launcher read slots in order, so this is another launch.
    first, second, *rest = capsule.abi
    swapped = replace(capsule, abi=(replace(second, index=0), replace(first, index=1), *rest))
    assert v3_tools._record_mismatch(directory, record, swapped) == \
        "the capsule's arguments are not in its launch's order"


def test_a_capsule_must_take_its_scratch_and_relocations_from_its_launch(tmp_path):
    from dataclasses import replace

    from src.eval_tools.adapters.replay_capsule import RelocationSpec, ScratchSpec
    from src.eval_tools.plugins import v3_tools

    directory = _launch_dir(tmp_path)
    record = json.loads((directory / "launch.json").read_text())
    capsule = ReplayCapsule.load(build_capsule(directory, manifest={"case": "t1", "seed": 7, "role": "candidate"},
                                               task_id="t", image_digest="sha256:image", rocm_version="10.0.0",
                                               framework_version="3.8.0"), verify_files=True)
    # The launcher allocates scratch and rewrites snapshot bytes from these fields before the dispatch.
    grown = replace(capsule, scratch=ScratchSpec(profile_bytes=4096, profile_alignment=64))
    assert v3_tools._record_mismatch(directory, record, grown) == "the capsule's scratch is not its launch's"
    first, second = capsule.allocations[:2]
    moved = replace(capsule, relocations=(RelocationSpec(first.id, 0, second.id, 0),))
    assert v3_tools._record_mismatch(directory, record, moved) == \
        "the capsule relocates memory its launch's record does not"
