# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""AgentKernelArena's evaluator for schema-v3 tasks: the seven task actions.

Run from the task workspace:

    python3 -m _aka_eval.evaluate validate-task
    python3 -m _aka_eval.evaluate {baseline|candidate} {compile|correctness|performance}
    python3 -m _aka_eval.evaluate {baseline|candidate} sanitize LANE

``sanitize`` is run by an evaluation-tool sidecar, never by the agent loop;
see sanitize.py for its lanes.

Every action prints exactly one ``ARENA_EVAL_RESULT=`` arena-eval-v1 line and
exits nonzero on failure. The framework, not this script, decides acceptance,
pairs actions with the captured manifest and computes scores. A multi-GPU task
(``distributed`` in the contract) runs correctness and performance on one process
per rank (``distributed.py``); this process prints rank 0's merged report.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
import traceback
import types
from pathlib import Path

from .contract import BASELINE_ROLES, WORKSPACE, Case, Contract, ContractError, load_contract
from .integrity import TamperError, snapshot

PREFIX = "ARENA_EVAL_RESULT="
PROTOCOL = "arena-eval-v1"
# Set by the framework for an agent's own session: the file that notes each action the agent runs.
JOURNAL_ENV = "ARENA_EVAL_JOURNAL"
TEMPLATE_MARKER = "AKA-UNIMPLEMENTED-TEMPLATE"


class ActionFailure(RuntimeError):
    def __init__(self, message: str, kind: str = "execution_error", cases: list | None = None):
        super().__init__(message)
        self.kind = kind
        self.cases = cases or []


def _report(role: str, action: str, status: str, cases: list, reason: str | None = None,
            kind: str | None = None, metadata: dict | None = None) -> dict:
    report = {"protocol": PROTOCOL, "role": role, "action": action, "status": status, "cases": cases}
    if reason:
        report["reason"] = reason[:4000]
    if kind and status == "FAIL":
        report["failure_kind"] = kind
    if metadata:
        report["metadata"] = metadata
    return report


def _device():
    import torch

    if not torch.cuda.is_available():
        raise ActionFailure("A GPU is required: torch.cuda.is_available() is false", "environment")
    return torch.device("cuda", torch.cuda.current_device())


def _synchronize() -> None:
    import torch

    torch.cuda.synchronize()


def candidate_state(contract: Contract) -> str:
    entry = WORKSPACE / contract.candidate.entry_file
    if not entry.is_file() or not entry.read_text(encoding="utf-8", errors="replace").strip():
        return "unimplemented"
    return "unimplemented" if TEMPLATE_MARKER in entry.read_text(encoding="utf-8", errors="replace") else "implemented"


def validate_task(contract: Contract) -> dict:
    from . import values

    for entry in (contract.reference, contract.generator, contract.layout):
        if entry is not None:
            values.workspace_path(entry["file"])
    values.workspace_path(contract.baseline.entry_file)
    if contract.pytorch_baseline is not None:
        values.workspace_path(contract.pytorch_baseline.entry_file)
    for name in contract.checked_tensors:
        values.decode_function(contract, name)  # a declared decode hook resolves in the task and is callable
    rows = []
    for case in contract.cases:
        row = case.identity()
        row.update(status="PASS", checks=list(case.checks))
        rows.append(row)
    state = candidate_state(contract)
    smoke = []
    try:
        import torch

        if torch.cuda.is_available():
            if contract.distributed is not None and torch.cuda.device_count() < contract.world_size:
                raise ActionFailure(f"This task runs on {contract.world_size} GPUs, but the worker sees "
                                    f"{torch.cuda.device_count()}; run it with resources.gpu_groups of that size",
                                    "environment")
            device = torch.device("cuda", torch.cuda.current_device())
            for case in (contract.cases[0], contract.cases[-1]):
                inputs = values.make_inputs(contract, case, case.seeds[0], device)
                references = values.reference_outputs(contract, inputs.logical)
                if contract.distributed is not None:
                    # Every rank's shard and expected outputs, in this one process and without kernels.
                    values.check_rank_views(contract, case, inputs.logical, references, device)
                del inputs, references
                smoke.append(case.case_id)
    except (ContractError, RuntimeError, TypeError, ValueError) as exc:
        raise ActionFailure(f"Task inputs or reference failed: {type(exc).__name__}: {exc}", "task_error")
    metadata = {"candidate_state": state, "target_language": contract.candidate.language,
                "baseline_language": contract.baseline.language, "smoke_cases": smoke}
    if contract.distributed is not None:
        metadata["world_size"] = contract.world_size
    return _report("task", "validate-task", "PASS", rows, metadata=metadata)


def _load(contract: Contract, role: str, *, audit: bool, integrity=None):
    from . import audit as policy
    from .loader import implementation_sources, load_implementation

    implementation = contract.implementation(role)
    sources = implementation_sources(implementation)
    evidence = {"language": implementation.language, "files": sorted(sources)}
    if implementation.language == "asm":
        from . import asm

        built = len(asm.build_evidence()["files"])
    if audit:
        entry = Path(implementation.entry_file).relative_to(implementation.root).as_posix()
        if implementation.language == "hip":
            evidence.update(policy.audit_hip_sources(sources, entry))
        else:
            evidence.update(policy.audit_python_sources(sources, implementation.language))
        with policy.preparation_only(f"{role} import"):
            loaded = load_implementation(contract, role)
    else:
        loaded = load_implementation(contract, role)
    if integrity is not None:
        integrity(f"{role} import")
    call = policy.audited_call(loaded.call, language=implementation.language, package=loaded.package,
                               role=role, enforce=audit, integrity=integrity)
    evidence["package"] = loaded.package
    if implementation.language == "asm":
        build = asm.build_evidence()
        evidence["asm_build"] = {**build, "files": build["files"][built:]}
    if loaded.hip_op:
        evidence["hip_op"] = loaded.hip_op
    if loaded.library:
        evidence["library"] = loaded.library
    return call, evidence


def _policy_enforced(role: str) -> bool:
    # The target-language policy applies to every candidate invocation, in both
    # phases; the task-provided baseline is the trusted comparison point.
    return role == "candidate"


def _integrity(role: str):
    """A check of the evaluator's bindings, snapshotted before candidate code imports."""
    return snapshot(__package__) if _policy_enforced(role) else None


def compile_action(contract: Contract, role: str) -> dict:
    from .audit import PolicyError
    from .loader import BuildError

    if role == "candidate" and candidate_state(contract) == "unimplemented":
        raise ActionFailure("The candidate is still the unimplemented template", "unimplemented")
    try:
        if contract.implementation(role).language == "hip" or role == "candidate":
            _device()
        _, evidence = _load(contract, role, audit=_policy_enforced(role), integrity=_integrity(role))
        metadata = {"implementation": evidence}
        if role == "baseline" and contract.pytorch_baseline is not None:
            _, secondary, failure = _load_pytorch_baseline(contract)
            metadata["pytorch_baseline"] = secondary if failure is None else {"failure": failure}
    except PolicyError as exc:
        raise ActionFailure(str(exc), "policy_violation")
    except BuildError as exc:
        raise ActionFailure(str(exc), "compile_error")
    return _report(role, "compile", "PASS", [], metadata=metadata)


def _bound(contract: Contract, name: str) -> dict:
    return contract.compare[name]


def _dtype_name(tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _compared(contract: Contract, name: str, actual, reference, baseline=None):
    """(actual, reference, baseline, rounding): the tensors the bound of ``name`` compares.

    A ``decode`` hook maps the written, reference and baseline tensors of a packed output to their values
    with the same task function; ``rounding`` then names the declared ``precision`` (default: the decoded
    dtype) for ``compare_tensor``.
    """
    from . import values

    hook = _bound(contract, name).get("decode")
    if hook is None:
        return actual, reference, baseline, {"dtype_name": _dtype_name(actual)}
    if reference.dtype != actual.dtype:
        raise ContractError(f"The reference must return {name} packed as {_dtype_name(actual)} "
                            "for its decode hook")
    actual, reference, baseline = (None if tensor is None else values.decode_values(contract, name, tensor)
                                   for tensor in (actual, reference, baseline))
    return actual, reference, baseline, {"dtype_name": hook.get("precision") or _dtype_name(actual),
                                         "decoded": True}


def _check(contract: Contract, role: str, written: dict, expected: dict, baseline: dict | None) -> tuple[bool, dict]:
    """Compare every written tensor; the baseline roles apply the baseline sanity rule."""
    from .compare import compare_tensor, sqnr_db

    metrics, passed = {}, True
    for name in contract.checked_tensors:
        declaration = _bound(contract, name)
        actual, reference, base, rounding = _compared(contract, name, written[name], expected[name],
                                                      None if baseline is None else baseline.get(name))
        if role in BASELINE_ROLES and declaration.get("bound", "baseline_relative") == "baseline_relative":
            result = compare_tensor({"bound": "output_rounding", "max_violation_fraction": 1.0},
                                    actual, reference, **rounding)
            sqnr = sqnr_db(actual, reference.to(actual.dtype)) if actual.dtype.is_floating_point else math.inf
            minimum = float(declaration.get("baseline_min_sqnr_db", 25.0))
            ok = result.nonfinite_mismatches == 0 and sqnr >= minimum
            metrics[name] = {"bound": "baseline_sanity", "passed": ok, "sqnr_db": sqnr if math.isfinite(sqnr) else 1e300,
                             "minimum_sqnr_db": minimum, "nonfinite_mismatches": result.nonfinite_mismatches}
        else:
            result = compare_tensor(declaration, actual, reference, baseline=base,
                                    element_order=contract.element_order, **rounding)
            ok = result.passed
            metrics[name] = result.to_mapping()
        passed &= ok
    return passed, metrics


def call_once(call, kernel: dict, outputs: dict, case: Case, rank=None) -> None:
    """One complete operator call. A multi-GPU call starts on no rank before every rank finished its
    previous call and zeroed its symmetric buffer, and it receives the reserved inputs."""
    if rank is None:
        call(**kernel, **outputs)
        _synchronize()
        return
    rank.before_call()
    call(**kernel, **outputs, **rank.call_inputs(case))
    rank.after_call()


class _CaseData:
    """Inputs and expected values of one case for its two seeds.

    With a rank context (multi-GPU tasks) the kernel inputs are that rank's shard, the expected
    values that rank's part of the logical reference, and the baseline outputs that rank's own.
    """

    def __init__(self, contract: Contract, case: Case, device, baseline_call, need_baseline: bool, rank=None):
        from . import values

        index = None if rank is None else rank.rank
        self.inputs = [values.make_inputs(contract, case, seed, device, rank=index) for seed in case.seeds[:2]]
        if rank is not None:
            for seed, item in zip(case.seeds, self.inputs):
                rank.agree(values.logical_fingerprint(item.logical), f"the logical inputs of case {case.case_id} "
                           f"(seed {seed})")
        self.references = [values.reference_outputs(contract, item.logical) for item in self.inputs]
        if rank is not None:
            self.references = [values.expected_outputs(contract, case, item, rank.rank) for item in self.references]
        self.baselines = None
        if need_baseline:
            self.baselines = []
            for item in self.inputs:
                kernel = values.clone_inputs(item.kernel)
                outputs = values.allocate_outputs(contract, case, device)
                values.poison(outputs, 7)
                call_once(baseline_call, kernel, outputs, case, rank)
                self.baselines.append({name: tensor.clone() for name, tensor in
                                       values.checked_values(contract, kernel, outputs).items()})


def _invoke_and_check(contract: Contract, role: str, call, case: Case, data: _CaseData, device, rank=None) -> dict:
    from . import values

    working = values.clone_inputs(data.inputs[0].kernel)
    outputs = values.allocate_outputs(contract, case, device)
    read_only = [name for name, d in contract.inputs.items() if d["kind"] == "tensor" and name not in contract.mutable]
    calls = []
    passed = True
    for index in range(2):
        if index:
            values.copy_into(working, data.inputs[index].kernel)
        values.poison(outputs, 11 + index)
        before = values.snapshot(working, read_only)
        if rank is None:
            _synchronize()
            call(**working, **outputs)
            _synchronize()
        else:
            call_once(call, working, outputs, case, rank)
        changed = values.changed_inputs(before, working)
        if rank is not None and not rank.peers_intact():
            changed.append("peers")
        written = values.checked_values(contract, working, outputs)
        ok, metrics = _check(contract, role, written, data.references[index],
                             None if data.baselines is None else data.baselines[index])
        record = {"seed": case.seeds[index], "outputs": metrics}
        if rank is not None and contract.ranks_agree:
            # Rank 0 compares these digests across ranks: equal digests are bitwise-equal outputs.
            record["ranks_agree"] = {name: values.tensor_digest(written[name]) for name in contract.ranks_agree}
        if changed:
            record["modified_inputs"] = changed
            ok = False
        passed &= ok
        calls.append(record)
    return {"passed": passed, "calls": calls}


def _role_calls(contract: Contract, role: str):
    """The role's audited call and, when its bound needs it, the baseline's."""
    from . import values
    from .audit import PolicyError
    from .loader import BuildError

    if role == "candidate" and candidate_state(contract) == "unimplemented":
        raise ActionFailure("The candidate is still the unimplemented template", "unimplemented")
    need_baseline = role == "candidate" and any(
        _bound(contract, n).get("bound", "baseline_relative") == "baseline_relative" for n in contract.checked_tensors)
    try:
        # Reference and baseline modules load before candidate code imports, and so do decode hooks.
        baseline_call = _load(contract, "baseline", audit=False)[0] if (role == "baseline" or need_baseline) else None
        for name in contract.checked_tensors:
            values.decode_function(contract, name)
        check = _integrity(role)
        call = baseline_call if role == "baseline" else _load(contract, "candidate", audit=True,
                                                              integrity=check)[0]
    except PolicyError as exc:
        raise ActionFailure(str(exc), "policy_violation")
    except BuildError as exc:
        raise ActionFailure(str(exc), "compile_error")
    return call, baseline_call, need_baseline, check


def _load_pytorch_baseline(contract: Contract) -> tuple:
    """(call, evidence, failure) of the PyTorch baseline. It never sets the score, so a load failure is
    recorded as ``failure`` ({failure_kind, error}) instead of failing the baseline's action."""
    from .audit import PolicyError
    from .loader import BuildError

    try:
        call, evidence = _load(contract, "pytorch_baseline", audit=False)
        return call, evidence, None
    except PolicyError as exc:
        kind, error = "policy_violation", str(exc)
    except BuildError as exc:
        kind, error = "compile_error", str(exc)
    except Exception as exc:  # noqa: BLE001 - recorded; the baseline's own result stands
        kind, error = "execution_error", f"{type(exc).__name__}: {exc}"
    return None, None, {"failure_kind": kind, "error": error[:2000]}


def _pytorch_baseline_call(contract: Contract, role: str):
    """(call, failure): the PyTorch baseline's call, which the baseline role's correctness and performance
    actions check and time beside the baseline (single-GPU tasks only; see Contract), or the record of why
    it could not load; (None, None) for every other role and task."""
    if role != "baseline" or contract.pytorch_baseline is None:
        return None, None
    call, _, failure = _load_pytorch_baseline(contract)
    return call, failure


def check_cases(contract: Contract, role: str, call, baseline_call, need_baseline: bool, device,
                cases=None, rank=None, secondary=None) -> tuple[list, list, set]:
    """Run and check each case; a crash in one case is that case's failure (on one GPU).

    ``secondary`` is the PyTorch baseline's call, or its load failure ({failure_kind, error}): the baseline
    role also checks it on each case's inputs, with the baseline sanity rule, and records the result under
    ``metrics.pytorch_baseline``. It never sets the score, so its failure leaves the case's status alone.
    """
    rows, failures, kinds = [], [], set()
    for case in contract.cases if cases is None else cases:
        row = case.identity()
        try:
            data = _CaseData(contract, case, device, baseline_call, need_baseline, rank)
            result = _invoke_and_check(contract, role, call, case, data, device, rank)
            row["metrics"] = {"calls": result["calls"]}
            if secondary is not None:
                row["metrics"]["pytorch_baseline"] = _check_pytorch_baseline(contract, secondary, case, data,
                                                                             device)
            if result["passed"]:
                row["status"] = "PASS"
            else:
                row["status"] = "FAIL"
                modified = any(c.get("modified_inputs") for c in result["calls"])
                row["failure_kind"] = "input_mutation" if modified else "numerical_mismatch"
        except Exception as exc:  # A crash in one case is that case's failure; a TamperError is not an Exception.
            if rank is not None:
                raise  # a peer may be waiting on the device for this rank's call: fail every rank
            from .audit import LaunchPolicyError

            row.update(status="FAIL", failure_kind="policy_violation" if isinstance(exc, LaunchPolicyError)
                       else "execution_error", metadata={"error": f"{type(exc).__name__}: {exc}"[:2000]})
        if row["status"] == "FAIL":
            failures.append(row["test_case_id"])
            kinds.add(row["failure_kind"])
        rows.append(row)
    return rows, failures, kinds


def _check_pytorch_baseline(contract: Contract, secondary, case, data, device) -> dict:
    """The PyTorch baseline's check on one case: {passed, calls} or {passed: False, failure_kind, error}."""
    if isinstance(secondary, dict):
        return {"passed": False, **secondary}
    try:
        extra = _invoke_and_check(contract, "pytorch_baseline", secondary, case, data, device)
    except Exception as exc:  # noqa: BLE001 - recorded; the baseline's own result stands
        return {"passed": False, "failure_kind": "execution_error", "error": f"{type(exc).__name__}: {exc}"[:2000]}
    record = {"passed": extra["passed"], "calls": extra["calls"]}
    if not extra["passed"]:
        modified = any(c.get("modified_inputs") for c in extra["calls"])
        record["failure_kind"] = "input_mutation" if modified else "numerical_mismatch"
    return record


def correctness_action(contract: Contract, role: str, rank=None) -> dict:
    device = _device() if rank is None else rank.device
    call, baseline_call, need_baseline, check = _role_calls(contract, role)
    secondary, failure = _pytorch_baseline_call(contract, role)
    rows, failures, _kinds = check_cases(contract, role, call, baseline_call, need_baseline, device, rank=rank,
                                         secondary=failure or secondary)
    if check is not None and not failures:
        check("correctness")
    return correctness_report(role, rows)


def correctness_report(role: str, rows: list) -> dict:
    failures, kinds = [], set()
    for row in rows:
        if row["status"] == "FAIL":
            failures.append(row["test_case_id"])
            kinds.add(row["failure_kind"])
    if failures:
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        if kind == "mixed":
            kind = "numerical_mismatch" if kinds <= {"numerical_mismatch"} else "execution_error"
        return _report(role, "correctness", "FAIL", rows, f"{len(failures)} case(s) failed: {failures[:8]}", kind)
    return _report(role, "correctness", "PASS", rows)


_FLUSH = None


def _cache_flush(nbytes: int):
    global _FLUSH
    from ._aka_benchmark import ReadOnlyCacheFlush

    if _FLUSH is None or _FLUSH.nbytes != nbytes:
        _FLUSH = ReadOnlyCacheFlush(nbytes)
    return _FLUSH


# The single-call cold-cache median is kept as metadata for continuity with
# earlier results; it is not scored, so a few samples suffice.
SINGLE_CALL_SAMPLES = 10


def _single_call_cold(contract: Contract, role: str, call, inputs: list, references: list, baselines: list | None,
                      working: dict, outputs: dict, flush, check, *, repetition: int = SINGLE_CALL_SAMPLES,
                      warmup: int | None = None, salt: int = 100) -> tuple[list[float], dict, list]:
    """Single-call cold-cache samples over the given draws: one call per replay, checked after every sample.

    Samples cycle through ``inputs`` (kernel inputs of each draw), so with a
    repetition that is a multiple of their number every draw gets the same
    number of samples; ``metadata["sample_draws"]`` records each sample's draw.
    """
    from . import values
    from ._aka_benchmark import TimedRun, benchmark_cuda_graph_cold_cache_samples

    timing = contract.timing
    state = {"prepared": 0, "current": 0, "checked": 0, "failed": [], "draws": []}

    def prepare() -> None:
        index = state["prepared"] % len(inputs)
        values.copy_into(working, inputs[index])
        values.poison(outputs, salt + state["prepared"])
        state["current"] = index
        state["prepared"] += 1

    def after_sample(_outputs) -> None:
        # First, before the sample is used: candidate code ran while it was measured.
        if check is not None:
            check("a timing sample")
        index = state["current"]
        ok, metrics = _check(contract, role, values.checked_values(contract, working, outputs),
                             references[index], None if baselines is None else baselines[index])
        state["checked"] += 1
        state["draws"].append(index)
        if not ok and len(state["failed"]) < 3:
            state["failed"].append({"sample": state["checked"], "draw": index, "outputs": metrics})

    timed = TimedRun()
    timed.after_sample = after_sample
    samples, metadata = benchmark_cuda_graph_cold_cache_samples(
        lambda: call(**working, **outputs), cache_flush=flush,
        warmup=int(timing.get("warmup", 10)) if warmup is None else warmup, repetition=repetition,
        prepare_fn=prepare, timed_run=timed)
    if check is not None:
        check("timing")
    return samples, dict(metadata, checked_samples=state["checked"], sample_draws=state["draws"]), state["failed"]


def _per_draw_mean(samples: list[float], draws: list[int]) -> float:
    """The mean over draws of each draw's median sample: what one amortized sample averages."""
    by_draw: dict[int, list[float]] = {}
    for sample, draw in zip(samples, draws):
        by_draw.setdefault(draw, []).append(sample)
    return statistics.fmean(statistics.median(values) for values in by_draw.values())


def draw_seed(case: Case, index: int) -> int:
    """The seed of the amortized measurement's draw ``index``, derived from the case's framework seeds.

    A SplitMix64 step in integer arithmetic only, so candidate code that runs in
    this process has no library function to replace. The draws differ from the
    two correctness seeds, which warm the operator up and time the single-call
    samples, and from each other.
    """
    mask = (1 << 64) - 1
    value = (case.seeds[0] << 32 | case.seeds[1]) + (index + 1) * 0x9E3779B97F4A7C15 & mask
    value = (value ^ value >> 30) * 0xBF58476D1CE4E5B9 & mask
    value = (value ^ value >> 27) * 0x94D049BB133111EB & mask
    return (value ^ value >> 31) & 0x7FFFFFFF


def _draw(contract: Contract, case: Case, index: int, device) -> tuple[dict, dict]:
    """Kernel inputs and reference outputs of amortized draw ``index``."""
    from . import values

    drawn = values.make_inputs(contract, case, draw_seed(case, index), device)
    return drawn.kernel, values.reference_outputs(contract, drawn.logical)


def _baseline_outputs(contract: Contract, case: Case, baseline_call, inputs: dict, device) -> dict:
    from . import values

    kernel = values.clone_inputs(inputs)
    outputs = values.allocate_outputs(contract, case, device)
    values.poison(outputs, 7)
    baseline_call(**kernel, **outputs)
    _synchronize()
    return {name: tensor.clone() for name, tensor in values.checked_values(contract, kernel, outputs).items()}


def _same_bytes(first: dict, second: dict) -> bool:
    import torch

    from . import values

    return all(torch.equal(values.tensor_bytes(first[name]), values.tensor_bytes(second[name])) for name in first)


def _secret_permutation(count: int) -> list[int]:
    """A fresh uniformly random order of ``range(count)`` from the operating system's entropy.

    It is drawn after the candidate's last Python call of the measurement and is
    held only in local variables, so candidate code can neither predict nor read it.
    """
    order = list(range(count))
    for index in range(count - 1, 0, -1):
        # Rejection sampling over 32-bit draws: no modulo bias.
        limit = (1 << 32) - (1 << 32) % (index + 1)
        while True:
            value = int.from_bytes(os.urandom(4), "little")
            if value < limit:
                break
        other = value % (index + 1)
        order[index], order[other] = order[other], order[index]
    return order


def _amortized_cold(contract: Contract, role: str, call, case: Case, data: _CaseData, working: dict,
                    outputs: dict, flush, check, device, baseline_call, *,
                    draw_baselines: bool | None = None) -> tuple[list[float], dict, list]:
    """Amortized cold-cache samples with every call's results checked.

    ``data`` supplies the correctness draws' kernel inputs for the warm-up.
    ``draw_baselines`` says whether the draws need baseline outputs (a candidate
    under a baseline-relative bound); without it, ``data.baselines`` decides.

    The candidate's Python runs once per captured call, so it could count the
    calls: with one shared output buffer it could work on the last call only;
    with repeated inputs a call could copy an earlier call's result; and with a
    fixed draw per graph a call could keep device state, compute in the first
    sample and restore a stored result in every later one. So the case has K
    distinct draws (each with its own reference and, where the bound needs it,
    baseline outputs), every call writes its own outputs and mutable inputs,
    and before every sample a secret random permutation assigns the draws to the
    calls: the draws are copied into the calls' input buffers outside both Event
    spans. Every call is checked after every sample against its draw of that
    sample: fully the first time a draw is checked, then by bitwise equality
    with that draw's first checked result (a difference is checked fully again).
    """
    import torch

    from . import values
    from ._aka_benchmark import (TimedRun, amortized_calls_per_replay,
                                 benchmark_cuda_graph_cold_cache_amortized_samples)

    timing = contract.timing
    mutable = {name: working[name] for name in contract.mutable}
    first_inputs, first_reference = _draw(contract, case, 0, device)
    checked_bytes = values.nbytes(outputs) + values.nbytes(mutable)
    # One call holds its draw, the copy of a draw staged into its input buffers, its
    # reference, its output and mutable-input buffers, the first checked copy of its draw's
    # results, the baseline's outputs and a poison pattern of each output that is not
    # NaN-filled. Baseline outputs count in both roles, so K never depends on the role.
    per_call = (2 * values.nbytes(first_inputs) + values.nbytes(first_reference) + 3 * checked_bytes
                + values.nbytes({name: tensor for name, tensor in outputs.items() if not values.nan_poisoned(tensor)}))
    count = amortized_calls_per_replay(per_call)
    # The references and baseline outputs of the draws wait in host memory and come to the
    # device only for a full check: a high-precision reference is often the largest buffer
    # of a call, and a full check needs room for its own float64 temporaries. (K still
    # counts them as device memory above, so it stays a function of the case's sizes.)
    draws, references = [first_inputs], [_to_host(first_reference)]
    del first_reference
    for index in range(1, count):
        inputs, reference = _draw(contract, case, index, device)
        draws.append(inputs)
        references.append(_to_host(reference))
        del reference
    baselines = None
    if data.baselines is not None if draw_baselines is None else draw_baselines:
        baselines = [_to_host(_baseline_outputs(contract, case, baseline_call, inputs, device)) for inputs in draws]
    references = _OnDevice(references, device)
    baselines = None if baselines is None else _OnDevice(baselines, device)
    # Distinct poison per call, precomputed: generators cannot be created under capture.
    patterns = [values.poison_pattern(outputs, 1000 + index) for index in range(count)]
    # Call i reads its read-only inputs from staged[i] and works on its own copy of the
    # mutable ones, which its preparation restores from staged[i].
    staged = [values.clone_inputs(first_inputs) for _ in range(count)]
    inputs = [{**staged[index], **{name: torch.empty_like(tensor) for name, tensor in mutable.items()}}
              for index in range(count)]
    written = [{name: torch.empty_like(tensor) for name, tensor in outputs.items()} for _ in range(count)]
    # Return what drawing the inputs and computing the references and baseline outputs
    # left cached, so that the graphs' pool does not have to fit beside it.
    _release_device_memory()
    assigned: list[int] = []        # the draw of each call in the current sample; empty until timing starts
    verified: list[dict | None] = [None] * count
    state = {"checked": 0, "full_checks": 0, "failed": []}

    def stage() -> None:
        assigned[:] = _secret_permutation(count)
        for index, draw in enumerate(assigned):
            values.copy_into(staged[index], draws[draw])

    def prepare(index: int) -> None:
        for name in mutable:
            inputs[index][name].copy_(staged[index][name])
        values.apply_poison(written[index], patterns[index])

    def warm(index: int) -> None:
        # Warm-up uses the correctness draws and the single-call buffers, never a timed draw.
        values.copy_into(working, data.inputs[index % 2].kernel)
        values.poison(outputs, 50 + index)
        call(**working, **outputs)

    def check_call(index: int, *, full: bool) -> tuple[bool, dict]:
        draw = assigned[index]
        result = values.checked_values(contract, inputs[index], written[index])
        if not full and verified[draw] is not None and _same_bytes(verified[draw], result):
            return True, {}
        state["full_checks"] += 1
        ok, metrics = _check(contract, role, result, references[draw],
                             None if baselines is None else baselines[draw])
        if ok and verified[draw] is None and not full:
            verified[draw] = {name: tensor.clone() for name, tensor in result.items()}
        return ok, metrics

    def after_sample(_outputs) -> None:
        if check is not None:
            check("a timing sample")
        state["checked"] += 1
        for index in range(count):
            ok, metrics = check_call(index, full=False)
            if not ok and len(state["failed"]) < 3:
                state["failed"].append({"sample": state["checked"], "call": index, "draw": assigned[index],
                                        "outputs": metrics})

    timed = TimedRun()
    timed.after_sample = after_sample
    samples, metadata = benchmark_cuda_graph_cold_cache_amortized_samples(
        [lambda index=index: call(**inputs[index], **written[index]) for index in range(count)],
        cache_flush=flush, prepare_fn=prepare, warmup_fn=warm, stage_fn=stage,
        warmup=int(timing.get("warmup", 10)), repetition=int(timing.get("repetition", 100)),
        timed_run=timed)
    if check is not None:
        check("timing")
    # Control: the helper ended with a reference replay, which never runs the
    # operator. Checks that accept those buffers cannot show that each call did
    # its work, so a candidate is not scored on them.
    undetected = sum(check_call(index, full=True)[0] for index in range(count))
    metadata = dict(metadata, checked_samples=state["checked"], checked_calls=state["checked"] * count,
                    full_checks=state["full_checks"], benchmark_call_buffer_bytes=per_call,
                    benchmark_draw_assignment="secret_permutation_per_sample",
                    reference_control_undetected_calls=undetected)
    failed = state["failed"]
    if undetected and role == "candidate":
        failed = failed + [{"control": f"{undetected} of {count} calls without the operator passed the "
                                       "output checks; per-call work cannot be verified"}]
    if not failed:
        # Single-call samples on these same draws, every draw equally often, for the
        # consistency bound (performance_action). The correctness draws are no reference
        # for it: when the work depends on the inputs (ragged sequence splits, routing,
        # top-k), an honest operator takes different times on different draws. They run
        # after the amortized samples, so the timed draws stay unseen until those.
        # At least three samples of every draw: a per-draw median then ignores one slow sample,
        # which a single sample per draw would carry into the mean.
        repetition = -(-max(SINGLE_CALL_SAMPLES, TIMED_DRAW_SAMPLES_PER_DRAW * count) // count) * count
        same, same_metadata, same_failed = _single_call_cold(contract, role, call, draws, references, baselines,
                                                             working, outputs, flush, check, repetition=repetition,
                                                             warmup=2, salt=2000)
        failed = [dict(failure, stage="single-call samples on the timed draws") for failure in same_failed]
        reference = _per_draw_mean(same, same_metadata["sample_draws"])
        metadata.update(single_call_timed_draws_ms=reference, single_call_timed_draws_samples=len(same))
        if not failed and not _consistent(statistics.median(samples), reference):
            # One re-measurement before the case fails the consistency bound. A slowdown
            # of the whole reference stage (on MI355X, references of 25 and 99 us where
            # three other runs of the same case measured 14 and 66 us) raises the bound
            # above an honest amortized time. The lower reference decides, so a case fails
            # only when its amortized median is below the bound for both.
            again, again_metadata, again_failed = _single_call_cold(
                contract, role, call, draws, references, baselines, working, outputs, flush, check,
                repetition=repetition, warmup=2, salt=3000)
            failed = [dict(failure, stage="single-call re-measurement on the timed draws")
                      for failure in again_failed]
            retry = _per_draw_mean(again, again_metadata["sample_draws"])
            metadata.update(single_call_timed_draws_ms=min(reference, retry),
                            single_call_timed_draws_first_ms=reference,
                            single_call_timed_draws_retry_ms=retry,
                            single_call_timed_draws_samples=len(same) + len(again))
    return samples, metadata, failed


TIMED_DRAW_SAMPLES_PER_DRAW = 3


def _to_host(tensors: dict) -> dict:
    return {name: value.to("cpu") if hasattr(value, "to") else value for name, value in tensors.items()}


class _OnDevice:
    """Host-held per-draw tensors, copied to the device on each access (for a full check only)."""

    def __init__(self, items: list, device) -> None:
        self._items = items
        self._device = device

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict:
        return {name: value.to(self._device) if hasattr(value, "to") else value
                for name, value in self._items[index].items()}


def _release_device_memory() -> None:
    """Free unreferenced tensors and return the allocator's cached blocks; never inside timing."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# A per-call time far below the same operator's single-call time on the same
# draws cannot come from removing the replay's fixed cost (about 7 us on
# MI355X) and the noise of either measurement: it means the timed calls did
# less than the single-call samples. Honest cases sit within a few us (short)
# or a few percent (long) of that single-call time.
CONSISTENCY_RATIO = 0.8
CONSISTENCY_SLACK_MS = 0.010


def _consistent(amortized_ms: float, single_ms: float) -> bool:
    return amortized_ms >= CONSISTENCY_RATIO * single_ms - CONSISTENCY_SLACK_MS


def _rank_performance_action(contract: Contract, role: str, rank) -> dict:
    """One rank of a multi-GPU task: single-call cold-cache timing synchronized across the ranks
    (``rank.platform.benchmark``). The amortized method is single-GPU only."""
    from . import values
    from ._aka_benchmark import TimedRun, benchmark_cuda_graph_cold_cache_samples

    device = _device() if rank is None else rank.device
    call, baseline_call, need_baseline, check = _role_calls(contract, role)
    timing = contract.timing
    nbytes = int(timing.get("cache_flush_bytes", 1 << 30))
    flush = _cache_flush(nbytes) if rank is None else rank.platform.cache_flush(nbytes)
    rows = []
    for case in contract.cases:
        if "performance" not in case.checks:
            continue
        row = case.identity()
        try:
            data = _CaseData(contract, case, device, baseline_call, need_baseline, rank)
            working = values.clone_inputs(data.inputs[0].kernel)
            outputs = values.allocate_outputs(contract, case, device)
            state = {"prepared": 0, "current": 0, "checked": 0, "failed": []}

            def prepare() -> None:
                index = state["prepared"] % 2
                values.copy_into(working, data.inputs[index].kernel)
                values.poison(outputs, 100 + state["prepared"])
                if rank is not None:
                    rank.reset()  # zero the symmetric buffer; the benchmark barriers before release
                state["current"] = index
                state["prepared"] += 1

            def after_sample(_outputs) -> None:
                # First, before the sample is used: candidate code ran while it was measured.
                if check is not None:
                    check("a timing sample")
                index = state["current"]
                ok, metrics = _check(contract, role, values.checked_values(contract, working, outputs),
                                     data.references[index],
                                     None if data.baselines is None else data.baselines[index])
                state["checked"] += 1
                if not ok and len(state["failed"]) < 3:
                    state["failed"].append({"sample": state["checked"], "outputs": metrics})

            warmup, repetition = int(timing.get("warmup", 10)), int(timing.get("repetition", 100))
            if rank is None:
                timed = TimedRun()
                timed.after_sample = after_sample
                samples, metadata = benchmark_cuda_graph_cold_cache_samples(
                    lambda: call(**working, **outputs), cache_flush=flush,
                    warmup=warmup, repetition=repetition,
                    prepare_fn=prepare, timed_run=timed)
            else:
                reserved = rank.call_inputs(case)
                samples, metadata = rank.platform.benchmark(
                    lambda: call(**working, **outputs, **reserved), cache_flush=flush, comm=rank.comm,
                    warmup=warmup, repetition=repetition, prepare_fn=prepare, after_sample=after_sample)
            if check is not None:
                check("timing")
            if state["failed"]:
                row.update(status="FAIL", failure_kind="numerical_mismatch",
                           metadata={"measured_output_failures": state["failed"]})
            else:
                metadata = dict(metadata)
                metadata.update(checked_samples=state["checked"], samples_min_ms=min(samples),
                                samples_max_ms=max(samples), samples_count=len(samples))
                row.update(status="PASS", execution_time_ms=statistics.median(samples),
                           benchmark_method=metadata["benchmark_method"], metadata=metadata)
        except Exception as exc:
            if rank is not None:
                raise  # every rank fails together
            row.update(status="FAIL", failure_kind="execution_error",
                       metadata={"error": f"{type(exc).__name__}: {exc}"[:2000]})
        rows.append(row)
    return performance_report(role, rows)



def _timed_case(contract: Contract, role: str, call, case: Case, device, flush, check, baseline_call,
                need_baseline: bool) -> dict:
    """One implementation's single-GPU timing of one case: the row's status, time and metadata.

    Single-call cold-cache samples on the correctness draws, then amortized cold-cache samples on
    the case's timed draws and the consistency bound between them; every measured output is checked.
    """
    from . import values

    data = _CaseData(contract, case, device, baseline_call, need_baseline)
    working = values.clone_inputs(data.inputs[0].kernel)
    outputs = values.allocate_outputs(contract, case, device)
    single, single_metadata, failed = _single_call_cold(
        contract, role, call, [item.kernel for item in data.inputs], data.references, data.baselines,
        working, outputs, flush, check)
    if not failed:
        # The correctness draws' references and baseline outputs are done with; the
        # amortized stage warms up on their kernel inputs only.
        draw_baselines = data.baselines is not None
        data.references = data.baselines = None
        data.inputs = [types.SimpleNamespace(kernel=item.kernel) for item in data.inputs]
        _release_device_memory()
        samples, metadata, failed = _amortized_cold(contract, role, call, case, data, working, outputs,
                                                    flush, check, device, baseline_call,
                                                    draw_baselines=draw_baselines)
    if not failed:
        same_ms = metadata["single_call_timed_draws_ms"]
        if not _consistent(statistics.median(samples), same_ms):
            # Both references stay with the failed case: its metadata is replaced below.
            times = {key: metadata[key] for key in (
                "single_call_timed_draws_ms", "single_call_timed_draws_first_ms",
                "single_call_timed_draws_retry_ms") if key in metadata}
            measured = (f" (first {times['single_call_timed_draws_first_ms'] * 1e3:.2f} us, re-measured "
                        f"{times['single_call_timed_draws_retry_ms'] * 1e3:.2f} us)"
                        if "single_call_timed_draws_retry_ms" in times else "")
            failed = [{"consistency": f"amortized median {statistics.median(samples) * 1e3:.2f} us is below "
                                      f"{CONSISTENCY_RATIO} x the single-call time on the same draws "
                                      f"{same_ms * 1e3:.2f} us{measured} - "
                                      f"{CONSISTENCY_SLACK_MS * 1e3:.0f} us",
                       "amortized_median_ms": statistics.median(samples), **times}]
    if failed:
        control = any("control" in failure or "consistency" in failure for failure in failed)
        return {"status": "FAIL", "failure_kind": "unverifiable_measurement" if control else "numerical_mismatch",
                "metadata": {"measured_output_failures": failed}}
    metadata.update(samples_min_ms=min(samples), samples_max_ms=max(samples),
                    samples_count=len(samples),
                    single_call_cold_ms=statistics.median(single),
                    single_call_cold_method=single_metadata["benchmark_method"],
                    single_call_cold_samples=len(single))
    return {"status": "PASS", "execution_time_ms": statistics.median(samples),
            "benchmark_method": metadata["benchmark_method"], "metadata": metadata}


def performance_action(contract: Contract, role: str, rank=None) -> dict:
    if rank is not None:
        return _rank_performance_action(contract, role, rank)
    from ._aka_benchmark import failed_captures

    device = _device()
    call, baseline_call, need_baseline, check = _role_calls(contract, role)
    secondary, failure = _pytorch_baseline_call(contract, role)
    flush = _cache_flush(int(contract.timing.get("cache_flush_bytes", 1 << 30)))
    rows, failures, timed = [], [], []
    for case in contract.cases:
        if "performance" not in case.checks:
            continue
        row = case.identity()
        if failed_captures():
            # A failed capture leaves the process's capture state unusable, so later
            # cases cannot be measured here; say so instead of reporting their errors.
            row.update(status="FAIL", failure_kind="execution_error",
                       metadata={"error": "not measured: a CUDA-graph capture of an earlier case failed in "
                                          "this process"})
            failures.append(row["test_case_id"])
            rows.append(row)
            continue
        try:
            row.update(_timed_case(contract, role, call, case, device, flush, check, baseline_call, need_baseline))
        except Exception as exc:
            row.update(status="FAIL", failure_kind="execution_error",
                       metadata={"error": f"{type(exc).__name__}: {exc}"[:2000]})
        # This case's tensors and graphs go before the next case allocates its own.
        _release_device_memory()
        if row["status"] == "FAIL":
            failures.append(row["test_case_id"])
        rows.append(row)
        timed.append((case, row))
    if (secondary is not None or failure is not None) and not failures:
        _time_pytorch_baseline(contract, secondary, failure, timed, device, flush)
    return performance_report(role, rows)


def _time_pytorch_baseline(contract: Contract, call, failure, timed: list, device, flush) -> None:
    """Time the PyTorch baseline on every timed baseline case, with the same method, draws, flush, warm-up
    and repetitions, after the baseline's own cases: a failed capture of it then leaves the baseline's
    timings intact. It is reported (``metadata.pytorch_baseline``), never scored, so a failure is recorded
    (``metadata.pytorch_baseline_failure``) and leaves the case's status alone."""
    from ._aka_benchmark import failed_captures

    captures = failed_captures()
    for case, row in timed:
        if failure is not None:
            row["metadata"]["pytorch_baseline_failure"] = dict(failure)
            continue
        if failed_captures() > captures:
            row["metadata"]["pytorch_baseline_failure"] = {
                "failure_kind": "execution_error",
                "error": "not measured: a CUDA-graph capture of the PyTorch baseline failed in this process"}
            continue
        try:
            extra = _timed_case(contract, "pytorch_baseline", call, case, device, flush, None, None, False)
            if extra["status"] == "PASS":
                row["metadata"]["pytorch_baseline"] = {"execution_time_ms": extra["execution_time_ms"],
                                                       **extra["metadata"]}
            else:
                row["metadata"]["pytorch_baseline_failure"] = {"failure_kind": extra["failure_kind"],
                                                               **extra["metadata"]}
        except Exception as exc:  # noqa: BLE001 - recorded; the baseline's own result stands
            row["metadata"]["pytorch_baseline_failure"] = {"failure_kind": "execution_error",
                                                           "error": f"{type(exc).__name__}: {exc}"[:2000]}
        _release_device_memory()


def performance_report(role: str, rows: list) -> dict:
    failures = [row["test_case_id"] for row in rows if row["status"] == "FAIL"]
    if failures:
        return _report(role, "performance", "FAIL", rows, f"{len(failures)} case(s) failed: {failures[:8]}",
                       "performance_error")
    return _report(role, "performance", "PASS", rows)


def _multi_rank_action(contract: Contract, role: str, action: str) -> dict:
    """Correctness or performance of a multi-GPU task: one process per rank, rank 0's merged report."""
    from .distributed import launch

    if role == "candidate" and candidate_state(contract) == "unimplemented":
        raise ActionFailure("The candidate is still the unimplemented template", "unimplemented")
    report, failure = launch(contract, "evaluate", role, action)
    if failure is not None:
        raise ActionFailure(failure["reason"], failure["kind"])
    return report


def run(argv: list[str]) -> tuple[dict, int]:
    from . import sanitize

    lane = None
    if argv == ["validate-task"]:
        role, action = "task", "validate-task"
    elif len(argv) == 2 and argv[0] in ("baseline", "candidate") and argv[1] in ("compile", "correctness", "performance"):
        role, action = argv
    elif len(argv) == 3 and argv[0] in ("baseline", "candidate") and argv[1] == "sanitize" and argv[2] in sanitize.LANES:
        role, action, lane = argv
    else:
        return _report("task", "validate-task", "FAIL", [], f"Unknown action {argv}", "usage"), 2
    try:
        contract = load_contract()
        if action == "validate-task":
            report = validate_task(contract)
        elif action == "sanitize":
            report = sanitize.run_lane(contract, role, lane)
        elif action == "compile":
            report = compile_action(contract, role)
        elif contract.distributed is not None:
            report = _multi_rank_action(contract, role, action)
        elif action == "correctness":
            report = correctness_action(contract, role)
        else:
            report = performance_action(contract, role)
    except ActionFailure as exc:
        report = _report(role, action, "FAIL", exc.cases, str(exc), exc.kind)
    except TamperError as exc:
        report = _report(role, action, "FAIL", [], str(exc), "harness_tampering")
    except ContractError as exc:
        report = _report(role, action, "FAIL", [], f"Contract error: {exc}", "task_error")
    except Exception as exc:
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        report = _report(role, action, "FAIL", [], detail, "execution_error")
    return report, 0 if report["status"] == "PASS" else 1


def _journal(report: dict) -> None:
    """Note this action in the run's evaluation journal, when the framework asked for one.

    The framework names the file for the agent's own session only, to record which actions the agent
    ran and when (``src/tools/agent_eval_journal.py``). The note is written after the action has
    finished and never changes its result.
    """
    path = os.environ.get(JOURNAL_ENV)
    if not path:
        return
    try:
        cases = [{"id": row.get("test_case_id"), "status": row.get("status"), "ms": row.get("execution_time_ms")}
                 for row in report.get("cases") or [] if isinstance(row, dict)]
        note = {"t": time.time(), "role": report.get("role"), "action": report.get("action"),
                "status": report.get("status"), "failure_kind": report.get("failure_kind"), "cases": cases}
        with open(path, "a", encoding="utf-8") as journal:
            journal.write(json.dumps(note, allow_nan=False, default=str) + "\n")
    except (OSError, ValueError):
        pass


def main() -> int:
    report, code = run(sys.argv[1:])
    sys.stdout.flush()
    _journal(report)
    print(PREFIX + json.dumps(report, allow_nan=False, default=str), flush=True)
    return code


def _failed_captures() -> int:
    helper = sys.modules.get(f"{__package__}._aka_benchmark")
    return helper.failed_captures() if helper is not None else 0


def _exit(code: int) -> None:
    if _failed_captures():
        # PyTorch aborts while destroying a graph whose capture failed, which
        # would replace the reported result's exit code with a signal.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    # Containers often run as a uid absent from /etc/passwd; getpass-based
    # cache paths in PyTorch/Triton must not turn that into a task failure.
    os.environ.setdefault("USER", "aka")
    _exit(main())
