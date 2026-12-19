"""CPU checks of the v3 runner's sanitizer lanes: build flags, routing, environment and helpers."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from src.tools.arena_eval import evaluate, loader, sanitize
from src.tools.arena_eval.contract import Contract


def test_sanitizer_build_flags_are_an_allowlist(monkeypatch):
    monkeypatch.delenv(loader.SANITIZER_CFLAGS_ENV, raising=False)
    assert loader.hip_build_flags() == ("-O3",)
    monkeypatch.setenv(loader.SANITIZER_CFLAGS_ENV, "-fsanitize=address -shared-libsan")
    assert loader.hip_build_flags() == ("-O3", "-fsanitize=address", "-shared-libsan")
    monkeypatch.setenv(loader.SANITIZER_CFLAGS_ENV, "-fsanitize=address -mllvm -x")
    with pytest.raises(loader.BuildError, match="accepts only"):
        loader.hip_build_flags()


def test_offload_arch_override_must_qualify_the_device(monkeypatch):
    monkeypatch.setattr(loader, "current_arch", lambda: "gfx950")
    monkeypatch.delenv(loader.SANITIZER_ARCH_ENV, raising=False)
    assert loader.hip_build_arch() == "gfx950"
    monkeypatch.setenv(loader.SANITIZER_ARCH_ENV, "gfx950:xnack+")
    assert loader.hip_build_arch() == "gfx950:xnack+"
    for bad in ("gfx942:xnack+", "gfx950 -O0", "gfx950:xnack"):
        monkeypatch.setenv(loader.SANITIZER_ARCH_ENV, bad)
        with pytest.raises(loader.BuildError):
            loader.hip_build_arch()


def test_the_build_hash_changes_with_the_sanitizer_flags(monkeypatch):
    monkeypatch.delenv(loader.SANITIZER_CFLAGS_ENV, raising=False)
    plain = loader._toolchain()
    monkeypatch.setenv(loader.SANITIZER_CFLAGS_ENV, "-fsanitize=address -shared-libsan")
    assert loader._toolchain() != plain


def test_sanitize_is_routed_only_for_known_lanes(monkeypatch):
    monkeypatch.setattr(evaluate, "load_contract", lambda: object())
    called = {}
    monkeypatch.setattr(sanitize, "run_lane", lambda contract, role, lane: called.setdefault(
        "args", (role, lane)) and evaluate._report(role, "sanitize", "PASS", [], metadata={"lane": lane}))
    report, code = evaluate.run(["candidate", "sanitize", "page_fault_guard"])
    assert code == 0 and report["action"] == "sanitize" and called["args"] == ("candidate", "page_fault_guard")
    report, code = evaluate.run(["candidate", "sanitize", "valgrind"])
    assert code == 2 and report["failure_kind"] == "usage"


def test_a_lane_refuses_to_run_without_its_environment(monkeypatch):
    for key in sanitize.NO_CACHING:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(evaluate.ActionFailure) as error:
        sanitize.page_fault_guard(object(), "candidate")
    assert error.value.kind == "environment"


def test_a_lane_failure_keeps_its_kind_when_the_runner_runs_as_main(tmp_path):
    """The sidecar runs ``python -m _aka_eval.evaluate ROLE sanitize LANE``: an ActionFailure a lane raises keeps
    its kind instead of falling through to execution_error (a second import of the evaluator had its own class)."""
    import os
    import shutil

    from src.task_contract import render_workspace

    task_id = "triton/normalization/rms_norm/bf16_h8192"
    root = Path(__file__).resolve().parents[1] / "tasks" / task_id
    workspace = tmp_path / "ws"
    shutil.copytree(root, workspace, ignore=shutil.ignore_patterns("__pycache__"))
    render_workspace(root, workspace, task_id=task_id, target_language="triton")
    env = {key: value for key, value in os.environ.items() if key not in sanitize.NO_CACHING}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
    process = subprocess.run([sys.executable, "-m", "_aka_eval.evaluate", "candidate", "sanitize", "page_fault_guard"],
                             cwd=workspace, env=env, capture_output=True, text=True, timeout=300)
    line = [item for item in process.stdout.splitlines() if item.startswith("ARENA_EVAL_RESULT=")][-1]
    report = json.loads(line.split("=", 1)[1])
    assert report["status"] == "FAIL" and report["failure_kind"] == "environment"
    assert report["reason"].startswith("The sanitizer environment is not set")


def _contract() -> Contract:
    return Contract({
        "version": 1, "task_id": "t", "axes": {"n": {"kind": "var"}}, "derived_axes": {},
        "inputs": {"x": {"kind": "tensor", "shape": ["n"], "dtype": "float32"}},
        "outputs": {"out": {"shape": ["n"], "dtype": "float32"}},
        "compare": {"out": {}}, "timing": {}, "reference": {"file": "reference.py", "symbol": "reference"},
        "baseline": {"language": "triton", "root": "baseline", "entry_file": "baseline/kernel.py", "symbol": "run"},
        "candidate": {"language": "triton", "root": "solution", "entry_file": "solution/kernel.py", "symbol": "run"},
        "cases": [{"id": "big", "axes": {"n": 4096}, "checks": ["correctness"], "seeds": [1, 2]},
                  {"id": "small", "axes": {"n": 3}, "checks": ["correctness"], "seeds": [3, 4]},
                  {"id": "mid", "axes": {"n": 64}, "checks": ["correctness"], "seeds": [5, 6]}],
    })


def test_the_smallest_case_is_chosen_by_element_count():
    assert sanitize.smallest_case(_contract()).case_id == "small"


def _elf(sections: dict[str, bytes]) -> bytes:
    """A minimal 64-bit little-endian ELF holding ``sections`` and a string table."""
    names = b"\0" + b"".join(name.encode() + b"\0" for name in [*sections, ".shstrtab"])
    body, offsets = b"", {}
    for name, data in sections.items():
        offsets[name] = 64 + len(body)
        body += data
    shstr_offset = 64 + len(body)
    body += names
    shoff = 64 + len(body)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, shoff)
    struct.pack_into("<HHH", header, 0x3A, 64, len(sections) + 2, len(sections) + 1)
    table = bytes(64)  # null section
    position = 1
    for name, data in sections.items():
        table += struct.pack("<IIQQQQIIQQ", position, 1, 0, 0, offsets[name], len(data), 0, 0, 1, 0)
        position += len(name) + 1
    table += struct.pack("<IIQQQQIIQQ", position, 3, 0, 0, shstr_offset, len(names), 0, 0, 1, 0)
    return bytes(header) + body + table


def test_elf_section_reads_the_hip_fatbin(tmp_path):
    path = tmp_path / "lib.so"
    path.write_bytes(_elf({".text": b"\x90" * 8, ".hip_fatbin": b"__CLANG_OFFLOAD_BUNDLE__payload"}))
    assert sanitize._elf_section(path, ".hip_fatbin") == b"__CLANG_OFFLOAD_BUNDLE__payload"
    assert sanitize._elf_section(path, ".missing") is None
    (tmp_path / "not-elf").write_bytes(b"MZ" + bytes(80))
    assert sanitize._elf_section(tmp_path / "not-elf", ".hip_fatbin") is None


def test_tilelens_records_are_reduced_to_plain_fields():
    class Load:
        pass

    class Record:
        op_type = Load
        tensor_name = "x"
        violation_address = 0x10
        user_code_tracebacks = ["kernel.py:18 in copy", "b", "c", "d"]

    reduced = sanitize._tilelens_record(Record())
    assert reduced == {"op": "Load", "tensor": "x", "address": "16",
                       "location": ["kernel.py:18 in copy", "b", "c"]}


def test_cache_kernels_finds_a_repr_named_kernel_by_its_metadata_file(tmp_path):
    # Triton names the files after the Python function; a repr kernel's symbol
    # carries its constants, so ``<symbol>.hsaco`` does not exist.
    entry = tmp_path / "ABC"
    entry.mkdir()
    symbol = "_gemm_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_128"
    (entry / "_gemm_kernel.json").write_text('{"name": "%s", "instrumentation_mode": "fpsan"}' % symbol)
    (entry / "_gemm_kernel.hsaco").write_bytes(b"\x7fELF")
    (entry / "__grp___gemm_kernel.json").write_text('{"child_paths": {}}')
    kernels = sanitize._cache_kernels(tmp_path)
    assert list(kernels) == [symbol]
    assert kernels[symbol][0][1] == entry / "_gemm_kernel.hsaco"


def _escaped(data: bytes) -> str:
    # MLIR prints printable ASCII as is and every other byte as \XX.
    return "".join(chr(b) if 32 <= b < 127 and chr(b) not in '"\\' else f"\\{b:02X}" for b in data)


class _Artifact:
    def __init__(self, text):
        self._ir_text = text


def test_flydsl_capture_extracts_the_code_object_from_the_lowered_module(tmp_path):
    elf = b"\x7fELF\x02\x01\x01" + bytes(range(256)) + b'"\\tail'
    text = ('module attributes {gpu.container_module} {\n  gpu.binary @kernels  [#gpu.object<#rocdl.target<'
            'chip = "gfx950">, kernels = <[#gpu.kernel_metadata<"k", !llvm.func<void ()>>]>, bin = "'
            + _escaped(elf) + '">]\n}')
    objects = sanitize._flydsl_code_objects([_Artifact(text), _Artifact(text)], tmp_path)
    assert len(objects) == 1 and objects[0]["kernels"] is None
    assert (tmp_path / objects[0]["code_object"]).read_bytes() == elf
    # A module that holds no binary yields nothing rather than a wrong object.
    assert sanitize._flydsl_code_objects([_Artifact('gpu.binary @k [#gpu.object<#rocdl.target, "abc">]')],
                                         tmp_path / "x") == []


def test_flydsl_observer_records_artifacts_reached_through_executor_methods():
    import sys
    import types

    observed = []
    module = types.ModuleType("flydsl.compiler.jit_executor")
    exec("class CompiledArtifact:\n    def __init__(self, text):\n        self._ir_text = text\n"
         "    def _get_func_exe(self):\n        return 1\n", module.__dict__)
    artifact = module.CompiledArtifact("gpu.binary")
    previous = sys.getprofile()
    sys.setprofile(sanitize._flydsl_observer(observed))
    try:
        artifact._get_func_exe()
        artifact._get_func_exe()
    finally:
        sys.setprofile(previous)
    assert observed == [artifact]


def _fake_interpreter(monkeypatch, calls):
    """A stand-in for triton.runtime.interpreter with the methods the bounds lane wraps."""
    import types

    class TensorHandle:
        def __init__(self, data, dtype):
            self.data, self.dtype = data, dtype

    class Builder:
        def create_masked_load(self, ptrs, mask, other, cache_policy, is_volatile):
            calls.append(("load", list(mask.data)))
            return "loaded"

        def create_masked_store(self, ptrs, value, mask, cache_policy):
            calls.append(("store", list(mask.data)))

        def create_atomic_cas(self, ptr, cmp, val, sem, scope):
            calls.append(("cas",))

    class GridExecutor:
        def __init__(self, fn):
            self.fn = fn

        def _init_args_hst(self, args_dev, kwargs):
            return list(args_dev), dict(kwargs)

    interpreter = types.ModuleType("triton.runtime.interpreter")
    interpreter.TensorHandle, interpreter.GridExecutor = TensorHandle, GridExecutor
    interpreter.interpreter_builder = Builder()
    language = types.ModuleType("triton.language")
    language.int1 = "int1"
    runtime = types.ModuleType("triton.runtime")
    runtime.interpreter = interpreter
    triton = types.ModuleType("triton")
    triton.language, triton.runtime = language, runtime
    for name, module in (("triton", triton), ("triton.language", language), ("triton.runtime", runtime),
                         ("triton.runtime.interpreter", interpreter)):
        monkeypatch.setitem(sys.modules, name, module)
    pointer = types.SimpleNamespace(element_ty=types.SimpleNamespace(primitive_bitwidth=32))
    return interpreter, pointer


def test_bounds_patch_needs_the_role_directory_before_it_patches(monkeypatch):
    # The TileLens startup control builds its own state; a missing root must
    # fail at patch time, not as an interpreter error inside the control.
    calls = []
    interpreter, _ = _fake_interpreter(monkeypatch, calls)
    original_load = type(interpreter.interpreter_builder).create_masked_load
    with pytest.raises(KeyError):
        sanitize._bounds_patch({"violations": [], "violation_count": 0, "launches": 0, "kernel": None,
                                "starts": None, "ends": None})
    assert type(interpreter.interpreter_builder).create_masked_load is original_load


def test_the_tilelens_startup_control_names_the_role_directory():
    import ast

    probe = Path(__file__).resolve().parents[1] / "src/eval_tools/probes/tilelens_probe.py"
    calls = [node for node in ast.walk(ast.parse(probe.read_text())) if isinstance(node, ast.Dict)
             and any(isinstance(key, ast.Constant) and key.value == "violation_count" for key in node.keys)]
    assert calls and all(any(isinstance(key, ast.Constant) and key.value == "root" for key in node.keys)
                         for node in calls)


def test_bounds_checks_active_accesses_against_the_launch_buffers(monkeypatch):
    import numpy as np
    import torch

    calls = []
    interpreter, pointer = _fake_interpreter(monkeypatch, calls)
    builder_type = type(interpreter.interpreter_builder)
    original_load = builder_type.create_masked_load
    state = {"violations": [], "violation_count": 0, "launches": 0, "kernel": None, "starts": None, "ends": None,
             "root": "solution"}
    unpatch = sanitize._bounds_patch(state)
    try:
        buffer = torch.zeros(4, dtype=torch.float32)  # 16 bytes: the only argument buffer
        interpreter.GridExecutor(sanitize)._init_args_hst([buffer, 3], {})
        base = buffer.data_ptr()
        builder = interpreter.interpreter_builder
        ptrs = interpreter.TensorHandle(np.array([base, base + 12, base + 16], dtype=np.uint64), pointer)

        # A masked-off lane may hold any address: it is never accessed.
        builder.create_masked_load(ptrs, interpreter.TensorHandle(np.array([True, True, False]), "int1"),
                                   None, None, False)
        assert state["violation_count"] == 0 and calls[-1] == ("load", [True, True, False])

        # An active lane one element past the buffer is recorded and masked off.
        assert builder.create_masked_load(ptrs, interpreter.TensorHandle(np.array([True, True, True]), "int1"),
                                          None, None, False) == "loaded"
        assert calls[-1] == ("load", [True, True, False])
        assert state["violation_count"] == 1 and state["violation_records"] == 1
        record = state["violations"][0]
        assert record["op"] == "load" and record["bytes"] == 4 and record["address"] == hex(base + 16)
        assert record["nearest_buffer"] == {"buffer_bytes": 16, "offset": 16}

        builder.create_masked_store(ptrs, None, interpreter.TensorHandle(np.array([False, False, True]), "int1"), None)
        assert calls[-1] == ("store", [False, False, False]) and state["violation_count"] == 2

        # An atomic CAS has no mask to clear: the run stops at the stray access.
        with pytest.raises(sanitize._BoundsStop):
            builder.create_atomic_cas(ptrs, None, None, None, None)
        assert state["launches"] == 1

        # Only the first stray accesses are listed; every one is counted, so a
        # reader can tell a whole list from the beginning of one.
        assert state["violation_records"] == 3 == len(state["violations"])
        stray = interpreter.TensorHandle(np.array([False, False, True]), "int1")
        for _ in range(sanitize.BOUNDS_MAX_RECORDS):
            builder.create_masked_store(ptrs, None, stray, None)
        assert len(state["violations"]) == sanitize.BOUNDS_MAX_RECORDS
        assert state["violation_records"] == 3 + sanitize.BOUNDS_MAX_RECORDS
    finally:
        unpatch()
    assert type(interpreter.interpreter_builder).create_masked_load is original_load


@pytest.mark.parametrize("stdout,returncode,status,count", [
    (evaluate.PREFIX + json.dumps({"status": "FAIL", "failure_kind": "out_of_bounds",
                                   "metadata": {"violation_count": 3, "violations": [{"op": "store"}]}}),
     1, "confirmed", 3),
    (evaluate.PREFIX + json.dumps({"status": "PASS", "metadata": {"violation_count": 0, "launches": 2}}),
     0, "reproduced_nothing", 0),
    (evaluate.PREFIX + json.dumps({"status": "FAIL", "failure_kind": "unanalyzable", "reason": "boom"}),
     1, "error", 0),
    ("Segmentation fault", -11, "error", 0),
])
def test_a_tilelens_finding_is_confirmed_only_by_a_concrete_violation(monkeypatch, stdout, returncode, status,
                                                                       count):
    seen = {}

    def run(argv, **kwargs):
        seen.update(argv=argv, env=kwargs["env"])
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout + "\n", stderr="")

    monkeypatch.setattr(sanitize.subprocess, "run", run)
    confirmation = sanitize._confirm_bounds("candidate")
    assert seen["argv"][-3:] == ["candidate", "sanitize", "bounds"] and seen["env"]["TRITON_INTERPRET"] == "1"
    assert confirmation["status"] == status and confirmation["violation_count"] == count


class _Unprintable:
    def __str__(self):
        raise RuntimeError("no text")


@pytest.mark.parametrize("ending,stopped,status", [
    (None, False, "FAIL"),
    (sanitize._BoundsStop("atomic_cas"), True, "FAIL"),
    # A stop the interpreter wrapped in an error of its own, or any other error after a stray access.
    (RuntimeError("interpreter: _BoundsStop('atomic_cas')"), True, "FAIL"),
    # An exit the role asked for: the accesses seen before it are still reported.
    (SystemExit(1), True, "FAIL"),
    # Also when what it exits with cannot be printed.
    (SystemExit(_Unprintable()), True, "FAIL"),
    # An interrupt the role raises ends the run like an exit.
    (KeyboardInterrupt(), True, "FAIL"),
])
def test_a_bounds_run_that_did_not_finish_says_so(monkeypatch, ending, stopped, status):
    class Implementation:
        language, root = "triton", "solution"

    class Case:
        case_id = "small"

        def identity(self):
            return {"test_case_id": self.case_id}

    class Contract:
        def implementation(self, role):
            return Implementation()

    held = {}
    monkeypatch.setattr(sanitize, "_require_env", lambda required: dict(required))
    monkeypatch.setattr(evaluate, "_device", lambda: "cpu")
    monkeypatch.setattr(sanitize, "_bounds_patch", lambda state: held.update(state=state) or (lambda: None))
    monkeypatch.setattr(sanitize, "_load_role", lambda contract, role, enforce: (object(), None, None))
    monkeypatch.setattr(sanitize, "smallest_case", lambda contract: Case())

    def run_once(contract, call, case, device):
        state = held["state"]
        state["launches"] += 1
        state["violation_count"] += 1
        state["violation_records"] += 1
        state["violations"].append({"op": "store"})
        if ending is not None:
            raise ending

    monkeypatch.setattr(sanitize, "_run_once", run_once)
    report = sanitize.bounds(Contract(), "candidate")
    assert report["status"] == status and report["failure_kind"] == "out_of_bounds"
    assert report["metadata"]["violation_records"] == 1 and report["metadata"]["stopped_early"] is stopped


def test_a_confirmation_says_whether_its_list_is_whole(monkeypatch):
    # The concrete run lists its first stray accesses only. Its count of all of them, and whether it stopped
    # at one, travel with the list: the gate excuses a finding only from a whole list.
    def confirmation(**metadata):
        stdout = evaluate.PREFIX + json.dumps({"status": "FAIL", "failure_kind": "out_of_bounds",
                                               "metadata": {"violation_count": 40, **metadata}})
        monkeypatch.setattr(sanitize.subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 1, stdout=stdout + "\n", stderr=""))
        return sanitize._confirm_bounds("candidate")

    listed = [{"op": "store"}] * 20
    cut = confirmation(violations=listed, violation_records=20, stopped_early=True)
    assert len(cut["violations"]) == sanitize.BOUNDS_MAX_RECORDS
    assert cut["violation_records"] == 20 and cut["stopped_early"] is True
    whole = confirmation(violations=listed[:2], violation_records=2)
    assert whole["violation_records"] == 2 == len(whole["violations"]) and whole["stopped_early"] is False
    # A report without the count (an older runner) does not say its list is whole.
    assert confirmation(violations=listed[:2])["violation_records"] is None
