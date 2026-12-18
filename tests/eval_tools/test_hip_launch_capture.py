"""HIP-runtime launch capture (HIP, FlyDSL and asm roles) and its replay capsules."""

from __future__ import annotations

import ctypes
import hashlib
import json
import struct
from pathlib import Path

import pytest

from src.eval_tools.adapters.aka_v3_capsules import build_capsule, launch_code_object_sha256
from src.eval_tools.adapters.replay_capsule import CapsuleValidationError, ReplayCapsule
from src.tools.arena_eval import codeobject
from src.tools.arena_eval.launch_capture import CaptureSkip, LaunchRecorder, _from_buffer, allocator_blocks


# ------------------------------------------------------------- code objects


def _msgpack(value) -> bytes:
    """The MessagePack subset LLVM writes for AMDGPU metadata."""
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes([value])
        if 0 <= value <= 0xFFFFFFFF:
            return b"\xce" + value.to_bytes(4, "big")
        return b"\xd3" + value.to_bytes(8, "big", signed=True)
    if isinstance(value, str):
        data = value.encode()
        return (bytes([0xA0 | len(data)]) if len(data) < 32 else b"\xd9" + bytes([len(data)])) + data
    if isinstance(value, list):
        return bytes([0x90 | len(value)]) + b"".join(_msgpack(item) for item in value)
    if isinstance(value, dict):
        return bytes([0x80 | len(value)]) + b"".join(_msgpack(k) + _msgpack(v) for k, v in value.items())
    raise TypeError(value)


def kernel_metadata(name: str, args: list[tuple[int, int, str]], kernarg: int | None = None) -> dict:
    """One ``amdhsa.kernels`` entry; ``args`` are (offset, size, value_kind)."""
    end = max((offset + size for offset, size, _ in args), default=0)
    return {".name": name, ".symbol": f"{name}.kd", ".kernarg_segment_size": kernarg or end,
            ".group_segment_fixed_size": 0,
            ".args": [{".offset": offset, ".size": size, ".value_kind": kind} for offset, size, kind in args]}


def code_object(*kernels: dict, abi_version: int = 3, xnack_on: bool = False) -> bytes:
    """A little-endian ELF64 AMDHSA code object holding only an NT_AMDGPU_METADATA note."""
    desc = _msgpack({"amdhsa.version": [1, 2], "amdhsa.target": "amdgcn-amd-amdhsa--gfx950",
                     "amdhsa.kernels": list(kernels)})
    name = b"AMDGPU\0"
    note = struct.pack("<III", len(name), len(desc), codeobject.NT_AMDGPU_METADATA)
    note += name + b"\0" * (-len(name) % 4) + desc + b"\0" * (-len(desc) % 4)
    note_offset = 64
    section_offset = note_offset + len(note)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4], header[5], header[6], header[8] = 2, 1, 1, abi_version
    struct.pack_into("<HHI", header, 16, 3, 224, 1)  # ET_DYN, EM_AMDGPU
    struct.pack_into("<Q", header, 0x28, section_offset)
    struct.pack_into("<I", header, 0x30, 0x300 if xnack_on else 0x200)
    struct.pack_into("<HHHHHH", header, 0x34, 64, 0, 0, 64, 2, 0)
    null_section = bytes(64)
    note_section = struct.pack("<IIQQQQIIQQ", 0, 7, 0, 0, note_offset, len(note), 0, 0, 4, 0)
    return bytes(header) + note + null_section + note_section


def offload_bundle(entries: dict[str, bytes]) -> bytes:
    table, payload = b"", b""
    header_size = 32 + sum(24 + len(triple) for triple in entries)
    for triple, data in entries.items():
        table += struct.pack("<QQQ", header_size + len(payload), len(data), len(triple)) + triple.encode()
        payload += data
    return b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries)) + table + payload


_COPY_ARGS = [(0, 8, "global_buffer"), (8, 8, "global_buffer"), (16, 4, "by_value"), (24, 8, "global_buffer"),
              (32, 4, "hidden_block_count_x"), (36, 4, "hidden_block_count_y"), (40, 4, "hidden_block_count_z"),
              (44, 2, "hidden_group_size_x"), (46, 2, "hidden_group_size_y"), (48, 2, "hidden_group_size_z"),
              (64, 2, "hidden_grid_dims"), (72, 4, "hidden_dynamic_lds_size")]


def copy_kernel(kernarg: int = 256) -> bytes:
    return code_object(kernel_metadata("_Z4copyPKfPfiS_", _COPY_ARGS, kernarg))


def test_codeobject_reads_kernels_and_their_explicit_arguments():
    data = code_object(kernel_metadata("k", [(0, 8, "global_buffer"), (8, 4, "by_value"), (16, 4, "hidden_grid_dims")]))
    info = codeobject.kernels(data)["k"]
    assert info.symbol == "k.kd" and info.kernarg_segment_size == 20
    assert [argument.value_kind for argument in info.explicit] == ["global_buffer", "by_value"]
    assert codeobject.target(data) == "amdgcn-amd-amdhsa--gfx950"
    assert codeobject.image_size(data + b"trailing bytes") == len(data)


def test_codeobject_unbundles_the_requested_architecture():
    gfx942 = code_object(kernel_metadata("old", []))
    gfx950 = code_object(kernel_metadata("new", []))
    bundle = offload_bundle({"host-x86_64-unknown-linux-gnu--": b"", "hipv4-amdgcn-amd-amdhsa--gfx942": gfx942,
                             "hipv4-amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-": gfx950})
    assert codeobject.elf_for_arch(bundle, "gfx950") == gfx950
    assert codeobject.image_size(bundle + b"\0" * 32) == len(bundle)
    with pytest.raises(codeobject.CodeObjectError):
        codeobject.elf_for_arch(bundle, "gfx1100")


def test_codeobject_does_not_guess_between_feature_variants():
    # The runtime picks xnack+ or xnack- by the device's mode; the capture
    # cannot tell which ran, so it takes neither.
    plus, minus = code_object(kernel_metadata("k", [])), code_object(kernel_metadata("k", [(0, 8, "global_buffer")]))
    bundle = offload_bundle({"hipv4-amdgcn-amd-amdhsa--gfx950:xnack+": plus,
                             "hipv4-amdgcn-amd-amdhsa--gfx950:xnack-": minus})
    with pytest.raises(codeobject.CodeObjectError, match="which one ran is not known"):
        codeobject.elf_for_arch(bundle, "gfx950")
    # The same image listed twice is not ambiguous.
    same = offload_bundle({"hipv4-amdgcn-amd-amdhsa--gfx950:xnack+": plus,
                           "hipv4-amdgcn-amd-amdhsa--gfx950:xnack-": plus})
    assert codeobject.elf_for_arch(same, "gfx950") == plus


def test_codeobject_rejects_a_file_without_metadata():
    with pytest.raises(codeobject.CodeObjectError):
        codeobject.kernels(b"\x7fELF" + bytes(60))


# ---------------------------------------------------------- the recorder


class _FakeRecorder(LaunchRecorder):
    """The recorder over fake device memory: ``memory`` maps an allocation base to its bytes."""

    def __init__(self, tmp_path: Path, memory: dict[int, bytearray], runtime_only: dict[int, int] | None = None,
                 padding: dict[int, int] | None = None, **limits):
        super().__init__(tmp_path / "capture", arch="gfx950", max_launches=limits.get("max_launches", 8),
                         max_bytes=limits.get("max_bytes", 1 << 20))
        self.memory = memory
        # Allocations the runtime knows but PyTorch's allocator does not (hipMalloc): base -> size.
        self.runtime_only = runtime_only or {}
        # Bytes the caching allocator rounded a block up by: base -> padding.
        self.padding = padding or {}
        self._hip = object()  # no HIP runtime: memory is read from ``memory``

    def _blocks(self):
        return allocator_blocks([{"blocks": [
            {"state": "active_allocated", "address": base, "requested_size": len(data),
             "size": len(data) + self.padding.get(base, 0)} for base, data in self.memory.items()]}])

    def _device_memory(self, address):
        extents = [(base, len(data)) for base, data in self.memory.items()] + list(self.runtime_only.items())
        return any(base <= address < base + size for base, size in extents)

    def _address_range(self, pointer):
        raise CaptureSkip(f"pointer 0x{pointer:x} is outside every device allocation")

    def _read(self, base, size):
        return bytes(self.memory[base][:size])

    def _sync(self):
        pass


_SOURCE, _DESTINATION = 0x7F0000100000, 0x7F0000200000


def _copy_buffer(destination: int = _DESTINATION, count: int = 4, extra: int = 0) -> bytes:
    packed = bytearray(256)
    struct.pack_into("<QQiQ", packed, 0, _SOURCE, destination, count, extra)
    return bytes(packed)


def _record_copy(tmp_path: Path, packed: bytes) -> _FakeRecorder:
    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True

    def run():
        memory[_DESTINATION][:] = memory[_SOURCE]

    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, packed, run)
    return recorder


def test_a_launch_is_recorded_with_its_arguments_and_reachable_memory(tmp_path):
    recorder = _record_copy(tmp_path, _copy_buffer(destination=_DESTINATION + 4))
    assert recorder.skipped == []
    (launch,) = recorder.launches
    directory = recorder.output / launch["directory"]
    record = json.loads((directory / "launch.json").read_text())
    assert record["recorder"] == "hip_runtime" and record["api"] == "aka_asm"
    assert record["grid"] == [2, 1, 1] and record["block"] == [64, 1, 1]
    assert launch_code_object_sha256(launch) == hashlib.sha256((directory / "kernel.co").read_bytes()).hexdigest()
    kinds = [(argument["kind"], argument.get("byte_offset")) for argument in record["arguments"]]
    # The destination pointer is 4 bytes into its allocation; a null pointer is no allocation.
    assert kinds == [("pointer", 0), ("pointer", 4), ("bytes", None), ("null", None)]
    assert record["arguments"][2]["bytes_hex"] == struct.pack("<i", 4).hex()
    changed = {item["id"]: item["changed"] for item in record["allocations"]}
    assert changed == {f"a{_SOURCE:x}": False, f"a{_DESTINATION:x}": True}
    assert (directory / f"a{_DESTINATION:x}.after.bin").read_bytes() == bytes(range(16))


def test_an_assembly_launch_while_the_role_loads_is_noted_like_a_warm_up_launch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.tools.arena_eval import asm, launch_capture, sanitize

    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    recorders = []

    class Recorder(_FakeRecorder):
        def __init__(self, output, **limits):
            super().__init__(tmp_path, memory, **limits)
            recorders.append(self)

    def launch(symbol, packed):
        asm._STATE.launch_hook(copy_kernel(), symbol, (2, 1, 1), (64, 1, 1), 0, packed, lambda: None)

    def load_role(contract, role, *, enforce):
        launch("_Z4initv", b"")  # a launch while the role's module is imported
        return (lambda: launch("_Z4copyPKfPfiS_", _copy_buffer())), {}, None

    output = tmp_path / "out"
    output.mkdir()
    monkeypatch.setenv(sanitize.OUTPUT_ENV, str(output))
    monkeypatch.setattr(sanitize, "_evaluate", lambda: SimpleNamespace(ActionFailure=RuntimeError, _device=lambda: None,
                                                                 _report=lambda *args, **kwargs: {}))
    monkeypatch.setattr(sanitize, "smallest_case",
                        lambda contract: SimpleNamespace(case_id="c", seeds=[0], identity=lambda: {"case": "c"}))
    monkeypatch.setattr(sanitize, "_device_arch", lambda: "gfx950")
    monkeypatch.setattr(sanitize, "_load_role", load_role)
    monkeypatch.setattr(sanitize, "_run_once", lambda contract, call, case, device: call())
    monkeypatch.setattr(sanitize, "_asm_code_objects", lambda output: [])
    monkeypatch.setattr(launch_capture, "LaunchRecorder", Recorder)
    sanitize.capture(SimpleNamespace(implementation=lambda role: SimpleNamespace(language="asm")), "candidate")
    manifest = json.loads((output / "capture.json").read_text())
    digest = hashlib.sha256(copy_kernel()).hexdigest()
    # Waitcheck keeps the kernel launched at import, and the replays list it as unchecked.
    assert recorders[0].module_kernels[digest] == {"_Z4initv", "_Z4copyPKfPfiS_"}
    assert [item for item in manifest["replay_skipped"] if item.startswith("_Z4initv")] == [
        f"_Z4initv (code object {digest[:12]}): launched only in the warm-up call, which is not recorded"]
    assert len(manifest["launches"]) == 1


@pytest.mark.parametrize("language", ["hip", "flydsl"])
def test_a_runtime_launch_while_the_role_loads_is_noted_like_a_warm_up_launch(tmp_path, monkeypatch, language):
    from types import SimpleNamespace

    from src.tools.arena_eval import launch_capture, sanitize

    recorders, during_load = [], []

    class Recorder(_FakeRecorder):
        def __init__(self, output, **limits):
            super().__init__(tmp_path, {}, **limits)
            recorders.append(self)

        def install(self):
            return None

    def load_role(contract, role, *, enforce):
        during_load.append(recorders[0].warmup)  # a module's import-time dispatch is noted, not dropped
        return (lambda: None), {}, None

    output = tmp_path / "out"
    output.mkdir()
    monkeypatch.setenv(sanitize.OUTPUT_ENV, str(output))
    monkeypatch.setattr(sanitize, "_evaluate", lambda: SimpleNamespace(ActionFailure=RuntimeError, _device=lambda: None,
                                                                 _report=lambda *args, **kwargs: {}))
    monkeypatch.setattr(sanitize, "smallest_case",
                        lambda contract: SimpleNamespace(case_id="c", seeds=[0], identity=lambda: {"case": "c"}))
    monkeypatch.setattr(sanitize, "_device_arch", lambda: "gfx950")
    monkeypatch.setattr(sanitize, "_load_role", load_role)
    monkeypatch.setattr(sanitize, "_run_once", lambda contract, call, case, device: call())
    monkeypatch.setattr(sanitize, "_flydsl_code_objects", lambda observed, output: [])
    monkeypatch.setattr(launch_capture, "LaunchRecorder", Recorder)
    sanitize.capture(SimpleNamespace(implementation=lambda role: SimpleNamespace(language=language)), "candidate")
    assert during_load == [True] and recorders[0].warmup is False


def test_a_kernel_launched_only_in_the_warm_up_call_is_noted(tmp_path):
    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    ran = []
    recorder.warmup = True  # the unrecorded warm-up call: a one-time initialisation kernel and the copy
    recorder.asm_hook(copy_kernel(), "_Z4initv", (1, 1, 1), (64, 1, 1), 0, b"", lambda: ran.append("init"))
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                      lambda: ran.append("copy"))
    recorder.warmup, recorder.active = False, True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                      lambda: ran.append("copy"))
    assert ran == ["init", "copy", "copy"] and len(recorder.launches) == 1
    # The initialisation kernel ran on the GPU but no replay checked it.
    digest = hashlib.sha256(copy_kernel()).hexdigest()
    assert recorder.warmup_kernels - recorder.dispatched_kernels == {(digest, "_Z4initv")}
    # Waitcheck checks the kernels launched from the object in either call, and no other.
    assert recorder.module_kernels[digest] == {"_Z4initv", "_Z4copyPKfPfiS_"}
    # A kernel of the same name in another code object is another kernel.
    other = bytes(copy_kernel()) + b"\0"
    recorder.warmup, recorder.active = True, False
    recorder.asm_hook(other, "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert (hashlib.sha256(other).hexdigest(), "_Z4copyPKfPfiS_") in \
        recorder.warmup_kernels - recorder.dispatched_kernels


def test_a_code_only_capture_reads_no_memory(tmp_path):
    # Waitcheck's capture: the kernel is noted, its memory is never read.
    class NoMemory(_FakeRecorder):
        def _read(self, base, size):
            raise AssertionError("a code-only capture read device memory")

        def _blocks(self):
            raise AssertionError("a code-only capture listed the allocations")

    recorder = NoMemory(tmp_path, {}, max_launches=0)
    ran = []
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                      lambda: ran.append("copy"))
    assert ran == ["copy"] and recorder.launches == []
    assert recorder.skipped == ["a code-only capture records no launch"]
    assert recorder.dispatched_kernels == {(hashlib.sha256(copy_kernel()).hexdigest(), "_Z4copyPKfPfiS_")}


def test_a_code_only_triton_capture_keeps_each_kernels_code_and_no_memory(tmp_path):
    from types import SimpleNamespace

    from src.tools.arena_eval.sanitize import CAPTURE_MAX_LAUNCHES, _Capture

    capture = _Capture(tmp_path, code_only=True)
    capture.active = True
    first = SimpleNamespace(name="add_kernel", asm={"hsaco": b"\x7fELF add"})
    second = SimpleNamespace(name="mul_kernel", asm={"hsaco": b"\x7fELF mul"})
    jit = SimpleNamespace(__name__="add")
    # No argument is bound or read, and no launch or byte limit applies.
    for kernel in [first] * (CAPTURE_MAX_LAUNCHES + 4) + [second]:
        assert capture.record(jit, ("not", "a", "tensor"), {}, None, lambda kernel=kernel: kernel) is kernel
    capture.record(jit, (), {}, None, lambda: None)
    assert capture.launches == [] and capture.skipped == ["add: the launch returned no compiled kernel"]
    objects = sorted(capture.code_objects.values(), key=lambda item: item["kernels"])
    assert [item["kernels"] for item in objects] == [["add_kernel"], ["mul_kernel"]]
    for item in objects:
        assert hashlib.sha256((tmp_path / item["code_object"]).read_bytes()).hexdigest() == item["sha256"]


@pytest.mark.parametrize("code_only", [False, True])
def test_a_triton_kernel_only_the_warm_up_call_launched_is_noted(tmp_path, monkeypatch, code_only):
    import sys
    from types import ModuleType, SimpleNamespace

    from src.tools.arena_eval.sanitize import CAPTURE_MAX_LAUNCHES, _Capture

    capture = _Capture(tmp_path, code_only=code_only)
    if not code_only:  # the recorded launch is skipped at the launch limit: no GPU needed, still launched
        capture.launches = [{}] * CAPTURE_MAX_LAUNCHES

    class Autotuner:  # stands for Triton's: its trials run inside ``_bench``
        def _bench(self, jit, kernel):
            return capture.record(jit, (), {}, None, lambda: kernel)

    module = ModuleType("triton.runtime.autotuner")
    module.Autotuner = Autotuner
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", module)
    tuned, init = SimpleNamespace(__name__="matmul"), SimpleNamespace(__name__="init_table")
    chosen = SimpleNamespace(name="matmul_kernel", asm={"hsaco": b"\x7fELF chosen"})
    other = SimpleNamespace(name="matmul_kernel", asm={"hsaco": b"\x7fELF other config"})
    small = SimpleNamespace(name="matmul_kernel", asm={"hsaco": b"\x7fELF small M"})
    table = SimpleNamespace(name="init_table_kernel", asm={"hsaco": b"\x7fELF table"})
    capture.warmup = True
    for kernel in (chosen, other):
        assert Autotuner()._bench(tuned, kernel) is kernel   # trials of two configs
    for jit, kernel in ((tuned, chosen), (tuned, small), (init, table)):
        assert capture.record(jit, (), {}, None, lambda kernel=kernel: kernel) is kernel
    capture.warmup = False
    capture.active = True
    assert Autotuner()._bench(tuned, other) is other      # the role tunes again: a trial is still not its launch
    capture.record(tuned, (), {}, None, lambda: chosen)   # the tuned specialization runs again; the rest do not
    capture.active = False
    assert hashlib.sha256(b"\x7fELF other config").hexdigest() not in {key[0] for key in capture.recorded_kernels}
    # Another specialization of the same function and the one-time init are
    # not covered; a trial of a config the tuner did not pick is not the role's launch.
    assert [name.split(" (")[0:2] for name in capture.warmup_only()] == [
        ["init_table", "init_table_kernel, code object " + hashlib.sha256(b"\x7fELF table").hexdigest()[:12] + ")"],
        ["matmul", "matmul_kernel, code object " + hashlib.sha256(b"\x7fELF small M").hexdigest()[:12] + ")"]]
    kept = sorted(item["sha256"] for item in capture.code_objects.values())
    expected = sorted(hashlib.sha256(data).hexdigest() for data in (b"\x7fELF chosen", b"\x7fELF small M",
                                                                     b"\x7fELF table"))
    assert kept == (expected if code_only else [])


def test_a_stub_kernel_defined_in_two_code_objects_is_not_recorded(tmp_path):
    from types import SimpleNamespace

    first, second = tmp_path / "a.co", tmp_path / "b.co"
    first.write_bytes(copy_kernel())
    second.write_bytes(bytes(copy_kernel()) + b"\0")  # another translation unit's file-local kernel
    recorder = _FakeRecorder(tmp_path, {})
    recorder.use_library(tmp_path / "ext.so", [first, second])
    recorder._hip = SimpleNamespace(hipKernelNameRefByPtr=lambda function, stream: b"_Z4copyPKfPfiS_")
    with pytest.raises(CaptureSkip, match="several of the role's code objects"):
        recorder._stub_kernel(1, 0)
    # One code object listed twice is not ambiguous.
    recorder = _FakeRecorder(tmp_path / "once", {})
    recorder.use_library(tmp_path / "ext.so", [first, first])
    recorder._hip = SimpleNamespace(hipKernelNameRefByPtr=lambda function, stream: b"_Z4copyPKfPfiS_")
    assert recorder._stub_kernel(1, 0)[0] == copy_kernel()


def test_a_kernel_the_extension_launched_while_it_loaded_is_noted_once_it_is_known(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    import src.tools.arena_eval.launch_capture as launch_capture

    code = tmp_path / "a.co"
    code.write_bytes(copy_kernel())
    extension = tmp_path / "ext.so"
    monkeypatch.setattr(launch_capture, "_library_of",
                        lambda address: {1: os.path.realpath(extension), 2: "/torch/lib/libtorch_hip.so"}.get(address, ""))
    recorder = _FakeRecorder(tmp_path, {})
    recorder._hip = SimpleNamespace(hipKernelNameRefByPtr=lambda function, stream: {1: b"_Z4copyPKfPfiS_",
                                                                                     2: b"torch_fill"}[function.value])
    recorder.warmup = True  # the role's module is loading; its extension is not known yet
    stub = min(launch_capture._STUB_APIS)
    dims = (ctypes.c_uint * 6)()
    for function in (1, 2):
        recorder._on_launch(0, stub, function, dims, 0, None, None, None, 0, 0)
        recorder._on_launch(1, stub, function, dims, 0, None, None, None, 0, 0)
    recorder.warmup = False
    recorder.use_library(extension, [code])
    # The extension's kernel is noted like a warm-up launch; PyTorch's is not the role's.
    assert recorder.warmup_kernels == {(hashlib.sha256(copy_kernel()).hexdigest(), "_Z4copyPKfPfiS_")}


def test_allocator_blocks_are_taken_at_the_size_their_tensor_requested():
    snapshot = [{"blocks": [
        {"state": "active_allocated", "address": 0x2000, "requested_size": 4, "size": 512},
        {"state": "active_allocated", "address": 0x1000, "size": 256},  # no request reported: the whole block
        {"state": "inactive", "address": 0x3000, "requested_size": 8, "size": 512},
    ]}]
    # A block that holds no tensor requests nothing: a pointer into it reaches no tensor.
    assert allocator_blocks(snapshot) == [(0x1000, 256, 256), (0x2000, 4, 512), (0x3000, 0, 512)]
    recorder = LaunchRecorder.__new__(LaunchRecorder)
    recorder._address_range = lambda pointer: pytest.fail("a pointer into the allocator's segment fell back to HIP")
    with pytest.raises(CaptureSkip, match="holds no tensor"):
        recorder._allocation(0x3010, allocator_blocks(snapshot))
    assert recorder._allocation(0x2002, allocator_blocks(snapshot)) == (0x2000, 4)


def test_a_tensor_in_a_rounded_block_is_captured_at_its_requested_size(tmp_path):
    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    # Both tensors sit in 512-byte blocks: the 496 padding bytes are no part of either.
    recorder = _FakeRecorder(tmp_path, memory, padding={_SOURCE: 496, _DESTINATION: 496})
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    (launch,) = recorder.launches
    record = json.loads((recorder.output / launch["directory"] / "launch.json").read_text())
    assert {item["id"]: item["byte_size"] for item in record["allocations"]} == {
        f"a{_SOURCE:x}": 16, f"a{_DESTINATION:x}": 16}

    # A pointer into a block's padding is outside its tensor: the launch is not relocated.
    recorder = _FakeRecorder(tmp_path / "padding", memory, padding={_DESTINATION: 496})
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0,
                      _copy_buffer(destination=_DESTINATION + 16), lambda: None)
    assert recorder.launches == [] and "in the padding after a 16-byte allocation" in recorder.skipped[0]


def test_a_by_value_argument_holding_a_device_pointer_is_not_recorded(tmp_path):
    packed = bytearray(_copy_buffer())
    struct.pack_into("<Q", packed, 16, _SOURCE + 8)  # the by-value int slot widened to a pointer
    kernel = code_object(kernel_metadata("k", [(0, 8, "global_buffer"), (8, 8, "global_buffer"),
                                               (16, 8, "by_value")]))
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    ran = []
    recorder.asm_hook(kernel, "k", (1, 1, 1), (64, 1, 1), 0, bytes(packed), lambda: ran.append(True))
    # The launch itself always runs; only its record is dropped, with the reason.
    assert ran == [True] and recorder.launches == []
    assert "holds a device pointer" in recorder.skipped[0]


def test_a_packed_by_value_argument_holding_a_device_pointer_at_offset_four_is_not_recorded(tmp_path):
    packed = bytearray(_copy_buffer()) + bytearray(16)
    struct.pack_into("<Q", packed, 16 + 4, _SOURCE + 8)  # a packed struct: { int n; void* p; }
    kernel = code_object(kernel_metadata("k", [(0, 8, "global_buffer"), (8, 8, "global_buffer"),
                                               (16, 12, "by_value")], kernarg=32))
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    recorder.asm_hook(kernel, "k", (1, 1, 1), (64, 1, 1), 0, bytes(packed[:32]), lambda: None)
    assert recorder.launches == [] and "holds a device pointer" in recorder.skipped[0]


def test_a_by_value_pointer_to_memory_no_pointer_argument_reaches_is_not_recorded(tmp_path):
    scratch = 0x7F0000900000  # hipMalloc'd: not PyTorch's, and no pointer argument names it
    packed = bytearray(_copy_buffer()) + bytearray(16)
    struct.pack_into("<Q", packed, 16, scratch + 64)
    kernel = code_object(kernel_metadata("k", [(0, 8, "global_buffer"), (8, 8, "global_buffer"),
                                               (16, 8, "by_value")]))
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory, runtime_only={scratch: 4096})
    recorder.active = True
    recorder.asm_hook(kernel, "k", (1, 1, 1), (64, 1, 1), 0, bytes(packed[:24]), lambda: None)
    assert recorder.launches == [] and "holds a device pointer" in recorder.skipped[0]


def test_by_value_words_that_are_no_pointer_are_recorded(tmp_path):
    packed = bytearray(_copy_buffer()) + bytearray(16)
    struct.pack_into("<Q", packed, 16, 0x3F8000003F800000)  # two floats 1.0: not an address of anything
    kernel = code_object(kernel_metadata("k", [(0, 8, "global_buffer"), (8, 8, "global_buffer"),
                                               (16, 8, "by_value")]))
    recorder = _FakeRecorder(tmp_path, {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)})
    recorder.active = True
    recorder.asm_hook(kernel, "k", (1, 1, 1), (64, 1, 1), 0, bytes(packed[:24]), lambda: None)
    assert recorder.skipped == [] and len(recorder.launches) == 1


def test_an_asm_launch_with_a_nonzero_byte_in_no_declared_argument_is_not_recorded(tmp_path):
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    packed = bytearray(_copy_buffer())
    packed[200] = 7   # read by the handwritten code, declared by no argument
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    ran = []
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, bytes(packed),
                      lambda: ran.append(True))
    assert ran == [True] and recorder.launches == []
    assert "nonzero byte at offset 200, in no argument its metadata declares" in recorder.skipped[0]


def test_a_module_launch_with_a_nonzero_byte_in_no_declared_argument_is_not_recorded():
    import ctypes

    info = codeobject.kernels(copy_kernel())["_Z4copyPKfPfiS_"]

    def values(packed: bytes) -> list[bytes]:
        # hipModuleLaunchKernel's ``extra``: {BUFFER_POINTER, &buffer, BUFFER_SIZE, &size, END}
        buffer, size = ctypes.create_string_buffer(packed, len(packed)), ctypes.c_size_t(len(packed))
        extra = [1, ctypes.addressof(buffer), 2, ctypes.addressof(size), 3]
        return LaunchRecorder._values(info, None, extra)

    packed = bytearray(_copy_buffer())
    assert len(values(bytes(packed))) == len(info.explicit)
    packed[250] = 1   # the kernel receives it; replay would pass zero
    with pytest.raises(CaptureSkip, match="nonzero byte at offset 250"):
        values(bytes(packed))


def test_a_buffer_holding_a_device_address_is_not_recorded(tmp_path):
    table = 0x7F0000300000  # a tensor the launch does not name, live in the caching allocator
    for holder, address in ((_SOURCE, _DESTINATION + 4), (_DESTINATION, table + 16)):
        memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16), table: bytearray(64)}
        struct.pack_into("<Q", memory[holder], 8, address)
        recorder = _FakeRecorder(tmp_path / f"{holder:x}", memory)
        recorder.active = True
        ran = []
        recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                          lambda: ran.append(True))
        assert ran == [True] and recorder.launches == []
        assert f"a{holder:x} holds the device address 0x{address:x} at byte 8" in recorder.skipped[0]


def test_a_pointer_table_naming_a_hipmalloc_buffer_is_not_recorded(tmp_path, monkeypatch):
    from src.tools.arena_eval import launch_capture

    scratch = 0x7F0000900000  # hipMalloc'd: not PyTorch's, and no argument names it
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    struct.pack_into("<Q", memory[_SOURCE], 8, scratch + 64)
    recorder = _FakeRecorder(tmp_path, memory, runtime_only={scratch: 4096})
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert recorder.launches == []
    assert f"holds the device address 0x{scratch + 64:x} at byte 8" in recorder.skipped[0]
    # Words the runtime does not know are no addresses; more than the lookups cover leave it unrecorded.
    words = [0x100000000 + 16 * index for index in range(4)]
    memory = {_SOURCE: bytearray(struct.pack("<4Q", *words)), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path / "unknown", memory)
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert recorder.skipped == [] and len(recorder.launches) == 1
    monkeypatch.setattr(launch_capture, "RUNTIME_LOOKUPS", 3)
    recorder = _FakeRecorder(tmp_path / "many", memory)
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert recorder.launches == [] and "than 3 lookups cover" in recorder.skipped[0]


def test_a_device_address_at_offset_four_of_a_buffer_is_found(tmp_path):
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    struct.pack_into("<Q", memory[_SOURCE], 4, _DESTINATION + 4)   # a packed { int n; void* p; }
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert recorder.launches == []
    assert f"holds the device address 0x{_DESTINATION + 4:x} at byte 4" in recorder.skipped[0]


def test_buffer_words_that_are_no_device_address_are_recorded(tmp_path):
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    # Two floats 1.0, and the address just past the destination's block.
    struct.pack_into("<QQ", memory[_SOURCE], 0, 0x3F8000003F800000, _DESTINATION + 16)
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert recorder.skipped == [] and len(recorder.launches) == 1


def test_an_address_in_a_block_past_the_allocation_inside_it_is_found():
    from src.tools.arena_eval.launch_capture import embedded_address

    block, word = (0x7F0000100000, 0x7F0000101000), 0x7F0000100800
    data = {"a": bytes(8) + struct.pack("<Q", word)}
    # The allocation lies inside the block and ends before the word.
    assert embedded_address(data, [(0x7F0000100000, 0x7F0000100010), block]) == (
        f"a holds the device address 0x{word:x} at byte 8")
    assert embedded_address(data, [(0x7F0000100000, 0x7F0000100010)]) == ""
    assert embedded_address({"a": struct.pack("<Q", word)[:7]}, [block]) == ""   # no whole word


def test_a_triton_launch_whose_tensor_holds_another_tensors_address_is_not_recorded(tmp_path, monkeypatch):
    import inspect
    from types import SimpleNamespace

    import torch

    from src.tools.arena_eval.sanitize import _Capture

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [])
    values = torch.arange(8, dtype=torch.float32)
    table = torch.tensor([0, values.data_ptr() + 4], dtype=torch.int64)   # an array of pointers
    capture = _Capture(tmp_path)
    capture._hsa = None   # no HSA runtime here: only the launch's own allocations are looked for
    capture.active = True
    jit = SimpleNamespace(__name__="gather", signature=inspect.signature(lambda table, values: None))
    kernel = SimpleNamespace(name="gather_kernel", asm={"hsaco": b"\x7fELF gather"})
    assert capture.record(jit, (table, values), {}, (1,), lambda: kernel) is kernel
    assert capture.launches == []
    assert capture.skipped == [f"gather: a{table.untyped_storage().data_ptr():x} holds the device address "
                               f"0x{values.data_ptr() + 4:x} at byte 8, which replay does not relocate"]


def test_recording_limits_skip_launches_but_never_the_launch(tmp_path):
    memory = {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory, max_bytes=16)
    recorder.active = True
    ran = []
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (1, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                      lambda: ran.append(True))
    assert ran == [True] and recorder.launches == [] and "memory limit" in recorder.skipped[0]


def test_launches_overlapping_on_two_threads_are_not_recorded(tmp_path):
    import threading

    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    first_running, second_done = threading.Event(), threading.Event()

    def first_launch():
        first_running.set()
        assert second_done.wait(10)  # another thread launches while this one is in flight

    thread = threading.Thread(target=recorder.asm_hook, args=(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1),
                                                              (64, 1, 1), 0, _copy_buffer(), first_launch))
    thread.start()
    assert first_running.wait(10)
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(),
                      lambda: memory[_DESTINATION].__setitem__(slice(None), memory[_SOURCE]))
    second_done.set()
    thread.join(10)
    # Either snapshot could hold the other launch's writes: neither is recorded, and both say why.
    assert recorder.launches == []
    assert any("launched while another thread's launch was in flight" in item for item in recorder.skipped)
    assert any("was launched on another thread while it ran" in item for item in recorder.skipped)
    # The recorder is usable again once nothing is in flight.
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    assert len(recorder.launches) == 1


def test_a_skipped_overlapping_launch_stays_in_flight_until_it_returns(tmp_path):
    import threading

    memory = {_SOURCE: bytearray(range(16)), _DESTINATION: bytearray(16)}
    recorder = _FakeRecorder(tmp_path, memory)
    recorder.active = True
    events = {name: threading.Event() for name in ("a_running", "a_go", "b_running", "b_go")}

    def launch(running, go):
        def run():
            events[running].set()
            assert events[go].wait(10)
        return run

    def start(running, go):
        thread = threading.Thread(target=recorder.asm_hook, args=(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1),
                                                                  (64, 1, 1), 0, _copy_buffer(),
                                                                  launch(running, go)))
        thread.start()
        assert events[running].wait(10)
        return thread

    a = start("a_running", "a_go")
    b = start("b_running", "b_go")  # overlaps A: neither is recorded
    events["a_go"].set()
    a.join(10)
    # B is still dispatching, so C's snapshots could hold B's writes: C is not recorded either.
    recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(), lambda: None)
    events["b_go"].set()
    b.join(10)
    assert recorder.launches == [] and len(recorder.skipped) == 3


@pytest.mark.parametrize("api,name,by_stub", [(10, "hipLaunchCooperativeKernel", True),
                                              (17, "hipGraphLaunch", False),
                                              (19, "hipHccModuleLaunchKernel", False),
                                              (20, "hipLaunchKernel_spt", True)])
def test_a_launch_through_an_api_that_is_not_recorded_is_listed(tmp_path, monkeypatch, api, name, by_stub):
    import src.tools.arena_eval.launch_capture as launch_capture

    recorder = _FakeRecorder(tmp_path, {})
    recorder.active = True
    recorder.library = "/role/extension.so"
    monkeypatch.setattr(launch_capture, "_library_of",
                        lambda address: {1: "/role/extension.so", 2: "/torch/lib/libtorch_hip.so",
                                         3: "/role/extension.so"}.get(address, ""))
    dims = (ctypes.c_uint * 6)()
    # The role's own launch is listed; PyTorch's is not the role's.
    recorder._on_launch(0, api, 1 if by_stub else 0, dims, 0, None, None, None, 0, 3)
    recorder._on_launch(1, api, 1 if by_stub else 0, dims, 0, None, None, None, 0, 3)
    recorder._on_launch(0, api, 9 if by_stub else 0, dims, 0, None, None, None, 0, 2)
    recorder._on_launch(1, api, 9 if by_stub else 0, dims, 0, None, None, None, 0, 2)
    assert recorder.skipped == [f"{name}: a launch through this API is not recorded"]
    assert recorder.launches == [] and recorder._inflight == {}
    # A stub's kernel is in the extension's code objects; a graph's kernels are not known to any tool.
    assert recorder.unidentified == ([] if by_stub else
                                     [f"{name}: a launch whose code object is not known (the API names no single "
                                      "kernel)"])


def test_a_module_launch_whose_code_object_is_unknown_leaves_every_tool_unverified(tmp_path, monkeypatch):
    import src.tools.arena_eval.launch_capture as launch_capture

    recorder = _FakeRecorder(tmp_path, {})
    recorder.active = True
    monkeypatch.setattr(launch_capture, "_library_of", lambda address: "/role/runtime.so" if address == 3 else "")

    def unknown(function):
        raise CaptureSkip("a module launch whose code object was loaded before recording began")

    monkeypatch.setattr(recorder, "_module_kernel", unknown)
    dims = (ctypes.c_uint * 6)()
    recorder._on_launch(0, 1, 7, dims, 0, None, None, None, 0, 3)  # hipModuleLaunchKernel
    recorder._on_launch(1, 1, 7, dims, 0, None, None, None, 0, 3)
    assert recorder.unidentified == ["hipModuleLaunchKernel: a launch whose code object is not known (a module "
                                     "launch whose code object was loaded before recording began)"]
    assert recorder.launches == [] and len(recorder.skipped) == 1


def test_the_code_object_of_an_unrecorded_module_launch_is_kept_for_waitcheck(tmp_path, monkeypatch):
    import src.tools.arena_eval.launch_capture as launch_capture

    recorder = _FakeRecorder(tmp_path, {})
    recorder.active = True
    monkeypatch.setattr(launch_capture, "_library_of", lambda address: "/role/runtime.so" if address == 3 else "")
    data = copy_kernel()
    monkeypatch.setattr(recorder, "_module_kernel",
                        lambda function: (data, codeobject.kernels(data)["_Z4copyPKfPfiS_"]))
    dims = (ctypes.c_uint * 6)()
    recorder._on_launch(0, 11, 7, dims, 0, None, None, None, 0, 3)  # hipModuleLaunchCooperativeKernel
    recorder._on_launch(1, 11, 7, dims, 0, None, None, None, 0, 3)
    digest = hashlib.sha256(data).hexdigest()
    assert recorder.module_objects == {digest: data}
    # Its function handle names the kernel, so Waitcheck still checks only the kernels launched from the module.
    assert recorder.module_kernels == {digest: {"_Z4copyPKfPfiS_"}}
    assert recorder.unidentified == [] and recorder.unrecorded_launches == 1 and recorder.launches == []
    assert recorder.skipped == ["hipModuleLaunchCooperativeKernel: a launch through this API is not recorded"]


def test_a_failed_launch_is_not_recorded(tmp_path):
    recorder = _FakeRecorder(tmp_path, {_SOURCE: bytearray(16), _DESTINATION: bytearray(16)})
    recorder.active = True

    def fail():
        raise RuntimeError("launch failed")

    with pytest.raises(RuntimeError):
        recorder.asm_hook(copy_kernel(), "_Z4copyPKfPfiS_", (2, 1, 1), (64, 1, 1), 0, _copy_buffer(), fail)
    assert recorder.launches == [] and "the launch raised RuntimeError" in recorder.skipped[0]


def test_an_inactive_recorder_only_runs_the_launch(tmp_path):
    recorder = _FakeRecorder(tmp_path, {})
    assert recorder.asm_hook(b"", "k", (1, 1, 1), (1, 1, 1), 0, b"", lambda: "ran") == "ran"
    assert recorder.launches == [] and recorder.skipped == []


def test_arguments_are_read_from_kernel_params_or_the_extra_buffer():
    info = codeobject.kernels(copy_kernel())["_Z4copyPKfPfiS_"]
    values = [ctypes.c_uint64(_SOURCE), ctypes.c_uint64(_DESTINATION), ctypes.c_int32(7), ctypes.c_uint64(0)]
    params = (ctypes.c_void_p * 4)(*[ctypes.cast(ctypes.pointer(value), ctypes.c_void_p) for value in values])
    from_params = LaunchRecorder._values(info, params, None)
    assert from_params[2] == struct.pack("<i", 7) and int.from_bytes(from_params[1], "little") == _DESTINATION

    packed = ctypes.create_string_buffer(_copy_buffer(count=7), 256)
    size = ctypes.c_size_t(256)
    extra = (ctypes.c_void_p * 5)(1, ctypes.cast(packed, ctypes.c_void_p), 2,
                                  ctypes.cast(ctypes.pointer(size), ctypes.c_void_p), 3)
    assert LaunchRecorder._values(info, None, extra) == from_params
    with pytest.raises(CaptureSkip):
        _from_buffer(info.explicit, b"\0" * 20)


def test_ext_module_launch_geometry_is_given_in_work_items():
    assert LaunchRecorder._geometry(2, [256, 2, 1, 64, 1, 1]) == ((4, 2, 1), (64, 1, 1))
    assert LaunchRecorder._geometry(1, [4, 2, 1, 64, 1, 1]) == ((4, 2, 1), (64, 1, 1))
    with pytest.raises(CaptureSkip):
        LaunchRecorder._geometry(2, [100, 1, 1, 64, 1, 1])


# --------------------------------------------------------------- capsules


def recorded_copy_capsule(tmp_path: Path) -> Path:
    recorder = _record_copy(tmp_path, _copy_buffer())
    directory = recorder.output / recorder.launches[0]["directory"]
    return build_capsule(directory, manifest={"case": "t1", "seed": 3, "role": "candidate"}, task_id="t",
                         image_digest="sha256:image", rocm_version="10.0.0", framework_version="hip")


def test_a_recorded_hip_launch_becomes_a_validated_replay_capsule(tmp_path):
    capsule = ReplayCapsule.load(recorded_copy_capsule(tmp_path), verify_files=True)
    assert capsule.producer.adapter == "hip_launch"
    assert capsule.code_object.kernel_name == "_Z4copyPKfPfiS_"
    assert capsule.launch.grid == (2, 1, 1) and capsule.launch.block == (64, 1, 1)
    assert [(argument.kind, argument.ref) for argument in capsule.abi] == [
        ("pointer", f"a{_SOURCE:x}"), ("pointer", f"a{_DESTINATION:x}"), ("bytes", None), ("implicit", "null")]
    assert capsule.abi[2].bytes_hex == struct.pack("<i", 4).hex()
    assert capsule.target.code_object_version == 5 and capsule.target.xnack is False


def _edit_record(directory: Path, change) -> None:
    path = directory / "launch.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


@pytest.mark.parametrize("change,message", [
    (lambda record: record["arguments"][2].update(offset=20), "disagrees"),
    (lambda record: record["arguments"].pop(), "arguments"),
    (lambda record: record["arguments"][2].update(bytes_hex="00"), "bytes"),
    (lambda record: record.update(kernel_name="other"), "not described"),
    (lambda record: record.update(code_object_sha256="0" * 64), "hash"),
    # A pointer slot passed as raw bytes would hand the replay the captured address unrelocated.
    (lambda record: record["arguments"][1].update(kind="bytes", bytes_hex=struct.pack("<Q", _DESTINATION).hex()),
     "metadata declares a global_buffer of 8 bytes"),
    # A scalar slot read as a pointer would relocate a value.
    (lambda record: record["arguments"][2].update(kind="null"), "metadata declares a by_value"),
])
def test_a_hip_launch_record_that_disagrees_with_its_code_object_is_rejected(tmp_path, change, message):
    recorder = _record_copy(tmp_path, _copy_buffer())
    directory = recorder.output / recorder.launches[0]["directory"]
    _edit_record(directory, change)
    with pytest.raises(CapsuleValidationError, match=message):
        build_capsule(directory, manifest={}, task_id="t", image_digest="d", rocm_version="r", framework_version="f")


@pytest.mark.parametrize("language", ["flydsl", "asm"])
def test_module_loads_supply_the_code_a_language_observer_missed(tmp_path, language):
    from src.tools.arena_eval.sanitize import _add_module_code_objects

    data = copy_kernel()
    digest = hashlib.sha256(data).hexdigest()
    manifest = {"code_objects": [], "skipped": []}
    _add_module_code_objects(manifest, {digest: data}, tmp_path, language, {digest: {"_Z4copyPKfPfiS_"}})
    # Every launched module's code is there: nothing is missing. Waitcheck
    # reads only the kernels launched from it.
    assert manifest["skipped"] == [] and [item["sha256"] for item in manifest["code_objects"]] == [digest]
    assert manifest["code_objects"][0]["kernels"] == ["_Z4copyPKfPfiS_"]
    assert (tmp_path / manifest["code_objects"][0]["code_object"]).read_bytes() == data
    empty = {"code_objects": [], "skipped": []}
    _add_module_code_objects(empty, {}, tmp_path, language)
    assert len(empty["skipped"]) == 1

    # An object the observer listed whole is narrowed to the launched kernels,
    # unless some launch went unrecorded (no per-module record is passed).
    observed = {"code_objects": [{"code_object": "observed.co", "sha256": digest, "kernels": None}], "skipped": []}
    _add_module_code_objects(observed, {digest: data}, tmp_path, language, {digest: {"_Z4copyPKfPfiS_"}})
    assert [item["kernels"] for item in observed["code_objects"]] == [["_Z4copyPKfPfiS_"]]
    whole = {"code_objects": [{"code_object": "observed.co", "sha256": digest, "kernels": None}], "skipped": []}
    _add_module_code_objects(whole, {digest: data}, tmp_path, language, None)
    assert [item["kernels"] for item in whole["code_objects"]] == [None]


def test_a_hip_extension_object_stays_whole_after_a_module_load_of_it(tmp_path):
    from src.tools.arena_eval.sanitize import _add_module_code_objects

    data = copy_kernel()
    digest = hashlib.sha256(data).hexdigest()
    manifest = {"code_objects": [{"code_object": "unbundled.co", "sha256": digest, "kernels": None}], "skipped": []}
    _add_module_code_objects(manifest, {digest: data}, tmp_path, "hip", {digest: {"_Z4copyPKfPfiS_"}})
    assert [item["kernels"] for item in manifest["code_objects"]] == [None]
