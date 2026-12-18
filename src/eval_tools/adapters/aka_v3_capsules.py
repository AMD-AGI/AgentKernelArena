"""Build replay capsules from a schema-v3 capture.

The workspace runner's ``sanitize capture`` lane records each launch of one
call: the kernel's code object, the launch geometry, every argument, and each
allocation the launch can reach before and after it ran. This module turns one
launch record into a validated :class:`~.replay_capsule.ReplayCapsule`:

* a Triton/Gluon record (from Triton's launcher) through the same ABI lowering
  as the ``triton_aot`` adapter;
* a HIP-runtime record (HIP extensions, FlyDSL, ``aka_asm``) through the
  ``hip_launch`` adapter, which re-reads the argument layout from the code
  object's own metadata and checks the record against it.

Either way a replay reconstructs that exact dispatch, and the Volta launch
description is derived from the same capsule.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from .replay_capsule import (
    AllocationSpec,
    CapsuleValidationError,
    CaseSpec,
    CodeObjectSpec,
    ProducerSpec,
    ReplayCapsule,
    TargetSpec,
)
from .replay_capsule import AbiArgument, LaunchSpec, ScratchSpec
from .triton_aot import extract_triton_aot

CAPTURE_SCHEMA = 1
HIP_RUNTIME_RECORDER = "hip_runtime"
ADAPTERS = {"triton_aot": "1", "hip_launch": "1"}
# Code object ABI version byte (ELF e_ident[EI_ABIVERSION]) -> AMDHSA version.
_ABI_TO_CODE_OBJECT = {2: 4, 3: 5, 4: 6}
_EF_AMDGPU_FEATURE_XNACK = 0x300
_EF_AMDGPU_FEATURE_XNACK_ON = 0x300


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_object_target(data: bytes) -> tuple[int, bool]:
    """(AMDHSA code object version, xnack-on) from an AMDGPU ELF header."""

    if data[:4] != b"\x7fELF":
        raise CapsuleValidationError("code object is not an ELF file")
    version = _ABI_TO_CODE_OBJECT.get(data[8])
    if version is None:
        raise CapsuleValidationError(f"unsupported AMDHSA ABI version byte {data[8]}")
    flags = int.from_bytes(data[0x30:0x34], "little")
    return version, (flags & _EF_AMDGPU_FEATURE_XNACK) == _EF_AMDGPU_FEATURE_XNACK_ON


def load_manifest(capture_dir: Path) -> dict:
    manifest = json.loads((capture_dir / "capture.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != CAPTURE_SCHEMA:
        raise CapsuleValidationError("capture.json has an unsupported schema")
    return manifest


def _constant_key(raw: str) -> Any:
    value = json.loads(raw)
    return tuple(value) if isinstance(value, list) else value


def _triton_source(record: Mapping[str, Any]) -> tuple[SimpleNamespace, dict[int, tuple[str, int]], dict[int, Any]]:
    """A Triton launch record's compiled source (signature, constants, argument names), pointer bindings
    and scalar values, keyed by argument position."""
    pointer_bindings: dict[int, tuple[str, int]] = {}
    scalar_values: dict[int, Any] = {}
    for argument in record["arguments"]:
        index = int(argument["index"])
        if argument["kind"] == "tensor":
            pointer_bindings[index] = (str(argument["allocation"]), int(argument["byte_offset"]))
        elif argument["kind"] == "value":
            value = argument["value"]
            scalar_values[index] = int(value) if isinstance(value, bool) else value
    source = SimpleNamespace(
        signature=dict(record["signature"]),
        constants={_constant_key(key): value for key, value in record["constants"].items()},
        fn=SimpleNamespace(arg_names=list(record["arg_names"])),
    )
    return source, pointer_bindings, scalar_values


def triton_launch_abi(record: Mapping[str, Any]) -> tuple[AbiArgument, ...]:
    """The lowered launcher ABI a Triton launch record gives, slot by slot, as its capsule is built."""
    from .triton_aot import source_abi

    source, pointer_bindings, scalar_values = _triton_source(record)
    return source_abi(source, pointer_bindings=pointer_bindings, scalar_values=scalar_values)


# The argument kinds the HIP recorder relocates (``launch_capture._POINTER_KINDS``).
_POINTER_KINDS = frozenset({"global_buffer"})


def _codeobject():
    """The framework's metadata reader (``src/tools/arena_eval/codeobject.py``), shared with the runner."""
    from src.tools.arena_eval import codeobject

    return codeobject


def captured_file(launch_dir: Path, name: object, byte_size: int | None = None) -> Path:
    """A file a launch record names: a regular file inside the launch directory, of its recorded size."""
    relative = Path(str(name))
    if not str(name) or relative.is_absolute() or ".." in relative.parts:
        raise CapsuleValidationError(f"the record names {name!r}, which is not inside its launch directory")
    path = launch_dir / relative
    root = launch_dir.resolve()
    for parent in (path, *path.parents):
        if parent == launch_dir:
            break
        if parent.is_symlink():
            raise CapsuleValidationError(f"the record's {name} is a symbolic link")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise CapsuleValidationError(f"the record's {name} is not a regular file in its launch directory")
    if byte_size is not None and path.stat().st_size != byte_size:
        raise CapsuleValidationError(f"the record's {name} holds {path.stat().st_size} bytes, not {byte_size}")
    return path


def captured_allocations(launch_dir: Path, record: Mapping[str, Any],
                         referenced: set[str]) -> tuple[AllocationSpec, ...]:
    """The capsule's allocations for a launch record: those its arguments reach, with their blobs' hashes."""
    allocations = []
    for item in record["allocations"]:
        if item["id"] not in referenced:
            continue
        size = int(item["byte_size"])
        before = captured_file(launch_dir, item["before_blob"], size)
        expected = captured_file(launch_dir, item["expected_blob"], size)
        allocations.append(AllocationSpec(
            id=item["id"], byte_size=size, before_blob=item["before_blob"],
            before_sha256=_sha256(before), expected_blob=item["expected_blob"],
            expected_sha256=_sha256(expected), alignment=256))
    if not allocations:
        raise CapsuleValidationError("the launch reaches no captured allocation")
    return tuple(allocations)


def hip_launch_abi(record: Mapping[str, Any], data: bytes) -> tuple[AbiArgument, ...]:
    """One ABI entry per explicit kernel argument, checked against the code object's metadata."""
    kernels = _codeobject().kernels(data)
    info = kernels.get(record["kernel_name"])
    if info is None:
        raise CapsuleValidationError(f"{record['kernel_name']} is not described by the captured code object")
    explicit = info.explicit
    arguments = record["arguments"]
    if len(arguments) != len(explicit):
        raise CapsuleValidationError(f"the record has {len(arguments)} arguments; the kernel takes {len(explicit)}")
    abi = []
    for index, (argument, declared) in enumerate(zip(arguments, explicit)):
        if (int(argument["index"]), int(argument["offset"]), int(argument["size"])) != \
                (index, declared.offset, declared.size):
            raise CapsuleValidationError(f"argument {index} disagrees with the kernel's metadata")
        name = f"arg{index}"
        # The recorder decodes an argument as a pointer exactly when the
        # metadata declares an 8-byte global buffer; any other reading would
        # pass an address unrelocated, or relocate a value.
        declared_pointer = declared.value_kind in _POINTER_KINDS and declared.size == 8
        if (argument["kind"] in ("pointer", "null")) != declared_pointer:
            raise CapsuleValidationError(f"argument {index} is recorded as {argument['kind']!r}; the kernel's "
                                         f"metadata declares a {declared.value_kind} of {declared.size} bytes")
        if argument["kind"] == "pointer":
            if declared.size != 8:
                raise CapsuleValidationError(f"pointer argument {index} is not 8 bytes")
            abi.append(AbiArgument(index=index, name=name, kind="pointer", c_type="pointer", size=8,
                                   ref=str(argument["allocation"]), byte_offset=int(argument["byte_offset"])))
        elif argument["kind"] == "null":
            abi.append(AbiArgument(index=index, name=name, kind="implicit", c_type="pointer", size=8, ref="null"))
        elif argument["kind"] == "bytes":
            payload = bytes.fromhex(str(argument["bytes_hex"]))
            if len(payload) != declared.size:
                raise CapsuleValidationError(f"argument {index} holds {len(payload)} bytes, not {declared.size}")
            abi.append(AbiArgument(index=index, name=name, kind="bytes", c_type="bytes", size=declared.size,
                                   bytes_hex=payload.hex()))
        else:
            raise CapsuleValidationError(f"argument {index} has an unknown kind {argument['kind']!r}")
    if not abi:
        raise CapsuleValidationError("a kernel without arguments writes no observable output")
    return tuple(abi)


def build_capsule(
    launch_dir: Path,
    *,
    manifest: Mapping[str, Any],
    task_id: str,
    image_digest: str,
    rocm_version: str,
    framework_version: str,
    gpu_arch: str = "gfx950",
) -> Path:
    """Write ``capsule.json`` beside one launch record and return its path."""

    record = json.loads((launch_dir / "launch.json").read_text(encoding="utf-8"))
    if record.get("recorder") == HIP_RUNTIME_RECORDER:
        return _build_hip_launch_capsule(launch_dir, record, manifest=manifest, task_id=task_id,
                                         image_digest=image_digest, rocm_version=rocm_version,
                                         framework_version=framework_version, gpu_arch=gpu_arch)
    data = captured_file(launch_dir, record["hsaco"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["hsaco_sha256"]:
        raise CapsuleValidationError("captured HSACO hash does not match its record")
    code_object_version, xnack = code_object_target(data)
    source, pointer_bindings, scalar_values = _triton_source(record)
    compiled = SimpleNamespace(asm={"hsaco": data}, name=record["kernel_name"], metadata=dict(record["metadata"]),
                               src=source)
    staging = launch_dir / "aot"
    artifact = extract_triton_aot(compiled, staging, grid=record["grid"], pointer_bindings=pointer_bindings,
                                  scalar_values=scalar_values)
    if artifact.hsaco_sha256 != record["hsaco_sha256"]:
        raise CapsuleValidationError("lowered HSACO differs from the captured one")
    referenced = {argument.ref for argument in artifact.abi if argument.kind == "pointer"}
    allocations = captured_allocations(launch_dir, record, referenced)
    capsule = ReplayCapsule(
        schema_version=1,
        producer=ProducerSpec(adapter="triton_aot", adapter_version="1", framework_version=framework_version,
                              image_digest=image_digest, rocm_version=rocm_version),
        target=TargetSpec(gpu_arch=gpu_arch, xnack=xnack, code_object_version=code_object_version),
        case=CaseSpec(task_id=task_id, case_id=str(manifest.get("case")), seed=manifest.get("seed"),
                      candidate_scope=str(manifest.get("role", "candidate"))),
        code_object=CodeObjectSpec(path=record["hsaco"], sha256=record["hsaco_sha256"],
                                   kernel_name=record["kernel_name"]),
        launch=artifact.launch,
        abi=artifact.abi,
        allocations=allocations,
        scratch=artifact.scratch,
        dispatch_count=1,
        base_dir=launch_dir,
    )
    capsule.validate()
    path = launch_dir / "capsule.json"
    capsule.dump(path)
    ReplayCapsule.load(path, verify_files=True)
    return path


def _build_hip_launch_capsule(launch_dir: Path, record: Mapping[str, Any], *, manifest: Mapping[str, Any],
                              task_id: str, image_digest: str, rocm_version: str, framework_version: str,
                              gpu_arch: str) -> Path:
    data = captured_file(launch_dir, record["code_object"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["code_object_sha256"]:
        raise CapsuleValidationError("captured code object hash does not match its record")
    code_object_version, xnack = code_object_target(data)
    abi = hip_launch_abi(record, data)
    referenced = {argument.ref for argument in abi if argument.kind == "pointer" and argument.ref}
    capsule = ReplayCapsule(
        schema_version=1,
        producer=ProducerSpec(adapter="hip_launch", adapter_version=ADAPTERS["hip_launch"],
                              framework_version=framework_version, image_digest=image_digest,
                              rocm_version=rocm_version),
        target=TargetSpec(gpu_arch=gpu_arch, xnack=xnack, code_object_version=code_object_version),
        case=CaseSpec(task_id=task_id, case_id=str(manifest.get("case")), seed=manifest.get("seed"),
                      candidate_scope=str(manifest.get("role", "candidate"))),
        code_object=CodeObjectSpec(path=record["code_object"], sha256=record["code_object_sha256"],
                                   kernel_name=record["kernel_name"]),
        launch=LaunchSpec(grid=tuple(int(v) for v in record["grid"]), block=tuple(int(v) for v in record["block"]),
                          dynamic_smem_bytes=int(record.get("dynamic_shared_bytes", 0))),
        abi=abi,
        allocations=captured_allocations(launch_dir, record, referenced),
        scratch=ScratchSpec(),
        dispatch_count=1,
        base_dir=launch_dir,
    )
    capsule.validate()
    out = launch_dir / "capsule.json"
    capsule.dump(out)
    ReplayCapsule.load(out, verify_files=True)
    return out


def launch_code_object_sha256(launch: Mapping[str, Any]) -> str:
    """The SHA-256 of a manifest launch entry's code object (either recorder)."""
    return str(launch.get("code_object_sha256") or launch.get("hsaco_sha256") or "")


__all__ = ["ADAPTERS", "CAPTURE_SCHEMA", "HIP_RUNTIME_RECORDER", "build_capsule", "captured_allocations",
           "captured_file", "code_object_target", "hip_launch_abi", "launch_code_object_sha256", "load_manifest",
           "triton_launch_abi"]
