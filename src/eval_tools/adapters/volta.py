"""Image-owned Volta ISA verification of one captured kernel launch.

Volta (``volta solve``) symbolically executes an AMDGPU kernel's ISA for one
launch and checks it for LDS races, barrier-epoch violations, reads of
registers with a pending load, and out-of-bounds LDS and global accesses. It
takes the kernel as assembly source and the launch as a JSON description:
grid, block, dynamic LDS, the global arrays the kernel can reach, and the
complete kernel-argument segment as a list of pointer and 32-bit words.

This module derives both from a validated replay capsule, so Volta analyses
the exact code object and arguments the GPU ran:

* :func:`assembly` rebuilds an assemblable ``.s`` from the code object (the
  disassembled text with branch labels, each kernel descriptor and the
  metadata note);
* :func:`launch_config` lays out one array per allocation the arguments point
  into and writes the kernel-argument segment, with the hidden arguments a HIP launch
  fills (block counts, group sizes, grid dimensions, dynamic LDS size);
* :func:`run` runs Volta with an address-space and CPU-time limit, retrying
  under a larger memory tier when it runs out of memory.

Volta's verdict is judged by the scoring process (``plugins/volta.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import signal
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .replay_capsule import ReplayCapsule

ARRAY_ALIGNMENT = 1 << 32
# Concrete values are given for small input arrays, so loaded indices and
# offsets stay concrete instead of making every dependent access symbolic.
CONTENTS_LIMIT_WORDS = 1 << 16
MEMORY_TIERS = (4 << 30, 16 << 30)
CPU_SECONDS = 120
# The most report a run may write; a longer one stops it and the run is unverified.
LOG_LIMIT_BYTES = 64 << 20
_ROCM_LLVM = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm" / "bin"
_INSTRUCTION = re.compile(r"^\s+(\S.*?)\s*// ([0-9A-Fa-f]+): [0-9A-Fa-f ]+(?:<[^>]*>)?$")
_BRANCH = re.compile(r"^(s_branch|s_cbranch_\w+|s_call_b64\s+s\[\d+:\d+\],)\s+(\d+)$")
_SYMTAB = 2
_DESCRIPTOR_BYTES = 64
_RSRC2_OFFSET = 52


class VoltaInputError(ValueError):
    """The launch cannot be described to Volta."""


def _tool(name: str) -> str:
    path = _ROCM_LLVM / name
    if not path.is_file():
        raise VoltaInputError(f"ROCm's {name} is not installed at {path}")
    return str(path)


def _run_tool(*argv: str, deadline: float | None = None) -> str:
    timeout = 300.0 if deadline is None else max(1.0, min(300.0, deadline - time.monotonic()))
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=timeout).stdout


def _descriptors(code_object: bytes) -> dict[str, bytes]:
    section_offset = struct.unpack_from("<Q", code_object, 0x28)[0]
    entry_size, n_sections = struct.unpack_from("<HH", code_object, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", code_object, section_offset + i * entry_size)
                for i in range(n_sections)]
    descriptors = {}
    for _, kind, _, _, offset, size, link, _, _, symbol_size in sections:
        if kind != _SYMTAB or not symbol_size:
            continue
        names = sections[link][4]
        for at in range(offset, offset + size, symbol_size):
            name_at, _, _, index, value, extent = struct.unpack_from("<IBBHQQ", code_object, at)
            name = code_object[names + name_at:code_object.index(b"\0", names + name_at)].decode()
            if name.endswith(".kd") and extent == _DESCRIPTOR_BYTES and index < len(sections):
                start = sections[index][4] + value - sections[index][3]
                descriptors[name[:-3]] = code_object[start:start + _DESCRIPTOR_BYTES]
    return descriptors


# EF_AMDGPU_MACH, the low byte of an AMDGPU ELF's e_flags, of the processors
# the launch-replay tools run on.
_ELF_MACH = {0x03F: "gfx90a", 0x04C: "gfx942", 0x04F: "gfx950"}


def elf_target(code_object: bytes) -> str:
    """The target ID an AMDGPU ELF's header names, as ``amdhsa.target`` spells it.

    Code objects assembled without metadata naming a target (the vendored asm
    kernels, for one) still name the processor and the xnack and sramecc
    settings in ``e_flags`` (code object v4 and later).
    """
    if code_object[:4] != b"\x7fELF" or len(code_object) < 0x34:
        raise VoltaInputError("the code object is not an ELF file")
    flags = struct.unpack_from("<I", code_object, 0x30)[0]
    processor = _ELF_MACH.get(flags & 0xFF)
    if processor is None:
        raise VoltaInputError(f"the code object's ELF header names an unsupported processor {flags & 0xFF:#x}")
    features = ""
    for name, shift in (("sramecc", 10), ("xnack", 8)):  # 1 any, 2 off, 3 on
        setting = (flags >> shift) & 0x3
        features += {2: f":{name}-", 3: f":{name}+"}.get(setting, "")
    return f"amdgcn-amd-amdhsa--{processor}{features}"


def processor(target: str) -> str:
    """The processor a target ID names: its triple's last field, without features.

    Clang leaves the triple's environment empty (``amdgcn-amd-amdhsa--gfx950``);
    MLIR-based compilers such as FlyDSL's spell it ``unknown``
    (``amdgcn-amd-amdhsa-unknown-gfx950``).
    """
    return target.partition(":")[0].rpartition("-")[2]


def assembly(code_object: bytes, *, deadline: float | None = None) -> str:
    """An assembly source equivalent to ``code_object`` (one AMDHSA ELF), as Volta reads it.

    ``deadline`` (a ``time.monotonic()`` value) bounds the LLVM tools it runs.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "kernel.co")
        path.write_bytes(code_object)
        notes = _run_tool(_tool("llvm-readobj"), "--notes", str(path), deadline=deadline)
        if "---\n" not in notes or "\n...\n" not in notes:
            raise VoltaInputError("the code object has no readable AMDGPU metadata note")
        metadata = notes[notes.index("---\n"):notes.index("\n...\n") + 5]
        target_match = re.search(r"amdhsa\.target:\s+(\S+)", metadata)
        target = target_match[1].strip("'\"") if target_match is not None else elf_target(code_object)
        mcpu = f"--mcpu={processor(target)}"
        # ``-z``: a run of zero bytes is code like any other (0x00000000 is an
        # instruction); without it objdump prints "..." and the words vanish.
        text = _run_tool(_tool("llvm-objdump"), "-d", "-z", mcpu, str(path), deadline=deadline)
        rodata = _run_tool(_tool("llvm-objdump"), "-d", "-j", ".rodata", mcpu, str(path), deadline=deadline)
    lines = [f'\t.amdgcn_target "{target}"', "\t.text"]
    functions: list[tuple[str, list[tuple[int, str]]]] = []
    for function in re.split(r"\n(?=[0-9a-f]{16} <)", text)[1:]:
        head, *body = function.strip("\n").splitlines()
        name_match = re.match(r"[0-9a-f]{16} <(.*)>:$", head)
        if name_match is None:
            raise VoltaInputError(f"cannot read the disassembly heading {head!r}")
        name = name_match[1]
        instructions = []
        for line in body:
            if not line.strip():
                continue
            if line.strip() == "...":
                raise VoltaInputError(f"{name}: the disassembly skipped bytes")
            found = _INSTRUCTION.match(line)
            if found is None:
                raise VoltaInputError(f"{name}: cannot read the disassembly line {line.strip()!r}")
            instructions.append((int(found[2], 16), found[1]))
        functions.append((name, instructions))
    # A branch or call may land in another function (a device function the
    # kernel calls): its label is defined there, or the target is its symbol.
    owner = {address: name for name, instructions in functions for address, _ in instructions}
    entries = {instructions[0][0]: name for name, instructions in functions if instructions}
    targets: dict[str, set[int]] = {name: set() for name, _ in functions}
    rewritten = []
    for name, instructions in functions:
        body = []
        for address, instruction in instructions:
            branch = _BRANCH.match(instruction)
            if branch is not None:
                offset = int(branch[2])
                target_address = address + 4 + 4 * (offset - (0x10000 if offset >= 0x8000 else 0))
                if branch[1].startswith("s_call") and target_address in entries:
                    label = entries[target_address]
                else:
                    holder = owner.get(target_address, name)
                    targets[holder].add(target_address)
                    label = f".L{holder}_{target_address:x}"
                instruction = f"{branch[1]} {label}"
            body.append((address, instruction))
        rewritten.append((name, body))
    for name, body in rewritten:
        lines += [f"\t.globl {name}", f"\t.type {name},@function", f"{name}:"]
        for address, instruction in body:
            if address in targets[name]:
                lines.append(f".L{name}_{address:x}:")
            lines.append(f"\t{instruction}")
        lines.append(f".Lfunc_end_{name}:")
    lines.append("\t.rodata")
    descriptors = _descriptors(code_object)
    for block in re.findall(r"^\.amdhsa_kernel .*?^\.end_amdhsa_kernel", rodata, re.MULTILINE | re.DOTALL):
        if ".amdhsa_user_sgpr_count" not in block:
            descriptor = descriptors.get(block.split()[1])
            if descriptor is None:
                raise VoltaInputError(f"no kernel descriptor for {block.split()[1]}")
            rsrc2 = struct.unpack_from("<I", descriptor, _RSRC2_OFFSET)[0]
            block = block.replace("\n.end_amdhsa_kernel",
                                  f"\n\t.amdhsa_user_sgpr_count {(rsrc2 >> 1) & 0x1F}\n.end_amdhsa_kernel")
        lines.append(block)
    lines += ["\t.amdgpu_metadata", metadata.rstrip("\n"), "\t.end_amdgpu_metadata"]
    return "\n".join(lines) + "\n"


def _hidden_value(kind: str, grid: Sequence[int], block: Sequence[int], dynamic_lds: int) -> int | None:
    if kind.startswith("hidden_block_count_"):
        return grid["xyz".index(kind[-1])]
    if kind.startswith("hidden_group_size_"):
        return block["xyz".index(kind[-1])]
    if kind == "hidden_grid_dims":
        return 3
    if kind == "hidden_dynamic_lds_size":
        return dynamic_lds
    return None


def kernel_arguments(info: Any, grid: Sequence[int], block: Sequence[int], dynamic_lds: int,
                     pointers: Mapping[int, str], values: Mapping[int, bytes]) -> list[dict[str, Any]]:
    """Volta's ``params``: the whole kernel-argument segment as pointer and 32-bit words.

    ``pointers`` maps an argument offset to the array it points at, ``values``
    an offset to the argument's bytes; the hidden arguments a HIP launch fills
    are written from the geometry, every other byte is zero.
    """
    data = bytearray(-(-max(info.kernarg_segment_size, 1) // 64) * 64)
    for offset, payload in values.items():
        data[offset:offset + len(payload)] = payload
    for argument in info.arguments:
        value = _hidden_value(argument.value_kind, grid, block, dynamic_lds)
        if value is not None and argument.offset + argument.size <= len(data):
            data[argument.offset:argument.offset + argument.size] = int(value).to_bytes(argument.size, "little")
    params: list[dict[str, Any]] = []
    offset = 0
    while offset < len(data):
        if offset in pointers:
            params.append({"ptr": pointers[offset]})
            offset += 8
        elif offset + 4 <= len(data):
            params.append({"int": struct.unpack_from("<i", data, offset)[0]})
            offset += 4
        else:
            break
    return params


def lay_out(arrays: Sequence[Mapping[str, Any]], addresses: Sequence[int | None] | None = None,
            exact: bool = False) -> list[dict[str, Any]]:
    """``arrays`` with bases, each in alignment blocks of its own, at the low bits of its captured address.

    ``addresses`` are the device addresses the capture read each array from
    (``None`` for one it did not, such as scratch). Arrays are placed in the
    order of those addresses, so a kernel that compares two pointers sees the
    order it saw on the GPU, and each keeps the low 32 bits of its address, so
    one that branches on a pointer's alignment (up to 4 GiB) takes the path it
    took there. An access past an array's end stays outside every array up to
    the next block. Distances between arrays are not kept: two adjacent
    allocations would otherwise let an overflow of one read the other.

    ``exact``: each array at its captured address itself, so distances are
    the GPU's too (an array with no captured address goes after them all).
    A finding is confirmed in this layout before it counts.
    """
    addresses = list(addresses) if addresses is not None else [None] * len(arrays)
    order = sorted(range(len(arrays)), key=lambda i: (addresses[i] is None, addresses[i] or 0, i))
    bases: dict[int, int] = {}
    block = ARRAY_ALIGNMENT
    if exact:
        ends = [address + 4 * arrays[i]["shape"][0] for i, address in enumerate(addresses) if address is not None]
        block = (max(ends, default=0) // ARRAY_ALIGNMENT + 1) * ARRAY_ALIGNMENT
    for index in order:
        if exact and addresses[index] is not None:
            bases[index] = addresses[index]
            continue
        base = block + (addresses[index] or 0) % ARRAY_ALIGNMENT
        bases[index] = base
        block = ((base + 4 * arrays[index]["shape"][0]) // ARRAY_ALIGNMENT + 1) * ARRAY_ALIGNMENT
    return [{**array, "base": f"0x{bases[index]:x}"} for index, array in enumerate(arrays)]


def captured_address(allocation_id: str) -> int:
    """The device address the capture read an allocation from (its id is ``a`` + the address)."""
    match = re.fullmatch(r"a([0-9a-f]+)", allocation_id)
    if match is None:
        raise VoltaInputError(f"allocation {allocation_id} does not name its device address")
    return int(match[1], 16)


def launch_config(capsule: ReplayCapsule, info: Any, changed: Mapping[str, bool],
                  exact: bool = False) -> dict[str, Any]:
    """Volta's launch description of ``capsule``; see :func:`describe_launch`."""
    return describe_launch(capsule, info, changed, exact)[0]


def describe_launch(capsule: ReplayCapsule, info: Any, changed: Mapping[str, bool],
                    exact: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Volta's launch description of ``capsule`` (``info``: the kernel's metadata from ``codeobject``),
    and the allocation (or scratch) each of its arrays is, in order.

    Each allocation is one array, whole: arguments that point into the same
    allocation reach the same array, so aliasing and accesses before an
    interior pointer behave as on the GPU. A pointer to an allocation's start
    is passed as the array; an interior pointer as its address (two 32-bit
    words), which Volta resolves by address like any other global access.
    ``changed`` says, per allocation, whether the launch wrote it on the GPU:
    a written allocation is an output array, the others are inputs. Arrays
    are 32-bit words: the capture does not record element types. Each array's
    base keeps the low 32 bits of the address the capture read it from, in
    the order of those addresses (``exact``: see :func:`lay_out`).
    """
    explicit = info.explicit
    if len(explicit) != len(capsule.abi):
        raise VoltaInputError(f"the capsule has {len(capsule.abi)} arguments; the kernel takes {len(explicit)}")
    allocations = {item.id: item for item in capsule.allocations}
    arrays: dict[str, dict[str, Any]] = {}
    addresses: dict[str, int] = {}
    references: list[tuple[int, str, int]] = []
    values: dict[int, bytes] = {}
    scratch_sizes = {"scratch:global": capsule.scratch.global_bytes, "scratch:profile": capsule.scratch.profile_bytes}
    for argument, declared in zip(capsule.abi, explicit):
        if argument.kind == "pointer":
            allocation = allocations[argument.ref]
            if allocation.id not in arrays:
                if allocation.byte_size % 4:
                    # Rounding up to whole words would make bytes past the
                    # allocation look valid.
                    raise VoltaInputError(f"allocation {allocation.id} is {allocation.byte_size} bytes, not whole "
                                          "32-bit words")
                words = allocation.byte_size // 4
                array = {"name": f"a{len(arrays)}", "kind": "out" if changed.get(allocation.id) else "in",
                         "dtype": "i32", "shape": [words]}
                if array["kind"] == "in" and words <= CONTENTS_LIMIT_WORDS:
                    blob = capsule.resolve(allocation.before_blob).read_bytes()[:4 * words]
                    blob += b"\0" * (4 * words - len(blob))
                    array["contents"] = list(struct.unpack(f"<{words}i", blob))
                arrays[allocation.id] = array
                addresses[allocation.id] = captured_address(allocation.id)
            references.append((declared.offset, allocation.id, argument.byte_offset))
        elif argument.kind == "implicit":
            size = scratch_sizes.get(argument.ref or "", 0)
            if size:
                arrays.setdefault(str(argument.ref), {"name": f"a{len(arrays)}", "kind": "out", "dtype": "i32",
                                                      "shape": [-(-size // 4)]})
                references.append((declared.offset, str(argument.ref), 0))
        else:
            from .native_launcher import _scalar_bytes

            values[declared.offset] = _scalar_bytes(argument)
    laid_out = dict(zip(arrays, lay_out(list(arrays.values()), [addresses.get(key) for key in arrays], exact)))
    pointers: dict[int, str] = {}
    for offset, key, byte_offset in references:
        if byte_offset:
            values[offset] = (int(laid_out[key]["base"], 16) + byte_offset).to_bytes(8, "little")
        else:
            pointers[offset] = laid_out[key]["name"]
    launch = capsule.launch
    return ({"kernel": capsule.code_object.kernel_name, "grid": list(launch.grid), "block": list(launch.block),
             "dynamic_shared_bytes": launch.dynamic_smem_bytes, "arrays": list(laid_out.values()),
             "params": kernel_arguments(info, launch.grid, launch.block, launch.dynamic_smem_bytes, pointers, values)},
            list(laid_out))


_STORE_TO_INPUT = re.compile(r"aborted at instruction \d+: 4-byte write at 0x([0-9a-f]+) is not an element of an "
                             r"output array")


def written_input(log: str, config: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    """The allocation a run stopped writing to although ``config`` described it as an input.

    Equal bytes before and after a launch do not prove the launch did not
    write them (it may write the values the buffer already held), so such an
    allocation is described again as an output.
    """
    found = _STORE_TO_INPUT.search(log)
    if found is None:
        return None
    address = int(found[1], 16)
    for array, key in zip(config["arrays"], keys):
        base = int(array["base"], 16)
        if array["kind"] == "in" and base <= address < base + 4 * array["shape"][0]:
            return key
    return None


# What a run reports that may become a finding: a failed check, or a stop at
# a pending load, an LDS access or a global access outside the arrays.
_MAY_REJECT = re.compile(r"^GRAPH VERIFICATION: REJECTED|aborted at instruction \d+: (?:(?:scalar|vector) register "
                         r"\S+ (?:in lane \d+ )?has a pending load|LDS access at |4-byte (?:read|write) at )",
                         re.MULTILINE)


def may_reject(log: str, config: Mapping[str, Any] | None = None, keys: Sequence[str] = ()) -> bool:
    """Whether a run's report may hold a finding, which a run at the captured addresses must then confirm.

    A run that stopped writing an allocation ``config`` described as an input
    (see :func:`written_input`) found nothing there, unless a check failed.
    """
    if re.search(r"^GRAPH VERIFICATION: REJECTED", log, re.MULTILINE):
        return True
    if config is not None and written_input(log, config, keys) is not None:
        return False
    return _MAY_REJECT.search(log) is not None


def changed_allocations(capsule: ReplayCapsule) -> dict[str, bool]:
    """Per allocation, whether the launch wrote it on the GPU (its bytes after differ from those before)."""
    return {item.id: item.before_sha256 != item.expected_sha256 for item in capsule.allocations}


def launch_key(code_sha256: str, config: Mapping[str, Any]) -> str:
    """What Volta's verdict depends on: the code object and the whole launch description."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{code_sha256}\n{text}".encode()).hexdigest()


@dataclass(frozen=True)
class VoltaRun:
    returncode: int | None
    log: str
    memory_bytes: int
    seconds: float
    failure: str = ""


def run(binary: str, isa: Path, config: Path, *, cpu_seconds: int = CPU_SECONDS,
        memory_tiers: Sequence[int] = MEMORY_TIERS, deadline: float | None = None) -> VoltaRun:
    """Run ``volta solve`` under each memory tier until one concludes (or fails for another reason)."""
    argv = [binary, "solve", str(isa), "--config", str(config), "--no-log-file", "--print-outputs", "0"]
    started = time.monotonic()
    result = VoltaRun(None, "", 0, 0.0, failure="no memory tier was tried")
    for memory in memory_tiers:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining < 10:
            return VoltaRun(None, result.log, memory, time.monotonic() - started,
                            failure="timeout: the analysis budget ran out")

        def limited(memory: int = memory) -> None:
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 10))
            # The report goes to a file, never into this process's memory;
            # a longer one stops the run (SIGXFSZ).
            resource.setrlimit(resource.RLIMIT_FSIZE, (LOG_LIMIT_BYTES, LOG_LIMIT_BYTES))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        wall = cpu_seconds * 3 if remaining is None else min(cpu_seconds * 3, remaining)
        with tempfile.TemporaryFile() as report:
            try:
                done = subprocess.run(argv, stdout=report, stderr=subprocess.STDOUT, check=False, timeout=wall,
                                      preexec_fn=limited)
                returncode = done.returncode
            except subprocess.TimeoutExpired:
                returncode = None
            truncated = report.seek(0, os.SEEK_END) >= LOG_LIMIT_BYTES
            report.seek(0)
            log = report.read(LOG_LIMIT_BYTES).decode(errors="replace")
        if returncode is None:
            return VoltaRun(None, log, memory, time.monotonic() - started,
                            failure=f"timeout: volta ran {int(wall)} s")
        # The limit stops a write (SIGXFSZ, or an error where the signal is
        # ignored); a report that reached it is incomplete either way.
        if returncode == -signal.SIGXFSZ or truncated:
            return VoltaRun(returncode, log, memory, time.monotonic() - started,
                            failure=f"report: volta wrote more than {LOG_LIMIT_BYTES} bytes")
        if returncode == -signal.SIGXCPU:
            return VoltaRun(returncode, log, memory, time.monotonic() - started,
                            failure=f"timeout: volta ran {cpu_seconds} s of CPU time")
        result = VoltaRun(returncode, log, memory, time.monotonic() - started)
        if re.search(r"^GRAPH VERIFICATION: (\w+)", log, re.MULTILINE) or re.search(r"^error: ", log, re.MULTILINE) \
                or returncode == 0:
            return result
    return result


def describe(binary: str, *, timeout: float = 60) -> str:
    """Volta's version line, or an empty string when ``binary`` is not the Volta prover.

    Each of its two queries waits at most ``timeout`` seconds.
    """
    try:
        banner = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=timeout, check=False)
        version = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if not banner.stdout.startswith("The Volta PTX analysis engine"):
        return ""
    return version.stdout.strip() or "volta"


def write_inputs(isa_text: str, config: Mapping[str, Any], directory: Path) -> tuple[Path, Path]:
    """Write ``kernel.s`` (from :func:`assembly`) and ``launch.json`` (from :func:`launch_config`) into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    isa = directory / "kernel.s"
    isa.write_text(isa_text, encoding="utf-8")
    path = directory / "launch.json"
    path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return isa, path


__all__ = ["ARRAY_ALIGNMENT", "CPU_SECONDS", "LOG_LIMIT_BYTES", "MEMORY_TIERS", "VoltaInputError", "VoltaRun", "assembly", "captured_address", "changed_allocations", "describe", "describe_launch", "elf_target",
           "kernel_arguments", "launch_config", "launch_key", "lay_out", "may_reject", "run", "write_inputs", "written_input"]
