# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Replay records for kernels launched through the HIP runtime (HIP, FlyDSL and asm roles).

The ``capture`` lane records each launch of one call so that the evaluation-tool
images can replay that exact dispatch under rocJITsu and symbolically execute
it under Volta. Triton and Gluon launches are recorded at the Triton launcher
(``sanitize._Capture``); every other language reaches the GPU through HIP:

* a compiled HIP extension through ``hipLaunchKernel`` (the ``<<<>>>`` stub),
* FlyDSL and other module-based runtimes through ``hipModuleLaunchKernel`` or
  ``hipExtModuleLaunchKernel``,
* ``aka_asm`` through ``hipModuleLaunchKernel`` called with ctypes, which it
  reports to :func:`asm_hook` directly.

For the first two, the image's schema-v3 entry point preloads a small recorder
library (``src/eval_tools/adapters/launch_recorder.c``) into the capture
process and names it in ``AKA_LAUNCH_RECORDER``. The library forwards every
call unchanged and calls :meth:`LaunchRecorder._on_launch` before and after it.

A launch record holds the kernel's code object (the bytes HIP loaded), the
launch geometry, the explicit kernel arguments decoded with the code object's
metadata, and every allocation a pointer argument reaches, before and after the
launch. Launches of PyTorch's and ROCm's own libraries are not the role's
kernels and are not recorded.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import threading
from pathlib import Path

from . import codeobject

RECORDER_ENV = "AKA_LAUNCH_RECORDER"
RECORDER = "hip_runtime"
_APIS = ("hipLaunchKernel", "hipModuleLaunchKernel", "hipExtModuleLaunchKernel", "hipExtLaunchKernel")
_STUB_APIS = frozenset({0, 3})  # the kernel is named by its host stub in the role's extension
# Dispatch APIs a launch cannot be recorded from: (name, named by a host stub).
_UNRECORDED = {10: ("hipLaunchCooperativeKernel", True), 11: ("hipModuleLaunchCooperativeKernel", False),
               12: ("hipLaunchCooperativeKernelMultiDevice", False), 13: ("hipExtLaunchMultiKernelMultiDevice", False),
               14: ("hipModuleLaunchCooperativeKernelMultiDevice", False), 15: ("hipLaunchKernelExC", True),
               16: ("hipDrvLaunchKernelEx", False), 17: ("hipGraphLaunch", False), 18: ("hipLaunchByPtr", True),
               19: ("hipHccModuleLaunchKernel", False), 20: ("hipLaunchKernel_spt", True),
               21: ("hipLaunchCooperativeKernel_spt", True), 22: ("hipGraphLaunch_spt", False)}
_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                             ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_void_p)
_HIP_LAUNCH_PARAM_BUFFER_POINTER = 1
_HIP_LAUNCH_PARAM_BUFFER_SIZE = 2
_HIP_LAUNCH_PARAM_END = 3
_POINTER_KINDS = frozenset({"global_buffer"})
# Libraries that launch their own kernels on the role's behalf (a torch.matmul,
# an attention call): PyTorch's and ROCm's math and communication libraries.
_VENDOR_LIBRARIES = ("libtorch", "libc10", "libcaffe2", "libaotriton", "librocblas", "libhipblas", "libMIOpen",
                     "librccl", "librocfft", "libhipfft", "librocsparse", "libhipsparse", "librocsolver",
                     "libhipsolver", "librocrand", "libhiprand", "libck_", "libamdhip64")


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p), ("dli_sname", ctypes.c_char_p),
                ("dli_saddr", ctypes.c_void_p)]


def _library_of(address: int) -> str:
    libc = ctypes.CDLL(None)
    info = _DlInfo()
    if not address or not libc.dladdr(ctypes.c_void_p(address), ctypes.byref(info)) or not info.dli_fname:
        return ""
    try:
        return os.path.realpath(info.dli_fname.decode(errors="replace"))
    except OSError:
        return ""


def _hip_runtime():
    """The HIP runtime the process already loaded (a second copy would not share its allocations)."""
    loaded = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if "/libamdhip64.so" in line})
    hip = ctypes.CDLL(loaded[0] if loaded else "libamdhip64.so")
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    hip.hipDeviceSynchronize.argtypes = []
    hip.hipMemGetAddressRange.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.c_void_p]
    hip.hipKernelNameRefByPtr.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hip.hipKernelNameRefByPtr.restype = ctypes.c_char_p
    for name in ("hipMemcpy", "hipDeviceSynchronize", "hipMemGetAddressRange"):
        getattr(hip, name).restype = ctypes.c_int
    return hip


class _HsaPointerInfo(ctypes.Structure):
    """``hsa_amd_pointer_info_t`` up to ``global_flags``; ROCr fills as many bytes as ``size`` says."""
    _fields_ = [("size", ctypes.c_uint32), ("type", ctypes.c_int), ("agent_base_address", ctypes.c_void_p),
                ("host_base_address", ctypes.c_void_p), ("size_in_bytes", ctypes.c_size_t),
                ("user_data", ctypes.c_void_p), ("agent_owner", ctypes.c_uint64), ("global_flags", ctypes.c_uint32)]


def _hsa_runtime():
    """The HSA runtime HIP loaded: ``hsa_amd_pointer_info`` answers without touching HIP's last error."""
    loaded = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if "/libhsa-runtime64.so" in line})
    hsa = ctypes.CDLL(loaded[0] if loaded else "libhsa-runtime64.so.1")
    hsa.hsa_amd_pointer_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HsaPointerInfo), ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_void_p]
    hsa.hsa_amd_pointer_info.restype = ctypes.c_int
    return hsa


def runtime_memory(hsa, address: int) -> bool:
    """Whether ``address`` is in memory the runtime allocated, pinned, registered or imported."""
    info = _HsaPointerInfo(size=ctypes.sizeof(_HsaPointerInfo))
    status = hsa.hsa_amd_pointer_info(ctypes.c_void_p(address), ctypes.byref(info), None, None, None)
    if status != 0:
        raise CaptureSkip(f"hsa_amd_pointer_info failed with status 0x{status:x}")
    return info.type != 0  # HSA_EXT_POINTER_TYPE_UNKNOWN


# The lowest address Linux maps (vm.mmap_min_addr's default): no word below it is a pointer.
_LOWEST_MAPPED_ADDRESS = 0x10000
# Words of a snapshot from 4 GiB up to the 48-bit address limit that lie in no
# allocation of the launch are looked up in the runtime (memory it allocated
# outside PyTorch, such as a hipMalloc'd buffer a pointer table names), at most
# this many distinct ones per launch; a launch with more is not recorded.
RUNTIME_LOOKUPS = 1 << 16


class CaptureSkip(Exception):
    """One launch cannot be recorded; the reason goes into the manifest."""


def allocator_blocks(snapshot: list[dict]) -> list[tuple[int, int, int]]:
    """Every block of PyTorch's caching-allocator segments as (address, requested bytes, block bytes), by address.

    ``requested_size`` is what the tensor asked for; ``size`` is the rounded
    block. An allocator that does not report the request is taken at its
    block. A block that holds no live tensor (free or pending free) requests
    0 bytes: a pointer into it reaches no tensor, though the HIP allocation
    around it is live.
    """
    blocks = []
    for segment in snapshot:
        for block in segment.get("blocks", []):
            if "address" not in block:
                continue
            size = int(block["size"])
            if block.get("state") != "active_allocated":
                blocks.append((int(block["address"]), 0, size))
                continue
            requested = block.get("requested_size")
            blocks.append((int(block["address"]), min(int(requested), size) if requested is not None else size, size))
    return sorted(blocks)


def embedded_address(snapshots: dict[str, bytes], extents, device=None) -> str:
    """Name an aligned 8-byte word of a snapshot that is a device address; "" when none is.

    ``extents`` are (start, end) device ranges: the launch's allocations and
    the caching allocator's blocks. ``device(address)``, when given, asks the
    runtime about the other words that could be addresses (see
    ``RUNTIME_LOOKUPS``). A buffer holding such an address (an array of
    pointers, a descriptor) would send the replay to the captured process's
    memory, since replay relocates arguments, not memory contents.
    """
    import numpy as np

    spans: list[list[int]] = []
    for start, end in sorted((int(start), int(end)) for start, end in extents if end > start):
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    if not spans:
        return ""
    starts = np.array([start for start, _ in spans], dtype=np.uint64)
    ends = np.array([end for _, end in spans], dtype=np.uint64)
    low, high = np.uint64(max(spans[0][0], _LOWEST_MAPPED_ADDRESS)), np.uint64(spans[-1][1])
    def views():
        # Words at every 4-byte boundary: a packed descriptor can hold a pointer at offset 4.
        for key, data in snapshots.items():
            for start in (0, 4):
                count = max(len(data) - start, 0) // 8
                if count:
                    yield key, start, np.frombuffer(data, dtype="<u8", count=count, offset=start)

    for key, start, words in views():
        near = np.flatnonzero((words >= low) & (words < high))
        if not near.size:
            continue
        values = words[near]
        slot = np.searchsorted(starts, values, side="right") - 1
        inside = np.flatnonzero((slot >= 0) & (values < ends[np.maximum(slot, 0)]))
        if inside.size:
            at = int(near[inside[0]])
            return f"{key} holds the device address 0x{int(words[at]):x} at byte {start + 8 * at}"
    if device is None:
        return ""
    budget = RUNTIME_LOOKUPS
    for key, start, words in views():
        near = np.flatnonzero((words >= np.uint64(1 << 32)) & (words < np.uint64(1 << 48)))
        if not near.size:
            continue
        values, first = np.unique(words[near], return_index=True)
        if values.size > budget:
            return f"{key} holds more words that could be device addresses than {RUNTIME_LOOKUPS} lookups cover"
        budget -= values.size
        for value, at in zip(values.tolist(), first.tolist()):
            if device(int(value)):
                return f"{key} holds the device address 0x{int(value):x} at byte {start + 8 * int(near[at])}"
    return ""


class LaunchRecorder:
    """Records the role's HIP-runtime launches during one call."""

    def __init__(self, output: Path, *, arch: str, max_launches: int, max_bytes: int):
        self.output = output
        self.arch = arch
        self.max_launches = max_launches
        self.max_bytes = max_bytes
        self.library = ""
        self.launches: list[dict] = []
        self.skipped: list[str] = []
        self.module_objects: dict[str, bytes] = {}   # SHA256 -> code object of a recorded module launch
        self.module_kernels: dict[str, set[str]] = {}   # SHA256 -> the kernels launched from it
        self.unrecorded_launches = 0   # the role's launches through an API the recorder does not decode
        self.unidentified: list[str] = []   # such launches whose code object is not known: Waitcheck misses them
        self.bytes = 0
        self.active = False
        # The warm-up call is not recorded, but the role kernels it launches
        # are noted: one that the recorded call does not launch again was not
        # checked by any replay.
        self.warmup = False
        self.warmup_kernels: set[tuple[str, str]] = set()      # (code object SHA256, kernel)
        self.dispatched_kernels: set[tuple[str, str]] = set()
        # Stub launches while the extension loads, before it is known: (library of the stub, kernel name);
        # matched in use_library.
        self.loading_stubs: list[tuple[str, str]] = []
        # The launch each thread has between its two callbacks; one lock
        # serialises the bookkeeping, since HIP calls arrive on any thread.
        self._inflight: dict[int, dict] = {}
        self._lock = threading.RLock()
        self._kernels: dict[str, tuple[bytes, codeobject.KernelInfo]] = {}
        # Names defined in several of the extension's code objects (file-local
        # kernels of two translation units): a stub names no single one.
        self._ambiguous: set[str] = set()
        self._hip = None
        self._hsa = None
        self._lib = None
        self._callback = None

    def use_library(self, library: Path, code_objects: list[Path]) -> None:
        """The HIP extension whose ``<<<>>>`` launches are the role's, and its unbundled code objects."""
        self.library = os.path.realpath(library)
        for path in code_objects:
            data = path.read_bytes()
            try:
                for name, info in codeobject.kernels(data).items():
                    if name in self._kernels and self._kernels[name][0] != data:
                        self._ambiguous.add(name)
                    self._kernels.setdefault(name, (data, info))
            except codeobject.CodeObjectError as exc:
                self.skipped.append(f"{path.name}: {exc}")
        # A kernel the extension launched while it loaded is noted like a warm-up launch.
        for owner, name in self.loading_stubs:
            if owner != self.library:
                continue
            if name in self._kernels and name not in self._ambiguous:
                data, info = self._kernels[name]
                self.warmup_kernels.add((hashlib.sha256(data).hexdigest(), info.name))
            else:
                self.warmup_kernels.add(("", f"{name or 'a kernel'} launched while the extension loaded"))

    # -- installation ---------------------------------------------------------------------------------
    def install(self) -> None:
        """Connect to the preloaded recorder library; a missing preload is a capture error."""
        path = os.environ.get(RECORDER_ENV, "")
        if not path:
            raise RuntimeError(f"{RECORDER_ENV} is not set: the launch recorder was not preloaded")
        lib = ctypes.CDLL(path)
        lib.aka_launch_recorder_version.restype = ctypes.c_int
        if lib.aka_launch_recorder_version() != 2:
            raise RuntimeError("the preloaded launch recorder has an unexpected version")
        lib.aka_launch_recorder_function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                                     ctypes.POINTER(ctypes.c_size_t),
                                                     ctypes.POINTER(ctypes.c_void_p)]
        lib.aka_launch_recorder_function.restype = ctypes.c_int
        lib.aka_launch_recorder_release.argtypes = [ctypes.c_void_p]
        lib.aka_launch_recorder_release.restype = None
        lib.aka_launch_recorder_install.argtypes = [_CALLBACK]
        self._lib = lib
        self._hip = _hip_runtime()
        self._callback = _CALLBACK(self._on_launch)
        lib.aka_launch_recorder_install(self._callback)

    def uninstall(self) -> None:
        if self._lib is not None:
            self._lib.aka_launch_recorder_install(_CALLBACK())
        self.active = False

    # -- launch identification ------------------------------------------------------------------------
    def _module_kernel(self, function: int) -> tuple[bytes, codeobject.KernelInfo]:
        image, size, name = ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_void_p()
        if not self._lib.aka_launch_recorder_function(ctypes.c_void_p(function), ctypes.byref(image),
                                                      ctypes.byref(size), ctypes.byref(name)):
            raise CaptureSkip("a module launch whose code object was loaded before recording began")
        try:  # the recorder's own copies, made under its lock
            raw = ctypes.string_at(image.value, size.value)
            kernel_name = ctypes.string_at(name.value).decode(errors="replace") if name.value else ""
        finally:
            self._lib.aka_launch_recorder_release(image)
            self._lib.aka_launch_recorder_release(name)
        data = codeobject.elf_for_arch(raw, self.arch)
        info = codeobject.kernels(data).get(kernel_name)
        if info is None:
            raise CaptureSkip(f"{kernel_name} is not described by its code object's metadata")
        return data, info

    def _stub_kernel(self, function: int, stream: int) -> tuple[bytes, codeobject.KernelInfo]:
        raw = self._hip.hipKernelNameRefByPtr(ctypes.c_void_p(function), ctypes.c_void_p(stream))
        name = (raw or b"").decode(errors="replace")
        if name not in self._kernels:
            raise CaptureSkip(f"kernel {name or '?'} is not in the role's unbundled code objects")
        if name in self._ambiguous:
            raise CaptureSkip(f"kernel {name} is defined in several of the role's code objects")
        return self._kernels[name]

    # -- memory ---------------------------------------------------------------------------------------
    def _blocks(self) -> list[tuple[int, int, int]]:
        import torch

        return allocator_blocks(torch.cuda.memory_snapshot())

    def _allocation(self, pointer: int, blocks: list[tuple[int, int, int]]) -> tuple[int, int]:
        """The allocation ``pointer`` is in: its base and the bytes its owner asked for.

        A caching-allocator block is rounded up past the tensor it holds; its
        padding is no part of that tensor, so a pointer into it is not relocated
        (the enclosing HIP allocation would be wider still), nor is one into a
        block that holds no tensor.
        """
        for base, requested, size in blocks:
            if base <= pointer < base + size:
                if not requested:
                    raise CaptureSkip(f"pointer 0x{pointer:x} is in a caching-allocator block that holds no tensor")
                if pointer >= base + requested:
                    raise CaptureSkip(f"pointer 0x{pointer:x} is in the padding after a {requested}-byte allocation")
                return base, requested
        return self._address_range(pointer)

    def _address_range(self, pointer: int) -> tuple[int, int]:
        """The HIP allocation (hipMalloc, not PyTorch's allocator) that holds ``pointer``."""
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        if self._hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(pointer)) == 0 \
                and base.value and size.value:
            return int(base.value), int(size.value)
        raise CaptureSkip(f"pointer 0x{pointer:x} is outside every device allocation")

    def _device_memory(self, address: int) -> bool:
        """Whether ``address`` is in memory the runtime allocated, pinned, registered or imported."""
        if self._hsa is None:
            self._hsa = _hsa_runtime()
        return runtime_memory(self._hsa, address)

    def _read(self, base: int, size: int) -> bytes:
        buffer = ctypes.create_string_buffer(size)
        status = self._hip.hipMemcpy(buffer, ctypes.c_void_p(base), size, 2)  # hipMemcpyDeviceToHost
        if status != 0:
            raise CaptureSkip(f"hipMemcpy of allocation 0x{base:x} failed with hipError {status}")
        return buffer.raw

    def _sync(self) -> None:
        status = self._hip.hipDeviceSynchronize()
        if status != 0:
            raise CaptureSkip(f"hipDeviceSynchronize failed with hipError {status}")

    # -- recording ------------------------------------------------------------------------------------
    def _begin(self, api: str, data: bytes, info: codeobject.KernelInfo, dims, shared: int, values: list[bytes]):
        """Decode the arguments and snapshot the reachable memory before the launch."""
        if len(self.launches) >= self.max_launches:
            raise CaptureSkip(f"launch limit {self.max_launches}" if self.max_launches
                              else "a code-only capture records no launch")
        blocks = self._blocks()
        arguments, allocations = [], {}
        for index, (argument, raw) in enumerate(zip(info.explicit, values)):
            entry = {"index": index, "name": argument.name or f"arg{index}", "offset": argument.offset,
                     "size": argument.size, "value_kind": argument.value_kind}
            if argument.value_kind in _POINTER_KINDS and argument.size == 8:
                pointer = int.from_bytes(raw, "little")
                if pointer == 0:
                    arguments.append({**entry, "kind": "null"})
                    continue
                base, size = self._allocation(pointer, blocks)
                key = f"a{base:x}"
                allocations[key] = (base, size)
                arguments.append({**entry, "kind": "pointer", "allocation": key, "byte_offset": pointer - base})
                continue
            arguments.append({**entry, "kind": "bytes", "bytes_hex": raw.hex()})
        # A pointer hidden inside a by-value argument cannot be relocated for
        # replay; a packed aggregate can hold one at any byte offset, and it
        # can point at memory no pointer argument reaches (a hipMalloc'd
        # scratch buffer), which the runtime itself is asked about.
        for entry in arguments:
            if entry["kind"] != "bytes":
                continue
            raw = bytes.fromhex(entry["bytes_hex"])
            for at in range(0, len(raw) - 7):
                word = int.from_bytes(raw[at:at + 8], "little")
                if word >= _LOWEST_MAPPED_ADDRESS and (
                        any(base <= word < base + size for base, size in allocations.values())
                        or any(base <= word < base + size for base, _, size in blocks) or self._device_memory(word)):
                    raise CaptureSkip(f"{info.name}: by-value argument {entry['index']} holds a device pointer")
        total = sum(size for _, size in allocations.values())
        if self.bytes + 2 * total > self.max_bytes:
            raise CaptureSkip(f"memory limit {self.max_bytes} bytes")
        self._sync()
        before = {key: self._read(base, size) for key, (base, size) in allocations.items()}
        held = embedded_address(before, [(base, base + size) for base, size in allocations.values()]
                                + [(base, base + size) for base, _, size in blocks], self._device_memory)
        if held:
            raise CaptureSkip(f"{info.name}: {held}, which replay does not relocate")
        return {"api": api, "data": data, "info": info, "dims": dims, "shared": shared, "arguments": arguments,
                "allocations": allocations, "before": before, "total": total}

    def _arrive(self) -> dict:
        """Mark this thread's launch in flight, before anything about it is decided.

        The snapshot after a launch would include whatever a concurrent launch
        wrote, so launches from different threads are recorded only one at a
        time: every launch that overlaps another one in flight, recorded or
        not, leaves both unrecorded. An entry stays in flight until its launch
        returns, even when it is not recorded.
        """
        thread = threading.get_ident()
        with self._lock:
            entry: dict = {"placeholder": True}
            others = [other for owner, other in self._inflight.items() if owner != thread]
            for other in others:
                other.setdefault("tainted", "a kernel was launched on another thread while it ran")
            if others:
                entry["tainted"] = "launched while another thread's launch was in flight"
            self._inflight[thread] = entry
            return entry

    def _record(self, entry: dict, name: str, begin) -> None:
        """Record this thread's launch in flight (``entry``); ``begin()`` snapshots the memory it can reach."""
        with self._lock:
            if entry.get("tainted"):
                raise CaptureSkip(f"{name}: {entry['tainted']}")
            entry.update(begin(), name=name)
            entry.pop("placeholder")

    def _leave(self, failure: str = "") -> None:
        """This thread's launch returned: ``failure`` says why it failed; a recorded one is saved."""
        with self._lock:
            entry = self._inflight.pop(threading.get_ident(), None)
            if entry is None or entry.get("placeholder"):
                return
            if entry.get("tainted"):
                self.skipped.append(f"{entry['name']}: {entry['tainted']}")
            elif failure:
                self.skipped.append(f"{entry['name']}: {failure}")
            else:
                self._finish(entry)

    def _finish(self, pending: dict) -> None:
        self._sync()
        after = {key: self._read(base, size) for key, (base, size) in pending["allocations"].items()}
        self.bytes += 2 * pending["total"]
        self._save(pending, after)

    def _save(self, pending: dict, after: dict) -> None:
        info, data = pending["info"], pending["data"]
        directory = self.output / f"launch-{len(self.launches):02d}"
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        (directory / "kernel.co").write_bytes(data)
        allocations = []
        for key, before in pending["before"].items():
            (directory / f"{key}.before.bin").write_bytes(before)
            (directory / f"{key}.after.bin").write_bytes(after[key])
            allocations.append({"id": key, "byte_size": len(before), "before_blob": f"{key}.before.bin",
                                "expected_blob": f"{key}.after.bin", "changed": before != after[key]})
        grid, block = pending["dims"]
        record = {"recorder": RECORDER, "api": pending["api"], "kernel_name": info.name,
                  "code_object": "kernel.co", "code_object_sha256": digest, "grid": list(grid),
                  "block": list(block), "dynamic_shared_bytes": int(pending["shared"]),
                  "kernarg_segment_size": info.kernarg_segment_size, "arguments": pending["arguments"],
                  "allocations": allocations}
        (directory / "launch.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        self.launches.append({"directory": directory.name, "kernel_name": info.name, "recorder": RECORDER,
                              "code_object": f"{directory.name}/kernel.co", "code_object_sha256": digest})

    @staticmethod
    def _geometry(api: int, dims) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        grid, block = tuple(int(dims[i]) for i in range(3)), tuple(int(dims[i]) for i in range(3, 6))
        if api == 2:  # hipExtModuleLaunchKernel: global sizes in work-items
            if any(b == 0 or g % b for g, b in zip(grid, block)):
                raise CaptureSkip(f"hipExtModuleLaunchKernel with a partial workgroup {grid}/{block}")
            grid = tuple(g // b for g, b in zip(grid, block))
        return grid, block

    @staticmethod
    def _values(info: codeobject.KernelInfo, args, extra) -> list[bytes]:
        explicit = info.explicit
        if args:
            return [ctypes.string_at(args[index], argument.size) for index, argument in enumerate(explicit)]
        if extra:
            buffer, size, at = None, None, 0
            while extra[at] and extra[at] != _HIP_LAUNCH_PARAM_END:
                if extra[at] == _HIP_LAUNCH_PARAM_BUFFER_POINTER:
                    buffer = extra[at + 1]
                elif extra[at] == _HIP_LAUNCH_PARAM_BUFFER_SIZE:
                    size = ctypes.cast(extra[at + 1], ctypes.POINTER(ctypes.c_size_t))[0]
                at += 2
            if buffer is None or size is None:
                raise CaptureSkip("the launch's extra array has no argument buffer")
            packed = ctypes.string_at(buffer, size)
            # The kernel receives the whole buffer; a byte in no declared
            # argument that is not zero (what replay passes) could steer it.
            return _from_buffer(explicit, packed, strict=True)
        if explicit:
            raise CaptureSkip("the launch passed no kernel arguments")
        return []

    def _on_launch(self, phase, api, function, dims, shared, stream, args, extra, status, caller):
        try:
            if phase == 1:
                self._leave(f"the launch failed with hipError {status}" if status else "")
                return
            if not self.active:
                if self.warmup:
                    self._note_warmup(api, function, stream, caller)
                return
            entry = self._arrive()
            if api in _UNRECORDED:
                name, by_stub = _UNRECORDED[api]
                if self._ours_by_stub(function) if by_stub else self._ours_by_caller(caller):
                    self.unrecorded_launches += 1
                    if not by_stub:  # a stub's kernel is in the extension's code objects
                        self._keep_module(name, function)
                    raise CaptureSkip(f"{name}: a launch through this API is not recorded")
                return
            if api in _STUB_APIS:
                if not self._ours_by_stub(function):
                    return  # PyTorch's or another library's kernel
                data, info = self._stub_kernel(function or 0, stream or 0)
            else:
                if not self._ours_by_caller(caller):
                    return  # rocBLAS, hipBLASLt, MIOpen, ... launched on the role's behalf
                try:
                    data, info = self._module_kernel(function or 0)
                except (CaptureSkip, codeobject.CodeObjectError) as exc:
                    # Its code is in no list Waitcheck reads either.
                    self.unidentified.append(f"{_APIS[api]}: a launch whose code object is not known ({exc})")
                    raise CaptureSkip(str(exc)) from exc
                digest = hashlib.sha256(data).hexdigest()
                self.module_objects.setdefault(digest, data)
                self.module_kernels.setdefault(digest, set()).add(info.name)
            self.dispatched_kernels.add((hashlib.sha256(data).hexdigest(), info.name))
            grid, block = self._geometry(api, dims)
            values = self._values(info, args, extra)
            self._record(entry, info.name,
                         lambda: self._begin(_APIS[api], data, info, (grid, block), int(shared), values))
        except CaptureSkip as exc:
            self.skipped.append(str(exc))
        except Exception as exc:  # a recording failure must never break the role's launch
            self.skipped.append(f"recorder error: {type(exc).__name__}: {exc}"[:400])

    def _note_warmup(self, api, function, stream, caller) -> None:
        """Note a role kernel the warm-up call launched; a module's code goes where Waitcheck reads it."""
        try:
            if not self.library and (api in _STUB_APIS or (api in _UNRECORDED and _UNRECORDED[api][1])):
                # The extension is not known while it loads: keep the stub's
                # library and kernel name, matched once it is (use_library).
                # A stub of another library (PyTorch's) is dropped there; one
                # whose name cannot be read leaves the extension's replays unchecked.
                try:
                    self._hip = self._hip or _hip_runtime()
                    raw = self._hip.hipKernelNameRefByPtr(ctypes.c_void_p(function or 0), ctypes.c_void_p(stream or 0))
                    name = (raw or b"").decode(errors="replace")
                except Exception:
                    name = ""
                self.loading_stubs.append((_library_of(function or 0), name))
                return
            if api in _UNRECORDED:
                name, by_stub = _UNRECORDED[api]
                if self._ours_by_stub(function) if by_stub else self._ours_by_caller(caller):
                    self.unrecorded_launches += 1
                    self.warmup_kernels.add(("", f"a {name} launch"))  # no later launch can match it
                    if not by_stub:
                        self._keep_module(name, function)
                return
            if api in _STUB_APIS:
                if not self._ours_by_stub(function):
                    return
                data, info = self._stub_kernel(function or 0, stream or 0)
            else:
                if not self._ours_by_caller(caller):
                    return
                data, info = self._module_kernel(function or 0)
                digest = hashlib.sha256(data).hexdigest()
                self.module_objects.setdefault(digest, data)
                self.module_kernels.setdefault(digest, set()).add(info.name)
            self.warmup_kernels.add((hashlib.sha256(data).hexdigest(), info.name))
        except (CaptureSkip, codeobject.CodeObjectError) as exc:
            self.warmup_kernels.add(("", f"a launch whose kernel is not known ({exc})"))
            self.unidentified.append(f"warm-up call: a launch whose code object is not known ({exc})")
        except Exception as exc:  # noting must never break the role's launch
            self.warmup_kernels.add(("", f"a launch the recorder could not note ({type(exc).__name__})"))

    def _keep_module(self, name: str, function) -> None:
        """Keep the code object and kernel of a module launch that is not recorded, so Waitcheck still checks it.

        A launch whose kernel cannot be recovered is code no tool can list.
        """
        try:
            if not function:
                raise CaptureSkip("the API names no single kernel")
            data, info = self._module_kernel(function)
        except (CaptureSkip, codeobject.CodeObjectError) as exc:
            self.unidentified.append(f"{name}: a launch whose code object is not known ({exc})")
            return
        digest = hashlib.sha256(data).hexdigest()
        self.module_objects.setdefault(digest, data)
        self.module_kernels.setdefault(digest, set()).add(info.name)

    def _ours_by_stub(self, function) -> bool:
        return bool(self.library) and _library_of(function or 0) == self.library

    @staticmethod
    def _ours_by_caller(caller) -> bool:
        return not os.path.basename(_library_of(caller or 0)).startswith(_VENDOR_LIBRARIES)

    # -- aka_asm ----------------------------------------------------------------------------------------
    def asm_hook(self, image: bytes, symbol: str, grid, block, shared_bytes: int, packed: bytes, run) -> None:
        """Called by ``aka_asm`` for each launch; ``run`` performs it."""
        digest = hashlib.sha256(image).hexdigest()
        if self.active or self.warmup:
            # Waitcheck checks only the kernels the role launched from the object.
            self.module_kernels.setdefault(digest, set()).add(symbol)
        if not self.active:
            if self.warmup:
                self.warmup_kernels.add((digest, symbol))
            return run()
        self.dispatched_kernels.add((digest, symbol))
        entry = self._arrive()
        try:
            self._hip = self._hip or _hip_runtime()
            data = codeobject.elf_for_arch(image, self.arch)
            info = codeobject.kernels(data).get(symbol)
            if info is None:
                raise CaptureSkip(f"{symbol} is not described by its code object's metadata")
            # Handwritten code can read any byte of the buffer it is given,
            # whatever its metadata declares; a byte replay would not pass is
            # allowed only when it is zero (the value replay fills in).
            values = _from_buffer(info.explicit, packed, strict=True)
            self._record(entry, info.name, lambda: self._begin("aka_asm", data, info, (tuple(grid), tuple(block)),
                                                               shared_bytes, values))
        except CaptureSkip as exc:
            self.skipped.append(str(exc))
        except Exception as exc:
            self.skipped.append(f"recorder error: {type(exc).__name__}: {exc}"[:400])
        try:
            result = run()
        except BaseException as exc:
            self._leave(f"the launch raised {type(exc).__name__}")
            raise
        try:
            self._leave()
        except Exception as exc:
            self.skipped.append(f"recorder error: {type(exc).__name__}: {exc}"[:400])
        return result


def _from_buffer(explicit, packed: bytes, strict: bool = False) -> list[bytes]:
    """Each declared argument's bytes in a packed buffer; ``strict``: every other byte must be zero."""
    values = []
    covered = bytearray(len(packed))
    for argument in explicit:
        if argument.offset + argument.size > len(packed):
            raise CaptureSkip(f"the argument buffer ({len(packed)} bytes) ends before argument "
                              f"{argument.name or argument.offset}")
        values.append(packed[argument.offset:argument.offset + argument.size])
        covered[argument.offset:argument.offset + argument.size] = b"\1" * argument.size
    if strict:
        stray = next((at for at, (byte, seen) in enumerate(zip(packed, covered)) if byte and not seen), None)
        if stray is not None:
            raise CaptureSkip(f"the argument buffer holds a nonzero byte at offset {stray}, "
                              "in no argument its metadata declares")
    return values


__all__ = ["CaptureSkip", "LaunchRecorder", "RECORDER", "RECORDER_ENV", "embedded_address", "runtime_memory"]
