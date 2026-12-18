"""Kernel descriptions read from an AMDGPU code object's metadata note.

An AMDHSA code object carries one ``NT_AMDGPU_METADATA`` note: a MessagePack
map whose ``amdhsa.kernels`` list gives, per kernel, its symbol, kernarg
segment size, LDS size and the offset, size and kind of every argument. The
sanitize capture lane reads it to decode a launch's argument buffer, and the
evaluation-tool images read the same file from their own tree to rebuild that
launch for replay. Standard library only, so both sides can import it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

NT_AMDGPU_METADATA = 32
_SHT_NOTE = 7
_ELF_MAGIC = b"\x7fELF"
_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


class CodeObjectError(ValueError):
    pass


@dataclass(frozen=True)
class KernelArgument:
    offset: int
    size: int
    value_kind: str
    name: str = ""

    @property
    def hidden(self) -> bool:
        return self.value_kind.startswith("hidden_")


@dataclass(frozen=True)
class KernelInfo:
    name: str
    symbol: str
    kernarg_segment_size: int
    group_segment_fixed_size: int
    arguments: tuple[KernelArgument, ...]

    @property
    def explicit(self) -> tuple[KernelArgument, ...]:
        return tuple(argument for argument in self.arguments if not argument.hidden)


class _Reader:
    """A MessagePack decoder for the subset LLVM writes (no extension types)."""

    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def _take(self, count: int) -> bytes:
        if self.at + count > len(self.data):
            raise CodeObjectError("truncated metadata note")
        chunk = self.data[self.at:self.at + count]
        self.at += count
        return chunk

    def _unsigned(self, count: int) -> int:
        return int.from_bytes(self._take(count), "big")

    def value(self, depth: int = 0) -> Any:
        if depth > 64:
            raise CodeObjectError("metadata nests too deeply")
        tag = self._take(1)[0]
        if tag <= 0x7F:
            return tag
        if tag >= 0xE0:
            return tag - 0x100
        if 0x80 <= tag <= 0x8F:
            return self._map(tag & 0x0F, depth)
        if 0x90 <= tag <= 0x9F:
            return [self.value(depth + 1) for _ in range(tag & 0x0F)]
        if 0xA0 <= tag <= 0xBF:
            return self._take(tag & 0x1F).decode("utf-8", "replace")
        simple = {0xC0: None, 0xC2: False, 0xC3: True}
        if tag in simple:
            return simple[tag]
        if tag in (0xC4, 0xC5, 0xC6):
            return self._take(self._unsigned(1 << (tag - 0xC4)))
        if tag == 0xCA:
            return struct.unpack(">f", self._take(4))[0]
        if tag == 0xCB:
            return struct.unpack(">d", self._take(8))[0]
        if 0xCC <= tag <= 0xCF:
            return self._unsigned(1 << (tag - 0xCC))
        if 0xD0 <= tag <= 0xD3:
            width = 1 << (tag - 0xD0)
            return int.from_bytes(self._take(width), "big", signed=True)
        if tag in (0xD9, 0xDA, 0xDB):
            return self._take(self._unsigned(1 << (tag - 0xD9))).decode("utf-8", "replace")
        if tag in (0xDC, 0xDD):
            return [self.value(depth + 1) for _ in range(self._unsigned(2 if tag == 0xDC else 4))]
        if tag in (0xDE, 0xDF):
            return self._map(self._unsigned(2 if tag == 0xDE else 4), depth)
        raise CodeObjectError(f"unsupported MessagePack tag 0x{tag:02x}")

    def _map(self, count: int, depth: int) -> dict:
        result = {}
        for _ in range(count):
            key = self.value(depth + 1)
            result[key] = self.value(depth + 1)
        return result


def _sections(data: bytes) -> list[tuple[int, int, int]]:
    """(type, offset, size) of every section of a little-endian ELF64 file."""
    if data[:4] != _ELF_MAGIC or data[4] != 2 or data[5] != 1:
        raise CodeObjectError("not a little-endian ELF64 code object")
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    if not shoff or shentsize < 64 or shoff + shnum * shentsize > len(data):
        raise CodeObjectError("the code object has no readable section table")
    sections = []
    for index in range(shnum):
        base = shoff + index * shentsize
        kind = struct.unpack_from("<I", data, base + 4)[0]
        offset, size = struct.unpack_from("<QQ", data, base + 0x18)
        sections.append((kind, offset, size))
    return sections


def metadata(data: bytes) -> dict:
    """The decoded ``NT_AMDGPU_METADATA`` map of a code object."""
    for kind, offset, size in _sections(data):
        if kind != _SHT_NOTE or offset + size > len(data):
            continue
        at, end = offset, offset + size
        while at + 12 <= end:
            namesz, descsz, note_type = struct.unpack_from("<III", data, at)
            name_at = at + 12
            desc_at = name_at + ((namesz + 3) & ~3)
            name = data[name_at:name_at + namesz].rstrip(b"\0")
            if desc_at + descsz > end:
                break
            if name == b"AMDGPU" and note_type == NT_AMDGPU_METADATA:
                decoded = _Reader(data[desc_at:desc_at + descsz]).value()
                if not isinstance(decoded, dict):
                    raise CodeObjectError("the AMDGPU metadata note is not a map")
                return decoded
            at = desc_at + ((descsz + 3) & ~3)
    raise CodeObjectError("the code object has no AMDGPU metadata note")


def kernels(data: bytes) -> dict[str, KernelInfo]:
    """Every kernel of a code object, by name."""
    result = {}
    for entry in metadata(data).get("amdhsa.kernels") or []:
        if not isinstance(entry, dict):
            raise CodeObjectError("a kernel metadata entry is not a map")
        arguments = tuple(
            KernelArgument(offset=int(arg[".offset"]), size=int(arg[".size"]),
                           value_kind=str(arg.get(".value_kind", "")), name=str(arg.get(".name", "")))
            for arg in entry.get(".args") or [] if isinstance(arg, dict))
        name = str(entry.get(".name", ""))
        result[name] = KernelInfo(
            name=name, symbol=str(entry.get(".symbol", "")),
            kernarg_segment_size=int(entry.get(".kernarg_segment_size", 0)),
            group_segment_fixed_size=int(entry.get(".group_segment_fixed_size", 0)),
            arguments=tuple(sorted(arguments, key=lambda argument: argument.offset)))
    return result


def target(data: bytes) -> str:
    """The code object's ``amdhsa.target`` triple (for example ``amdgcn-amd-amdhsa--gfx950``)."""
    return str(metadata(data).get("amdhsa.target", ""))


def image_size(data: bytes) -> int:
    """The byte length of a code object or uncompressed offload bundle that starts ``data``.

    HIP's module loaders take a pointer without a length; the length follows
    from the ELF section table (which the linker places last) or the bundle
    table. Zero when it cannot be determined.
    """
    if data[:4] == _ELF_MAGIC and len(data) >= 64 and data[4] == 2:
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        phoff = struct.unpack_from("<Q", data, 0x20)[0]
        phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", data, 0x36)
        end = max(shoff + shentsize * shnum, phoff + phentsize * phnum, 64)
        if shoff and shnum:
            sections = []
            for index in range(shnum):
                base = shoff + index * shentsize
                if base + 64 > len(data):
                    return 0
                kind = struct.unpack_from("<I", data, base + 4)[0]
                offset, size = struct.unpack_from("<QQ", data, base + 0x18)
                if kind != 8:  # SHT_NOBITS occupies no file bytes
                    sections.append(offset + size)
            end = max([end, *sections])
        return end
    if data[:len(_BUNDLE_MAGIC)] == _BUNDLE_MAGIC and len(data) >= 32:
        count = struct.unpack_from("<Q", data, 24)[0]
        at, end = 32, 32
        for _ in range(count):
            if at + 24 > len(data):
                return 0
            offset, size, triple_size = struct.unpack_from("<QQQ", data, at)
            at += 24 + triple_size
            end = max(end, offset + size, at)
        return end
    return 0


def elf_for_arch(data: bytes, arch: str) -> bytes:
    """The ELF code object for ``arch``: ``data`` itself, or its entry in an uncompressed offload bundle.

    A bundle with different images for ``arch`` (feature variants such as
    ``xnack+`` and ``xnack-``) is ambiguous: the runtime picks one by the
    device's settings, so none is taken as the one that ran.
    """
    if data[:4] == _ELF_MAGIC:
        return bytes(data)
    if data[:len(_BUNDLE_MAGIC)] != _BUNDLE_MAGIC or len(data) < 32:
        raise CodeObjectError("neither an ELF code object nor an uncompressed offload bundle")
    count = struct.unpack_from("<Q", data, 24)[0]
    at = 32
    found: dict[bytes, str] = {}
    for _ in range(min(count, 4096)):
        if at + 24 > len(data):
            break
        offset, size, triple_size = struct.unpack_from("<QQQ", data, at)
        triple = data[at + 24:at + 24 + triple_size].decode("utf-8", "replace")
        at += 24 + triple_size
        # hipv4-amdgcn-amd-amdhsa--gfx950[:sramecc+:xnack-]
        if triple.startswith("hip") and triple.split(":")[0].endswith(f"-{arch}"):
            entry = data[offset:offset + size]
            if entry[:4] == _ELF_MAGIC:
                found.setdefault(bytes(entry), triple)
    if len(found) > 1:
        raise CodeObjectError(f"the offload bundle has {len(found)} different {arch} code objects "
                              f"({', '.join(sorted(found.values()))}); which one ran is not known")
    if found:
        return next(iter(found))
    raise CodeObjectError(f"the offload bundle has no {arch} code object")


__all__ = ["CodeObjectError", "KernelArgument", "KernelInfo", "NT_AMDGPU_METADATA", "elf_for_arch", "image_size",
           "kernels", "metadata", "target"]
