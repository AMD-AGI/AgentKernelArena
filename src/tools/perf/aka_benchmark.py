"""Self-contained graph-first GPU benchmark helpers.

This module is copied next to task performance entrypoints as
``_aka_benchmark.py``.  Keep its runtime dependencies limited to the Python
standard library and PyTorch so materialized task workspaces remain portable.

PyTorch exposes the CUDA API namespace on both CUDA and ROCm builds, so the
``torch.cuda`` calls below intentionally cover CUDA Graph and HIP Graph.
"""

from __future__ import annotations

import math
import os
import random
import re
import statistics
import time
import warnings
from typing import Any, Callable

import torch


_EMPTY_GRAPH_FLOOR_MS = 1.0e-4
_FORCE_EVENT_ENV = "AKA_BENCHMARK_FORCE_EVENT"


class _EmptyGraphCapture(RuntimeError):
    """Raised when PyTorch explicitly reports a capture with no GPU nodes."""


_CURRENT_STREAM_EXPRESSION = re.compile(
    r"\s*(?:(?:at|c10)::cuda::getCurrentCUDAStream|"
    r"(?:at|c10)::hip::getCurrentHIPStream|"
    r"at::hip::getCurrentHIPStreamMasqueradingAsCUDA)"
    r"\s*\(\s*[^()]*\s*\)"
    r"\s*(?:\.\s*stream\s*\(\s*\))?\s*",
    re.IGNORECASE | re.DOTALL,
)
_PLAIN_ASSIGNMENT = re.compile(
    r"\b([A-Za-z_]\w*)\s*=(?!=)\s*([^;{}]*);",
    re.DOTALL,
)
_CAPTURE_UNSAFE_HIP_API = re.compile(
    r"\b(?:hip|cuda)(?:DeviceSynchronize|StreamSynchronize|EventSynchronize|"
    r"DeviceReset|StreamQuery|EventQuery|Malloc\w*|Free\w*|HostMalloc|"
    r"HostFree|ExtMalloc\w*)\s*\("
)
_EXPLICIT_LAUNCH_APIS = {
    # API name: zero-based stream-argument position.
    "hipLaunchKernelGGL": 4,
    "hipLaunchKernel": 5,
    "cudaLaunchKernel": 5,
    "hipLaunchCooperativeKernel": 5,
    "cudaLaunchCooperativeKernel": 5,
    "hipExtLaunchKernel": 5,
    "hipModuleLaunchKernel": 8,
    "hipExtModuleLaunchKernel": 8,
    "cudaModuleLaunchKernel": 8,
    "hipMemcpyAsync": 4,
    "cudaMemcpyAsync": 4,
    "hipMemcpy2DAsync": 7,
    "cudaMemcpy2DAsync": 7,
    "hipMemcpy3DAsync": 1,
    "cudaMemcpy3DAsync": 1,
    "hipMemcpyPeerAsync": 5,
    "cudaMemcpyPeerAsync": 5,
    "hipMemcpyToSymbolAsync": 5,
    "cudaMemcpyToSymbolAsync": 5,
    "hipMemcpyFromSymbolAsync": 5,
    "cudaMemcpyFromSymbolAsync": 5,
    "hipMemsetAsync": 3,
    "cudaMemsetAsync": 3,
    "hipMemset2DAsync": 5,
    "cudaMemset2DAsync": 5,
    "hipMemset3DAsync": 3,
    "cudaMemset3DAsync": 3,
    "hipMemPrefetchAsync": 3,
    "cudaMemPrefetchAsync": 3,
    "hipGraphLaunch": 1,
    "cudaGraphLaunch": 1,
    "hipStreamWaitEvent": 0,
    "cudaStreamWaitEvent": 0,
    "hipEventRecord": 1,
    "cudaEventRecord": 1,
}
_UNKNOWN_ASYNC_OR_LAUNCH_API = re.compile(
    r"\b((?:hip|cuda)[A-Za-z_]\w*(?:Async|Launch[A-Za-z_]*))\s*\("
)
_MEMORY_API = re.compile(
    r"\b((?:hip|cuda)(?:Memcpy|Memset)[A-Za-z0-9_]*)\s*\("
)
_CAPTURE_UNSAFE_CALLBACK_OR_ALLOCATION = re.compile(
    r"\b(?:hip|cuda)(?:LaunchHostFunc|StreamAddCallback|MallocAsync|"
    r"MallocFromPoolAsync|FreeAsync)\s*\("
)


def _strip_cpp_comments_and_literals(source: str) -> str:
    """Blank C/C++ comments and literals while retaining source positions."""

    chars = list(source)
    index = 0
    length = len(chars)
    while index < length:
        if source.startswith("//", index):
            end = source.find("\n", index + 2)
            end = length if end < 0 else end
            for pos in range(index, end):
                chars[pos] = " "
            index = end
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            end = length - 2 if end < 0 else end
            for pos in range(index, min(length, end + 2)):
                if chars[pos] != "\n":
                    chars[pos] = " "
            index = min(length, end + 2)
            continue
        if source[index] in {'"', "'"}:
            quote = source[index]
            chars[index] = " "
            index += 1
            while index < length:
                if source[index] == "\\":
                    chars[index] = " "
                    if index + 1 < length:
                        if chars[index + 1] != "\n":
                            chars[index + 1] = " "
                        index += 2
                    else:
                        index += 1
                    continue
                terminal = source[index] == quote
                if chars[index] != "\n":
                    chars[index] = " "
                index += 1
                if terminal:
                    break
            continue
        index += 1
    code = "".join(chars)
    # These tasks compile HIP sources with USE_ROCM defined. Retain the active
    # branch so a portable CUDA/ROCm source does not look like it reassigns the
    # stream to nullptr. Only handle a flat conditional; nested/unknown
    # preprocessing deliberately remains conservative.
    rocm_conditional = re.compile(
        r"^[ \t]*#[ \t]*(?:if[ \t]+defined[ \t]*\([ \t]*USE_ROCM[ \t]*\)"
        r"|ifdef[ \t]+USE_ROCM)[ \t]*\n"
        r"(?P<active>(?:(?!^[ \t]*#[ \t]*(?:else|endif)\b)[\s\S])*)"
        r"^[ \t]*#[ \t]*else\b[ \t]*\n"
        r"(?:(?!^[ \t]*#[ \t]*endif\b)[\s\S])*"
        r"^[ \t]*#[ \t]*endif\b[ \t]*(?:\n|$)",
        re.MULTILINE,
    )
    code = rocm_conditional.sub(lambda match: match.group("active"), code)
    # Common task sources retain synchronization-only debug blocks. If DEBUG is
    # absent, a flat ``#ifdef DEBUG`` selects its ``#else`` branch (when any),
    # not an empty block. Preserve that branch so unsafe production work cannot
    # be hidden by a harmless disabled debug arm. Nested/compound conditions are
    # left intact and therefore fail closed if either arm is capture-unsafe.
    if not re.search(r"^\s*#\s*define\s+DEBUG\b", code, re.MULTILINE):
        debug_with_else = re.compile(
            r"^[ \t]*#[ \t]*(?:ifdef[ \t]+DEBUG|"
            r"if[ \t]+defined[ \t]*\([ \t]*DEBUG[ \t]*\))[ \t]*\n"
            r"(?:(?!^[ \t]*#[ \t]*(?:if|ifdef|ifndef|else|endif)\b)[\s\S])*"
            r"^[ \t]*#[ \t]*else\b[ \t]*\n"
            r"(?P<production>(?:(?!^[ \t]*#[ \t]*(?:if|ifdef|ifndef|endif)\b)[\s\S])*)"
            r"^[ \t]*#[ \t]*endif\b[ \t]*(?:\n|$)",
            re.MULTILINE,
        )
        code = debug_with_else.sub(
            lambda match: match.group("production"), code
        )
        debug_without_else = re.compile(
            r"^[ \t]*#[ \t]*(?:ifdef[ \t]+DEBUG|"
            r"if[ \t]+defined[ \t]*\([ \t]*DEBUG[ \t]*\))[ \t]*\n"
            r"(?:(?!^[ \t]*#[ \t]*(?:if|ifdef|ifndef|else|endif)\b)[\s\S])*"
            r"^[ \t]*#[ \t]*endif\b[ \t]*(?:\n|$)",
            re.MULTILINE,
        )
        code = debug_without_else.sub("", code)
    return code


def _split_top_level_cpp_args(arguments: str) -> list[str]:
    """Split a C++ call/configuration argument list at top-level commas."""

    result: list[str] = []
    start = 0
    round_depth = square_depth = brace_depth = 0
    for index, char in enumerate(arguments):
        if char == "(":
            round_depth += 1
        elif char == ")":
            round_depth = max(0, round_depth - 1)
        elif char == "[":
            square_depth += 1
        elif char == "]":
            square_depth = max(0, square_depth - 1)
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth = max(0, brace_depth - 1)
        elif char == "," and not (round_depth or square_depth or brace_depth):
            result.append(arguments[start:index].strip())
            start = index + 1
    result.append(arguments[start:].strip())
    return result


def _balanced_call_arguments(source: str, opening: int) -> str | None:
    depth = 0
    for index in range(opening, len(source)):
        char = source[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return source[opening + 1 : index]
    return None


def _scope_stack_at(source: str, position: int) -> tuple[int, ...]:
    stack: list[int] = []
    for index, char in enumerate(source[:position]):
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            stack.pop()
    return tuple(stack)


def _scope_is_ancestor(
    possible_ancestor: tuple[int, ...], descendant: tuple[int, ...]
) -> bool:
    return descendant[: len(possible_ancestor)] == possible_ancestor


def _matching_open_paren(source: str, closing: int) -> int | None:
    depth = 0
    for index in range(closing, -1, -1):
        char = source[index]
        if char == ")":
            depth += 1
        elif char == "(":
            depth -= 1
            if depth == 0:
                return index
    return None


def _function_definition_at(
    source: str, position: int
) -> tuple[str, list[str], int] | None:
    """Return the enclosing function name, parameter names, and body scope.

    This intentionally recognizes only ordinary C/C++ function definitions.
    Unusual macro-generated or indirect launch plumbing fails closed.
    """

    control_words = {"if", "for", "while", "switch", "catch"}
    for body_open in reversed(_scope_stack_at(source, position)):
        prefix = source[:body_open].rstrip()
        # Permit common trailing qualifiers between the parameter list and body.
        prefix = re.sub(
            r"(?:\b(?:const|noexcept|override|final)\b\s*)+$", "", prefix
        ).rstrip()
        if not prefix.endswith(")"):
            continue
        closing = len(prefix) - 1
        opening = _matching_open_paren(prefix, closing)
        if opening is None:
            continue
        name_match = re.search(
            r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*$", prefix[:opening]
        )
        if name_match is None:
            continue
        qualified_name = name_match.group(1)
        name = qualified_name.rsplit("::", 1)[-1]
        if name in control_words:
            continue

        parameter_names: list[str] = []
        for parameter in _split_top_level_cpp_args(prefix[opening + 1 : closing]):
            parameter = parameter.split("=", 1)[0].strip()
            if not parameter or parameter == "void" or parameter == "...":
                continue
            identifiers = re.findall(r"\b[A-Za-z_]\w*\b", parameter)
            if not identifiers:
                return None
            parameter_names.append(identifiers[-1])
        return qualified_name, parameter_names, body_open
    return None


def _same_function_assignments(
    name: str, source: str, position: int
) -> list[re.Match[str]]:
    """Return every prior assignment to ``name`` in the launch function.

    An assignment in a completed child scope can still mutate a variable from
    the enclosing scope. Ignoring it would incorrectly prove code such as
    ``if (bad) { stream = 0; }`` safe. We therefore inspect every assignment in
    the function and accept only direct authoritative current-stream values.
    """

    launch_function = _function_definition_at(source, position)
    launch_body = launch_function[2] if launch_function is not None else None
    assignments: list[re.Match[str]] = []
    for assignment in _PLAIN_ASSIGNMENT.finditer(source, 0, position):
        if assignment.group(1) != name:
            continue
        assignment_function = _function_definition_at(source, assignment.start())
        assignment_body = (
            assignment_function[2] if assignment_function is not None else None
        )
        if assignment_body == launch_body:
            assignments.append(assignment)
    return assignments


def _assignment_is_plain_stream_declaration(
    source: str, assignment: re.Match[str]
) -> bool:
    """Recognize an unconditional local stream declaration initializer."""

    boundary = max(
        source.rfind(";", 0, assignment.start()),
        source.rfind("{", 0, assignment.start()),
        source.rfind("}", 0, assignment.start()),
    )
    declaration_prefix = source[boundary + 1 : assignment.start()]
    return re.fullmatch(
        r"\s*(?:(?:const|constexpr)\s+)*"
        r"(?:auto|(?:hip|cuda)Stream_t)(?:\s+const)?"
        r"(?:\s*[*&])?\s*",
        declaration_prefix,
    ) is not None


def _has_visible_uninitialized_stream_declaration(
    name: str, source: str, position: int
) -> bool:
    """Reject a local declaration that can shadow a proven outer stream."""

    launch_scope = _scope_stack_at(source, position)
    launch_function = _function_definition_at(source, position)
    launch_body = launch_function[2] if launch_function is not None else None
    declaration_pattern = re.compile(
        rf"\b(?:(?:const|constexpr)\s+)*(?:auto|(?:hip|cuda)Stream_t)"
        rf"(?:\s+const)?(?:\s*[*&])?\s+{re.escape(name)}\b"
    )
    for declaration in declaration_pattern.finditer(source, 0, position):
        declaration_function = _function_definition_at(source, declaration.start())
        declaration_body = (
            declaration_function[2] if declaration_function is not None else None
        )
        if declaration_body != launch_body:
            # Function parameters occur before the body and are handled by
            # call-edge provenance below.
            continue
        declaration_scope = _scope_stack_at(source, declaration.start())
        if not _scope_is_ancestor(declaration_scope, launch_scope):
            continue
        statement_end = source.find(";", declaration.end(), position)
        if statement_end < 0:
            return True
        initialized = any(
            declaration.start() <= assignment.start() < statement_end
            for assignment in _PLAIN_ASSIGNMENT.finditer(
                source, declaration.start(), statement_end + 1
            )
            if assignment.group(1) == name
        )
        if not initialized:
            return True
    return False


def _parameter_has_current_stream_provenance(
    name: str,
    source: str,
    position: int,
    all_sources: list[str],
    visited: set[tuple[int, int, str]],
) -> bool:
    function = _function_definition_at(source, position)
    if function is None:
        return False
    function_name, parameter_names, body_open = function
    # An unqualified definition nested in a namespace/class cannot be matched
    # safely to text-only call sites without a C++ name resolver. Ordinary task
    # split wrappers are global; unusual plumbing intentionally falls back.
    if "::" not in function_name and _scope_stack_at(source, body_open):
        return False
    try:
        parameter_index = parameter_names.index(name)
    except ValueError:
        return False

    definitions = []
    for definition_source in all_sources:
        for brace in re.finditer(r"\{", definition_source):
            definition = _function_definition_at(
                definition_source, brace.start() + 1
            )
            if (
                definition is not None
                and definition[0] == function_name
                and definition[2] == brace.start()
            ):
                definitions.append((definition_source, brace.start()))
    if len(definitions) != 1:
        return False

    call_arguments: list[tuple[str, str, int]] = []
    call_pattern = re.compile(
        rf"(?<![A-Za-z0-9_:>.]){re.escape(function_name)}\s*\("
    )
    for caller_source in all_sources:
        for call in call_pattern.finditer(caller_source):
            # A real call must be inside another function body. This excludes
            # global declarations and the target function definition itself.
            caller_function = _function_definition_at(caller_source, call.start())
            if caller_function is None:
                continue
            arguments = _balanced_call_arguments(caller_source, call.end() - 1)
            if arguments is None:
                return False
            parts = _split_top_level_cpp_args(arguments)
            if len(parts) <= parameter_index:
                return False
            call_arguments.append(
                (parts[parameter_index], caller_source, call.start())
            )

    # Require proof for at least one call edge, and for every visible call edge.
    if not call_arguments:
        return False
    return all(
        _stream_expression_is_current(
            argument,
            caller_source,
            call_position,
            all_sources,
            visited,
        )
        for argument, caller_source, call_position in call_arguments
    )


def _stream_expression_is_current(
    expression: str,
    source: str,
    launch_position: int,
    all_sources: list[str],
    visited: set[tuple[int, int, str]] | None = None,
) -> bool:
    if _CURRENT_STREAM_EXPRESSION.fullmatch(expression):
        return True
    if re.fullmatch(r"\s*[A-Za-z_]\w*\s*", expression) is None:
        return False
    name = expression.strip()

    assignments = _same_function_assignments(name, source, launch_position)
    if any(
        _CURRENT_STREAM_EXPRESSION.fullmatch(assignment.group(2)) is None
        for assignment in assignments
    ):
        return False
    if _has_visible_uninitialized_stream_declaration(
        name, source, launch_position
    ):
        return False

    launch_scope = _scope_stack_at(source, launch_position)
    if any(
        _assignment_is_plain_stream_declaration(source, assignment)
        and _scope_is_ancestor(
            _scope_stack_at(source, assignment.start()), launch_scope
        )
        for assignment in assignments
    ):
        return True

    if visited is None:
        visited = set()
    provenance_key = (id(source), launch_position, name)
    if provenance_key in visited:
        return False
    visited.add(provenance_key)
    return _parameter_has_current_stream_provenance(
        name, source, launch_position, all_sources, visited
    )


def _stream_expression_is_legacy_default(expression: str) -> bool:
    normalized = re.sub(r"[\s()]", "", expression)
    return normalized in {
        "0",
        "NULL",
        "nullptr",
        "hipStreamDefault",
        "cudaStreamDefault",
    }


def hip_source_graph_capture_policy(*source_paths: Any) -> tuple[bool, str | None]:
    """Conservatively decide whether HIP/CUDA source follows capture stream.

    A PyTorch graph capture uses a non-default side stream.  A compiled kernel
    that launches on literal stream zero can therefore escape capture while
    capturable tensor setup still makes the graph look non-empty.  Callers use
    this preflight to force *both* sides of a comparison to GPU-event timing
    unless every visible launch has an explicit current-stream provenance.

    Multiple files may be supplied for split C++/HIP wrappers: a current stream
    acquired in the fixed C++ binding can then justify the stream parameter
    used by the editable HIP launcher.  Unknown constructs intentionally fail
    closed; Event timing is preferable to a fabricated graph speedup.
    """

    if not source_paths:
        return False, "hip_source_launch_stream_unverified"

    sources: list[str] = []
    for path in source_paths:
        try:
            with open(path, encoding="utf-8") as source_file:
                raw_source = source_file.read()
        except (OSError, UnicodeError):
            return False, "hip_source_unreadable"
        if "AKA_BENCHMARK_EVENT_ONLY" in raw_source:
            return False, "hip_source_declares_event_only"
        sources.append(_strip_cpp_comments_and_literals(raw_source))

    if any(
        _CAPTURE_UNSAFE_HIP_API.search(source)
        or _CAPTURE_UNSAFE_CALLBACK_OR_ALLOCATION.search(source)
        for source in sources
    ):
        return False, "hip_source_contains_capture_unsafe_api"

    known_stream_apis = set(_EXPLICIT_LAUNCH_APIS)
    for source in sources:
        for api_match in _MEMORY_API.finditer(source):
            # Streamless memcpy/memset APIs either use the legacy default
            # stream or synchronize the host and are not safe to capture here.
            # Known *Async variants are validated below using their exact
            # stream-argument positions; all other memory APIs fail closed.
            if api_match.group(1) not in known_stream_apis:
                return False, "hip_source_contains_capture_unsafe_api"
        for api_match in _UNKNOWN_ASYNC_OR_LAUNCH_API.finditer(source):
            if api_match.group(1) not in known_stream_apis:
                return False, "hip_source_launch_stream_unverified"

    launch_streams: list[tuple[str | None, str, int]] = []

    for source in sources:
        # Native triple-chevron launch syntax. Three configuration arguments
        # (or fewer) imply the legacy default stream; the fourth is the stream.
        position = 0
        while True:
            opening = source.find("<<<", position)
            if opening < 0:
                break
            closing = source.find(">>>", opening + 3)
            if closing < 0:
                launch_streams.append((None, source, opening))
                break
            config = _split_top_level_cpp_args(source[opening + 3 : closing])
            launch_streams.append(
                (config[3] if len(config) >= 4 else None, source, opening)
            )
            position = closing + 3

        # Runtime launch and asynchronous memory APIs.
        for api_name, stream_index in _EXPLICIT_LAUNCH_APIS.items():
            pattern = re.compile(rf"\b{re.escape(api_name)}\s*\(")
            for match in pattern.finditer(source):
                arguments = _balanced_call_arguments(source, match.end() - 1)
                if arguments is None:
                    launch_streams.append((None, source, match.start()))
                    continue
                parts = _split_top_level_cpp_args(arguments)
                launch_streams.append((
                    parts[stream_index] if len(parts) > stream_index else None,
                    source,
                    match.start(),
                ))

        # Launch-config structures and multi-device launch arrays do not expose
        # a stream expression in a form this task-local helper can prove.
        if re.search(
            r"\b(?:hip|cuda)(?:LaunchKernelEx|LaunchCooperativeKernelMultiDevice)\s*\(",
            source,
        ):
            return False, "hip_source_launch_stream_unverified"

    if not launch_streams:
        return False, "hip_source_launch_stream_unverified"
    if any(stream is None for stream, _source, _position in launch_streams):
        return False, "hip_source_uses_legacy_default_stream"
    if any(
        _stream_expression_is_legacy_default(stream)
        for stream, _source, _position in launch_streams
        if stream is not None
    ):
        return False, "hip_source_uses_legacy_default_stream"
    if any(
        not _stream_expression_is_current(
            stream,
            source,
            position,
            sources,
        )
        for stream, source, position in launch_streams
        if stream is not None
    ):
        return False, "hip_source_launch_stream_unverified"
    return True, None


def _positive_int(value: int, minimum: int = 1) -> int:
    return max(minimum, int(value))


def _require_gpu_timing() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU benchmark unavailable: torch.cuda.is_available() is false; "
            "CPU wall-clock timing is not a valid kernel score"
        )


def _event_elapsed_ms(start_event: Any, end_event: Any) -> float:
    value = float(start_event.elapsed_time(end_event))
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(f"invalid GPU event elapsed time: {value!r}")
    return value


def _wait_for_event(end_event: Any) -> None:
    # Event-local synchronization avoids stalling unrelated streams where the
    # backend supports it.  Older/mocked PyTorch implementations may only
    # expose device-wide synchronization.
    synchronize = getattr(end_event, "synchronize", None)
    if synchronize is not None:
        synchronize()
    else:
        torch.cuda.synchronize()


def _sample_observers(timed_run: Any | None) -> tuple[Any, Any]:
    observers = []
    for name in ("before_sample", "after_sample"):
        observer = getattr(timed_run, name, None)
        if observer is not None and not callable(observer):
            raise TypeError(f"TimedRun.{name} must be callable or None")
        observers.append(observer)
    return observers[0], observers[1]


def benchmark_cuda_event_samples(
    fn: Callable[[], Any],
    repetition: int = 100,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> list[float]:
    """Return eager per-call GPU-event samples in milliseconds.

    This is the explicit fallback path for callables that cannot be captured in
    a CUDA/HIP Graph.  ``prepare_fn``, when provided, is enqueued before the
    start event for each sample. It never falls back further to a CPU timer.
    An optional collector retains the last actual measured return value and
    re-invokes this same eager callable; it does not represent a captured graph.
    """

    if timed_run is not None:
        timed_run._bind(None, None)
    observer, after_observer = _sample_observers(timed_run)
    _require_gpu_timing()
    repetition = _positive_int(repetition)
    samples: list[float] = []
    measured_output = None
    measured_stream = None
    for _ in range(repetition):
        # Only the final sample is retained. Release a previous sample before
        # the next interval, so it does not overlap the next output allocation.
        measured_output = None
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        if prepare_fn is not None:
            prepare_fn()
        if timed_run is not None:
            measured_stream = torch.cuda.current_stream()
        if observer is not None:
            observer(1)
        start_event.record()
        if timed_run is None:
            fn()
        else:
            measured_output = fn()
        end_event.record()
        _wait_for_event(end_event)
        samples.append(_event_elapsed_ms(start_event, end_event))
        if after_observer is not None:
            after_observer(measured_output)
    if timed_run is not None:
        def _rerun_eager() -> Any:
            _require_gpu_timing()
            # Order caller-side input changes before this invocation. Use the
            # measured stream and the same preparation/callable as each sample.
            measured_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(measured_stream):
                if prepare_fn is not None:
                    prepare_fn()
                outputs = fn()
                torch.cuda.synchronize()
            return outputs

        def _rerun_eager_timed() -> tuple[Any, float]:
            _require_gpu_timing()
            measured_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(measured_stream):
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                if prepare_fn is not None:
                    prepare_fn()
                start_event.record()
                outputs = fn()
                end_event.record()
                _wait_for_event(end_event)
            return outputs, _event_elapsed_ms(start_event, end_event)

        # Bind only after every measured sample and its GPU timing succeeded.
        # Never obtain this value from a new untimed call after measurement.
        timed_run._bind(_rerun_eager, measured_output, _rerun_eager_timed)
        def _single_eager(before_replay: Callable[[Any], Any] | None) -> Any:
            if before_replay is not None:
                before_replay(timed_run.outputs)
            return _rerun_eager()

        timed_run._single_invocation = _single_eager
    return samples


# PyTorch aborts the process when a graph whose capture failed is destroyed
# (for example after a call left a forked stream unjoined: "The graph should be
# registered to the state"). Such graphs are kept alive here instead, so the
# failure is reported; a process holding one must end without finalizing them
# (see ``failed_captures``).
_FAILED_CAPTURES: list[Any] = []


def failed_captures() -> int:
    """How many graphs failed to capture in this process (they are never destroyed)."""
    return len(_FAILED_CAPTURES)


def _capture_graph(
    fn: Callable[[], Any],
    repeats: int,
    stream: Any,
    prepare_fn: Callable[[], Any] | None = None,
    output_holder: list[Any] | None = None,
    pool: Any = None,
) -> Any:
    graph = torch.cuda.CUDAGraph()
    if prepare_fn is not None:
        with torch.cuda.stream(stream):
            prepare_fn()
        # Preparation is intentionally outside capture.  Completing it here
        # gives the captured stateful operation a stable initial input.
        synchronize = getattr(stream, "synchronize", None)
        if synchronize is not None:
            synchronize()
        else:
            torch.cuda.synchronize()
    try:
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, **({} if pool is None else {"pool": pool})):
                    for _ in range(repeats):
                        captured_outputs = fn()
                        if output_holder is not None:
                            output_holder[:] = [captured_outputs]
    except BaseException as exc:
        _FAILED_CAPTURES.append(graph)
        # Ending a failed capture can raise its own error from the graph's
        # __exit__, which would hide what the captured code raised. Re-raise a
        # BaseException that is not an Exception (for example the evaluator's
        # tampering error) so generic handlers cannot relabel it.
        if isinstance(exc, Exception):
            cause = exc.__context__
            while cause is not None:
                if not isinstance(cause, Exception):
                    raise cause from None
                cause = cause.__context__
        raise
    torch.cuda.synchronize()
    if any(
        "graph is empty" in str(item.message).lower()
        for item in captured_warnings
    ):
        raise _EmptyGraphCapture("PyTorch reported an empty CUDA/HIP Graph")
    return graph


def _graph_replay_samples(
    graph: Any,
    stream: Any,
    samples: int,
    calls_per_replay: int,
    prepare_fn: Callable[[], Any] | None = None,
    before_sample: Callable[[int], Any] | None = None,
    after_sample: Callable[[], Any] | None = None,
) -> list[float]:
    values: list[float] = []
    for _ in range(samples):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        # CUDAGraph.replay() launches on the current stream.  Keep the replay
        # and both timing events under the captured side-stream context so the
        # events cannot accidentally bracket an idle stream.
        with torch.cuda.stream(stream):
            if prepare_fn is not None:
                # Enqueue preparation before the start event. Stream ordering
                # makes replay consume the fresh state without charging the
                # preparation work to the kernel sample.
                prepare_fn()
            if before_sample is not None:
                before_sample(calls_per_replay)
            start_event.record(stream)
            graph.replay()
            end_event.record(stream)
        _wait_for_event(end_event)
        values.append(
            _event_elapsed_ms(start_event, end_event) / float(calls_per_replay)
        )
        if after_sample is not None:
            after_sample()
    return values


def _fallback_metadata(
    metadata: dict[str, Any],
    repetition: int,
    reason: str,
) -> dict[str, Any]:
    del repetition
    metadata.update(
        {
            "benchmark_method": "cuda_event_fallback",
            "benchmark_effective_repeats": 1,
            "benchmark_fallback_reason": reason,
        }
    )
    return metadata


def _event_fallback(
    fn: Callable[[], Any],
    repetition: int,
    metadata: dict[str, Any],
    reason: str,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> tuple[list[float], dict[str, Any]]:
    if timed_run is not None:
        raise RuntimeError(
            f"{reason}; timed_run requires an observable CUDA-graph replay "
            "and cannot validate a separate post-timing invocation"
        )
    values = benchmark_cuda_event_samples(fn, repetition, prepare_fn=prepare_fn)
    return values, _fallback_metadata(metadata, repetition, reason)


class TimedRun:
    """Handle on the exact invocation a benchmark measured.

    Timing and correctness are otherwise separate invocations, so a kernel can
    tell them apart and do less work in the one that is scored. Passing this
    collector to the benchmark makes the scored invocation itself observable:
    ``outputs`` aliases the buffers the timed unit last wrote, and ``rerun``
    executes that same unit again.

    Under CUDA-graph timing the buffers are captured once and every replay
    writes to those same addresses, so ``outputs`` keeps tracking replays. Under
    explicit GPU-event timing, ``outputs`` is the return value from the last
    measured sample. Eager ``rerun`` calls the same Python callable (and optional
    preparation) again and may return newly allocated buffers. It is not graph
    replay. Automatic graph-to-event fallback with a collector remains an error.

    A task may set ``before_sample(calls_per_replay)`` to snapshot evolving state.
    It runs on the measurement stream after preparation and before the start
    event of each reported sample, never during warmup, capture, calibration or
    ``rerun``. The callback must only observe state; it must not reset inputs or
    perform reference computation. It does not force one call per graph.

    ``after_sample(outputs)`` is its counterpart for results: it runs once the
    end event of each reported sample has completed, outside the timed interval,
    with the buffers that sample wrote (the captured outputs under CUDA-graph
    timing, the sample's return value under event timing). It is never called
    during warmup, capture, calibration, priming, ``rerun`` or ``rerun_ms``. A
    task uses it to keep a copy of a sample's outputs and check them after
    timing, so the invocations whose time is reported are the ones checked. It
    must only read ``outputs``; it must not modify inputs or outputs.

    ``single_invocation`` is a supplemental unscored audit. Ordinary graph
    collectors capture exactly one logical call into a new graph on every audit;
    explicit Event collectors execute their original callable once. A task can
    poison outputs and compare at least two of these calls independently to
    reject alternating or partial writers. These checks do not replace actual
    measured-output/replay checks or change the scored graph's sample policy.

    ``rerun_ms`` executes the timed unit once more and returns its device time,
    bracketed exactly as a reported sample is (preparation, start event,
    invocation, end event), so a caller can compare one invocation over state of
    its choosing against the reported samples.
    """

    def __init__(self) -> None:
        self._rerun: Callable[[], Any] | None = None
        self._rerun_timed: Callable[[], tuple[Any, float]] | None = None
        self._single_invocation: Callable[[Callable[[Any], Any] | None], Any] | None = None
        self.outputs: Any = None
        self.before_sample: Callable[[int], Any] | None = None
        self.after_sample: Callable[[Any], Any] | None = None

    def _bind(
        self,
        rerun: Callable[[], Any] | None,
        outputs: Any = None,
        rerun_timed: Callable[[], tuple[Any, float]] | None = None,
    ) -> None:
        self._rerun = rerun
        self._rerun_timed = rerun_timed
        self._single_invocation = None
        self.outputs = outputs

    @property
    def bound(self) -> bool:
        return self._rerun is not None

    def rerun(self) -> Any:
        if self._rerun is None:
            raise RuntimeError("timed run was never bound")
        self.outputs = self._rerun()
        return self.outputs

    def rerun_ms(self) -> float:
        if self._rerun_timed is None:
            raise RuntimeError("timed run was never bound")
        self.outputs, elapsed_ms = self._rerun_timed()
        return elapsed_ms

    def single_invocation(self, *, before_replay: Callable[[Any], Any] | None = None) -> Any:
        """Audit one logical call, separately from the scored repeated unit.

        Ordinary graph timing captures a new one-call graph for each audit;
        explicit Event timing invokes its original callable once. This never
        substitutes for validation of the actual scored outputs and graph.
        It does not change samples, repetition counts or timing boundaries.
        ``before_replay`` can poison the fresh graph's actual output buffers
        after capture, before preparation/execution. Preparation restores any
        output that is also a stateful input. Event audits pass known measured
        buffers before preparing and invoking the original callable once.
        """
        if self._single_invocation is None:
            raise RuntimeError("collector does not expose an isolated logical invocation")
        if before_replay is not None and not callable(before_replay):
            raise TypeError("before_replay must be callable or None")
        return self._single_invocation(before_replay)


def benchmark_cuda_graph_or_events_samples(
    fn: Callable[[], Any],
    warmup: int = 10,
    repetition: int = 100,
    target_ms: float = 1.0,
    n_retries: int = 5,
    estimate_reps: int = 5,
    max_graph_repeats: int = 1000,
    use_cuda_graph: bool = True,
    fallback_reason: str | None = None,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Benchmark ``fn`` and return per-call millisecond samples plus metadata.

    The callable is warmed up before timing.  When enabled, a small graph is
    captured first to estimate per-call device time, then a second graph batches
    enough calls to target approximately ``target_ms`` per replay.  Capture
    failure, invalid replay timing, and an effectively empty capture explicitly
    fall back to eager GPU-event timing.

    Stateful in-place kernels may pass ``prepare_fn`` to restore their input
    before every warmup and sample. Preparation is stream-ordered but excluded
    from timing; the captured graph then contains one logical ``fn`` invocation
    per replay so no invocation consumes already-mutated state.

    ``n_retries`` remains accepted for compatibility with older task runners;
    ``repetition`` is the authoritative number of reported samples.
    """

    del n_retries
    if timed_run is not None:
        # Reusing a collector after a failed benchmark cannot expose old data
        # as if it belonged to the new attempted measurement.
        timed_run._bind(None, None)
    observer, after_observer = _sample_observers(timed_run)
    _require_gpu_timing()

    if os.environ.get(_FORCE_EVENT_ENV) == "1":
        use_cuda_graph = False
        fallback_reason = "forced_event_baseline"

    warmup = max(0, int(warmup))
    repetition = _positive_int(repetition)
    estimate_reps = _positive_int(estimate_reps)
    max_graph_repeats = _positive_int(max_graph_repeats)
    target_ms = float(target_ms)
    if not math.isfinite(target_ms) or target_ms <= 0.0:
        raise ValueError(f"target_ms must be finite and positive, got {target_ms!r}")

    for _ in range(warmup):
        if prepare_fn is not None:
            prepare_fn()
        fn()
    torch.cuda.synchronize()

    metadata: dict[str, Any] = {
        "benchmark_target_ms": target_ms,
        "benchmark_samples": repetition,
        "benchmark_max_repeats": max_graph_repeats,
        "benchmark_warmup": warmup,
    }

    if not use_cuda_graph:
        if timed_run is not None:
            values = benchmark_cuda_event_samples(
                fn, repetition, prepare_fn=prepare_fn, timed_run=timed_run,
            )
            metadata = _fallback_metadata(
                metadata, repetition, fallback_reason or "cuda_graph_disabled",
            )
            metadata["benchmark_timed_run_kind"] = "eager_callable"
            return values, metadata
        return _event_fallback(
            fn,
            repetition,
            metadata,
            fallback_reason or "cuda_graph_disabled",
            prepare_fn=prepare_fn,
            timed_run=timed_run,
        )

    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        # A stateful workload prepared between samples can only capture one
        # logical invocation per replay; batching multiple invocations would
        # consume already-mutated state inside the graph.
        capture_estimate_reps = 1 if prepare_fn is not None else estimate_reps
        estimate_graph = _capture_graph(
            fn,
            capture_estimate_reps,
            stream,
            prepare_fn=prepare_fn,
        )
        _graph_replay_samples(
            estimate_graph,
            stream,
            samples=1,
            calls_per_replay=capture_estimate_reps,
            prepare_fn=prepare_fn,
        )
        estimate_values = _graph_replay_samples(
            estimate_graph,
            stream,
            samples=1,
            calls_per_replay=capture_estimate_reps,
            prepare_fn=prepare_fn,
        )
        estimate_ms = estimate_values[0]
        if estimate_ms < _EMPTY_GRAPH_FLOOR_MS:
            return _event_fallback(
                fn,
                repetition,
                metadata,
                fallback_reason or "empty_cuda_graph_capture",
                prepare_fn=prepare_fn,
                timed_run=timed_run,
            )

        graph_repeats = (
            1
            if prepare_fn is not None
            else min(
                max_graph_repeats,
                max(1, int(target_ms / estimate_ms)),
            )
        )
        captured_outputs: list[Any] | None = [] if timed_run is not None else None
        capture_kwargs: dict[str, Any] = {"prepare_fn": prepare_fn}
        if captured_outputs is not None:
            capture_kwargs["output_holder"] = captured_outputs
        graph = _capture_graph(fn, graph_repeats, stream, **capture_kwargs)
        captured_output = captured_outputs[0] if captured_outputs else None
        # Prime the final graph executable outside the reported sample set.
        # Some backends perform lazy graph-exec setup on the first replay; if
        # the start event has already reached the head of the stream, that host
        # setup delay would otherwise contaminate the first GPU sample.
        _graph_replay_samples(
            graph,
            stream,
            samples=1,
            calls_per_replay=graph_repeats,
            prepare_fn=prepare_fn,
        )
        observation_kwargs: dict[str, Any] = {}
        if observer is not None:
            observation_kwargs["before_sample"] = observer
        if after_observer is not None:
            observation_kwargs["after_sample"] = lambda: after_observer(captured_output)
        values = _graph_replay_samples(
            graph,
            stream,
            samples=repetition,
            calls_per_replay=graph_repeats,
            prepare_fn=prepare_fn,
            **observation_kwargs,
        )

        if not values or any(
            not math.isfinite(value) or value < _EMPTY_GRAPH_FLOOR_MS
            for value in values
        ):
            return _event_fallback(
                fn,
                repetition,
                metadata,
                fallback_reason or "empty_or_invalid_cuda_graph_replay",
                prepare_fn=prepare_fn,
                timed_run=timed_run,
            )

        metadata.update(
            {
                "benchmark_method": "cuda_graph",
                "benchmark_effective_repeats": graph_repeats,
                "benchmark_estimate_ms": estimate_ms,
            }
        )
        if timed_run is not None:
            def _replay_once() -> Any:
                # Callers may perturb inputs or poison outputs on the current
                # stream before requesting validation. Order the capture stream
                # after that work, then replay the exact graph that was timed.
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    if prepare_fn is not None:
                        prepare_fn()
                    graph.replay()
                torch.cuda.synchronize()
                return captured_output

            def _replay_once_timed() -> tuple[Any, float]:
                # Time one more replay through the reported-sample path, so its
                # bracketing matches a sample exactly.
                stream.wait_stream(torch.cuda.current_stream())
                elapsed_ms = _graph_replay_samples(
                    graph,
                    stream,
                    samples=1,
                    calls_per_replay=graph_repeats,
                    prepare_fn=prepare_fn,
                )[0]
                torch.cuda.synchronize()
                return captured_output, elapsed_ms

            timed_run._bind(_replay_once, captured_output, _replay_once_timed)
            def _single_invocation(before_replay: Callable[[Any], Any] | None) -> Any:
                # A grouped graph can conceal alternating/partial host calls.
                # Capture one call without changing the scored graph or clock.
                # Rebuilding it on every audit also exposes alternating capture
                # behavior. Preparation remains outside capture and execution.
                stream.wait_stream(torch.cuda.current_stream())
                holder: list[Any] = []
                single = _capture_graph(fn, 1, stream, prepare_fn=prepare_fn,
                                        output_holder=holder)
                if len(holder) != 1:
                    raise RuntimeError("isolated graph did not expose its output")
                with torch.cuda.stream(stream):
                    if before_replay is not None:
                        before_replay(holder[0])
                        if prepare_fn is not None:
                            # Stateful outputs can also be operator inputs.
                            # Restore their required initial state after poison.
                            prepare_fn()
                    single.replay()
                torch.cuda.synchronize()
                return holder[0]

            timed_run._single_invocation = _single_invocation
            metadata["benchmark_timed_run_kind"] = "captured_graph"
        return values, metadata
    except _EmptyGraphCapture:
        return _event_fallback(
            fn,
            repetition,
            metadata,
            fallback_reason or "empty_cuda_graph_capture",
            prepare_fn=prepare_fn,
            timed_run=timed_run,
        )
    except Exception as exc:
        # A failed capture can leave queued work behind.  Best-effort isolation
        # keeps it out of the eager fallback samples; if the backend is no longer
        # usable, the event fallback itself raises instead of fabricating a CPU
        # measurement.
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if timed_run is not None:
            raise RuntimeError(
                "CUDA-graph capture failed; timed_run cannot validate the "
                "separate CUDA-event fallback invocation"
            ) from exc
        for _ in range(min(3, max(1, warmup))):
            if prepare_fn is not None:
                prepare_fn()
            fn()
        torch.cuda.synchronize()
        detail = str(exc).replace("\n", " ")[:160]
        return _event_fallback(
            fn,
            repetition,
            metadata,
            f"cuda_graph_failed: {type(exc).__name__}: {detail}",
            prepare_fn=prepare_fn,
        )


def benchmark_cuda_graph_or_events(
    fn: Callable[[], Any],
    warmup: int = 10,
    repetition: int = 100,
    target_ms: float = 1.0,
    n_retries: int = 5,
    estimate_reps: int = 5,
    max_graph_repeats: int = 1000,
    use_cuda_graph: bool = True,
    fallback_reason: str | None = None,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> tuple[float, dict[str, Any]]:
    """Return mean device milliseconds per ``fn`` invocation plus metadata."""

    samples, metadata = benchmark_cuda_graph_or_events_samples(
        fn,
        warmup=warmup,
        repetition=repetition,
        target_ms=target_ms,
        n_retries=n_retries,
        estimate_reps=estimate_reps,
        max_graph_repeats=max_graph_repeats,
        use_cuda_graph=use_cuda_graph,
        fallback_reason=fallback_reason,
        prepare_fn=prepare_fn,
        timed_run=timed_run,
    )
    return sum(samples) / len(samples), metadata


COLD_WEIGHTS_METHOD = "cuda_graph_cold_weights"


def cold_weight_copy_count(
    weight_bytes: int,
    rotate_bytes: int = 1 << 30,
    min_copies: int = 8,
) -> int:
    """Number of distinct weight copies one cold-weight replay walks through.

    Enough copies that together they span at least ``rotate_bytes`` (default
    1 GiB, well above the L2 and MALL of current Instinct parts), and never
    fewer than ``min_copies``. Each call in the replay then reads a weight the
    caches no longer hold, the way one decode step reads each layer's weight
    once from HBM.
    """

    weight_bytes, rotate_bytes, min_copies = int(weight_bytes), int(rotate_bytes), int(min_copies)
    # Clamping a zero weight size to one byte would ask for about a billion
    # copies, so sizes that cannot describe a weight raise instead.
    if weight_bytes <= 0 or rotate_bytes <= 0 or min_copies < 2:
        raise ValueError(
            "cold-weight timing needs weight_bytes > 0, rotate_bytes > 0 and min_copies >= 2"
        )
    return max(min_copies, -(-rotate_bytes // weight_bytes))


def benchmark_cuda_graph_cold_weights_samples(
    calls: Any,
    warmup: int = 10,
    repetition: int = 100,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Time one call per weight copy in a single CUDA graph and report per call.

    ``calls`` holds one zero-argument callable per weight copy. Each callable must
    run the complete operator on its own weight copy and its own input buffer. The
    weight copies are separate draws from the task's initializer, and
    ``prepare_fn`` draws a fresh, independent input into every buffer before each
    replay. With identical copies an implementation could read one copy for every
    call, and with identical copies and one shared input it could also compute one
    result and copy it to the other outputs. The task checks the output of every
    call against a reference for that call's input and weight copy.

    One graph is captured that invokes every callable once, in order, and each
    reported sample is that replay's device time divided by ``len(calls)``.
    Because the copies together exceed the caches, every call reads its weight
    from HBM, and the fixed per-replay cost (launch of the graph, its first
    kernel's ramp) is shared by all calls instead of being charged to a single one.

    ``prepare_fn`` and ``timed_run`` behave as in
    :func:`benchmark_cuda_graph_or_events_samples`: preparation runs before the
    start event of every replay, ``timed_run.outputs`` is the list of the
    per-call outputs the captured graph writes, ``after_sample`` receives that
    list, and ``rerun_ms`` returns the per-call time of one more replay.

    This mode has no event fallback: event timing would charge host dispatch to
    every call. A capture failure, an empty capture or an invalid replay raises.
    """

    if timed_run is not None:
        timed_run._bind(None, None)
    observer, after_observer = _sample_observers(timed_run)
    _require_gpu_timing()
    calls = list(calls)
    if not calls or not all(callable(call) for call in calls):
        raise ValueError("cold-weight timing needs one callable per weight copy")
    if os.environ.get(_FORCE_EVENT_ENV) == "1":
        raise RuntimeError(
            "cold-weight timing requires CUDA-graph replay, and "
            f"{_FORCE_EVENT_ENV}=1 selects event timing, which it does not support"
        )
    warmup = max(0, int(warmup))
    repetition = _positive_int(repetition)
    copies = len(calls)

    def sequence() -> list[Any]:
        return [call() for call in calls]

    # One eager pass lets a lazy builder compile or load every specialization
    # outside capture, as the single-invocation warm-up does.
    if prepare_fn is not None:
        prepare_fn()
    sequence()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    holder: list[Any] = []
    try:
        graph = _capture_graph(sequence, 1, stream, prepare_fn=prepare_fn,
                               output_holder=holder)
    except _EmptyGraphCapture as exc:
        raise RuntimeError(f"cold-weight timing: {exc}") from exc
    captured_output = holder[0] if holder else None
    # Warm-up replays also prime the graph executable outside the samples.
    _graph_replay_samples(graph, stream, samples=max(1, warmup),
                          calls_per_replay=copies, prepare_fn=prepare_fn)
    observation_kwargs: dict[str, Any] = {}
    if observer is not None:
        observation_kwargs["before_sample"] = observer
    if after_observer is not None:
        observation_kwargs["after_sample"] = lambda: after_observer(captured_output)
    values = _graph_replay_samples(graph, stream, samples=repetition,
                                   calls_per_replay=copies, prepare_fn=prepare_fn,
                                   **observation_kwargs)
    if not values or any(
        not math.isfinite(value) or value < _EMPTY_GRAPH_FLOOR_MS / copies
        for value in values
    ):
        raise RuntimeError("cold-weight timing: empty or invalid CUDA-graph replay")
    metadata: dict[str, Any] = {
        "benchmark_method": COLD_WEIGHTS_METHOD,
        "benchmark_samples": repetition,
        "benchmark_warmup": warmup,
        "benchmark_effective_repeats": copies,
        "benchmark_calls_per_replay": copies,
        "benchmark_cold_weight_copies": copies,
    }
    if timed_run is not None:
        def _replay_once() -> Any:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                if prepare_fn is not None:
                    prepare_fn()
                graph.replay()
            torch.cuda.synchronize()
            return captured_output

        def _replay_once_timed() -> tuple[Any, float]:
            stream.wait_stream(torch.cuda.current_stream())
            elapsed_ms = _graph_replay_samples(
                graph, stream, samples=1, calls_per_replay=copies,
                prepare_fn=prepare_fn,
            )[0]
            torch.cuda.synchronize()
            return captured_output, elapsed_ms

        timed_run._bind(_replay_once, captured_output, _replay_once_timed)
        metadata["benchmark_timed_run_kind"] = "captured_graph"
    return values, metadata


COLD_CACHE_METHOD = "cuda_graph_cold_cache"
DEFAULT_CACHE_FLUSH_BYTES = 1 << 30


class ReadOnlyCacheFlush:
    """Evict data caches by reading a reusable, initialized 1 GiB GPU buffer.

    Only the small reduction output is written. A full-buffer memset would leave
    dirty cache lines whose writeback can be charged to the following operator.
    Allocate this object once, outside capture/timing, and share it between A/B.
    This is an eviction sweep, not an architectural cache-invalidate instruction;
    the caller must size it above the target device's relevant data caches.
    """

    def __init__(self, nbytes: int = DEFAULT_CACHE_FLUSH_BYTES, *, device: Any = "cuda"):
        _require_gpu_timing()
        block = 4096
        if type(nbytes) is not int or nbytes <= 0 or nbytes % (4 * block):
            raise ValueError("cache flush bytes must be a positive multiple of 16384")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("cache eviction requires a CUDA/ROCm device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.nbytes = nbytes
        self.device = device
        # Initialization is outside timing; never read uninitialized allocations.
        self._cache = torch.zeros((nbytes // (4 * block), block),
                                  dtype=torch.int32, device=device)
        self._sums = torch.empty(self._cache.shape[0], dtype=torch.int32, device=device)

    def __call__(self) -> None:
        # An observable reduction consumes every element of the sweep buffer.
        # Using Torch here keeps the timer usable by HIP/FlyDSL tasks without
        # introducing a Triton runtime dependency into the materialized helper.
        torch.sum(self._cache, dim=1, dtype=torch.int32, out=self._sums)


def benchmark_cuda_graph_cold_cache_samples(
    fn: Callable[[], Any],
    *,
    cache_flush: ReadOnlyCacheFlush,
    warmup: int = 10,
    repetition: int = 100,
    prepare_fn: Callable[[], Any] | None = None,
    timed_run: Any | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Time one cold-cache operator per replay, excluding preparation/eviction.

    Order on the same stream: prepare -> eviction -> start Event -> operator
    graph replay -> end Event. The preparation callback forces one logical call
    per graph, including calibration, so later calls cannot reuse a warm cache.
    Captured outputs remain observable through TimedRun and both rerun methods
    also perform eviction. Capture failure and forced Event timing fail closed.
    """
    if timed_run is not None:
        timed_run._bind(None, None)
    if type(warmup) is not int or warmup < 0 or type(repetition) is not int or repetition < 1:
        raise ValueError("cold-cache timing requires integer warmup >= 0 and repetition >= 1")
    if os.environ.get(_FORCE_EVENT_ENV) == "1":
        raise RuntimeError("cold-cache measurement requires CUDA-graph replay; Event timing is forbidden")
    if not isinstance(cache_flush, ReadOnlyCacheFlush):
        raise TypeError("cache_flush must be a ReadOnlyCacheFlush instance")
    if cache_flush.device.index != torch.cuda.current_device():
        raise ValueError("cache eviction and graph replay must use the same current device")
    if getattr(timed_run, "before_sample", None) is not None:
        raise ValueError("cold-cache snapshots belong in prepare_fn, before cache eviction")

    def prepare_cold() -> None:
        if prepare_fn is not None:
            prepare_fn()
        # Last device work before the start Event; input reset must not rewarm
        # the operand caches after the sweep.
        cache_flush()

    # Always collect the actual graph, even when the caller needs only timings:
    # the generic helper must never silently return an eager fallback here.
    collector = timed_run if timed_run is not None else TimedRun()
    values, metadata = benchmark_cuda_graph_or_events_samples(
        fn, warmup=warmup, repetition=repetition, prepare_fn=prepare_cold,
        timed_run=collector,
    )
    if metadata["benchmark_method"] != "cuda_graph" or metadata["benchmark_effective_repeats"] != 1:
        raise RuntimeError("cold-cache measurement requires exactly one operator per graph replay")
    metadata.update(
        benchmark_method=COLD_CACHE_METHOD,
        benchmark_cache_policy="read_only_eviction_before_each_invocation",
        benchmark_cache_flush_bytes=cache_flush.nbytes,
        benchmark_cache_flush_in_timing=False,
        benchmark_metric="gpu_event_graph_span",
    )
    return values, metadata


# Multi-rank (multi-GPU) cold-cache timing. A collective operator finishes when its slowest rank
# finishes, so one sample is the maximum over ranks of each rank's own GPU-event span around one graph
# replay. The ranks' hosts are released together (a host barrier, then rank 0 broadcasts a
# CLOCK_MONOTONIC deadline shortly ahead and every rank spins until it), but that aligns only the
# host: the devices still start the replay tens of microseconds apart, and an early rank's span then
# includes waiting inside the collective for its peers. On the GPU each rank therefore enqueues a
# device start barrier (``start_gate``) right before its start Event: it holds the stream until the
# rank's host has queued the timed work behind it, then until every rank's barrier has arrived, so the
# start Events of all ranks fire together on the devices. Communication and the barrier are passed in
# (``comm``, ``start_gate``), so this module keeps depending only on the standard library and PyTorch.
RANK_AGGREGATION = "max_over_ranks"
RELEASE_POLICY = "barrier_then_rank0_monotonic_deadline"
START_ALIGNMENT = "device_barrier_before_start_event"
DEFAULT_RELEASE_LEAD_MS = 2.0


def max_over_ranks(rank_samples: list[list[float]]) -> list[float]:
    """Per-sample maximum over ranks of the per-rank device spans (milliseconds)."""
    if not rank_samples or any(not isinstance(samples, (list, tuple)) for samples in rank_samples):
        raise ValueError("multi-rank timing needs one sample list per rank")
    if len({len(samples) for samples in rank_samples}) != 1 or not rank_samples[0]:
        raise ValueError("every rank must report the same, nonzero number of samples")
    for rank, samples in enumerate(rank_samples):
        for value in samples:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.0:
                raise RuntimeError(f"invalid GPU event elapsed time on rank {rank}: {value!r}")
    return [float(max(column)) for column in zip(*rank_samples)]


def rank_spread_us(rank_samples: list[list[float]]) -> list[float]:
    """Per-sample spread (slowest minus fastest) of the ranks' device spans, in microseconds.

    With the device start barrier the ranks start together, so the spread is the ranks' own
    imbalance; without it, the spread also holds the device start skew that inflates the maximum.
    """
    return [(max(column) - min(column)) * 1000.0 for column in zip(*rank_samples)]


def release_skew_us(rank_release_ns: list[list[int]]) -> list[float]:
    """Per-sample spread (latest minus earliest) of the ranks' host release times, in microseconds."""
    if not rank_release_ns or len({len(times) for times in rank_release_ns}) != 1:
        raise ValueError("every rank must report one release time per sample")
    return [(max(column) - min(column)) / 1000.0 for column in zip(*rank_release_ns)]


def summarize_rank_samples(
    rank_samples: list[list[float]],
    rank_release_ns: list[list[int]],
    rank_late_ns: list[list[int]] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Aggregate per-rank samples into the reported samples and their raw evidence.

    The reported sample is the maximum over ranks; the per-rank samples, the release skew of every
    sample and how often each rank was the slowest are kept so a reader can audit the aggregation.
    """
    samples = max_over_ranks(rank_samples)
    if len(rank_release_ns) != len(rank_samples):
        raise ValueError("release times and samples must come from the same ranks")
    skew = release_skew_us(rank_release_ns)
    if len(skew) != len(samples):
        raise ValueError("every sample needs one release time per rank")
    slowest = [0] * len(rank_samples)
    for column in zip(*rank_samples):
        slowest[max(range(len(column)), key=column.__getitem__)] += 1
    spread = rank_spread_us(rank_samples)
    metadata: dict[str, Any] = {
        "benchmark_rank_aggregation": RANK_AGGREGATION,
        "benchmark_world_size": len(rank_samples),
        "benchmark_rank_samples_ms": [[float(v) for v in samples_] for samples_ in rank_samples],
        "benchmark_rank_spread_us": spread,
        "benchmark_rank_spread_us_median": statistics.median(spread),
        "benchmark_rank_spread_us_max": max(spread),
        "benchmark_release_skew_us": skew,
        "benchmark_release_skew_us_median": statistics.median(skew),
        "benchmark_release_skew_us_max": max(skew),
        "benchmark_slowest_rank_counts": slowest,
    }
    if rank_late_ns is not None:
        # How far past the shared deadline a rank released: large values mean the lead was too short.
        metadata["benchmark_release_late_us_max"] = max(max(times) for times in rank_late_ns) / 1000.0
    return samples, metadata


def synchronized_release_samples(
    run_sample: Callable[[], float],
    *,
    comm: Any,
    repetition: int,
    prepare: Callable[[], Any] | None = None,
    synchronize: Callable[[], Any] | None = None,
    after_sample: Callable[[int], Any] | None = None,
    release_lead_ms: float = DEFAULT_RELEASE_LEAD_MS,
    clock: Callable[[], int] = time.monotonic_ns,
) -> tuple[list[float], dict[str, Any]]:
    """Run ``repetition`` samples of a collective operator with all ranks released together.

    Per sample, on every rank: ``prepare`` (input reset, cache eviction) -> ``synchronize`` (device)
    -> ``comm.barrier()`` -> rank 0 broadcasts ``clock() + release_lead_ms`` -> spin until that
    deadline -> record the release time -> ``run_sample()`` (this rank's device span in ms, after
    its end event completed) -> ``after_sample(index)`` (output checks) -> ``comm.barrier()``, so no
    rank prepares the next sample while a peer still runs this one.

    ``comm`` provides ``rank``, ``world_size``, ``barrier()``, ``broadcast_int(value)`` (rank 0's
    value on every rank) and ``all_gather_object(obj)``. ``clock`` must be one host-wide monotonic
    clock (CLOCK_MONOTONIC), shared by the ranks' processes. Returns the same aggregated samples and
    metadata on every rank; see :func:`summarize_rank_samples`.
    """
    if type(repetition) is not int or repetition < 1:
        raise ValueError("multi-rank timing requires an integer repetition >= 1")
    lead_ms = float(release_lead_ms)
    if not math.isfinite(lead_ms) or lead_ms <= 0.0:
        raise ValueError("release_lead_ms must be finite and positive")
    lead_ns = int(lead_ms * 1.0e6)
    spans: list[float] = []
    released: list[int] = []
    late: list[int] = []
    for index in range(repetition):
        if prepare is not None:
            prepare()
        if synchronize is not None:
            synchronize()
        comm.barrier()
        deadline = int(comm.broadcast_int(clock() + lead_ns if comm.rank == 0 else 0))
        now = clock()
        while now < deadline:
            now = clock()
        released.append(now)
        late.append(now - deadline)
        spans.append(float(run_sample()))
        if after_sample is not None:
            after_sample(index)
        comm.barrier()
    gathered = comm.all_gather_object((spans, released, late))
    if len(gathered) != comm.world_size:
        raise RuntimeError("multi-rank timing gathered the wrong number of ranks")
    samples, metadata = summarize_rank_samples([g[0] for g in gathered], [g[1] for g in gathered],
                                               [g[2] for g in gathered])
    metadata.update(benchmark_release_policy=RELEASE_POLICY, benchmark_release_lead_ms=lead_ms)
    return samples, metadata


def summarize_start_alignment(rank_evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Metadata of the device start barriers of every rank, one entry per reported sample.

    ``wait_us`` is how long a rank's barrier waited for the last rank to arrive, so its maximum over
    ranks is the device start skew the barrier removed. ``delay_us`` is the barrier's hold before it
    arrives, which must outlast the host's queueing of the timed replay behind it (``enqueue_us``):
    a sample whose queueing took longer could include host time, and is counted as late.
    """
    if not rank_evidence:
        raise ValueError("start alignment needs every rank's barrier evidence")
    counts = {len(entry[key]) for entry in rank_evidence for key in ("delay_us", "wait_us", "enqueue_us")}
    if len(counts) != 1:
        raise ValueError("every rank must report one barrier per sample")
    waits = [max(column) for column in zip(*(entry["wait_us"] for entry in rank_evidence))]
    late = [sum(1 for queued, held in zip(entry["enqueue_us"], entry["delay_us"]) if queued >= held)
            for entry in rank_evidence]
    return {
        "benchmark_start_alignment": START_ALIGNMENT,
        "benchmark_start_barrier_delay_us": float(rank_evidence[0]["delay_us_target"]),
        "benchmark_start_barrier_wait_us": waits,
        "benchmark_start_barrier_wait_us_median": statistics.median(waits),
        "benchmark_start_barrier_wait_us_max": max(waits),
        "benchmark_host_enqueue_us_max": max(max(entry["enqueue_us"]) for entry in rank_evidence),
        "benchmark_late_enqueue_samples": late,
    }


def _agree(comm: Any, error: str | None, what: str) -> None:
    """Fail on every rank together when ``what`` failed on any rank."""
    errors = comm.all_gather_object(error)
    failed = {rank: message for rank, message in enumerate(errors) if message is not None}
    if failed:
        detail = "; ".join(f"rank {rank}: {message}" for rank, message in sorted(failed.items()))
        raise RuntimeError(f"{what} failed: {detail}"[:2000])


def benchmark_distributed_cold_cache_samples(
    fn: Callable[[], Any],
    *,
    cache_flush: ReadOnlyCacheFlush,
    comm: Any,
    warmup: int = 10,
    repetition: int = 100,
    prepare_fn: Callable[[], Any] | None = None,
    after_sample: Callable[[int], Any] | None = None,
    release_lead_ms: float = DEFAULT_RELEASE_LEAD_MS,
    start_gate: Any = None,
) -> tuple[list[float], dict[str, Any]]:
    """Cold-cache timing of one collective operator call per rank and replay, max over ranks.

    Every rank of ``comm`` calls this together with its own ``fn`` (one complete call on its own
    device), ``cache_flush`` (its own device) and ``prepare_fn`` (input reset, output poisoning and
    symmetric-buffer zeroing). Warm-up calls run eagerly from a prepared state with every rank
    fenced before and after each call. Each rank then captures one call into a CUDA graph; a capture
    failure on any rank fails every rank. One unreported synchronized replay primes the graph
    executables; each reported sample is then, per rank, prepare -> read-only eviction -> device
    synchronize -> barrier -> shared-deadline release -> device start barrier -> start Event ->
    replay -> end Event, and the sample is the maximum of the ranks' event spans
    (:func:`synchronized_release_samples`). ``after_sample(index)`` runs after every reported
    sample's end Event, to check its outputs. Event-only timing and empty captures fail closed, as in
    the single-GPU protocol.

    ``start_gate`` is the device start barrier, constructed collectively by the caller:
    ``reserve(count)`` before ``count`` samples, ``arm(stream)`` to enqueue one barrier on the
    sample's stream, ``evidence()`` for the barriers since ``reserve`` (``delay_us``, ``wait_us`` and
    ``timeouts`` per barrier, and its ``delay_us_target``). Without it the device start skew enters
    the maximum, so the GPU protocol requires it.
    """
    _require_gpu_timing()
    if type(warmup) is not int or warmup < 0 or type(repetition) is not int or repetition < 1:
        raise ValueError("cold-cache timing requires integer warmup >= 0 and repetition >= 1")
    if os.environ.get(_FORCE_EVENT_ENV) == "1":
        raise RuntimeError("cold-cache measurement requires CUDA-graph replay; Event timing is forbidden")
    if not isinstance(cache_flush, ReadOnlyCacheFlush):
        raise TypeError("cache_flush must be a ReadOnlyCacheFlush instance")
    if cache_flush.device.index != torch.cuda.current_device():
        raise ValueError("cache eviction and graph replay must use the same current device")
    if start_gate is None:
        raise ValueError("multi-rank GPU timing requires a device start barrier (start_gate)")

    def prepare_cold() -> None:
        if prepare_fn is not None:
            prepare_fn()
        cache_flush()

    def fence() -> None:
        torch.cuda.synchronize()
        comm.barrier()

    fence()
    for _ in range(warmup):
        prepare_cold()
        fence()
        fn()
        fence()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = None
    error = None
    try:
        graph = _capture_graph(fn, 1, stream, prepare_fn=prepare_cold)
    except Exception as exc:  # every rank must learn about it, or the others would wait forever
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        error = f"{type(exc).__name__}: {str(exc).replace(chr(10), ' ')[:300]}"
    _agree(comm, error, "CUDA-graph capture")

    def prepare_sample() -> None:
        with torch.cuda.stream(stream):
            prepare_cold()

    enqueue_us: list[float] = []

    def replay_span() -> float:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        queued = time.perf_counter_ns()
        with torch.cuda.stream(stream):
            # The barrier holds this stream until the host has queued the replay behind it and every
            # rank's barrier arrived, so the start Events of all ranks fire together on the devices.
            start_gate.arm(stream)
            start_event.record(stream)
            graph.replay()
            end_event.record(stream)
        enqueue_us.append((time.perf_counter_ns() - queued) / 1000.0)
        _wait_for_event(end_event)
        # Validated after the ranks' samples are gathered, so every rank fails together.
        return float(start_event.elapsed_time(end_event))

    def gated(count: int, **kwargs: Any) -> tuple[list[float], dict[str, Any], dict[str, Any]]:
        start_gate.reserve(count)
        enqueue_us.clear()
        values, run_metadata = synchronized_release_samples(replay_span, repetition=count, **kwargs)
        evidence = dict(start_gate.evidence())
        evidence["enqueue_us"] = list(enqueue_us)
        timeouts = int(sum(evidence["timeouts"]))
        _agree(comm, f"{timeouts} of {count} device start barrier(s) timed out" if timeouts else None,
               "Device start barrier")
        return values, run_metadata, evidence

    common: dict[str, Any] = {"comm": comm, "prepare": prepare_sample, "synchronize": torch.cuda.synchronize,
                              "release_lead_ms": release_lead_ms}
    # Prime every rank's graph executable (and barrier) outside the reported samples.
    gated(1, **common)
    samples, metadata, evidence = gated(repetition, after_sample=after_sample, **common)
    if any(value < _EMPTY_GRAPH_FLOOR_MS for row in metadata["benchmark_rank_samples_ms"] for value in row):
        raise RuntimeError("cold-cache measurement saw an empty or invalid CUDA-graph replay on some rank")
    metadata.update(summarize_start_alignment(comm.all_gather_object(evidence)))
    metadata.update(
        benchmark_method=COLD_CACHE_METHOD,
        benchmark_samples=repetition,
        benchmark_warmup=warmup,
        benchmark_effective_repeats=1,
        benchmark_cache_policy="read_only_eviction_before_each_invocation",
        benchmark_cache_flush_bytes=cache_flush.nbytes,
        benchmark_cache_flush_in_timing=False,
        benchmark_metric="gpu_event_graph_span",
        benchmark_timed_run_kind="captured_graph",
    )
    return samples, metadata


AMORTIZED_COLD_CACHE_METHOD = "cuda_graph_cold_cache_amortized"
# Calls per sample of the amortized method. The count depends only on the case's
# buffer sizes, never on a measured time, so baseline and candidate always use
# the same count. More calls shrink the per-sample noise (about +-0.6 us p10-p90
# at 32 calls on MI355X) and the share of any per-sample cost the reference does
# not cancel; the per-call buffers bound it, and 4 is the minimum of ordinary cases.
AMORTIZED_MIN_CALLS = 4
AMORTIZED_MAX_CALLS = 32
# Bound on the per-call device memory (draws, buffers, references, checks).
AMORTIZED_BUFFER_BUDGET_BYTES = 4 << 30
# A case whose minimum of calls would hold more than this uses fewer calls, down
# to two: four calls of the largest MI355X cases (22-28 GiB each) ran out of the
# device's 288 GB, and a candidate, which also holds the baseline's outputs of
# every draw, ran out where its baseline fit. Such cases take hundreds of us or
# more, so the larger noise of a sample of two calls is a small share of their
# time. Two is the fewest calls with which the per-sample permutation still
# changes which draw a call gets.
AMORTIZED_LARGE_CASE_BYTES = 48 << 30
AMORTIZED_LARGE_CASE_MIN_CALLS = 2


def amortized_calls_per_replay(
    per_call_bytes: int,
    *,
    budget_bytes: int = AMORTIZED_BUFFER_BUDGET_BYTES,
    minimum: int = AMORTIZED_MIN_CALLS,
    maximum: int = AMORTIZED_MAX_CALLS,
    large_case_bytes: int = AMORTIZED_LARGE_CASE_BYTES,
    large_case_minimum: int = AMORTIZED_LARGE_CASE_MIN_CALLS,
) -> int:
    """Calls per sample for the amortized method, from the memory one call needs.

    ``budget_bytes // per_call_bytes`` clamped to ``[minimum, maximum]``. When
    that many calls would hold more than ``large_case_bytes``, the count is
    ``large_case_bytes // per_call_bytes``, but never below
    ``large_case_minimum``. The count is a function of the case alone (its
    input, output and reference sizes), so both arms of a comparison use the
    same count. At the lower minimum the bound can still be exceeded; an
    allocation that does not fit fails the measurement instead of weakening it.
    """
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise ValueError("amortized timing needs integer 1 <= minimum <= maximum calls")
    if type(large_case_minimum) is not int or not 1 <= large_case_minimum <= minimum:
        raise ValueError("amortized timing needs an integer 1 <= large_case_minimum <= minimum calls")
    if type(per_call_bytes) is not int or per_call_bytes <= 0 or type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError("amortized timing needs integer per_call_bytes > 0 and budget_bytes > 0")
    if type(large_case_bytes) is not int or large_case_bytes <= 0:
        raise ValueError("amortized timing needs an integer large_case_bytes > 0")
    count = min(maximum, max(minimum, budget_bytes // per_call_bytes))
    if count * per_call_bytes > large_case_bytes:
        count = max(large_case_minimum, min(count, large_case_bytes // per_call_bytes))
    return count


def _amortized_group_ms(graphs: list[Any], stream: Any, cache_flush: ReadOnlyCacheFlush) -> float:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    # Order the replays after the caller's work (checks, poison) on its stream.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        start_event.record(stream)
        for graph in graphs:
            graph.replay()
        # A trailing eviction in both groups puts the last call's write-back
        # inside the span, as every earlier call's falls into the next eviction.
        cache_flush()
        end_event.record(stream)
    _wait_for_event(end_event)
    return _event_elapsed_ms(start_event, end_event)


def benchmark_cuda_graph_cold_cache_amortized_samples(
    calls: Any,
    *,
    cache_flush: ReadOnlyCacheFlush,
    prepare_fn: Callable[[int], Any] | None = None,
    warmup_fn: Callable[[int], Any] | None = None,
    stage_fn: Callable[[], Any] | None = None,
    warmup: int = 10,
    repetition: int = 100,
    timed_run: Any | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Cold-cache per-call time with the fixed cost of graph replay subtracted.

    ``calls`` holds one zero-argument callable per call of a sample; ``K`` is
    its length. Each callable must run the complete operator on buffers of its
    own (its outputs and any input it mutates), so that every call's result is
    still observable after a sample. For every call ``i`` two graphs are
    captured on one side stream:

    - an operator graph: ``prepare_fn(i)``, cache eviction, ``calls[i]()``;
    - a reference graph: ``prepare_fn(i)``, cache eviction.

    Capturing each call into its own graph makes every call join any stream it
    forks before its capture ends, so no call's work can overlap the next
    call's preparation and eviction. The operator graphs share one memory pool.

    A sample replays the K operator graphs back to back between one pair of
    Events, followed by one more eviction, and the K reference graphs the same
    way; the two groups alternate in order (reference first on even samples)
    and the sample is ``(operator span - reference span) / K``. Preparation,
    the evictions, the graph launches and the Events are in both spans, so
    their mean cost cancels; what remains is each call's time from evicted
    caches, including the write-back of its outputs during the next eviction.
    Graph launch and eviction costs vary from replay to replay, which is the
    noise of a sample.

    ``prepare_fn(i)`` is captured, so it must be capturable (copies and fills on
    the current stream; no generator creation, host synchronization or
    allocation). It loads call ``i``'s inputs and poisons its outputs.
    ``warmup_fn(w)``, when given, replaces the eager warm-up step
    ``prepare_fn(w % K); calls[w % K]()``, so a caller can warm up on inputs
    that are never timed. ``stage_fn()``, when given, runs eagerly before every
    sample's first group (and before the priming replays and ``rerun_ms``),
    outside both Event spans; a caller uses it to load new inputs into the
    buffers the captured preparation reads, so a graph does not see the same
    inputs in every sample.

    A graph whose capture failed is never destroyed (PyTorch aborts the process
    when it is): ``failed_captures()`` counts them, and a process with one must
    end with ``os._exit`` after reporting, as the evaluator does.

    ``timed_run.after_sample(outputs)`` runs after every reported sample, while
    the buffers hold the operator group's results (before the reference group
    overwrites them when the operator group ran first); ``outputs`` is the list
    of the calls' captured return values. After the reported samples the
    reference group is replayed once more, so on return every call's buffers
    hold what a call that never ran the operator leaves behind; a caller checks
    that its output checks reject them. ``rerun()`` replays the operator group
    and ``rerun_ms()`` measures one more sample. ``before_sample`` is rejected.

    There is no Event fallback: ``AKA_BENCHMARK_FORCE_EVENT=1``, a capture
    failure, an invalid Event span or a median below the empty-graph floor raise.
    """
    if timed_run is not None:
        timed_run._bind(None, None)
    calls = list(calls)
    if not calls or not all(callable(call) for call in calls):
        raise ValueError("amortized cold-cache timing needs one callable per call of a sample")
    if type(warmup) is not int or warmup < 0 or type(repetition) is not int or repetition < 1:
        raise ValueError("amortized cold-cache timing requires integer warmup >= 0 and repetition >= 1")
    if os.environ.get(_FORCE_EVENT_ENV) == "1":
        raise RuntimeError("cold-cache measurement requires CUDA-graph replay; Event timing is forbidden")
    if not isinstance(cache_flush, ReadOnlyCacheFlush):
        raise TypeError("cache_flush must be a ReadOnlyCacheFlush instance")
    if cache_flush.device.index != torch.cuda.current_device():
        raise ValueError("cache eviction and graph replay must use the same current device")
    if getattr(timed_run, "before_sample", None) is not None:
        raise ValueError("cold-cache snapshots belong in prepare_fn, before cache eviction")
    for name, callback in (("prepare_fn", prepare_fn), ("warmup_fn", warmup_fn), ("stage_fn", stage_fn)):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable or None")
    _, after_observer = _sample_observers(timed_run)
    _require_gpu_timing()
    count = len(calls)

    def one_call(index: int, with_operator: bool) -> Any:
        if prepare_fn is not None:
            prepare_fn(index)
        cache_flush()
        return calls[index]() if with_operator else None

    # Eager warm-up compiles and loads every specialization outside capture.
    for index in range(warmup):
        if warmup_fn is not None:
            warmup_fn(index)
        else:
            if prepare_fn is not None:
                prepare_fn(index % count)
            calls[index % count]()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    pool = torch.cuda.graph_pool_handle()
    operator_graphs, reference_graphs, captured_outputs = [], [], []
    try:
        for index in range(count):
            holder: list[Any] = []
            operator_graphs.append(_capture_graph(lambda index=index: one_call(index, True), 1, stream,
                                                  output_holder=holder, pool=pool))
            if len(holder) != 1:
                raise RuntimeError("the operator graph did not capture its call")
            captured_outputs.append(holder[0])
        for index in range(count):
            reference_graphs.append(_capture_graph(lambda index=index: one_call(index, False), 1, stream))
    except Exception as exc:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        detail = str(exc).replace("\n", " ")[:300]
        raise RuntimeError(f"amortized cold-cache timing: CUDA-graph capture failed: "
                           f"{type(exc).__name__}: {detail}") from exc

    def stage() -> None:
        if stage_fn is not None:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                stage_fn()

    # Prime every graph executable outside the reported samples.
    for _ in range(2):
        stage()
        _amortized_group_ms(reference_graphs, stream, cache_flush)
        _amortized_group_ms(operator_graphs, stream, cache_flush)

    def one_sample(operator_first: bool, observe: Callable[[], Any] | None) -> tuple[float, float]:
        stage()
        if operator_first:
            operator_ms = _amortized_group_ms(operator_graphs, stream, cache_flush)
            if observe is not None:
                observe()
            reference_ms = _amortized_group_ms(reference_graphs, stream, cache_flush)
        else:
            reference_ms = _amortized_group_ms(reference_graphs, stream, cache_flush)
            operator_ms = _amortized_group_ms(operator_graphs, stream, cache_flush)
            if observe is not None:
                observe()
        return operator_ms, reference_ms

    observe = None if after_observer is None else (lambda: after_observer(captured_outputs))
    operator_spans: list[float] = []
    reference_spans: list[float] = []
    values: list[float] = []
    for index in range(repetition):
        operator_ms, reference_ms = one_sample(index % 2 == 1, observe)
        operator_spans.append(operator_ms)
        reference_spans.append(reference_ms)
        values.append((operator_ms - reference_ms) / count)
    # The control replay: every call's buffers now hold what no operator call wrote.
    _amortized_group_ms(reference_graphs, stream, cache_flush)
    torch.cuda.synchronize()
    median_ms = statistics.median(values)
    if not all(math.isfinite(value) for value in values) or median_ms < _EMPTY_GRAPH_FLOOR_MS:
        raise RuntimeError("amortized cold-cache timing: empty or invalid CUDA-graph replay "
                           f"(median per-call difference {median_ms!r} ms)")
    metadata: dict[str, Any] = {
        "benchmark_method": AMORTIZED_COLD_CACHE_METHOD,
        "benchmark_samples": repetition,
        "benchmark_warmup": warmup,
        "benchmark_calls_per_replay": count,
        "benchmark_cache_policy": "read_only_eviction_before_each_invocation",
        "benchmark_cache_flush_bytes": cache_flush.nbytes,
        # The evictions are inside both Event spans; the reference group's are subtracted.
        "benchmark_cache_flush_in_timing": True,
        "benchmark_cache_flush_subtracted": True,
        "benchmark_metric": "gpu_event_span_difference_per_call",
        "benchmark_graphs": "one_per_call",
        "benchmark_trailing_eviction": True,
        "benchmark_replay_order": "alternating",
        "benchmark_operator_graph_ms": operator_spans,
        "benchmark_reference_graph_ms": reference_spans,
    }
    if timed_run is not None:
        def _replay_once() -> Any:
            _amortized_group_ms(operator_graphs, stream, cache_flush)
            torch.cuda.synchronize()
            return captured_outputs

        def _replay_once_timed() -> tuple[Any, float]:
            operator_ms, reference_ms = one_sample(False, None)
            torch.cuda.synchronize()
            return captured_outputs, (operator_ms - reference_ms) / count

        timed_run._bind(_replay_once, captured_outputs, _replay_once_timed)
        metadata["benchmark_timed_run_kind"] = "captured_graph"
    return values, metadata


def summarize_paired_speedup(rounds: list[dict[str, Any]], *, seed: int = 0,
                            bootstrap_samples: int = 10000) -> dict[str, Any]:
    """Paired geometric-mean speedup and a 95% percentile-bootstrap interval.

    Resample whole rounds, never individual timings across the two arms. Keep all
    rounds, without clipping or deleting outliers. The interval assumes rounds
    are representative/approximately independent; it cannot fix device sharing,
    thermal drift or a biased workload. This diagnostic does not set Arena scores.
    """
    if len(rounds) < 4:
        raise ValueError("paired timing requires at least four measured rounds")
    if type(bootstrap_samples) is not int or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be at least 100")
    logs = []
    for row in rounds:
        times = [row[f"{role}_ms"] for role in ("baseline", "candidate")]
        if any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("paired round times must be finite and positive")
        logs.append(math.log(times[0]) - math.log(times[1]))
    rng = random.Random(seed)
    n = len(logs)
    resampled = sorted(statistics.fmean(rng.choices(logs, k=n))
                       for _ in range(bootstrap_samples))
    lower = math.exp(resampled[int(0.025 * (bootstrap_samples - 1))])
    upper = math.exp(resampled[math.ceil(0.975 * (bootstrap_samples - 1))])
    return {
        "speedup_geomean": math.exp(statistics.fmean(logs)),
        "speedup_ci95": [lower, upper],
        "speedup_ci_method": "paired_round_percentile_bootstrap",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "rounds": n,
        "baseline_median_ms": statistics.median(row["baseline_ms"] for row in rounds),
        "candidate_median_ms": statistics.median(row["candidate_ms"] for row in rounds),
    }


def benchmark_paired_cuda_graph_cold_cache(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    cache_flush: ReadOnlyCacheFlush,
    rounds: int = 16,
    repetition: int = 100,
    warmup: int = 10,
    seed: int = 0,
    prepare_fn: Callable[[], Any] | None = None,
    check_fn: Callable[[str, Any], Any],
    before_arm: Callable[[str, int], Any] | None = None,
) -> dict[str, Any]:
    """Balanced, seeded AB/BA rounds with observed outputs and raw samples.

    Both arms must implement equivalent complete work over the same fixture.
    ``prepare_fn`` loads fresh inputs/poisons outputs outside the timed interval;
    ``check_fn`` verifies the actual sample and changed-input graph replay output.
    The example shows how to make those checks independent of the candidate.
    """
    if type(rounds) is not int or rounds < 4 or rounds % 2:
        raise ValueError("rounds must be an even integer of at least four")
    if not callable(check_fn):
        raise TypeError("check_fn must validate actual measured outputs")
    order = [("baseline", "candidate"), ("candidate", "baseline")] * (rounds // 2)
    random.Random(seed).shuffle(order)
    records = []
    for index, participants in enumerate(order):
        record: dict[str, Any] = {"round": index, "order": list(participants)}
        for role in participants:
            if before_arm is not None:
                before_arm(role, index)
            timed = TimedRun()
            # Every reported sample is checked after its end Event. Validation
            # may rewarm caches, so the next sample evicts again after prepare.
            timed.after_sample = lambda outputs, role=role: check_fn(role, outputs)
            samples, metadata = benchmark_cuda_graph_cold_cache_samples(
                baseline if role == "baseline" else candidate,
                cache_flush=cache_flush, warmup=warmup, repetition=repetition,
                prepare_fn=prepare_fn, timed_run=timed,
            )
            check_fn(role, timed.outputs)
            check_fn(role, timed.rerun())
            replay_ms = timed.rerun_ms()
            check_fn(role, timed.outputs)
            record[f"{role}_ms"] = statistics.median(samples)
            record[f"{role}_samples_ms"] = samples
            record[f"{role}_replay_ms"] = replay_ms
            record[f"{role}_metadata"] = metadata
        records.append(record)
    return {
        "benchmark_method": COLD_CACHE_METHOD,
        "round_order_seed": seed,
        "round_aggregation": "median_of_samples",
        "summary": summarize_paired_speedup(records, seed=seed),
        "measurements": records,
    }


__all__ = [
    "AMORTIZED_COLD_CACHE_METHOD",
    "COLD_CACHE_METHOD",
    "COLD_WEIGHTS_METHOD",
    "DEFAULT_CACHE_FLUSH_BYTES",
    "DEFAULT_RELEASE_LEAD_MS",
    "RANK_AGGREGATION",
    "ReadOnlyCacheFlush",
    "TimedRun",
    "amortized_calls_per_replay",
    "benchmark_cuda_graph_cold_cache_amortized_samples",
    "benchmark_cuda_graph_cold_cache_samples",
    "benchmark_distributed_cold_cache_samples",
    "max_over_ranks",
    "release_skew_us",
    "summarize_rank_samples",
    "synchronized_release_samples",
    "benchmark_paired_cuda_graph_cold_cache",
    "benchmark_cuda_event_samples",
    "benchmark_cuda_graph_or_events",
    "benchmark_cuda_graph_cold_weights_samples",
    "benchmark_cuda_graph_or_events_samples",
    "cold_weight_copy_count",
    "hip_source_graph_capture_policy",
    "summarize_paired_speedup",
]
