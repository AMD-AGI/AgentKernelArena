"""The shared, agent-independent task v2 configuration contract.

Only this module interprets task declarations. Task-local runners stay
self-contained: they implement the command protocol, not imports of TaskSpec.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
import math
import re
from typing import Any, Mapping

import yaml


class TaskConfigError(ValueError):
    """A task declaration is ambiguous, unsupported, or malformed."""


ACTIONS = (
    ("task", "validate-task"),
    ("baseline", "compile"), ("baseline", "correctness"), ("baseline", "performance"),
    ("candidate", "compile"), ("candidate", "correctness"), ("candidate", "performance"),
)


def _mapping(value: Any, where: str, allowed: set[str]) -> dict:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise TaskConfigError(f"{where} must be a mapping with string keys")
    unknown = set(value) - allowed
    if unknown:
        raise TaskConfigError(f"{where}: unknown fields {sorted(unknown)}")
    return deepcopy(value)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise TaskConfigError(f"{where} must be a nonempty string without NUL")
    return value


def _choice(value: Any, choices: tuple[str, ...], where: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise TaskConfigError(f"{where} must be one of {choices}")
    return value


def _timeout(value: Any, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise TaskConfigError(f"{where} must be a positive integer")
    return value


def required_gpu_arches(platform: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Parse the same exact architecture alternatives in every framework path."""
    if platform is None or "required_arch" not in platform:
        return ()
    value = platform["required_arch"]
    values = [value] if isinstance(value, str) else value
    where = "platform_support.required_arch"
    if not isinstance(values, list) or not values:
        raise TaskConfigError(f"{where} must be an architecture string or nonempty list")
    arches = tuple(_text(arch, where).strip() for arch in values)
    if any(any(ch.isspace() for ch in arch) or "*" in arch for arch in arches):
        raise TaskConfigError(f"{where} requires exact architecture names")
    if len(set(arches)) != len(arches):
        raise TaskConfigError(f"{where} contains duplicate architectures")
    return arches


def relative_path(value: Any, where: str = "path") -> str:
    """Validate a literal task-root-relative path, including on Linux hosts."""
    path = _text(value, where)
    if ("\\" in path or path.startswith("/") or re.match(r"^[A-Za-z]:", path)
            or any(part in ("", ".", "..") for part in path.split("/"))):
        raise TaskConfigError(f"{where} must be a normalized task-relative path: {path!r}")
    return path


def resolve_task_path(root: Path, path: str, *, must_exist: bool = False) -> Path:
    """Retain subdirectories and reject escapes through existing parent symlinks.

    Call again immediately before installation/export. This check is a
    reproducibility boundary, not an OS sandbox against concurrent attackers.
    """
    relative_path(path)
    root = Path(root).resolve(strict=True)
    try:
        result = (root / path).resolve(strict=must_exist)
        result.relative_to(root)
    except (ValueError, OSError, RuntimeError) as exc:
        raise TaskConfigError(f"Task path cannot be resolved within workspace: {path!r}") from exc
    return result


def _paths(value: Any, where: str) -> list[str]:
    if not isinstance(value, list):
        raise TaskConfigError(f"{where} must be a list")
    result = [relative_path(v, where) for v in value]
    if len(result) != len(set(result)):
        raise TaskConfigError(f"{where} contains duplicate paths")
    return result


def _argv(value: Any, where: str) -> tuple[str, ...]:
    if (not isinstance(value, list) or not value
            or any(not isinstance(v, str) or "\x00" in v for v in value)):
        raise TaskConfigError(f"{where} must be a nonempty argv list of strings")
    _text(value[0], where)
    return tuple(value)


def _commands(value: Any, where: str) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list) or not value:
        raise TaskConfigError(f"{where} must be a nonempty list of argv lists")
    return tuple(_argv(v, where) for v in value)


@dataclass(frozen=True)
class EditScope:
    path: str
    scope: str = "file"
    symbols: tuple[str, ...] = ()
    allow_new_helpers: bool = False
    # Editable symbols that may only build configuration data. Protected code
    # may call them at launch time, so the harness guard restricts their bodies.
    configuration_symbols: tuple[str, ...] = ()

    def contains(self, path: str) -> bool:
        return path == self.path or (
            self.scope == "tree" and PurePosixPath(self.path) in PurePosixPath(path).parents
        )


@dataclass(frozen=True)
class EntryPoint:
    file: str
    kind: str
    symbol: str | None = None


@dataclass(frozen=True)
class CandidateSpec:
    language: str
    initial_state: str
    initial_language: str | None
    editable: tuple[EditScope, ...]
    entrypoints: tuple[EntryPoint, ...]


@dataclass(frozen=True)
class BaselineSpec:
    kind: str
    language: str | None
    source_files: tuple[str, ...]
    correctness_policy: str
    diagnostic_reason: str | None


@dataclass(frozen=True)
class ActionSpec:
    role: str
    action: str
    commands: tuple[tuple[str, ...], ...]
    timeout_s: int


def _candidate(value: Any) -> CandidateSpec:
    obj = _mapping(value, "candidate", {
        "language", "initial_state", "initial_language", "editable", "entrypoints",
    })
    language = _text(obj.get("language"), "candidate.language")
    state = _choice(obj.get("initial_state", "implemented"),
                    ("implemented", "unimplemented"), "candidate.initial_state")
    initial = obj.get("initial_language", language if state == "implemented" else None)
    if state == "unimplemented" and "initial_language" in obj:
        raise TaskConfigError("An unimplemented candidate must omit initial_language")
    if state == "implemented":
        _text(initial, "candidate.initial_language")
    if not isinstance(obj.get("editable"), list) or not obj["editable"]:
        raise TaskConfigError("candidate.editable must be a nonempty list")
    edits = []
    for raw in obj["editable"]:
        edit = {"path": raw} if isinstance(raw, str) else _mapping(
            raw, "candidate.editable[]", {"path", "scope", "symbols", "allow_new_helpers",
                                          "configuration_symbols"})
        path = relative_path(edit.get("path"), "candidate.editable[].path")
        scope = _choice(edit.get("scope", "file"), ("file", "symbols", "tree"), "scope")
        symbols = edit.get("symbols", [])
        if not isinstance(symbols, list) or any(not isinstance(s, str) or not s for s in symbols):
            raise TaskConfigError("Editable symbols must be a list of nonempty names")
        helpers = edit.get("allow_new_helpers", False)
        if type(helpers) is not bool:
            raise TaskConfigError("allow_new_helpers must be a boolean")
        configuration = edit.get("configuration_symbols", [])
        if (not isinstance(configuration, list)
                or any(not isinstance(s, str) or s not in symbols for s in configuration)
                or len(configuration) != len(set(configuration))):
            raise TaskConfigError("configuration_symbols must be unique names listed in symbols")
        if scope == "symbols":
            if not symbols or len(symbols) != len(set(symbols)):
                raise TaskConfigError("Symbol scope requires nonempty unique symbols")
        elif {"symbols", "allow_new_helpers", "configuration_symbols"} & set(edit):
            raise TaskConfigError("symbols/allow_new_helpers/configuration_symbols only apply to symbol scope")
        item = EditScope(path, scope, tuple(symbols), helpers, tuple(configuration))
        if any(e.contains(path) or item.contains(e.path) for e in edits):
            raise TaskConfigError(f"Overlapping editable declarations: {path}")
        edits.append(item)
    entries = obj.get("entrypoints", [])
    if not isinstance(entries, list):
        raise TaskConfigError("candidate.entrypoints must be a list")
    parsed_entries = []
    for raw in entries:
        entry = _mapping(raw, "candidate.entrypoints[]", {"file", "kind", "symbol"})
        path = relative_path(entry.get("file"), "entrypoint.file")
        kind = _choice(entry.get("kind"), ("function", "builder", "class", "executable"), "entrypoint.kind")
        symbol = entry.get("symbol")
        if kind == "executable":
            if "symbol" in entry:
                raise TaskConfigError("Executable entrypoints must omit symbol")
        else:
            _text(symbol, "entrypoint.symbol")
        if not any(e.contains(path) for e in edits):
            raise TaskConfigError(f"Entrypoint is outside candidate boundary: {path}")
        parsed = EntryPoint(path, kind, symbol)
        if parsed in parsed_entries:
            raise TaskConfigError("Duplicate entrypoint")
        parsed_entries.append(parsed)
    for edit in edits:
        if any(entry.file == edit.path and entry.symbol in edit.configuration_symbols
               for entry in parsed_entries):
            raise TaskConfigError("A configuration symbol cannot also be an entrypoint")
    return CandidateSpec(language, state, initial, tuple(edits), tuple(parsed_entries))


def _baseline(value: Any, candidate: CandidateSpec) -> BaselineSpec:
    obj = _mapping(value, "baseline", {
        "kind", "language", "source_files", "correctness_policy", "diagnostic_reason",
    })
    default = "initial_candidate" if candidate.initial_state == "implemented" else "provided"
    kind = _choice(obj.get("kind", default), ("initial_candidate", "provided"), "baseline.kind")
    if kind == "initial_candidate" and candidate.initial_state == "unimplemented":
        raise TaskConfigError("An unimplemented candidate cannot be the baseline")
    language = obj.get("language")
    if language is not None:
        _text(language, "baseline.language")
    policy = _choice(obj.get("correctness_policy", "required"),
                     ("required", "diagnostic"), "baseline.correctness_policy")
    reason = obj.get("diagnostic_reason")
    if policy == "diagnostic":
        _text(reason, "baseline.diagnostic_reason")
    elif "diagnostic_reason" in obj:
        raise TaskConfigError("diagnostic_reason requires the diagnostic policy")
    sources = _paths(obj.get("source_files", []), "baseline.source_files")
    return BaselineSpec(kind, language, tuple(sources), policy, reason)


def _actions(value: Any) -> tuple[ActionSpec, ...]:
    obj = _mapping(value, "evaluation", {
        "runner", "workloads", "timeout_s", "task", "baseline", "candidate", "measurement",
    })
    if "measurement" in obj:
        m = _mapping(obj["measurement"], "evaluation.measurement", {"kind", "runtime_lock", "pairs", "max_p99_tpot_ms", "minimum_speedup_ratio", "recipe"})
        _choice(m.get("kind"), ("serving",), "measurement.kind")
        relative_path(m.get("runtime_lock"), "measurement.runtime_lock")
        if "recipe" in m:
            relative_path(m["recipe"], "measurement.recipe")
        if type(m.get("pairs")) is not int or not 3 <= m["pairs"] <= 100:
            raise TaskConfigError("Serving measurements require 3 to 100 fixed A/B pairs")
        threshold = m.get("minimum_speedup_ratio", 1.0)
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 1:
            raise TaskConfigError("minimum_speedup_ratio must be finite and at least 1")
        if "max_p99_tpot_ms" in m:
            _timeout(m["max_p99_tpot_ms"], "measurement.max_p99_tpot_ms")
    runner = _argv(obj["runner"], "evaluation.runner") if "runner" in obj else None
    default_timeout = _timeout(obj.get("timeout_s", 3600), "evaluation.timeout_s")
    if "workloads" in obj:
        relative_path(obj["workloads"], "evaluation.workloads")
    for role in ("baseline", "candidate"):
        if role in obj:
            _mapping(obj[role], f"evaluation.{role}", {"compile", "correctness", "performance"})
    actions = []
    for role, action in ACTIONS:
        raw = obj.get("task", {}) if role == "task" else obj.get(role, {}).get(action, {})
        override = _mapping(raw, f"evaluation.{role}.{action}", {"commands", "timeout_s"})
        timeout = _timeout(override.get("timeout_s", default_timeout), f"{role}.{action}.timeout_s")
        if "commands" in override:
            commands = _commands(override["commands"], f"{role}.{action}.commands")
        elif runner:
            suffix = (action,) if role == "task" else (role, action)
            commands = (runner + suffix,)
        else:
            raise TaskConfigError(f"Missing commands for {role}.{action}; no evaluation.runner")
        actions.append(ActionSpec(role, action, commands, timeout))
    return tuple(actions)


def _optional_fields(obj: dict) -> None:
    if "description" in obj:
        _text(obj["description"], "description")
    if "instructions" in obj:
        _paths(obj["instructions"], "instructions")
    if "kernel_identity" in obj:
        identity = _mapping(obj["kernel_identity"], "kernel_identity", {"logical_operator", "source_owner"})
        for key, value in identity.items():
            _text(value, f"kernel_identity.{key}")
    if "platform_support" in obj:
        platform = _mapping(obj["platform_support"], "platform_support", {"required_arch", "status", "skip_reason"})
        required_gpu_arches(platform)
        status = _choice(platform.get("status", "active"), ("active", "skip"), "platform_support.status")
        if status == "skip" or "skip_reason" in platform:
            _text(platform.get("skip_reason"), "platform_support.skip_reason")
    workspace = _mapping(obj.get("workspace", {}), "workspace", {"sources", "setup", "timeout_s"})
    _timeout(workspace.get("timeout_s", 3600), "workspace.timeout_s")
    if "setup" in workspace:
        _commands(workspace["setup"], "workspace.setup")
    sources = workspace.get("sources", [])
    if not isinstance(sources, list):
        raise TaskConfigError("workspace.sources must be a list")
    destinations = []
    for source in sources:
        source = _mapping(source, "workspace.sources[]", {
            "kind", "image_path", "destination", "exclude", "url", "revision",
        })
        kind = _choice(source.get("kind"), ("image", "git"), "source.kind")
        dest = relative_path(source.get("destination"), "source.destination")
        if any(d == dest or dest.startswith(d + "/") or d.startswith(dest + "/") for d in destinations):
            raise TaskConfigError("Source destinations overlap")
        destinations.append(dest)
        if kind == "image":
            path = _text(source.get("image_path"), "source.image_path")
            if not path.startswith("/") or ".." in path.split("/") or "\\" in path:
                raise TaskConfigError("image_path must be an absolute path inside the runtime image")
            if "url" in source or "revision" in source:
                raise TaskConfigError("Image source cannot declare Git fields")
            _paths(source.get("exclude", []), "source.exclude")
        else:
            _text(source.get("url"), "source.url")
            revision = source.get("revision")
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise TaskConfigError("Git source requires a full immutable commit SHA")
            if "image_path" in source or "exclude" in source:
                raise TaskConfigError("Git source cannot declare image fields")
    exports = obj.get("exports", [])
    if not isinstance(exports, list):
        raise TaskConfigError("exports must be a list")
    outputs = set()
    for export in exports:
        export = _mapping(export, "exports[]", {"format", "output", "command", "timeout_s"})
        _text(export.get("format"), "exports.format")
        output = relative_path(export.get("output"), "exports.output")
        if output in outputs:
            raise TaskConfigError("Duplicate export output")
        outputs.add(output)
        _argv(export.get("command"), "exports.command")
        _timeout(export.get("timeout_s", 60), "exports.timeout_s")
    # Tool plugins own their schemas; the evaluator performs capability and
    # option validation with the selected run policy before executing anything.
    for field in ("evaluation_profile", "evaluation_tools"):
        if field in obj and not isinstance(obj[field], dict):
            raise TaskConfigError(f"{field} must be a mapping")
    if "contract" in obj:
        # Written only by task_contract when it resolves a schema-v3 package for
        # one target language; a task author never declares it.
        contract = _mapping(obj["contract"], "contract", {
            "schema_version", "task_file", "target_language", "baseline_language", "operator",
            "world_size", "case_weights", "roofline_version"})
        if contract.get("schema_version") != 3 or contract.get("task_file") != "task.yaml":
            raise TaskConfigError("contract identifies a schema-v3 task.yaml")
        if contract.get("target_language") != obj["candidate"]["language"]:
            raise TaskConfigError("contract.target_language must equal candidate.language")
        if "world_size" in contract and (type(contract["world_size"]) is not int
                                         or not 2 <= contract["world_size"] <= 8):
            raise TaskConfigError("contract.world_size (a multi-GPU task's GPU count) must be 2 to 8")
        if "case_weights" in contract:
            validate_case_weights(contract["case_weights"])
        if "roofline_version" in contract:
            # Only the version: the roofline's times are evaluator-side data and never part of this
            # record, which is written into the workspace an agent works in (TaskSpec.roofline).
            _text(contract["roofline_version"], "contract.roofline_version")


def validate_case_weights(weights: Any) -> dict[str, float]:
    """Performance case ID -> positive finite weight, as resolved from a weighted task's workloads."""
    if not isinstance(weights, dict) or not weights or any(
            not isinstance(key, str) or not key or type(value) not in (int, float)
            or not math.isfinite(value) or value <= 0 for key, value in weights.items()):
        raise TaskConfigError("contract.case_weights maps performance case IDs to positive finite weights")
    return {key: float(value) for key, value in weights.items()}


ROOFLINE_SCHEMA = "roofline/1"


def validate_roofline(record: Any, where: str = "roofline.json") -> dict:
    """A task's roofline: per performance case, the estimated best time and a hard lower bound.

    Times are microseconds per timed call on the GPU architecture ``arch``. ``estimate_us`` is what
    a well-built kernel should take; ``bound_us`` is a time no correct kernel can beat. A case
    marked ``data_dependent`` does work that varies with the generated inputs, so its bound holds
    for typical inputs only.
    """
    fields = {"schema", "version", "arch", "method", "cases"}
    obj = _mapping(record, where, fields)
    if set(obj) != fields:
        raise TaskConfigError(f"{where}: missing fields {sorted(fields - set(obj))}")
    if obj["schema"] != ROOFLINE_SCHEMA:
        raise TaskConfigError(f"{where}.schema must be {ROOFLINE_SCHEMA}")
    for key in ("version", "arch", "method"):
        _text(obj[key], f"{where}.{key}")
    if not isinstance(obj["cases"], dict) or not obj["cases"]:
        raise TaskConfigError(f"{where}.cases maps every performance case ID to its times")
    for case_id, entry in obj["cases"].items():
        label = f"{where}.cases.{case_id}"
        if not isinstance(case_id, str) or not case_id:
            raise TaskConfigError(f"{where}.cases has an empty or non-string case ID")
        entry = _mapping(entry, label, {"estimate_us", "bound_us", "data_dependent"})
        times = [entry.get("estimate_us"), entry.get("bound_us")]
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in times) \
                or times[1] > times[0]:
            raise TaskConfigError(f"{label} needs finite times with 0 < bound_us <= estimate_us")
        if type(entry.get("data_dependent", False)) is not bool:
            raise TaskConfigError(f"{label}.data_dependent must be true or false")
    return obj


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    candidate: CandidateSpec
    baseline: BaselineSpec
    actions: tuple[ActionSpec, ...]
    _config: dict
    # The task's roofline, attached by ``load_task_spec`` from the task package (``with_roofline``).
    _roofline: dict | None = field(default=None, repr=False)

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any], *, task_id: str) -> "TaskSpec":
        relative_path(task_id, "task_id")
        obj = _mapping(config, "task config", {
            "schema_version", "description", "instructions", "kernel_identity",
            "candidate", "baseline", "evaluation", "workspace", "platform_support",
            "evaluation_profile", "evaluation_tools", "exports", "contract",
        })
        if type(obj.get("schema_version")) is not int or obj["schema_version"] != 2:
            raise TaskConfigError("Expected schema_version: 2; migrate legacy configuration explicitly")
        candidate = _candidate(obj.get("candidate"))
        baseline = _baseline(obj.get("baseline", {}), candidate)
        actions = _actions(obj.get("evaluation"))
        _optional_fields(obj)
        protected = {"config.yaml", "README.md", *obj.get("instructions", [])}
        if "workloads" in obj["evaluation"]:
            protected.add(obj["evaluation"]["workloads"])
        measurement = obj['evaluation'].get('measurement', {})
        for field in ('runtime_lock', 'recipe'):
            if field in measurement:
                protected.add(measurement[field])
        # Read-only baseline material must not overlap editable candidate files.
        # initial_candidate has an independent frozen snapshot instead.
        for path in protected | set(baseline.source_files):
            if any(e.contains(path) and (e.scope != "symbols" or path in protected)
                   for e in candidate.editable):
                raise TaskConfigError(f"Editable declaration includes protected task input: {path}")
        return cls(task_id, candidate, baseline, actions, obj)

    @property
    def contract(self) -> dict | None:
        """The schema-v3 resolution record, or None for a schema-v2 task."""
        return deepcopy(self._config.get("contract"))

    @property
    def case_weights(self) -> dict[str, float] | None:
        """Performance case ID -> weight for a weighted schema-v3 task, else None (equal weights)."""
        weights = (self._config.get("contract") or {}).get("case_weights")
        return None if weights is None else validate_case_weights(weights)

    @property
    def roofline_version(self) -> str | None:
        """The version of the roofline a schema-v3 task is scored against, or None without one."""
        return (self._config.get("contract") or {}).get("roofline_version")

    @property
    def roofline(self) -> dict | None:
        """The schema-v3 task's per-case roofline (see ``validate_roofline``), or None without one.

        The roofline is evaluator-side data: an agent is never given its times. ``load_task_spec``
        reads it from the task package in the repository checkout; the execution record
        (``to_mapping``), which is written into the workspace and the agent's context files,
        carries only ``contract.roofline_version``. A specification rebuilt from that record
        therefore knows that the task has a roofline without holding it, and this property raises
        instead of answering None, so that such a task is never scored by plain speedup by mistake.
        """
        version = self.roofline_version
        if version is None:
            return None
        if self._roofline is None:
            raise TaskConfigError(
                f"Task {self.task_id} is scored against its roofline (version {version}), which this "
                "specification does not hold: load the task from its package with load_task_spec")
        return deepcopy(self._roofline)

    def with_roofline(self, record: Any) -> "TaskSpec":
        """This specification with the roofline read from the task package (None: the task ships none)."""
        version = self.roofline_version
        if record is None:
            if version is not None:
                raise TaskConfigError(f"Task {self.task_id} names roofline version {version} but its "
                                      "package provides no roofline")
            return self
        record = deepcopy(validate_roofline(record))
        if record["version"] != version:
            raise TaskConfigError(f"Task {self.task_id}: the roofline of the package is version "
                                  f"{record['version']!r}, the execution record names {version!r}")
        return replace(self, _roofline=record)

    @property
    def target_language(self) -> str | None:
        return (self._config.get("contract") or {}).get("target_language")

    @property
    def world_size(self) -> int:
        """GPUs (ranks) one evaluation of this task uses; 1 unless a schema-v3 task is multi-GPU."""
        return (self._config.get("contract") or {}).get("world_size", 1)

    def action(self, role: str, action: str) -> ActionSpec:
        for spec in self.actions:
            if (spec.role, spec.action) == (role, action):
                return spec
        raise TaskConfigError(f"Unsupported task action {role}.{action}")

    def to_mapping(self) -> dict:
        """Return an independent v2 declaration, with semantic defaults explicit."""
        obj = deepcopy(self._config)
        obj["candidate"]["initial_state"] = self.candidate.initial_state
        if self.candidate.initial_language is not None:
            obj["candidate"]["initial_language"] = self.candidate.initial_language
        baseline = obj.setdefault("baseline", {})
        baseline["kind"] = self.baseline.kind
        baseline["correctness_policy"] = self.baseline.correctness_policy
        obj["evaluation"].setdefault("timeout_s", 3600)
        return obj


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise TaskConfigError(f"Duplicate or non-string YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_task_spec(config_path: Path, *, task_id: str, target_language: str | None = None) -> TaskSpec:
    """The caller supplies the stable discovery ID, never a scratch folder name.

    A schema-v3 ``task.yaml`` names no implementation language; it resolves to
    an execution specification only for the run's ``target_language``. A
    schema-v2 package (the e2e serving tasks) declares its own backend and
    ignores the run's target language.
    """
    if Path(config_path).name == "task.yaml":
        from .task_contract import resolve_execution

        if target_language is None:
            raise TaskConfigError("A schema-v3 task needs the run's target_language")
        contract, config = resolve_execution(Path(config_path), task_id=task_id, target_language=target_language)
        # The roofline comes from the task package and stays with the evaluator (TaskSpec.roofline).
        return TaskSpec.from_mapping(config, task_id=task_id).with_roofline(contract.roofline)
    with Path(config_path).open(encoding="utf-8") as handle:
        try:
            config = yaml.load(handle, Loader=_UniqueKeyLoader)
        except yaml.YAMLError as exc:
            raise TaskConfigError(f"Invalid task YAML: {exc}") from exc
    return TaskSpec.from_mapping(config, task_id=task_id)
