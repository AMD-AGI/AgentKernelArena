"""Configuration parsing and reproducible evaluation-plan fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from .contracts import (
    EvaluationPlan,
    EvaluationPolicy,
    SourceEvidence,
    TaskProfile,
    ToolName,
    ToolPlan,
    ToolRole,
)
from .defaults import DEFAULT_POLICY, DEFAULT_TIMEOUT_S, default_role


# Version 3 added the per-tool role and the ``gated`` policy.
PLAN_SCHEMA_VERSION = 3
MAX_TOOL_TIMEOUT_SECONDS = 3600
_RUN_SECTION_KEYS = frozenset(
    {"enabled", "policy", "runtime_profile", "positive_control", "timeout_s", "tools"}
)
_TOOL_CONFIG_KEYS = frozenset(
    {"runtime_ref", "image_digest", "timeout_s", "options", "role"}
)

# These values are discovered and attested by the selected sidecar image.  They
# are framework state, not user adapter options: accepting them from YAML would
# let the plan describe one runtime while the worker actually uses another.
RUNTIME_OPTION_KEYS: dict[str, frozenset[str]] = {
    "gpu_asan": frozenset(
        {
            "asan_runtime_dir",
            "hip_asan_runtime",
            "hsa_asan_runtime",
            "asan_extra_library_dirs",
            "host_asan_preload",
            "host_asan_lib_dir",
            "normal_rocm_lib_dir",
        }
    ),
    "rocjitsu": frozenset({"rocjitsu_binary", "config_path"}),
    "rocjitsu_waitcheck": frozenset(
        {"waitcheck_binary", "waitcheck_capi_wrapper"}
    ),
    "rocjitsu_consan": frozenset({"consan_hook"}),
    "hip_fpsan": frozenset({"include_dir", "public_header"}),
    "volta": frozenset({"volta_binary"}),
}


def reserved_option_keys(tool: str) -> frozenset[str]:
    return frozenset({"positive_control_required"}) | RUNTIME_OPTION_KEYS.get(
        _tool_name(tool), frozenset()
    )


def _tool_name(value: Any) -> str:
    name = value.value if isinstance(value, ToolName) else str(value)
    name = name.strip().lower().replace("-", "_")
    if not name:
        raise ValueError("evaluation tool name cannot be empty")
    return name


def _validate_keys(
    value: Mapping[object, object], *, allowed: frozenset[str], field: str
) -> None:
    unknown = {str(key) for key in value} - allowed
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {sorted(unknown)}")


MIN_ANALYSIS_BUDGET_SECONDS = 30


def _timeout(value: Any, *, field: str, maximum: int = MAX_TOOL_TIMEOUT_SECONDS) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value <= 0 or value > maximum:
        raise ValueError(f"{field} must be in [1, {maximum}]")
    return value


# Only options consumed by the built-in plugins belong in authored adapter
# configuration. Runtime assets and invocation deadlines are evaluator-owned.
_ADAPTER_OPTION_KEYS = {
    "gpu_asan": frozenset({"command", "attestation_path"}),
    "triton_fpsan": frozenset({"command", "comparison_command", "attestation_path"}),
    "hip_fpsan": frozenset({"command", "comparison_command", "attestation_path"}),
    "rocjitsu": frozenset({"command", "launcher", "capsule", "race_report", "expected_kernel"}),
    "rocjitsu_waitcheck": frozenset({"code_object", "expected_kernel", "kernel_entry"}),
    "rocjitsu_consan": frozenset({"code_object", "command", "oracle_command"}),
    # Schema-v3 lanes take no task adapter: the framework builds their argv.
    "page_fault_guard": frozenset(),
    "csan": frozenset(),
    "tilelens": frozenset({"num_sms"}),
    "volta": frozenset({"analysis_budget_s"}),
}
_ARGV_OPTIONS = frozenset({"command", "comparison_command", "launcher", "oracle_command"})


def _adapter_options(tool: str, value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    reserved = (reserved_option_keys(tool) | {"timeout_s"}).intersection(value)
    if reserved:
        raise ValueError(f"{field} contains reserved options (reserved framework keys): {sorted(reserved)}")
    # These two inputs are fingerprinted by the common manager independently
    # of the selected plugin; declaring them does not attest an execution.
    allowed = _ADAPTER_OPTION_KEYS[tool] | {"capsule", "code_object"}
    _validate_keys(value, allowed=allowed, field=field)
    for key, item in value.items():
        if key in _ARGV_OPTIONS:
            if not isinstance(item, (list, tuple)) or not item or any(
                not isinstance(part, str) or not part or "\x00" in part for part in item
            ):
                raise ValueError(f"{field}.{key} must be a nonempty argv list of NUL-free strings")
        elif key == "kernel_entry":
            try:
                parsed = int(item, 0) if isinstance(item, str) else item
            except ValueError as error:
                raise ValueError(f"{field}.kernel_entry must be a non-negative integer") from error
            if isinstance(parsed, bool) or not isinstance(parsed, int) or parsed < 0:
                raise ValueError(f"{field}.kernel_entry must be a non-negative integer")
        elif key == "analysis_budget_s":
            # The entry point starts no launch with less than 10 seconds of the
            # budget left, so a shorter budget would analyse nothing.
            if _timeout(item, field=f"{field}.analysis_budget_s") < MIN_ANALYSIS_BUDGET_SECONDS:
                raise ValueError(f"{field}.analysis_budget_s must be at least {MIN_ANALYSIS_BUDGET_SECONDS} seconds")
        elif not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise ValueError(f"{field}.{key} must be a nonempty NUL-free string")
    return dict(value)


def _canonical(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _canonical(value.to_dict())
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (EvaluationPolicy, ToolRole)):
        return value.value
    return value


def _role(value: Any, *, tool: str) -> ToolRole:
    if value is None:
        return ToolRole(default_role(tool))
    try:
        return ToolRole(str(value).strip().lower())
    except ValueError as error:
        raise ValueError(f"evaluation_tools.tools.{tool}.role must be gate or signal") from error


@dataclass(frozen=True)
class ToolConfig:
    name: str
    runtime_ref: str | None = None
    timeout_s: int = 3600
    options: Mapping[str, Any] = field(default_factory=dict)
    role: ToolRole | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _tool_name(self.name))
        object.__setattr__(
            self,
            "timeout_s",
            _timeout(self.timeout_s, field=f"timeout_s for {self.name}"),
        )
        object.__setattr__(self, "options", dict(self.options or {}))
        object.__setattr__(self, "role", _role(self.role, tool=self.name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "runtime_ref": self.runtime_ref,
            "timeout_s": self.timeout_s,
            "options": _canonical(self.options),
            "role": self.role.value,
        }


@dataclass(frozen=True)
class EvalToolsConfig:
    tools: tuple[ToolConfig, ...] = ()
    policy: EvaluationPolicy = EvaluationPolicy.ADVISORY
    runtime_profile: str | None = None
    positive_control_required: bool = True
    schema_version: int = PLAN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tools", tuple(self.tools or ()))
        policy = self.policy if isinstance(self.policy, EvaluationPolicy) else EvaluationPolicy(
            str(self.policy).strip().lower()
        )
        object.__setattr__(self, "policy", policy)
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError(f"evaluation_tools.enabled contains duplicates: {names}")

    @property
    def enabled(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools)

    @classmethod
    def disabled(cls) -> "EvalToolsConfig":
        return cls()

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None) -> "EvalToolsConfig":
        """Parse either a full run config or its ``evaluation_tools`` section."""

        if config is None:
            return cls.disabled()
        if not isinstance(config, Mapping):
            raise ValueError("evaluation tools config must be a mapping")
        if "evaluation_tools" in config:
            section: Any = config["evaluation_tools"]
        elif not config or _RUN_SECTION_KEYS.intersection(str(key) for key in config):
            section = config
        else:
            # A full run configuration with no evaluation_tools section runs
            # the default sanitizers that the host runner started (and
            # published in AKA_EVAL_TOOLS_SELECTED); without that runner the
            # stage stays off. Unknown fields are rejected once a section is
            # explicitly present, where typos can weaken policy.
            if not os.environ.get("AKA_EVAL_TOOLS_SELECTED", "").strip():
                return cls.disabled()
            section = {"policy": DEFAULT_POLICY, "timeout_s": DEFAULT_TIMEOUT_S}
        if section in (None, False):
            return cls.disabled()
        if not isinstance(section, Mapping):
            raise ValueError("evaluation_tools must be a mapping")
        _validate_keys(section, allowed=_RUN_SECTION_KEYS, field="evaluation_tools")

        policy = EvaluationPolicy(str(section.get("policy", "advisory")).strip().lower())
        runtime_profile = section.get("runtime_profile")
        if runtime_profile is not None:
            runtime_profile = str(runtime_profile).strip() or None

        raw_positive = section.get("positive_control", "required")
        if isinstance(raw_positive, bool):
            positive_required = raw_positive
        else:
            normalized = str(raw_positive).strip().lower()
            if normalized not in {"required", "optional", "disabled"}:
                raise ValueError(
                    "evaluation_tools.positive_control must be required, optional, disabled, or bool"
                )
            positive_required = normalized == "required"

        raw_enabled = section.get("enabled", ())
        # The host runner may intentionally override the configured subset.  It
        # publishes the exact normalized sidecars it started so the scoring plan
        # cannot silently expect a different set of sockets.
        selected_by_host = os.environ.get("AKA_EVAL_TOOLS_SELECTED")
        if selected_by_host is not None:
            raw_enabled = [
                item
                for item in selected_by_host.replace(",", " ").split()
                if item
            ]
        if raw_enabled is True:
            enabled = [tool.value for tool in ToolName]
        elif raw_enabled in (False, None):
            enabled = []
        elif isinstance(raw_enabled, str):
            enabled = [raw_enabled]
        elif isinstance(raw_enabled, (list, tuple)):
            enabled = list(raw_enabled)
        else:
            raise ValueError("evaluation_tools.enabled must be a list of tool names")

        raw_tool_config = section.get("tools", {})
        if not isinstance(raw_tool_config, Mapping):
            raise ValueError("evaluation_tools.tools must be a mapping")
        canonical_tool_config: dict[str, Mapping[object, object]] = {}
        for raw_name, raw_item in raw_tool_config.items():
            name = _tool_name(raw_name)
            if name not in {tool.value for tool in ToolName}:
                raise ValueError(f"evaluation_tools.tools contains unknown tool: {name}")
            if name in canonical_tool_config:
                raise ValueError(
                    "evaluation_tools.tools contains duplicate normalized tool: "
                    f"{name}"
                )
            if not isinstance(raw_item, Mapping):
                raise ValueError(f"evaluation_tools.tools.{name} must be a mapping")
            _validate_keys(
                raw_item,
                allowed=_TOOL_CONFIG_KEYS,
                field=f"evaluation_tools.tools.{name}",
            )
            _adapter_options(
                name, raw_item.get("options", {}),
                field=f"evaluation_tools.tools.{name}.options",
            )
            if "timeout_s" in raw_item:
                _timeout(raw_item["timeout_s"], field=f"evaluation_tools.tools.{name}.timeout_s")
            if (
                raw_item.get("runtime_ref") is not None
                and raw_item.get("image_digest") is not None
                and raw_item["runtime_ref"] != raw_item["image_digest"]
            ):
                raise ValueError(f"evaluation_tools.tools.{name} has conflicting runtime identities")
            _role(raw_item.get("role"), tool=name)
            canonical_tool_config[name] = raw_item
        default_timeout = _timeout(
            section.get("timeout_s", MAX_TOOL_TIMEOUT_SECONDS),
            field="evaluation_tools.timeout_s",
        )

        tools: list[ToolConfig] = []
        for raw_name in enabled:
            name = _tool_name(raw_name)
            if name not in {tool.value for tool in ToolName}:
                raise ValueError(f"evaluation_tools.enabled contains unknown tool: {name}")
            item = canonical_tool_config.get(name) or {}
            if not isinstance(item, Mapping):
                raise ValueError(f"evaluation_tools.tools.{name} must be a mapping")
            runtime_ref = item.get("runtime_ref", item.get("image_digest"))
            if (
                item.get("runtime_ref") is not None
                and item.get("image_digest") is not None
                and item.get("runtime_ref") != item.get("image_digest")
            ):
                raise ValueError(
                    f"evaluation_tools.tools.{name} has conflicting runtime identities"
                )
            if runtime_ref is not None:
                runtime_ref = str(runtime_ref).strip() or None
            # The host runner resolves the selected tag to the immutable local
            # image ID and passes that identity to both the scoring container
            # and the sidecar.  Folding it into the parsed config makes the
            # actual runtime part of the plan fingerprint even when users omit
            # ``runtime_ref``.  An explicit assertion must match rather than
            # silently describing a different image than the one that ran.
            runtime_env_name = f"AKA_EVAL_TOOL_RUNTIME_REF_{name.upper()}"
            resolved_runtime_ref = os.environ.get(runtime_env_name)
            if resolved_runtime_ref:
                resolved_runtime_ref = resolved_runtime_ref.strip() or None
            if runtime_ref and resolved_runtime_ref and runtime_ref != resolved_runtime_ref:
                raise ValueError(
                    f"evaluation_tools.tools.{name}.runtime_ref {runtime_ref!r} "
                    f"does not match selected sidecar image ID {resolved_runtime_ref!r}"
                )
            runtime_ref = runtime_ref or resolved_runtime_ref
            options = item.get("options") or {}
            if not isinstance(options, Mapping):
                raise ValueError(f"evaluation_tools.tools.{name}.options must be a mapping")
            attempted_reserved = reserved_option_keys(name).intersection(
                str(key) for key in options
            )
            if attempted_reserved:
                raise ValueError(
                    f"evaluation_tools.tools.{name}.options contains reserved framework "
                    f"keys: {sorted(attempted_reserved)}"
                )
            # The positive-control requirement is part of every invocation plan
            # and therefore of the plan fingerprint.
            merged_options = dict(options)
            merged_options["positive_control_required"] = positive_required
            tools.append(
                ToolConfig(
                    name=name,
                    runtime_ref=runtime_ref,
                    timeout_s=_timeout(
                        item.get("timeout_s", default_timeout),
                        field=f"evaluation_tools.tools.{name}.timeout_s",
                        maximum=default_timeout,
                    ),
                    options=merged_options,
                    role=item.get("role"),
                )
            )

        return cls(
            tools=tuple(tools),
            policy=policy,
            runtime_profile=runtime_profile,
            positive_control_required=positive_required,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "policy": self.policy.value,
            "runtime_profile": self.runtime_profile,
            "positive_control_required": self.positive_control_required,
            "tools": [tool.to_dict() for tool in self.tools],
        }


def plan_fingerprint(
    *,
    config: EvalToolsConfig,
    profile: TaskProfile,
    plugin_versions: Mapping[str, str],
    source_evidence: SourceEvidence | Mapping[str, Any] | None = None,
) -> str:
    """Hash every input that can materially change a tool evaluation.

    ``runtime_ref`` is expected to be an immutable image digest in production.
    It is included through ``config``.  Plugin versions and original/candidate
    source identities are explicit so resume cannot silently reuse stale output.
    """

    evidence = SourceEvidence.from_value(source_evidence)
    payload = {
        "schema_version": config.schema_version,
        "config": config.to_dict(),
        "profile": profile.to_dict(),
        "plugin_versions": {
            name: str(plugin_versions[name]) for name in sorted(plugin_versions)
        },
        "source_evidence": evidence.to_dict(),
    }
    encoded = json.dumps(
        _canonical(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_evaluation_plan(
    *,
    config: EvalToolsConfig,
    profile: TaskProfile,
    plugin_versions: Mapping[str, str],
    source_evidence: SourceEvidence | Mapping[str, Any] | None = None,
) -> EvaluationPlan:
    evidence = SourceEvidence.from_value(source_evidence)
    missing_versions = [tool.name for tool in config.tools if tool.name not in plugin_versions]
    if missing_versions:
        raise KeyError(f"missing plugin versions for enabled tools: {missing_versions}")
    tools = tuple(
        ToolPlan(
            tool=item.name,
            runtime_ref=item.runtime_ref or config.runtime_profile,
            plugin_version=str(plugin_versions[item.name]),
            timeout_s=item.timeout_s,
            options=item.options,
            role=item.role,
        )
        for item in config.tools
    )
    fingerprint = plan_fingerprint(
        config=config,
        profile=profile,
        plugin_versions=plugin_versions,
        source_evidence=evidence,
    )
    return EvaluationPlan(
        schema_version=config.schema_version,
        policy=config.policy,
        profile=profile,
        tools=tools,
        fingerprint=fingerprint,
        source_evidence=evidence,
    )


def merge_task_tool_config(
    config: EvalToolsConfig,
    task_config: Mapping[str, Any],
) -> EvalToolsConfig:
    """Merge per-task adapter options without changing run-level policy/images.

    A heterogeneous run cannot use one sanitizer argv for every task.  Tasks may
    therefore supply ``evaluation_tools.tools.<id>.options`` and a shorter
    timeout.  They cannot enable tools, weaken policy/positive controls, select a
    different runtime image, or increase the run-level timeout.
    """

    section = task_config.get("evaluation_tools", {})
    if not isinstance(section, Mapping):
        raise ValueError("task evaluation_tools must be a mapping")
    _validate_keys(section, allowed=frozenset({"tools"}), field="task evaluation_tools")
    raw_tools = section.get("tools", {})
    if not isinstance(raw_tools, Mapping):
        raise ValueError("task evaluation_tools.tools must be a mapping")

    # Validate every registered adapter, including dormant ones. Merely declaring
    # an adapter never adds it to config.tools or causes a runtime probe.
    overrides: dict[str, Mapping[str, Any]] = {}
    for raw_name, override in raw_tools.items():
        name = _tool_name(raw_name)
        if name not in _ADAPTER_OPTION_KEYS:
            raise ValueError(f"task evaluation_tools.tools contains unknown tool: {name}")
        if name in overrides:
            raise ValueError(f"task evaluation_tools.tools contains duplicate normalized tool: {name}")
        if not isinstance(override, Mapping):
            raise ValueError(f"task evaluation_tools.tools.{name} must be a mapping")
        _validate_keys(
            override, allowed=frozenset({"options", "timeout_s"}),
            field=f"task evaluation_tools.tools.{name}",
        )
        _adapter_options(
            name, override.get("options", {}),
            field=f"task evaluation_tools.tools.{name}.options",
        )
        if "timeout_s" in override:
            _timeout(override["timeout_s"], field=f"task timeout for {name}")
        overrides[name] = override

    merged: list[ToolConfig] = []
    for base in config.tools:
        override = overrides.get(base.name, {})
        timeout = _timeout(
            override.get("timeout_s", base.timeout_s),
            field=f"task timeout for {base.name}",
            maximum=base.timeout_s,
        )
        merged.append(
            ToolConfig(
                name=base.name,
                runtime_ref=base.runtime_ref,
                timeout_s=timeout,
                options={**dict(base.options), **dict(override.get("options", {}))},
                role=base.role,
            )
        )
    return EvalToolsConfig(
        tools=tuple(merged),
        policy=config.policy,
        runtime_profile=config.runtime_profile,
        positive_control_required=config.positive_control_required,
        schema_version=config.schema_version,
    )


__all__ = [
    "EvalToolsConfig",
    "MAX_TOOL_TIMEOUT_SECONDS",
    "PLAN_SCHEMA_VERSION",
    "ToolConfig",
    "build_evaluation_plan",
    "merge_task_tool_config",
    "plan_fingerprint",
]
