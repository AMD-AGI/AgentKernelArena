# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Token budgets for CLI agents: ``agent.budget_mode: tokens``.

A wall-clock budget gives a model that generates quickly more attempts than a slow one. A token budget
gives every agent the same amount of model output instead::

    agent:
      template: claude_code
      model: <one model id>
      budget_mode: tokens
      timeout_seconds: 21600        # the time guardrail; time queued for a shared GPU is not counted
      token_budget:
        output_tokens: 400000       # the budget: model output, reasoning included
        context_tokens: 40000000    # optional guardrail: input the model processed, cache reads and
                                    # writes included, summed over every request
        gpu_seconds: 3600           # optional guardrail: needs a gpu_sharing section (src/gpu_lease)
        gateway: true               # default; false keeps the CLI talking to its provider directly

The first limit reached ends the search, and the framework evaluates what is at the candidate paths, as
it does when a ``time`` budget runs out. ``gpu_seconds`` is the exception: the lease broker stops the
agent's GPU processes and refuses new ones, and the agent goes on without the GPU.

**Counting.** Providers report usage per model response. Three feeds reach the meter, most exact first;
a later one is used only where an earlier one saw nothing:

* ``gateway``: the evaluator-side model gateway (``src/model_gateway.py``) sees every request of the
  task, sub-agents and context compaction included, and refuses requests once a limit is reached. A
  launcher routes its CLI through it where the CLI takes a base URL; ``token_budget.gateway: false``
  turns that off;
* ``stream``: a launcher that reads per-response usage from its CLI's event stream;
* ``report``: the usage each launcher reports when a session ends (``report_agent_usage``). The limit is
  then checked only between sessions, and a session can overrun it; the record states the overrun.

**Normalization.** The same text is a different number of tokens for different models. Limits are in
reference tokens: reported tokens times the model's factor from ``tokenizer_calibration.json``. That
table ships empty: no factor has been measured yet. A model without a factor is refused unless the
run sets ``token_budget.uncalibrated: true``, which counts reported tokens as they are and says so in
the record. Reasoning tokens are counted as output with the same factor, since their text is not shown.

Provider-specific flags, stream parsing and gateway routes stay in ``agents/<name>/``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping

MODE = "tokens"
SECTION = "token_budget"
KEYS = frozenset({"output_tokens", "context_tokens", "gpu_seconds", "uncalibrated", "gateway"})
CALIBRATION_FILE = Path(__file__).with_name("tokenizer_calibration.json")
# The agent reads what is left from the file this variable names.
STATUS_ENV = "ARENA_AGENT_BUDGET"
STATUS_NAME = ".aka_agent_budget.json"
# How a provider's usage fields add up. ``cache_separate``: the input count excludes cache reads and
# writes, which are reported beside it (the Messages API). ``cache_included``: the input count includes
# cached tokens and the output count includes reasoning tokens (the Responses and chat-completions APIs).
CONVENTIONS = ("cache_separate", "cache_included")
FEEDS = ("gateway", "stream")
# A continuation needs room for at least one measure-and-fix cycle.
MIN_RESUME_OUTPUT_TOKENS = 2000

_ACTIVE: ContextVar["TokenMeter | None"] = ContextVar("aka_agent_token_meter", default=None)


def resolve_token_budget(agent_settings: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The validated ``agent.token_budget`` section, or ``None`` when the run has none."""
    section = (agent_settings or {}).get(SECTION)
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise ValueError(f"agent.{SECTION} must be a mapping")
    unknown = sorted(set(section) - KEYS)
    if unknown:
        raise ValueError(f"Unknown agent.{SECTION} key(s): {', '.join(map(str, unknown))}")
    policy: dict[str, Any] = {}
    for name in ("output_tokens", "context_tokens"):
        value = section.get(name)
        if value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"agent.{SECTION}.{name} must be a positive integer")
        policy[name] = value
    if "output_tokens" not in policy:
        raise ValueError(f"agent.{SECTION}.output_tokens is required")
    seconds = section.get("gpu_seconds")
    if seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) \
                or seconds <= 0:
            raise ValueError(f"agent.{SECTION}.gpu_seconds must be a positive number")
        policy["gpu_seconds"] = float(seconds)
    for name, default in (("uncalibrated", False), ("gateway", True)):
        value = section.get(name, default)
        if type(value) is not bool:
            raise ValueError(f"agent.{SECTION}.{name} must be true or false")
        policy[name] = value
    return policy


def load_calibration(path: Path = CALIBRATION_FILE) -> dict[str, Any]:
    table = json.loads(Path(path).read_text())
    models = table.get("models")
    if not isinstance(table.get("version"), str) or not isinstance(models, dict):
        raise ValueError(f"{path} must hold a version and a models mapping")
    for prefix, factor in models.items():
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0.2 <= factor <= 5:
            raise ValueError(f"{path}: the factor of {prefix!r} must be a number between 0.2 and 5")
    return table


def calibration_factor(model: str | None, table: Mapping[str, Any]) -> float | None:
    """The factor of the longest model-id prefix in the table, or ``None``."""
    if not model:
        return None
    matches = [prefix for prefix in table["models"] if model.startswith(prefix)]
    return float(table["models"][max(matches, key=len)]) if matches else None


def resolve_calibration(policy: Mapping[str, Any], model: str | None,
                        table: Mapping[str, Any] | None = None) -> tuple[float, str | None]:
    """``(factor, table version)`` for this run; ``(1.0, None)`` only when the run accepts raw tokens."""
    if policy.get("uncalibrated"):
        return 1.0, None
    if not model:
        raise ValueError("agent.budget_mode 'tokens' needs agent.model: the tokenizer factor is per model")
    table = load_calibration() if table is None else table
    factor = calibration_factor(model, table)
    if factor is None:
        raise ValueError(
            f"No tokenizer factor for model {model!r} in {CALIBRATION_FILE.name} (version {table['version']}). "
            f"Set agent.{SECTION}.uncalibrated: true to count the provider's own tokens.")
    return factor, table["version"]


def classify(usage: Mapping[str, Any], convention: str) -> dict[str, float]:
    """Context and output tokens of one usage mapping, in the provider's own tokens."""
    if convention not in CONVENTIONS:
        raise ValueError(f"usage convention must be one of {CONVENTIONS}, not {convention!r}")

    def count(*names: str) -> float:
        total = 0.0
        for name in names:
            value = usage.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
                total += value
        return total

    if convention == "cache_separate":
        context = count("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        return {"context_tokens": context, "output_tokens": count("output_tokens")}
    return {"context_tokens": count("input_tokens") or count("prompt_tokens"),
            "output_tokens": count("output_tokens") or count("completion_tokens")}


def _zero() -> dict[str, float]:
    return {"context_tokens": 0.0, "output_tokens": 0.0}


class TokenMeter:
    """Counts one task's model usage against its token budget. Safe to feed from several threads."""

    def __init__(self, policy: Mapping[str, Any], *, model: str | None = None, factor: float = 1.0,
                 calibration: str | None = None, status_path: Path | None = None,
                 state_path: Path | None = None, gpu_seconds: Callable[[], float | None] | None = None,
                 clock: Callable[[], float] = time.time):
        self.policy = {key: policy[key] for key in ("output_tokens", "context_tokens", "gpu_seconds")
                       if policy.get(key) is not None}
        self.model, self.factor, self.calibration = model, float(factor), calibration
        # Whether launchers may route their CLI through the model gateway (``token_budget.gateway``).
        self.use_gateway = bool(policy.get("gateway", True))
        self.status_path, self.state_path = status_path, state_path
        self._gpu_seconds, self._clock = gpu_seconds, clock
        self._lock = threading.Lock()
        self._feeds = {name: {**_zero(), "responses": 0} for name in FEEDS}
        self._reports: list[dict[str, Any]] = []
        self._prior = _zero()
        # GPU seconds the task's agent used in earlier invocations; the lease broker starts from them.
        self.prior_gpu_seconds = 0.0
        self.finish_reason: str | None = None
        self.refused_requests = 0
        if state_path is not None and Path(state_path).exists():
            # Resume never renews a budget: a resumed task goes on from what it has used.
            saved = json.loads(Path(state_path).read_text())
            if saved.get("policy") != self.policy or saved.get("factor") != self.factor:
                raise ValueError("Cannot change a task's token budget on resume")
            self._prior = {name: float(saved["reported"][name]) for name in self._prior}
            self.prior_gpu_seconds = float(saved.get("gpu_seconds") or 0.0)
        self._publish()

    # -- feeds -----------------------------------------------------------------------------------

    def observe(self, usage: Mapping[str, Any], *, convention: str, source: str) -> None:
        """Add the usage of one model response seen by ``source`` (``gateway`` or ``stream``)."""
        if source not in FEEDS:
            raise ValueError(f"usage source must be one of {FEEDS}, not {source!r}")
        counted = classify(usage, convention)
        with self._lock:
            feed = self._feeds[source]
            for name, value in counted.items():
                feed[name] += value
            feed["responses"] += 1
        self._publish()

    def observe_report(self, report: Mapping[str, Any]) -> None:
        """Take a launcher's end-of-session report (``agent_cost.normalize_report``)."""
        if report.get("usage_convention") in CONVENTIONS and report.get("usage"):
            with self._lock:
                self._reports.append(dict(report))
            self._publish()

    def refused(self) -> None:
        with self._lock:
            self.refused_requests += 1

    # -- totals ----------------------------------------------------------------------------------

    def _reported_by_launchers(self) -> dict[str, float]:  # caller holds the lock
        if not self._reports:
            return _zero()
        from .agent_cost import summarize_invocations
        return classify(summarize_invocations(self._reports)["usage"] or {},
                        self._reports[-1]["usage_convention"])

    def _this_invocation(self) -> tuple[dict[str, float], str | None]:  # caller holds the lock
        gateway, stream = self._feeds["gateway"], self._feeds["stream"]
        if gateway["responses"]:
            return {name: gateway[name] for name in _zero()}, "gateway"
        reports = self._reported_by_launchers()
        merged = {name: max(stream[name], reports[name]) for name in _zero()}
        if stream["responses"]:
            return merged, "stream"
        return merged, "report" if self._reports else None

    def reported(self) -> dict[str, float]:
        """Provider tokens of the whole task, earlier invocations of a resumed task included."""
        with self._lock:
            current, _ = self._this_invocation()
            return {name: self._prior[name] + current[name] for name in current}

    def used(self) -> dict[str, int]:
        """Reference tokens: what the limits are compared with."""
        return {name: int(round(value * self.factor)) for name, value in self.reported().items()}

    def remaining(self) -> dict[str, int]:
        used = self.used()
        return {name: max(0, self.policy[name] - used[name]) for name in used if name in self.policy}

    def stop_reason(self) -> str | None:
        """The token limit that is used up, the main budget first; ``None`` while the agent may go on."""
        used = self.used()
        for name in ("output_tokens", "context_tokens"):
            if name in self.policy and used[name] >= self.policy[name]:
                return name
        return None

    def can_resume(self) -> bool:
        return self.stop_reason() is None and self.remaining()["output_tokens"] >= MIN_RESUME_OUTPUT_TOKENS

    def finish(self, reason: str) -> None:
        self.finish_reason = self.finish_reason or reason
        self._publish()

    # -- what others read ------------------------------------------------------------------------

    def _gpu_used(self) -> float | None:
        if self._gpu_seconds is None:
            return None
        try:
            value = self._gpu_seconds()
        except Exception:  # noqa: BLE001 - a status line must not fail the agent
            return None
        return None if value is None else round(float(value), 1)

    def status(self) -> dict[str, Any]:
        """What the agent may read: limits, use and what is left, in reference tokens."""
        used, remaining = self.used(), self.remaining()
        status: dict[str, Any] = {
            name: {"limit": self.policy[name], "used": used[name], "remaining": remaining[name]}
            for name in ("output_tokens", "context_tokens") if name in self.policy}
        if "gpu_seconds" in self.policy:
            gpu_used = self._gpu_used()
            status["gpu_seconds"] = {
                "limit": self.policy["gpu_seconds"], "used": gpu_used,
                "remaining": None if gpu_used is None else max(0.0, round(self.policy["gpu_seconds"] - gpu_used, 1))}
        status["exhausted"] = self.stop_reason()
        status["updated_epoch"] = round(self._clock(), 1)
        return status

    def record(self) -> dict[str, Any]:
        """The evidence kept with the task result."""
        with self._lock:
            _, feed = self._this_invocation()
            responses = {name: self._feeds[name]["responses"] for name in FEEDS}
            reports, refused = len(self._reports), self.refused_requests
        used, reported = self.used(), self.reported()
        return {
            "mode": MODE, "limits": dict(self.policy), "used": used,
            "reported": {name: int(value) if float(value).is_integer() else value for name, value in reported.items()},
            "gpu_seconds_used": self._gpu_used(), "model": self.model, "tokenizer_factor": self.factor,
            "calibration": self.calibration, "feed": feed,
            # Where the limit can act: per request, per response, or only between sessions.
            "enforcement": {"gateway": "request", "stream": "response", "report": "session"}.get(feed),
            "responses": responses, "session_reports": reports, "refused_requests": refused,
            "stop_reason": self.finish_reason or self.stop_reason(),
            "overrun": {name: max(0, used[name] - self.policy[name]) for name in used if name in self.policy},
        }

    def _publish(self) -> None:
        for path, payload in ((self.status_path, self.status),
                              (self.state_path, lambda: {
                                  "policy": self.policy, "factor": self.factor, "reported": self.reported(),
                                  "gpu_seconds": max(self.prior_gpu_seconds, self._gpu_used() or 0.0)})):
            if path is None:
                continue
            try:
                temporary = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")
                temporary.write_text(json.dumps(payload(), indent=1, sort_keys=True) + "\n")
                os.replace(temporary, path)
            except OSError:
                pass  # the count is in memory; a status file must not fail the agent


def active() -> TokenMeter | None:
    return _ACTIVE.get()


@contextmanager
def metering(meter: TokenMeter | None) -> Iterator[TokenMeter | None]:
    """Make ``meter`` the one launchers, usage reports and the gateway feed inside this block."""
    if meter is None:
        yield None
        return
    token = _ACTIVE.set(meter)
    try:
        yield meter
    finally:
        _ACTIVE.reset(token)


def observe_report(report: Mapping[str, Any]) -> None:
    """Called for every launcher usage report; a no-op outside a token-budget task."""
    meter = _ACTIVE.get()
    if meter is not None:
        meter.observe_report(report)


def open_meter(agent_settings: Mapping[str, Any] | None, *, workspace: Path, state_directory: Path,
               gpu_seconds: Callable[[], float | None] | None = None) -> TokenMeter | None:
    """The meter of one task launch, or ``None`` when the run does not budget tokens."""
    settings = agent_settings or {}
    if settings.get("budget_mode") != MODE:
        return None
    policy = resolve_token_budget(settings)
    if policy is None:
        raise ValueError(f"agent.budget_mode 'tokens' needs an agent.{SECTION} section")
    factor, version = resolve_calibration(policy, settings.get("model"))
    return TokenMeter(policy, model=settings.get("model"), factor=factor, calibration=version,
                      status_path=Path(workspace) / STATUS_NAME,
                      state_path=Path(state_directory) / "agent_token_budget.json", gpu_seconds=gpu_seconds)
