# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Model-usage meter of an agent run, and the token limits of ``agent.budget_mode: limits``.

In ``limits`` mode (``src/tools/agent_time_budget.py``) an agent works until it decides to stop or
reaches a limit. The limits are the same for every agent and model: agent time, and model output::

    agent:
      template: claude_code
      model: <one model id>
      budget_mode: limits
      timeout_seconds: 28800        # agent time; default: the benchmark's standard limit
      token_budget:
        output_tokens: 3000000      # model output, reasoning included; default: the standard limit
        context_tokens: 400000000   # optional guardrail: input the model processed, cache reads and
                                    # writes included, summed over every request
        gpu_seconds: 3600           # optional guardrail: needs a gpu_sharing section (src/gpu_lease)
        gateway: true               # default; false switches the task's metering gateway off

The first limit reached ends the search, and the framework evaluates what is at the candidate paths.
``gpu_seconds`` is the exception: the lease broker stops the agent's GPU processes and refuses new
ones, and the agent goes on without the GPU.

Every run has a meter, whatever its mode: without limits it only counts, so that the record of a run
states what the agent used.

**Counting.** Providers report usage per model response. Three feeds reach the meter, most exact first.
They see the same responses, so their counts are not added up: the largest count stands, and a count
never goes back:

* ``gateway``: the evaluator-side model gateway (``src/model_gateway.py``) sees every request of the
  task, sub-agents and context compaction included, and refuses requests once a limit is reached. A
  launcher routes its CLI through it where the CLI takes a base URL; ``token_budget.gateway: false``
  turns the counting and refusing off (a launcher that needs a gateway to reach its provider then
  starts a forwarding-only one of its own);
* ``stream``: a launcher that reads per-response usage from its CLI's event stream;
* ``report``: the usage each launcher reports when a session ends (``report_agent_usage``). The limit is
  then checked only between sessions, and a session can overrun it; the record states the overrun.

**Units.** Tokens are counted as the provider reports them; reasoning tokens are output. The same text
is a different number of tokens for different models, so the standard limit is set well above what any
measured configuration uses and is not converted between tokenizers
(``docs/reference/benchmark-methodology.md``).

Provider-specific flags, stream parsing and gateway routes stay in ``agents/<name>/``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping
import uuid

logger = logging.getLogger(__name__)

SECTION = "token_budget"
KEYS = frozenset({"output_tokens", "context_tokens", "gpu_seconds", "gateway"})
LIMIT_NAMES = ("output_tokens", "context_tokens")
# The agent reads what is left from the file this variable names.
STATUS_ENV = "ARENA_AGENT_BUDGET"
STATUS_NAME = ".aka_agent_budget.json"
# How a provider's usage fields add up. ``cache_separate``: the input count excludes cache reads and
# writes, which are reported beside it (the Messages API). ``cache_included``: the input count includes
# cached tokens and the output count includes reasoning tokens (the Responses and chat-completions APIs).
CONVENTIONS = ("cache_separate", "cache_included")
FEEDS = ("gateway", "stream")

_ACTIVE: ContextVar["TokenMeter | None"] = ContextVar("aka_agent_token_meter", default=None)


def resolve_token_budget(agent_settings: Mapping[str, Any] | None, *,
                         standard_output_tokens: int | None = None) -> dict[str, Any] | None:
    """The validated ``agent.token_budget`` section, or ``None`` when the run has none.

    ``standard_output_tokens`` is the limit of a run that names none (``limits`` mode); with it the
    result is a policy even without a section.
    """
    section = (agent_settings or {}).get(SECTION)
    if section is None:
        if standard_output_tokens is None:
            return None
        section = {}
    if not isinstance(section, Mapping):
        raise ValueError(f"agent.{SECTION} must be a mapping")
    unknown = sorted(set(section) - KEYS)
    if unknown:
        raise ValueError(f"Unknown agent.{SECTION} key(s): {', '.join(map(str, unknown))}")
    policy: dict[str, Any] = {}
    for name in LIMIT_NAMES:
        value = section.get(name)
        if value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"agent.{SECTION}.{name} must be a positive integer")
        policy[name] = value
    if "output_tokens" not in policy and standard_output_tokens is not None:
        policy["output_tokens"] = standard_output_tokens
    seconds = section.get("gpu_seconds")
    if seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) \
                or seconds <= 0:
            raise ValueError(f"agent.{SECTION}.gpu_seconds must be a positive number")
        policy["gpu_seconds"] = float(seconds)
    value = section.get("gateway", True)
    if type(value) is not bool:
        raise ValueError(f"agent.{SECTION}.gateway must be true or false")
    policy["gateway"] = value
    return policy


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


class BudgetChanged(ValueError):
    """A resumed task was given other limits than it started with.

    That is an error of the run's configuration, not of the agent: the task runner lets it pass
    upward, so the task keeps the report and the completion state it had and can be resumed again
    with the limits it started with.
    """


def _limits_of(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    policy = policy or {}
    return {key: policy[key] for key in (*LIMIT_NAMES, "gpu_seconds") if policy.get(key) is not None}


def _check_saved(saved: Mapping[str, Any], policy: Mapping[str, Any], time_limit: float | None) -> Any:
    """Raise ``BudgetChanged`` unless the limits a task was saved with are these; return its saved time limit."""
    if saved.get("policy") != policy:
        raise BudgetChanged("Cannot change a task's budget mode or token budget on resume")
    saved_limit = saved.get("time_limit")
    # A record without a time limit was not written under this one either: the task did not start
    # with it, and what it has used was not counted against it.
    if time_limit is not None and (saved_limit is None or float(saved_limit) != float(time_limit)):
        raise BudgetChanged("Cannot change a task's time limit on resume")
    return saved_limit


class TokenMeter:
    """Counts one task's model usage, against its limits when it has any. Safe to feed from several threads.

    It also publishes the agent time of the run (``start_clock``), so that one status file tells the
    agent what is left of every limit.
    """

    def __init__(self, policy: Mapping[str, Any] | None = None, *, model: str | None = None,
                 status_path: Path | None = None, state_path: Path | None = None,
                 gpu_seconds: Callable[[], float | None] | None = None,
                 clock: Callable[[], float] = time.time, time_limit: float | None = None):
        self.policy = _limits_of(policy)
        policy = policy or {}
        self.model = model
        # Whether launchers may route their CLI through the model gateway (``token_budget.gateway``).
        self.use_gateway = bool(policy.get("gateway", True))
        self.status_path, self.state_path = status_path, state_path
        self._gpu_seconds, self._clock = gpu_seconds, clock
        self._lock = threading.Lock()
        # One writer at a time: a status or state file never goes back to an older count.
        self._publish_lock = threading.Lock()
        self._state_write_failed = False
        self._feeds = {name: {**_zero(), "responses": 0} for name in FEEDS}
        # What this invocation has been credited with so far: the count never goes back.
        self._credited = _zero()
        self._reports: list[dict[str, Any]] = []
        self._prior = _zero()
        # What the task's agent used in earlier invocations: a resumed task goes on from there.
        self.prior_gpu_seconds = 0.0
        self.prior_agent_seconds = 0.0
        # The agent-time limit of the task as the run configures it (``limits`` mode); ``time_limit``
        # is the one in force for this invocation, which a wall-time budget can make shorter.
        self.configured_time_limit = time_limit
        self.time_limit: float | None = None
        self._time_used: Callable[[], float] | None = None
        self._time_final: float | None = None
        self._time_high = 0.0
        self.finish_reason: str | None = None
        self.refused_requests = 0
        # The task's search over all of its invocations: why an earlier invocation's search ended,
        # and how many sessions the task has started and how many of them ended without a stop report.
        self.prior_finish_reason: str | None = None
        self.prior_sessions = 0
        self.prior_unreported_stops = 0
        self._searching = False
        if state_path is not None and Path(state_path).exists():
            # Resume never renews a budget: a resumed task goes on from what it has used.
            saved = json.loads(Path(state_path).read_text())
            saved_limit = _check_saved(saved, self.policy, time_limit)
            if time_limit is None:
                self.configured_time_limit = saved_limit
            self._prior = {name: float(saved["reported"][name]) for name in self._prior}
            self.prior_gpu_seconds = float(saved.get("gpu_seconds") or 0.0)
            self.prior_agent_seconds = float(saved.get("agent_seconds") or 0.0)
            search = saved.get("search") or {}
            self.prior_finish_reason = search.get("stop_reason")
            self.prior_sessions = int(search.get("sessions") or 0)
            self.prior_unreported_stops = int(search.get("unreported_stops") or 0)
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

    # -- agent time ------------------------------------------------------------------------------

    def start_clock(self, limit: float | None, used: Callable[[], float]) -> None:
        """Publish the run's agent time: ``used()`` is the seconds counted so far, earlier invocations included."""
        self.time_limit, self._time_used, self._time_final = limit, used, None
        self._publish()

    def agent_seconds(self) -> float | None:
        """Agent time counted so far, or ``None`` when no session loop has started the clock.

        It never goes back: where a source of credited time reports late, the time stands still
        until the count has caught up.
        """
        if self._time_final is not None:
            return self._time_final
        if self._time_used is None:
            return None
        try:
            value = max(0.0, float(self._time_used()))
        except Exception:  # noqa: BLE001 - a status line must not fail the agent
            return None
        with self._lock:
            self._time_high = max(self._time_high, value)
            return self._time_high

    # -- the search over the task's invocations --------------------------------------------------

    def note_search(self, *, sessions: int, unreported_stops: int) -> None:
        """Keep the task's session counts, earlier invocations included, so that a resumed task goes on from them.

        The first call also says that a search is running again: from then on an earlier
        invocation's reason for ending is no longer the task's.
        """
        with self._lock:
            self._searching = True
            self._sessions, self._unreported_stops = sessions, unreported_stops
        self._publish()

    def search_state(self) -> dict[str, Any]:
        """What a resumed task goes on from: the task's sessions so far and why its search ended, if it has."""
        with self._lock:
            reason = self.finish_reason or (None if self._searching else self.prior_finish_reason)
            if not self._searching:
                return {"stop_reason": reason, "sessions": self.prior_sessions,
                        "unreported_stops": self.prior_unreported_stops}
            return {"stop_reason": reason, "sessions": self._sessions, "unreported_stops": self._unreported_stops}

    # -- totals ----------------------------------------------------------------------------------

    def _reported_by_launchers(self) -> dict[str, float]:  # caller holds the lock
        if not self._reports:
            return _zero()
        from .agent_cost import summarize_invocations
        return classify(summarize_invocations(self._reports)["usage"] or {},
                        self._reports[-1]["usage_convention"])

    def _this_invocation(self) -> tuple[dict[str, float], str | None]:  # caller holds the lock
        gateway, stream = self._feeds["gateway"], self._feeds["stream"]
        reports = self._reported_by_launchers()
        # The feeds see the same responses, so their counts are not added up: the largest stands.
        # The gateway's count alone would take back what another feed had counted of responses that
        # did not pass through the gateway. Nor does the count go back when a launcher's reports sum
        # to less after a later one: a limit that was reached stays reached.
        for name in self._credited:
            self._credited[name] = max(self._credited[name], gateway[name], stream[name], reports[name])
        merged = dict(self._credited)
        if gateway["responses"]:
            return merged, "gateway"
        if stream["responses"]:
            return merged, "stream"
        return merged, "report" if self._reports else None

    def reported(self) -> dict[str, float]:
        """Provider tokens of the whole task, earlier invocations of a resumed task included."""
        with self._lock:
            current, _ = self._this_invocation()
            return {name: self._prior[name] + current[name] for name in current}

    def used(self) -> dict[str, int]:
        """What the limits are compared with: the provider's tokens, as whole numbers."""
        return {name: int(round(value)) for name, value in self.reported().items()}

    def remaining(self) -> dict[str, int]:
        used = self.used()
        return {name: max(0, self.policy[name] - used[name]) for name in used if name in self.policy}

    def stop_reason(self) -> str | None:
        """The token limit that is used up, the main one first; ``None`` while the agent may go on."""
        used = self.used()
        for name in LIMIT_NAMES:
            if name in self.policy and used[name] >= self.policy[name]:
                return name
        return None

    def stop_clock(self) -> None:
        """Freeze the agent time at what it is now; a later ``start_clock`` starts it again."""
        if self._time_final is None:
            self._time_final = self.agent_seconds()

    def finish(self, reason: str) -> None:
        """Record why the search ended and freeze the agent time; the first reason given is kept."""
        self.stop_clock()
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
        """What the agent may read: every limit, its use and what is left."""
        used, remaining = self.used(), self.remaining()
        status: dict[str, Any] = {}
        seconds = self.agent_seconds()
        if seconds is not None:
            status["time_seconds"] = {
                "limit": self.time_limit, "used": round(seconds, 1),
                "remaining": None if self.time_limit is None else max(0.0, round(self.time_limit - seconds, 1))}
        for name in LIMIT_NAMES:
            status[name] = {"limit": self.policy.get(name), "used": used[name], "remaining": remaining.get(name)}
        if "gpu_seconds" in self.policy:
            gpu_used = self._gpu_used()
            status["gpu_seconds"] = {
                "limit": self.policy["gpu_seconds"], "used": gpu_used,
                "remaining": None if gpu_used is None else max(0.0, round(self.policy["gpu_seconds"] - gpu_used, 1))}
        status["exhausted"] = self.stop_reason()
        status["updated_epoch"] = round(self._clock(), 1)
        return status

    def snapshot(self) -> dict[str, Any]:
        """What the run has used at this moment: the coordinates of a point on its score-vs-budget curve."""
        used, seconds = self.used(), self.agent_seconds()
        return {"agent_seconds": None if seconds is None else round(seconds, 1), **used}

    def record(self) -> dict[str, Any]:
        """The evidence kept with the task result."""
        with self._lock:
            credited, feed = self._this_invocation()
            responses = {name: self._feeds[name]["responses"] for name in FEEDS}
            reports, refused = len(self._reports), self.refused_requests
            # Tokens another feed counted that the gateway did not: responses that did not pass through it.
            beyond = {name: int(round(credited[name] - self._feeds["gateway"][name])) for name in credited}
        used = self.used()
        record = {
            "limits": dict(self.policy), "used": used,
            "gpu_seconds_used": self._gpu_used(), "model": self.model, "feed": feed,
            # Where the limit can act: per request, per response, or only between sessions.
            "enforcement": {"gateway": "request", "stream": "response", "report": "session"}.get(feed),
            "responses": responses, "session_reports": reports, "refused_requests": refused,
            "overrun": {name: max(0, used[name] - self.policy[name]) for name in used if name in self.policy},
        }
        if feed == "gateway" and any(value > 0 for value in beyond.values()):
            record["beyond_gateway"] = {name: max(0, value) for name, value in beyond.items()}
        return record

    def publish(self) -> None:
        """Refresh the status file: the agent time moves on between model responses."""
        self._publish()

    def _state(self) -> dict[str, Any]:
        """What a resumed task reads back; see ``__init__``."""
        return {"policy": self.policy, "reported": self.reported(),
                "gpu_seconds": max(self.prior_gpu_seconds, self._gpu_used() or 0.0),
                "agent_seconds": max(self.prior_agent_seconds, self.agent_seconds() or 0.0),
                "time_limit": self.configured_time_limit, "search": self.search_state()}

    def _publish(self) -> None:
        # Each payload is computed and written under one lock: the feeds call this from several
        # threads, and a writer that computed its payload earlier must not replace a later one.
        with self._publish_lock:
            for path, payload in ((self.status_path, self.status), (self.state_path, self._state)):
                if path is None:
                    continue
                try:
                    _replace_file(Path(path), json.dumps(payload(), indent=1, sort_keys=True) + "\n")
                except OSError as exc:
                    # The count is in memory: a file that cannot be written must not fail the agent.
                    # The status file is the agent's to break. The state file is the framework's own,
                    # and a resumed task reads it back: say once that it is not being kept.
                    if path is self.state_path and not self._state_write_failed:
                        self._state_write_failed = True
                        logger.warning("The budget state of the task cannot be written to %s (%s): "
                                       "a resumed task would go on from an earlier state", path, exc)


def _replace_file(path: Path, text: str) -> None:
    """Put ``text`` at ``path`` as a new file, never through what is there.

    The status file lies in the agent's workspace. Its text goes into a new file with a name nobody
    can have prepared (created exclusively, no link followed), which is then renamed over the path:
    a link at the path is replaced, not written through, and a pipe planted at a predictable
    temporary name cannot hold the writer, which holds the publishing lock.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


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
    """Called for every launcher usage report; a no-op outside a metered task."""
    meter = _ACTIVE.get()
    if meter is not None:
        meter.observe_report(report)


def check_resumed_limits(agent_settings: Mapping[str, Any] | None, *, state_directory: Path,
                         standard_output_tokens: int | None = None, time_limit: float | None = None) -> None:
    """Raise ``BudgetChanged`` when the task has saved limits and these settings give it others.

    The check that opening the meter makes, without opening it: for the task runner, before the
    run's wall-time budget or anything else can end the launch and send the task to its final
    evaluation under limits it did not start with.
    """
    path = Path(state_directory) / "agent_token_budget.json"
    if not path.exists():
        return
    policy = resolve_token_budget(agent_settings or {}, standard_output_tokens=standard_output_tokens)
    _check_saved(json.loads(path.read_text()), _limits_of(policy), time_limit)


def open_meter(agent_settings: Mapping[str, Any] | None, *, workspace: Path, state_directory: Path,
               gpu_seconds: Callable[[], float | None] | None = None,
               standard_output_tokens: int | None = None, time_limit: float | None = None) -> TokenMeter:
    """The meter of one task launch. It has limits only where the run's settings, or the standard, give them.

    ``time_limit`` is the task's agent-time limit in ``limits`` mode: like the token limits it is kept
    with the task, and a resumed task cannot change it.
    """
    settings = agent_settings or {}
    policy = resolve_token_budget(settings, standard_output_tokens=standard_output_tokens)
    return TokenMeter(policy, model=settings.get("model"),
                      status_path=Path(workspace) / STATUS_NAME,
                      state_path=Path(state_directory) / "agent_token_budget.json", gpu_seconds=gpu_seconds,
                      time_limit=time_limit)
