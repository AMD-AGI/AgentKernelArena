# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Shared budget runtime for CLI agents.

``agent.budget_mode`` selects what bounds a CLI agent's search:

* ``iterations`` (default): one session asked for up to ``max_iterations``
  versions; ``timeout_seconds`` is only its hard cap.
* ``limits``: no iteration count. The agent works until it ends its session,
  which ends the run, or until a limit is reached: agent time
  (``agent.timeout_seconds``) or model output (``agent.token_budget``,
  ``src/tools/agent_token_budget.py``). A run that names no limit gets the
  benchmark's standard ones (``STANDARD_*`` below), which are the same for every
  agent and model.

**Agent time** is the wall-clock time of the agent phase minus time that is not
the agent's: time in which its commands queued for a GPU the run shares between
agents (``src/gpu_lease``) and no model response was being generated for it
(``QueueCredit``), and the framework's own pause before it continues an
interrupted session. Time a CLI loses to failed and rate-limited model requests
is counted, for every agent: the framework sees it only for the CLIs routed
through its model gateway (``src/model_gateway.py``, which reports it), and a
credit that only some agents can get would give them a longer clock. The
framework's setup, baseline measurements and final evaluation are outside the
agent phase. A run with a wall-time budget (the run-level ``budget`` section, which whole-model
tasks need) keeps both: the agent-time limit counts as above, and no session runs past the wall-time
deadline of the search (``wall_time_limit``).

**Who ends the run.** A session that ends normally with the agent's stop report
(``STOP_REPORT_ENV``) written is the agent's decision to stop, and it is final:
the session is not resumed. A session that ends normally without the report is
not taken as that decision (a model that announces its next step and makes no
tool call ends its turn the same way): the launcher continues the same provider
session and asks the agent to go on or to write the report, until
``MAX_UNREPORTED_STOPS`` sessions of the run have ended that way. A session that
ends in an error (a non-zero exit or a failed result, for example a model API
failure) is not the agent's decision either: it is continued with what is left
of the limits, until ``MAX_FAILED_SESSIONS`` sessions in a row have ended in an
error. Only a report written in the session that ended counts: one left by a
session that failed afterwards is removed before that session is continued.
Why the run ended is recorded as one of ``STOP_REASONS``; the agent's own reason
is read from its stop report.

**A resumed task** (``--resume-run``) goes on from what the task has used: its
agent time, its tokens and its count of sessions. A search that ended, by the
agent's decision or at a limit (``FINAL_STOP_REASONS``), is not started again:
the resumed task goes straight to its final evaluation. A search that ended in
``agent_error`` is neither, and the resumed task continues it with what is left.

Provider-specific resume flags and output parsing stay in ``agents/<name>/``.
Prompt text lives in ``src/prompts/agent_budget.py``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import shutil
import stat
import subprocess
import threading
import time
from typing import Any, Callable, Iterator, Mapping

from src import model_gateway
from src.prompts.agent_budget import (STOP_CATEGORIES, interrupted_session_continuation, limits_guidance,
                                      unreported_stop_continuation)
from src.tools import agent_token_budget as token_budget

OPEN_MODE = "limits"
BUDGET_MODES = ("iterations", OPEN_MODE)
DEFAULT_BUDGET_MODE = "iterations"
# Agents whose launchers can continue an interrupted session. Other agents reject ``limits``.
LIMITS_AGENTS = frozenset({"claude_code", "codex", "cursor", "deepseek_harness", "qwen_code"})
# The benchmark's limits for kernel tasks in ``limits`` mode: one value for every agent and model.
# Whole-model (e2e) tasks set their own wall time with the run-level ``budget`` section.
STANDARD_TIMEOUT_SECONDS = 8 * 3600
# The output-token limit is a safety limit, not a budget that is meant to bind: it stops a run that
# generates without end (a loop, sub-agents multiplying) and leaves every ordinary run alone. In the
# pilot that fixed these limits (128 runs: 16 agent and model configurations on 8 hard kernel tasks,
# 8 h of agent time each) the largest run produced about 2.3 M output tokens, the 95th percentile was
# about 1.6 M, and no run was near the limit: 5 M is twice the largest run, rounded up. It is one
# number for every agent and model, in each provider's own tokens.
STANDARD_OUTPUT_TOKENS: int | None = 5_000_000
# Why a run's search ended. ``agent_stopped``: the agent ended its session. The limits end it by
# stopping the session. ``agent_error``: the CLI failed and could not be continued.
STOP_REASONS = ("agent_stopped", "time_limit", "output_token_limit", "context_token_limit", "agent_error")
_LIMIT_REASONS = {"output_tokens": "output_token_limit", "context_tokens": "context_token_limit"}
# A search that ended for one of these reasons is over for good: a resumed task does not start it
# again. ``agent_error`` is not the agent's decision and not a limit, so it is not among them.
FINAL_STOP_REASONS = frozenset(STOP_REASONS) - {"agent_error"}
# The agent writes its own reason for stopping to the file this variable names.
STOP_REPORT_ENV = "ARENA_STOP_REPORT"
STOP_REPORT_NAME = ".aka_stop_report.txt"
# The report is the agent's file: no more than this much of it is read.
STOP_REPORT_BYTES = 16384
# Set for the agent when the task's evaluator records the agent's own runs (``src/tools/agent_eval_journal.py``).
EVAL_JOURNAL_ENV = "ARENA_EVAL_JOURNAL"
# How often a waiting launcher looks at the meter.
METER_POLL_SECONDS = 1.0
# How often the queue credit looks at whether a model response is being generated.
QUEUE_SAMPLE_SECONDS = 0.5
# Do not continue an interrupted session with too little time for a measure/verify cycle.
MIN_RESUME_SECONDS = 600
# Bound on sessions per task.
MAX_SESSIONS = 20
# The run gives up when this many sessions in a row have ended in an error: a failure that is still
# there after the pauses below, twelve and a half minutes together (a login that expired, a context
# that no longer fits), is not going away. A provider's rate-limit or overload period, which ends
# sessions within seconds of each other, usually is over by then.
MAX_FAILED_SESSIONS = 6
# A session that ran this long before it failed starts the count of failures in a row again.
SETTLED_SESSION_SECONDS = 300
# A session that ends normally without the agent's stop report is continued: the agent is asked to
# go on or to write the report. The end is accepted when this many sessions of the run have ended
# that way: an agent that was asked twice and still gives no reason is not going to, and asking
# again and again would push an agent on that has decided to stop.
MAX_UNREPORTED_STOPS = 3
# The pause before an interrupted session is continued doubles from the first value up to the second.
RETRY_PAUSE_SECONDS = 30
MAX_RETRY_PAUSE_SECONDS = 300


# Sources of seconds that are not the agent's, such as the time its commands queued for a shared
# GPU. The worker installs them for the length of the agent phase; without one the credit is zero
# and every timeout below is the plain wall-clock one.
_wait_sources: tuple[Callable[[], float], ...] = ()
# What tells that a model response is being generated for the agent, by name: the model gateway for
# the CLIs routed through it, a launcher's own reading of its CLI for the others.
_generation_signals: dict[str, Callable[[], bool]] = {}
_signals_lock = threading.Lock()
# The wall-clock seconds left for the search of a run with a wall-time budget; ``None`` without one.
_wall_seconds_left: Callable[[], float] | None = None

_RUN: ContextVar["dict[str, Any] | None"] = ContextVar("aka_agent_run_record", default=None)


@contextmanager
def crediting(*sources: Callable[[], float] | None) -> Iterator[None]:
    """Do not count the seconds the ``sources`` report against agent timeouts inside this block."""
    global _wait_sources
    previous, _wait_sources = _wait_sources, tuple(source for source in sources if source is not None)
    try:
        yield
    finally:
        _wait_sources = previous


@contextmanager
def wall_time_limit(seconds: float | None, *, clock: Callable[[], float] = time.monotonic) -> Iterator[None]:
    """Inside this block no agent session runs longer than ``seconds`` of wall-clock time from now.

    The agent-time limit does not count credited time, so on its own it can let a session run past
    a wall-clock deadline. A run with a wall-time budget installs the time left for its search here;
    ``None`` installs nothing.
    """
    global _wall_seconds_left
    previous = _wall_seconds_left
    if seconds is not None:
        deadline = clock() + seconds
        _wall_seconds_left = lambda: deadline - clock()
    try:
        yield
    finally:
        _wall_seconds_left = previous


def wall_seconds_left() -> float | None:
    """Wall-clock seconds left for the search, or ``None`` when the run has no wall-time budget."""
    source = _wall_seconds_left
    return None if source is None else source()


def wait_credit() -> float:
    """Seconds reported so far; never raises, and never goes down within one source."""
    total = 0.0
    for source in _wait_sources:
        try:
            total += max(0.0, float(source()))
        except Exception:  # noqa: BLE001 - a broken source must not change the agent's timeout handling
            pass
    return total


@contextmanager
def generation_signal(name: str, source: Callable[[], bool]) -> Iterator[None]:
    """Inside this block ``source()`` tells whether a model response is being generated for the agent.

    A CLI that starts a command in the background goes on working while that command queues for the
    GPU. ``QueueCredit`` asks every installed signal, and does not credit queue time in which one of
    them says yes.
    """
    with _signals_lock:
        previous = _generation_signals.get(name)
        _generation_signals[name] = source
    try:
        yield
    finally:
        with _signals_lock:
            if previous is None:
                _generation_signals.pop(name, None)
            else:
                _generation_signals[name] = previous


def generating_signals() -> list[str]:
    """Names of the installed signals that say a model response is being generated right now."""
    with _signals_lock:
        signals = list(_generation_signals.items())
    active = []
    for name, source in signals:
        try:
            if source():
                active.append(name)
        except Exception:  # noqa: BLE001 - a broken signal must not change the agent's timeout handling
            pass
    return active


class QueueCredit:
    """The part of the agent's GPU-queue time that is not counted against its time limit.

    ``pending_seconds()`` is the time, so far, in which at least one command of the agent waited for
    the shared GPU. An agent that can only wait gets that time back. An agent whose CLI started the
    command in the background is not waiting: its model goes on generating, and that time is the
    agent's like any other. So each sample adds the queue time since the last one to ``seconds()``
    only if no generation signal (``generation_signal``) said yes at either end of it; the rest is
    kept apart as counted. Without any signal all queue time is credited, and ``record()`` says so.
    """

    def __init__(self, pending_seconds: Callable[[], float], *, interval: float = QUEUE_SAMPLE_SECONDS):
        self._pending, self._interval = pending_seconds, interval
        self._lock = threading.Lock()
        self._seen: float | None = None
        self._credited = self._counted = 0.0
        self._was_generating = False
        self._signals: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "QueueCredit":
        self.sample()
        self._thread = threading.Thread(target=self._run, name="aka-queue-credit", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.sample()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def sample(self) -> None:
        """Attribute the queue time since the last sample."""
        active = generating_signals()
        try:
            pending = max(0.0, float(self._pending()))
        except Exception:  # noqa: BLE001 - a broker that cannot answer credits nothing for now
            return
        with self._lock:
            self._signals.update(active)
            generating = bool(active)
            if self._seen is not None and pending > self._seen:
                if generating or self._was_generating:
                    self._counted += pending - self._seen
                else:
                    self._credited += pending - self._seen
            # Queue time from before the first sample is not this object's to attribute.
            self._seen = pending if self._seen is None else max(self._seen, pending)
            self._was_generating = generating

    def seconds(self) -> float:
        """Queue seconds credited so far: a wait source for ``crediting``."""
        with self._lock:
            return self._credited

    def record(self) -> dict[str, Any]:
        """``credited_s`` is not counted as agent time; ``counted_s`` is queue time in which a model
        response was being generated. ``signals`` are the signals that reported a response at least once."""
        with self._lock:
            return {"queued_s": round(self._credited + self._counted, 1), "credited_s": round(self._credited, 1),
                    "counted_s": round(self._counted, 1), "signals": sorted(self._signals)}


@contextmanager
def recording() -> Iterator[dict[str, Any]]:
    """Collect what the session loop of one agent launch records: its sessions and why the search ended."""
    record: dict[str, Any] = {"mode": None, "stop_reason": None, "sessions": [], "paused_seconds": 0.0,
                              "unreported_stops": 0, "stop_report_stale": False}
    token = _RUN.set(record)
    try:
        yield record
    finally:
        _RUN.reset(token)


def wait_for_process(process: subprocess.Popen, timeout: float, *,
                     clock: Callable[[], float] = time.monotonic) -> int:
    """``process.wait(timeout)`` that does not count credited time and watches the token limits.

    Raises ``subprocess.TimeoutExpired`` like ``wait``; the caller stops the process.
    """
    meter = token_budget.active()
    if not _wait_sources and meter is None and _wall_seconds_left is None:
        return process.wait(timeout=timeout)
    started, credit_at_start = clock(), wait_credit()
    while True:
        if meter is not None and meter.stop_reason():
            # A token limit is reached: the caller stops the process as at a deadline.
            logging.getLogger(__name__).info("Token limit: %s used up; stopping the agent session",
                                             meter.stop_reason())
            raise subprocess.TimeoutExpired(process.args, timeout)
        remaining = timeout + (wait_credit() - credit_at_start) - (clock() - started)
        wall = wall_seconds_left()
        if wall is not None:
            # Credited time moves the agent's deadline out, never the run's wall-time one.
            remaining = min(remaining, wall)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        try:
            return process.wait(timeout=min(remaining, METER_POLL_SECONDS))
        except subprocess.TimeoutExpired:
            continue


def resolve_budget_mode(agent_settings: Mapping[str, Any] | None) -> str:
    """Return the validated mode; only a missing or null value means the default."""
    if agent_settings is None:
        return DEFAULT_BUDGET_MODE
    if not isinstance(agent_settings, Mapping):
        raise ValueError("agent must be a mapping")
    mode = agent_settings.get("budget_mode")
    if mode is None:
        return DEFAULT_BUDGET_MODE
    if not isinstance(mode, str) or mode not in BUDGET_MODES:
        hint = f" ({mode!r} was replaced by {OPEN_MODE!r})" if mode in ("time", "tokens") else ""
        raise ValueError(f"agent.budget_mode must be one of {list(BUDGET_MODES)}, got {mode!r}{hint}")
    return mode


def validate_run_budget_mode(agent_template: str, agent_settings: Mapping[str, Any] | None) -> str:
    """Fail fast at run start instead of failing every task's agent launch."""
    mode = resolve_budget_mode(agent_settings)
    if mode == OPEN_MODE and agent_template not in LIMITS_AGENTS:
        raise ValueError(
            f"agent.budget_mode {mode!r} is not supported by agent {agent_template!r}; "
            f"supported agents: {sorted(LIMITS_AGENTS)}"
        )
    if token_budget.resolve_token_budget(agent_settings) is not None and mode != OPEN_MODE:
        raise ValueError(f"agent.{token_budget.SECTION} needs agent.budget_mode: {OPEN_MODE}")
    limit = (agent_settings or {}).get("timeout_seconds")
    if mode == OPEN_MODE and limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        # The agent-time limit of every task of the run; a task would fail on it after its baseline ran.
        raise ValueError(f"agent.timeout_seconds must be a positive integer, not {limit!r}")
    return mode


def with_standard_limits(agent_settings: Mapping[str, Any] | None) -> dict[str, Any]:
    """The run's agent settings, with the standard time limit where a ``limits`` run names none.

    A template's own ``timeout_seconds`` is the hard cap of an ``iterations`` session, not a limit
    that every agent shares, so it does not apply here.
    """
    settings = dict(agent_settings or {})
    if resolve_budget_mode(settings) == OPEN_MODE and settings.get("timeout_seconds") is None:
        settings["timeout_seconds"] = STANDARD_TIMEOUT_SECONDS
    return settings


def standard_output_tokens(agent_settings: Mapping[str, Any] | None) -> int | None:
    """The output-token limit of a ``limits`` run that names none; ``None`` in ``iterations`` mode."""
    return STANDARD_OUTPUT_TOKENS if resolve_budget_mode(agent_settings) == OPEN_MODE else None


def resumes_sessions(mode: str) -> bool:
    """Whether a launcher must keep the provider session so that an interrupted one can be continued."""
    return mode == OPEN_MODE


def open_ended_guidance(mode: str, timeout_seconds: float | None = None) -> str | None:
    """The prompt text of ``limits`` mode; ``None`` for ``iterations``."""
    if mode != OPEN_MODE:
        return None
    meter = token_budget.active()
    if meter is None or timeout_seconds is None:
        raise ValueError(f"agent.budget_mode {OPEN_MODE!r} needs the task runner's meter and a time limit")
    return limits_guidance(timeout_seconds, meter.policy, status_variable=token_budget.STATUS_ENV,
                           stop_report_variable=STOP_REPORT_ENV,
                           evaluations_recorded=bool(os.environ.get(EVAL_JOURNAL_ENV)))


def read_stop_report(path: Path) -> dict[str, str] | None:
    """The agent's own reason for stopping: a category from its first line and its text; ``None`` without a report.

    The path is in the agent's workspace, so what is there is the agent's: only a regular file of
    its own is read (not a link to another file, a pipe or a device), and only its beginning.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            return None
        data = os.read(descriptor, STOP_REPORT_BYTES)
    except OSError:
        return None
    finally:
        os.close(descriptor)
    text = data.decode("utf-8", errors="replace")[:4000]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    first = lines[0].strip("`*#.: ").lower().replace(" ", "_").replace("-", "_")
    if first in STOP_CATEGORIES:
        return {"category": first, "text": " ".join(lines[1:])[:1000]}
    return {"category": "other", "text": " ".join(lines)[:1000]}


def clear_stop_report(path: Path | str | None) -> bool:
    """Remove what is at the stop report's path; whether something was there and is gone.

    Called before a session starts, so that the report found when it ends was written in it. What
    cannot be removed stays; ``_report_identity`` tells it from a report written later.
    """
    if path is None:
        return False
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    try:
        if stat.S_ISDIR(mode):
            shutil.rmtree(path)
        else:
            os.unlink(path)
    except OSError:
        pass
    return not os.path.lexists(path)


def _report_identity(path: Path | str | None) -> tuple[int, int, int, int] | None:
    """What is at the stop report's path right now, to tell it from what a later session writes."""
    if path is None:
        return None
    try:
        status = os.lstat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


class SearchEnded(TimeoutError):
    """The task's search was over before this invocation started a session; ``reason`` is why."""

    def __init__(self, reason: str):
        super().__init__(f"The task's search ended in an earlier invocation of this task ({reason})")
        self.reason = reason


def ended_search(meter: "token_budget.TokenMeter | None", timeout_seconds: float | None, *,
                 max_sessions: int | None = None) -> str | None:
    """Why a ``limits`` task's search is over before a session of this invocation starts.

    ``None`` while it may go on: it has not ended for good in an earlier invocation
    (``FINAL_STOP_REASONS``), something is left of every limit, and the task has not started all
    the sessions a task may start (the number is the task's, not an invocation's: an invocation
    that ended in an error with that many behind it is not given one more by resuming).
    """
    if meter is None:
        return None
    if meter.prior_finish_reason in FINAL_STOP_REASONS:
        return meter.prior_finish_reason
    exhausted = meter.stop_reason()
    if exhausted:
        return _LIMIT_REASONS[exhausted]
    if timeout_seconds is not None and meter.prior_agent_seconds >= timeout_seconds:
        return "time_limit"
    if meter.prior_sessions >= (MAX_SESSIONS if max_sessions is None else max_sessions):
        return "agent_error"
    return None


@dataclass
class SessionOutcome:
    """Outcome of one CLI process; cost/usage are reported separately."""
    timed_out: bool = False
    returncode: int | None = None
    failed: bool = False
    session_id: str | None = None
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.returncode == 0 and not self.failed


Invoke = Callable[[str, "str | None", float], SessionOutcome]


def run_sessions(
    invoke: Invoke,
    *,
    mode: str,
    prompt: str,
    timeout_seconds: int,
    logger: logging.Logger,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    min_resume_seconds: float | None = None,
    max_sessions: int | None = None,
) -> list[SessionOutcome]:
    """Call ``invoke(prompt, resume_session_id, timeout)`` until the search has ended, and record why.

    ``iterations`` mode is exactly one call with the full timeout. ``limits`` mode is one call as
    well unless the session ends in an error, or ends normally without the agent's stop report
    (looked for at the path ``STOP_REPORT_ENV`` names; without that variable a normal end is final):
    that session is continued, with the agent time left as its timeout, so the sessions together
    never exceed the limit (apart from process-stop latency). A task whose search was over before
    this call (``ended_search``) starts no session: ``SearchEnded`` is raised.
    """
    if mode not in BUDGET_MODES:
        raise ValueError(f"unknown budget mode {mode!r}")
    floor = MIN_RESUME_SECONDS if min_resume_seconds is None else min_resume_seconds
    limit = MAX_SESSIONS if max_sessions is None else max_sessions
    meter = token_budget.active()
    if mode == OPEN_MODE and meter is None:
        raise ValueError(f"agent.budget_mode {OPEN_MODE!r} needs the task runner's meter")
    record = _RUN.get()
    limits = mode == OPEN_MODE
    # A resumed task goes on from what its earlier invocations used: agent time and sessions.
    prior = meter.prior_agent_seconds if limits else 0.0
    sessions_before = meter.prior_sessions if limits else 0
    unreported = meter.prior_unreported_stops if limits else 0
    started, credit_at_start = clock(), wait_credit()
    report_path = os.environ.get(STOP_REPORT_ENV) if limits else None
    failures = 0
    runs: list[SessionOutcome] = []
    # The framework's own pauses: the seconds of the ones that are over, and the one going on now
    # as (when it began, the credited time at that moment).
    pauses_lock = threading.Lock()
    paused: list[float] = [0.0]
    pausing: list[tuple[float, float] | None] = [None]

    def paused_seconds() -> float:
        # Without what a source of credited time covered meanwhile: no second is credited twice.
        with pauses_lock:
            current = pausing[0]
            if current is None:
                return paused[0]
            return paused[0] + max(0.0, (clock() - current[0]) - (wait_credit() - current[1]))

    def pause(seconds: float) -> None:
        """Wait before a session is continued. The agent's clock stands still meanwhile, for every reader."""
        with pauses_lock:
            pausing[0] = (clock(), wait_credit())
        try:
            sleep(seconds)
        finally:
            with pauses_lock:
                began, credit = pausing[0]
                paused[0] += max(0.0, (clock() - began) - (wait_credit() - credit))
                pausing[0] = None

    def used() -> float:
        return prior + (clock() - started) - (wait_credit() - credit_at_start) - paused_seconds()

    def left() -> float:
        """Seconds the next session may run: the agent time left, and no more than the wall time left."""
        remaining = timeout_seconds - used()
        wall = wall_seconds_left()
        return remaining if wall is None else min(remaining, wall)

    # What was at the report's path when a session began and could not be removed: not that session's report.
    stale: list[tuple[int, int, int, int] | None] = [_report_identity(report_path)]
    # Sessions this call has begun, whether or not they came back with an outcome.
    began = [0]

    def clear_report() -> bool:
        removed = clear_stop_report(report_path)
        stale[0] = _report_identity(report_path)
        return removed

    def reported() -> bool:
        """Whether the session that just ended left the agent's stop report."""
        if report_path is None:
            return True
        if stale[0] is not None and _report_identity(report_path) == stale[0]:
            return False
        return read_stop_report(Path(report_path)) is not None

    def report_is_stale() -> bool:
        """Whether what is at the report's path is an earlier session's that could not be removed:
        it does not say why the last session ended."""
        return began[0] > 0 and stale[0] is not None and _report_identity(report_path) == stale[0]

    def finish(reason: str) -> None:
        if meter is not None:
            meter.finish(reason)
        if record is not None:
            record.update(mode=mode, stop_reason=reason, paused_seconds=round(paused_seconds(), 1),
                          unreported_stops=unreported, stop_report_stale=report_is_stale(),
                          sessions=[{**asdict(run), "seconds": round(run.seconds, 1)} for run in runs])

    def session(session_prompt: str, session_id: str | None, seconds: float) -> None:
        if limits:
            # Kept with the task before the session runs: an interrupted invocation has counted it.
            meter.note_search(sessions=sessions_before + len(runs) + 1, unreported_stops=unreported)
        began[0] += 1
        try:
            runs.append(invoke(session_prompt, session_id, seconds))
        except BaseException:
            # The launcher failed, or the run is being stopped: the loop's own end (``finish``) is
            # not reached, and the task's record still must not take an earlier session's report
            # for this one's.
            if record is not None:
                record["stop_report_stale"] = report_is_stale()
            raise
        finally:
            # The CLI process is gone: a wait that a failed model request left open ends with it, and
            # does not take in the framework's pause before the next session.
            model_gateway.session_ended()
            if meter is not None:
                # Kept with the task when a session ends, also one that an interrupted invocation
                # ends: the next invocation goes on from the agent time used up to here.
                meter.publish()

    if meter is not None:
        meter.start_clock(timeout_seconds, used)
    ended = ended_search(meter, timeout_seconds, max_sessions=limit) if limits else None
    if ended:
        # Nothing is left of the task's search, or it ended for good: no session is started.
        finish(ended)
        raise SearchEnded(ended)
    first = timeout_seconds - prior
    wall = wall_seconds_left()
    if wall is not None:
        if wall <= 0:
            finish("time_limit")
            raise SearchEnded("time_limit")
        first = min(first, wall)
    session(prompt, None, first)
    reason = None
    while reason is None:
        last = runs[-1]
        count = sessions_before + len(runs)
        exhausted = meter.stop_reason() if meter is not None else None
        if exhausted:
            reason = _LIMIT_REASONS[exhausted]
            logger.info("Token limit: %s used up after %d session(s)", exhausted, len(runs))
        elif last.timed_out:
            reason = "time_limit"
        elif last.ok and reported():
            reason = "agent_stopped"
        elif last.ok:
            # The turn ended, and the agent has not said that it is done: it may have ended by accident.
            failures = 0
            unreported += 1
            remaining = left()
            if unreported >= MAX_UNREPORTED_STOPS:
                logger.warning("Limits: %d sessions ended without a stop report; taking the end as the "
                               "agent's", unreported)
                reason = "agent_stopped"
            elif count >= limit:
                logger.warning("Limits: %d sessions have run; not continuing the one without a stop report",
                               count)
                reason = "agent_stopped"
            elif not last.session_id:
                logger.warning("Limits: the session ended without a stop report and reported no session id; "
                               "cannot continue it")
                reason = "agent_stopped"
            elif remaining < floor:
                logger.info("Limits: %.0fs left after a session without a stop report; not continuing",
                            max(remaining, 0.0))
                reason = "agent_stopped"
            else:
                logger.warning("Limits: session %d ended without a stop report with %.0fs left; continuing %s",
                               count, remaining, last.session_id)
                # What is there is not a report the framework can read; the agent writes a new one.
                clear_report()
                continuation = unreported_stop_continuation(remaining, meter.remaining(),
                                                            stop_report_variable=STOP_REPORT_ENV)
                session(continuation, last.session_id, remaining)
        elif not limits:
            reason = "agent_error"
        else:
            # The session failed: that is not the agent's decision to stop.
            failures = 1 if last.seconds >= SETTLED_SESSION_SECONDS else failures + 1
            remaining = left()
            wait = min(RETRY_PAUSE_SECONDS * 2 ** (failures - 1), MAX_RETRY_PAUSE_SECONDS)
            wall = wall_seconds_left()
            if failures >= MAX_FAILED_SESSIONS:
                logger.warning("Limits: %d sessions in a row ended in an error; not continuing", failures)
                reason = "agent_error"
            elif count >= limit:
                logger.warning("Limits: %d sessions have run; not continuing", count)
                reason = "agent_error"
            elif not last.session_id:
                logger.warning("Limits: the failed session reported no session id; cannot continue it")
                reason = "agent_error"
            elif remaining < floor:
                logger.info("Limits: %.0fs left after a failed session; not continuing", max(remaining, 0.0))
                reason = "agent_error"
            elif wall is not None and wall - wait < floor:
                # The pause is not agent time, but it is wall time: it must not pass the run's deadline.
                logger.info("Limits: %.0fs of wall time left after a failed session; not continuing",
                            max(wall, 0.0))
                reason = "agent_error"
            else:
                logger.warning("Limits: session %d ended in an error with %.0fs left; continuing %s in %ds",
                               count, remaining, last.session_id, wait)
                pause(wait)
                remaining = left()
                if remaining < 1:
                    # Looked at again right before the session: the pause used wall time.
                    logger.info("Limits: nothing is left after the pause; not continuing")
                    reason = "agent_error"
                    continue
                if meter.stop_reason():
                    # A response that arrived during the pause used up a token limit: the loop's
                    # next look takes that as the end of the search.
                    continue
                # A report the failed session left is not the continued session's decision to stop.
                removed = clear_report()
                continuation = interrupted_session_continuation(remaining, meter.remaining(),
                                                                stop_report_removed=removed)
                session(continuation, last.session_id, remaining)
    if limits:
        meter.note_search(sessions=sessions_before + len(runs), unreported_stops=unreported)
    finish(reason)
    return runs


def raise_for_sessions(runs: list[SessionOutcome], *, mode: str, agent_label: str,
                       timeout_seconds: int, failed_event: str = "result") -> None:
    """Preserve the historical failure semantics of a single invocation.

    In ``limits`` mode a session stopped at a limit, of time or of tokens, has simply used its
    budget. In ``iterations`` mode a timeout is the run's hard cap. An actual error is a failure in
    both.
    """
    last = runs[-1]
    meter = token_budget.active()
    if mode == OPEN_MODE and (last.timed_out or (meter is not None and meter.stop_reason())):
        return
    if last.timed_out:
        raise TimeoutError(f"{agent_label} timed out after {timeout_seconds}s; see agent logs")
    if last.returncode != 0:
        raise RuntimeError(f"{agent_label} exited with code {last.returncode}; see agent logs")
    if last.failed:
        raise RuntimeError(f"{agent_label} reported a failed {failed_event}; see agent logs")
