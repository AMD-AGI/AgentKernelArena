# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Shared budget runtime for resumable CLI agents.

``agent.budget_mode`` selects what bounds a CLI agent's search:

* ``iterations`` (default): one session asked for up to ``max_iterations``
  versions; ``timeout_seconds`` is only its hard cap. Unchanged behavior.
* ``time``: no iteration count. If the agent ends its session early, the
  launcher resumes the same provider session with the time remaining until the
  original deadline, while at least ``MIN_RESUME_SECONDS`` remain and at most
  ``MAX_SESSIONS`` sessions have run.
* ``tokens``: the agent's model output is the budget (``agent.token_budget``,
  ``src/tools/agent_token_budget.py``) and ``timeout_seconds`` is a guardrail.
  Sessions are resumed as in ``time`` mode until a token limit or the deadline
  is reached; a running session is stopped as soon as the meter says so.

Provider-specific resume flags and output parsing stay in ``agents/<name>/``.
Prompt text lives in ``src/prompts/agent_budget.py``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import subprocess
import time
from typing import Any, Callable, Iterator, Mapping

from src.prompts.agent_budget import (
    time_budget_continuation, time_budget_guidance, token_budget_continuation, token_budget_guidance,
)
from src.tools import agent_token_budget as token_budget

BUDGET_MODES = ("iterations", "time", token_budget.MODE)
DEFAULT_BUDGET_MODE = "iterations"
# Modes without an iteration count: the launcher resumes the provider session until the budget is used.
RESUMING_MODES = ("time", token_budget.MODE)
# Agents whose launchers implement session resume. Other agents reject the resuming modes.
TIME_BUDGET_AGENTS = frozenset({"claude_code", "codex", "cursor", "deepseek_harness"})
# How often a waiting launcher looks at the token meter.
METER_POLL_SECONDS = 1.0
# Do not start a continuation too short for a measure/verify cycle.
MIN_RESUME_SECONDS = 600
# Bound on sessions per task, so an agent that returns immediately cannot spin.
MAX_SESSIONS = 20


# Seconds the agent's commands have spent queued for a GPU that the run shares between agents
# (``src/gpu_lease``). The worker installs the source for the length of the agent phase; without one the
# credit is zero and every timeout below is the plain wall-clock one.
_wait_seconds: Callable[[], float] | None = None
# How often a waiting launcher asks for the credit.
CREDIT_POLL_SECONDS = 5.0


@contextmanager
def crediting(wait_seconds: Callable[[], float] | None) -> Iterator[None]:
    """Do not count the seconds ``wait_seconds()`` reports against agent timeouts inside this block."""
    global _wait_seconds
    previous, _wait_seconds = _wait_seconds, wait_seconds
    try:
        yield
    finally:
        _wait_seconds = previous


def wait_credit() -> float:
    """Queue seconds reported so far; never raises, and never goes down within one source."""
    source = _wait_seconds
    if source is None:
        return 0.0
    try:
        return max(0.0, float(source()))
    except Exception:  # noqa: BLE001 - a broken source must not change the agent's timeout handling
        return 0.0


def wait_for_process(process: subprocess.Popen, timeout: float, *,
                     clock: Callable[[], float] = time.monotonic) -> int:
    """``process.wait(timeout)`` that does not count time the agent's commands queued for the GPU.

    Raises ``subprocess.TimeoutExpired`` like ``wait``; the caller stops the process.
    """
    meter = token_budget.active()
    if _wait_seconds is None and meter is None:
        return process.wait(timeout=timeout)
    poll = CREDIT_POLL_SECONDS if meter is None else METER_POLL_SECONDS
    started, credit_at_start = clock(), wait_credit()
    while True:
        if meter is not None and meter.stop_reason():
            # The session's token budget is used up: the caller stops the process as at a deadline.
            logging.getLogger(__name__).info("Token budget: %s used up; stopping the agent session",
                                             meter.stop_reason())
            raise subprocess.TimeoutExpired(process.args, timeout)
        remaining = timeout + (wait_credit() - credit_at_start) - (clock() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        try:
            return process.wait(timeout=min(remaining, poll))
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
        raise ValueError(f"agent.budget_mode must be one of {list(BUDGET_MODES)}, got {mode!r}")
    return mode


def validate_run_budget_mode(agent_template: str, agent_settings: Mapping[str, Any] | None) -> str:
    """Fail fast at run start instead of failing every task's agent launch."""
    mode = resolve_budget_mode(agent_settings)
    if mode in RESUMING_MODES and agent_template not in TIME_BUDGET_AGENTS:
        raise ValueError(
            f"agent.budget_mode {mode!r} is not supported by agent {agent_template!r}; "
            f"supported agents: {sorted(TIME_BUDGET_AGENTS)}"
        )
    policy = token_budget.resolve_token_budget(agent_settings)
    if mode == token_budget.MODE:
        if policy is None:
            raise ValueError(f"agent.budget_mode 'tokens' needs an agent.{token_budget.SECTION} section")
        token_budget.resolve_calibration(policy, (agent_settings or {}).get("model"))
    elif policy is not None:
        raise ValueError(f"agent.{token_budget.SECTION} needs agent.budget_mode: tokens")
    return mode


def resumes_sessions(mode: str) -> bool:
    """Whether a launcher must keep the provider session so that it can be continued."""
    return mode in RESUMING_MODES


def open_ended_guidance(mode: str) -> str | None:
    """The prompt text of a mode without an iteration count; ``None`` for ``iterations``."""
    if mode == "time":
        return time_budget_guidance()
    if mode == token_budget.MODE:
        meter = token_budget.active()
        if meter is None:
            raise ValueError("agent.budget_mode 'tokens' needs the task runner's token meter")
        return token_budget_guidance(meter.policy, status_variable=token_budget.STATUS_ENV)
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
    min_resume_seconds: float | None = None,
    max_sessions: int | None = None,
) -> list[SessionOutcome]:
    """Call ``invoke(prompt, resume_session_id, timeout)`` until the budget is used.

    ``iterations`` mode is exactly one call with the full timeout. In ``time``
    mode each continuation's timeout is the time left until the deadline fixed
    before the first call, so the sessions together never exceed the budget
    (apart from process-stop latency, and time queued for a shared GPU, which
    is not counted: see :func:`crediting`).
    """
    if mode not in BUDGET_MODES:
        raise ValueError(f"unknown budget mode {mode!r}")
    floor = MIN_RESUME_SECONDS if min_resume_seconds is None else min_resume_seconds
    limit = MAX_SESSIONS if max_sessions is None else max_sessions
    meter = token_budget.active() if mode == token_budget.MODE else None
    if mode == token_budget.MODE and meter is None:
        raise ValueError("agent.budget_mode 'tokens' needs the task runner's token meter")
    deadline = clock() + timeout_seconds
    credit_at_start = wait_credit()
    runs = [invoke(prompt, None, timeout_seconds)]
    if mode not in RESUMING_MODES:
        return runs
    label = "Token budget" if meter is not None else "Time budget"
    reason = None
    while reason is None:
        # Time queued for a shared GPU moves the deadline out by as much.
        remaining = deadline + (wait_credit() - credit_at_start) - clock()
        if meter is not None and meter.stop_reason():
            reason = meter.stop_reason()
            logger.info("%s: %s used up after %d session(s)", label, reason, len(runs))
        elif runs[-1].timed_out:
            reason = "time"
        elif not runs[-1].ok:
            reason = "agent_error"
        elif meter is not None and meter.record()["feed"] is None:
            # Nothing reported this session's usage: the budget cannot be enforced, so do not go on.
            logger.warning("%s: no usage was reported for the session; cannot count, not resuming", label)
            reason = "unmetered"
        elif meter is not None and not meter.can_resume():
            logger.info("%s: too little output budget left to resume after %d session(s)", label, len(runs))
            reason = "output_tokens"
        elif len(runs) >= limit:
            reason = "session_limit"
        elif remaining <= 0 or remaining < floor:
            logger.info("%s: %.0fs left; not resuming", label, max(remaining, 0.0))
            reason = "time"
        elif not runs[-1].session_id:
            logger.warning("%s: agent reported no session id; cannot resume", label)
            reason = "cannot_resume"
        else:
            session_id = runs[-1].session_id
            logger.info("%s: session %d ended with %.0fs left; resuming %s",
                        label, len(runs), remaining, session_id)
            continuation = (time_budget_continuation(remaining) if meter is None
                            else token_budget_continuation(meter.remaining(), remaining))
            runs.append(invoke(continuation, session_id, remaining))
    if meter is not None:
        meter.finish(reason)
    return runs


def raise_for_sessions(runs: list[SessionOutcome], *, mode: str, agent_label: str,
                       timeout_seconds: int, failed_event: str = "result") -> None:
    """Preserve the historical failure semantics of a single invocation.

    In ``time`` mode a continuation stopped at the deadline has simply used the
    budget. Only a first-session timeout or an actual error is a failure. In
    ``tokens`` mode a session stopped because a token limit was reached has
    used its budget too, whichever session it was.
    """
    last = runs[-1]
    meter = token_budget.active() if mode == token_budget.MODE else None
    if last.timed_out and meter is not None and meter.stop_reason():
        return
    if last.timed_out and not (mode in RESUMING_MODES and len(runs) > 1):
        raise TimeoutError(f"{agent_label} timed out after {timeout_seconds}s; see agent logs")
    if not last.timed_out and last.returncode != 0:
        raise RuntimeError(f"{agent_label} exited with code {last.returncode}; see agent logs")
    if last.failed:
        raise RuntimeError(f"{agent_label} reported a failed {failed_event}; see agent logs")
