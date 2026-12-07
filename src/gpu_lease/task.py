"""The GPU lease of one task run: holds around the framework's checks, the agent phase, and the evidence."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from . import audit
from .config import task_plan
from .session import LeaseSession

# Set by the Docker runner: the name the host sampler gives this worker's containers.
OWNER_ENV = "AGENT_KERNEL_ARENA_GPU_LEASE_OWNER"
FINAL_EVALUATION = "final_evaluation"
# Device memory of a process that has just ended can show for a moment after the GPU changed hands (the
# kernel took about 1.5 s to release 259 GB on an MI355X), and every check starts with interpreter start-up
# and compilation, not with a measurement.
HANDOVER_SLACK_S = 2.0


class TaskLease:
    """Does nothing when the run does not share GPUs (``session`` is ``None``)."""

    def __init__(self, session: LeaseSession | None, task: str, run_directory: Path):
        self.session, self.task, self.run_directory = session, task, Path(run_directory)
        self.plan: dict | None = None
        self.evaluations: dict[str, dict] = {}
        self.agent: dict | None = None
        self._task_hold: dict | None = None
        self._agent_start: tuple[dict, int, int, float] | None = None
        if session is not None:
            session.reset()
            self.owner = os.environ.get(OWNER_ENV, "")
            self.audit_directory = session.root / "audit"

    @property
    def active(self) -> bool:
        return self.session is not None

    @contextmanager
    def evaluation(self, reason: str):
        """Hold the GPU for one of the framework's own checks and record who else used it meanwhile."""
        if self.session is None:
            yield
            return
        self.end_agent()
        offset = audit.mark(self.audit_directory)
        record = self.session.hold(reason)
        try:
            yield
        finally:
            self.session.unhold(record)
            start = min(record["start_epoch"] + HANDOVER_SLACK_S, record["end_epoch"])
            record["audit"] = audit.evaluation_report(self.audit_directory, offset=offset, start=start,
                                                      end=record["end_epoch"], gpu=self.session.gpu,
                                                      owner=self.owner)
            self.evaluations[reason] = record

    def set_plan(self, action_seconds: list[float]) -> dict | None:
        """Decide the task's limits from its initial checks. Call inside the initial-validation hold:
        a task whose checks are long keeps the GPU from there to the end of its final evaluation."""
        if self.session is None:
            return None
        self.plan = task_plan(action_seconds)
        if self.plan["exclusive"] and self._task_hold is None:
            self._task_hold = self.session.hold("exclusive_task")
        return self.plan

    def begin_agent(self, *, gpu_seconds_limit: float | None = None, gpu_seconds_used: float = 0.0) -> None:
        if self.session is None:
            return
        cap = (self.plan or task_plan([]))["process_cap_s"]
        before = self.session.begin_agent(task=self.task, cap_s=cap, gpu_seconds_limit=gpu_seconds_limit,
                                          gpu_seconds_used=gpu_seconds_used)
        self._agent_start = (before, audit.mark(self.audit_directory), self.session.events_mark(),
                             time.time())

    def end_agent(self) -> None:
        """End the agent phase; call after the agent's leftover processes were stopped."""
        if self.session is None or self._agent_start is None:
            return
        before, offset, events_offset, started = self._agent_start
        self._agent_start = None
        ended = time.time()
        record = self.session.end_agent(before, task=self.task)
        holds = audit.lock_intervals(self.session.events(events_offset), ended)
        if before["lock_held"]:  # an exclusive task: held since before the phase began
            holds = [(started, ended)]
        record["audit"] = audit.agent_report(self.audit_directory, offset=offset, start=started, end=ended,
                                             gpu=self.session.gpu, owner=self.owner, holds=holds)
        previous = self.agent
        self.agent = record if previous is None else _merge_agent(previous, record)

    def wait_seconds(self) -> float:
        """Seconds this worker's agent processes have queued for the GPU so far. The launchers do not
        count them against the agent's time (``src/tools/agent_time_budget.crediting``)."""
        if self.session is None:
            return 0.0
        return float(self.session.stats()["agent_wait_s"])

    def agent_gpu_seconds(self) -> float | None:
        """Seconds the task's agent processes have held the GPU, earlier invocations of the task included."""
        if self.session is None:
            return None
        return float(self.session.stats()["task_agent_gpu_s"])

    def prompt_rules(self) -> dict | None:
        """What the agent is told about sharing: the task's plan and how many agents share the GPU."""
        if self.session is None:
            return None
        return {**(self.plan or task_plan([])), "agents_per_gpu": self.session.agents_per_gpu}

    def finish(self) -> None:
        """Release what the task still holds and copy its lease events into the run directory."""
        if self.session is None:
            return
        self.end_agent()
        if self._task_hold is not None:
            self.session.unhold(self._task_hold)
            self._task_hold = None
        self.session.export_events(self.run_directory / "gpu_lease" / f"worker-{self.session.worker}.jsonl")

    def accepted(self) -> bool:
        """A measurement counts only when the sampler saw nobody else on the GPU for all of it, and the
        agent's processes used the GPU through their leases."""
        if self.session is None:
            return True
        final = self.evaluations.get(FINAL_EVALUATION)
        if final is None or final["audit"]["status"] != audit.CLEAN:
            return False
        return self.agent is None or self.agent["audit"]["status"] != audit.VIOLATION

    def record(self) -> dict | None:
        if self.session is None:
            return None
        return {"agents_per_gpu": self.session.agents_per_gpu, "gpu": self.session.gpu,
                "worker": self.session.worker, "owner": self.owner, "plan": self.plan, "agent": self.agent,
                "evaluations": self.evaluations, "accepted": self.accepted()}


def _merge_agent(first: dict, second: dict) -> dict:
    merged = dict(second)
    for key, value in first.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and key != "agent_longest_wait_s":
            merged[key] = round(value + second.get(key, 0), 3)
    merged["agent_longest_wait_s"] = max(first["agent_longest_wait_s"], second["agent_longest_wait_s"])
    if first["audit"]["status"] == audit.VIOLATION:
        merged["audit"] = first["audit"]
    return merged
