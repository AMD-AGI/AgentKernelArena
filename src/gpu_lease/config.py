"""The ``gpu_sharing`` section of a run configuration and the per-task lease plan."""
from __future__ import annotations

from typing import Any, Mapping

CONFIG_KEY = "gpu_sharing"
KEYS = frozenset({"agents_per_gpu"})
MAX_AGENTS_PER_GPU = 8
# One agent process may hold the GPU this long; raised for tasks whose own checks take long.
MIN_PROCESS_CAP_S = 1200.0
PROCESS_CAP_FACTOR = 3.0
# A task with a check longer than this keeps its GPU to itself for the whole task.
EXCLUSIVE_ABOVE_S = 600.0
# Agents that drive the GPU from the framework side or hold it for a whole task, and
# grok_build, whose tool processes have not been observed to stop with its CLI.
UNSHARED_AGENTS = frozenset({"geak", "forge", "qa_auditor", "grok_build"})


def agents_per_gpu(config: Mapping[str, Any] | None) -> int:
    """Agents that use one GPU in this run; 1 when the section is absent. See :func:`leases`."""
    section = (config or {}).get(CONFIG_KEY)
    if section is None:
        return 1
    if not isinstance(section, Mapping):
        raise ValueError(f"{CONFIG_KEY} must be a mapping")
    unknown = sorted(set(section) - KEYS)
    if unknown:
        raise ValueError(f"Unknown {CONFIG_KEY} key(s): {', '.join(map(str, unknown))}")
    value = section.get("agents_per_gpu", 1)
    if type(value) is not int or not 1 <= value <= MAX_AGENTS_PER_GPU:
        raise ValueError(f"{CONFIG_KEY}.agents_per_gpu must be an integer from 1 to {MAX_AGENTS_PER_GPU}")
    return value


def leases(config: Mapping[str, Any] | None) -> int:
    """Agents per GPU of a run that leases its GPUs, 0 for a run that does not.

    The section's presence turns the leases on: ``agents_per_gpu: 1`` keeps one agent per GPU but still
    queues, meters and audits its GPU use the same way.
    """
    count = agents_per_gpu(config)
    return count if (config or {}).get(CONFIG_KEY) is not None else 0


def refusal(config: Mapping[str, Any] | None, *, agent: str, world_size: int = 1,
            serving: bool = False) -> str | None:
    """Why this run cannot lease its GPUs, or ``None``. Checked before any worker starts."""
    if not leases(config):
        return None
    if agent in UNSHARED_AGENTS:
        return f"{CONFIG_KEY} is not supported for the {agent} agent"
    if world_size > 1:
        return f"{CONFIG_KEY} is not supported for multi-GPU tasks (world size {world_size})"
    if serving:
        return f"{CONFIG_KEY} is not supported for serving tasks"
    return None


def task_plan(action_seconds: list[float]) -> dict:
    """The lease limits of one task, from how long its own initial checks took on this machine.

    The cap is the same for every run of a task on a machine and does not depend on what other agents do.
    """
    longest = max(action_seconds, default=0.0)
    exclusive = longest > EXCLUSIVE_ABOVE_S
    return {"longest_initial_action_s": round(longest, 3), "exclusive": exclusive,
            "process_cap_s": None if exclusive else max(MIN_PROCESS_CAP_S, PROCESS_CAP_FACTOR * longest)}
