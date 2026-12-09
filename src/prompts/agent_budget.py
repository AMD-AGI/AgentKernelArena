# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Budget guidance appended to CLI agent prompts.

``iterations`` mode keeps the historical "iterate up to N versions" sentence
byte for byte. ``time`` mode replaces it with open-ended guidance, and later
sessions of the same agent conversation receive :func:`time_budget_continuation`.
``tokens`` mode states the token limits instead (``src/tools/agent_token_budget.py``).
The per-invocation wall-clock sentence remains in ``agents/run_budget.py``.
"""


def iteration_budget_guidance(max_iterations: object) -> str:
    """Return the historical iterations-mode sentence, or nothing when unset."""
    if max_iterations is None:
        return ""
    return f"\n\nFor this optimization, you must iterate up to {max_iterations} versions."


def time_budget_guidance() -> str:
    return (
        "\n\nThere is no fixed number of versions for this optimization: keep proposing, "
        "measuring and refining improvements for as long as the wall-clock budget allows. "
        "If you end your turn early, the framework may resume this session with the "
        "remaining time."
    )


def time_budget_continuation(remaining_seconds: float, *, finish_margin_seconds: int = 300) -> str:
    """Prompt for a resumed session; ``remaining_seconds`` is its hard timeout."""
    minutes = max(0, int(remaining_seconds // 60))
    margin = max(1, finish_margin_seconds // 60)
    return (
        f"About {minutes} minutes of the wall-clock budget remain, and this session will be "
        "stopped when they run out. Continue optimizing: look for further improvements, "
        "validate each one with the task's compile, correctness and performance commands, "
        "and keep the best correct implementation at the declared candidate paths. Finish "
        f"your last change and its checks at least {margin} minutes before the budget expires."
    )


def _count(tokens: int) -> str:
    return f"{tokens:,}"


def token_budget_guidance(limits: dict, *, status_variable: str) -> str:
    """``limits`` holds ``output_tokens`` and optionally ``context_tokens`` and ``gpu_seconds``."""
    text = (
        "\n\nThere is no fixed number of versions for this optimization. Your budget is the model output "
        f"you generate: {_count(limits['output_tokens'])} output tokens for the whole task, reasoning "
        "included. Thinking, tool calls and sub-agents all spend it; waiting for a command does not."
    )
    if limits.get("context_tokens"):
        text += (
            f" Model input is limited as well, to {_count(limits['context_tokens'])} tokens summed over "
            "every request, cached input included, so a large command output that enters the "
            "conversation is counted again on every later turn."
        )
    if limits.get("gpu_seconds"):
        text += (
            f" Your processes may hold the GPU for {int(limits['gpu_seconds'])} seconds in total; after "
            "that they are stopped and new ones are refused, and you continue without the GPU."
        )
    return text + (
        " The framework counts all of this itself and stops the session when a token limit is reached; "
        "whatever is at the declared candidate paths at that moment is evaluated, so keep your best "
        f"correct implementation there at all times. `cat \"${status_variable}\"` prints what is left. "
        "If you end your turn early, the framework resumes this session with the remaining budget."
    )


def token_budget_continuation(remaining: dict, remaining_seconds: float) -> str:
    """Prompt for a resumed session of a token-budget task."""
    minutes = max(0, int(remaining_seconds // 60))
    parts = [f"{_count(remaining['output_tokens'])} output tokens"]
    if "context_tokens" in remaining:
        parts.append(f"{_count(remaining['context_tokens'])} input tokens")
    return (
        f"Your budget is not used up: {' and '.join(parts)} remain, and about {minutes} minutes of the "
        "time limit. Continue optimizing: look for further improvements, validate each one with the "
        "task's compile, correctness and performance commands, and keep the best correct implementation "
        "at the declared candidate paths."
    )
