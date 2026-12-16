# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Budget guidance appended to CLI agent prompts.

``iterations`` mode keeps the historical "iterate up to N versions" sentence
byte for byte, followed by the per-invocation wall-clock sentence of
``agents/run_budget.py``. ``limits`` mode replaces both with :func:`limits_guidance`:
the limits, how to read what is left, that the agent decides when it is done,
and how to report why it stopped. A session that ended in an error is continued
with :func:`interrupted_session_continuation`, one that ended normally without
the stop report with :func:`unreported_stop_continuation`.
"""

# What an agent may give as its reason for stopping; the first line of its stop report.
STOP_CATEGORIES = ("target_reached", "no_more_ideas", "budget", "blocked", "other")


def iteration_budget_guidance(max_iterations: object) -> str:
    """Return the historical iterations-mode sentence, or nothing when unset."""
    if max_iterations is None:
        return ""
    return f"\n\nFor this optimization, you must iterate up to {max_iterations} versions."


def _count(tokens: int) -> str:
    return f"{tokens:,}"


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, minutes = seconds // 3600, (seconds % 3600) // 60
    if hours and minutes:
        return f"{hours} h {minutes} min"
    if hours:
        return f"{hours} h"
    return f"{max(1, minutes)} min"


def limits_guidance(timeout_seconds: float, limits: dict, *, status_variable: str, stop_report_variable: str,
                    evaluations_recorded: bool = True) -> str:
    """``limits`` holds ``output_tokens`` and optionally ``context_tokens`` and ``gpu_seconds``; any may be absent."""
    lines = [
        "", "", "## Budget", "",
        "There is no fixed number of versions for this optimization. You decide how long to work, within "
        "limits that are the same for every agent and model on this task:", "",
        f"- Time: {_duration(timeout_seconds)} ({int(timeout_seconds)} seconds) of agent time. It counts your "
        "model's generation and the commands you run, including time lost to model API rate limits and "
        "failed requests. It does not count the framework's setup and final evaluation, or time in which "
        "you do nothing but wait for a GPU that is shared with other agents.",
    ]
    if limits.get("output_tokens"):
        lines.append(
            f"- Model output: {_count(limits['output_tokens'])} output tokens for the whole task, reasoning "
            "included. Thinking, tool calls and sub-agents all spend it; waiting for a command does not.")
    if limits.get("context_tokens"):
        lines.append(
            f"- Model input: {_count(limits['context_tokens'])} tokens summed over every request, cached input "
            "included, so a large command output that enters the conversation is counted again on every "
            "later turn.")
    if limits.get("gpu_seconds"):
        lines.append(
            f"- GPU: your processes may hold the GPU for {int(limits['gpu_seconds'])} seconds in total; after "
            "that they are stopped and new ones are refused, and you continue without the GPU.")
    lines += [
        "",
        f"`cat \"${status_variable}\"` prints what is used and what is left of each. The framework counts "
        "all of this itself and stops the session when a limit is reached; whatever is at the declared "
        "candidate paths at that moment is evaluated, so keep your best correct implementation there at all "
        "times.",
        "",
        "This is your only run, and nobody will reply to you during it. It is over when you end your turn "
        "with your reason for stopping written (see below): the files at the candidate paths are then "
        "evaluated as they are. The score does not depend on how much of the limits you use. Go on while "
        "you judge that further work can still improve the score, and stop when it cannot.",
        "",
        "You may run the task's compile, correctness and performance commands whenever you like"
        + (", and every run is recorded with the time and tokens used so far" if evaluations_recorded else "")
        + ". The score comes from the framework's own fresh measurement of the files at the candidate "
        "paths after the run, not from your runs.",
        "",
        f"Before you end your turn, write why you are stopping to the file named by `${stop_report_variable}`: "
        f"{_stop_report_format()}. `target_reached`: by your own analysis the candidate is close to the best "
        "this hardware can do; `no_more_ideas`: you see nothing left that is likely to help, or what is "
        "left is not worth its cost; `budget`: a limit is about to be reached; `blocked`: something outside "
        "your control prevents further work. A turn that ends without this file is taken as an accident: "
        "the same session is continued and you are asked to go on or to write it, at most twice.",
    ]
    return "\n".join(lines)


def _left(remaining_seconds: float, remaining: dict) -> str:
    left = [f"about {_duration(remaining_seconds)} of agent time"]
    if "output_tokens" in remaining:
        left.append(f"{_count(remaining['output_tokens'])} output tokens")
    if "context_tokens" in remaining:
        left.append(f"{_count(remaining['context_tokens'])} input tokens")
    return " and ".join(left).capitalize()


def _stop_report_format() -> str:
    return (f"the first line is one of {', '.join(f'`{name}`' for name in STOP_CATEGORIES)}, followed by one or "
            "two sentences")


def unreported_stop_continuation(remaining_seconds: float, remaining: dict, *, stop_report_variable: str) -> str:
    """Prompt for the session that continues one which ended normally without the agent's stop report.

    It takes no side: a turn that ended by accident (a next step announced, no tool call made) goes
    on, and an agent that is done says so.
    """
    return (
        f"Your turn ended, but the file named by `${stop_report_variable}` holds no reason for stopping, so "
        "the run has not ended: this is the same session and the task directory is as you left it. "
        f"{_left(remaining_seconds, remaining)} remain. If you did not mean to stop (for example, you "
        "described your next step and made no tool call), continue from where you were. If you are done, "
        "make sure your best correct implementation is at the candidate paths, write why you are stopping "
        f"to that file ({_stop_report_format()}), and then end your turn."
    )


def interrupted_session_continuation(remaining_seconds: float, remaining: dict, *,
                                     stop_report_removed: bool = False) -> str:
    """Prompt for the session that continues one which ended in an error, not by the agent's choice.

    ``stop_report_removed``: the failed session had written a stop report, which the framework removed.
    """
    text = (
        "The previous session ended because of an error outside your work (for example a failed model "
        "request), not because you finished. The task directory is as you left it. "
        f"{_left(remaining_seconds, remaining)} remain. Check the state of your candidate, then continue "
        "from where you were. The rules are unchanged: this is still your one run, it ends when you end "
        "your turn, and you write your reason for stopping to the stop report before you do."
    )
    if stop_report_removed:
        text += (" The stop report you had written before the error was removed, because the run did "
                 "not end there: write it again when you stop.")
    return text
