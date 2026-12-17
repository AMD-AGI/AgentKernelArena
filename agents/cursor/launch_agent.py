# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import subprocess
import shutil
import logging
import threading
import time
import os
import shlex
import sys
from pathlib import Path
from typing import Any
import yaml
from agents import register_agent
from agents.run_budget import append_run_budget
from src.agent_sandbox import wrap_command
from src.module_registration import AgentType, load_prompt_builder
from src.process_control import stop_process_group as _stop_process
from src.prompts.agent_budget import iteration_budget_guidance
from src.runtime_env import PYTHON_ENV_VAR, build_subprocess_env
from src.tools.agent_cost import report_agent_usage
from src.tools.agent_time_budget import (
    SessionOutcome, generation_signal, open_ended_guidance, raise_for_sessions, resolve_budget_mode,
    resumes_sessions, run_sessions, wait_for_process,
)


def _load_agent_config(eval_config: dict[str, Any]) -> dict[str, Any]:
    with Path(__file__).with_name("agent_config.yaml").open() as f:
        config = yaml.safe_load(f) or {}
    overrides = eval_config.get("agent", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("agent must be a mapping")
    for key in ("model", "timeout_seconds", "max_iterations", "python_path", "effort", "budget_mode"):
        if key in overrides:
            config[key] = overrides[key]
    timeout = config.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("agent.timeout_seconds must be a positive integer")
    model = config.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("agent.model must be a nonempty string or null")
    if config.get("effort") is not None:
        raise ValueError(
            "Cursor has no standalone effort option; select a model variant from "
            "`cursor-agent models` or use a supported parameterized model ID"
        )
    config["budget_mode"] = resolve_budget_mode(config)
    return config


def _build_command(
    agent_bin: str, workspace: str, prompt: str, config: dict[str, Any],
    resume_id: str | None = None,
) -> list[str]:
    cmd = [
        agent_bin, "--force", "--print", "--output-format", "stream-json",
        "--stream-partial-output", "--trust", "--workspace", workspace,
    ]
    if config.get("model"):
        cmd.extend(["--model", config["model"]])
    if resume_id:
        cmd.extend(["--resume", resume_id])
    cmd.extend(["--", prompt])
    return cmd


def _get_cli_version(agent_cmd: str) -> str:
    """Best-effort CLI version lookup for logging."""
    try:
        result = subprocess.run(
            [agent_cmd, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except Exception:
        return "unknown"
    text = (result.stdout or result.stderr or "").strip()
    return text or "unknown"


def _runtime_python_path(agent_config: dict[str, Any]) -> str:
    """Return the explicit or current framework Python for agent guidance."""
    configured = agent_config.get("python_path")
    if configured:
        return str(configured)
    return os.environ.get(PYTHON_ENV_VAR) or sys.executable


def integrate_agent_config(prompt, agent_config: dict[str, Any], python_path: str) -> str:
    """
    Integrate agent config into prompt.
    """
    open_ended = open_ended_guidance(resolve_budget_mode(agent_config), agent_config.get("timeout_seconds"))
    if open_ended:
        # Limits mode: one text states the limits, how to read them and how the run ends.
        prompt = prompt.rstrip() + open_ended
    else:
        guidance = iteration_budget_guidance(agent_config.get("max_iterations"))
        if guidance:
            prompt = prompt.rstrip() + guidance
        prompt = append_run_budget(prompt, agent_config.get("timeout_seconds"))
    if python_path:
        prompt = prompt.rstrip() + f"\n\nUse this Python interpreter: `{python_path}`."
    return prompt

class _StreamActivity:
    """What cursor-agent's event stream tells about the model: whether a response is being generated.

    Between the events of a session either the model is generating or the CLI is running the tools
    the model called. A tool call is announced when it starts and when it has completed; text and
    thinking arrive as deltas. So a response is being generated while no tool call is running, and
    while deltas keep arriving beside a running one. A command the CLI started in the background is
    no running tool call: the model goes on, and that time is the agent's
    (``agent_time_budget.QueueCredit``).
    """

    # A response is still being generated this long after its latest delta.
    DELTA_SECONDS = 2.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live = False
        self._running: set[str] = set()
        self._unnamed = 0  # running tool calls whose events carry no id
        self._delta = float("-inf")

    def event(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        with self._lock:
            if kind == "result":
                self._live, self._unnamed = False, 0
                self._running.clear()
                return
            self._live = True
            if kind == "tool_call":
                call, started = data.get("call_id"), data.get("subtype") == "started"
                if isinstance(call, str) and call:
                    (self._running.add if started else self._running.discard)(call)
                else:
                    self._unnamed = max(0, self._unnamed + (1 if started else -1))
            elif kind in ("assistant", "thinking"):
                self._delta = time.monotonic()

    def generating(self) -> bool:
        with self._lock:
            return self._live and (not (self._running or self._unnamed)
                                   or time.monotonic() - self._delta < self.DELTA_SECONDS)


@register_agent("cursor")
def launch_agent(eval_config: dict[str, Any], task_config_dir: str, workspace: str) -> str:
    """
    Launch cursor agent with real-time output streaming.

    Args:
        eval_config: Evaluator settings passed from main (target GPU, run agent settings, _task_id)
        task_config_dir: The task's task.yaml (schema v3) or config.yaml (e2e, schema v2)
        workspace: Workspace directory where the agent will run and read/write files

    Returns:
        str: Combined agent output (stdout plus stderr summary if present)
    """
    AGENT = "cursor-agent"
    agent_config = _load_agent_config(eval_config)
    logger = logging.getLogger(__name__)

    # Check if the command exists
    agent_bin = shutil.which(AGENT)
    if not agent_bin:
        raise RuntimeError(
            f"Command '{AGENT}' not found. Please ensure cursor-agent is installed and in your PATH."
        )
    
    prompt_builder = load_prompt_builder(AgentType.CURSOR, logger)
    prompt = prompt_builder(task_config_dir, workspace, eval_config, logger)

    runtime_python = _runtime_python_path(agent_config)
    prompt = integrate_agent_config(prompt, agent_config, runtime_python)
    configured_model = agent_config.get("model")
    process_env = build_subprocess_env(runtime_python)
    cmd = _build_command(agent_bin, workspace, prompt, agent_config)

    logger.info("Cursor Agent Preflight")
    logger.info(f"  binary: {agent_bin}")
    logger.info(f"  version: {_get_cli_version(agent_bin)}")
    logger.info(f"  workspace: {workspace}")
    logger.info(f"  python_path: {runtime_python}")
    logger.info(f"  model: {configured_model if configured_model else '<cursor CLI default/config>'}")
    logger.info("  effort: <encoded in supported model variants or parameterized model IDs>")
    budget_mode = agent_config["budget_mode"]
    logger.info(f"  budget: {budget_mode} (timeout {agent_config.get('timeout_seconds')}s)")
    logger.info("Running command: %s <prompt>", shlex.join(cmd[:-1]))
    logger.info("=" * 80)
    logger.info("Agent Output (streaming):")
    logger.info("=" * 80)

    # Give the agent a hard stop to avoid blocking downstream tasks if it
    # keeps waiting for interactive input after finishing its work.
    timeout_seconds = int(agent_config.get("timeout_seconds", 300))
    stdout_lines = []
    stderr_lines = []

    def invoke(prompt_text: str, resume_id: str | None, invoke_timeout: float) -> SessionOutcome:
        started = time.monotonic()
        run_cmd = cmd if resume_id is None else _build_command(
            agent_bin, workspace, prompt_text, agent_config, resume_id)
        if resume_id is not None:
            logger.info("Resuming command: %s <prompt>", shlex.join(run_cmd[:-1]))
        # In a limits run the event stream tells when a response is being generated: time that a
        # command queued for a shared GPU does not take off the agent's clock.
        activity = _StreamActivity() if resumes_sessions(budget_mode) else None
        with generation_signal("cursor_event_stream", activity.generating if activity else lambda: False):
            failed_result, result_info, process, timed_out = _run_cursor_process(
                run_cmd, workspace, process_env, invoke_timeout, stdout_lines, stderr_lines, logger,
                activity=activity)
        seconds = time.monotonic() - started
        session_id = result_info.get("session_id") or resume_id
        # Cursor reports token usage for the turn on its result event and no dollars.
        report_agent_usage(
            cost_usd=None, usage=result_info.get("usage"), usage_scope="invocation",
            # Cursor names cache reads and writes beside its input tokens.
            usage_convention="cache_separate",
            session_id=session_id, source="cursor-agent stream-json result",
            model=result_info.get("model") or configured_model, timed_out=timed_out, seconds=seconds,
        )
        return SessionOutcome(
            timed_out=timed_out, returncode=process.returncode, failed=failed_result.is_set(),
            session_id=session_id, seconds=seconds,
        )

    runs = run_sessions(
        invoke, mode=budget_mode, prompt=prompt, timeout_seconds=timeout_seconds, logger=logger,
    )

    # Return combined output
    output = "\n".join(stdout_lines)
    if stderr_lines:
        output += "\n=== STDERR ===\n" + "\n".join(stderr_lines)

    raise_for_sessions(runs, mode=budget_mode, agent_label="Cursor",
                       timeout_seconds=timeout_seconds)
    return output


def _run_cursor_process(cmd, workspace, process_env, timeout_seconds, stdout_lines, stderr_lines, logger,
                        *, label="Cursor agent", stdin=None, activity=None):
    """Run one process that writes cursor-agent's stream-json events; return its raw outcome.

    ``stdin`` is a stream holding the prompt for a CLI that reads it there. ``activity`` is given
    every event of the process's standard output (``_StreamActivity``).
    """
    # Use Popen for real-time output streaming with interactive input support
    process = subprocess.Popen(
        wrap_command(cmd, process_env),
        # Without a prompt stream, keep stdin closed so the agent exits when done
        stdin=subprocess.PIPE if stdin is None else stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=workspace,
        bufsize=1,
        env=process_env,
        start_new_session=True,
    )

    # Close stdin immediately; leaving it attached keeps the agent alive waiting
    # for more user messages even after it reports completion.
    if process.stdin:
        process.stdin.close()

    # Collect output while streaming
    failed_result = threading.Event()
    result_info: dict[str, Any] = {}

    def format_agent_event(data):
        """Convert cursor stream-json payloads into a readable single-line string."""
        if not isinstance(data, dict):
            return str(data)

        event_type = data.get("type")
        if event_type == "result" and (
            data.get("is_error") or str(data.get("subtype", "")).startswith("error")
        ):
            failed_result.set()
        if event_type == "result":
            if isinstance(data.get("session_id"), str):
                result_info["session_id"] = data["session_id"]
            if isinstance(data.get("usage"), dict):
                result_info["usage"] = data["usage"]
        if event_type == "assistant":
            content = data.get("message", {}).get("content", [])
            texts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
            text = " ".join(t.strip() for t in texts if t and t.strip())
            return f"assistant: {text}" if text else "assistant (no text)"

        if event_type == "thinking":
            text = " ".join((data.get("text") or "").split())
            subtype = data.get("subtype")
            # Skip empty deltas to avoid noisy blank lines
            if not text:
                return None
            return f"thinking[{subtype}] {text}" if subtype else f"thinking {text}"

        if event_type == "tool_call":
            subtype = data.get("subtype")
            call = data.get("tool_call") or {}
            call_name = next(iter(call.keys()), "unknown_tool")
            args = call.get(call_name, {}).get("args", {}) if isinstance(call, dict) else {}
            summary = []
            if isinstance(args, dict):
                if "path" in args:
                    summary.append(f"path={args.get('path')}")
                if "command" in args:
                    summary.append(f"cmd={args.get('command')}")
            details = " ".join(summary)
            return f"tool_call[{subtype}] {call_name} {details}".strip()

        if event_type == "user":
            # The CLI repeats the prompt it was given. Its text stays out of the log and of the
            # returned output, like the prompt itself.
            content = (data.get("message") or {}).get("content") or []
            parts = [content] if isinstance(content, str) else [
                part.get("text") for part in content if isinstance(part, dict) and part.get("type") == "text"]
            return f"user message ({sum(len(text) for text in parts if isinstance(text, str))} characters)"

        if event_type == "system":
            model = data.get("model")
            if isinstance(model, str):
                result_info["model"] = model
            if isinstance(data.get("session_id"), str):
                result_info.setdefault("session_id", data["session_id"])
            cwd = data.get("cwd")
            return f"system init model={model} cwd={cwd}"

        # Fallback: compact json
        import json
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    def read_stream(stream, output_list, prefix, log_func):
        """Read from stream in a separate thread to avoid blocking"""
        import json
        import ast
        try:
            for line in iter(stream.readline, ''):
                if not line:
                    break
                raw_line = line.rstrip()

                # Try to parse as JSON (stream-json format)
                try:
                    data = json.loads(raw_line)
                    if activity is not None and output_list is stdout_lines and isinstance(data, dict):
                        activity.event(data)
                    formatted = format_agent_event(data)
                    if formatted:
                        output_list.append(formatted)
                        log_func(f"{prefix} {formatted}")
                    continue
                except json.JSONDecodeError:
                    try:
                        data = ast.literal_eval(raw_line)
                        formatted = format_agent_event(data)
                        if formatted:
                            output_list.append(formatted)
                            log_func(f"{prefix} {formatted}")
                        continue
                    except Exception:
                        pass

                if raw_line.strip():
                    output_list.append(raw_line)
                    log_func(f"{prefix} {raw_line}")
        finally:
            stream.close()

    # Create threads to read stdout and stderr concurrently
    # This allows user interaction to work while we capture output
    stdout_thread = threading.Thread(
        target=read_stream,
        args=(process.stdout, stdout_lines, "[AGENT]", logger.info),
        daemon=True
    )
    stderr_thread = threading.Thread(
        target=read_stream,
        args=(process.stderr, stderr_lines, "[AGENT STDERR]", logger.warning),
        daemon=True
    )

    # Start reading threads
    stdout_thread.start()
    stderr_thread.start()

    # Wait for process to complete
    timed_out = False
    try:
        wait_for_process(process, timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        logger.warning(f"{label} timed out after {timeout_seconds:.0f}s; terminating process")
        _stop_process(process)
    except BaseException:
        _stop_process(process)
        raise

    # Wait for output threads to finish reading
    stdout_thread.join(timeout=1)
    stderr_thread.join(timeout=1)

    # Log stderr summary if present
    if stderr_lines:
        logger.warning("=" * 80)
        logger.warning(f"Agent STDERR captured {len(stderr_lines)} lines")
        logger.warning("=" * 80)

    logger.info("=" * 80)
    logger.info(f"Agent completed with exit code: {process.returncode}")
    logger.info("=" * 80)
    return failed_result, result_info, process, timed_out
