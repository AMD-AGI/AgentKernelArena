# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import json
import logging
import math
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from agents import register_agent
from agents.prompt_input import prompt_input
from agents.run_budget import append_run_budget
from agents.stream_log import StreamLog
from src.agent_sandbox import wrap_command
from src.module_registration import AgentType, load_prompt_builder
from src.process_control import stop_process_group as _stop_process
from src.prompts.agent_budget import iteration_budget_guidance
from src.runtime_env import build_subprocess_env
from src.tools import agent_token_budget
from src.tools.agent_cost import report_agent_usage
from src.tools.agent_time_budget import (
    SessionOutcome, open_ended_guidance, raise_for_sessions, resolve_budget_mode, resumes_sessions,
    run_sessions, wait_for_process,
)


def _load_agent_config(eval_config: dict[str, Any]) -> dict[str, Any]:
    """Resolve defaults plus run-level settings, independently of task files."""
    with Path(__file__).with_name("agent_config.yaml").open() as f:
        config = yaml.safe_load(f) or {}
    overrides = eval_config.get("agent", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("agent must be a mapping")
    for key in ("model", "effort", "timeout_seconds", "max_iterations", "python_path", "budget_mode"):
        if key in overrides:
            config[key] = overrides[key]
    timeout = config.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("agent.timeout_seconds must be a positive integer")
    for key in ("model", "effort"):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"agent.{key} must be a nonempty string or null")
    config["budget_mode"] = resolve_budget_mode(config)
    return config


class _SessionUsage:
    """Feeds the task's token meter from the session file Codex keeps for a thread, one response at a time.

    ``codex exec --json`` prints usage only when a turn ends. The session file
    (``$CODEX_HOME/sessions/<date>/rollout-<time>-<thread id>.jsonl``) gets a ``token_count`` event after
    every model response, with the thread's running total; what a response used is the difference from
    the total before it. The file of a resumed thread begins with the responses of its earlier sessions,
    which were counted then. Without a token budget (``meter`` is ``None``) this does nothing.
    """

    POLL_SECONDS = 0.5
    FIND_ATTEMPTS = 40

    def __init__(self, meter: agent_token_budget.TokenMeter | None, home: Path, logger: logging.Logger) -> None:
        self._meter, self._root, self._logger = meter, Path(home) / "sessions", logger
        self._lock = threading.Lock()
        self._thread_id: str | None = None
        self._path: Path | None = None
        self._offset, self._tail, self._attempts = 0, b"", 0
        self._total: dict[str, float] = {}
        self._stop = threading.Event()
        self._poller: threading.Thread | None = None
        if meter is not None:
            self._poller = threading.Thread(target=self._poll_until_closed, daemon=True)
            self._poller.start()

    def follow(self, thread_id: str, *, resumed: bool) -> None:
        """Follow ``thread_id`` from here on. For a resumed thread call this before the session starts:
        what its file holds by then is where counting begins."""
        if self._meter is None or not _THREAD_ID.fullmatch(thread_id):
            return
        with self._lock:
            if thread_id == self._thread_id:
                return
            self._thread_id, self._path = thread_id, None
            self._offset, self._tail, self._attempts, self._total = 0, b"", 0, {}
            if resumed:
                self._read(count=False)

    def poll(self) -> None:
        """Count the responses the session file has gained."""
        if self._meter is None:
            return
        with self._lock:
            if self._thread_id is not None:
                self._read(count=True)

    def close(self) -> None:
        self._stop.set()
        if self._poller is not None:
            self._poller.join(timeout=5)
        self.poll()

    def _poll_until_closed(self) -> None:
        while not self._stop.wait(self.POLL_SECONDS):
            self.poll()

    def _find(self) -> Path | None:
        if self._attempts >= self.FIND_ATTEMPTS:
            return None
        self._attempts += 1
        try:
            found = sorted(self._root.rglob(f"rollout-*-{self._thread_id}.jsonl"))
        except OSError:
            found = []
        if not found and self._attempts == self.FIND_ATTEMPTS:
            self._logger.warning("No Codex session file for thread %s under %s; its usage is counted "
                                 "from the report at the end of each turn", self._thread_id, self._root)
        return found[-1] if found else None

    def _read(self, *, count: bool) -> None:  # the caller holds the lock
        if self._path is None:
            self._path = self._find()
            if self._path is None:
                return
        try:
            with self._path.open("rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except OSError:
            return
        self._offset += len(data)
        lines = (self._tail + data).split(b"\n")
        self._tail = lines.pop()  # a line Codex is still writing
        for line in lines:
            total = _running_total(line)
            if total is None:
                continue
            used = {name: max(0.0, value - self._total.get(name, 0.0)) for name, value in total.items()}
            self._total = total
            if count and any(used.values()):
                self._meter.observe(used, convention="cache_included", source="stream")


_THREAD_ID = re.compile(r"[0-9A-Za-z][0-9A-Za-z_-]{7,}")


def _running_total(line: bytes) -> dict[str, float] | None:
    """The thread's running input and output token totals, if ``line`` is a ``token_count`` event with them."""
    if b'"token_count"' not in line:
        return None
    try:
        data = json.loads(line)
        payload = data["payload"]
        if data["type"] != "event_msg" or payload["type"] != "token_count":
            return None
        usage = payload["info"]["total_token_usage"]
        total = {name: float(usage[name]) for name in ("input_tokens", "output_tokens")}
    except (ValueError, KeyError, TypeError):
        return None
    return total if all(math.isfinite(value) and value >= 0 for value in total.values()) else None


def _codex_home(process_env: dict[str, str]) -> Path:
    return Path(process_env.get("CODEX_HOME") or Path(process_env.get("HOME") or Path.home()) / ".codex")


def _session_state_home(process_env: dict[str, str]) -> str:
    """Create the private directory for the SQLite files of one launch's sessions and name it to the CLI.

    Codex records a persisted thread in state databases under ``sqlite_home`` and refuses to resume a
    thread it has no record of (``thread/resume failed: list_turns is not supported yet``). A confined
    agent can write only its workspace, its home and the temporary directory, and two defaults lie
    outside them. The operator's Codex configuration may put ``sqlite_home`` anywhere, for example on a
    local disk when the home directory is a network filesystem. And creating the databases needs a
    temporary file, which SQLite puts in ``/var/tmp`` unless ``SQLITE_TMPDIR`` or ``TMPDIR`` names
    another directory. When it cannot write either one, the CLI runs without state databases and
    reports nothing. A launch that may resume its session therefore names both locations itself: one
    directory in the agent's temporary directory, used by this launch's sessions only and removed with
    the launch. The returned path is passed as ``sqlite_home``; ``SQLITE_TMPDIR`` is set in
    ``process_env``.
    """
    state_home = tempfile.mkdtemp(prefix="aka-codex-state-", dir=process_env.get("TMPDIR") or None)
    process_env["SQLITE_TMPDIR"] = state_home
    return state_home


def _build_command(
    agent_bin: str, workspace: str, prompt: str | None, config: dict[str, Any],
    resume_id: str | None = None, state_home: str | None = None,
) -> list[str]:
    """Build literal argv; None selects stdin prompt transport without a shell."""
    cmd = [
        agent_bin, "exec", "--json",
        "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
    ]
    # Only time and token budgets resume a thread, so only they persist one.
    if not resumes_sessions(resolve_budget_mode(config)):
        cmd.append("--ephemeral")
    cmd.extend(["-c", "features.memories=false", "--cd", workspace])
    if state_home:
        cmd.extend(["-c", f"sqlite_home={json.dumps(state_home)}"])
    if config.get("model"):
        cmd.extend(["--model", config["model"]])
    if config.get("effort"):
        cmd.extend(["-c", f'model_reasoning_effort={json.dumps(config["effort"])}'])
    if resume_id:
        cmd.extend(["resume", resume_id])
    cmd.extend(["--", "-" if prompt is None else prompt])
    return cmd


def integrate_agent_config(
    prompt: str,
    agent_config: dict[str, Any],
    python_path: str | None,
) -> str:
    """Append agent-specific guidance to the prompt."""
    open_ended = open_ended_guidance(resolve_budget_mode(agent_config))
    if open_ended:
        prompt = prompt.rstrip() + open_ended
    else:
        guidance = iteration_budget_guidance(agent_config.get("max_iterations"))
        if guidance:
            prompt = prompt.rstrip() + guidance
    prompt = append_run_budget(prompt, agent_config.get("timeout_seconds"))
    if python_path:
        prompt = prompt.rstrip() + (
            f"\n\nUse this Python interpreter: `{python_path}`. "
            f"When running pytest, use `{python_path} -m pytest` instead of bare `pytest`."
        )
    return prompt


def _format_codex_event(raw_line: str) -> str:
    """Convert Codex JSONL events into readable log lines.

    Modern `codex exec --json` (>=0.x item-based stream) emits a thread/turn/item
    envelope, e.g.::

        {"type":"item.completed","item":{"type":"agent_message","text":"..."}}
        {"type":"item.started","item":{"type":"command_execution","command":"...","status":"in_progress"}}
        {"type":"turn.completed","usage":{...}}

    The assistant's final answer lives at ``item.text`` of an ``item.completed``
    event whose ``item.type == "agent_message"``. Older binaries used flat
    ``assistant_message``/``assistant`` events or a nested ``msg`` envelope; those
    are kept as fallbacks so logs stay readable across Codex versions.
    """
    try:
        data = json.loads(raw_line)
    except json.JSONDecodeError:
        return raw_line

    if not isinstance(data, dict):
        return raw_line

    ev_type = data.get("type", "")

    # --- Current item-based envelope -------------------------------------
    if ev_type in {"item.started", "item.completed", "item.updated"}:
        item = data.get("item") or {}
        if isinstance(item, dict):
            item_type = item.get("type", "")
            if item_type == "agent_message":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    return f"assistant: {text.strip()}"
            elif item_type == "reasoning":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    return f"reasoning: {text.strip()}"
            elif item_type == "command_execution":
                command = item.get("command", "")
                status = item.get("status", "")
                exit_code = item.get("exit_code")
                tail = f" exit={exit_code}" if exit_code is not None else ""
                return f"command[{status}] {command}{tail}".strip()
            elif item_type == "mcp_tool_call":
                server = item.get("server", "")
                tool = item.get("tool", "")
                status = item.get("status", "")
                return f"mcp_tool[{status}] {server}.{tool}".strip()
            elif item_type == "file_change":
                return f"file_change[{item.get('status', '')}]".strip()
            elif item_type == "error":
                return f"error: {item.get('message', raw_line)}"
        return raw_line

    if ev_type == "turn.completed":
        usage = data.get("usage")
        if isinstance(usage, dict):
            return (
                "turn.completed usage "
                f"in={usage.get('input_tokens')} out={usage.get('output_tokens')}"
            )
        return raw_line

    if ev_type in {"turn.failed", "error"}:
        err = data.get("error") or data.get("message")
        if isinstance(err, dict):
            err = err.get("message", err)
        return f"{ev_type}: {err}" if err else raw_line

    if ev_type in {"thread.started", "turn.started"}:
        return raw_line

    # --- Legacy fallbacks (older Codex binaries) -------------------------
    # Nested `msg` envelope: {"msg":{"type":"agent_message","message":"..."}}
    msg = data.get("msg")
    if isinstance(msg, dict) and msg.get("type") in {"agent_message", "assistant_message"}:
        text = msg.get("message") or msg.get("text")
        if isinstance(text, str) and text.strip():
            return f"assistant: {text.strip()}"

    # Oldest flat events.
    if ev_type in {"assistant_message", "assistant"}:
        message = data.get("message", {})
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return f"assistant: {content.strip()}"
        text = data.get("text")
        if isinstance(text, str) and text.strip():
            return f"assistant: {text.strip()}"

    text = data.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()

    return raw_line


def _get_codex_version(agent_cmd: str, env: dict[str, str] | None = None) -> str:
    """Best-effort Codex CLI version lookup for logging."""
    try:
        result = subprocess.run(
            [agent_cmd, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            env=env,
        )
    except Exception:
        return "unknown"

    text = (result.stdout or result.stderr or "").strip()
    return text or "unknown"


@register_agent("codex")
def launch_agent(eval_config: dict[str, Any], task_config_dir: str, workspace: str) -> str:
    """
    Launch Codex CLI in non-interactive mode with streaming output capture.

    Args:
        eval_config: Evaluator settings passed from main
        task_config_dir: The task's task.yaml (schema v3) or config.yaml (e2e, schema v2)
        workspace: Workspace directory where the agent runs

    Returns:
        Combined stdout/stderr output captured from Codex CLI.
    """
    AGENT = "codex"
    codex_bin = shutil.which(AGENT)
    if not codex_bin:
        raise RuntimeError(
            f"Command '{AGENT}' not found. Please ensure Codex CLI is installed and in your PATH."
        )

    agent_config = _load_agent_config(eval_config)

    logger = logging.getLogger(__name__)
    process_env = build_subprocess_env(agent_config.get("python_path"))
    prompt_builder = load_prompt_builder(AgentType.CODEX, logger)
    prompt = prompt_builder(task_config_dir, workspace, eval_config, logger)
    prompt = integrate_agent_config(
        prompt,
        agent_config,
        process_env.get("AGENT_KERNEL_ARENA_PYTHON"),
    )
    configured_model = agent_config.get("model")
    configured_effort = agent_config.get("effort")

    logger.info("Codex Preflight")
    logger.info(f"  codex_binary: {codex_bin}")
    logger.info(f"  codex_version: {_get_codex_version(codex_bin, process_env)}")
    logger.info(f"  workspace: {workspace}")
    logger.info(f"  python_path: {process_env.get('AGENT_KERNEL_ARENA_PYTHON', '<unset>')}")
    if configured_model:
        logger.info(f"  model: {configured_model} (resolved run setting)")
    else:
        logger.info("  model: <codex CLI default/config> (not explicitly set)")
    logger.info(f"  effort: {configured_effort if configured_effort else '<codex config default>'} (model_reasoning_effort)")
    budget_mode = agent_config["budget_mode"]
    logger.info(f"  budget: {budget_mode} (timeout {agent_config.get('timeout_seconds')}s)")
    if agent_token_budget.active() is not None:
        logger.info("  token usage: per response, from the session file under %s", _codex_home(process_env) / "sessions")

    timeout_seconds = int(agent_config.get("timeout_seconds", 600))
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    # One private event log per session: StreamLog creates each stream file once.
    event_logs: list[StreamLog] = []

    def invoke(prompt_text: str, resume_id: str | None, invoke_timeout: float) -> SessionOutcome:
        started = time.monotonic()
        # Continuations use the same stdin prompt transport as the first session.
        run_cmd = cmd if resume_id is None else _build_command(
            codex_bin, workspace, None, agent_config, resume_id, state_home)
        if resume_id is not None:
            logger.info("Resuming command: %s <stdin prompt>", shlex.join(run_cmd))
            session_usage.follow(resume_id, resumed=True)
        event_log = StreamLog(workspace, "codex", logger, env=process_env)
        event_logs.append(event_log)
        with prompt_input(prompt_text) as stream:
            process = subprocess.Popen(
                wrap_command(run_cmd, process_env), stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=workspace, bufsize=1, env=process_env, start_new_session=True,
            )

        failed_turn = threading.Event()
        run_info: dict[str, Any] = {}

        def record_event(raw_line: str) -> None:
            """Thread id for resume, and the latest turn.completed usage.

            Codex reports no dollars. turn.completed.usage is the thread's
            running token total (seeded from the rollout on resume), so only the
            latest value is kept; the cost tool reads it as a session meter.
            """
            try:
                data = json.loads(raw_line)
            except json.JSONDecodeError:
                return
            if not isinstance(data, dict):
                return
            if data.get("type") == "thread.started" and isinstance(data.get("thread_id"), str):
                run_info["session_id"] = data["thread_id"]
                session_usage.follow(data["thread_id"], resumed=resume_id is not None)
            elif data.get("type") == "turn.completed" and isinstance(data.get("usage"), dict):
                run_info["usage"] = data["usage"]

        def read_stream(stream, output_list, prefix, log_func):
            try:
                with event_log.open("stdout" if output_list is stdout_lines else "stderr") as record:
                    for line in iter(stream.readline, ""):
                        raw_line = record(line).rstrip()
                        if not raw_line.strip():
                            continue
                        if prefix == "[AGENT]":
                            record_event(raw_line)
                        formatted = _format_codex_event(raw_line)
                        if formatted.startswith("turn.failed:"):
                            failed_turn.set()
                        output_list.append(formatted)
                        log_func(f"{prefix} {formatted[:240]}")
            finally:
                stream.close()

        stdout_thread = threading.Thread(
            target=read_stream,
            args=(process.stdout, stdout_lines, "[AGENT]", logger.info),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=read_stream,
            args=(process.stderr, stderr_lines, "[AGENT STDERR]", logger.warning),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        timed_out = False
        try:
            wait_for_process(process, invoke_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            logger.warning(f"Codex agent timed out after {invoke_timeout:.0f}s; terminating process")
            _stop_process(process)
        except BaseException:
            _stop_process(process)
            raise

        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)
        session_usage.poll()

        if stderr_lines:
            logger.warning("=" * 80)
            logger.warning(f"Agent STDERR captured {len(stderr_lines)} lines")
            logger.warning("=" * 80)

        logger.info("=" * 80)
        logger.info(f"Agent completed with exit code: {process.returncode}")
        logger.info("=" * 80)
        seconds = time.monotonic() - started
        session_id = run_info.get("session_id") or resume_id
        report_agent_usage(
            cost_usd=None, usage=run_info.get("usage"), usage_scope="session", usage_convention="cache_included",
            session_id=session_id, source="codex exec --json turn.completed",
            model=configured_model, timed_out=timed_out, seconds=seconds,
        )
        return SessionOutcome(
            timed_out=timed_out, returncode=process.returncode, failed=failed_turn.is_set(),
            session_id=session_id, seconds=seconds,
        )

    # In a token-budget task: usage per response from the session file; the turn report comes too late.
    session_usage = _SessionUsage(agent_token_budget.active(), _codex_home(process_env), logger)
    # A thread can be resumed only with the state databases of the session that created it.
    state_home = _session_state_home(process_env) if resumes_sessions(budget_mode) else None
    try:
        cmd = _build_command(codex_bin, workspace, None, agent_config, state_home=state_home)
        if state_home:
            logger.info("  session state: %s (sqlite_home and SQLITE_TMPDIR; removed after this launch)", state_home)
        logger.info("Running command: %s <stdin prompt>", shlex.join(cmd))
        logger.info("=" * 80)
        logger.info("Agent Output (streaming):")
        logger.info("=" * 80)
        runs = run_sessions(
            invoke, mode=budget_mode, prompt=prompt, timeout_seconds=timeout_seconds, logger=logger,
        )
    finally:
        session_usage.close()
        if state_home:
            shutil.rmtree(state_home, ignore_errors=True)

    output = "\n".join(stdout_lines)
    if stderr_lines:
        output += "\n=== STDERR ===\n" + "\n".join(stderr_lines)
    raise_for_sessions(runs, mode=budget_mode, agent_label="Codex",
                       timeout_seconds=timeout_seconds, failed_event="turn")
    for event_log in event_logs:
        if event_log.error:
            raise RuntimeError(event_log.error)
    return output
