# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import json
import logging
import math
import os
import re
import shlex
import shutil
import stat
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
    SessionOutcome, generation_signal, open_ended_guidance, raise_for_sessions, resolve_budget_mode,
    resumes_sessions, run_sessions, wait_for_process,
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


class _Thread:
    """One session file: how far it is read, the thread's token total and what the thread is doing."""

    def __init__(self, path: Path, counted_from: int) -> None:
        # Bytes before ``counted_from`` were in the file when the launch began.
        self.path, self.counted_from = path, counted_from
        self.offset, self.tail = 0, b""
        # Inside a line too long to keep: what is read is dropped up to the end of that line.
        self.skipping = False
        self.total: dict[str, float] = {}
        self.written = 0.0  # when the file last grew
        self.usage_records = False
        self.idle()

    def idle(self) -> None:
        """No turn is running."""
        self.active = self.response_open = False
        self.outstanding: set[str] = set()
        self.calls = 0

    def note(self, entry: dict[str, Any]) -> dict[str, float] | None:
        """Take one entry of the file. Returns the thread's running token total if the entry has one.

        A turn is a series of model responses. Codex writes the items of a response as they are
        completed, then a ``token_usage_record``; the outputs of the response's tool calls follow, and
        the next response begins when the last of them is in. So a response is being generated from
        the start of the turn, and from the last tool output, until the next usage record.
        """
        kind = entry.get("type")
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        item = payload.get("type")
        if kind == "token_usage_record":
            self.usage_records = True
            # With tool calls and all of their outputs in already, the next response is on its way.
            self.active, self.response_open, self.calls = True, bool(self.calls) and not self.outstanding, 0
        elif kind == "event_msg":
            if item == "task_started":
                self.idle()
                self.active = self.response_open = True
            elif item in _TURN_ENDS:
                self.idle()
            elif item == "token_count":
                total = _running_total(payload)
                if total is not None and total != self.total and not self.usage_records:
                    # A CLI that writes no usage records: the new total marks the end of a response.
                    self.active, self.response_open = True, not self.outstanding
                return total
        elif kind == "response_item":
            call = payload.get("call_id")
            if item in _TOOL_CALLS:
                if isinstance(call, str):
                    self.outstanding.add(call)
                self.calls += 1
                self.active = self.response_open = True
            elif item in _TOOL_OUTPUTS:
                self.outstanding.discard(call)
                if self.active and not self.outstanding:
                    self.response_open = True
            elif item == "reasoning" or (item == "message" and payload.get("role") == "assistant"):
                self.active = self.response_open = True
        return None


class _SessionUsage:
    """Reads the session files Codex writes during one launch: the tokens of every model response, and
    whether a response is being generated.

    ``codex exec --json`` prints usage only when a turn ends, and only that of the thread it runs.
    Every thread keeps a session file (``$CODEX_HOME/sessions/<date>/rollout-<time>-<thread id>.jsonl``),
    and the agents a thread starts are threads with files of their own. A file gets a ``token_count``
    event after every model response, with the thread's running total; what a response used is the
    difference from the total before it.

    Everything the files under ``sessions`` gain during the launch is this task's: a worker has its own
    Codex home and runs one task at a time. What a file held when the launch began was counted by an
    earlier launch, or belongs to another task. Outside a ``limits`` run (``meter`` is ``None``) this
    does nothing.

    The agent can write the Codex home, so nothing there may hold up the launch: only regular files
    are read (``_file_bytes``), a look reads a bounded amount, and the end of a session or of the
    launch waits a bounded time for the files.
    """

    POLL_SECONDS = 0.5
    # A new file is looked for on every this-many-th poll of the background reader.
    DISCOVER_EVERY = 4
    FIND_ATTEMPTS = 40
    # A thread whose file has not grown for this long is not generating: its turn was dropped
    # without an entry that says so.
    STALE_SECONDS = 900.0
    # One look reads at most this many bytes of a file, and the next look goes on from there: a file
    # of any size costs bounded memory, and does not keep a look from the other files.
    READ_BYTES = 8 * 1024 * 1024
    # The longest line that is read. The start of an unfinished line is kept until its end arrives,
    # and must not grow without bound: a longer line is skipped and counted (``long_lines``).
    LINE_BYTES = 1024 * 1024
    # When a session or the launch ends, the files are read to their end for at most this long, and
    # a look that another thread is in the middle of is waited for as long.
    DRAIN_SECONDS = 10.0

    def __init__(self, meter: agent_token_budget.TokenMeter | None, home: Path, logger: logging.Logger) -> None:
        self._meter, self._root, self._logger = meter, Path(home) / "sessions", logger
        # What the launch's threads are doing, for ``generating``. Never held across file I/O.
        self._lock = threading.Lock()
        # One look at the files at a time: the background reader's, or one the end of a session asks for.
        self._looking = threading.Lock()
        self._threads: dict[Path, _Thread] = {}
        self._before: dict[Path, int] = {}
        self._expected: str | None = None
        self._attempts = 0
        self.long_lines = 0
        self._stop = threading.Event()
        self._poller: threading.Thread | None = None
        if meter is not None:
            for path in self._files():
                size = _regular_size(path)
                if size is not None:
                    self._before[path] = size
            self._poller = threading.Thread(target=self._poll_until_closed, daemon=True)
            self._poller.start()

    def follow(self, thread_id: str) -> None:
        """The thread of the session that has just started: warn if no file of it turns up."""
        if self._meter is None or not _THREAD_ID.fullmatch(thread_id):
            return
        with self._lock:
            if thread_id != self._expected:
                self._expected, self._attempts = thread_id, 0

    def poll(self, *, discover: bool = True) -> bool:
        """Look at the session files once and count the responses they have gained. Returns whether
        the look stopped at its bound (``READ_BYTES``) in a file, which may have more to read."""
        if self._meter is None:
            return False
        if not self._looking.acquire(timeout=self.DRAIN_SECONDS):
            # The other look is stuck, on a file system that no longer answers for one. The end of a
            # session, or of the launch, does not wait for it.
            self._logger.warning("A look at the Codex session files under %s has not ended after %.0fs; "
                                 "going on without it", self._root, self.DRAIN_SECONDS)
            return False
        try:
            if discover:
                self._discover()
            more = False
            # Only a look adds threads, so this look sees all of them without the lock.
            for thread in list(self._threads.values()):
                more = self._read(thread) >= self.READ_BYTES or more
            return more
        finally:
            self._looking.release()

    def generating(self) -> bool:
        """Whether a model response is being generated for a thread of this launch."""
        now = time.monotonic()
        with self._lock:
            return any(thread.active and thread.response_open and now - thread.written < self.STALE_SECONDS
                       for thread in self._threads.values())

    def between_sessions(self) -> None:
        """No Codex process is running: whatever its threads were doing has ended with it."""
        self._read_to_the_end()
        with self._lock:
            for thread in self._threads.values():
                thread.idle()

    def close(self) -> None:
        self._stop.set()
        if self._poller is not None:
            self._poller.join(timeout=5)
        self._read_to_the_end()

    def _read_to_the_end(self) -> None:
        """Look until nothing is left to read. For the end of a session, whose last responses have
        to be counted before the session loop compares the count with the limit."""
        deadline, discover = time.monotonic() + self.DRAIN_SECONDS, True
        while self.poll(discover=discover):
            discover = False
            if time.monotonic() >= deadline:
                self._logger.warning("The Codex session files under %s were not read to their end within %.0fs; "
                                     "what they hold beyond that is counted from the report at the end of "
                                     "each turn", self._root, self.DRAIN_SECONDS)
                return

    def _poll_until_closed(self) -> None:
        polls = 0
        while not self._stop.wait(self.POLL_SECONDS):
            self.poll(discover=polls % self.DISCOVER_EVERY == 0)
            polls += 1

    def _files(self) -> list[Path]:
        try:
            return list(self._root.rglob("rollout-*.jsonl"))
        except OSError:
            return []

    def _discover(self) -> None:  # the caller holds the look
        found = {}
        for path in self._files():
            if path in self._threads:
                continue
            before, size = self._before.get(path), _regular_size(path)
            if size is not None and (before is None or size > before):
                found[path] = _Thread(path, before or 0)
        missing = None
        with self._lock:
            self._threads.update(found)
            if self._expected is None or self._attempts >= self.FIND_ATTEMPTS:
                return
            self._attempts += 1
            name = f"-{self._expected}.jsonl"
            if any(path.name.endswith(name) for path in (*self._threads, *self._before)):
                self._expected = None
            elif self._attempts == self.FIND_ATTEMPTS:
                missing = self._expected
        if missing:
            self._logger.warning("No Codex session file for thread %s under %s; its usage is counted "
                                 "from the report at the end of each turn", missing, self._root)

    def _read(self, thread: _Thread) -> int:  # the caller holds the look
        """Take what a session file has gained, up to ``READ_BYTES`` of it. Returns how many bytes."""
        data = _file_bytes(thread.path, thread.offset, self.READ_BYTES)
        if not data:
            return 0
        taken = len(data)
        position = thread.offset - len(thread.tail)  # where the first of these lines begins
        thread.offset += taken
        if thread.skipping:  # the rest of a line that was too long to keep
            _, end, data = data.partition(b"\n")
            thread.skipping, position = not end, thread.offset - len(data)
        lines = (thread.tail + data).split(b"\n")
        thread.tail = lines.pop()  # a line Codex is still writing
        long_lines = 0
        if len(thread.tail) > self.LINE_BYTES:
            thread.tail, thread.skipping, long_lines = b"", True, 1
        responses = []
        with self._lock:
            thread.written = time.monotonic()
            for line in lines:
                during_launch = position >= thread.counted_from
                position += len(line) + 1
                if len(line) > self.LINE_BYTES:
                    # Skipped like one whose end is not read yet: where a look stops does not
                    # decide which lines count.
                    long_lines += 1
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                total = thread.note(entry) if isinstance(entry, dict) else None
                if total is None:
                    continue
                used = {name: max(0.0, value - thread.total.get(name, 0.0)) for name, value in total.items()}
                thread.total = total
                if during_launch and any(used.values()):
                    responses.append(used)
        for used in responses:  # the meter writes its status file: not under the lock
            self._meter.observe(used, convention="cache_included", source="stream")
        if long_lines:
            if not self.long_lines:
                self._logger.warning("A line of more than %d bytes in the Codex session file %s is skipped; "
                                     "further ones are counted without a warning", self.LINE_BYTES, thread.path)
            self.long_lines += long_lines
        return taken


_THREAD_ID = re.compile(r"[0-9A-Za-z][0-9A-Za-z_-]{7,}")
_TURN_ENDS = frozenset({"task_complete", "turn_aborted"})
_TOOL_CALLS = frozenset({"function_call", "custom_tool_call", "local_shell_call"})
_TOOL_OUTPUTS = frozenset({"function_call_output", "custom_tool_call_output", "local_shell_call_output"})


def _regular_size(path: Path) -> int | None:
    """The size of a regular file; ``None`` for anything else at that path, a link included."""
    try:
        status = os.lstat(path)
    except OSError:
        return None
    return status.st_size if stat.S_ISREG(status.st_mode) else None


def _file_bytes(path: Path, offset: int, limit: int) -> bytes:
    """Up to ``limit`` bytes of a regular file from ``offset`` on; nothing for anything else.

    The path lies where the agent can write. A plain ``open`` of a FIFO waits until someone writes
    to it, and a link has another file read in the session file's place. So the path is opened
    without waiting and without following a link, and what was opened is read only if it is a
    regular file.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return b""
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size <= offset:
            return b""
        return os.pread(descriptor, min(limit, status.st_size - offset), offset)
    except OSError:
        return b""
    finally:
        os.close(descriptor)


def _running_total(payload: dict[str, Any]) -> dict[str, float] | None:
    """The thread's running input and output token totals, if a ``token_count`` event carries them."""
    try:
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
    # No sandbox of the CLI's own: the run already sits in the benchmark's container. This is spelled as
    # two configuration overrides. The CLI's bypass flag gives the same access but also sets the approval
    # policy to "never", which an account's managed requirements can forbid; the CLI then rejects every
    # command of the agent. With full access an ordinary shell command needs no approval, so "on-request"
    # does not come up for one. Nobody answers an approval request in a headless run: a call that still
    # raised one would not be approved.
    cmd = [
        agent_bin, "exec", "--json",
        "-c", 'sandbox_mode="danger-full-access"', "-c", 'approval_policy="on-request"',
        "--skip-git-repo-check",
    ]
    # Only a limits run continues an interrupted thread, so only it persists one.
    if not resumes_sessions(resolve_budget_mode(config)):
        cmd.append("--ephemeral")
    # No memory of earlier runs. A benchmark run works with the task package and the runtime, not
    # with the web: the CLI's web search tool is not offered to the model (shell commands are not
    # restricted).
    cmd.extend(["-c", "features.memories=false", "-c", 'web_search="disabled"', "--cd", workspace])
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
    # A session file exists only for a persisted thread, which only a limits run has.
    meter = agent_token_budget.active() if resumes_sessions(budget_mode) else None
    if meter is not None:
        logger.info("  token usage: per response, from the session files under %s", _codex_home(process_env) / "sessions")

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
                session_usage.follow(data["thread_id"])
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
        session_usage.between_sessions()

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

    # In a limits run: usage per response from the session files of the launch's threads; the turn
    # report comes too late and leaves out the agents the thread started. The files also tell when
    # a response is being generated, which is time that a command queued for a shared GPU does not
    # take off the agent's clock.
    session_usage = _SessionUsage(meter, _codex_home(process_env), logger)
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
        with generation_signal("codex_session_files", session_usage.generating):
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
