# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Launch the Grok Build CLI (``grok``) for one task.

The command line and the output handling follow the CLI's own headless-mode
guide. The prompt goes in on stdin: as an argument it is limited in size, and
one that starts with ``-`` is refused as an unknown option. The ``stream-json``
output is the event stream the Cursor Agent CLI writes, so the Cursor
launcher's reader is used for it. A run that fails writes no ``result`` event:
the error is on stderr and the exit code is not zero.
"""
import logging
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from agents import register_agent
from agents.prompt_input import prompt_input
from agents.cursor.launch_agent import (
    _get_cli_version, _run_cursor_process, _runtime_python_path, integrate_agent_config,
)
from src.module_registration import AgentType, load_prompt_builder
from src.runtime_env import build_subprocess_env
from src.tools.agent_cost import report_agent_usage
from src.tools.agent_time_budget import (
    DEFAULT_BUDGET_MODE, SessionOutcome, raise_for_sessions, resolve_budget_mode, run_sessions,
)

AGENT = "grok"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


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
    effort = config.get("effort")
    if effort is not None and effort not in EFFORTS:
        raise ValueError(f"agent.effort must be one of {list(EFFORTS)} or null, got {effort!r}")
    config["budget_mode"] = resolve_budget_mode(config)
    if config["budget_mode"] != DEFAULT_BUDGET_MODE:
        # Continuing a session and counting its tokens have not been observed with this CLI.
        raise ValueError(
            f"agent.budget_mode {config['budget_mode']!r} is not supported by grok_build; "
            f"use {DEFAULT_BUDGET_MODE!r}"
        )
    return config


def _build_command(agent_bin: str, workspace: str, config: dict[str, Any]) -> list[str]:
    cmd = [
        agent_bin, "--output-format", "stream-json",
        # Nobody answers a permission prompt in a headless run.
        "--always-approve",
        # The run uses the installed version, and nothing kept from an earlier session.
        "--no-auto-update", "--no-memory",
        # The prompt is sent as given, not read as a slash command.
        "--verbatim",
        "--cwd", workspace,
    ]
    if config.get("model"):
        cmd.extend(["--model", config["model"]])
    if config.get("effort"):
        cmd.extend(["--reasoning-effort", config["effort"]])
    # Headless mode; with no prompt after it, the prompt is read from stdin.
    cmd.append("--single")
    return cmd


@register_agent("grok_build")
def launch_agent(eval_config: dict[str, Any], task_config_dir: str, workspace: str) -> str:
    """Run one Grok Build session in ``workspace`` and return its combined output."""
    agent_config = _load_agent_config(eval_config)
    logger = logging.getLogger(__name__)

    agent_bin = shutil.which(AGENT)
    if not agent_bin:
        raise RuntimeError(
            f"Command '{AGENT}' not found. Please ensure the Grok Build CLI is installed and in your PATH."
        )

    prompt_builder = load_prompt_builder(AgentType.GROK_BUILD, logger)
    prompt = prompt_builder(task_config_dir, workspace, eval_config, logger)

    runtime_python = _runtime_python_path(agent_config)
    prompt = integrate_agent_config(prompt, agent_config, runtime_python)
    configured_model = agent_config.get("model")
    process_env = build_subprocess_env(runtime_python)
    cmd = _build_command(agent_bin, workspace, agent_config)

    logger.info("Grok Build Preflight")
    logger.info(f"  binary: {agent_bin}")
    logger.info(f"  version: {_get_cli_version(agent_bin)}")
    logger.info(f"  workspace: {workspace}")
    logger.info(f"  python_path: {runtime_python}")
    logger.info(f"  model: {configured_model if configured_model else '<grok CLI default/config>'}")
    logger.info(f"  effort: {agent_config.get('effort') or '<model default>'}")
    budget_mode = agent_config["budget_mode"]
    logger.info(f"  budget: {budget_mode} (timeout {agent_config.get('timeout_seconds')}s)")
    logger.info("Running command: %s < <prompt>", shlex.join(cmd))
    logger.info("=" * 80)
    logger.info("Agent Output (streaming):")
    logger.info("=" * 80)

    timeout_seconds = int(agent_config["timeout_seconds"])
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    def invoke(prompt_text: str, resume_id: str | None, invoke_timeout: float) -> SessionOutcome:
        started = time.monotonic()
        with prompt_input(prompt_text) as stream:
            failed_result, result_info, process, timed_out = _run_cursor_process(
                cmd, workspace, process_env, invoke_timeout, stdout_lines, stderr_lines, logger,
                label="Grok Build", stdin=stream)
        seconds = time.monotonic() - started
        session_id = result_info.get("session_id")
        # The result event carries the turn's token counts and no dollars.
        report_agent_usage(
            cost_usd=None, usage=result_info.get("usage"), usage_scope="invocation",
            # Cache reads and writes are named beside the input tokens.
            usage_convention="cache_separate",
            session_id=session_id, source="grok stream-json result",
            model=result_info.get("model") or configured_model, timed_out=timed_out, seconds=seconds,
        )
        return SessionOutcome(
            timed_out=timed_out, returncode=process.returncode, failed=failed_result.is_set(),
            session_id=session_id, seconds=seconds,
        )

    runs = run_sessions(
        invoke, mode=budget_mode, prompt=prompt, timeout_seconds=timeout_seconds, logger=logger,
    )

    output = "\n".join(stdout_lines)
    if stderr_lines:
        output += "\n=== STDERR ===\n" + "\n".join(stderr_lines)

    raise_for_sessions(runs, mode=budget_mode, agent_label="Grok Build",
                       timeout_seconds=timeout_seconds)
    return output
