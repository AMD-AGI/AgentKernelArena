# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Run the pinned Qwen Code headless CLI in an Arena task workspace.

What the launcher relies on in the CLI is stated where it is used, and summarized with its evidence
in ``agents/qwen_code/README.md``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

import yaml

from agents import register_agent
from agents.run_budget import append_run_budget
from src import model_gateway
from src.agent_sandbox import wrap_command
from src.module_registration import AgentType, load_prompt_builder
from src.process_control import stop_process_group as _stop_process_group
from src.prompts.agent_budget import iteration_budget_guidance
from src.runtime_env import build_subprocess_env
from src.tools import agent_token_budget
from src.tools.agent_cost import normalize_usage, report_agent_usage
from src.tools.agent_time_budget import (
    SessionOutcome, generation_signal, open_ended_guidance, raise_for_sessions, resolve_budget_mode,
    resumes_sessions, run_sessions, wait_for_process,
)


# Arena's own names for the endpoint and its key. The CLI never sees them: it reads the endpoint
# from the settings file this launcher writes and the key from ``_KEY_ENV``.
ENDPOINT_ENV = "QWEN_BASE_URL"
CREDENTIAL_ENV = "QWEN_API_KEY"
# The variable the provider entry of the settings file names as the place of its key (``envKey``).
_KEY_ENV = "OPENAI_API_KEY"
# The CLI refuses OpenAI-compatible auth without a key. A self-served endpoint ignores this one.
_PLACEHOLDER_KEY = "not-needed"
# Settings of the host for this CLI and for the SDKs it wraps must not change a run.
_STRIPPED_PREFIXES = ("QWEN_", "OPENAI_", "DASHSCOPE_", "GEMINI_")
# The CLI's entry script prints this variable as its version when it is set.
_STRIPPED_NAMES = ("CLI_VERSION",)
# What the launcher sets after the inherited settings are gone. Telemetry and usage statistics off
# (the second also stops the models.dev catalog download, which has its own switch as well), HTTP
# 429 and 529 retried for as long as it takes, and no warning line about the approval mode.
_SWITCHES = {
    "QWEN_USAGE_STATISTICS_ENABLED": "false",
    "QWEN_TELEMETRY_ENABLED": "false",
    "QWEN_CODE_MODELS_DEV_REFRESH": "off",
    "QWEN_CODE_UNATTENDED_RETRY": "1",
    "QWEN_CODE_SUPPRESS_YOLO_WARNING": "1",
}
# A fixed limit on one response's output tokens, for ``max_tokens``.
_OUTPUT_LIMIT_ENV = "QWEN_CODE_MAX_OUTPUT_TOKENS"
# The version of the settings file format of the pinned CLI; a file that states it is not migrated.
_SETTINGS_VERSION = 4
REASONING_EFFORTS = ("off", "low", "high", "xhigh")
# The CLI speaks chat completions to the endpoint and maps the provider's numbers one to one:
# input_tokens is prompt_tokens (cached tokens included; cache_read_input_tokens repeats them) and
# output_tokens is completion_tokens (reasoning included).
_USAGE_CONVENTION = "cache_included"
# The usage of a result message is the session's running total: a resumed session replays the usage
# it had recorded before it adds to it.
_USAGE_SCOPE = "session"
# How the CLI writes a failed model request as text. The pinned release ends such a session with an
# error result and a non-zero exit code; a final text of this form is treated as a failure as well.
_API_ERROR_PREFIX = "[API Error:"
_RUN_SETTINGS = (
    "model", "reasoning_effort", "base_url", "api_key_header", "context_window", "max_tokens",
    "max_iterations", "timeout_seconds", "python_path", "budget_mode",
)


def _load_config(eval_config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = yaml.safe_load(Path(__file__).with_name("agent_config.yaml").read_text())
    if not isinstance(config, dict):
        raise ValueError("Qwen Code agent_config.yaml must be a mapping")
    overrides = (eval_config or {}).get("agent", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("Qwen Code agent must be a mapping")
    for name in _RUN_SETTINGS:
        if name in overrides:
            config[name] = overrides[name]
    for name in ("cli_version", "model"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"Qwen Code {name} must be a nonempty string")
    for name in ("timeout_seconds", "max_iterations"):
        value = config.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Qwen Code {name} must be a positive integer")
    for name in ("context_window", "max_tokens"):
        value = config.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"Qwen Code {name} must be a positive integer or null")
    if config.get("reasoning_effort") not in REASONING_EFFORTS:
        raise ValueError(f"Qwen Code reasoning_effort must be one of {list(REASONING_EFFORTS)}")
    base_url = config.get("base_url")
    if base_url is not None and (not isinstance(base_url, str) or not re.match(r"https?://\S+$", base_url)):
        raise ValueError("Qwen Code base_url must be an http(s) URL or null")
    header = config.get("api_key_header")
    if header is not None and (not isinstance(header, str) or not re.fullmatch(r"[A-Za-z0-9-]+", header)):
        raise ValueError("Qwen Code api_key_header must be a header name or null")
    config["budget_mode"] = resolve_budget_mode(config)
    return config


def _environment(config: dict[str, Any]) -> tuple[dict[str, str], str | None, bool]:
    """The CLI's environment, the endpoint ``QWEN_BASE_URL`` names, and whether ``QWEN_API_KEY`` is set."""
    env = build_subprocess_env(config.get("python_path"))
    endpoint = env.get(ENDPOINT_ENV, "").strip() or None
    key = env.get(CREDENTIAL_ENV, "").strip()
    # Do not inherit a host endpoint, model, sandbox, home or telemetry choice.
    for name in list(env):
        if name.startswith(_STRIPPED_PREFIXES) or name in _STRIPPED_NAMES:
            del env[name]
    env.update(_SWITCHES)
    env[_KEY_ENV] = key or _PLACEHOLDER_KEY
    if config.get("max_tokens") is not None:
        env[_OUTPUT_LIMIT_ENV] = str(config["max_tokens"])
    return env, endpoint, bool(key)


def _preflight(config: dict[str, Any], env: dict[str, str]) -> tuple[str, str]:
    binary = shutil.which("qwen", path=env.get("PATH"))
    if binary is None:
        raise RuntimeError(
            "qwen not found; install the pinned version described in agents/qwen_code/README.md"
        )
    # The CLI reports the version of an update it has installed under its home, when there is one.
    # An empty home makes it report the installed package, which is what a launch runs.
    with tempfile.TemporaryDirectory(prefix="aka-qwen-version-") as home:
        try:
            result = subprocess.run(
                [binary, "--version"], env={**env, "QWEN_HOME": home, "QWEN_RUNTIME_DIR": home},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            result = None
    version = result.stdout.strip() if result is not None else ""
    if result is None or result.returncode != 0 or version != config["cli_version"]:
        # Do not echo arbitrary CLI output, which may include credentials.
        raise RuntimeError(
            "Qwen Code CLI version does not match cli_version in "
            "agents/qwen_code/agent_config.yaml; reinstall the pinned version"
        )
    return binary, version


def check_installation() -> str:
    """Offline Docker preflight: the binary and its version, and which of the endpoint and key are set."""
    config = _load_config()
    env, endpoint, has_key = _environment(config)
    _, version = _preflight(config, env)
    where = "set" if config.get("base_url") or endpoint else f"not set (name it in agent.base_url or {ENDPOINT_ENV})"
    key = "present" if has_key else "not set (a placeholder is sent)"
    return f"qwen_version={version} endpoint={where} api_key={key} (API access not checked)"


def _reasoning(effort: str) -> dict[str, Any]:
    """How ``reasoning_effort`` reaches the model: the one place that knows the request fields.

    A server that applies the model's chat template (vLLM, SGLang) passes ``chat_template_kwargs`` to
    it, and the template takes the level as ``reasoning_effort``. The CLI's reasoning profile for
    these servers only switches thinking on and off (``enable_thinking``), so the level is sent in
    ``extra_body``, which the CLI copies into every request. ``off`` also switches the profile off:
    the template reads either as no thinking.
    """
    settings: dict[str, Any] = {"extra_body": {"chat_template_kwargs": {"reasoning_effort": effort}}}
    if effort == "off":
        settings["reasoning"] = False
    return settings


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    """The CLI's user settings for one launch; ``config["base_url"]`` is the endpoint it talks to."""
    generation = _reasoning(config["reasoning_effort"])
    if config.get("context_window") is not None:
        generation["contextWindowSize"] = config["context_window"]
    # A provider entry is complete in itself: the CLI takes no generation setting for it from
    # elsewhere. The key stays in the environment; the entry names the variable.
    provider = {
        "id": config["model"], "name": config["model"], "baseUrl": config["base_url"], "envKey": _KEY_ENV,
        "capabilities": {"reasoning": {"profile": "qwen-chat-template"}},
        "generationConfig": generation,
    }
    return {
        "$version": _SETTINGS_VERSION,
        # Sessions are recorded so that an interrupted one can be continued; nothing updates itself.
        "general": {"enableAutoUpdate": False, "chatRecording": True},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "ide": {"enabled": False},
        # No background model work beside the task: memory extraction and consolidation, skill review.
        "memory": {"enableManagedAutoMemory": False, "enableManagedAutoDream": False, "enableAutoSkill": False},
        "model": {"name": config["model"], "catalogRefresh": False},
        "security": {"auth": {"selectedType": "openai"}},
        # The task workspace is the boundary, not the CLI's own sandbox. 0 removes the default
        # timeout of a shell command; a benchmark run is not cut off after two minutes. A benchmark
        # run works with the task package and the runtime, not with the web: the CLI's own web tools
        # are not offered to the model. (Shell commands are not restricted.)
        "tools": {"sandbox": False, "shell": {"defaultTimeoutMs": 0}, "exclude": ["web_fetch", "web_search"]},
        "modelProviders": {"openai": [provider]},
    }


def _command(binary: str, model: str, resume_id: str | None) -> list[str]:
    """The headless command line; the prompt arrives on standard input."""
    command = [binary, "--auth-type", "openai", "--model", model,
               "--approval-mode", "yolo", "--output-format", "stream-json"]
    if resume_id is not None:
        command.extend(["--resume", resume_id])
    return command


def _side_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Say "no thinking" one way in the requests the CLI makes beside the conversation.

    To compress a long history, and for its other requests of that kind, the CLI switches thinking off
    with ``enable_thinking: false`` and still copies ``extra_body`` into the request, so the configured
    level arrives with it. A server whose chat template takes both refuses the pair (SGLang answers a
    Qwen4 request with HTTP 400, "conflict thinking settings"), the compression fails, and the session
    ends as soon as its history no longer fits. The level of such a request becomes ``off``, the same
    two fields ``_reasoning`` sends for ``reasoning_effort: off``.
    """
    kwargs = request.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or kwargs.get("enable_thinking") is not False:
        return None
    if kwargs.get("reasoning_effort") in (None, "off"):
        return None
    return {**request, "chat_template_kwargs": {**kwargs, "reasoning_effort": "off"}}


def _route_through_gateway(config: dict[str, Any], upstream: str, env: dict[str, str]) -> dict[str, Any]:
    """Point the provider entry at the model gateway of this launch.

    A ``budget_mode: limits`` task has a gateway that counts the requests; any other launch starts one
    of its own. Every launch needs it for ``_side_request``, and ``api_key_header`` needs it to send the
    CLI's key under the header name the endpoint takes it in.
    """
    local = model_gateway.endpoint(upstream, api_key_header=config.get("api_key_header"),
                                   request_filter=_side_request)
    if local is None:
        return {**config, "base_url": upstream}
    model_gateway.reach_directly(env)
    return {**config, "base_url": local, "model_gateway_upstream": model_gateway.recordable_url(upstream)}


class _Stream:
    """What the stream-json output of one CLI process says: its session, usage and how it ended.

    Read on the output thread, so the task's meter is given at construction, not looked up per line.
    """

    def __init__(self, meter: agent_token_budget.TokenMeter | None = None) -> None:
        self._meter = meter
        self._seen: set[str] = set()
        self.session_id: str | None = None
        self.model: str | None = None
        self.result: dict[str, Any] | None = None
        self.responses = 0
        self.summed: dict[str, float | int] = {}

    def line(self, text: str) -> None:
        try:
            event = json.loads(text)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        session = event.get("session_id")
        if self.session_id is None and isinstance(session, str) and session.strip():
            self.session_id = session
        kind = event.get("type")
        if kind == "assistant":
            self._response(event.get("message"))
        elif kind == "result":
            self.result = event

    def _response(self, message: Any) -> None:
        """One model response, of the main conversation or of a sub-agent, with the provider's usage."""
        if not isinstance(message, dict):
            return
        if isinstance(message.get("model"), str) and message["model"]:
            self.model = message["model"]
        usage = normalize_usage(message.get("usage"))
        if not any(usage.values()):
            return
        identity = message.get("id")
        if isinstance(identity, str) and identity:
            if identity in self._seen:
                return
            self._seen.add(identity)
        self.responses += 1
        for name, value in usage.items():
            self.summed[name] = self.summed.get(name, 0) + value
        if self._meter is not None:
            self._meter.observe(usage, convention=_USAGE_CONVENTION, source="stream")

    def failure(self) -> str | None:
        """Why the process did not end as a finished agent turn; ``None`` when it did.

        The exit code alone is not taken as proof: a session that ends with code 0 and a result
        that is an error, empty, or the text of a failed model request has not finished its turn.
        """
        result = self.result
        if result is None:
            return "no result message"
        if result.get("is_error") or str(result.get("subtype", "")).startswith("error"):
            return "error result"
        text = result.get("result")
        if not isinstance(text, str) or not text.strip():
            return "empty result"
        if text.lstrip().startswith(_API_ERROR_PREFIX):
            return "model API error reported as the result"
        return None


def _session_usage(stream: _Stream, earlier: dict[str, Any] | None) -> tuple[dict[str, Any] | None, bool]:
    """The session's running usage total after this process, and whether the CLI stated it.

    ``earlier`` is the total the session had reported before this process. A process that was stopped
    before its result message (a limit, a crash), or whose result does not go on from ``earlier``,
    leaves the responses its stream showed: added to ``earlier`` they are a lower bound, because
    requests the CLI makes beside the conversation appear in no assistant message.
    """
    stated = normalize_usage((stream.result or {}).get("usage"))
    behind = any(stated[name] < value for name, value in (earlier or {}).items() if name in stated)
    if any(stated.values()) and not behind:
        return stated, True
    if not stream.responses and not earlier:
        return None, False
    total = dict(earlier or {})
    for name, value in stream.summed.items():
        total[name] = total.get(name, 0) + value
    return total, False


def _run(
    command: list[str], workspace: Path, state: Path, env: dict[str, str], timeout: float,
    logger: logging.Logger, *, model: str | None = None, resume_id: str | None = None,
    totals: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, SessionOutcome]:
    """Run one headless process and stop its tool children before returning.

    ``totals`` holds the usage each session of this launch last reported, and is updated.
    """
    started = time.monotonic()
    outputs: dict[str, list[str]] = {"stdout": [], "stderr": []}
    secret = env.get(_KEY_ENV, "")
    if secret == _PLACEHOLDER_KEY:
        secret = ""
    stream = _Stream(agent_token_budget.active())

    def capture(source, name: str) -> None:
        with source, (state / f"{name}.log").open("w", encoding="utf-8") as log:
            for line in source:
                if name == "stdout":
                    stream.line(line)
                redacted = line.replace(secret, "[REDACTED]") if secret else line
                outputs[name].append(redacted)
                log.write(redacted)
                log.flush()
                logger.info("[Qwen Code %s] %s", name, redacted.rstrip()[:500])

    # File-backed stdin avoids argv length limits and blocking writes of large prompts.
    with (state / "prompt.txt").open(encoding="utf-8") as prompt:
        process = subprocess.Popen(
            wrap_command(command, env), cwd=workspace, env=env, stdin=prompt,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            start_new_session=True,
        )
    threads = [
        threading.Thread(target=capture, args=(process.stdout, "stdout"), daemon=True),
        threading.Thread(target=capture, args=(process.stderr, "stderr"), daemon=True),
    ]
    for thread in threads:
        thread.start()
    timed_out = False
    session_id = resume_id
    try:
        wait_for_process(process, timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        _stop_process_group(process)
        for thread in threads:
            thread.join(timeout=5)
        # A process that fails before it names its session was still asked to continue that one.
        session_id = stream.session_id or resume_id
        usage, stated = _session_usage(stream, (totals or {}).get(session_id or ""))
        if totals is not None and session_id and usage:
            totals[session_id] = usage
        report_agent_usage(
            usage=usage, usage_scope=_USAGE_SCOPE, usage_convention=_USAGE_CONVENTION, session_id=session_id,
            source="qwen_code stream-json " + ("result" if stated else "responses"),
            model=stream.model or model, timed_out=timed_out, seconds=time.monotonic() - started,
            complete=stated,
        )
    failure = None if timed_out else stream.failure()
    if failure:
        logger.warning("Qwen Code session did not end as a finished turn (%s); exit code %s",
                       failure, process.returncode)
    output = "".join(outputs["stdout"]) + "".join(outputs["stderr"])
    return output, SessionOutcome(
        timed_out=timed_out, returncode=process.returncode, failed=failure is not None,
        session_id=session_id, seconds=time.monotonic() - started,
    )


@register_agent("qwen_code")
def launch_agent(eval_config: dict, task_config_dir: str, workspace: str) -> str:
    config = _load_config(eval_config)
    env, endpoint, has_key = _environment(config)
    upstream = (config.get("base_url") or endpoint or "").rstrip("/")
    if not upstream:
        raise RuntimeError(
            f"Qwen Code needs the endpoint of the model: set agent.base_url in the run config or {ENDPOINT_ENV}"
        )
    # The endpoint is written to the launch's records in the task workspace, and the model gateway
    # forwards the CLI's own headers, not what a URL holds. The message does not repeat the URL.
    if model_gateway.carries_credentials(upstream):
        raise ValueError(
            f"Qwen Code {'base_url' if config.get('base_url') else ENDPOINT_ENV} must not carry a user name or "
            f"password; the endpoint's key belongs in {CREDENTIAL_ENV}"
        )
    binary, version = _preflight(config, env)
    logger = logging.getLogger(__name__)
    if not has_key:
        logger.info("%s is not set; the CLI sends a placeholder key, which a self-served endpoint ignores",
                    CREDENTIAL_ENV)
    root = Path(workspace).resolve(strict=True)
    builder = load_prompt_builder(AgentType.QWEN_CODE, logger)
    prompt = builder(task_config_dir, str(root), eval_config, logger)
    open_ended = open_ended_guidance(config["budget_mode"], config["timeout_seconds"])
    if open_ended:
        # Limits mode: one text states the limits, how to read them and how the run ends.
        prompt = prompt.rstrip() + open_ended
    else:
        prompt = append_run_budget(prompt.rstrip() + iteration_budget_guidance(config["max_iterations"]),
                                   config["timeout_seconds"])
    prompt += (
        f"\n\nUse this Python interpreter: `{env['AGENT_KERNEL_ARENA_PYTHON']}`. "
        "Run pytest through that interpreter with `-m pytest`.\n"
    )
    # Fresh for each task launch/retry; only this launch's continuations share it.
    state = Path(tempfile.mkdtemp(prefix=".qwen_code-", dir=root))
    home = state / "home"
    home.mkdir()
    # Settings, credentials, memory and session records of the CLI all live under its home.
    env["QWEN_HOME"] = env["QWEN_RUNTIME_DIR"] = str(home)
    # Outside a limits task there is no gateway: the launch starts one for its own length. So does a
    # limits task that turned the task's gateway off, and there the launch's own one still tells
    # when a response is being generated, which a command queued for a shared GPU does not take off
    # the agent's clock.
    own_gateway = model_gateway.active() is None
    with model_gateway.serving(None, log_path=state / model_gateway.LOG_NAME, offer=own_gateway) as gateway:
        if gateway is None or not resumes_sessions(config["budget_mode"]):
            return _launch(config, upstream, env, binary, version, root, state, has_key, prompt, logger)
        with generation_signal("model_gateway", gateway.busy):
            return _launch(config, upstream, env, binary, version, root, state, has_key, prompt, logger)


def _launch(config: dict[str, Any], upstream: str, env: dict[str, str], binary: str, version: str, root: Path,
            state: Path, has_key: bool, prompt: str, logger: logging.Logger) -> str:
    endpoint_source = "agent.base_url" if config.get("base_url") else ENDPOINT_ENV
    config = _route_through_gateway(config, upstream, env)
    (state / "home" / "settings.json").write_text(json.dumps(_settings(config), indent=2) + "\n", encoding="utf-8")
    (state / "invocation.json").write_text(json.dumps({
        "cli_version": version, "agent_config": config, "endpoint_source": endpoint_source,
        "api_key": "present" if has_key else "placeholder",
    }, indent=2) + "\n", encoding="utf-8")
    logger.info("Qwen Code version=%s model=%s state=%s", version, config["model"], state)
    outputs: list[str] = []
    totals: dict[str, dict[str, Any]] = {}

    def invoke(prompt_text: str, resume_id: str | None, timeout: float) -> SessionOutcome:
        # Preserve the iterations-mode artifact paths. Each limits-mode session gets its own
        # prompt and logs and uses the same isolated home, where the CLI keeps the session.
        invocation = state
        if resumes_sessions(config["budget_mode"]):
            invocation = state / f"session-{len(outputs) + 1:04d}"
            invocation.mkdir()
            (invocation / "invocation.json").write_text(json.dumps({
                "resume_session_id": resume_id, "timeout_seconds": timeout,
            }, indent=2) + "\n", encoding="utf-8")
        (invocation / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        output, outcome = _run(_command(binary, config["model"], resume_id), root, invocation, env, timeout,
                               logger, model=config["model"], resume_id=resume_id, totals=totals)
        outputs.append(output)
        if resume_id is not None and outcome.session_id != resume_id:
            raise RuntimeError(f"Qwen Code resumed a different session; see {invocation}")
        return outcome

    runs = run_sessions(
        invoke, mode=config["budget_mode"], prompt=prompt,
        timeout_seconds=config["timeout_seconds"], logger=logger,
    )
    raise_for_sessions(runs, mode=config["budget_mode"], agent_label="Qwen Code",
                       timeout_seconds=config["timeout_seconds"])
    return "\n".join(outputs)
