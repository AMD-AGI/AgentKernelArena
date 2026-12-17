"""Offline adapter regression tests; the fake CLI never contacts a model or GPU."""

import importlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import pytest
import yaml

from src.module_registration import (
    AgentType, load_agent_launcher, load_post_processing_handler, load_prompt_builder,
)
from src.postprocessing import general_post_processing
from src.prompt_builder import prompt_builder


launcher = importlib.import_module("agents.qwen_code.launch_agent")

ENDPOINT = "https://qwen.example/serving/v1"
# One model response of the fake CLI, in the field names of the CLI's stream.
RESPONSE = {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 40, "total_tokens": 110}


def _times(count):
    return {name: value * count for name, value in RESPONSE.items()}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    config = launcher._load_config()
    monkeypatch.setenv("QWEN_API_KEY", "private-test-key")
    monkeypatch.setenv("QWEN_BASE_URL", ENDPOINT)
    # Settings of the host that must not reach the CLI.
    monkeypatch.setenv("QWEN_HOME", str(tmp_path / "host-history"))
    monkeypatch.setenv("QWEN_SANDBOX", "docker")
    monkeypatch.setenv("QWEN_CODE_SYSTEM_SETTINGS_PATH", str(tmp_path / "host-system-settings.json"))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://inherited.example/v1")
    monkeypatch.setenv("OPENAI_MODEL", "inherited-model")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "inherited-dashscope-key")
    monkeypatch.setenv("GEMINI_API_KEY", "inherited-gemini-key")
    monkeypatch.setenv("CLI_VERSION", "9.9.9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    binary = bin_dir / "qwen"
    binary.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys, time
if sys.argv[1:] == ["--version"]:
    # The real entry script prints CLI_VERSION when it is set, and the version of an update under its home.
    home = pathlib.Path(os.environ["QWEN_HOME"])
    print(os.environ.get("CLI_VERSION") or ("stale-home" if any(home.iterdir()) else
                                            os.environ.get("FAKE_QWEN_VERSION", "0.30.1")))
    sys.exit(0)
payload = sys.stdin.read()
home = pathlib.Path(os.environ["QWEN_HOME"])
settings = json.loads((home / "settings.json").read_text())
history_path = home / "history.json"
resume_id = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else None
mode = os.environ.get("FAKE_QWEN_MODE")
if resume_id is None:
    history = {"sessionId": "fixture-session", "prompts": [], "usage": {}}
elif not history_path.exists() or json.loads(history_path.read_text())["sessionId"] != resume_id:
    print("No saved session found with that id", file=sys.stderr)
    sys.exit(23)
else:
    history = json.loads(history_path.read_text())
history["prompts"].append(payload)
turn = len(history["prompts"])
key = os.environ.get("OPENAI_API_KEY")
observed = {
    "argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": payload, "settings": settings,
    "qwen_home": os.environ["QWEN_HOME"], "runtime_dir": os.environ.get("QWEN_RUNTIME_DIR"),
    "key_is_the_test_key": key == "private-test-key",
    "placeholder_key": None if key == "private-test-key" else key,
    "inherited": {name: os.environ.get(name) for name in (
        "QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_SANDBOX", "QWEN_CODE_SYSTEM_SETTINGS_PATH", "OPENAI_BASE_URL",
        "OPENAI_MODEL", "DASHSCOPE_API_KEY", "GEMINI_API_KEY", "CLI_VERSION")},
    "switches": {name: os.environ.get(name) for name in (
        "QWEN_USAGE_STATISTICS_ENABLED", "QWEN_TELEMETRY_ENABLED", "QWEN_CODE_MODELS_DEV_REFRESH",
        "QWEN_CODE_UNATTENDED_RETRY", "QWEN_CODE_SUPPRESS_YOLO_WARNING", "QWEN_CODE_MAX_OUTPUT_TOKENS")},
    "no_proxy": os.environ.get("NO_PROXY"),
    "gpu": os.environ.get("HIP_VISIBLE_DEVICES"),
    "python": os.environ["AGENT_KERNEL_ARENA_PYTHON"],
    "arena_context": os.environ.get("ARENA_TASK_CONTEXT"),
    "validation_context": os.environ.get("ARENA_VALIDATION_CONTEXT"),
    "arena_phase": os.environ.get("ARENA_EVAL_PHASE"),
    "history_length": turn,
}
pathlib.Path("observed.json").write_text(json.dumps(observed))
with pathlib.Path("observed.jsonl").open("a") as log:
    log.write(json.dumps(observed) + "\\n")

def emit(event):
    print(json.dumps(event), flush=True)

session = {}
if mode != "missing_id":
    session = {"session_id": "wrong-session" if mode == "wrong_id" and resume_id else history["sessionId"]}
model = settings["model"]["name"]
emit({"type": "system", "subtype": "init", "model": model, "cwd": os.getcwd(), **session})
response = {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 40, "total_tokens": 110}

def respond(index, parent=None):
    message = {"id": f"response-{turn}-{index}", "type": "message", "role": "assistant", "model": model,
               "content": [{"type": "text", "text": "working"}], "usage": response}
    emit({"type": "assistant", "uuid": f"event-{turn}-{index}", "parent_tool_use_id": parent,
          "message": message, **session})
    history["usage"] = {name: history["usage"].get(name, 0) + value for name, value in response.items()}
    history_path.write_text(json.dumps(history))

respond(1)
# The same response again, as a stream may repeat one message for each of its blocks.
emit({"type": "assistant", "uuid": f"event-{turn}-1b", "parent_tool_use_id": None, **session,
      "message": {"id": f"response-{turn}-1", "role": "assistant", "model": model, "content": [],
                  "usage": response}})
# A message that carries no usage: the CLI reports zeros where the provider sent none.
emit({"type": "assistant", "uuid": f"event-{turn}-0", "parent_tool_use_id": None, **session,
      "message": {"id": f"response-{turn}-0", "role": "assistant", "model": model, "content": [],
                  "usage": {"input_tokens": 0, "output_tokens": 0}}})
if mode == "timeout_first" or (mode == "timeout_resume" and resume_id):
    time.sleep(30)
respond(2, parent="sub-agent-call")  # a sub-agent's response
if mode == "lost_history":
    history_path.unlink()
first = resume_id is None
result = {"type": "result", "subtype": "success", "is_error": False, "duration_ms": 1, "num_turns": 2,
          "result": "finished", "usage": history["usage"], **session}
if mode == "api_error" and first:
    result["result"] = "[API Error: 502 the endpoint is unavailable]"
if mode == "empty_result" and first:
    result["result"] = ""
if mode == "error_result" and first:
    del result["result"]
    result.update(subtype="error_during_execution", is_error=True, error={"message": "model request failed"})
if mode == "stale_usage" and not first:
    result["usage"] = {name: 0 for name in response}
if not (mode == "no_result" and first):
    emit(result)
print("diagnostic " + os.environ["OPENAI_API_KEY"], file=sys.stderr)
exit_code = os.environ.get("FAKE_QWEN_RESUME_EXIT" if resume_id else "FAKE_QWEN_FIRST_EXIT", "0")
sys.exit(int(os.environ.get("FAKE_QWEN_EXIT", exit_code)))
''')
    binary.chmod(0o700)
    workspace = tmp_path / "task with spaces"
    workspace.mkdir()
    return config, binary, workspace


def _observations(workspace):
    return [json.loads(line) for line in (workspace / "observed.jsonl").read_text().splitlines()]


def _state(workspace):
    state, = workspace.glob(".qwen_code-*")
    return state


def _fixed_prompt(monkeypatch, text="task"):
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: text)


def _scripted_sessions(monkeypatch, durations):
    """Use real fake-CLI processes but a deterministic clock for their budget, pauses included."""
    from src.tools import agent_time_budget

    def run(invoke, **settings):
        elapsed = 0.0
        remaining_durations = iter(durations)

        def measured(*args):
            nonlocal elapsed
            outcome = invoke(*args)
            elapsed += next(remaining_durations)
            return outcome

        def pause(seconds):
            nonlocal elapsed
            elapsed += seconds

        return agent_time_budget.run_sessions(measured, clock=lambda: elapsed, sleep=pause, **settings)

    monkeypatch.setattr(launcher, "run_sessions", run)


def _task_meter(policy=None):
    """What the task runner gives a ``limits`` launch: the task's meter."""
    from src.tools import agent_token_budget

    return agent_token_budget.metering(agent_token_budget.TokenMeter(policy))


def test_registration_and_shared_routes():
    agent = AgentType.from_string("qwen_code")
    assert AgentType.from_string("qwen-code") == agent
    logger = logging.getLogger(__name__)
    assert load_agent_launcher(agent, logger) is launcher.launch_agent
    assert load_prompt_builder(agent, logger) is prompt_builder
    assert load_post_processing_handler(agent, logger) is general_post_processing


def test_launch_passes_full_prompt_isolates_state_and_redacts_key(runtime, monkeypatch, caplog):
    config, binary, workspace = runtime
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    # Exceeds Linux's single-argument limit, and contains shell metacharacters.
    original_prompt = "Optimize kernel $(touch forbidden); `literal` 中文\n" * 5000
    calls = []

    def build(task, root, evaluation, logger):
        calls.append((task, root, evaluation))
        return original_prompt

    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: build)
    with caplog.at_level(logging.INFO):
        result = launcher.launch_agent({"target_gpu_model": "MI300"}, "task/config.yaml", str(workspace))
    observed = json.loads((workspace / "observed.json").read_text())
    assert calls == [("task/config.yaml", str(workspace), {"target_gpu_model": "MI300"})]
    assert observed["prompt"].startswith(original_prompt.rstrip())
    assert "you must iterate up to 3 versions" in observed["prompt"]
    assert f"budget for this agent invocation is {config['timeout_seconds']} seconds" in observed["prompt"]
    assert observed["prompt"].rstrip().endswith("Run pytest through that interpreter with `-m pytest`.")
    assert observed["cwd"] == str(workspace)
    # The whole command line: nothing of the prompt, the endpoint or the key is on it.
    assert observed["argv"] == ["--auth-type", "openai", "--model", config["model"],
                                "--approval-mode", "yolo", "--output-format", "stream-json"]
    assert observed["gpu"] == "0"
    assert observed["python"] == sys.executable
    assert not (workspace / "forbidden").exists()

    # The CLI's home is a fresh directory of this launch, inside the task workspace.
    home = Path(observed["qwen_home"])
    state = home.parent
    assert state.parent == workspace and state.name.startswith(".qwen_code-")
    assert observed["runtime_dir"] == str(home)
    # Nothing of the host's CLI, SDK or endpoint settings reaches the process.
    assert observed["inherited"] == dict.fromkeys(observed["inherited"])
    assert observed["key_is_the_test_key"]
    assert observed["switches"] == {
        "QWEN_USAGE_STATISTICS_ENABLED": "false", "QWEN_TELEMETRY_ENABLED": "false",
        "QWEN_CODE_MODELS_DEV_REFRESH": "off", "QWEN_CODE_UNATTENDED_RETRY": "1",
        "QWEN_CODE_SUPPRESS_YOLO_WARNING": "1", "QWEN_CODE_MAX_OUTPUT_TOKENS": None,
    }
    # Every launch goes through a gateway on this machine, around any proxy; it knows the endpoint.
    assert "127.0.0.1" in observed["no_proxy"].split(",")
    local = observed["settings"]["modelProviders"]["openai"][0]["baseUrl"]
    assert local.startswith("http://127.0.0.1:") and local != ENDPOINT

    assert observed["settings"] == json.loads((home / "settings.json").read_text()) == {
        "$version": 4,
        "general": {"enableAutoUpdate": False, "chatRecording": True},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "ide": {"enabled": False},
        "memory": {"enableManagedAutoMemory": False, "enableManagedAutoDream": False, "enableAutoSkill": False},
        "model": {"name": "qwen4-35b-a3b", "catalogRefresh": False},
        "security": {"auth": {"selectedType": "openai"}},
        "tools": {"sandbox": False, "shell": {"defaultTimeoutMs": 0}, "exclude": ["web_fetch", "web_search"]},
        "modelProviders": {"openai": [{
            "id": "qwen4-35b-a3b", "name": "qwen4-35b-a3b", "baseUrl": local, "envKey": "OPENAI_API_KEY",
            "capabilities": {"reasoning": {"profile": "qwen-chat-template"}},
            "generationConfig": {"extra_body": {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}},
        }]},
    }
    invocation = json.loads((state / "invocation.json").read_text())
    assert invocation["cli_version"] == config["cli_version"] == "0.30.1"
    assert invocation["endpoint_source"] == "QWEN_BASE_URL" and invocation["api_key"] == "present"
    assert invocation["agent_config"]["base_url"] == local
    assert invocation["agent_config"]["model_gateway_upstream"] == ENDPOINT

    assert "private-test-key" not in result + caplog.text
    assert "[REDACTED]" in result
    for artifact in state.rglob("*"):
        if artifact.is_file():
            assert "private-test-key" not in artifact.read_text()

    launcher.launch_agent({}, "task/config.yaml", str(workspace))
    second = json.loads((workspace / "observed.json").read_text())
    assert second["qwen_home"] != observed["qwen_home"]
    assert second["history_length"] == 1
    assert (state / "stdout.log").exists()  # Retry preserves the first invocation.


def test_run_settings_reach_the_command_line_and_the_settings_file(runtime, monkeypatch):
    defaults, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    launcher.launch_agent({"agent": {
        "template": "qwen_code", "model": "served-name", "reasoning_effort": "off",
        "base_url": "http://node-7:8000/v1/", "context_window": 262144, "max_tokens": 16384,
        "timeout_seconds": 45, "max_iterations": 1, "cli_version": "not-an-allowed-run-override",
    }}, "unused", str(workspace))
    observed = json.loads((workspace / "observed.json").read_text())
    assert observed["argv"][:4] == ["--auth-type", "openai", "--model", "served-name"]
    assert observed["switches"]["QWEN_CODE_MAX_OUTPUT_TOKENS"] == "16384"
    provider, = observed["settings"]["modelProviders"]["openai"]
    assert provider["id"] == "served-name" and provider["baseUrl"].startswith("http://127.0.0.1:")
    # The record names the endpoint by its scheme, host, port and path.
    recorded = json.loads((_state(workspace) / "invocation.json").read_text())["agent_config"]
    assert recorded["model_gateway_upstream"] == "http://node-7:8000/v1"
    # "off" is said both ways a served chat template may read it.
    assert provider["generationConfig"] == {
        "extra_body": {"chat_template_kwargs": {"reasoning_effort": "off"}},
        "reasoning": False, "contextWindowSize": 262144,
    }
    assert observed["settings"]["model"]["name"] == "served-name"
    assert "iterate up to 1 versions" in observed["prompt"]
    assert "budget for this agent invocation is 45 seconds" in observed["prompt"]
    invocation = json.loads((_state(workspace) / "invocation.json").read_text())
    assert invocation["endpoint_source"] == "agent.base_url"
    assert invocation["agent_config"]["timeout_seconds"] == 45
    assert invocation["cli_version"] == defaults["cli_version"]
    assert launcher._load_config() == defaults


def test_an_endpoint_without_a_key_gets_a_placeholder(runtime, monkeypatch, caplog):
    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.delenv("QWEN_API_KEY")
    with caplog.at_level(logging.INFO):
        output = launcher.launch_agent({}, "unused", str(workspace))
    observed = json.loads((workspace / "observed.json").read_text())
    assert observed["placeholder_key"] == "not-needed"
    assert "QWEN_API_KEY is not set" in caplog.text
    assert "[REDACTED]" not in output and "diagnostic not-needed" in output
    assert json.loads((_state(workspace) / "invocation.json").read_text())["api_key"] == "placeholder"
    assert "api_key=not set (a placeholder is sent)" in launcher.check_installation()


def test_a_launch_needs_an_endpoint(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.delenv("QWEN_BASE_URL")
    monkeypatch.setattr(launcher, "_preflight", lambda *args: pytest.fail("the CLI was reached"))
    with pytest.raises(RuntimeError, match="set agent.base_url in the run config or QWEN_BASE_URL"):
        launcher.launch_agent({}, "unused", str(workspace))
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("source", ["base_url", "QWEN_BASE_URL"])
def test_an_endpoint_with_credentials_in_its_url_is_refused(runtime, monkeypatch, source):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "_preflight", lambda *args: pytest.fail("the CLI was reached"))
    url = "https://user:url-secret@qwen.example/serving/v1"
    settings = {}
    if source == "base_url":
        settings["base_url"] = url
    else:
        monkeypatch.setenv("QWEN_BASE_URL", url)
    with pytest.raises(ValueError, match=f"{source} must not carry a user name or password") as refused:
        launcher.launch_agent({"agent": settings}, "unused", str(workspace))
    assert "url-secret" not in str(refused.value)  # the message does not repeat the URL
    assert not list(workspace.iterdir())


def test_preflight_checks_the_pinned_version_without_a_model_call(runtime, monkeypatch):
    _, _, workspace = runtime
    status = launcher.check_installation()
    assert status == "qwen_version=0.30.1 endpoint=set api_key=present (API access not checked)"
    assert not list(workspace.iterdir())
    # The endpoint may come from the run config, so its absence is reported, not refused.
    monkeypatch.delenv("QWEN_BASE_URL")
    assert "endpoint=not set (name it in agent.base_url or QWEN_BASE_URL)" in launcher.check_installation()
    monkeypatch.setenv("FAKE_QWEN_VERSION", "0.30.0")
    with pytest.raises(RuntimeError, match="CLI version does not match") as error:
        launcher.check_installation()
    assert "0.30.0" not in str(error.value)  # CLI output is never echoed
    with pytest.raises(RuntimeError, match="CLI version does not match"):
        launcher.launch_agent({"agent": {"base_url": ENDPOINT}}, "unused", str(workspace))
    assert not list(workspace.iterdir())


def test_missing_cli(runtime, monkeypatch):
    monkeypatch.setattr(launcher.shutil, "which", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="qwen not found"):
        launcher.check_installation()


def test_cli_failure_is_not_treated_as_completed(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.setenv("FAKE_QWEN_EXIT", "17")
    _fixed_prompt(monkeypatch)
    with pytest.raises(RuntimeError, match="exited with code 17"):
        launcher.launch_agent({}, "unused", str(workspace))
    assert (_state(workspace) / "stderr.log").exists()


@pytest.mark.parametrize("mode", ["api_error", "empty_result", "error_result", "no_result"])
def test_a_session_that_exits_zero_without_a_finished_turn_is_a_failure(runtime, monkeypatch, caplog, mode):
    """Exit code 0 alone does not show that the turn finished."""
    _, _, workspace = runtime
    monkeypatch.setenv("FAKE_QWEN_MODE", mode)
    _fixed_prompt(monkeypatch)
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="reported a failed result"):
        launcher.launch_agent({}, "unused", str(workspace))
    assert "did not end as a finished turn" in caplog.text
    assert len(_observations(workspace)) == 1


@pytest.mark.parametrize("mode", ["timeout", "success_with_child"])
def test_tool_processes_are_stopped_before_return(tmp_path, mode):
    state = tmp_path / "state"
    state.mkdir()
    (state / "prompt.txt").write_text("task")
    child_code = "import time; time.sleep(2); open('escaped', 'w').write('bad'); time.sleep(30)"
    result = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "done",
                         "session_id": "direct-session"})
    code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "print('started', flush=True); "
        + ("time.sleep(30)" if mode == "timeout" else f"print({result!r}); sys.exit(0)")
    )
    started = time.monotonic()
    output, outcome = launcher._run(
        [sys.executable, "-c", code], tmp_path, state, dict(os.environ), 1, logging.getLogger(__name__),
    )
    assert outcome.timed_out is (mode == "timeout")
    assert "started" in output
    if mode != "timeout":
        assert outcome.ok and outcome.session_id == "direct-session"
    # Wait past the child's write deadline even if it was reaped immediately.
    time.sleep(max(0, 2.2 - (time.monotonic() - started)))
    assert not (tmp_path / "escaped").exists()


def test_v2_prompt_context_reaches_cli(runtime, monkeypatch):
    _, _, workspace = runtime
    config_path = workspace / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "schema_version": 2,
        "candidate": {"language": "hip", "editable": ["kernel.hip"]},
        "evaluation": {"runner": ["python3", "evaluate.py"]},
    }))
    (workspace / "README.md").write_text("Preserve the fixture operator contract.")
    (workspace / "kernel.hip").write_text("// fixture candidate\n")
    (workspace / "evaluate.py").write_text("# Declared action path; this test only invokes the fake CLI.\n")
    task_context = str(workspace.parent / "agent_context.json")
    validation_context = str(workspace.parent / "validation_context.json")
    monkeypatch.setenv("ARENA_TASK_CONTEXT", task_context)
    monkeypatch.setenv("ARENA_VALIDATION_CONTEXT", validation_context)
    monkeypatch.setenv("ARENA_EVAL_PHASE", "candidate_evaluation")
    launcher.launch_agent({
        "target_gpu_model": "MI355X", "_task_id": "fixture/materialized-task",
        "agent": {"template": "qwen_code", "timeout_seconds": 45, "max_iterations": 1},
    }, str(config_path), str(workspace))
    observed = json.loads((workspace / "observed.json").read_text())
    assert observed["arena_context"] == task_context
    assert observed["validation_context"] == validation_context
    assert observed["arena_phase"] == "candidate_evaluation"
    assert "Task: fixture/materialized-task" in observed["prompt"]
    assert "Preserve the fixture operator contract." in observed["prompt"]
    assert "python3 evaluate.py candidate correctness" in observed["prompt"]
    assert "ARENA_EVAL_RESULT" in observed["prompt"]


@pytest.mark.parametrize("overrides", [
    {"timeout_seconds": 0}, {"timeout_seconds": True}, {"max_iterations": -1},
    {"model": ""}, {"reasoning_effort": "invalid"}, {"reasoning_effort": "max"}, {"reasoning_effort": None},
    {"context_window": 0}, {"context_window": "1m"}, {"max_tokens": -5}, {"max_tokens": True},
    {"base_url": "qwen.example/v1"}, {"base_url": ""}, {"base_url": 8000},
    {"base_url": "https://user:password@qwen.example/v1"}, {"base_url": "https://qwen.example:port/v1"},
    {"budget_mode": "token"}, {"budget_mode": "time"}, {"budget_mode": "tokens"},
    {"budget_mode": ""}, {"budget_mode": False},
    {"api_key_header": "two words"}, {"api_key_header": ""}, {"api_key_header": 3},
    "not-a-mapping", [], False,
])
def test_invalid_run_settings_fail_before_cli(runtime, monkeypatch, overrides):
    _, _, workspace = runtime

    def unexpected_preflight(*args):
        pytest.fail("Invalid run settings reached the CLI")
    monkeypatch.setattr(launcher, "_preflight", unexpected_preflight)
    with pytest.raises(ValueError):
        launcher.launch_agent({"agent": overrides}, "unused", str(workspace))


def test_limits_mode_is_one_session_whose_usage_is_metered_and_reported(runtime, monkeypatch):
    from src.tools import agent_time_budget, agent_token_budget
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch, "original task")
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600, "max_iterations": 2}}
    collector = AgentCostCollector(agent="qwen_code", task_name="fixture/task")
    meter = agent_token_budget.TokenMeter({"output_tokens": 250000})
    with agent_token_budget.metering(meter), agent_time_budget.recording() as record:
        collector.wrap(launcher.launch_agent)(eval_config=config, task_config_dir="unused", workspace=str(workspace))
    observed, = _observations(workspace)  # the agent ended its session with time left: it is not resumed
    assert "--resume" not in observed["argv"]
    assert "## Budget" in observed["prompt"] and "no fixed number of versions" in observed["prompt"]
    assert "1 h (3600 seconds) of agent time" in observed["prompt"]
    assert "250,000 output tokens" in observed["prompt"]
    assert "iterate up to" not in observed["prompt"]
    assert "budget for this agent invocation" not in observed["prompt"]
    assert "Use this Python interpreter" in observed["prompt"]
    assert record["stop_reason"] == "agent_stopped"
    assert [run["session_id"] for run in record["sessions"]] == ["fixture-session"]
    # Two responses, one of them a sub-agent's; the repeated message and the one without usage add nothing.
    # Cached tokens are part of the input tokens and are not added to them.
    assert meter.used() == {"context_tokens": 200, "output_tokens": 20}
    attempt = collector.attempt()
    report, = attempt["invocations"]
    assert report["usage"] == _times(2) and report["complete"] is True
    assert report["usage_scope"] == "session" and report["usage_convention"] == "cache_included"
    assert report["session_id"] == "fixture-session" and report["model"] == "qwen4-35b-a3b"
    assert report["source"] == "qwen_code stream-json result" and report["timed_out"] is False
    assert attempt["usage"] == _times(2) and attempt["usage_status"] == "complete"
    assert attempt["total_cost_usd"] is None and attempt["cost_status"] == "not_reported"


@pytest.mark.parametrize("mode", [None, "api_error", "empty_result", "no_result", "stale_usage"])
def test_limits_mode_continues_a_failed_session_in_the_same_history(runtime, monkeypatch, mode):
    from src.tools import agent_token_budget
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch, "original task")
    if mode in (None, "stale_usage"):
        monkeypatch.setenv("FAKE_QWEN_FIRST_EXIT", "9")  # a non-zero exit code
    if mode:
        monkeypatch.setenv("FAKE_QWEN_MODE", mode)       # or exit code 0 without a finished turn
    _scripted_sessions(monkeypatch, [1000, 850])
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600, "max_iterations": 2}}
    collector = AgentCostCollector(agent="qwen_code", task_name="fixture/task")
    meter = agent_token_budget.TokenMeter()
    with agent_token_budget.metering(meter):
        output = collector.wrap(launcher.launch_agent)(
            eval_config=config, task_config_dir="unused", workspace=str(workspace))
    observed = _observations(workspace)
    assert [row["history_length"] for row in observed] == [1, 2]
    assert len({row["qwen_home"] for row in observed}) == 1
    assert all(row["cwd"] == str(workspace) for row in observed)
    assert "--resume" not in observed[0]["argv"]
    assert observed[1]["argv"][-2:] == ["--resume", "fixture-session"]
    assert "## Budget" in observed[0]["prompt"]
    # The pause before the continuation is not agent time: 3600 - 1000 s are left.
    assert "ended because of an error outside your work" in observed[1]["prompt"]
    assert "About 43 min of agent time remain" in observed[1]["prompt"]
    state = _state(workspace)
    sessions = sorted(state.glob("session-*"))
    metadata = [json.loads((path / "invocation.json").read_text()) for path in sessions]
    assert [row["timeout_seconds"] for row in metadata] == [3600, 2600]
    assert [row["resume_session_id"] for row in metadata] == [None, "fixture-session"]
    for path, row in zip(sessions, observed):
        assert (path / "prompt.txt").read_text() == row["prompt"]
        assert '"type": "system"' in (path / "stdout.log").read_text()
        assert "[REDACTED]" in (path / "stderr.log").read_text()
    history = json.loads((state / "home" / "history.json").read_text())
    assert history["prompts"] == [row["prompt"] for row in observed]
    assert "private-test-key" not in output
    # The meter counts each response once; the session's reports are a running total, not a sum.
    assert meter.used() == {"context_tokens": 400, "output_tokens": 40}
    attempt = collector.attempt()
    assert [row["session_id"] for row in attempt["invocations"]] == ["fixture-session"] * 2
    assert [row["usage"] for row in attempt["invocations"]] == [_times(2), _times(4)]
    assert attempt["usage"] == _times(4)
    # A process without a result message, or with a total that does not go on from the session's, is
    # reported from the responses of its stream: the same numbers, marked as a lower bound.
    stated = [mode != "no_result", mode != "stale_usage"]
    assert [row["complete"] for row in attempt["invocations"]] == stated
    assert attempt["usage_status"] == ("complete" if all(stated) else "partial")
    # A new task launch still starts a separate home and never adopts this history.
    monkeypatch.delenv("FAKE_QWEN_FIRST_EXIT", raising=False)
    monkeypatch.delenv("FAKE_QWEN_MODE", raising=False)
    with _task_meter():
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 60}},
                              "unused", str(workspace))
    retry = _observations(workspace)[-1]
    assert retry["qwen_home"] != observed[0]["qwen_home"]
    assert retry["history_length"] == 1 and "--resume" not in retry["argv"]


@pytest.mark.parametrize("mode,reason,launches", [
    ("missing_id", "exited with code 9", 1),
    ("wrong_id", "resumed a different session", 2),
])
def test_limits_mode_never_substitutes_a_new_session(runtime, monkeypatch, mode, reason, launches):
    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.setenv("FAKE_QWEN_MODE", mode)
    monkeypatch.setenv("FAKE_QWEN_FIRST_EXIT", "9")
    _scripted_sessions(monkeypatch, [10, 10, 10])
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600}}
    with _task_meter(), pytest.raises(RuntimeError, match=reason):
        launcher.launch_agent(config, "unused", str(workspace))
    assert len(_observations(workspace)) == launches
    assert len(list(_state(workspace).glob("session-*"))) == launches


@pytest.mark.parametrize("mode,exit_code", [(None, 17), ("lost_history", 23)])
def test_a_continuation_that_keeps_failing_stops_instead_of_restarting(runtime, monkeypatch, mode, exit_code):
    from src.tools import agent_time_budget

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.setenv("FAKE_QWEN_FIRST_EXIT", "9")
    monkeypatch.setenv("FAKE_QWEN_RESUME_EXIT", "17")
    if mode:
        monkeypatch.setenv("FAKE_QWEN_MODE", mode)  # the CLI no longer finds the session it is asked to continue
    _scripted_sessions(monkeypatch, [10] * (agent_time_budget.MAX_FAILED_SESSIONS + 1))
    with _task_meter(), pytest.raises(RuntimeError, match=f"exited with code {exit_code}"):
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 3600}},
                              "unused", str(workspace))
    state = _state(workspace)
    metadata = [json.loads((path / "invocation.json").read_text()) for path in sorted(state.glob("session-*"))]
    assert len(metadata) == agent_time_budget.MAX_FAILED_SESSIONS
    # Every continuation asks for the same session; none starts over.
    assert [row["resume_session_id"] for row in metadata] == [None] + ["fixture-session"] * (len(metadata) - 1)
    if mode is None:
        assert [row["history_length"] for row in _observations(workspace)] == list(range(1, len(metadata) + 1))
    else:
        assert len(_observations(workspace)) == 1  # the continuations ended before any model request


def test_iterations_session_timeout_remains_a_failure(runtime, monkeypatch):
    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.setenv("FAKE_QWEN_MODE", "timeout_first")
    with pytest.raises(TimeoutError, match="timed out after 1s"):
        launcher.launch_agent({"agent": {"budget_mode": "iterations", "timeout_seconds": 1}},
                              "unused", str(workspace))
    assert len(_observations(workspace)) == 1


def test_limits_time_limit_ends_the_run_without_an_error(runtime, monkeypatch):
    from src.tools import agent_time_budget
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.setenv("FAKE_QWEN_MODE", "timeout_first")
    collector = AgentCostCollector(agent="qwen_code", task_name="fixture/task")
    # Using the whole time limit is a normal end: the candidate is evaluated as it is.
    with _task_meter(), agent_time_budget.recording() as record:
        collector.wrap(launcher.launch_agent)(
            eval_config={"agent": {"budget_mode": "limits", "timeout_seconds": 1}},
            task_config_dir="unused", workspace=str(workspace))
    assert len(_observations(workspace)) == 1
    assert record["stop_reason"] == "time_limit"
    # The process was stopped before its result message: what its stream showed is reported.
    report, = collector.attempt()["invocations"]
    assert report["timed_out"] is True and report["complete"] is False
    assert report["usage"] == _times(1) and report["source"] == "qwen_code stream-json responses"
    assert report["session_id"] == "fixture-session"


def test_continuation_timeout_exhausts_the_original_budget(runtime, monkeypatch):
    from src.tools import agent_time_budget
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    monkeypatch.setenv("FAKE_QWEN_MODE", "timeout_resume")
    monkeypatch.setenv("FAKE_QWEN_FIRST_EXIT", "9")
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    collector = AgentCostCollector(agent="qwen_code", task_name="fixture/task")
    start = time.monotonic()
    with _task_meter(), agent_time_budget.recording() as record:
        collector.wrap(launcher.launch_agent)(
            eval_config={"agent": {"budget_mode": "limits", "timeout_seconds": 2}},
            task_config_dir="unused", workspace=str(workspace))
    assert time.monotonic() - start < 6
    assert len(_observations(workspace)) == 2
    assert record["stop_reason"] == "time_limit"
    attempt = collector.attempt()
    assert attempt["launcher_error"] is None
    assert attempt["invocations"][-1]["timed_out"] is True
    # The first process stated the session's total; the stopped one adds the response its stream showed.
    assert attempt["usage"] == _times(3)
    assert attempt["usage_status"] == "partial"


def test_a_limits_task_sends_the_cli_through_the_tasks_gateway(runtime, monkeypatch, tmp_path):
    from src import model_gateway
    from src.tools import agent_token_budget

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    meter = agent_token_budget.TokenMeter()
    with agent_token_budget.metering(meter), \
            model_gateway.serving(meter, log_path=tmp_path / "gateway.jsonl") as gateway:
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 3600}},
                              "unused", str(workspace))
        assert gateway.record()["upstreams"] == ["qwen.example"]
    observed, = _observations(workspace)
    provider, = observed["settings"]["modelProviders"]["openai"]
    # The CLI talks to the gateway on this machine, around any proxy; the gateway knows the endpoint.
    assert provider["baseUrl"].startswith("http://127.0.0.1:") and provider["baseUrl"] != ENDPOINT
    assert "127.0.0.1" in observed["no_proxy"].split(",")
    recorded = json.loads((_state(workspace) / "invocation.json").read_text())["agent_config"]
    assert recorded["model_gateway_upstream"] == ENDPOINT and recorded["base_url"] == provider["baseUrl"]
    assert not list(_state(workspace).glob("model_gateway.jsonl"))  # the task's gateway, not one of the launch


@pytest.mark.parametrize("mode,signals", [("limits", ["model_gateway"]), ("iterations", [])])
def test_the_launchs_own_gateway_tells_a_limits_task_when_a_response_is_generated(runtime, monkeypatch, mode, signals):
    """A limits task that turned the task's gateway off still goes through the gateway of the launch."""
    from src.tools import agent_time_budget, agent_token_budget

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    seen = []
    real_launch = launcher._launch

    def launch(*args, **kwargs):
        seen.append(sorted(agent_time_budget._generation_signals))
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(launcher, "_launch", launch)
    settings = {"budget_mode": mode, **({"timeout_seconds": 3600} if mode == "limits" else {})}
    with agent_token_budget.metering(agent_token_budget.TokenMeter()):
        launcher.launch_agent({"agent": settings}, "unused", str(workspace))
    assert seen == [signals] and not agent_time_budget._generation_signals


@pytest.mark.parametrize("task_gateway", [False, True])
def test_a_key_header_sends_the_cli_through_a_gateway_that_renames_it(runtime, monkeypatch, tmp_path, task_gateway):
    """An endpoint that takes the key under another header name needs the gateway in every budget mode."""
    from src import model_gateway
    from src.tools import agent_token_budget

    _, _, workspace = runtime
    _fixed_prompt(monkeypatch)
    routes = []
    real_endpoint = model_gateway.endpoint

    def endpoint(upstream, **settings):
        routes.append((upstream, settings))
        return real_endpoint(upstream, **settings)

    monkeypatch.setattr(launcher.model_gateway, "endpoint", endpoint)
    upstream = "https://front.example/api/v1"
    settings = {"api_key_header": "Subscription-Key", "base_url": upstream}
    if task_gateway:
        meter = agent_token_budget.TokenMeter()
        with agent_token_budget.metering(meter), model_gateway.serving(meter, log_path=tmp_path / "gateway.jsonl"):
            launcher.launch_agent({"agent": {**settings, "budget_mode": "limits", "timeout_seconds": 3600}},
                                  "unused", str(workspace))
    else:
        launcher.launch_agent({"agent": settings}, "unused", str(workspace))
    assert routes == [(upstream, {"api_key_header": "Subscription-Key", "request_filter": launcher._side_request})]
    observed, = _observations(workspace)
    provider, = observed["settings"]["modelProviders"]["openai"]
    assert provider["baseUrl"].startswith("http://127.0.0.1:") and provider["baseUrl"] != upstream
    # The CLI still sends its own header; the settings file names neither the header nor a key.
    assert "customHeaders" not in provider["generationConfig"]
    assert observed["key_is_the_test_key"] and "127.0.0.1" in observed["no_proxy"].split(",")
    recorded = json.loads((_state(workspace) / "invocation.json").read_text())
    assert recorded["agent_config"]["model_gateway_upstream"] == upstream
    assert recorded["agent_config"]["api_key_header"] == "Subscription-Key"
    # The gateway lives as long as the launch.
    assert model_gateway.active() is None


def test_requests_beside_the_conversation_ask_for_no_thinking_one_way():
    """The CLI switches thinking off for them and still sends the level: a server refuses the pair."""
    side = {"model": "m", "messages": [{"role": "user", "content": "compress"}],
            "chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": False}}
    before = json.dumps(side)
    assert launcher._side_request(side) == {
        **side, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
    assert json.dumps(side) == before  # the CLI's request is not edited in place
    # The conversation itself, a level that is off already, and requests without these fields stay as sent.
    for kwargs in ({"reasoning_effort": "xhigh"}, {"reasoning_effort": "xhigh", "enable_thinking": True},
                   {"reasoning_effort": "off", "enable_thinking": False}, {"enable_thinking": False}, None, "text"):
        assert launcher._side_request({"model": "m", "chat_template_kwargs": kwargs}) is None
    assert launcher._side_request({"model": "m"}) is None


def test_usage_is_read_once_per_response_and_totals_go_on_from_the_session():
    from src.tools import agent_token_budget

    meter = agent_token_budget.TokenMeter()
    stream = launcher._Stream(meter)
    for line in [
        "not json", "[]", json.dumps({"type": "assistant", "message": "not a mapping"}),
        json.dumps({"type": "system", "subtype": "init", "session_id": "s-1"}),
        json.dumps({"type": "assistant", "session_id": "s-1",
                    "message": {"id": "a", "model": "served", "usage": RESPONSE}}),
        json.dumps({"type": "assistant", "session_id": "s-1", "message": {"id": "a", "usage": RESPONSE}}),
        json.dumps({"type": "assistant", "session_id": "s-other", "parent_tool_use_id": "t",
                    "message": {"id": "b", "usage": {**RESPONSE, "cache_creation": {"nested": 5}}}}),
        json.dumps({"type": "assistant", "session_id": "s-1", "message": {"usage": {"output_tokens": True}}}),
    ]:
        stream.line(line)
    assert (stream.session_id, stream.model, stream.responses) == ("s-1", "served", 2)
    assert stream.summed == _times(2)
    assert meter.used() == {"context_tokens": 200, "output_tokens": 20}
    assert stream.failure() == "no result message"
    # No result message: the responses of the stream, on top of what the session had reported.
    assert launcher._session_usage(stream, None) == (_times(2), False)
    assert launcher._session_usage(stream, _times(3)) == (_times(5), False)
    assert launcher._session_usage(launcher._Stream(), None) == (None, False)
    # A result message states the running total, unless it falls behind what the session had reported.
    stream.line(json.dumps({"type": "result", "subtype": "success", "result": " done ", "usage": _times(7)}))
    assert stream.failure() is None
    assert launcher._session_usage(stream, _times(3)) == (_times(7), True)
    assert launcher._session_usage(stream, _times(8)) == (_times(10), False)
    for result, reason in [
        ({"subtype": "success", "result": "\n [API Error: 429 rate limited]"},
         "model API error reported as the result"),
        ({"subtype": "success", "result": " \n"}, "empty result"),
        ({"subtype": "success"}, "empty result"),
        ({"subtype": "error_max_turns", "result": "text"}, "error result"),
        ({"subtype": "success", "is_error": True, "result": "text"}, "error result"),
    ]:
        stream.line(json.dumps({"type": "result", **result}))
        assert stream.failure() == reason
