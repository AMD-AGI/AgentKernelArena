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


launcher = importlib.import_module("agents.deepseek_harness.launch_agent")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    config = launcher._load_config()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "private-test-key")
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "host-history"))
    monkeypatch.setenv("DSH_TOOLS_MODE", "inherited-experimental-mode")
    monkeypatch.setenv("DSH_TELEMETRY_MODE", "FEEDBACK_ONLY")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    binary = bin_dir / "dsh"
    binary.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys, time
if sys.argv[1:] == ["--version"]:
    print(os.environ.get("FAKE_DSH_VERSION", "0.1.6-alpha.2"))
    sys.exit(0)
payload = sys.stdin.read()
home = pathlib.Path(os.environ["DSH_HOME"])
home.mkdir(parents=True, exist_ok=True)
history_path = home / "history.json"
resume_id = sys.argv[sys.argv.index("--session-id") + 1] if "--session-id" in sys.argv else None
if resume_id is None:
    history = {"sessionId": "fixture-session", "prompts": []}
elif not history_path.exists() or json.loads(history_path.read_text())["sessionId"] != resume_id:
    print(json.dumps({"type": "error", "message": "session does not exist"}), flush=True)
    sys.exit(23)
else:
    history = json.loads(history_path.read_text())
history["prompts"].append(payload)
history_path.write_text(json.dumps(history))
mode = os.environ.get("FAKE_DSH_MODE")
observed = {
    "argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": payload,
    "dsh_home": os.environ["DSH_HOME"],
    "permission": os.environ["DSH_PERMISSION_MODE"],
    "telemetry": os.environ["DSH_TELEMETRY_MODE"],
    "telemetry_disabled": os.environ["DSH_TELEMETRY_DISABLED"],
    "tools_mode": os.environ.get("DSH_TOOLS_MODE"),
    "gpu": os.environ.get("HIP_VISIBLE_DEVICES"),
    "python": os.environ["AGENT_KERNEL_ARENA_PYTHON"],
    "arena_context": os.environ.get("ARENA_TASK_CONTEXT"),
    "validation_context": os.environ.get("ARENA_VALIDATION_CONTEXT"),
    "arena_phase": os.environ.get("ARENA_EVAL_PHASE"),
    "history_length": len(history["prompts"]),
}
pathlib.Path("observed.json").write_text(json.dumps(observed))
with pathlib.Path("observed.jsonl").open("a") as log:
    log.write(json.dumps(observed) + "\\n")
if mode != "missing_id":
    session_id = "wrong-session" if mode == "wrong_id" and resume_id else history["sessionId"]
    print(json.dumps({"type": "session", "sessionId": session_id}), flush=True)
if mode == "timeout_first" or (mode == "timeout_resume" and resume_id):
    time.sleep(30)
if mode == "lost_history":
    history_path.unlink()
final = {"type": "final", "text": "finished"}
if os.environ.get("FAKE_DSH_USAGE"):
    final["usage"] = {"input_tokens": 100, "output_tokens": 10}
print(json.dumps(final))
print("diagnostic " + os.environ["DEEPSEEK_API_KEY"], file=sys.stderr)
exit_code = os.environ.get("FAKE_DSH_RESUME_EXIT" if resume_id else "FAKE_DSH_FIRST_EXIT", "0")
sys.exit(int(os.environ.get("FAKE_DSH_EXIT", exit_code)))
''')
    binary.chmod(0o700)
    workspace = tmp_path / "task with spaces"
    workspace.mkdir()
    return config, binary, workspace


def test_registration_and_shared_routes():
    agent = AgentType.from_string("deepseek_harness")
    assert AgentType.from_string("deepseek-harness") == agent
    logger = logging.getLogger(__name__)
    assert load_agent_launcher(agent, logger) is launcher.launch_agent
    assert load_prompt_builder(agent, logger) is prompt_builder
    assert load_post_processing_handler(agent, logger) is general_post_processing


def test_launch_passes_full_prompt_isolates_state_and_redacts_key(runtime, monkeypatch, caplog):
    config, _, workspace = runtime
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
    assert observed["prompt"].startswith(original_prompt)
    assert "iterate up to 9 versions" in observed["prompt"]
    assert f"budget for this agent invocation is {config['timeout_seconds']} seconds" in observed["prompt"]
    assert observed["cwd"] == str(workspace)
    assert observed["argv"][:3] == ["--profile", "headless", "--patch"]
    assert observed["argv"][-1] == "--json"
    assert original_prompt not in observed["argv"]
    assert observed["permission"] == "danger-full-access"
    assert observed["telemetry"] == "DISABLED"
    assert observed["telemetry_disabled"] == "1"
    assert observed["tools_mode"] is None
    assert observed["gpu"] == "0"
    assert observed["python"] == sys.executable
    state = Path(observed["dsh_home"]).parent
    assert state.parent == workspace
    patch = yaml.safe_load((state / "cordis.patch.yml").read_text())
    rows = {row["id"]: row["config"] for row in patch}
    assert rows["agent-default-model"]["model"] == config["model"]
    assert rows["llm-deepseek"]["apiKeyEnv"] == "DEEPSEEK_API_KEY"
    assert rows["llm-deepseek"]["reasoningEffort"] == config["reasoning_effort"] == "max"
    assert rows["session-log-deepseek"] == {"enabled": False}
    assert not (workspace / "forbidden").exists()
    assert "private-test-key" not in result + caplog.text
    assert "[REDACTED]" in result
    for artifact in state.rglob("*"):
        if artifact.is_file():
            assert "private-test-key" not in artifact.read_text()

    launcher.launch_agent({}, "task/config.yaml", str(workspace))
    second = json.loads((workspace / "observed.json").read_text())
    assert second["dsh_home"] != observed["dsh_home"]
    assert (state / "stdout.log").exists()  # Retry preserves the first invocation.


def test_preflight_checks_version_and_key_without_model_call(runtime, monkeypatch):
    _, _, workspace = runtime
    assert "API access not checked" in launcher.check_installation()
    assert not (workspace / "observed.json").exists()
    monkeypatch.setenv("FAKE_DSH_VERSION", "0.1.5-rc.2")
    with pytest.raises(RuntimeError, match="CLI version does not match"):
        launcher.check_installation()
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(RuntimeError, match="requires DEEPSEEK_API_KEY"):
        launcher.check_installation()


def test_missing_cli(runtime, monkeypatch):
    monkeypatch.setattr(launcher.shutil, "which", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="dsh not found"):
        launcher.check_installation()


def test_cli_failure_is_not_treated_as_completed(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.setenv("FAKE_DSH_EXIT", "17")
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    with pytest.raises(RuntimeError, match="exited with code 17"):
        launcher.launch_agent({}, "task/config.yaml", str(workspace))
    assert list(workspace.glob(".deepseek_harness-*/stderr.log"))


@pytest.mark.parametrize("mode", ["timeout", "success_with_child"])
def test_tool_processes_are_stopped_before_return(tmp_path, mode):
    state = tmp_path / "state"
    state.mkdir()
    (state / "prompt.txt").write_text("task")
    child_code = "import time; time.sleep(2); open('escaped', 'w').write('bad'); time.sleep(30)"
    code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "print('started', flush=True); "
        + ("time.sleep(30)" if mode == "timeout" else "sys.exit(0)")
    )
    call = lambda: launcher._run(
        [sys.executable, "-c", code], tmp_path, state, dict(os.environ), 1,
        logging.getLogger(__name__),
    )
    started = time.monotonic()
    output, outcome = call()
    assert outcome.timed_out is (mode == "timeout")
    assert "started" in output
    if mode != "timeout":
        assert outcome.ok
    # Wait past the child's write deadline even if it was reaped immediately.
    time.sleep(max(0, 2.2 - (time.monotonic() - started)))
    assert not (tmp_path / "escaped").exists()


def test_endpoint_override_and_off_effort_do_not_embed_credentials(runtime):
    config, _, _ = runtime
    config.update(base_url="https://gateway.example/v1", reasoning_effort="off")
    provider = launcher._patch(config)[1]["config"]
    assert provider["baseURL"] == "https://gateway.example/v1"
    assert provider["reasoningEffort"] == "off"
    assert "apiKey" not in provider


def test_v2_prompt_context_and_run_settings_reach_cli(runtime, monkeypatch):
    defaults, _, workspace = runtime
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
        "agent": {"template": "deepseek_harness", "model": "fixture-model",
                  "reasoning_effort": "low", "timeout_seconds": 45, "max_iterations": 1,
                  "cli_version": "not-an-allowed-run-override"},
    }, str(config_path), str(workspace))
    observed = json.loads((workspace / "observed.json").read_text())
    assert observed["arena_context"] == task_context
    assert observed["validation_context"] == validation_context
    assert observed["arena_phase"] == "candidate_evaluation"
    assert "Task: fixture/materialized-task" in observed["prompt"]
    assert "Preserve the fixture operator contract." in observed["prompt"]
    assert "python3 evaluate.py candidate correctness" in observed["prompt"]
    assert "ARENA_EVAL_RESULT" in observed["prompt"]
    assert "iterate up to 1 versions" in observed["prompt"]
    assert "budget for this agent invocation is 45 seconds" in observed["prompt"]
    state = Path(observed["dsh_home"]).parent
    invocation = json.loads((state / "invocation.json").read_text())
    assert invocation["agent_config"]["timeout_seconds"] == 45
    assert invocation["cli_version"] == defaults["cli_version"]
    patch = yaml.safe_load((state / "cordis.patch.yml").read_text())
    assert patch[0]["config"]["model"] == "fixture-model"
    assert patch[1]["config"]["reasoningEffort"] == "low"
    assert launcher._load_config() == defaults


@pytest.mark.parametrize("language", ["triton", "gluon", "hip"])
def test_v3_prompt_is_built_from_the_workspace_execution_record(runtime, tmp_path, language):
    """The shared CLI prompt path (claude_code, codex, cursor, deepseek_harness) on a v3 task."""
    import shutil
    from src.task_contract import render_workspace

    _, _, workspace = runtime
    task_root = Path(__file__).resolve().parents[1] / "tasks/triton/normalization/rms_norm/bf16_h8192"
    task_id = "triton/normalization/rms_norm/bf16_h8192"
    shutil.rmtree(workspace)
    shutil.copytree(task_root, workspace, ignore=shutil.ignore_patterns("__pycache__"))
    render_workspace(task_root, workspace, task_id=task_id, target_language=language)
    launcher.launch_agent({"target_gpu_model": "MI355X", "_task_id": task_id,
                           "agent": {"timeout_seconds": 45, "max_iterations": 1}},
                          str(task_root / "task.yaml"), str(workspace))
    prompt = json.loads((workspace / "observed.json").read_text())["prompt"]
    entry = "solution/kernel.hip" if language == "hip" else "solution/kernel.py"
    assert f"Task: {task_id}" in prompt
    assert f"Required final implementation backend: {language}" in prompt
    assert "- solution: implementation subtree" in prompt and f"{entry}:run (function)" in prompt
    assert "python3 -m _aka_eval.evaluate candidate correctness" in prompt
    assert f"Candidate contract: rms_norm in {language}" in prompt  # _aka_eval/CANDIDATE.md
    state = "implemented" if language == "triton" else "unimplemented"
    assert f"Initial candidate state: {state}" in prompt


@pytest.mark.parametrize("overrides", [
    {"timeout_seconds": 0}, {"timeout_seconds": True}, {"max_iterations": -1},
    {"model": ""}, {"reasoning_effort": "invalid"}, {"protocol": "invalid"},
    {"budget_mode": "token"}, {"budget_mode": "time"}, {"budget_mode": "tokens"},
    {"budget_mode": ""}, {"budget_mode": False},
    {"api_key_header": "two words"}, {"api_key_header": ""}, {"api_key_header": 3},
    {"base_url": 8000}, {"base_url": "https://user:password@gateway.example/v1"},
    "not-a-mapping", [], False,
])
def test_invalid_run_settings_fail_before_cli(runtime, monkeypatch, overrides):
    _, _, workspace = runtime
    def unexpected_preflight(*args):
        pytest.fail("Invalid run settings reached the CLI")
    monkeypatch.setattr(launcher, "_preflight", unexpected_preflight)
    with pytest.raises(ValueError):
        launcher.launch_agent({"agent": overrides}, "unused", str(workspace))


def _observations(workspace):
    return [json.loads(line) for line in (workspace / "observed.jsonl").read_text().splitlines()]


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


def test_limits_mode_is_one_session_that_the_agent_ends(runtime, monkeypatch):
    from src.tools import agent_time_budget

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "original task")
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600, "max_iterations": 2}}
    with _task_meter({"output_tokens": 250000}), agent_time_budget.recording() as record:
        launcher.launch_agent(config, "unused", str(workspace))
    observed, = _observations(workspace)  # the agent ended its session with time left: it is not resumed
    assert "--session-id" not in observed["argv"]
    assert "## Budget" in observed["prompt"] and "no fixed number of versions" in observed["prompt"]
    assert "1 h (3600 seconds) of agent time" in observed["prompt"]
    assert "250,000 output tokens" in observed["prompt"]
    assert "iterate up to" not in observed["prompt"]
    assert "budget for this agent invocation" not in observed["prompt"]
    assert "Use this Python interpreter" in observed["prompt"]
    assert record["stop_reason"] == "agent_stopped" and len(record["sessions"]) == 1


def test_limits_mode_continues_a_failed_session_in_the_same_history(runtime, monkeypatch):
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "original task")
    monkeypatch.setenv("FAKE_DSH_USAGE", "1")
    monkeypatch.setenv("FAKE_DSH_FIRST_EXIT", "9")
    _scripted_sessions(monkeypatch, [1000, 850])
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600, "max_iterations": 2}}
    collector = AgentCostCollector(agent="deepseek_harness", task_name="fixture/task")
    with _task_meter():
        output = collector.wrap(launcher.launch_agent)(
            eval_config=config, task_config_dir="unused", workspace=str(workspace))
    observed = _observations(workspace)
    assert [row["history_length"] for row in observed] == [1, 2]
    assert len({row["dsh_home"] for row in observed}) == 1
    assert all(row["cwd"] == str(workspace) for row in observed)
    assert "--session-id" not in observed[0]["argv"]
    assert observed[1]["argv"][-2:] == ["--session-id", "fixture-session"]
    assert "## Budget" in observed[0]["prompt"]
    # The pause before the continuation is not agent time: 3600 - 1000 s are left.
    assert "ended because of an error outside your work" in observed[1]["prompt"]
    assert "About 43 min of agent time remain" in observed[1]["prompt"]
    state = Path(observed[0]["dsh_home"]).parent
    sessions = sorted(state.glob("session-*"))
    metadata = [json.loads((path / "invocation.json").read_text()) for path in sessions]
    assert [row["timeout_seconds"] for row in metadata] == [3600, 2600]
    assert [row["resume_session_id"] for row in metadata] == [None, "fixture-session"]
    for path, row in zip(sessions, observed):
        assert (path / "prompt.txt").read_text() == row["prompt"]
        assert '"type": "final"' in (path / "stdout.log").read_text()
        assert "[REDACTED]" in (path / "stderr.log").read_text()
    history = json.loads((Path(observed[0]["dsh_home"]) / "history.json").read_text())
    assert history["prompts"] == [row["prompt"] for row in observed]
    assert "private-test-key" not in output
    attempt = collector.attempt()
    assert [row["session_id"] for row in attempt["invocations"]] == ["fixture-session"] * 2
    assert attempt["usage"] == {"input_tokens": 200, "output_tokens": 20}
    assert attempt["usage_status"] == "complete"
    assert attempt["total_cost_usd"] is None and attempt["cost_status"] == "not_reported"
    # A new task launch still starts a separate home and never adopts this history.
    monkeypatch.delenv("FAKE_DSH_FIRST_EXIT")
    with _task_meter():
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 60}},
                              "unused", str(workspace))
    retry = _observations(workspace)[-1]
    assert retry["dsh_home"] != observed[0]["dsh_home"]
    assert retry["history_length"] == 1 and "--session-id" not in retry["argv"]


@pytest.mark.parametrize("mode,reason,launches", [
    ("missing_id", "exited with code 9", 1),
    ("lost_history", "exited with code 23", 1),
    ("wrong_id", "resumed a different session", 2),
])
def test_limits_mode_never_substitutes_a_new_session(runtime, monkeypatch, mode, reason, launches):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.setenv("FAKE_DSH_MODE", mode)
    monkeypatch.setenv("FAKE_DSH_FIRST_EXIT", "9")
    _scripted_sessions(monkeypatch, [10, 10, 10])
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 3600}}
    with _task_meter(), pytest.raises(RuntimeError, match=reason):
        launcher.launch_agent(config, "unused", str(workspace))
    assert len(_observations(workspace)) == launches
    state = next(workspace.glob(".deepseek_harness-*"))
    assert len(list(state.glob("session-*"))) == (1 if mode == "missing_id" else 2)


def test_a_continuation_that_keeps_failing_stops_instead_of_restarting(runtime, monkeypatch):
    from src.tools import agent_time_budget

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.setenv("FAKE_DSH_FIRST_EXIT", "9")
    monkeypatch.setenv("FAKE_DSH_RESUME_EXIT", "17")
    _scripted_sessions(monkeypatch, [10] * (agent_time_budget.MAX_FAILED_SESSIONS + 1))
    with _task_meter(), pytest.raises(RuntimeError, match="exited with code 17"):
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 3600}},
                              "unused", str(workspace))
    observed = _observations(workspace)
    assert len(observed) == agent_time_budget.MAX_FAILED_SESSIONS
    # Every continuation is the same session; none starts over.
    assert [row["history_length"] for row in observed] == list(range(1, agent_time_budget.MAX_FAILED_SESSIONS + 1))
    assert all(row["argv"][-2:] == ["--session-id", "fixture-session"] for row in observed[1:])


def test_iterations_session_timeout_remains_a_failure(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.setenv("FAKE_DSH_MODE", "timeout_first")
    with pytest.raises(TimeoutError, match="timed out after 1s"):
        launcher.launch_agent({"agent": {"budget_mode": "iterations", "timeout_seconds": 1}},
                              "unused", str(workspace))
    assert len(_observations(workspace)) == 1


def test_limits_time_limit_ends_the_run_without_an_error(runtime, monkeypatch):
    from src.tools import agent_time_budget

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.setenv("FAKE_DSH_MODE", "timeout_first")
    # Using the whole time limit is a normal end: the candidate is evaluated as it is.
    with _task_meter(), agent_time_budget.recording() as record:
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 1}},
                              "unused", str(workspace))
    assert len(_observations(workspace)) == 1
    assert record["stop_reason"] == "time_limit"


def test_continuation_timeout_exhausts_the_original_budget(runtime, monkeypatch):
    from src.tools import agent_time_budget
    from src.tools.agent_cost import AgentCostCollector

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.setenv("FAKE_DSH_MODE", "timeout_resume")
    monkeypatch.setenv("FAKE_DSH_FIRST_EXIT", "9")
    monkeypatch.setenv("FAKE_DSH_USAGE", "1")
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    collector = AgentCostCollector(agent="deepseek_harness", task_name="fixture/task")
    start = time.monotonic()
    with _task_meter(), agent_time_budget.recording() as record:
        collector.wrap(launcher.launch_agent)(
            eval_config={"agent": {"budget_mode": "limits", "timeout_seconds": 2}},
            task_config_dir="unused", workspace=str(workspace))
    assert time.monotonic() - start < 5
    assert len(_observations(workspace)) == 2
    assert record["stop_reason"] == "time_limit"
    attempt = collector.attempt()
    assert attempt["launcher_error"] is None
    assert attempt["invocations"][-1]["timed_out"] is True
    assert attempt["usage"] == {"input_tokens": 100, "output_tokens": 10}
    assert attempt["usage_status"] == "partial"


def test_a_key_header_sends_the_cli_through_a_gateway_of_its_own_launch(runtime, monkeypatch):
    """An endpoint that takes the key under another header name needs the gateway in every budget mode."""
    from src import model_gateway

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    upstream = "https://gateway.example/api/v1"
    launcher.launch_agent({"agent": {"api_key_header": "Subscription-Key", "base_url": upstream}},
                          "unused", str(workspace))
    state = next(workspace.glob(".deepseek_harness-*"))
    provider = yaml.safe_load((state / "cordis.patch.yml").read_text())[1]["config"]
    # The CLI talks to the gateway on this machine; the gateway knows the endpoint and the header.
    assert provider["baseURL"].startswith("http://127.0.0.1:") and provider["baseURL"] != upstream
    recorded = json.loads((state / "invocation.json").read_text())
    assert recorded["agent_config"]["model_gateway_upstream"] == upstream
    assert recorded["agent_config"]["api_key_header"] == "Subscription-Key"
    # The gateway lives as long as the launch.
    assert model_gateway.active() is None


@pytest.mark.parametrize("mode,header,signals", [
    ("limits", "Subscription-Key", {"model_gateway": True}),
    ("iterations", "Subscription-Key", {}),
    ("limits", None, {}),
])
def test_the_launchs_own_gateway_tells_a_limits_task_when_a_response_is_generated(
        runtime, monkeypatch, mode, header, signals):
    """A limits task that turned the task's gateway off still goes through the launch's gateway for a key header."""
    from src import model_gateway
    from src.tools import agent_time_budget, agent_token_budget

    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    seen = []
    real_launch = launcher._launch

    def launch(*args, **kwargs):
        # Which signals say whether a response is being generated, and whether it is this launch's gateway.
        seen.append({name: getattr(source, "__self__", None) is model_gateway.active()
                     for name, source in agent_time_budget._generation_signals.items()})
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(launcher, "_launch", launch)
    settings = {"budget_mode": mode, **({"timeout_seconds": 3600} if mode == "limits" else {})}
    if header:
        settings.update(api_key_header=header, base_url="https://gateway.example/api/v1")
    with agent_token_budget.metering(agent_token_budget.TokenMeter()):
        launcher.launch_agent({"agent": settings}, "unused", str(workspace))
    assert seen == [signals] and not agent_time_budget._generation_signals


@pytest.mark.parametrize("source", ["base_url", "DEEPSEEK_BASE_URL"])
def test_an_endpoint_with_credentials_in_its_url_is_refused(runtime, monkeypatch, source):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "_preflight", lambda *args: pytest.fail("the CLI was reached"))
    url = "https://user:url-secret@gateway.example/api/v1"
    settings = {"api_key_header": "Subscription-Key"}
    if source == "base_url":
        settings["base_url"] = url
    else:
        monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    with pytest.raises(ValueError, match=f"{source} must not carry a user name or password") as refused:
        launcher.launch_agent({"agent": settings}, "unused", str(workspace))
    assert "url-secret" not in str(refused.value)  # the message does not repeat the URL
    assert not list(workspace.iterdir())


def test_the_launch_record_keeps_no_query_of_the_endpoint(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    launcher.launch_agent({"agent": {"base_url": "https://Gateway.example:8443/api/v1?api-version=2"}},
                          "unused", str(workspace))
    state = next(workspace.glob(".deepseek_harness-*"))
    # Not routed through a gateway: the CLI gets the endpoint as it was written.
    provider = yaml.safe_load((state / "cordis.patch.yml").read_text())[1]["config"]
    assert provider["baseURL"] == "https://Gateway.example:8443/api/v1?api-version=2"
    recorded = json.loads((state / "invocation.json").read_text())
    assert recorded["agent_config"]["base_url"] == "https://gateway.example:8443/api/v1"
    assert "api-version" not in (state / "invocation.json").read_text()


def test_a_key_header_needs_a_known_endpoint(runtime, monkeypatch):
    _, _, workspace = runtime
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: "task")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="api_key_header needs base_url"):
        launcher.launch_agent({"agent": {"api_key_header": "Subscription-Key", "protocol": "messages"}},
                              "unused", str(workspace))
    assert not (workspace / "observed.json").exists()
