"""Exercise CLI argv, run overrides, failures, and cleanup without GPU or auth."""

import importlib
import json
import os
from pathlib import Path
import signal
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # pytest depends on tomli for Python < 3.11.
    import tomli as tomllib

import pytest


AGENTS = ("codex", "claude_code", "cursor", "grok_build")
# Agents whose session can be continued, which the ``limits`` budget mode needs.
RESUMING_AGENTS = ("codex", "claude_code", "cursor")
# The CLI that takes the prompt as an argument; the others read it from stdin.
ARGV_PROMPT_AGENTS = ("cursor",)
DEFAULTS = {
    "codex": "gpt-6.2-astra",
    "claude_code": "claude-opus-5-5",
    "cursor": "grok-4.7-xhigh",
    "grok_build": "grok-4.7",
}


@pytest.fixture(params=AGENTS)
def launcher(request):
    return importlib.import_module(f"agents.{request.param}.launch_agent")


def agent_name(module):
    return module.__name__.split(".")[1]


def test_defaults_and_run_model_override(launcher):
    defaults = launcher._load_agent_config({})
    assert defaults["model"] == DEFAULTS[agent_name(launcher)]
    overridden = launcher._load_agent_config({"agent": {
        "model": "explicit-provider-model", "timeout_seconds": 123,
        "max_iterations": 5, "python_path": "/chosen/python",
    }})
    assert overridden["model"] == "explicit-provider-model"
    assert overridden["timeout_seconds"] == 123
    assert overridden["max_iterations"] == 5
    assert overridden["python_path"] == "/chosen/python"
    assert launcher._load_agent_config({}) == defaults


def test_null_model_explicitly_uses_cli_default(launcher):
    config = launcher._load_agent_config({"agent": {"model": None}})
    if agent_name(launcher) == "claude_code":
        cmd = launcher._build_command("cli", "prompt", config)
    elif agent_name(launcher) == "grok_build":
        cmd = launcher._build_command("cli", "/workspace", config)
    else:
        cmd = launcher._build_command("cli", "/workspace", "prompt", config)
    assert "--model" not in cmd


@pytest.mark.parametrize("timeout", [0, -1, True, "10", 1.5, None])
def test_invalid_timeout_rejected_before_launch(launcher, timeout):
    with pytest.raises(ValueError, match="timeout_seconds"):
        launcher._load_agent_config({"agent": {"timeout_seconds": timeout}})


@pytest.mark.parametrize("model", ["", "  ", ["model"], False])
def test_invalid_model_config_rejected(launcher, model):
    with pytest.raises(ValueError, match="model"):
        launcher._load_agent_config({"agent": {"model": model}})


@pytest.mark.parametrize("value", [["model"], [], False, ""])
def test_invalid_run_agent_mapping_rejected(launcher, value):
    with pytest.raises(ValueError, match="mapping"):
        launcher._load_agent_config({"agent": value})


def test_codex_effort_is_literal_toml_string():
    module = importlib.import_module("agents.codex.launch_agent")
    effort = 'xhigh"\nmodel="other-model'
    config = module._load_agent_config({"agent": {"effort": effort}})
    cmd = module._build_command("codex", "/workspace", "prompt", config)
    value = next(arg for arg in cmd if arg.startswith("model_reasoning_effort="))
    assert tomllib.loads(value) == {"model_reasoning_effort": effort}
    assert "--effort" not in cmd


@pytest.mark.parametrize("budget_mode", ["limits", "iterations"])
@pytest.mark.parametrize("resume_id", [None, "thread-id"])
def test_codex_full_access_is_two_overrides_not_the_bypass_flag(budget_mode, resume_id):
    # The bypass flag also sets approval policy "never". An account whose managed requirements forbid
    # that policy has every command of the agent rejected, in a new session and in a continued one.
    module = importlib.import_module("agents.codex.launch_agent")
    config = module._load_agent_config({"agent": {"budget_mode": budget_mode}})
    cmd = module._build_command("codex", "/workspace", None, config, resume_id)
    assert "--dangerously-bypass-approvals-and-sandbox" not in cmd
    overrides, position = {}, {}
    for index, arg in enumerate(cmd[:cmd.index("--")]):
        if arg == "-c":
            pair = tomllib.loads(cmd[index + 1])
            overrides.update(pair)
            position.update(dict.fromkeys(pair, index))
    assert overrides["sandbox_mode"] == "danger-full-access"
    assert overrides["approval_policy"] == "on-request"
    # A continued session keeps its thread id, and the overrides are options of `exec`, before `resume`.
    if resume_id is None:
        assert "resume" not in cmd
    else:
        resume_at = cmd.index("resume")
        assert cmd[resume_at + 1] == resume_id
        assert max(position["sandbox_mode"], position["approval_policy"]) < resume_at


@pytest.mark.parametrize("budget_mode", ["limits", "iterations"])
@pytest.mark.parametrize("resume_id", [None, "thread-id"])
def test_codex_memories_are_off_in_every_command(budget_mode, resume_id):
    # Not a run option: no run config can let a task read what the CLI remembered from another.
    module = importlib.import_module("agents.codex.launch_agent")
    config = module._load_agent_config({"agent": {"budget_mode": budget_mode}})
    cmd = module._build_command("codex", "/workspace", None, config, resume_id)
    assert cmd[cmd.index("features.memories=false") - 1] == "-c"
    assert cmd.index("features.memories=false") < cmd.index("--")
    # Nor the CLI's web search tool.
    assert cmd[cmd.index('web_search="disabled"') - 1] == "-c"
    assert cmd.index('web_search="disabled"') < cmd.index("--")


@pytest.mark.parametrize("session_id, resume", [(None, False), ("session", False), ("session", True)])
def test_claude_code_web_tools_are_off_in_every_command(session_id, resume):
    module = importlib.import_module("agents.claude_code.launch_agent")
    cmd = module._build_command("claude", None, {"budget_mode": "limits"}, session_id, resume)
    # One argument: the option takes a list, and a following argument must not be read as a tool name.
    assert cmd[cmd.index("--disallowedTools") + 1] == "WebSearch,WebFetch"


@pytest.mark.parametrize("budget", [0, -1, True, "1", float("nan"), float("inf")])
def test_invalid_claude_budget_rejected(budget):
    module = importlib.import_module("agents.claude_code.launch_agent")
    with pytest.raises(ValueError, match="max_budget_usd"):
        module._load_agent_config({"agent": {"max_budget_usd": budget}})


def test_cursor_effort_must_be_in_model_selection():
    module = importlib.import_module("agents.cursor.launch_agent")
    with pytest.raises(ValueError, match="parameterized model"):
        module._load_agent_config({"agent": {"effort": "high"}})
    config = module._load_agent_config({"agent": {
        "model": "claude-opus-5[context=1m,effort=high,fast=false]",
    }})
    cmd = module._build_command("cursor-agent", "/workspace", "prompt", config)
    assert cmd[cmd.index("--model") + 1] == config["model"]
    assert "--effort" not in cmd


@pytest.fixture
def fake_cli(tmp_path, monkeypatch, launcher):
    """A real subprocess records argv/env and emits the provider's JSON envelope."""
    bin_dir = tmp_path / "bin with spaces"
    bin_dir.mkdir()
    binary = bin_dir / "fake-cli"
    binary.write_text(f"#!{sys.executable}\n" + '''
import json, os, subprocess, sys, time
from pathlib import Path
if '--version' in sys.argv:
    print(os.environ.get('FAKE_CLI_VERSION', 'fake-cli 1.0'))
    raise SystemExit(0)
state_homes = [json.loads(arg.split('=', 1)[1]) for arg in sys.argv if arg.startswith('sqlite_home=')]
record = json.dumps({
    'argv': sys.argv[1:], 'cwd': os.getcwd(),
    'state_home_modes': [oct(os.stat(path).st_mode & 0o777) if os.path.isdir(path) else None
                         for path in state_homes],
    'sqlite_tmpdir': os.environ.get('SQLITE_TMPDIR'),
    'python': os.environ.get('AGENT_KERNEL_ARENA_PYTHON'),
    'memory': os.environ.get('CLAUDE_CODE_DISABLE_AUTO_MEMORY'),
    'sandbox': os.environ.get('IS_SANDBOX'),
    'stdin': (stdin_text := sys.stdin.read()),
})
Path('invocation.json').write_text(record)
with open('invocations.jsonl', 'a') as log:
    log.write(record + '\\n')
n = len(Path('invocations.jsonl').read_text().splitlines())
mode = os.environ.get('ARENA_TEST_CLI_MODE')
if mode in ('trace_timeout', 'trace_nonzero'):
    print(json.dumps({'type':'item.completed','item':{
        'type':'command_execution','command':'test-kernel','status':'completed',
        'aggregated_output':'x' * 2000 + 'FULL_TOOL_OUTPUT_TAIL'}}), flush=True)
    print('FULL_ERROR_DETAIL ' + os.environ.get('ARENA_TEST_API_KEY', ''), file=sys.stderr, flush=True)
    if mode == 'trace_timeout':
        time.sleep(60)
    raise SystemExit(7)
if mode == 'timeout':
    child = subprocess.Popen([sys.executable, '-c',
        "import os,signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path('child.pid').write_text(str(os.getpid())); time.sleep(60)"])
    time.sleep(60)
if mode == 'nonzero':
    print('Unsupported model', file=sys.stderr)
    raise SystemExit(7)
if mode == 'refused':
    # What the Grok Build CLI writes when the provider refuses the session: the
    # session exists, no result event follows, the error is on stderr.
    print(json.dumps({'type':'system','subtype':'init','session_id':'fake-grok-session',
                      'model':'grok-4.7','cwd':os.getcwd()}), flush=True)
    print(json.dumps({'type':'user','session_id':'fake-grok-session','message':{
        'role':'user','content':[{'type':'text','text':stdin_text}]}}), flush=True)
    print("Error: Permission Denied: not available for this account", file=sys.stderr)
    raise SystemExit(1)
if mode == 'login_expired':
    # Claude Code when the stored login is refused: a synthetic reply and an error result that
    # both carry the CLI's message, then exit code 1.
    text = 'Failed to authenticate: OAuth session expired and could not be refreshed'
    print(json.dumps({'type':'assistant','message':{
        'model':'<synthetic>','content':[{'type':'text','text':text}]}}), flush=True)
    print(json.dumps({'type':'result','subtype':'success','is_error':True,'result':text,
                      'session_id':'fake-session','usage':{'input_tokens':0,'output_tokens':0}}), flush=True)
    raise SystemExit(1)
codex = sys.argv[1] == 'exec'
if mode == 'interrupted' and n == 1:
    # The provider's API fails during the first session: the session exists and ends in an error.
    if codex:
        print(json.dumps({'type':'thread.started','thread_id':'fake-thread'}))
        print(json.dumps({'type':'turn.failed','error':{'message':'stream disconnected'}}))
    elif '--trust' in sys.argv:
        print(json.dumps({'type':'user','session_id':'fake-session','message':{
            'role':'user','content':[{'type':'text','text':sys.argv[-1]}]}}))
        print(json.dumps({'type':'result','subtype':'error','is_error':True,
                          'session_id':'fake-session',
                          'usage':{'inputTokens':100,'outputTokens':10,'cacheReadTokens':5}}))
    else:
        print(json.dumps({'type':'result','subtype':'error_during_execution','is_error':True,
                          'session_id':'fake-session','total_cost_usd':0.25,
                          'usage':{'input_tokens':100,'output_tokens':10}}))
    raise SystemExit(1)
if mode == 'failed_event':
    event = ({'type':'turn.failed','error':{'message':'request failed'}} if codex
             else {'type':'result','is_error':True,'subtype':'error_max_budget_usd'})
    print(json.dumps(event))
    raise SystemExit(0)
if codex:
    # Codex reports the thread's running token total on every turn.completed.
    print(json.dumps({'type':'thread.started','thread_id':'fake-thread'}))
    print(json.dumps({'type':'item.completed', 'item':{
        'type':'agent_message','text':'ARENA_FAKE_OK'}}))
    print(json.dumps({'type':'turn.completed','usage':{
        'input_tokens':100 * n,'cached_input_tokens':0,'output_tokens':10 * n}}))
elif sys.argv[-1] == '--single':
    # Grok Build writes Cursor's stream; the session is named on its first event.
    print(json.dumps({'type':'system','subtype':'init','session_id':'fake-grok-session',
                      'model':'grok-reported-model','cwd':os.getcwd()}))
    print(json.dumps({'type':'user','session_id':'fake-grok-session','message':{
        'role':'user','content':[{'type':'text','text':stdin_text}]}}))
    print(json.dumps({'type':'assistant','message':{
        'content':[{'type':'text','text':'ARENA_FAKE_OK'}]}}))
    print(json.dumps({'type':'result','subtype':'success','is_error':False,
                      'session_id':'fake-grok-session',
                      'usage':{'inputTokens':100,'outputTokens':10,'cacheReadTokens':5,
                               'cacheWriteTokens':2,'reasoningTokens':3}}))
elif '--trust' in sys.argv:
    # Cursor reports this turn's tokens in camelCase and no dollars.
    print(json.dumps({'type':'user','session_id':'fake-session','message':{
        'role':'user','content':[{'type':'text','text':sys.argv[-1]}]}}))
    print(json.dumps({'type':'assistant','message':{
        'content':[{'type':'text','text':'ARENA_FAKE_OK'}]}}))
    print(json.dumps({'type':'result','subtype':'success','is_error':False,
                      'session_id':'fake-session',
                      'usage':{'inputTokens':100,'outputTokens':10,'cacheReadTokens':5}}))
else:
    # Claude Code: total_cost_usd is a running session total on newer CLIs.
    print(json.dumps({'type':'assistant','message':{
        'content':[{'type':'text','text':'ARENA_FAKE_OK'}]}}))
    print(json.dumps({'type':'result','subtype':'success','is_error':False,
                      'session_id':'fake-session','total_cost_usd':0.25 * n,
                      'usage':{'input_tokens':100,'output_tokens':10}}))
''')
    binary.chmod(0o755)
    monkeypatch.setattr(launcher.shutil, "which", lambda _: str(binary))
    prompt = '--prompt-as-data $(touch SHELL_RAN) `touch SHELL_RAN`\nsecond line'
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: prompt)
    workspace = tmp_path / "workspace with spaces"
    workspace.mkdir()
    return workspace, prompt


def test_launch_forwards_literal_argv_and_run_settings(launcher, fake_cli, caplog):
    workspace, prompt = fake_cli
    name = agent_name(launcher)
    model = "provider-model[effort=high] $(touch MODEL_SHELL_RAN)"
    config = {"agent": {
        "template": name, "model": model, "max_iterations": None,
        "timeout_seconds": 10, "python_path": sys.executable,
    }}
    if name != "cursor":
        config["agent"]["effort"] = "medium"
    if name == "claude_code":
        config["agent"]["max_budget_usd"] = 0.5
    with caplog.at_level("INFO"):
        output = launcher.launch_agent(config, "never-read-a-task-config", str(workspace))
    invocation = json.loads((workspace / "invocation.json").read_text())
    args = invocation["argv"]
    assert args[args.index("--model") + 1] == model
    if name == "cursor":
        assert args[-2] == "--"
        delivered_prompt = args[-1]
    else:
        delivered_prompt = invocation["stdin"]
        assert prompt not in args
    assert delivered_prompt.startswith(prompt)
    assert "up to" not in delivered_prompt
    # The actual subprocess must see the run override, not a task timeout or
    # the launcher's default. All three CLI transports share this guidance.
    assert "budget for this agent invocation is 10 seconds" in delivered_prompt
    assert "task's declared candidate paths" in delivered_prompt
    assert "3600 seconds" not in delivered_prompt
    assert invocation["cwd"] == str(workspace)
    assert invocation["python"] == sys.executable
    assert not (workspace / "SHELL_RAN").exists()
    assert not (workspace / "MODEL_SHELL_RAN").exists()
    assert "second line" not in caplog.text  # Do not print the entire input prompt.
    assert "ARENA_FAKE_OK" in output
    if name == "codex":
        assert args[-2:] == ["--", "-"]
        assert 'model_reasoning_effort="medium"' in args
        assert "--ephemeral" in args
    if name == "claude_code":
        assert args[args.index("--input-format") + 1] == "text"
        assert args[args.index("--effort") + 1] == "medium"
        assert args[args.index("--max-budget-usd") + 1] == "0.5"
        assert invocation["memory"] == "1"
        assert invocation["sandbox"] == "1"
        assert "--no-session-persistence" in args
    if name == "cursor":
        assert "--trust" in args
        assert args[args.index("--workspace") + 1] == str(workspace)
    if name == "grok_build":
        # Headless mode with no prompt argument: the CLI reads the prompt from stdin.
        assert args[-1] == "--single"
        assert args[args.index("--output-format") + 1] == "stream-json"
        assert args[args.index("--cwd") + 1] == str(workspace)
        assert args[args.index("--reasoning-effort") + 1] == "medium"
        # No prompt for approval, no update, nothing from another session, no slash commands.
        assert {"--always-approve", "--no-auto-update", "--no-memory", "--verbatim"} <= set(args)


@pytest.mark.parametrize("launcher", ["codex", "claude_code", "grok_build"], indirect=True)
def test_large_prompts_use_stdin_without_exec_argument_limits(launcher, fake_cli, monkeypatch):
    workspace, _ = fake_cli
    prompt = "literal 汉字 `x` $(x)\n" * 20000
    monkeypatch.setattr(launcher, "load_prompt_builder", lambda *args: lambda *args: prompt)
    launcher.launch_agent({"agent": {"max_iterations": None, "timeout_seconds": 10}},
                          "unused", str(workspace))
    invocation = json.loads((workspace / "invocation.json").read_text())
    assert invocation["stdin"].startswith(prompt.rstrip())
    assert sum(len(arg.encode()) for arg in invocation["argv"]) < 4096


@pytest.mark.parametrize("mode", ["nonzero", "failed_event"])
def test_cli_failure_is_not_returned_as_success(launcher, fake_cli, monkeypatch, mode):
    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", mode)
    with pytest.raises(RuntimeError, match="exited with code 7|failed"):
        launcher.launch_agent({}, "unused", str(workspace))


@pytest.mark.parametrize("launcher", ["claude_code"], indirect=True)
@pytest.mark.parametrize("token", [None, "fixture-token-not-a-secret"])
def test_claude_refused_login_is_named_in_the_failure(launcher, fake_cli, monkeypatch, caplog, token):
    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "login_expired")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    if token:
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", token)
    with caplog.at_level("INFO"), pytest.raises(RuntimeError) as failure:
        launcher.launch_agent({}, "unused", str(workspace))
    message = str(failure.value)
    assert "OAuth session expired and could not be refreshed" in message
    assert "Renew the login and run the task again; see docs/how-to/agents.md#agent-logins-in-a-run" in message
    # Which login the session used, and never the value of a token.
    assert ("the token in CLAUDE_CODE_OAUTH_TOKEN" in message) is bool(token)
    assert ("this worker's copy of the host's Claude Code login" in message) is not bool(token)
    assert "fixture-token-not-a-secret" not in message + caplog.text
    assert message in caplog.text


@pytest.mark.parametrize("launcher", ["claude_code"], indirect=True)
def test_claude_failure_without_a_login_message_keeps_the_general_error(launcher, fake_cli, monkeypatch):
    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "failed_event")
    with pytest.raises(RuntimeError, match="reported a failed result"):
        launcher.launch_agent({}, "unused", str(workspace))


@pytest.mark.parametrize("launcher", ["codex"], indirect=True)
@pytest.mark.parametrize("mode", ["trace_timeout", "trace_nonzero"])
def test_codex_preserves_full_private_events_after_failure(launcher, fake_cli, monkeypatch, mode):
    workspace, prompt = fake_cli
    secret = "synthetic-private-credential"
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", mode)
    monkeypatch.setenv("ARENA_TEST_API_KEY", secret)
    with pytest.raises((TimeoutError, RuntimeError)):
        launcher.launch_agent({"agent": {"timeout_seconds": 1}}, "unused", str(workspace))
    directory, = workspace.parent.glob(f".{workspace.name}-codex-stream-*")
    output = (directory / "stdout.jsonl").read_text()
    errors = (directory / "stderr.jsonl").read_text()
    assert "FULL_TOOL_OUTPUT_TAIL" in output
    assert "FULL_ERROR_DETAIL" in errors
    assert secret not in output + errors and "[REDACTED]" in errors
    assert prompt not in output + errors
    assert directory.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in directory.iterdir())


def test_timeout_stops_tool_child_and_reports_failure(launcher, fake_cli, monkeypatch):
    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "timeout")
    pid = None
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            launcher.launch_agent({"agent": {"timeout_seconds": 1}}, "unused", str(workspace))
        pid = int((workspace / "child.pid").read_text())
        # An adopted child may briefly remain a zombie until init reaps it.
        for _ in range(50):
            stat = Path(f"/proc/{pid}/stat")
            if not stat.exists() or stat.read_text().split()[2] == "Z":
                break
            time.sleep(0.02)
        else:
            pytest.fail("agent's tool child survived the timeout")
    finally:
        if pid is None and (workspace / "child.pid").exists():
            pid = int((workspace / "child.pid").read_text())
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _invocations(workspace):
    return [json.loads(line) for line in (workspace / "invocations.jsonl").read_text().splitlines()]


def _delivered_prompt(name, invocation):
    return invocation["argv"][-1] if name in ARGV_PROMPT_AGENTS else invocation["stdin"]


def _launch_collecting(launcher, config, workspace):
    from src.tools.agent_cost import AgentCostCollector

    collector = AgentCostCollector(agent=agent_name(launcher), task_name="suite/task",
                                   run_settings=config["agent"])
    collector.wrap(launcher.launch_agent)(eval_config=config, task_config_dir="unused",
                                          workspace=str(workspace))
    return collector.attempt()


def test_iterations_mode_is_unchanged(launcher, fake_cli):
    workspace, prompt = fake_cli
    name = agent_name(launcher)
    config = {"agent": {"max_iterations": 3, "timeout_seconds": 10, "python_path": sys.executable}}
    attempt = _launch_collecting(launcher, config, workspace)
    runs = _invocations(workspace)
    assert len(runs) == 1
    expected = prompt.rstrip() + "\n\nFor this optimization, you must iterate up to 3 versions."
    assert _delivered_prompt(name, runs[0]).startswith(expected + "\n\nThe total wall-clock budget")
    assert "no fixed number" not in _delivered_prompt(name, runs[0])
    args = runs[0]["argv"]
    assert "--resume" not in args and "resume" not in args
    if name == "claude_code":
        assert "--no-session-persistence" in args and "--session-id" not in args
    if name == "codex":
        assert "--ephemeral" in args
        assert not any(arg.startswith("sqlite_home=") for arg in args)
        assert runs[0]["sqlite_tmpdir"] == os.environ.get("SQLITE_TMPDIR")
    # One invocation is still recorded through the cost tool.
    assert len(attempt["invocations"]) == 1
    assert attempt["usage"]["input_tokens"] == 100


def _launch_with_limits(launcher, config, workspace, policy=None):
    """A ``limits`` launch as the task runner makes it: under the task's meter; returns what was recorded."""
    from src.tools import agent_time_budget, agent_token_budget

    meter = agent_token_budget.TokenMeter(policy)
    with agent_token_budget.metering(meter), agent_time_budget.recording() as record:
        attempt = _launch_collecting(launcher, config, workspace)
    return attempt, record, meter


@pytest.mark.parametrize("launcher", RESUMING_AGENTS, indirect=True)
def test_limits_mode_is_one_session_that_the_agent_ends(launcher, fake_cli):
    workspace, _ = fake_cli
    name = agent_name(launcher)
    config = {"agent": {"budget_mode": "limits", "max_iterations": 3, "timeout_seconds": 7200}}
    attempt, record, meter = _launch_with_limits(launcher, config, workspace, {"output_tokens": 500000})
    # The agent ended its session with almost all of the time left: that ends the run.
    run, = _invocations(workspace)
    delivered = _delivered_prompt(name, run)
    assert "up to 3 versions" not in delivered and "budget for this agent invocation" not in delivered
    assert "## Budget" in delivered and "no fixed number of versions" in delivered
    assert "2 h (7200 seconds) of agent time" in delivered and "500,000 output tokens" in delivered
    assert "This is your only run" in delivered and "$ARENA_STOP_REPORT" in delivered
    args = run["argv"]
    # The provider session is kept, so that it can be continued if it ends in an error.
    if name == "claude_code":
        assert "--session-id" in args and "--no-session-persistence" not in args
    if name == "codex":
        assert "--ephemeral" not in args and any(arg.startswith("sqlite_home=") for arg in args)
    assert record["mode"] == "limits" and record["stop_reason"] == "agent_stopped"
    assert [session["returncode"] for session in record["sessions"]] == [0]
    assert meter.finish_reason == "agent_stopped" and meter.time_limit == 7200
    assert len(attempt["invocations"]) == 1


@pytest.mark.parametrize("launcher", RESUMING_AGENTS, indirect=True)
def test_limits_mode_continues_an_interrupted_session_and_counts_cost_once(launcher, fake_cli, monkeypatch):
    from src.tools import agent_time_budget

    workspace, _ = fake_cli
    name = agent_name(launcher)
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    monkeypatch.setenv("FAKE_CLI_VERSION", "2.1.290 (Claude Code)")
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "interrupted")
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 60}}
    attempt, record, _ = _launch_with_limits(launcher, config, workspace)
    first, second = _invocations(workspace)
    assert "## Budget" in _delivered_prompt(name, first)
    continuation = _delivered_prompt(name, second)
    assert "ended because of an error outside your work" in continuation
    assert "## Budget" not in continuation
    args = second["argv"]
    if name == "claude_code":
        started = first["argv"]
        assert args[args.index("--resume") + 1] == started[started.index("--session-id") + 1]
        assert "--no-session-persistence" not in args
    elif name == "cursor":
        assert args[args.index("--resume") + 1] == "fake-session"
    else:
        assert args[args.index("resume") + 1] == "fake-thread"
        assert args[-2:] == ["--", "-"]
        assert "--ephemeral" not in args
    # The error was not the agent's decision; the end of the continued session is.
    assert [session["returncode"] for session in record["sessions"]] == [1, 0]
    assert record["stop_reason"] == "agent_stopped"
    assert len(attempt["invocations"]) == 2
    if name == "claude_code":
        # Running totals 0.25 and 0.50 for one session: spend is 0.50, not 0.75.
        assert attempt["total_cost_usd"] == 0.50 and attempt["cost_status"] == "complete"
        assert attempt["usage"]["input_tokens"] == 200
    elif name == "codex":
        # The failed turn reports no usage; the thread total after the continuation is 200.
        assert attempt["usage"] == {"input_tokens": 200, "cached_input_tokens": 0, "output_tokens": 20}
        assert attempt["total_cost_usd"] is None
    else:
        assert attempt["usage"] == {"input_tokens": 200, "output_tokens": 20,
                                    "cache_read_input_tokens": 10}
        assert attempt["total_cost_usd"] is None and attempt["cost_status"] == "not_reported"


@pytest.mark.parametrize("launcher", ["codex"], indirect=True)
@pytest.mark.parametrize("mode", [None, "interrupted", "nonzero"])
def test_codex_resumable_sessions_share_one_private_state_home(launcher, fake_cli, monkeypatch, tmp_path, mode):
    """Codex resumes a thread only with the state databases of the session that created it.

    A confined agent cannot write the operator's configured ``sqlite_home`` or SQLite's default
    temporary directory, so the launcher names one directory in the agent's temporary directory for
    both, for all sessions of a launch.
    """
    from src.tools import agent_time_budget, agent_token_budget

    workspace, _ = fake_cli
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    temporary = tmp_path / "agent tmp"
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))
    config = {"agent": {"budget_mode": "limits", "timeout_seconds": 60}}
    if mode:
        monkeypatch.setenv("ARENA_TEST_CLI_MODE", mode)
    with agent_token_budget.metering(agent_token_budget.TokenMeter()):
        if mode == "nonzero":
            # No thread was started, so there is nothing to continue.
            with pytest.raises(RuntimeError, match="exited with code 7"):
                launcher.launch_agent(config, "unused", str(workspace))
        else:
            launcher.launch_agent(config, "unused", str(workspace))
    runs = _invocations(workspace)
    assert len(runs) == (2 if mode == "interrupted" else 1)
    homes = set()
    for run in runs:
        args = run["argv"]
        values = [arg for arg in args if arg.startswith("sqlite_home=")]
        assert len(values) == 1 and args[args.index(values[0]) - 1] == "-c"
        # A global option: before the resume subcommand and the prompt separator.
        assert args.index(values[0]) < args.index("--")
        assert "resume" not in args or args.index(values[0]) < args.index("resume")
        homes.add(json.loads(values[0].split("=", 1)[1]))
        assert run["state_home_modes"] == ["0o700"]
        # Creating the databases needs a temporary file; SQLite's default directory is not writable either.
        assert run["sqlite_tmpdir"] == json.loads(values[0].split("=", 1)[1])
    assert len(homes) == 1
    home = Path(homes.pop())
    assert home.parent == temporary and home.name.startswith("aka-codex-state-")
    # The databases are this launch's only; nothing is left for a later task's agent.
    assert not home.exists() and not list(temporary.iterdir())


@pytest.mark.parametrize("launcher", ["claude_code"], indirect=True)
def test_claude_cost_with_unknown_cli_version_is_not_guessed_after_a_continuation(launcher, fake_cli, monkeypatch):
    from src.tools import agent_time_budget

    workspace, _ = fake_cli
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "interrupted")
    attempt, _, _ = _launch_with_limits(
        launcher, {"agent": {"budget_mode": "limits", "timeout_seconds": 60}}, workspace)
    assert len(attempt["invocations"]) == 2
    assert attempt["total_cost_usd"] is None and attempt["cost_status"] == "ambiguous"


@pytest.mark.parametrize("launcher", RESUMING_AGENTS, indirect=True)
def test_limits_mode_does_not_continue_with_too_little_time_left(launcher, fake_cli, monkeypatch):
    from src.tools import agent_time_budget, agent_token_budget

    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "interrupted")
    # 60 s is less than a measure/verify cycle (MIN_RESUME_SECONDS): the error ends the run.
    with agent_token_budget.metering(agent_token_budget.TokenMeter()), \
            agent_time_budget.recording() as record, pytest.raises(RuntimeError, match="exited with code 1"):
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 60}},
                              "unused", str(workspace))
    assert len(_invocations(workspace)) == 1
    assert record["stop_reason"] == "agent_error"


@pytest.mark.parametrize("launcher", ["claude_code"], indirect=True)
def test_limits_mode_gives_up_on_an_error_that_repeats(launcher, fake_cli, monkeypatch):
    from src.tools import agent_time_budget, agent_token_budget

    workspace, _ = fake_cli
    monkeypatch.setattr(agent_time_budget, "MIN_RESUME_SECONDS", 0)
    monkeypatch.setattr(agent_time_budget, "RETRY_PAUSE_SECONDS", 0)
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "failed_event")
    with agent_token_budget.metering(agent_token_budget.TokenMeter()), \
            agent_time_budget.recording() as record, pytest.raises(RuntimeError, match="reported a failed result"):
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 60}},
                              "unused", str(workspace))
    assert len(_invocations(workspace)) == agent_time_budget.MAX_FAILED_SESSIONS
    assert record["stop_reason"] == "agent_error"


@pytest.mark.parametrize("launcher", RESUMING_AGENTS, indirect=True)
def test_limits_mode_needs_the_task_runner(launcher, fake_cli):
    workspace, _ = fake_cli
    with pytest.raises(ValueError, match="needs the task runner's meter"):
        launcher.launch_agent({"agent": {"budget_mode": "limits", "timeout_seconds": 60}},
                              "unused", str(workspace))
    assert not (workspace / "invocations.jsonl").exists()


@pytest.mark.parametrize("value", ["token", "time", "tokens", "", False])
def test_invalid_budget_mode_rejected(launcher, value):
    with pytest.raises(ValueError, match="budget_mode"):
        launcher._load_agent_config({"agent": {"budget_mode": value}})


def test_cursor_event_stream_tells_when_a_response_is_being_generated(tmp_path):
    import logging

    cursor = importlib.import_module("agents.cursor.launch_agent")
    activity = cursor._StreamActivity()
    assert not activity.generating()  # the CLI is starting
    activity.event({"type": "system", "subtype": "init"})
    assert activity.generating()  # the request is out
    activity.DELTA_SECONDS = 0.0  # no delta is recent
    activity.event({"type": "thinking", "subtype": "delta", "text": "hm"})
    activity.event({"type": "tool_call", "subtype": "started", "call_id": "a"})
    assert not activity.generating()  # the CLI waits for the command, which may be queued for the GPU
    activity.DELTA_SECONDS = 60.0
    assert activity.generating()  # deltas beside a running tool call: the model goes on
    activity.DELTA_SECONDS = 0.0
    activity.event({"type": "tool_call", "subtype": "started", "call_id": "b"})
    activity.event({"type": "tool_call", "subtype": "completed", "call_id": "a"})
    assert not activity.generating()
    activity.event({"type": "tool_call", "subtype": "completed", "call_id": "b"})
    assert activity.generating()  # every output is in: the next request is out
    activity.event({"type": "tool_call", "subtype": "started"})  # an event without an id
    assert not activity.generating()
    activity.event({"type": "tool_call", "subtype": "completed"})
    assert activity.generating()
    activity.event({"type": "tool_call", "subtype": "started", "call_id": "c"})
    activity.event({"type": "result", "subtype": "success"})
    assert not activity.generating()  # the session is over

    # The launcher hands the events of the CLI's standard output over, and only those.
    events = [{"type": "system", "subtype": "init"}, {"type": "tool_call", "subtype": "started", "call_id": "x"}]
    script = "import sys\n" + "".join(f"print({json.dumps(json.dumps(event))})\n" for event in events) \
        + "print('{\"type\": \"result\"}', file=sys.stderr)\n"
    seen = cursor._StreamActivity()
    seen.DELTA_SECONDS = 0.0
    cursor._run_cursor_process([sys.executable, "-c", script], str(tmp_path), dict(os.environ), 30, [], [],
                               logging.getLogger("test"), activity=seen)
    assert seen._live and seen._running == {"x"} and not seen.generating()


@pytest.mark.parametrize("launcher", ["grok_build"], indirect=True)
def test_grok_build_reports_the_session_and_its_tokens(launcher, fake_cli):
    workspace, _ = fake_cli
    config = {"agent": {"timeout_seconds": 10, "python_path": sys.executable}}
    attempt = _launch_collecting(launcher, config, workspace)
    report, = attempt["invocations"]
    assert report["session_id"] == "fake-grok-session"
    assert report["model"] == "grok-reported-model"
    assert report["usage"] == {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 5,
                               "cache_creation_input_tokens": 2, "reasoning_tokens": 3}
    assert "--reasoning-effort" not in _invocations(workspace)[0]["argv"]


@pytest.mark.parametrize("launcher", ["grok_build"], indirect=True)
def test_grok_build_session_refused_by_the_provider_is_a_failure(launcher, fake_cli, monkeypatch, caplog):
    workspace, _ = fake_cli
    monkeypatch.setenv("ARENA_TEST_CLI_MODE", "refused")
    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="Grok Build exited with code 1"):
        launcher.launch_agent({}, "unused", str(workspace))
    assert "Permission Denied" in caplog.text
    # The CLI repeats the prompt in its stream before the refusal; the log does not.
    assert "user message (" in caplog.text
    assert "second line" not in caplog.text


def test_grok_build_runs_with_the_iteration_budget_only():
    from src.tools.agent_time_budget import validate_run_budget_mode

    module = importlib.import_module("agents.grok_build.launch_agent")
    with pytest.raises(ValueError, match="not supported by grok_build"):
        module._load_agent_config({"agent": {"budget_mode": "limits"}})
    with pytest.raises(ValueError, match="not supported by agent 'grok_build'"):
        validate_run_budget_mode("grok_build", {"budget_mode": "limits"})


def test_grok_build_effort_is_checked_before_launch():
    module = importlib.import_module("agents.grok_build.launch_agent")
    with pytest.raises(ValueError, match="effort"):
        module._load_agent_config({"agent": {"effort": "extreme"}})
    config = module._load_agent_config({"agent": {"effort": "high"}})
    cmd = module._build_command("grok", "/workspace", config)
    assert cmd[cmd.index("--reasoning-effort") + 1] == "high"
