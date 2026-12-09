"""Token budgets: policy, tokenizer factors, the meter's feeds, and the session loop. No model is called."""
import json
import logging
import subprocess
import sys

import pytest

from src.tools import agent_time_budget as budget
from src.tools import agent_token_budget as tokens
from src.tools.agent_cost import report_agent_usage
from src.tools.agent_time_budget import SessionOutcome, raise_for_sessions, run_sessions, validate_run_budget_mode

LOGGER = logging.getLogger(__name__)
POLICY = {"output_tokens": 1000, "context_tokens": 50000, "uncalibrated": True}


def meter(policy=None, **options):
    return tokens.TokenMeter(tokens.resolve_token_budget({"token_budget": policy or POLICY}), **options)


def test_policy_is_validated_and_output_tokens_are_required():
    assert tokens.resolve_token_budget({}) is None
    assert tokens.resolve_token_budget({"token_budget": {"output_tokens": 5, "gpu_seconds": 30}}) == {
        "output_tokens": 5, "gpu_seconds": 30.0, "uncalibrated": False, "gateway": True}
    for bad in ([], {"context_tokens": 5}, {"output_tokens": 0}, {"output_tokens": 1.5}, {"output_tokens": True},
                {"output_tokens": 5, "gpu_seconds": "auto"}, {"output_tokens": 5, "gpu_seconds": -1},
                {"output_tokens": 5, "usd": 3}, {"output_tokens": 5, "uncalibrated": "yes"},
                {"output_tokens": 5, "gateway": "no"}):
        with pytest.raises(ValueError, match="token_budget"):
            tokens.resolve_token_budget({"token_budget": bad})


def test_a_model_without_a_tokenizer_factor_is_refused_unless_the_run_accepts_raw_tokens():
    table = {"version": "t1", "models": {"claude-": 0.8, "claude-fable-": 0.75, "gpt-": 1.0}}
    assert tokens.calibration_factor("claude-fable-5-2", table) == 0.75  # the longest prefix
    assert tokens.calibration_factor("claude-opus-5-5", table) == 0.8
    assert tokens.calibration_factor("deepseek-x", table) is None
    assert tokens.resolve_calibration({"uncalibrated": False}, "gpt-9", table) == (1.0, "t1")
    with pytest.raises(ValueError, match="No tokenizer factor"):
        tokens.resolve_calibration({"uncalibrated": False}, "deepseek-x", table)
    with pytest.raises(ValueError, match="agent.model"):
        tokens.resolve_calibration({"uncalibrated": False}, None, table)
    assert tokens.resolve_calibration({"uncalibrated": True}, None, table) == (1.0, None)
    shipped = tokens.load_calibration()
    assert isinstance(shipped["version"], str) and all(0.2 <= f <= 5 for f in shipped["models"].values())


def test_run_validation_checks_the_token_budget_before_any_task_starts():
    assert validate_run_budget_mode("codex", {"budget_mode": "tokens", "token_budget": POLICY}) == "tokens"
    with pytest.raises(ValueError, match="token_budget section"):
        validate_run_budget_mode("codex", {"budget_mode": "tokens"})
    with pytest.raises(ValueError, match="not supported"):
        validate_run_budget_mode("geak", {"budget_mode": "tokens", "token_budget": POLICY})
    with pytest.raises(ValueError, match="budget_mode: tokens"):
        validate_run_budget_mode("codex", {"budget_mode": "time", "token_budget": POLICY})
    with pytest.raises(ValueError, match="No tokenizer factor|agent.model"):
        validate_run_budget_mode("codex", {"budget_mode": "tokens", "token_budget": {"output_tokens": 5}})


def test_usage_adds_up_by_the_providers_convention():
    separate = {"input_tokens": 10, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 3000,
                "output_tokens": 50}
    assert tokens.classify(separate, "cache_separate") == {"context_tokens": 3210, "output_tokens": 50}
    included = {"input_tokens": 3210, "cached_input_tokens": 3000, "output_tokens": 50, "reasoning_output_tokens": 40}
    assert tokens.classify(included, "cache_included") == {"context_tokens": 3210, "output_tokens": 50}
    assert tokens.classify({"prompt_tokens": 7, "completion_tokens": 2}, "cache_included") == {
        "context_tokens": 7, "output_tokens": 2}
    assert tokens.classify({"input_tokens": "many", "output_tokens": -4}, "cache_included") == {
        "context_tokens": 0, "output_tokens": 0}
    with pytest.raises(ValueError):
        tokens.classify({}, "cursor")


def test_the_meter_scales_by_the_tokenizer_factor_and_names_the_limit_reached(tmp_path):
    status = tmp_path / "status.json"
    counted = meter(model="m", factor=0.5, calibration="t1", status_path=status)
    counted.observe({"input_tokens": 100, "output_tokens": 1000}, convention="cache_included", source="gateway")
    assert counted.used() == {"context_tokens": 50, "output_tokens": 500} and counted.stop_reason() is None
    assert counted.remaining() == {"context_tokens": 49950, "output_tokens": 500}
    assert json.loads(status.read_text())["output_tokens"] == {"limit": 1000, "used": 500, "remaining": 500}
    counted.observe({"input_tokens": 100, "output_tokens": 1200}, convention="cache_included", source="gateway")
    assert counted.stop_reason() == "output_tokens" and not counted.can_resume()
    record = counted.record()
    assert record["used"]["output_tokens"] == 1100 and record["reported"]["output_tokens"] == 2200
    assert record["overrun"] == {"context_tokens": 0, "output_tokens": 100}
    assert record["enforcement"] == "request" and record["tokenizer_factor"] == 0.5 and record["calibration"] == "t1"
    assert json.loads(status.read_text())["exhausted"] == "output_tokens"
    guard = meter({"output_tokens": 10 ** 9, "context_tokens": 100, "uncalibrated": True})
    guard.observe({"input_tokens": 5, "cache_read_input_tokens": 95, "output_tokens": 1}, convention="cache_separate",
                  source="stream")
    assert guard.stop_reason() == "context_tokens" and guard.record()["enforcement"] == "response"


def test_feeds_do_not_count_the_same_tokens_twice():
    counted = meter()
    with tokens.metering(counted):
        # A launcher that reads its CLI's stream, then reports the session's total.
        counted.observe({"input_tokens": 100, "output_tokens": 30}, convention="cache_separate", source="stream")
        counted.observe({"input_tokens": 100, "output_tokens": 30}, convention="cache_separate", source="stream")
        report_agent_usage(usage={"input_tokens": 200, "output_tokens": 75}, usage_scope="invocation",
                           usage_convention="cache_separate", session_id="s")
        # The session total is higher than what the stream showed (a sub-agent): the higher value counts.
        assert counted.used() == {"context_tokens": 200, "output_tokens": 75}
        assert counted.record()["feed"] == "stream"
        # Once the gateway has seen a response, it alone is the count.
        counted.observe({"input_tokens": 500, "output_tokens": 90}, convention="cache_separate", source="gateway")
        assert counted.used() == {"context_tokens": 500, "output_tokens": 90} and counted.record()["feed"] == "gateway"
    report_agent_usage(usage={"output_tokens": 10 ** 6}, usage_scope="invocation", usage_convention="cache_separate")
    assert counted.used()["output_tokens"] == 90  # outside the block nothing reaches the meter


def test_session_reports_follow_their_scope_and_need_a_convention():
    counted = meter()
    with tokens.metering(counted):
        report_agent_usage(usage={"input_tokens": 100, "output_tokens": 10}, usage_scope="session",
                           usage_convention="cache_included", session_id="thread")
        report_agent_usage(usage={"input_tokens": 300, "output_tokens": 25}, usage_scope="session",
                           usage_convention="cache_included", session_id="thread")  # a running total, not a new amount
        assert counted.used() == {"context_tokens": 300, "output_tokens": 25}
        report_agent_usage(usage={"output_tokens": 999}, usage_scope="invocation", session_id="x")
        assert counted.used()["output_tokens"] == 25 and counted.record()["enforcement"] == "session"


def test_a_resumed_task_goes_on_from_what_it_used(tmp_path):
    state = tmp_path / "budget.json"
    first = meter(state_path=state, gpu_seconds=lambda: 42.0)
    first.observe({"input_tokens": 10, "output_tokens": 400}, convention="cache_included", source="gateway")
    second = meter(state_path=state)
    assert second.used()["output_tokens"] == 400 and second.prior_gpu_seconds == 42.0
    second.observe({"output_tokens": 700}, convention="cache_included", source="gateway")
    assert second.stop_reason() == "output_tokens"
    with pytest.raises(ValueError, match="resume"):
        meter({"output_tokens": 5000, "uncalibrated": True}, state_path=state)


class FakeAgent:
    """Each session spends the scripted output tokens and then ends its turn."""

    def __init__(self, counted, spends, *, convention="cache_included", report=True):
        self.counted, self.spends, self.convention, self.report = counted, list(spends), convention, report
        self.now, self.calls = 0.0, []

    def clock(self):
        return self.now

    def __call__(self, prompt, resume_id, timeout):
        self.calls.append((prompt, resume_id, timeout))
        self.now += 100
        if self.report:
            report_agent_usage(usage={"input_tokens": 50, "output_tokens": self.spends[len(self.calls) - 1]},
                               usage_scope="invocation", usage_convention=self.convention, session_id="s")
        return SessionOutcome(returncode=0, session_id="s", seconds=100)


def test_sessions_are_resumed_until_the_output_budget_is_used():
    counted = meter({"output_tokens": 10000, "uncalibrated": True})
    agent = FakeAgent(counted, [3000, 3000, 5000, 1])
    with tokens.metering(counted):
        runs = run_sessions(agent, mode="tokens", prompt="P", timeout_seconds=3600, logger=LOGGER,
                            clock=agent.clock, min_resume_seconds=0)
        raise_for_sessions(runs, mode="tokens", agent_label="Fake", timeout_seconds=3600)
    assert len(runs) == 3 and [call[1] for call in agent.calls] == [None, "s", "s"]
    assert "7,000 output tokens" in agent.calls[1][0] and "58 minutes" in agent.calls[1][0]
    assert counted.record()["stop_reason"] == "output_tokens" and counted.record()["overrun"]["output_tokens"] == 1000


def test_the_time_guardrail_and_an_uncounted_session_end_a_token_budget_run():
    counted = meter({"output_tokens": 10 ** 6, "uncalibrated": True})
    agent = FakeAgent(counted, [10] * 50)
    with tokens.metering(counted):
        runs = run_sessions(agent, mode="tokens", prompt="P", timeout_seconds=250, logger=LOGGER,
                            clock=agent.clock, min_resume_seconds=100)
    assert len(runs) == 2 and counted.record()["stop_reason"] == "time"

    silent = meter({"output_tokens": 10 ** 6, "uncalibrated": True})
    agent = FakeAgent(silent, [10] * 5, report=False)
    with tokens.metering(silent):
        runs = run_sessions(agent, mode="tokens", prompt="P", timeout_seconds=3600, logger=LOGGER,
                            clock=agent.clock, min_resume_seconds=0)
    assert len(runs) == 1 and silent.record()["stop_reason"] == "unmetered" and silent.record()["feed"] is None

    with pytest.raises(ValueError, match="token meter"):
        run_sessions(agent, mode="tokens", prompt="P", timeout_seconds=10, logger=LOGGER)


def test_a_running_session_is_stopped_when_the_meter_says_so(monkeypatch):
    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    counted = meter()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with tokens.metering(counted):
            counted.observe({"output_tokens": 5000}, convention="cache_included", source="stream")
            with pytest.raises(subprocess.TimeoutExpired):
                budget.wait_for_process(process, 20)
            # The launcher reports such a session as timed out; in tokens mode that is the budget, not a failure.
            raise_for_sessions([SessionOutcome(timed_out=True, returncode=-15)], mode="tokens",
                               agent_label="Fake", timeout_seconds=20)
        with pytest.raises(TimeoutError):
            raise_for_sessions([SessionOutcome(timed_out=True, returncode=-15)], mode="time",
                               agent_label="Fake", timeout_seconds=20)
    finally:
        process.kill(), process.wait()


def test_the_prompt_states_the_limits_and_where_to_read_what_is_left():
    counted = meter({"output_tokens": 400000, "context_tokens": 40000000, "gpu_seconds": 3600,
                     "uncalibrated": True})
    assert budget.open_ended_guidance("iterations") is None
    assert "wall-clock budget allows" in budget.open_ended_guidance("time")
    with pytest.raises(ValueError, match="token meter"):
        budget.open_ended_guidance("tokens")
    with tokens.metering(counted):
        text = budget.open_ended_guidance("tokens")
    assert "400,000 output tokens" in text and "40,000,000 tokens" in text and "3600 seconds" in text
    assert 'cat "$ARENA_AGENT_BUDGET"' in text and budget.resumes_sessions("tokens")
    assert not budget.resumes_sessions("iterations")


def test_a_token_budget_task_tells_the_agent_and_keeps_the_evidence(tmp_path, monkeypatch):
    """The whole task lifecycle on the CPU fixture task of test_task_run_v2."""
    import os
    from pathlib import Path
    from types import SimpleNamespace

    from src import model_gateway
    from src.task_run import run_task_v2
    from tests.test_task_run_v2 import package, read_report

    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)
    seen = {}

    def launcher(**kwargs):
        status = Path(os.environ["ARENA_AGENT_BUDGET"])
        seen.update(before=json.loads(status.read_text())["output_tokens"], inside=status.parent == Path(kwargs["workspace"]),
                    text=budget.open_ended_guidance("tokens"))
        report_agent_usage(usage={"input_tokens": 900, "output_tokens": 120}, usage_scope="invocation",
                           usage_convention="cache_included", session_id="s")
        seen["after"] = json.loads(status.read_text())["output_tokens"]
        # What a launcher does for a CLI that takes a base URL; no request is sent here.
        seen["gateway"] = model_gateway.endpoint("http://127.0.0.1:9")
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")

    arguments = dict(
        eval_config={"agent": {"template": "codex", "budget_mode": "tokens", "token_budget": POLICY}},
        agent=SimpleNamespace(value="codex"), task_name="suite/protocol_fixture",
        task_config_dir=str(package(tmp_path)), run_directory=tmp_path / "run", timestamp="fixture", logger=LOGGER)
    complete, workspace = run_task_v2(agent_launcher=launcher, **arguments)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"]
    assert seen["before"] == {"limit": 1000, "used": 0, "remaining": 1000} and seen["inside"]
    assert seen["after"] == {"limit": 1000, "used": 120, "remaining": 880} and "1,000 output tokens" in seen["text"]
    used = report["agent_execution"]["token_budget"]
    assert used["used"] == {"context_tokens": 900, "output_tokens": 120} and used["enforcement"] == "session"
    assert used["limits"] == {"output_tokens": 1000, "context_tokens": 50000} and used["calibration"] is None
    assert seen["gateway"].startswith("http://127.0.0.1:")
    assert used["gateway"]["requests"] == 0 and used["gateway"]["upstreams"] == ["127.0.0.1"]
    assert tokens.active() is None and "ARENA_AGENT_BUDGET" not in os.environ
    assert model_gateway.endpoint("http://127.0.0.1:9") is None  # the gateway ended with the launch
