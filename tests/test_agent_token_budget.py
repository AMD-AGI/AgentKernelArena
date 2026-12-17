"""The usage meter and the token limits of a limits run: policy, feeds, status and the task record. No model is called."""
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
POLICY = {"output_tokens": 1000, "context_tokens": 50000}


def meter(policy=None, **options):
    return tokens.TokenMeter(tokens.resolve_token_budget({"token_budget": policy or POLICY}), **options)


def test_policy_is_validated_and_a_run_without_one_takes_the_standard_limit():
    assert tokens.resolve_token_budget({}) is None
    assert tokens.resolve_token_budget({"token_budget": {"output_tokens": 5, "gpu_seconds": 30}}) == {
        "output_tokens": 5, "gpu_seconds": 30.0, "gateway": True}
    # The standard limit applies where the run names none, with or without a section.
    assert tokens.resolve_token_budget({}, standard_output_tokens=7) == {"output_tokens": 7, "gateway": True}
    assert tokens.resolve_token_budget({"token_budget": {"context_tokens": 9, "gateway": False}},
                                       standard_output_tokens=7) == {
        "output_tokens": 7, "context_tokens": 9, "gateway": False}
    assert tokens.resolve_token_budget({"token_budget": {"output_tokens": 5}}, standard_output_tokens=7)[
        "output_tokens"] == 5
    # Without a standard, a section may hold only guardrails: output is then counted, not limited.
    assert tokens.resolve_token_budget({"token_budget": {"context_tokens": 9}}) == {"context_tokens": 9, "gateway": True}
    for bad in ([], {"output_tokens": 0}, {"output_tokens": 1.5}, {"output_tokens": True},
                {"output_tokens": 5, "gpu_seconds": "auto"}, {"output_tokens": 5, "gpu_seconds": -1},
                {"output_tokens": 5, "usd": 3}, {"output_tokens": 5, "uncalibrated": True},
                {"output_tokens": 5, "gateway": "no"}):
        with pytest.raises(ValueError, match="token_budget"):
            tokens.resolve_token_budget({"token_budget": bad})


def test_run_validation_checks_the_token_budget_before_any_task_starts():
    assert validate_run_budget_mode("codex", {"budget_mode": "limits", "token_budget": POLICY}) == "limits"
    assert validate_run_budget_mode("codex", {"budget_mode": "limits"}) == "limits"
    with pytest.raises(ValueError, match="not supported"):
        validate_run_budget_mode("geak", {"budget_mode": "limits", "token_budget": POLICY})
    with pytest.raises(ValueError, match="budget_mode: limits"):
        validate_run_budget_mode("codex", {"budget_mode": "iterations", "token_budget": POLICY})
    with pytest.raises(ValueError, match="output_tokens"):
        validate_run_budget_mode("codex", {"budget_mode": "limits", "token_budget": {"output_tokens": -5}})
    # The agent-time limit of a limits run is a whole number of seconds: a task would fail on
    # anything else only after its baseline had run.
    assert validate_run_budget_mode("codex", {"budget_mode": "limits", "timeout_seconds": 3600}) == "limits"
    for bad in ("3600", 0, -5, 1.5, True):
        with pytest.raises(ValueError, match="timeout_seconds must be a positive integer"):
            validate_run_budget_mode("codex", {"budget_mode": "limits", "timeout_seconds": bad})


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


def test_the_meter_counts_the_providers_tokens_and_names_the_limit_reached(tmp_path):
    status = tmp_path / "status.json"
    counted = meter(model="m", status_path=status)
    counted.observe({"input_tokens": 100, "output_tokens": 500}, convention="cache_included", source="gateway")
    assert counted.used() == {"context_tokens": 100, "output_tokens": 500} and counted.stop_reason() is None
    assert counted.remaining() == {"context_tokens": 49900, "output_tokens": 500}
    assert json.loads(status.read_text())["output_tokens"] == {"limit": 1000, "used": 500, "remaining": 500}
    counted.observe({"input_tokens": 100, "output_tokens": 600}, convention="cache_included", source="gateway")
    assert counted.stop_reason() == "output_tokens"
    record = counted.record()
    assert record["used"] == {"context_tokens": 200, "output_tokens": 1100}
    assert record["overrun"] == {"context_tokens": 0, "output_tokens": 100}
    assert record["enforcement"] == "request" and record["model"] == "m"
    assert json.loads(status.read_text())["exhausted"] == "output_tokens"
    guard = meter({"output_tokens": 10 ** 9, "context_tokens": 100})
    guard.observe({"input_tokens": 5, "cache_read_input_tokens": 95, "output_tokens": 1}, convention="cache_separate",
                  source="stream")
    assert guard.stop_reason() == "context_tokens" and guard.record()["enforcement"] == "response"


def test_a_meter_without_limits_only_counts(tmp_path):
    status = tmp_path / "status.json"
    counted = tokens.TokenMeter(status_path=status)
    counted.observe({"input_tokens": 10 ** 9, "output_tokens": 10 ** 9}, convention="cache_included", source="stream")
    assert counted.stop_reason() is None and counted.remaining() == {} and counted.use_gateway
    assert counted.record()["limits"] == {} and counted.record()["overrun"] == {}
    assert json.loads(status.read_text())["output_tokens"] == {"limit": None, "used": 10 ** 9, "remaining": None}
    assert counted.snapshot() == {"agent_seconds": None, "context_tokens": 10 ** 9, "output_tokens": 10 ** 9}


def test_the_status_file_tells_the_agent_its_time_and_the_record_keeps_where_it_ended(tmp_path):
    status, now = tmp_path / "status.json", [100.0]
    counted = meter(status_path=status)
    assert "time_seconds" not in json.loads(status.read_text())  # no session loop has started the clock
    counted.start_clock(3600, lambda: now[0])
    assert json.loads(status.read_text())["time_seconds"] == {"limit": 3600, "used": 100.0, "remaining": 3500.0}
    now[0] = 250.0
    counted.publish()
    assert json.loads(status.read_text())["time_seconds"]["used"] == 250.0
    assert counted.snapshot()["agent_seconds"] == 250.0
    counted.finish("agent_stopped")
    now[0] = 9999.0  # the final evaluation goes on after the agent has stopped
    counted.finish("time_limit")
    assert counted.agent_seconds() == 250.0 and counted.finish_reason == "agent_stopped"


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
        # The gateway sees every request, so once it has seen a response it leads the count.
        counted.observe({"input_tokens": 500, "output_tokens": 90}, convention="cache_separate", source="gateway")
        assert counted.used() == {"context_tokens": 500, "output_tokens": 90} and counted.record()["feed"] == "gateway"
        assert "beyond_gateway" not in counted.record()
    report_agent_usage(usage={"output_tokens": 10 ** 6}, usage_scope="invocation", usage_convention="cache_separate")
    assert counted.used()["output_tokens"] == 90  # outside the block nothing reaches the meter


def test_the_count_does_not_go_back_when_the_gateway_has_seen_less_than_another_feed():
    counted = meter({"output_tokens": 100})
    counted.observe({"input_tokens": 900, "output_tokens": 120}, convention="cache_included", source="stream")
    assert counted.stop_reason() == "output_tokens"
    # A response that did not pass through the gateway stays counted when the gateway sees its first one:
    # the feeds see the same responses, so the largest count stands, and a limit that was reached stays reached.
    counted.observe({"input_tokens": 50, "output_tokens": 5}, convention="cache_included", source="gateway")
    assert counted.used() == {"context_tokens": 900, "output_tokens": 120}
    assert counted.stop_reason() == "output_tokens" and counted.remaining() == {"output_tokens": 0}
    record = counted.record()
    assert record["feed"] == "gateway" and record["beyond_gateway"] == {"context_tokens": 850, "output_tokens": 115}


def test_the_count_does_not_go_back_when_a_later_report_sums_to_less():
    counted = meter({"output_tokens": 1000})
    with tokens.metering(counted):
        report_agent_usage(usage={"input_tokens": 400, "output_tokens": 300}, usage_scope="session",
                           usage_convention="cache_separate", session_id="s")
        assert counted.used() == {"context_tokens": 400, "output_tokens": 300}
        # The same session reported again with less (a CLI that restarted its count): what was counted stands.
        report_agent_usage(usage={"input_tokens": 100, "output_tokens": 50}, usage_scope="session",
                           usage_convention="cache_separate", session_id="s")
        assert counted.used()["output_tokens"] >= 300 and counted.used()["context_tokens"] >= 400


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
    first.start_clock(3600, lambda: 900.0)
    first.observe({"input_tokens": 10, "output_tokens": 400}, convention="cache_included", source="gateway")
    second = meter(state_path=state)
    assert second.used()["output_tokens"] == 400 and second.prior_gpu_seconds == 42.0
    assert second.prior_agent_seconds == 900.0
    second.observe({"output_tokens": 700}, convention="cache_included", source="gateway")
    assert second.stop_reason() == "output_tokens"
    with pytest.raises(ValueError, match="resume"):
        meter({"output_tokens": 5000}, state_path=state)


def test_a_resumed_task_keeps_its_time_limit(tmp_path):
    state = tmp_path / "budget.json"
    first = tokens.TokenMeter(state_path=state, time_limit=3600)
    assert json.loads(state.read_text())["time_limit"] == 3600 and first.configured_time_limit == 3600
    with pytest.raises(ValueError, match="time limit on resume"):
        tokens.TokenMeter(state_path=state, time_limit=7200)
    # An invocation that states none (the task is only evaluated) goes on under the one it has.
    assert tokens.TokenMeter(state_path=state).configured_time_limit == 3600
    assert tokens.TokenMeter(state_path=state, time_limit=3600.0).configured_time_limit == 3600.0
    # A record that names no time limit was not written under this one: what the task has used
    # was not counted against it.
    saved = json.loads(state.read_text())
    state.write_text(json.dumps({name: value for name, value in saved.items() if name != "time_limit"}))
    with pytest.raises(tokens.BudgetChanged, match="time limit on resume"):
        tokens.TokenMeter(state_path=state, time_limit=3600)
    assert tokens.TokenMeter(state_path=state).configured_time_limit is None


def test_the_limits_of_a_resumed_task_can_be_checked_without_opening_its_meter(tmp_path):
    limits = {"budget_mode": "limits"}
    # A task that has no saved limits yet takes any.
    tokens.check_resumed_limits(limits, state_directory=tmp_path, standard_output_tokens=5000, time_limit=3600)
    tokens.open_meter(limits, workspace=tmp_path, state_directory=tmp_path,
                      standard_output_tokens=5000, time_limit=3600)
    before = (tmp_path / "agent_token_budget.json").read_bytes()
    tokens.check_resumed_limits(limits, state_directory=tmp_path, standard_output_tokens=5000, time_limit=3600)
    # Evaluated only: the invocation states no time limit, and the task keeps the one it has.
    tokens.check_resumed_limits(limits, state_directory=tmp_path, standard_output_tokens=5000)
    with pytest.raises(tokens.BudgetChanged, match="time limit on resume"):
        tokens.check_resumed_limits(limits, state_directory=tmp_path, standard_output_tokens=5000, time_limit=60)
    with pytest.raises(tokens.BudgetChanged, match="budget mode or token budget"):
        tokens.check_resumed_limits(limits, state_directory=tmp_path, standard_output_tokens=9000, time_limit=3600)
    # The same task as an iterations run: no token limit and no agent-time limit of the task.
    with pytest.raises(tokens.BudgetChanged, match="budget mode or token budget"):
        tokens.check_resumed_limits({"budget_mode": "iterations"}, state_directory=tmp_path)
    # The check reads the saved limits and writes nothing.
    assert (tmp_path / "agent_token_budget.json").read_bytes() == before


def test_the_agent_time_the_meter_tells_never_goes_back(tmp_path):
    state, readings = tmp_path / "budget.json", [100.0, 40.0, 130.0]
    counted = tokens.TokenMeter(state_path=state)
    counted.start_clock(3600, lambda: readings[0])
    assert counted.agent_seconds() == 100.0
    readings.pop(0)  # a source of credited time reported late: the count is behind for a moment
    assert counted.agent_seconds() == 100.0 and counted.snapshot()["agent_seconds"] == 100.0
    counted.publish()
    assert json.loads(state.read_text())["agent_seconds"] == 100.0
    readings.pop(0)
    assert counted.agent_seconds() == 130.0


def test_the_meter_keeps_the_search_of_the_task(tmp_path):
    state = tmp_path / "budget.json"
    first = tokens.TokenMeter(state_path=state)
    assert json.loads(state.read_text())["search"] == {"stop_reason": None, "sessions": 0, "unreported_stops": 0}
    first.note_search(sessions=2, unreported_stops=1)
    first.finish("agent_stopped")
    second = tokens.TokenMeter(state_path=state)
    assert (second.prior_finish_reason, second.prior_sessions, second.prior_unreported_stops) == ("agent_stopped", 2, 1)
    # Opening the meter alone changes nothing of it: an invocation that starts no session keeps the record.
    assert json.loads(state.read_text())["search"] == {"stop_reason": "agent_stopped", "sessions": 2,
                                                         "unreported_stops": 1}
    second.note_search(sessions=3, unreported_stops=1)  # a session runs again
    assert json.loads(state.read_text())["search"] == {"stop_reason": None, "sessions": 3, "unreported_stops": 1}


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


def test_a_session_that_ends_is_the_end_of_the_run_whatever_is_left_of_the_tokens():
    counted = meter({"output_tokens": 10000})
    agent = FakeAgent(counted, [3000, 3000])
    with tokens.metering(counted), budget.recording() as record:
        runs = run_sessions(agent, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER, clock=agent.clock)
        raise_for_sessions(runs, mode="limits", agent_label="Fake", timeout_seconds=3600)
    assert len(runs) == 1 and record["stop_reason"] == "agent_stopped"
    assert counted.remaining()["output_tokens"] == 7000 and counted.agent_seconds() == 100.0


def test_a_session_report_over_the_limit_is_recorded_as_the_limit_and_its_overrun():
    counted = meter({"output_tokens": 10000})
    agent = FakeAgent(counted, [11000])
    with tokens.metering(counted), budget.recording() as record:
        run_sessions(agent, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER, clock=agent.clock)
    assert record["stop_reason"] == "output_token_limit" and counted.finish_reason == "output_token_limit"
    assert counted.record()["overrun"]["output_tokens"] == 1000 and counted.record()["enforcement"] == "session"

    silent = meter({"output_tokens": 10 ** 6})
    agent = FakeAgent(silent, [10], report=False)
    with tokens.metering(silent):
        run_sessions(agent, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER, clock=agent.clock)
    assert silent.record()["feed"] is None and silent.record()["enforcement"] is None  # nothing could be counted


def test_a_running_session_is_stopped_when_the_meter_says_so(monkeypatch):
    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    counted = meter()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with tokens.metering(counted):
            counted.observe({"output_tokens": 5000}, convention="cache_included", source="stream")
            with pytest.raises(subprocess.TimeoutExpired):
                budget.wait_for_process(process, 20)
            # The launcher reports such a session as timed out; in limits mode that is the budget, not a failure.
            raise_for_sessions([SessionOutcome(timed_out=True, returncode=-15)], mode="limits",
                               agent_label="Fake", timeout_seconds=20)
            # A CLI that the gateway refused may also end with an error of its own: the same.
            raise_for_sessions([SessionOutcome(returncode=1)], mode="limits", agent_label="Fake", timeout_seconds=20)
        with pytest.raises(TimeoutError):
            raise_for_sessions([SessionOutcome(timed_out=True, returncode=-15)], mode="iterations",
                               agent_label="Fake", timeout_seconds=20)
    finally:
        process.kill(), process.wait()


def test_the_prompt_states_the_limits_and_where_to_read_what_is_left():
    counted = meter({"output_tokens": 400000, "context_tokens": 40000000, "gpu_seconds": 3600})
    assert budget.open_ended_guidance("iterations") is None
    with pytest.raises(ValueError, match="meter"):
        budget.open_ended_guidance("limits", 28800)
    with tokens.metering(counted):
        text = budget.open_ended_guidance("limits", 28800)
        with pytest.raises(ValueError, match="time limit"):
            budget.open_ended_guidance("limits")
    assert "8 h (28800 seconds)" in text
    assert "400,000 output tokens" in text and "40,000,000 tokens" in text and "3600 seconds" in text
    assert 'cat "$ARENA_AGENT_BUDGET"' in text and "`$ARENA_STOP_REPORT`" in text
    assert budget.resumes_sessions("limits") and not budget.resumes_sessions("iterations")


def test_a_limits_task_tells_the_agent_and_keeps_the_evidence(tmp_path, monkeypatch):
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
                    timeout=kwargs["eval_config"]["agent"]["timeout_seconds"],
                    text=budget.open_ended_guidance("limits", kwargs["eval_config"]["agent"]["timeout_seconds"]),
                    journal=os.environ.get("ARENA_EVAL_JOURNAL"))
        report_agent_usage(usage={"input_tokens": 900, "output_tokens": 120}, usage_scope="invocation",
                           usage_convention="cache_included", session_id="s")
        seen["after"] = json.loads(status.read_text())["output_tokens"]
        # What a launcher does for a CLI that takes a base URL; no request is sent here.
        seen["gateway"] = model_gateway.endpoint("http://127.0.0.1:9")
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")
        Path(os.environ["ARENA_STOP_REPORT"]).write_text("no_more_ideas\nNothing left that I expect to help.\n")

    arguments = dict(
        eval_config={"agent": {"template": "codex", "budget_mode": "limits", "token_budget": POLICY}},
        agent=SimpleNamespace(value="codex"), task_name="suite/protocol_fixture",
        task_config_dir=str(package(tmp_path)), run_directory=tmp_path / "run", timestamp="fixture", logger=LOGGER)
    complete, workspace = run_task_v2(agent_launcher=launcher, **arguments)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"]
    assert seen["before"] == {"limit": 1000, "used": 0, "remaining": 1000} and seen["inside"]
    assert seen["after"] == {"limit": 1000, "used": 120, "remaining": 880} and "1,000 output tokens" in seen["text"]
    # The run named no time limit: the benchmark's standard one applies, not the template's timeout.
    assert seen["timeout"] == budget.STANDARD_TIMEOUT_SECONDS and "8 h (28800 seconds)" in seen["text"]
    record = report["agent_execution"]["budget"]
    assert record["mode"] == "limits" and record["stop_reason"] == "agent_stopped"
    assert record["stop_report"] == {"category": "no_more_ideas", "text": "Nothing left that I expect to help."}
    used = record["tokens"]
    assert used["used"] == {"context_tokens": 900, "output_tokens": 120} and used["enforcement"] == "session"
    assert used["limits"] == {"output_tokens": 1000, "context_tokens": 50000}
    # Time lost to failed model requests is reported by the gateway, and counted: it is not a credit.
    assert record["time"]["used_s"] >= 0 and record["time"]["credited_s"] == {
        "gpu_queue": 0.0, "session_pauses": 0.0}
    assert record["gateway"]["retry_wait_seconds"] == 0.0
    # The run ended before the first mark of agent time: no copy of the candidate was due.
    assert record["snapshots"] == {"directory": "snapshots", "copied": [], "incomplete": [], "unstable": [],
                                   "missed": [], "failed": []}
    assert record["time"]["gpu_queue"] is None  # the run does not share its GPU
    assert seen["gateway"].startswith("http://127.0.0.1:")
    assert record["gateway"]["requests"] == 0 and record["gateway"]["upstreams"] == ["127.0.0.1"]
    # The fixture task has no schema-v3 evaluator, so nothing records the agent's own runs.
    assert seen["journal"] is None and record["evaluations"] is None
    assert tokens.active() is None and "ARENA_AGENT_BUDGET" not in os.environ and "ARENA_STOP_REPORT" not in os.environ
    assert model_gateway.endpoint("http://127.0.0.1:9") is None  # the gateway ended with the launch


def test_a_task_with_the_evaluator_keeps_the_agents_own_evaluations(tmp_path, monkeypatch):
    """The journal's wiring on the CPU fixture task; the launcher writes what the schema-v3 evaluator would."""
    import os
    from pathlib import Path
    import time
    from types import SimpleNamespace

    from src.task_run import run_task_v2
    from src.tools import agent_eval_journal
    from tests.test_task_run_v2 import package, read_report

    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)
    # The fixture has no ``_aka_eval`` directory: treat its workspace as one that holds the evaluator.
    monkeypatch.setattr("src.task_contract.EVAL_DIR", ".")
    monkeypatch.setattr(agent_eval_journal, "POLL_SECONDS", 0.01)
    seen = {}

    def launcher(**kwargs):
        workspace = Path(kwargs["workspace"])
        journal = Path(os.environ["ARENA_EVAL_JOURNAL"])
        kept = workspace.parent / ".task-sessions" / workspace.name / agent_eval_journal.RECORD_NAME
        seen.update(inside=journal.parent == workspace, kept=kept,
                    text=budget.open_ended_guidance("limits", kwargs["eval_config"]["agent"]["timeout_seconds"]))

        def note(action, ms=None):
            case = {"id": "one", "status": "PASS", **({"ms": ms} if ms else {})}
            with journal.open("a") as stream:
                stream.write(json.dumps({"t": 0, "role": "candidate", "action": action, "status": "PASS",
                                         "cases": [case]}) + "\n")

        def recorded(lines):  # the worker follows the file while the agent works
            deadline = time.monotonic() + 10
            while (not kept.exists() or len(kept.read_text().splitlines()) < lines) and time.monotonic() < deadline:
                time.sleep(0.01)

        note("correctness")
        note("performance", 0.05)  # the fixture's baseline takes 0.1 ms
        recorded(2)
        report_agent_usage(usage={"input_tokens": 900, "output_tokens": 120}, usage_scope="invocation",
                           usage_convention="cache_included", session_id="s")
        (workspace / "kernel.py").write_text("def compute(): return 1 + 2\n")
        note("performance", 0.025)
        recorded(3)
        journal.write_text("")  # the workspace file is the agent's; the worker's copy is not

    complete, workspace = run_task_v2(
        agent_launcher=launcher, eval_config={"agent": {"template": "codex", "budget_mode": "limits"}},
        agent=SimpleNamespace(value="codex"), task_name="suite/protocol_fixture",
        task_config_dir=str(package(tmp_path)), run_directory=tmp_path / "run", timestamp="fixture", logger=LOGGER)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"]
    assert seen["inside"] and "every run is recorded with the time and tokens used so far" in seen["text"]
    first, second, third = [json.loads(line) for line in seen["kept"].read_text().splitlines()]
    assert [row["action"] for row in (first, second, third)] == ["correctness", "performance", "performance"]
    assert (second["output_tokens"], third["output_tokens"]) == (0, 120)
    assert 0 <= second["agent_seconds"] <= third["agent_seconds"]
    # Against the baseline time the framework measured at task validation; the fixture has no roofline.
    assert (second["speedup"], third["speedup"]) == (2.0, 4.0) and "score" not in third
    assert second["candidate_sources"] != third["candidate_sources"]  # the agent edited its kernel in between
    summary = report["agent_execution"]["budget"]["evaluations"]
    assert summary["actions"] == 3 and summary["performance_passes"] == 2
    assert summary["by_action"] == {"compile": 0, "correctness": 1, "performance": 2}
    assert summary["best_speedup"] == summary["last_speedup"] == 4.0
    assert summary["best_speedup_at"]["n"] == 3 and summary["best_speedup_at"]["output_tokens"] == 120
    assert summary["record"] == agent_eval_journal.RECORD_NAME and "ARENA_EVAL_JOURNAL" not in os.environ


def test_an_iterations_task_is_metered_without_limits_or_a_gateway(tmp_path, monkeypatch):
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
        seen.update(gateway=model_gateway.endpoint("http://127.0.0.1:9"),
                    timeout=kwargs["eval_config"]["agent"].get("timeout_seconds"))
        report_agent_usage(usage={"input_tokens": 900, "output_tokens": 120}, usage_scope="invocation",
                           usage_convention="cache_included", session_id="s")
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")

    complete, workspace = run_task_v2(
        agent_launcher=launcher, eval_config={"agent": {"template": "codex"}}, agent=SimpleNamespace(value="codex"),
        task_name="suite/protocol_fixture", task_config_dir=str(package(tmp_path)), run_directory=tmp_path / "run",
        timestamp="fixture", logger=LOGGER)
    record = read_report(workspace)["agent_execution"]["budget"]
    assert complete and seen == {"gateway": None, "timeout": None}
    assert record["mode"] == "iterations" and record["stop_reason"] == "agent_stopped" and record["gateway"] is None
    assert record["tokens"]["limits"] == {} and record["tokens"]["used"]["output_tokens"] == 120
    assert record["stop_report"] is None


def _limits_task(tmp_path, monkeypatch, **config):
    """Arguments of the CPU fixture task of test_task_run_v2 as a limits run."""
    from types import SimpleNamespace

    from tests.test_task_run_v2 import package

    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)
    return dict(eval_config={"agent": {"template": "codex", "budget_mode": "limits"}, **config},
                agent=SimpleNamespace(value="codex"), task_name="suite/protocol_fixture",
                task_config_dir=str(package(tmp_path)), run_directory=tmp_path / "run", timestamp="fixture",
                logger=LOGGER)


def _stops_with_a_report(**kwargs):
    import os
    from pathlib import Path

    report_agent_usage(usage={"input_tokens": 900, "output_tokens": 120}, usage_scope="invocation",
                       usage_convention="cache_included", session_id="s")
    (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")
    Path(os.environ["ARENA_STOP_REPORT"]).write_text("no_more_ideas\nNothing left that I expect to help.\n")


def test_a_resumed_task_whose_agent_had_stopped_starts_no_agent_and_keeps_the_record(tmp_path, monkeypatch):
    import src.task_run as task_run
    from tests.test_task_run_v2 import read_report

    arguments = _limits_task(tmp_path, monkeypatch)
    real = task_run.evaluate_task_session

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt  # the run is stopped during the final evaluation

    monkeypatch.setattr(task_run, "evaluate_task_session", stopped)
    with pytest.raises(KeyboardInterrupt):
        task_run.run_task_v2(agent_launcher=_stops_with_a_report, **arguments)
    monkeypatch.setattr(task_run, "evaluate_task_session", real)
    complete, workspace = task_run.run_task_v2(
        agent_launcher=lambda **_: pytest.fail("the agent had stopped: it gets no second search"), **arguments)
    report = read_report(workspace)
    execution = report["agent_execution"]
    assert complete and report["candidate_accepted"]
    assert execution["status"] == "COMPLETED" and execution["search_ended_earlier"] is True
    assert execution["sandbox"]["status"] == "not_launched"
    # The record of the search is the one the first invocation wrote.
    record = execution["budget"]
    assert record["stop_reason"] == "agent_stopped" and record["recorded_by"].startswith("agent-")
    assert record["stop_report"] == {"category": "no_more_ideas", "text": "Nothing left that I expect to help."}
    assert record["tokens"]["used"]["output_tokens"] == 120 and record["tokens"]["feed"] == "report"
    assert record["tokens"]["sessions_without_usage"] == 0
    # Resumed with another time limit, the task is refused before anything is launched: an error of
    # the run's configuration. The task keeps its report and its completion, and a later resumption
    # with the limits it started with finds it complete.
    before = (workspace / "task_result.yaml").read_bytes()
    changed = {**arguments, "eval_config": {"agent": {**arguments["eval_config"]["agent"], "timeout_seconds": 60}}}
    with pytest.raises(tokens.BudgetChanged, match="time limit on resume"):
        task_run.run_task_v2(
            agent_launcher=lambda **_: pytest.fail("a changed limit launches nothing"), **changed)
    assert (workspace / "task_result.yaml").read_bytes() == before
    assert task_run.task_run_is_complete(workspace, arguments["task_name"], "codex")


@pytest.mark.parametrize("wall, expected", [(3600, None), (50000, budget.STANDARD_TIMEOUT_SECONDS)])
def test_a_wall_time_budget_bounds_a_limits_task_beside_its_agent_time(tmp_path, monkeypatch, wall, expected):
    from src.task_run import run_task_v2
    from tests.test_task_run_v2 import read_report

    seen = {}

    def launcher(**kwargs):
        seen.update(timeout=kwargs["eval_config"]["agent"]["timeout_seconds"], wall=budget.wall_seconds_left())
        _stops_with_a_report(**kwargs)

    arguments = _limits_task(tmp_path, monkeypatch,
                             budget={"task_wall_time_s": wall, "final_evaluation_reserve_s": 300})
    complete, workspace = run_task_v2(agent_launcher=launcher, **arguments)
    assert complete and wall - 400 < seen["wall"] <= wall - 300
    if expected is None:
        # Less wall time than agent time: the agent is told what it can use, and no session passes it.
        assert wall - 400 < seen["timeout"] <= wall - 300
    else:
        # More wall time than agent time: the standard agent-time limit is still the one in force.
        assert seen["timeout"] == expected
    record = read_report(workspace)["agent_execution"]["budget"]
    # The record states the run's limit, the same for every task, and beside it what this task got.
    assert record["time"]["limit_s"] == budget.STANDARD_TIMEOUT_SECONDS
    assert record["time"]["effective_limit_s"] == seen["timeout"]
    assert record["time"]["earlier_invocations_s"] == 0.0
    assert budget.wall_seconds_left() is None  # the deadline ended with the launch


def test_the_status_file_is_published_as_a_new_file_never_through_what_the_agent_left(tmp_path):
    """A link at the status path is replaced, and a pipe at a guessable temporary name holds nobody."""
    import os
    import threading

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    status, elsewhere = workspace / "status.json", tmp_path / "elsewhere.json"
    elsewhere.write_text("untouched\n")
    status.symlink_to(elsewhere)
    # The name the writer used to take: its process and thread ids, both known to the agent.
    os.mkfifo(f"{status}.{os.getpid()}.{threading.get_ident()}.tmp")
    counted = meter(status_path=status)
    done = threading.Event()

    def observe():
        counted.observe({"input_tokens": 1, "output_tokens": 2}, convention="cache_included", source="stream")
        done.set()

    threading.Thread(target=observe, daemon=True).start()
    assert done.wait(10), "publishing the status file was held"
    assert elsewhere.read_text() == "untouched\n"
    assert not status.is_symlink() and json.loads(status.read_text())["output_tokens"]["used"] == 2
    assert [path.name for path in workspace.iterdir() if path.name.endswith(".tmp") and not path.is_fifo()] == []


def test_a_state_file_that_cannot_be_written_is_said_once_and_never_fails_the_count(tmp_path, caplog):
    state = tmp_path / "gone" / "state.json"  # its directory does not exist
    counted = tokens.TokenMeter(state_path=state)
    with caplog.at_level("WARNING"):
        counted.observe({"input_tokens": 1, "output_tokens": 2}, convention="cache_included", source="stream")
        counted.observe({"input_tokens": 1, "output_tokens": 2}, convention="cache_included", source="stream")
    assert counted.used()["output_tokens"] == 4
    assert len([record for record in caplog.records if "cannot be written" in record.getMessage()]) == 1


def test_a_search_that_had_ended_keeps_its_record_when_the_wall_time_is_over_too(tmp_path, monkeypatch):
    """The earlier search is recovered before the run's wall-time budget is looked at."""
    import src.task_run as task_run
    from tests.test_task_run_v2 import read_report

    arguments = _limits_task(tmp_path, monkeypatch,
                             budget={"task_wall_time_s": 3600, "final_evaluation_reserve_s": 300})
    real = task_run.evaluate_task_session

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt  # the run is stopped during the final evaluation

    monkeypatch.setattr(task_run, "evaluate_task_session", stopped)
    with pytest.raises(KeyboardInterrupt):
        task_run.run_task_v2(agent_launcher=_stops_with_a_report, **arguments)
    monkeypatch.setattr(task_run, "evaluate_task_session", real)
    # The task is resumed after its wall time has passed.
    record_path = task_run._budget_path(arguments["run_directory"], arguments["task_name"])
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps({**record, "deadline_epoch": record["deadline_epoch"] - 7200}))
    complete, workspace = task_run.run_task_v2(
        agent_launcher=lambda **_: pytest.fail("the agent had stopped: it gets no second search"), **arguments)
    execution = read_report(workspace)["agent_execution"]
    assert complete and execution["status"] == "COMPLETED" and execution["search_ended_earlier"] is True
    assert execution["budget"]["stop_reason"] == "agent_stopped"
    assert execution["budget"]["recorded_by"].startswith("agent-")
    assert execution["budget"]["stop_report"]["category"] == "no_more_ideas"


def test_a_changed_budget_mode_is_refused_before_the_wall_time_can_end_the_launch(tmp_path, monkeypatch):
    """The limits a task started with are checked first, whatever is left of the run's wall time."""
    import src.task_run as task_run

    arguments = _limits_task(tmp_path, monkeypatch,
                             budget={"task_wall_time_s": 3600, "final_evaluation_reserve_s": 300})
    complete, workspace = task_run.run_task_v2(agent_launcher=_stops_with_a_report, **arguments)
    assert complete and task_run.task_run_is_complete(workspace, arguments["task_name"], "codex")
    before = (workspace / "task_result.yaml").read_bytes()
    # The run goes on as an iterations run, and only the time reserved for the final evaluation is
    # left of the task's wall time: an iterations launch has no time to search in.
    record_path = task_run._budget_path(arguments["run_directory"], arguments["task_name"])
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps({**record, "deadline_epoch": record["deadline_epoch"] - 3500}))
    changed = {**arguments, "eval_config": {**arguments["eval_config"], "agent": {"template": "codex"}}}
    with pytest.raises(tokens.BudgetChanged, match="budget mode or token budget"):
        task_run.run_task_v2(
            agent_launcher=lambda **_: pytest.fail("a changed budget mode launches nothing"), **changed)
    # Nothing was evaluated under the other mode: the report and its completion record stand.
    assert (workspace / "task_result.yaml").read_bytes() == before
    assert task_run.task_run_is_complete(workspace, arguments["task_name"], "codex")


def test_an_evaluation_that_is_cut_off_leaves_no_completion_record_of_an_earlier_one(tmp_path, monkeypatch):
    """A task that is evaluated again is not complete until that evaluation has finished."""
    import src.task_run as task_run

    arguments = _limits_task(tmp_path, monkeypatch)
    complete, workspace = task_run.run_task_v2(agent_launcher=_stops_with_a_report, **arguments)
    state = task_run._state_directory(workspace)
    assert complete and (state / "completion.json").is_file()
    # The report is lost, so the run evaluates the task again; the search had ended and is not repeated.
    report = (workspace / "task_result.yaml").read_bytes()
    (workspace / "task_result.yaml").unlink()
    assert not task_run.task_run_is_complete(workspace, arguments["task_name"], "codex")

    def cut_off(*args, **kwargs):
        # The evaluation leaves a report and the run is stopped before the task is finalized.
        (workspace / "task_result.yaml").write_bytes(report)
        raise KeyboardInterrupt

    monkeypatch.setattr(task_run, "evaluate_task_session", cut_off)
    with pytest.raises(KeyboardInterrupt):
        task_run.run_task_v2(
            agent_launcher=lambda **_: pytest.fail("the agent had stopped: it gets no second search"), **arguments)
    # The earlier completion record does not vouch for what the cut-off evaluation left.
    assert not (state / "completion.json").exists()
    assert not task_run.task_run_is_complete(workspace, arguments["task_name"], "codex")
