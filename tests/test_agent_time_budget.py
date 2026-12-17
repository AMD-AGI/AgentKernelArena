"""Session loop, stop reasons and budget-mode validation, with a fake clock."""

import logging

import pytest

from src.prompts.agent_budget import (
    STOP_CATEGORIES, interrupted_session_continuation, iteration_budget_guidance, limits_guidance,
    unreported_stop_continuation,
)
from src.tools import agent_time_budget as budget
from src.tools import agent_token_budget as token_budget
from src.tools.agent_time_budget import (
    SessionOutcome, raise_for_sessions, resolve_budget_mode, run_sessions, validate_run_budget_mode,
)

LOGGER = logging.getLogger(__name__)


class FakeAgent:
    """Each call advances the clock by the scripted session length."""

    def __init__(self, durations, *, outcomes=None, session_id="session-1"):
        self.now = 1000.0
        self.durations = list(durations)
        self.outcomes = outcomes or {}
        self.session_id = session_id
        self.calls = []
        self.pauses = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds

    def __call__(self, prompt, resume_id, timeout):
        index = len(self.calls)
        self.calls.append((prompt, resume_id, timeout))
        duration = self.durations[index]
        timed_out = duration >= timeout
        self.now += min(duration, timeout)
        outcome = dict(timed_out=timed_out, returncode=-15 if timed_out else 0,
                       session_id=self.session_id, seconds=min(duration, timeout))
        outcome.update(self.outcomes.get(index, {}))
        return SessionOutcome(**outcome)


def limits_run(agent, *, timeout=3600, policy=None, floor=600, meter=None, invoke=None):
    """Run the loop in limits mode under a meter; returns (runs, record, meter)."""
    meter = meter or token_budget.TokenMeter(policy)
    with token_budget.metering(meter), budget.recording() as record:
        runs = run_sessions(invoke or agent, mode="limits", prompt="P", timeout_seconds=timeout, logger=LOGGER,
                            clock=agent.clock, sleep=agent.sleep, min_resume_seconds=floor)
        raise_for_sessions(runs, mode="limits", agent_label="Fake", timeout_seconds=timeout)
    return runs, record, meter


def test_iterations_mode_is_exactly_one_session_with_full_timeout():
    agent = FakeAgent([10])
    with budget.recording() as record:
        runs = run_sessions(agent, mode="iterations", prompt="P", timeout_seconds=3600,
                            logger=LOGGER, clock=agent.clock, min_resume_seconds=0)
    assert len(runs) == 1
    assert agent.calls == [("P", None, 3600)]
    assert record["stop_reason"] == "agent_stopped" and record["mode"] == "iterations"


def test_iterations_mode_does_not_continue_a_failed_session():
    agent = FakeAgent([10, 10], outcomes={0: {"returncode": 3}})
    with budget.recording() as record:
        runs = run_sessions(agent, mode="iterations", prompt="P", timeout_seconds=3600,
                            logger=LOGGER, clock=agent.clock, sleep=agent.sleep)
    assert len(runs) == 1 and record["stop_reason"] == "agent_error"


def test_limits_mode_ends_when_the_agent_ends_its_session():
    agent = FakeAgent([1000, 1000])
    runs, record, meter = limits_run(agent)
    assert agent.calls == [("P", None, 3600)]  # the agent stopped with time left: it is not resumed
    assert record["stop_reason"] == "agent_stopped"
    assert record["sessions"] == [{"timed_out": False, "returncode": 0, "failed": False,
                                   "session_id": "session-1", "seconds": 1000.0}]
    assert meter.finish_reason == "agent_stopped" and meter.agent_seconds() == 1000.0


def test_limits_mode_time_limit_is_a_normal_end():
    agent = FakeAgent([5000])
    runs, record, meter = limits_run(agent)
    assert runs[-1].timed_out and agent.now == 1000.0 + 3600
    assert record["stop_reason"] == "time_limit" and meter.agent_seconds() == 3600.0


def test_limits_mode_continues_a_failed_session_and_does_not_count_the_pause():
    agent = FakeAgent([1000, 500], outcomes={0: {"returncode": 1}})
    runs, record, meter = limits_run(agent)
    assert [call[1] for call in agent.calls] == [None, "session-1"]
    assert [call[2] for call in agent.calls] == [3600, 2600]
    assert agent.pauses == [30]
    assert agent.calls[1][0] == interrupted_session_continuation(2600, {})
    assert "43 min" in agent.calls[1][0] and "not because you finished" in agent.calls[1][0]
    assert record["stop_reason"] == "agent_stopped" and record["paused_seconds"] == 30.0
    assert meter.agent_seconds() == 1500.0


def test_a_pause_that_is_credited_already_is_not_credited_twice():
    agent = FakeAgent([1000, 500], outcomes={0: {"returncode": 1}})

    def model_retries():
        # A source of credited time that goes on during the pause before the session is continued
        # (from 2000 on this clock): the pause is not credited a second time.
        return 0.0 if agent.now < 2000.0 else 100.0 + min(agent.now, 2030.0) - 2000.0

    with budget.crediting(model_retries):
        runs, record, meter = limits_run(agent)
    assert agent.pauses == [30] and [call[2] for call in agent.calls] == [3600, 2700]
    assert record["paused_seconds"] == 0.0
    assert meter.agent_seconds() == 1400.0  # 900 s of the first session and the second one


def test_limits_mode_gives_up_after_failures_in_a_row():
    agent = FakeAgent([10] * 8, outcomes={index: {"failed": True} for index in range(8)})
    with pytest.raises(RuntimeError, match="reported a failed result"):
        limits_run(agent)
    # Long enough to outlast a provider's rate-limit period: 12.5 minutes of pauses.
    assert len(agent.calls) == budget.MAX_FAILED_SESSIONS == 6 and agent.pauses == [30, 60, 120, 240, 300]


def test_a_session_that_ran_for_a_while_starts_the_failure_count_again():
    agent = FakeAgent([400, 400, 400, 10], outcomes={index: {"returncode": 1} for index in range(3)})
    runs, record, _ = limits_run(agent, timeout=36000)
    assert len(runs) == 4 and agent.pauses == [30, 30, 30]
    assert record["stop_reason"] == "agent_stopped"


@pytest.mark.parametrize("outcome, durations", [
    ({"returncode": 3, "session_id": None}, [10, 10]),   # nothing to continue
    ({"returncode": 3}, [3100, 10]),                     # too little time left for another session
])
def test_limits_mode_does_not_continue_what_it_cannot(outcome, durations):
    agent = FakeAgent(durations, outcomes={0: outcome})
    with budget.recording() as record, token_budget.metering(token_budget.TokenMeter()):
        runs = run_sessions(agent, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER,
                            clock=agent.clock, sleep=agent.sleep, min_resume_seconds=600)
    assert len(runs) == 1 and record["stop_reason"] == "agent_error"


def test_limits_mode_session_count_is_bounded(monkeypatch):
    monkeypatch.setattr(budget, "MAX_SESSIONS", 4)
    agent = FakeAgent([400] * 10, outcomes={index: {"returncode": 1} for index in range(10)})
    with budget.recording() as record, token_budget.metering(token_budget.TokenMeter()):
        runs = run_sessions(agent, mode="limits", prompt="P", timeout_seconds=360000, logger=LOGGER,
                            clock=agent.clock, sleep=agent.sleep, min_resume_seconds=0)
    assert len(runs) == 4 and record["stop_reason"] == "agent_error"


def writes_stop_report(agent, path, session):
    """The agent as an ``invoke`` whose session number ``session`` (from 0) writes its stop report."""
    def invoke(prompt, resume_id, timeout):
        if len(agent.calls) == session:
            path.write_text("no_more_ideas\nNothing left that is likely to help.\n", encoding="utf-8")
        return agent(prompt, resume_id, timeout)
    return invoke


@pytest.fixture
def stop_report(tmp_path, monkeypatch):
    """The stop report path as the task runner hands it to the launcher; nothing is written yet."""
    path = tmp_path / budget.STOP_REPORT_NAME
    monkeypatch.setenv(budget.STOP_REPORT_ENV, str(path))
    return path


def test_a_normal_end_without_the_stop_report_is_continued(stop_report):
    agent = FakeAgent([1000, 500])
    runs, record, meter = limits_run(agent, invoke=writes_stop_report(agent, stop_report, session=1))
    # The first turn ended and the agent gave no reason: the same session goes on, without a pause.
    assert [call[1] for call in agent.calls] == [None, "session-1"] and agent.pauses == []
    assert [call[2] for call in agent.calls] == [3600, 2600]
    assert agent.calls[1][0] == unreported_stop_continuation(2600, {}, stop_report_variable="ARENA_STOP_REPORT")
    assert "`$ARENA_STOP_REPORT`" in agent.calls[1][0] and "43 min" in agent.calls[1][0]
    assert "continue from where you were" in agent.calls[1][0] and "`no_more_ideas`" in agent.calls[1][0]
    assert record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 1
    assert record["paused_seconds"] == 0.0 and meter.agent_seconds() == 1500.0


def test_a_normal_end_with_the_stop_report_is_final(stop_report):
    agent = FakeAgent([1000, 500])
    runs, record, _ = limits_run(agent, invoke=writes_stop_report(agent, stop_report, session=0))
    assert len(agent.calls) == 1
    assert record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 0


def test_an_agent_that_keeps_ending_without_a_stop_report_is_taken_at_its_word(stop_report):
    agent = FakeAgent([1000, 10, 10, 10])
    runs, record, _ = limits_run(agent)
    # Asked twice to go on or to give its reason, it ended its turn both times.
    assert len(agent.calls) == budget.MAX_UNREPORTED_STOPS == 3 and agent.pauses == []
    assert record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 3
    assert not stop_report.exists()


def test_unreported_ends_are_counted_over_the_whole_run(stop_report):
    # However long the continued sessions worked: the run is asked twice, not once per stretch of work,
    # so an agent that has decided to stop is not pushed on again and again.
    agent = FakeAgent([1000, 400, 400, 400, 400, 10])
    runs, record, _ = limits_run(agent, timeout=36000, invoke=writes_stop_report(agent, stop_report, session=5))
    assert len(agent.calls) == budget.MAX_UNREPORTED_STOPS == 3 and record["unreported_stops"] == 3
    assert record["stop_reason"] == "agent_stopped" and not stop_report.exists()


def test_an_unreported_end_does_not_count_as_a_failure_and_ends_a_row_of_them(stop_report):
    failed = {index: {"returncode": 1} for index in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)}
    agent = FakeAgent([10] * 12, outcomes=failed)
    runs, record, _ = limits_run(agent, timeout=36000, invoke=writes_stop_report(agent, stop_report, session=11))
    # Five failures, a normal end without a report, five more failures: never six failures in a row.
    assert len(agent.calls) == 12 and agent.pauses == [30, 60, 120, 240, 300] * 2
    assert record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 1


@pytest.mark.parametrize("outcome, durations", [
    ({"session_id": None}, [10, 10]),   # nothing to continue
    ({}, [3100, 10]),                   # too little time left for another session
])
def test_an_unreported_end_that_cannot_be_continued_is_the_agents(stop_report, outcome, durations):
    agent = FakeAgent(durations, outcomes={0: outcome})
    runs, record, _ = limits_run(agent)
    assert len(agent.calls) == 1
    assert record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 1


def test_unreported_ends_stay_within_the_session_bound(stop_report, monkeypatch):
    monkeypatch.setattr(budget, "MAX_SESSIONS", 2)
    agent = FakeAgent([400] * 6)
    runs, record, _ = limits_run(agent, timeout=36000)
    assert len(agent.calls) == 2 and record["stop_reason"] == "agent_stopped"


def test_iterations_mode_does_not_look_for_a_stop_report(stop_report):
    agent = FakeAgent([10, 10])
    with budget.recording() as record:
        runs = run_sessions(agent, mode="iterations", prompt="P", timeout_seconds=3600,
                            logger=LOGGER, clock=agent.clock, min_resume_seconds=0)
    assert len(runs) == 1 and record["stop_reason"] == "agent_stopped" and record["unreported_stops"] == 0


def test_a_token_limit_ends_the_run_whatever_the_session_says():
    meter = token_budget.TokenMeter({"output_tokens": 100})
    agent = FakeAgent([10, 10])

    def session(prompt, resume_id, timeout):
        outcome = agent(prompt, resume_id, timeout)
        meter.observe({"input_tokens": 5, "output_tokens": 150}, convention="cache_included", source="stream")
        return SessionOutcome(returncode=1, session_id="session-1", seconds=10)  # the CLI was refused a request

    with token_budget.metering(meter), budget.recording() as record:
        runs = run_sessions(session, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER,
                            clock=agent.clock, sleep=agent.sleep)
        raise_for_sessions(runs, mode="limits", agent_label="Fake", timeout_seconds=3600)  # not an error
    assert len(runs) == 1 and record["stop_reason"] == "output_token_limit"
    assert meter.finish_reason == "output_token_limit"


def interrupted(agent):
    """The agent as an ``invoke`` whose invocation is stopped (the run is killed) while a session runs."""
    def invoke(prompt, resume_id, timeout):
        agent(prompt, resume_id, timeout)
        raise KeyboardInterrupt  # the loop keeps the agent time with the task on its way out
    return invoke


def test_a_resumed_task_goes_on_from_the_agent_time_it_used(tmp_path):
    state = tmp_path / "state.json"
    agent = FakeAgent([1000])
    with pytest.raises(KeyboardInterrupt):
        limits_run(agent, meter=token_budget.TokenMeter(state_path=state), invoke=interrupted(agent))
    again = FakeAgent([5000])
    runs, record, meter = limits_run(again, meter=token_budget.TokenMeter(state_path=state))
    assert again.calls == [("P", None, 2600)] and record["stop_reason"] == "time_limit"
    assert meter.agent_seconds() == 3600.0
    spent = FakeAgent([10])
    with pytest.raises(budget.SearchEnded, match="earlier invocation") as ended:
        limits_run(spent, meter=token_budget.TokenMeter(state_path=state))
    assert spent.calls == [] and ended.value.reason == "time_limit"
    assert isinstance(ended.value, TimeoutError)  # launchers and the task runner treat it as a spent budget


@pytest.mark.parametrize("durations, reason", [([1000], "agent_stopped"), ([5000], "time_limit")])
def test_a_search_that_ended_is_not_started_again_when_its_task_is_resumed(tmp_path, durations, reason):
    # The invocation is stopped after its agent's search ended (during the final evaluation, say).
    state = tmp_path / "state.json"
    _, record, meter = limits_run(FakeAgent(durations), meter=token_budget.TokenMeter(state_path=state))
    assert record["stop_reason"] == reason
    resumed, again = token_budget.TokenMeter(state_path=state), FakeAgent([10])
    assert budget.ended_search(resumed, 3600) == reason
    with pytest.raises(budget.SearchEnded) as ended, budget.recording() as record:
        limits_run(again, meter=resumed)
    # The agent had 2600 s left when it stopped: a second search would be one no other run gets.
    assert again.calls == [] and ended.value.reason == reason
    assert resumed.finish_reason == reason and resumed.agent_seconds() == meter.agent_seconds()
    # Resumed once more, it is still over.
    assert budget.ended_search(token_budget.TokenMeter(state_path=state), 3600) == reason


def test_a_search_that_ended_in_an_error_is_continued_when_its_task_is_resumed(tmp_path):
    state = tmp_path / "state.json"
    failing = FakeAgent([100], outcomes={0: {"returncode": 1, "session_id": None}})
    with pytest.raises(RuntimeError):
        limits_run(failing, meter=token_budget.TokenMeter(state_path=state))
    resumed = token_budget.TokenMeter(state_path=state)
    assert resumed.prior_finish_reason == "agent_error" and budget.ended_search(resumed, 3600) is None
    again = FakeAgent([200])
    runs, record, _ = limits_run(again, meter=resumed)
    assert again.calls == [("P", None, 3500)] and record["stop_reason"] == "agent_stopped"
    # The new search's end replaces the earlier one's, while it runs and after.
    assert token_budget.TokenMeter(state_path=state).prior_finish_reason == "agent_stopped"


def test_a_resumed_task_goes_on_from_its_count_of_sessions(tmp_path, stop_report, monkeypatch):
    state = tmp_path / "state.json"
    agent = FakeAgent([100, 100, 100])
    counted = {"calls": 0}

    def stopped_in_the_third_session(prompt, resume_id, timeout):
        counted["calls"] += 1
        if counted["calls"] == 3:
            return interrupted(agent)(prompt, resume_id, timeout)
        return agent(prompt, resume_id, timeout)

    with pytest.raises(KeyboardInterrupt):
        limits_run(agent, meter=token_budget.TokenMeter(state_path=state), invoke=stopped_in_the_third_session)
    resumed = token_budget.TokenMeter(state_path=state)
    # Two sessions ended without a stop report, and a third was running.
    assert (resumed.prior_sessions, resumed.prior_unreported_stops) == (3, 2)
    again = FakeAgent([100, 100])
    runs, record, _ = limits_run(again, meter=resumed)
    # The task was asked twice already: the third end without a report is taken as the agent's.
    assert len(again.calls) == 1 and record["unreported_stops"] == budget.MAX_UNREPORTED_STOPS
    assert token_budget.TokenMeter(state_path=state).prior_sessions == 4
    monkeypatch.setattr(budget, "MAX_SESSIONS", 4)
    bounded = token_budget.TokenMeter(state_path=tmp_path / "other.json")
    bounded.prior_sessions = 3
    failing = FakeAgent([400, 400], outcomes={0: {"returncode": 1}})
    with budget.recording() as record, token_budget.metering(bounded):
        runs = run_sessions(failing, mode="limits", prompt="P", timeout_seconds=36000, logger=LOGGER,
                            clock=failing.clock, sleep=failing.sleep, min_resume_seconds=0)
    assert len(runs) == 1 and record["stop_reason"] == "agent_error"  # the bound is the task's, not the invocation's
    # A task that has started them all gets no further session by being resumed.
    at_the_bound = token_budget.TokenMeter(state_path=tmp_path / "third.json")
    at_the_bound.prior_sessions = 4
    never = FakeAgent([400])
    with budget.recording() as record, token_budget.metering(at_the_bound), pytest.raises(budget.SearchEnded) as ended:
        run_sessions(never, mode="limits", prompt="P", timeout_seconds=36000, logger=LOGGER,
                     clock=never.clock, sleep=never.sleep, min_resume_seconds=0)
    assert never.calls == [] and ended.value.reason == "agent_error" and record["stop_reason"] == "agent_error"


def test_a_token_limit_used_up_earlier_starts_no_session(tmp_path):
    state = tmp_path / "state.json"
    first = token_budget.TokenMeter({"output_tokens": 100}, state_path=state)
    first.observe({"output_tokens": 150}, convention="cache_included", source="stream")
    agent = FakeAgent([10])
    with pytest.raises(budget.SearchEnded) as ended:
        limits_run(agent, meter=token_budget.TokenMeter({"output_tokens": 100}, state_path=state))
    assert agent.calls == [] and ended.value.reason == "output_token_limit"


def test_the_agents_clock_stands_still_during_a_pause_for_every_reader():
    agent = FakeAgent([1000, 500], outcomes={0: {"returncode": 1}})
    meter, seen = token_budget.TokenMeter(), []

    def sleep(seconds):
        # Another thread reads the clock in the middle of the pause and at its end.
        agent.now += seconds / 2
        seen.append(meter.agent_seconds())
        agent.now += seconds / 2
        seen.append(meter.agent_seconds())

    agent.sleep = sleep
    runs, record, _ = limits_run(agent, meter=meter)
    assert seen == [1000.0, 1000.0] and record["paused_seconds"] == 30.0
    assert [call[2] for call in agent.calls] == [3600, 2600] and meter.agent_seconds() == 1500.0


def test_the_model_gateway_is_told_when_each_session_has_ended(monkeypatch):
    # A wait that a failed model request left open ends with the CLI process, before the framework's pause.
    agent, told = FakeAgent([1000, 500], outcomes={0: {"returncode": 1}}), []
    monkeypatch.setattr(budget.model_gateway, "session_ended", lambda: told.append((len(agent.calls), agent.pauses[:])))
    limits_run(agent)
    assert told == [(1, []), (2, [30])]

    def broken(prompt, resume_id, timeout):
        raise RuntimeError("the launcher failed")

    with pytest.raises(RuntimeError), token_budget.metering(token_budget.TokenMeter()):
        run_sessions(broken, mode="limits", prompt="P", timeout_seconds=60, logger=LOGGER)
    assert len(told) == 3


def test_a_stop_report_of_a_session_that_failed_does_not_end_the_continued_one(stop_report):
    # Session 0 writes its report and then fails; the continued session ends its turn without one.
    failed = {0: {"returncode": 1}}
    agent = FakeAgent([1000, 100, 100], outcomes=failed)

    def invoke(prompt, resume_id, timeout):
        if len(agent.calls) in (0, 2):
            stop_report.write_text("no_more_ideas\nDone.\n", encoding="utf-8")
        return agent(prompt, resume_id, timeout)

    runs, record, _ = limits_run(agent, invoke=invoke)
    assert len(agent.calls) == 3 and record["unreported_stops"] == 1
    assert "write it again when you stop" in agent.calls[1][0]
    assert agent.calls[1][0] == interrupted_session_continuation(2600, {}, stop_report_removed=True)
    assert "write it again" not in interrupted_session_continuation(2600, {})
    assert record["stop_reason"] == "agent_stopped" and stop_report.exists()


def test_a_stop_report_that_could_not_be_removed_is_not_the_next_sessions(stop_report, monkeypatch):
    # Session 0 writes its report and fails. The report cannot be removed (the agent's directory
    # refuses it), and the continued session ends its turn without writing one: not a decision to stop.
    monkeypatch.setattr(budget, "clear_stop_report", lambda path: False)
    agent = FakeAgent([1000, 100, 100], outcomes={0: {"returncode": 1}})

    def invoke(prompt, resume_id, timeout):
        if len(agent.calls) == 0:
            stop_report.write_text("no_more_ideas\nDone.\n", encoding="utf-8")
        elif len(agent.calls) == 2:
            stop_report.write_text("budget_not_worth_it\nNow I am done.\n", encoding="utf-8")
        return agent(prompt, resume_id, timeout)

    runs, record, _ = limits_run(agent, invoke=invoke)
    assert len(agent.calls) == 3 and record["unreported_stops"] == 1
    assert "write it again" not in agent.calls[1][0]  # nothing was removed, so nothing is said to be
    assert record["stop_reason"] == "agent_stopped"   # the report the third session wrote counts
    assert record["stop_report_stale"] is False


def test_a_stop_report_that_stays_from_a_failed_session_is_not_the_last_sessions_reason(stop_report, monkeypatch):
    # Session 0 writes its report and fails; the report cannot be removed. The continued sessions
    # end without writing one until their end is taken as the agent's: what is at the report's
    # path still says nothing about why the last session ended.
    monkeypatch.setattr(budget, "clear_stop_report", lambda path: False)
    agent = FakeAgent([1000, 100, 100, 100], outcomes={0: {"returncode": 1}})
    runs, record, _ = limits_run(agent, invoke=writes_stop_report(agent, stop_report, 0))
    assert len(agent.calls) == 4 and record["unreported_stops"] == budget.MAX_UNREPORTED_STOPS
    assert record["stop_reason"] == "agent_stopped" and record["stop_report_stale"] is True
    assert budget.read_stop_report(stop_report)["category"] == "no_more_ideas"  # it is still there


def test_a_stop_report_that_stays_is_not_taken_for_a_session_that_raised(stop_report, monkeypatch):
    monkeypatch.setattr(budget, "clear_stop_report", lambda path: False)

    def run(raises_in):
        agent = FakeAgent([1000, 100], outcomes={0: {"returncode": 1}})

        def invoke(prompt, resume_id, timeout):
            if len(agent.calls) == 0:
                stop_report.write_text("no_more_ideas\nDone.\n", encoding="utf-8")
            if len(agent.calls) == raises_in:
                raise RuntimeError("the launcher could not start the CLI")
            return agent(prompt, resume_id, timeout)

        with token_budget.metering(token_budget.TokenMeter()), budget.recording() as record:
            with pytest.raises(RuntimeError):
                run_sessions(invoke, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER,
                             clock=agent.clock, sleep=agent.sleep, min_resume_seconds=600)
        return record

    # The failed first session's report could not be removed, and the continued session never
    # came back: the loop does not reach its end, and the report is still not the last session's.
    assert run(raises_in=1)["stop_report_stale"] is True
    stop_report.unlink()
    # A session that wrote its own report before it raised: that report is its own.
    assert run(raises_in=0)["stop_report_stale"] is False


def test_a_token_limit_reached_during_the_pause_starts_no_session():
    meter = token_budget.TokenMeter({"output_tokens": 100})
    agent = FakeAgent([10, 10], outcomes={0: {"returncode": 1}})

    def sleep(seconds):
        # A response of the failed session is counted while the framework waits to continue it.
        meter.observe({"input_tokens": 5, "output_tokens": 150}, convention="cache_included", source="gateway")
        agent.sleep(seconds)

    with token_budget.metering(meter), budget.recording() as record:
        runs = run_sessions(agent, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER,
                            clock=agent.clock, sleep=sleep)
        raise_for_sessions(runs, mode="limits", agent_label="Fake", timeout_seconds=3600)  # not an error
    assert len(runs) == 1 and len(agent.calls) == 1 and len(agent.pauses) == 1
    assert record["stop_reason"] == "output_token_limit" and meter.finish_reason == "output_token_limit"


def test_only_the_agents_own_regular_file_is_read_as_a_stop_report(tmp_path, monkeypatch):
    import os

    secret = tmp_path / "secret.txt"
    secret.write_text("no_more_ideas\nnot the agent's to show\n")
    path = tmp_path / budget.STOP_REPORT_NAME
    path.symlink_to(secret)
    assert budget.read_stop_report(path) is None  # a link to another file
    path.unlink()
    os.link(secret, path)
    assert budget.read_stop_report(path) is None  # another name of another file
    path.unlink()
    os.mkfifo(path)
    assert budget.read_stop_report(path) is None  # a pipe: reading it would wait for a writer
    path.unlink()
    path.mkdir()
    assert budget.read_stop_report(path) is None and budget.clear_stop_report(path) and not path.exists()
    path.write_text("other\n" + "x" * 10_000_000)
    asked, read = [], os.read
    monkeypatch.setattr(budget.os, "read", lambda descriptor, size: asked.append(size) or read(descriptor, size))
    report = budget.read_stop_report(path)
    monkeypatch.setattr(budget.os, "read", read)
    assert report["category"] == "other" and len(report["text"]) == 1000
    assert asked == [budget.STOP_REPORT_BYTES]  # only its beginning is read, whatever its size
    path.unlink()
    path.symlink_to(secret)
    # Clearing removes the link, not the file it names.
    assert budget.clear_stop_report(path) and not os.path.lexists(path) and secret.exists()
    assert budget.clear_stop_report(path) is False and budget.clear_stop_report(None) is False


# -- a run with a wall-time budget -------------------------------------------------------------------

def test_no_session_runs_past_the_wall_time_left_for_the_search():
    agent = FakeAgent([5000])
    with budget.wall_time_limit(900, clock=agent.clock):
        assert budget.wall_seconds_left() == 900
        runs, record, meter = limits_run(agent)
    assert agent.calls == [("P", None, 900)] and record["stop_reason"] == "time_limit"
    assert budget.wall_seconds_left() is None  # gone with the block


def test_credited_time_does_not_move_the_wall_time_deadline():
    # 600 s of the first session were GPU-queue time: agent time has 3200 s left, wall time 2200 s.
    agent = FakeAgent([1000, 5000], outcomes={0: {"returncode": 1}})
    queued = lambda: 600.0 if agent.now >= 2000.0 else 0.0
    with budget.wall_time_limit(3230, clock=agent.clock), budget.crediting(queued):
        runs, record, meter = limits_run(agent)
    assert [call[2] for call in agent.calls] == [3230, 2200] and agent.pauses == [30]
    assert record["stop_reason"] == "time_limit" and agent.now == 1000.0 + 3230


def test_a_pause_does_not_pass_the_wall_time_deadline():
    agent = FakeAgent([1000, 500], outcomes={0: {"returncode": 1}})
    with budget.wall_time_limit(1620, clock=agent.clock):  # 620 s left after the failed session, 590 after a pause
        with pytest.raises(RuntimeError):
            limits_run(agent)
    assert len(agent.calls) == 1 and agent.pauses == []


def test_a_waiting_launcher_stops_at_the_wall_time_deadline_whatever_is_credited(monkeypatch):
    import subprocess
    import sys
    import time

    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    started = time.monotonic()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    with budget.crediting(lambda: time.monotonic() - started), budget.wall_time_limit(0.3):
        with pytest.raises(subprocess.TimeoutExpired):
            budget.wait_for_process(process, 0.2)  # queued for the whole time: only the wall deadline ends it
    assert 0.25 <= time.monotonic() - started < 3
    process.kill(), process.wait()


def test_limits_mode_needs_the_task_meter():
    with pytest.raises(ValueError, match="meter"):
        run_sessions(FakeAgent([1]), mode="limits", prompt="P", timeout_seconds=60, logger=LOGGER)
    with pytest.raises(ValueError, match="meter"):
        budget.open_ended_guidance("limits", 60)
    assert budget.open_ended_guidance("iterations", 60) is None


def test_failure_semantics_match_a_single_invocation():
    timed_out = SessionOutcome(timed_out=True, returncode=-15)
    with pytest.raises(TimeoutError, match="timed out after 60s"):
        raise_for_sessions([timed_out], mode="iterations", agent_label="Fake", timeout_seconds=60)
    raise_for_sessions([timed_out], mode="limits", agent_label="Fake", timeout_seconds=60)
    with pytest.raises(RuntimeError, match="exited with code 7"):
        raise_for_sessions([SessionOutcome(returncode=7)], mode="limits", agent_label="Fake", timeout_seconds=60)
    with pytest.raises(RuntimeError, match="reported a failed turn"):
        raise_for_sessions([SessionOutcome(returncode=0, failed=True)], mode="iterations",
                           agent_label="Fake", timeout_seconds=60, failed_event="turn")
    raise_for_sessions([SessionOutcome(returncode=0)], mode="iterations", agent_label="Fake", timeout_seconds=60)


@pytest.mark.parametrize("settings", [None, {}, {"budget_mode": None}])
def test_default_budget_mode_is_iterations(settings):
    assert resolve_budget_mode(settings) == "iterations"


@pytest.mark.parametrize("value", ["token", "", "LIMITS", False, 0, ["limits"]])
def test_invalid_budget_mode_rejected(value):
    with pytest.raises(ValueError, match="budget_mode"):
        resolve_budget_mode({"budget_mode": value})


@pytest.mark.parametrize("old", ["time", "tokens"])
def test_the_replaced_modes_point_at_limits(old):
    with pytest.raises(ValueError, match="replaced by 'limits'"):
        resolve_budget_mode({"budget_mode": old})


@pytest.mark.parametrize("agent", ["claude_code", "codex", "cursor", "deepseek_harness", "qwen_code"])
def test_run_validation_accepts_limits_for_resumable_cli_agents(agent):
    assert validate_run_budget_mode(agent, {"budget_mode": "limits"}) == "limits"
    assert validate_run_budget_mode(agent, {"budget_mode": "limits", "token_budget": {"output_tokens": 5}}) == "limits"


@pytest.mark.parametrize("agent", ["geak", "forge", "qa_auditor"])
def test_run_validation_rejects_limits_for_other_agents(agent):
    assert validate_run_budget_mode(agent, {"template": agent}) == "iterations"
    with pytest.raises(ValueError, match="not supported"):
        validate_run_budget_mode(agent, {"budget_mode": "limits"})


def test_a_token_budget_needs_limits_mode():
    with pytest.raises(ValueError, match="needs agent.budget_mode: limits"):
        validate_run_budget_mode("codex", {"token_budget": {"output_tokens": 5}})


def test_a_limits_run_without_a_time_limit_gets_the_standard_one():
    assert budget.STANDARD_TIMEOUT_SECONDS == 8 * 3600
    assert budget.with_standard_limits({"budget_mode": "limits"})["timeout_seconds"] == 8 * 3600
    assert budget.with_standard_limits({"budget_mode": "limits", "timeout_seconds": 60})["timeout_seconds"] == 60
    # A template's own timeout stays the hard cap of an iterations session.
    assert "timeout_seconds" not in budget.with_standard_limits({"model": "m"})
    assert budget.with_standard_limits(None) == {}
    assert budget.standard_output_tokens({"budget_mode": "limits"}) == budget.STANDARD_OUTPUT_TOKENS
    assert budget.standard_output_tokens({}) is None


def test_iteration_guidance_text_is_unchanged():
    assert iteration_budget_guidance(3) == "\n\nFor this optimization, you must iterate up to 3 versions."
    assert iteration_budget_guidance(None) == ""


def test_limits_guidance_states_the_limits_and_how_the_run_ends(monkeypatch):
    text = limits_guidance(28800, {"output_tokens": 3000000}, status_variable="ARENA_AGENT_BUDGET",
                           stop_report_variable="ARENA_STOP_REPORT")
    assert text.startswith("\n\n## Budget\n")
    for part in ("8 h (28800 seconds) of agent time", "3,000,000 output tokens", 'cat "$ARENA_AGENT_BUDGET"',
                 "This is your only run", "The score does not depend on how much of the limits you use",
                 "every run is recorded", "`$ARENA_STOP_REPORT`", *STOP_CATEGORIES,
                 # The same clock for every agent: the framework's waits are not counted, the provider's are.
                 "including time lost to model API rate limits and failed requests",
                 "or time in which you do nothing but wait for a GPU",
                 # What happens to a turn that ends without the reason is said where the reason is asked for.
                 "the same session is continued and you are asked to go on or to write it, at most twice"):
        assert part in text
    # Nothing in the text points at times the agent is not given.
    assert "the task asks for" not in text
    unlimited = limits_guidance(5400, {}, status_variable="B", stop_report_variable="S", evaluations_recorded=False)
    assert "1 h 30 min (5400 seconds)" in unlimited
    assert "output tokens" not in unlimited and "is recorded" not in unlimited

    with token_budget.metering(token_budget.TokenMeter({"output_tokens": 7, "context_tokens": 9, "gpu_seconds": 30})):
        monkeypatch.delenv(budget.EVAL_JOURNAL_ENV, raising=False)
        from_meter = budget.open_ended_guidance("limits", 600)
    assert "10 min (600 seconds)" in from_meter and "7 output tokens" in from_meter
    assert "9 tokens summed over every request" in from_meter and "30 seconds in total" in from_meter


def test_the_stop_report_is_a_category_and_a_text(tmp_path):
    path = tmp_path / "report.txt"
    assert budget.read_stop_report(path) is None
    path.write_text("\n")
    assert budget.read_stop_report(path) is None
    path.write_text("`No more ideas`\nThe kernel is within 4% of the estimate.\nNothing left to try.\n")
    assert budget.read_stop_report(path) == {
        "category": "no_more_ideas", "text": "The kernel is within 4% of the estimate. Nothing left to try."}
    path.write_text("I ran out of patience\n")
    assert budget.read_stop_report(path) == {"category": "other", "text": "I ran out of patience"}


# -- time that is not the agent's --------------------------------------------------------------------

def test_credited_time_is_not_agent_time():
    agent = FakeAgent([1000])
    queued = [0.0]

    def session(prompt, resume_id, timeout):
        outcome = agent(prompt, resume_id, timeout)
        queued[0] = 300.0  # the session's commands waited five minutes for the GPU
        return outcome

    retried = lambda: queued[0] / 10  # and it lost half a minute to refused model requests
    meter = token_budget.TokenMeter()
    with budget.crediting(lambda: queued[0], None, retried), token_budget.metering(meter):
        assert budget.wait_credit() == 0.0
        run_sessions(session, mode="limits", prompt="P", timeout_seconds=3600, logger=LOGGER, clock=agent.clock)
        assert budget.wait_credit() == 330.0
    assert meter.agent_seconds() == 670.0
    assert budget.wait_credit() == 0.0  # the sources are gone with the block


def test_a_waiting_launcher_does_not_count_credited_time(monkeypatch):
    import subprocess
    import sys
    import time

    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    command = [sys.executable, "-c", "import time; time.sleep(0.8)"]
    process = subprocess.Popen(command)
    with pytest.raises(subprocess.TimeoutExpired):
        budget.wait_for_process(process, 0.2)  # no source: the plain timeout
    process.kill(), process.wait()

    started = time.monotonic()
    process = subprocess.Popen(command)
    with budget.crediting(lambda: time.monotonic() - started):  # queued for the whole time
        assert budget.wait_for_process(process, 0.2) == 0

    process = subprocess.Popen(command)
    with budget.crediting(lambda: 5.0):  # credit from before the wait began does not extend it
        with pytest.raises(subprocess.TimeoutExpired):
            budget.wait_for_process(process, 0.2)
    process.kill(), process.wait()


def test_a_waiting_launcher_stops_at_a_token_limit(monkeypatch):
    import subprocess
    import sys

    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    meter = token_budget.TokenMeter({"output_tokens": 10})
    meter.observe({"output_tokens": 10}, convention="cache_included", source="gateway")
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    with token_budget.metering(meter), pytest.raises(subprocess.TimeoutExpired):
        budget.wait_for_process(process, 60)
    process.kill(), process.wait()


def test_a_broken_credit_source_counts_as_no_credit():
    def broken():
        raise RuntimeError("the lease broker is gone")

    with budget.crediting(broken, lambda: 2.0):
        assert budget.wait_credit() == 2.0
    with budget.crediting(lambda: -3):
        assert budget.wait_credit() == 0.0


def test_queue_time_is_credited_only_while_no_response_is_being_generated():
    queued, generating = [7.0], [False]

    def sample(total):
        queued[0] = total
        credit.sample()

    credit = budget.QueueCredit(lambda: queued[0])
    credit.sample()  # queue time from before the agent phase is not this phase's
    sample(17.0)  # no signal is installed: the agent can only wait
    assert credit.seconds() == 10.0
    with budget.generation_signal("cli", lambda: generating[0]):
        sample(22.0)  # the CLI waits for the command: credited
        generating[0] = True
        sample(27.0)  # a response began in this interval: the agent was working
        sample(47.0)  # the command queues in the background while the model generates
        generating[0] = False
        sample(48.0)  # the response ended in this interval
        sample(57.0)  # waiting again
        with budget.generation_signal("gateway", lambda: True):  # any one signal is enough
            assert budget.generating_signals() == ["gateway"]
            sample(59.0)
        with budget.generation_signal("cli", lambda: 1 / 0):  # a broken signal says nothing
            assert budget.generating_signals() == []
        assert budget.generating_signals() == []  # the earlier signal of that name is back
    assert budget.generating_signals() == [] and not budget._generation_signals
    assert credit.seconds() == 24.0
    assert credit.record() == {"queued_s": 52.0, "credited_s": 24.0, "counted_s": 28.0, "signals": ["cli", "gateway"]}

    def broken():
        raise RuntimeError("the lease broker is gone")

    lost = budget.QueueCredit(broken)
    lost.sample()
    assert lost.seconds() == 0.0 and lost.record()["queued_s"] == 0.0


def test_a_waiting_launcher_gets_no_queue_credit_while_its_model_generates(monkeypatch):
    import subprocess
    import sys
    import time

    monkeypatch.setattr(budget, "METER_POLL_SECONDS", 0.05)
    command = [sys.executable, "-c", "import time; time.sleep(0.8)"]
    started = time.monotonic()
    # A command of the agent queues for the GPU the whole time.
    credit = budget.QueueCredit(lambda: time.monotonic() - started, interval=0.02).start()
    try:
        with budget.crediting(credit.seconds):
            process = subprocess.Popen(command)
            assert budget.wait_for_process(process, 0.2) == 0  # the CLI only waits: its deadline moves out
            process = subprocess.Popen(command)
            with budget.generation_signal("cli", lambda: True), pytest.raises(subprocess.TimeoutExpired):
                budget.wait_for_process(process, 0.2)  # the model generates meanwhile: that time is the agent's
            process.kill(), process.wait()
    finally:
        credit.stop()
    record = credit.record()
    assert record["signals"] == ["cli"] and record["counted_s"] >= 0.1 and record["credited_s"] >= 0.5
