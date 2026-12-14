import json
import math
from pathlib import Path

import pytest
import yaml

import src.score as score_module
from src.score import resolve_speedup_ratio, roofline_for_arch, roofline_progress, score, task_result_scoring


def test_explicit_zero_speedup_is_not_reconstructed_from_times():
    assert resolve_speedup_ratio(
        speedup_ratio=0.0,
        base_execution_time=8.0,
        best_optimized_execution_time=2.0,
        benchmark_method_consistent=True,
    ) == 0.0


def test_method_mismatch_disables_even_stale_positive_speedup():
    assert resolve_speedup_ratio(
        speedup_ratio=4.0,
        base_execution_time=8.0,
        best_optimized_execution_time=2.0,
        benchmark_method_consistent=False,
    ) == 0.0
    assert score(
        True,
        True,
        8.0,
        2.0,
        speedup_ratio=4.0,
        benchmark_method_consistent=False,
    ) == 0.0


def test_task_result_mismatch_cannot_regain_performance_points(tmp_path):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump({
        "pass_compilation": True,
        "pass_correctness": True,
        "base_execution_time": 8.0,
        "best_optimized_execution_time": 2.0,
        "speedup_ratio": 0.0,
        "benchmark_method_consistent": False,
    }))

    assert task_result_scoring(str(tmp_path)) == 0.0
    assert yaml.safe_load(result_file.read_text())["score"] == 0.0


def test_legacy_result_without_method_metadata_gets_no_performance_points(tmp_path):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump({
        "pass_compilation": True,
        "pass_correctness": True,
        "base_execution_time": 8.0,
        "best_optimized_execution_time": 2.0,
    }))

    assert task_result_scoring(str(tmp_path)) == 0.0


def test_explicit_speedup_without_method_metadata_gets_no_performance_points():
    assert resolve_speedup_ratio(
        speedup_ratio=4.0,
        base_execution_time=8.0,
        best_optimized_execution_time=2.0,
    ) == 0.0


def test_default_scoring_constants_are_linear_with_5_percent_cutoff():
    assert score_module.SCORE_POWER == 1.0
    assert score_module.SCORE_SPEEDUP_THRESHOLD == 1.05


@pytest.mark.parametrize("speedup,expected", [
    (1.0, 0.0), (1.05, 0.0), (1.1, 1 / 22), (1.2, 0.125), (1.25, 0.16), (2.0, 0.475),
])
def test_default_linear_score(speedup, expected):
    # 1 - 1.05/1.1 = 1/22 ~ 0.0455; 1 - 1.05/1.2 = 0.125; 1 - 1.05/2 = 0.475.
    assert score(True, True, 100.0, 100.0 / speedup, speedup, True) == pytest.approx(expected)


@pytest.mark.parametrize("compiled,correct", [(False, False), (False, True), (True, False)])
def test_failed_checks_never_receive_partial_credit(compiled, correct):
    assert score(compiled, correct, 100.0, 1.0, 100.0, True) == 0.0


@pytest.mark.parametrize("speedup", [None, 0.0, math.nan, math.inf, "2.0"])
def test_invalid_speedup_never_uses_aggregate_times(speedup):
    assert score(True, True, 100.0, 1.0, speedup, True) == 0.0


@pytest.mark.parametrize("consistent", ["true", 1])
def test_score_requires_boolean_method_consistency(consistent):
    assert score(True, True, 100.0, 50.0, 2.0, consistent) == 0.0


@pytest.mark.parametrize("power,expected", [(0.5, 0.4), (1.0, 0.16), (2.0, 0.0256)])
def test_power_constant_selects_curve(monkeypatch, power, expected):
    monkeypatch.setattr("src.score.SCORE_POWER", power)
    assert score(True, True, 100.0, 80.0, 1.25, True) == pytest.approx(expected)


def test_speedup_threshold_constant_changes_cutoff(monkeypatch):
    monkeypatch.setattr("src.score.SCORE_SPEEDUP_THRESHOLD", 1.2)
    assert score(True, True, 100.0, 90.0, 1.1, True) == 0.0
    assert score(True, True, 100.0, 100.0 / 1.2, 1.2, True) == 0.0
    assert score(True, True, 100.0, 80.0, 1.25, True) == pytest.approx(0.04)


@pytest.mark.parametrize("name", ["SCORE_POWER", "SCORE_SPEEDUP_THRESHOLD"])
@pytest.mark.parametrize("value", [0.0, math.nan, math.inf])
def test_invalid_scoring_constants_are_rejected(monkeypatch, name, value):
    monkeypatch.setattr(f"src.score.{name}", value)
    with pytest.raises(ValueError, match=name):
        score(True, True, 100.0, 50.0, 2.0, True)


def test_score_is_bounded_and_monotonic_above_threshold():
    speedups = [1.05, math.nextafter(1.05, math.inf), 1.1, 1.25, 2.0, 10.0, 1e300]
    scores = [score(True, True, 100.0, 100.0 / s, s, True) for s in speedups]
    assert all(0.0 <= value <= 1.0 for value in scores)
    assert scores == sorted(scores)
    assert scores[1] > 0.0
    assert scores[-1] == pytest.approx(1.0)


def test_task_result_scores_explicit_mean_speedup_and_preserves_measurements(tmp_path):
    # Cases 1 -> 1 and 100 -> 50 have mean speedup 1.5, not 101/51.
    result = {
        "pass_compilation": True, "pass_correctness": True,
        "base_execution_time": 50.5, "best_optimized_execution_time": 25.5,
        "speedup_ratio": 1.5, "benchmark_method_consistent": True,
        "score": 270.0,
    }
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump(result))

    calculated = task_result_scoring(str(tmp_path))

    assert calculated == pytest.approx(0.3)
    # The report was scored before score_method existed, so it gains no field.
    assert yaml.safe_load(result_file.read_text()) == {**result, "score": calculated}


def test_a_blocking_tool_gate_scores_zero_even_with_a_recorded_speedup(tmp_path):
    result = {
        "pass_compilation": True, "pass_correctness": True, "pass_tool_gate": False,
        "base_execution_time": 50.5, "best_optimized_execution_time": 25.5,
        "speedup_ratio": 1.5, "benchmark_method_consistent": True,
    }
    (tmp_path / "task_result.yaml").write_text(yaml.safe_dump(result))
    assert task_result_scoring(str(tmp_path)) == 0.0


# --- Roofline progress score ----------------------------------------------------------------------

def _rounds(speedups, baseline_ms=1.0, processes=4):
    """Paired processes in which case ``c<i>`` runs ``speedups[i]`` times faster than the baseline."""
    ids = [f"c{i}" for i in range(len(speedups))]
    return {"baseline": [[{"id": c, "ms": baseline_ms} for c in ids] for _ in range(processes)],
            "candidate": [[{"id": c, "ms": baseline_ms / s} for c, s in zip(ids, speedups)]
                          for _ in range(processes)]}


def _roofline(cases, room, bound_room=None, baseline_ms=1.0, **flags):
    """Every case's estimate is ``room`` times and its bound ``bound_room`` times below the baseline."""
    estimate = baseline_ms * 1000.0 / room
    bound = baseline_ms * 1000.0 / (bound_room or room)
    return {"schema": "roofline/1", "version": "test", "arch": "gfx950", "method": "test",
            "cases": {f"c{i}": {"estimate_us": estimate, "bound_us": bound, **flags} for i in range(cases)}}


# (speedup of each of 8 cases, room, bound room, blank start) -> (progress, slowest-case discount, score)
PROGRESS_EXAMPLES = [
    ([1.0] * 8, 4, None, True, 0.0, 1.0, 0.100),
    ([1.01] * 8, 4, None, True, 0.0, 1.0, 0.100),          # inside the 2% dead band
    ([1.10] * 8, 4, None, True, 0.055, 1.0, 0.149),
    ([1.5] * 8, 4, None, True, 0.278, 1.0, 0.350),
    ([2.0] * 8, 4, None, True, 0.486, 1.0, 0.537),
    ([4.0] * 8, 4, None, True, 0.986, 1.0, 0.987),         # at the estimate
    ([6.0] * 8, 4, 8, True, 1.278, 1.0, 1.000),            # past the estimate: capped at 1
    ([2.0] * 8, 100, None, True, 0.146, 1.0, 0.232),
    ([10.0] * 8, 100, None, True, 0.496, 1.0, 0.546),
    ([1.2] * 8, 1.1, None, True, 0.619, 1.0, 0.658),       # room below 1.3x counts as 1.3x
    ([0.9] * 8, 4, None, True, -0.062, 0.667, 0.094),
    ([0.5] * 8, 4, None, True, -0.486, 0.0, 0.051),
    ([2.0] * 7 + [0.9], 4, None, True, 0.417, 0.667, 0.350),
    ([2.0] * 7 + [0.5], 4, None, True, 0.364, 0.0, 0.100),
    ([1.0] * 8, 4, None, False, 0.0, 1.0, 0.0),            # started from a working implementation
    ([1.5] * 8, 4, None, False, 0.278, 1.0, 0.278),
    ([0.9] * 8, 4, None, False, -0.062, 0.667, 0.0),
]


@pytest.mark.parametrize("speedups, room, bound_room, blank, progress, discount, expected", PROGRESS_EXAMPLES)
def test_roofline_progress_examples(speedups, room, bound_room, blank, progress, discount, expected):
    result = roofline_progress(_rounds(speedups), _roofline(8, room, bound_room), blank_start=blank)
    assert result["progress"] == pytest.approx(progress, abs=6e-4)
    assert result["slowest_case_discount"] == pytest.approx(discount, abs=6e-4)
    assert result["score"] == pytest.approx(expected, abs=6e-4)
    assert result["blank_start_base"] == (0.10 if blank else 0.0)
    assert result["slowest_case_speedup"] == pytest.approx(min(speedups))


# Synthetic inputs with expected values computed from the formula in 60-digit decimal arithmetic.
# Another implementation of the score can be checked against the same file.
REFERENCE_VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "roofline_progress_vectors.json").read_text(encoding="utf-8"))


def test_the_reference_vectors_cover_the_branches_of_the_formula():
    vectors = REFERENCE_VECTORS["vectors"]
    expected = [vector["expected"] for vector in vectors]
    assert len({vector["name"] for vector in vectors}) == len(vectors) >= 60
    assert any(e["progress"] < 0 for e in expected) and any(e["progress"] > 1 for e in expected)
    assert any(e["score"] == 1.0 for e in expected) and any(e["score"] == 0.01 for e in expected)
    assert any(0 < e["slowest_case_discount"] < 1 for e in expected)
    assert any(vector["weights"] for vector in vectors)
    assert {kind for e in expected for _, kind in e["alerts"]} == {"baseline_below_bound", "candidate_below_bound"}


@pytest.mark.parametrize("vector", REFERENCE_VECTORS["vectors"], ids=lambda vector: vector["name"])
def test_roofline_progress_reference_vectors(vector):
    cases = {f"c{index}": case for index, case in enumerate(vector["cases"])}
    ids = list(cases)
    rounds = {"baseline": [[{"id": c, "ms": case["baseline_us"] / 1000.0} for c, case in cases.items()]],
              "candidate": [[{"id": c, "ms": case["baseline_us"] / 1000.0 / case["speedup"]}
                             for c, case in cases.items()]]}
    roofline = {"cases": {c: {key: case[key] for key in ("estimate_us", "bound_us", "data_dependent") if key in case}
                          for c, case in cases.items()}}
    weights = dict(zip(ids, vector["weights"])) if vector["weights"] else None
    result = roofline_progress(rounds, roofline, weights, blank_start=vector["blank_start"])
    expected, tolerance = vector["expected"], REFERENCE_VECTORS["tolerance"]
    assert result["score"] == pytest.approx(expected["score"], abs=tolerance)
    assert result["progress"] == pytest.approx(expected["progress"], abs=tolerance)
    assert result["slowest_case_discount"] == pytest.approx(expected["slowest_case_discount"], abs=tolerance)
    assert [result["cases"][c]["progress"] for c in ids] == pytest.approx(expected["case_progress"], abs=tolerance)
    assert [[ids.index(alert["case"]), alert["kind"]] for alert in result["alerts"]] == expected["alerts"]


def test_roofline_progress_is_bounded_and_monotonic_in_speedup():
    speedups = [0.01, 0.5, 0.79, 0.9, 0.99, 1.0, 1.03, 1.5, 3.0, 4.0, 7.9, 8.0, 100.0]
    for blank in (False, True):
        scores = [roofline_progress(_rounds([s] * 3), _roofline(3, 4, 8), blank_start=blank)["score"]
                  for s in speedups]
        assert all(0.0 <= value <= 1.0 for value in scores)
        assert scores == sorted(scores)
        assert scores[-1] == 1.0
        assert scores[0] == (0.01 if blank else 0.0)


def test_a_case_past_its_estimate_earns_more_only_down_to_the_bound():
    def case(speedup):
        return roofline_progress(_rounds([speedup]), _roofline(1, 4, 16))["cases"]["c0"]
    assert case(4.0)["progress"] == pytest.approx(1.0, abs=0.02)
    assert case(16.0)["progress_at_bound"] == pytest.approx(2.0)
    assert 1.0 < case(8.0)["progress"] < case(16.0)["progress"] < 2.0
    assert case(1000.0)["progress"] == pytest.approx(2.0)      # clipped at the bound
    assert case(0.001)["progress"] == -1.0                     # a slower case subtracts at most 1


def test_the_speedup_is_the_median_of_the_paired_processes():
    rounds = {"baseline": [[{"id": "c0", "ms": 4.0}], [{"id": "c0", "ms": 4.0}], [{"id": "c0", "ms": 40.0}]],
              "candidate": [[{"id": "c0", "ms": 2.0}], [{"id": "c0", "ms": 2.0}], [{"id": "c0", "ms": 1.0}]]}
    roofline = {"cases": {"c0": {"estimate_us": 1000.0, "bound_us": 1000.0}}}
    case = roofline_progress(rounds, roofline)["cases"]["c0"]
    assert case["speedup"] == 2.0 and case["baseline_us"] == 4000.0     # the 40x pair is an outlier
    expected = (math.log(2.0) - math.log(1.02)) / math.log(4.0)
    assert case["progress"] == pytest.approx(expected)


def test_case_weights_set_each_case_share_of_the_progress():
    rounds, roofline = _rounds([4.0, 1.0]), _roofline(2, 4)
    even = roofline_progress(rounds, roofline)["progress"]
    weighted = roofline_progress(rounds, roofline, weights={"c0": 3.0, "c1": 1.0})["progress"]
    one = roofline_progress(_rounds([4.0]), _roofline(1, 4))["progress"]
    assert even == pytest.approx(one / 2) and weighted == pytest.approx(one * 0.75)
    with pytest.raises(ValueError, match="different performance cases"):
        roofline_progress(rounds, roofline, weights={"c0": 1.0})


def test_times_below_a_strict_bound_are_reported_and_do_not_change_the_score():
    # The bound is 2x below the baseline; the candidate runs 4x faster, far below the bound.
    alerted = roofline_progress(_rounds([4.0, 1.0]), _roofline(2, 2))
    assert alerted["alerts"] == [{"case": "c0", "kind": "candidate_below_bound"}]
    lenient = roofline_progress(_rounds([4.0, 1.0]), _roofline(2, 2, data_dependent=True))
    assert lenient["alerts"] == [] and lenient["score"] == alerted["score"]
    within_margin = roofline_progress(_rounds([2.1, 1.0]), _roofline(2, 2))
    assert within_margin["alerts"] == []                        # 5% below the bound is still timing noise
    # A baseline already below the bound says the roofline does not hold for this run.
    wrong = roofline_progress(_rounds([1.0]), _roofline(1, 0.5, 0.5))
    assert {"case": "c0", "kind": "baseline_below_bound"} in wrong["alerts"]


@pytest.mark.parametrize("damage", [
    lambda rounds: rounds.pop("candidate"),
    lambda rounds: rounds.update(baseline=[]),
    lambda rounds: rounds["candidate"][1].pop(),               # a case missing from one process
    lambda rounds: rounds["baseline"][0][0].update(ms=0.0),
    lambda rounds: rounds["baseline"][0][0].update(ms=math.nan),
    lambda rounds: rounds["candidate"][0][0].update(ms="1.0"),
])
def test_roofline_progress_rejects_incomplete_or_invalid_rounds(damage):
    rounds = _rounds([2.0, 2.0])
    damage(rounds)
    with pytest.raises(ValueError):
        roofline_progress(rounds, _roofline(2, 4))


def _roofline_result(**changes):
    return {"pass_compilation": True, "pass_correctness": True, "base_execution_time": 1.0,
            "best_optimized_execution_time": 0.5, "speedup_ratio": 2.0, "benchmark_method_consistent": True,
            "interleaved_rounds": _rounds([2.0] * 8), "roofline": _roofline(8, 4),
            "candidate_initial_state": "unimplemented", **changes}


def test_a_task_with_a_roofline_is_scored_by_progress(tmp_path):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump(_roofline_result()))
    calculated = task_result_scoring(str(tmp_path))
    assert calculated == pytest.approx(0.537, abs=6e-4)
    written = yaml.safe_load(result_file.read_text())
    assert written["score"] == calculated and written["score_method"] == "roofline_progress"
    detail = written["roofline_score"]
    assert "score" not in detail and detail["alerts"] == [] and detail["blank_start_base"] == 0.10
    assert detail["progress"] == pytest.approx(0.486, abs=6e-4)
    assert set(detail["cases"]) == {f"c{i}" for i in range(8)}
    assert detail["cases"]["c0"] == pytest.approx(
        {"speedup": 2.0, "baseline_us": 1000.0, "progress": detail["progress"], "progress_at_bound": 1.0})
    # Scoring a result again (reports do) gives the same file.
    assert task_result_scoring(str(tmp_path)) == calculated
    assert yaml.safe_load(result_file.read_text()) == written


def test_a_candidate_that_started_implemented_gets_no_base(tmp_path):
    (tmp_path / "task_result.yaml").write_text(yaml.safe_dump(
        _roofline_result(candidate_initial_state="implemented")))
    assert task_result_scoring(str(tmp_path)) == pytest.approx(0.486, abs=6e-4)


@pytest.mark.parametrize("changes", [
    {"pass_compilation": False},
    {"pass_correctness": False},
    {"benchmark_method_consistent": False},
    {"speedup_ratio": 0.0},                  # the evaluator's mark of an invalid comparison
    {"pass_verification": False},
    {"pass_tool_gate": False},
])
def test_roofline_score_keeps_the_gates_of_the_speedup_score(tmp_path, changes):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump(_roofline_result(**changes)))
    assert task_result_scoring(str(tmp_path)) == 0.0
    written = yaml.safe_load(result_file.read_text())
    assert written["score"] == 0.0 and written["score_method"] == "roofline_progress"
    assert "roofline_score" not in written


def test_a_valid_comparison_without_usable_rounds_scores_zero_and_says_why(tmp_path):
    result_file = tmp_path / "task_result.yaml"
    result = _roofline_result()
    result["interleaved_rounds"]["candidate"][0].pop()
    result_file.write_text(yaml.safe_dump(result))
    assert task_result_scoring(str(tmp_path)) == 0.0
    assert "c7" in yaml.safe_load(result_file.read_text())["roofline_score"]["error"]


def test_a_roofline_applies_only_on_its_gpu_architecture():
    roofline = _roofline(2, 4)
    assert roofline_for_arch(roofline, "gfx950") is roofline
    for other in ("gfx942", "gfx1100", None):
        assert roofline_for_arch(roofline, other) is None
    assert roofline_for_arch(None, "gfx950") is None


def _speedup_result(**changes):
    return {"pass_compilation": True, "pass_correctness": True, "base_execution_time": 1.0,
            "best_optimized_execution_time": 0.5, "speedup_ratio": 2.0, "benchmark_method_consistent": True,
            **changes}


def test_rescoring_a_report_from_before_score_method_does_not_change_it(tmp_path):
    # The completion record of a finished task holds a digest of the whole report, so post-processing
    # an earlier run again must not add fields to it.
    result_file = tmp_path / "task_result.yaml"
    earlier = _speedup_result(score=1.0 - 1.05 / 2.0, task_name="earlier/run")
    result_file.write_text(yaml.safe_dump(earlier))
    assert task_result_scoring(str(tmp_path)) == earlier["score"]
    assert yaml.safe_load(result_file.read_text()) == earlier


def test_a_new_report_without_a_roofline_names_the_speedup_score(tmp_path):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump(_speedup_result()))
    calculated = task_result_scoring(str(tmp_path))
    written = yaml.safe_load(result_file.read_text())
    assert written["score"] == calculated and written["score_method"] == "speedup"
    assert "roofline_score" not in written


@pytest.mark.parametrize("report", [_speedup_result(), _roofline_result(),
                                    _roofline_result(pass_correctness=False)])
def test_scoring_a_scored_report_again_leaves_it_unchanged(tmp_path, report):
    result_file = tmp_path / "task_result.yaml"
    result_file.write_text(yaml.safe_dump(report))
    task_result_scoring(str(tmp_path))
    first = yaml.safe_load(result_file.read_text())
    task_result_scoring(str(tmp_path))
    assert yaml.safe_load(result_file.read_text()) == first
