"""Measurement identity shared by task parsing, validation and reporting."""
from __future__ import annotations

import math
import statistics
import hashlib
import json

COLD_CACHE_METHOD = "cuda_graph_cold_cache"
AMORTIZED_COLD_CACHE_METHOD = "cuda_graph_cold_cache_amortized"
COLD_CACHE_METHODS = frozenset({COLD_CACHE_METHOD, AMORTIZED_COLD_CACHE_METHOD})
DEVICE_METHODS = frozenset({"cuda_graph", "cuda_event_fallback", "cuda_graph_cold_weights"}) | COLD_CACHE_METHODS
SERVING_METHOD = "serving_wall_clock"

_EVICTION_POLICY = {
    "benchmark_cache_policy": "read_only_eviction_before_each_invocation",
}
# Single-call: the eviction ends before the start Event.
COLD_CACHE_POLICY = {
    **_EVICTION_POLICY,
    "benchmark_cache_flush_in_timing": False,
    "benchmark_effective_repeats": 1,
    "benchmark_metric": "gpu_event_graph_span",
}
# Amortized: the evictions are inside the operator and the reference span alike,
# and the reference span is subtracted, so the reported time excludes them.
AMORTIZED_COLD_CACHE_POLICY = {
    **_EVICTION_POLICY,
    "benchmark_cache_flush_in_timing": True,
    "benchmark_cache_flush_subtracted": True,
    "benchmark_metric": "gpu_event_span_difference_per_call",
    "benchmark_graphs": "one_per_call",
    "benchmark_trailing_eviction": True,
    "benchmark_replay_order": "alternating",
}


def cold_cache_identity(metadata: dict, method: str | None = None) -> tuple:
    """Validated cache/timing identity; method name alone cannot establish fairness.

    ``method`` is the case row's ``benchmark_method``; without it the metadata's
    own is used, and the two must agree. The identity starts with the method, so
    the single-call and the amortized cold-cache methods never compare equal.
    The amortized method's calls per sample is part of it: the per-call time
    depends slightly on the count, so differing counts are never paired.
    """
    recorded = metadata.get("benchmark_method")
    if method is None:
        method = recorded
    elif recorded is not None and recorded != method:
        raise ValueError(f"cold-cache metadata records {recorded!r}, the case {method!r}")
    if method == AMORTIZED_COLD_CACHE_METHOD:
        policy = AMORTIZED_COLD_CACHE_POLICY
        calls = metadata.get("benchmark_calls_per_replay")
        if type(calls) is not int or calls < 1:
            raise ValueError("amortized cold-cache timing requires a positive integer benchmark_calls_per_replay")
    elif method == COLD_CACHE_METHOD:
        policy = COLD_CACHE_POLICY
    else:
        raise ValueError(f"{method!r} is not a cold-cache timing method")
    for key, expected in policy.items():
        if type(metadata.get(key)) is not type(expected) or metadata[key] != expected:
            raise ValueError(f"cold-cache timing requires {key}={expected!r}")
    nbytes = metadata.get("benchmark_cache_flush_bytes")
    if type(nbytes) is not int or nbytes <= 0 or nbytes % 16384:
        raise ValueError("cold-cache timing requires a positive eviction size divisible by 16384")
    identity = (method,) + tuple(metadata[key] for key in policy) + (nbytes,)
    if method == AMORTIZED_COLD_CACHE_METHOD:
        identity += (metadata["benchmark_calls_per_replay"],)
    return identity

# Serving runtime limits a task may tighten or relax in its runtime lock. The
# adapter is materialized beside the task, so this table is the single source
# for both the host executor and the in-container client.
LIMIT_DEFAULTS = {
    "server_startup_timeout_s": 600,
    "client_timeout_s": 500,
    "max_candidate_source_bytes": 16 * 1024 * 1024,
    "idle_vram_limit_mib": 2048,
    "minimum_measurement_s": 30,
}


def lock_limits(lock: dict) -> dict:
    """Validated runtime limits with defaults; every value is a positive integer."""
    declared = lock.get("limits", {})
    if not isinstance(declared, dict) or set(declared) - set(LIMIT_DEFAULTS):
        raise ValueError(f"Runtime lock limits accept only {sorted(LIMIT_DEFAULTS)}")
    for key, value in declared.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"Runtime lock limit {key} must be a positive integer")
    return {**LIMIT_DEFAULTS, **declared}


def measurement_kind(config: dict) -> str:
    return config.get("evaluation", {}).get("measurement", {}).get("kind", "kernel")


def validate_pair_count(value: int) -> int:
    if type(value) is not int or not 3 <= value <= 100:
        raise ValueError("final_evaluation_pairs must be an integer from 3 to 100")
    return value


def serving_pair_count(config: dict, override: int | None = None) -> int:
    """A run may increase, but never reduce, the task's measurement count."""
    declared = validate_pair_count(config["evaluation"]["measurement"]["pairs"])
    count = declared if override is None else validate_pair_count(override)
    if count < declared:
        raise ValueError("final_evaluation_pairs cannot reduce the task's declared pairs")
    return count


def trace_input_token_policy(manifest: dict) -> str:
    policy = manifest.get('input_token_policy', 'exact')
    if not isinstance(policy, str) or policy not in {'exact', 'native_reconstruction'}:
        raise ValueError('Trace input token policy must be exact or native_reconstruction')
    return policy


def validate_serving_case(row: dict) -> None:
    metrics, params = row.get("metrics", {}), row.get("params", {})
    for key in ("duration_s", "output_tokens_per_s"):
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Serving measurement requires positive finite {key}")
    if "p99_tpot_ms" in metrics:
        latency = metrics["p99_tpot_ms"]
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
            raise ValueError("Serving tail latency must be positive and finite")
    for key in ("completed_requests", "output_tokens"):
        if type(metrics.get(key)) is not int or metrics[key] <= 0:
            raise ValueError(f"Serving measurement requires positive integer {key}")
    if params.get("workload_kind") == "trace_window":
        _validate_trace_window(metrics, params)
        if not math.isclose(row["execution_time_ms"], metrics["duration_s"] * 1000, rel_tol=1e-8):
            raise ValueError("Serving duration contradicts execution_time_ms")
        if not math.isclose(metrics["output_tokens_per_s"], metrics["output_tokens"] / metrics["duration_s"], rel_tol=1e-8):
            raise ValueError("Serving throughput contradicts token count and elapsed time")
        return
    requests = params.get("num_requests")
    if type(requests) is not int or requests <= 0:
        raise ValueError("Serving manifest must fix request and output token counts")

    def expected_tokens(scalar, sequence):
        if sequence in params:
            values = params[sequence]
            if scalar in params or not isinstance(values, list) or len(values) != requests or any(
                type(v) is not int or v <= 0 for v in values
            ):
                raise ValueError("Serving manifest requires unambiguous positive per-request token counts")
            if metrics.get(sequence) != values:
                raise ValueError("Serving measurement changed per-request token counts")
            return sum(values)
        value = params.get(scalar)
        if type(value) is not int or value <= 0:
            raise ValueError("Serving manifest must fix request and output token counts")
        return requests * value

    output_tokens = expected_tokens("output_tokens_per_request", "output_lens")
    if metrics["completed_requests"] != requests or metrics["output_tokens"] != output_tokens:
        raise ValueError("Serving measurement changed work or omitted requests")
    if "input_tokens" in params or "input_lens" in params:
        expected = expected_tokens("input_tokens", "input_lens")
        if metrics.get("input_tokens") != expected:
            raise ValueError("Serving measurement changed input token counts")
    if not math.isclose(row["execution_time_ms"], metrics["duration_s"] * 1000, rel_tol=1e-8):
        raise ValueError("Serving duration contradicts execution_time_ms")
    if not math.isclose(metrics["output_tokens_per_s"], metrics["output_tokens"] / metrics["duration_s"], rel_tol=1e-8):
        raise ValueError("Serving throughput contradicts token count and elapsed time")


def _validate_trace_window(metrics: dict, params: dict) -> None:
    """A fixed-duration trace admits more work when faster; requests are not fixed.

    Preserve the duration, corpus, replay command and session concurrency while
    requiring exact native per-request accounting. Fixed-count text/media tasks
    retain the stricter original count contract above.
    """
    input_policy = trace_input_token_policy({'input_token_policy': params.get('trace_input_token_policy', 'exact')})
    for key in ('dataset_sha256', 'recipe_fingerprint', 'client_sha256'):
        value = params.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Trace workload requires fixed corpus, recipe and client identities')
    duration = params.get('duration_target_s')
    if type(duration) is not int or duration <= 0 or metrics['duration_s'] < duration * .95:
        raise ValueError('Trace replay did not cover the fixed measurement window')
    if type(params.get('concurrency')) is not int or params['concurrency'] <= 0:
        raise ValueError('Trace workload must fix session concurrency')
    turns = params.get('trace_requests')
    if turns is None:
        digest = params.get('trace_manifest_sha256')
        count = params.get('trace_turn_count')
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or type(count) is not int or count <= 0):
            raise ValueError('Trace workload requires its complete turn-manifest identity')
    else:
        if 'trace_manifest_sha256' in params or 'trace_turn_count' in params:
            raise ValueError('Trace workload has ambiguous turn-manifest identities')
        trace_manifest_identity(turns)  # Retain validation of older full manifests.
    count = metrics['completed_requests']
    ids = metrics.get('request_ids')
    if not isinstance(ids, list) or len(ids) != count or len(set(ids)) != count or metrics.get('failed_requests') != 0:
        raise ValueError('Trace request evidence is missing, duplicated or failed')
    for key, total in (('input_lens', 'input_tokens'), ('output_lens', 'output_tokens')):
        values = metrics.get(key)
        if not isinstance(values, list) or len(values) != count or any(type(v) is not int or v <= 0 for v in values) or sum(values) != metrics.get(total):
            raise ValueError('Trace token totals differ from per-request evidence')
    if input_policy == 'native_reconstruction':
        nominal = metrics.get('nominal_input_lens')
        if (not isinstance(nominal, list) or len(nominal) != count
                or any(type(v) is not int or v <= 0 for v in nominal)
                or sum(nominal) != metrics.get('nominal_input_tokens')):
            raise ValueError('Trace reconstruction budgets are missing or inconsistent')


def trace_manifest_identity(turns: list[dict]) -> dict:
    """Bind all protected turns without duplicating the corpus in every result.

    The task lock retains the complete manifest used by exact per-call checks.
    Results and paired comparisons carry its digest/count, so large canonical
    corpora do not exhaust the independent review's evidence budget.
    """
    if not isinstance(turns, list) or not turns or len({t['id'] for t in turns}) != len(turns):
        raise ValueError('Trace workload requires a complete turn manifest')
    for turn in turns:
        if not isinstance(turn.get('id'), str) or not turn['id'] or any(type(turn.get(k)) is not int or turn[k] <= 0 for k in ('input_tokens', 'output_tokens')):
            raise ValueError('Trace turn has invalid work counts')
    return dict(trace_manifest_sha256=hashlib.sha256(json.dumps(
        turns, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        trace_turn_count=len(turns))


def geometric_mean(values: list[float]) -> float:
    """Geometric mean of positive ratios: every value counts equally.

    Weighted tasks do not use it; they score the ratio of total times
    (``testcases.serving_weighted_speedup``).
    """
    return math.exp(sum(math.log(v) for v in values) / len(values))


def paired_throughput(pairs: list[tuple[list, list]], *, minimum_speedup_ratio: float = 1.0) -> dict:
    """Median of paired ratios per case, geometric mean across fixed cases."""
    if (type(minimum_speedup_ratio) not in (int, float)
            or not math.isfinite(minimum_speedup_ratio) or minimum_speedup_ratio < 1):
        raise ValueError("minimum_speedup_ratio must be finite and at least 1")
    samples: dict[str, list[float]] = {}
    identities = {}
    kernel_identities = {}
    for baseline, candidate in pairs:
        b = {case.test_case_id: case for case in baseline}
        c = {case.test_case_id: case for case in candidate}
        if not b or b.keys() != c.keys() or len(b) != len(baseline) or len(c) != len(candidate):
            raise ValueError("Serving pair has missing or duplicate cases")
        for key in b:
            bm, cm = b[key].metadata, c[key].metadata
            if bm.get("params") != cm.get("params") or b[key].shape != c[key].shape or bm.get("dtype") != cm.get("dtype"):
                raise ValueError("Serving pair changed workload identity")
            if any(m.get("benchmark_method") != SERVING_METHOD for m in (bm, cm)):
                raise ValueError("Serving pair changed measurement method")
            runtime = bm.get("runtime_fingerprint")
            if not runtime or runtime != cm.get("runtime_fingerprint"):
                raise ValueError("Serving pair changed runtime identity")
            identity = (runtime, bm.get("params"), b[key].shape, bm.get("dtype"))
            if key in identities and identities[key] != identity:
                raise ValueError("Serving workload or runtime changed between pairs")
            identities[key] = identity
            kernels = (bm.get("kernel_sha256"), cm.get("kernel_sha256"))
            if any(not isinstance(value, str) or len(value) != 64 or
                   any(char not in "0123456789abcdef" for char in value) for value in kernels):
                raise ValueError("Serving pair requires baseline and candidate kernel hashes")
            if key in kernel_identities and kernel_identities[key] != kernels:
                raise ValueError("Serving kernel identity changed between pairs")
            kernel_identities[key] = kernels
            ratio = cm["metrics"]["output_tokens_per_s"] / bm["metrics"]["output_tokens_per_s"]
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("Invalid throughput ratio")
            samples.setdefault(key, []).append(ratio)
    if not samples or any(len(v) != len(pairs) for v in samples.values()):
        raise ValueError("Serving cases differ across pairs")
    medians = {k: statistics.median(v) for k, v in samples.items()}
    changed = {k: baseline != candidate for k, (baseline, candidate) in kernel_identities.items()}
    # An unchanged implementation cannot earn kernel-optimization credit from
    # runtime noise. Preserve every raw measurement, including regressions.
    gain = {k: changed[k] and value > 1 and value >= minimum_speedup_ratio for k, value in medians.items()}
    scored = {k: value if gain[k] else min(value, 1.0) for k, value in medians.items()}
    return {"speedup_ratio": geometric_mean(list(scored.values())),
            "raw_speedup_ratio": geometric_mean(list(medians.values())),
            "scored_case_ratios": scored, "kernel_changed": changed,
            "minimum_speedup_ratio": minimum_speedup_ratio, "gain_threshold_met": gain,
            "significance": "not_assessed",
            "case_ratios": medians, "paired_ratios": samples, "pairs": len(pairs),
            "metric": "output_tokens_per_s", "unit": "tokens/s", "direction": "higher",
            "gain_observed_in_all_pairs": all(v > 1 for values in samples.values() for v in values),
            "uncertainty": _uncertainty(pairs, samples)}


def _coefficient_of_variation(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    return statistics.stdev(values) / mean if mean else 0.0


def _uncertainty(pairs: list[tuple[list, list]], samples: dict[str, list[float]]) -> dict:
    """Spread of the raw samples, so a median ratio is never read as a proven gain."""
    result = {}
    for key, ratios in samples.items():
        throughput = {"baseline": [], "candidate": []}
        for baseline, candidate in pairs:
            for role, rows in (("baseline", baseline), ("candidate", candidate)):
                case = next(c for c in rows if c.test_case_id == key)
                throughput[role].append(case.metadata["metrics"]["output_tokens_per_s"])
        if len(ratios) == 1:
            result[key] = {
                "ratio_min": ratios[0], "ratio_max": ratios[0],
                "baseline_throughput_cv": None, "candidate_throughput_cv": None,
                "median_within_noise": None,
                "status": "not_estimable_from_one_pair",
            }
            continue
        baseline_cv = _coefficient_of_variation(throughput["baseline"])
        candidate_cv = _coefficient_of_variation(throughput["candidate"])
        result[key] = {
            "ratio_min": min(ratios), "ratio_max": max(ratios),
            "baseline_throughput_cv": baseline_cv, "candidate_throughput_cv": candidate_cv,
            # A median ratio inside the repeat-to-repeat spread of either side
            # is indistinguishable from noise with this many pairs.
            "median_within_noise": abs(statistics.median(ratios) - 1) <= max(baseline_cv, candidate_cv),
        }
    return result
